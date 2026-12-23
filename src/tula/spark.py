"""Spark event logs -> WorkloadProfile.

Streams each log and decodes only the events and fields Tula uses. Other lines, such as SQL-plan events that
can run to megabytes, are skipped by their first bytes without being decoded: Spark writes "Event" first.
"""

import io
import re
from array import array
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import get_args

import msgspec
import numpy as np
import zstandard

from .schema import DEFAULTS, MIN_OVERHEAD, SKEW_FACTOR, Config, Stage, WorkloadProfile
from .stage import runtime


class _S(msgspec.Struct, rename=lambda name: name.replace("_", " ")):
    """Field names spell Spark's JSON keys with underscores for spaces: Stage_ID reads "Stage ID"."""


class ShuffleRead(_S):
    Fetch_Wait_Time: int
    Remote_Bytes_Read: int
    Local_Bytes_Read: int


class ShuffleWrite(_S):
    Shuffle_Bytes_Written: int


class InputMetrics(_S):
    Bytes_Read: int
    Records_Read: int


class OutputMetrics(_S):
    Bytes_Written: int


class Metrics(_S):
    Executor_Run_Time: int  # ms
    Executor_CPU_Time: int  # ns
    JVM_GC_Time: int  # ms
    Peak_Execution_Memory: int
    Memory_Bytes_Spilled: int
    Disk_Bytes_Spilled: int
    Shuffle_Read_Metrics: ShuffleRead
    Shuffle_Write_Metrics: ShuffleWrite
    Input_Metrics: InputMetrics
    Output_Metrics: OutputMetrics


class TaskInfo(_S):
    Launch_Time: int
    Finish_Time: int
    Executor_ID: str


class EndReason(_S):
    Reason: str


class StageInfo(_S):
    Stage_ID: int
    Stage_Attempt_ID: int
    Number_of_Tasks: int
    Parent_IDs: list[int] = []
    Submission_Time: int = 0
    Completion_Time: int = 0
    Failure_Reason: str = ""


class ExecutorInfo(_S):
    Host: str
    Total_Cores: int


class _Event(_S, tag_field="Event"):
    pass


class LogStart(_Event, tag="SparkListenerLogStart"):
    Spark_Version: str


class AppStart(_Event, tag="SparkListenerApplicationStart"):
    App_Name: str
    App_ID: str
    Timestamp: int
    App_Attempt_ID: str = "1"  # YARN cluster mode counts the driver's restarts


class AppEnd(_Event, tag="SparkListenerApplicationEnd"):
    Timestamp: int


class Environment(_Event, tag="SparkListenerEnvironmentUpdate"):
    Spark_Properties: dict[str, str]


class ExecutorAdded(_Event, tag="SparkListenerExecutorAdded"):
    Executor_ID: str
    Executor_Info: ExecutorInfo


class ExecutorRemoved(_Event, tag="SparkListenerExecutorRemoved"):
    Executor_ID: str


class StageSubmitted(_Event, tag="SparkListenerStageSubmitted"):
    Stage_Info: StageInfo


class StageCompleted(_Event, tag="SparkListenerStageCompleted"):
    Stage_Info: StageInfo


class JobResult(_S):
    Result: str


class JobEnd(_Event, tag="SparkListenerJobEnd"):
    Job_Result: JobResult


class TaskEnd(_Event, tag="SparkListenerTaskEnd"):
    Stage_ID: int
    Stage_Attempt_ID: int
    Task_End_Reason: EndReason
    Task_Info: TaskInfo
    Task_Metrics: Metrics | None = None


_EVENTS = (
    LogStart
    | AppStart
    | AppEnd
    | Environment
    | ExecutorAdded
    | ExecutorRemoved
    | StageSubmitted
    | StageCompleted
    | JobEnd
    | TaskEnd
)
_decode = msgspec.json.Decoder(_EVENTS).decode
_DATABRICKS = b'{"Event":"DBCEventLoggingListenerMetadata"'  # the first event of a Databricks log
_TASK_END = b'{"Event":"SparkListenerTaskEnd"'
_WANTED = tuple(b'{"Event":"%s"' % e.__struct_config__.tag.encode() for e in get_args(_EVENTS))
# One row per successful task: run time, the Stage fields that are sums over tasks, then peak memory.
_SUMS = (
    "cpu_s",
    "fetch_wait_s",
    "gc_s",
    "input_bytes",
    "shuffle_read_bytes",
    "shuffle_write_bytes",
    "output_bytes",
    "spill_memory_bytes",
    "spill_disk_bytes",
)
_WIDTH = len(_SUMS) + 4  # run time, the sums, peak memory, then launch time and executor
MIN_BYTES_PER_RECORD = 0.1  # fewer input bytes per record read than this: the input metrics are under-reported


def find_logs(paths) -> tuple[list[list[Path]], list[tuple[Path, str]]]:
    """Each event log as its files in read order, plus the paths skipped and why."""
    logs, skipped = [], []

    def visit(p: Path) -> None:
        if not p.exists():
            return skipped.append((p, "no such file or directory"))
        if p.name.startswith("."):
            return
        if p.is_dir() and p.name.startswith("eventlog_v2_"):  # rolling log: events_1_<app>, events_2_<app>, ...
            if any(f.name.startswith("appstatus") and f.suffix == ".inprogress" for f in p.iterdir()):
                skipped.append((p, "still running"))
            else:
                logs.append(sorted(p.glob("events_*"), key=lambda f: int(f.name.split("_")[1])))
        elif p.is_dir():
            for child in sorted(p.iterdir()):
                visit(child)
        elif p.suffix == ".inprogress":
            skipped.append((p, "still running"))
        elif p.suffix in ("", ".zstd", ".zst"):
            logs.append([p])
        else:
            skipped.append((p, "not a plain or zstd event log"))

    for path in paths:
        visit(Path(path))
    return logs, skipped


def _lines(files):
    """Every line of a log's files in order, decompressing zstd ones."""
    for path in files:
        with open(path, "rb") as f:
            if path.suffix in (".zstd", ".zst"):
                try:
                    yield from io.BufferedReader(zstandard.ZstdDecompressor().stream_reader(f, read_across_frames=True))
                except zstandard.ZstdError as e:  # a corrupt archive is one unusable log, not the end of the batch
                    raise ValueError(f"not a readable zstd archive ({e})") from e
            else:
                yield from f


@dataclass(slots=True)
class _Log:
    """What one application's event log says, added up event by event."""

    version: str = ""
    app: AppStart | None = None
    end: int | None = None
    props: dict[str, str] = field(default_factory=dict)
    executors: dict[str, ExecutorInfo] = field(default_factory=dict)
    running: set[str] = field(default_factory=set)
    peak: int = 0  # the most executors running at once
    open_stages: dict[tuple, StageInfo] = field(default_factory=dict)  # submitted, not completed
    rows: dict[tuple, array] = field(default_factory=dict)  # task rows of each stage that hasn't completed
    executor_index: dict[str, int] = field(default_factory=dict)  # in the order of their first task
    stages: list[Stage] = field(default_factory=list)
    intervals: list[tuple[int, int]] = field(default_factory=list)  # each completed stage's start and end
    stage_failures: list[str] = field(default_factory=list)
    records: int = 0  # input records read
    failed_jobs: int = 0
    bad_times: int = 0  # ends before their start
    undecodable: int = 0
    lost_tasks: int = 0  # undecodable task ends

    def add(self, ev) -> None:
        match ev:
            case TaskEnd():
                if ev.Task_End_Reason.Reason == "Success" and ev.Task_Metrics:
                    self._add_task(ev, ev.Task_Info, ev.Task_Metrics)
            case StageSubmitted():
                self.open_stages[_key(ev.Stage_Info)] = ev.Stage_Info
            case StageCompleted():
                self._complete(ev.Stage_Info)
            case JobEnd():
                self.failed_jobs += ev.Job_Result.Result != "JobSucceeded"
            case ExecutorAdded():  # dynamic allocation adds and removes executors: keep the most running at once
                self.executors[ev.Executor_ID] = ev.Executor_Info
                self.running.add(ev.Executor_ID)
                self.peak = max(self.peak, len(self.running - {"driver"}))
            case ExecutorRemoved():
                self.running.discard(ev.Executor_ID)
            case Environment():
                self.props = ev.Spark_Properties
            case AppStart():
                self.app = ev
            case AppEnd():
                self.end = ev.Timestamp
            case LogStart():
                self.version = ev.Spark_Version

    def _add_task(self, ev: TaskEnd, task: TaskInfo, metrics: Metrics) -> None:
        self.bad_times += task.Finish_Time < task.Launch_Time
        self.records += metrics.Input_Metrics.Records_Read
        executor = self.executor_index.setdefault(task.Executor_ID, len(self.executor_index))
        rows = self.rows.setdefault((ev.Stage_ID, ev.Stage_Attempt_ID), array("d"))
        rows.extend(_row(metrics) + (task.Launch_Time, executor))

    def _complete(self, si: StageInfo) -> None:
        self.open_stages.pop(_key(si), None)
        cores = [self.executors[e].Total_Cores if e in self.executors else 1 for e in self.executor_index]
        stage = _stage(si, self.rows.pop(_key(si), array("d")), cores)
        self.stages.append(stage)
        self.intervals.append((si.Submission_Time, si.Completion_Time))
        self.bad_times += si.Completion_Time < si.Submission_Time
        if si.Failure_Reason:
            self.stage_failures.append(f"stage {stage.id} failed: {si.Failure_Reason.splitlines()[0][:120]}")

    def task_counts(self) -> tuple[int, int]:
        """Tasks planned and done, those of stages that never completed included and those of failed attempts not."""
        finished = [s for s in self.stages if not s.failed]
        planned = sum(s.tasks for s in finished) + sum(si.Number_of_Tasks for si in self.open_stages.values())
        done = sum(min(s.tasks_done, s.tasks) for s in finished)
        return planned, done + sum(len(self.rows.get(k, ())) // _WIDTH for k in self.open_stages)


_key = lambda si: (si.Stage_ID, si.Stage_Attempt_ID)


def _read(files: list[Path]) -> _Log:
    """Add up a log's wanted events; the other lines, SQL text and plans among them, are never decoded."""
    log = _Log()
    for line in _lines(files):
        if line.startswith(_WANTED):
            try:
                log.add(_decode(line))
            except msgspec.DecodeError:
                log.undecodable += 1
                log.lost_tasks += line.startswith(_TASK_END)
        elif line.startswith(_DATABRICKS):
            raise ValueError("a Databricks log, which Tula doesn't support yet: it never says how the run ended")
    return log


def collect(files: list[Path], instance_type: str | None = None) -> WorkloadProfile:
    """Read one application's event log, given as its files in order, into a WorkloadProfile."""
    log = _read(files)
    app, end, stages = log.app, log.end, log.stages
    if app is None:
        raise ValueError("not a Spark event log: no application-start event")
    planned, done = log.task_counts()
    if end and log.lost_tasks and planned and not done:  # a log cut in its first task is a crash, not an old version
        raise ValueError(
            f"no task event could be read: Spark {log.version or '(version not logged)'} writes them without a metric "
            "Tula needs. Tula supports logs from Spark 3.5 and 4"
        )

    stages.sort(key=lambda s: [int(x) for x in s.id.split(".")])  # completion order varies between runs
    input_bytes = sum(s.input_bytes for s in stages)
    last = end or max((b for _, b in log.intervals), default=app.Timestamp)
    return WorkloadProfile(
        job=app.App_Name,
        # A restarted driver keeps its application id. Name later attempts as Spark names their logs.
        app_id=app.App_ID if app.App_Attempt_ID == "1" else f"{app.App_ID}_{app.App_Attempt_ID}",
        engine_version=log.version,
        started_at=datetime.fromtimestamp(app.Timestamp / 1e3, UTC).isoformat(timespec="seconds"),
        runtime_s=(last - app.Timestamp) / 1e3,
        # An aborted application still logs its end, and a short runtime that would pass for a fast one.
        completeness=(done / planned if planned else 1.0) if end and not log.failed_jobs else 0.0,
        uncovered_s=_uncovered(app.Timestamp, last, log.intervals),
        problems=log.stage_failures + _problems(log, planned, done, input_bytes),
        config=_config(log.props, log.executors, log.peak, instance_type),
        input_bytes=input_bytes,
        stages=stages,
        extensions={"spark": _kept_settings(log.props)},
    )


def _problems(log: _Log, planned: int, done: int, input_bytes: float) -> list[str]:
    """What makes the log incomplete or its numbers doubtful."""
    per_record = input_bytes / max(log.records, 1)
    checks = [
        (log.end is None, "no application-end event: the application crashed or the log was cut short"),
        (
            log.failed_jobs,
            f"{log.failed_jobs} Spark job(s) failed: the application aborted, or went on without their results",
        ),
        (log.open_stages, f"{len(log.open_stages)} stage(s) never completed"),
        (done < planned, f"{planned - done} of {planned} tasks missing: events dropped from the listener queue?"),
        (log.bad_times, f"{log.bad_times} task or stage end time(s) before the start time"),
        (log.undecodable, f"{log.undecodable} event(s) could not be decoded"),
        (
            log.records and 0 < per_record < MIN_BYTES_PER_RECORD,
            (
                f"input bytes look under-reported ({per_record:.2f} bytes per record read): shuffle ratio, workload "
                "class and work per GB are unreliable"
            ),
        ),
    ]
    return [message for failed, message in checks if failed]


def _kept_settings(props: dict[str, str]) -> dict:
    """The Spark settings the model reads, with Spark's default for any the log doesn't set: the only settings a
    profile keeps."""
    flag = lambda key, default: props.get(key, default).lower() == "true"
    size = lambda key, default: _bytes(props.get(key, str(default)))
    adaptive = flag("spark.sql.adaptive.enabled", "true")
    gpu = (  # the RAPIDS plugin, unless it is off or only explains what it would run
        "com.nvidia.spark.SQLPlugin" in props.get("spark.plugins", "")
        and flag("spark.rapids.sql.enabled", "true")
        and props.get("spark.rapids.sql.mode", "").lower() != "explainonly"
    )
    return {
        "coalesce": adaptive and flag("spark.sql.adaptive.coalescePartitions.enabled", "true"),
        "parallelism_first": flag("spark.sql.adaptive.coalescePartitions.parallelismFirst", "true"),
        "dynamic_allocation": flag("spark.dynamicAllocation.enabled", "false"),
        "shuffle_partitions": int(props.get("spark.sql.shuffle.partitions", DEFAULTS["shuffle_partitions"])),
        "open_cost_bytes": size("spark.sql.files.openCostInBytes", DEFAULTS["open_cost_bytes"]),
        "min_partition_bytes": size(
            "spark.sql.adaptive.coalescePartitions.minPartitionSize", DEFAULTS["min_partition_bytes"]
        ),
        "memory_fraction": float(props.get("spark.memory.fraction", DEFAULTS["memory_fraction"])),
    } | ({"gpu": True} if gpu else {})


def _row(m: Metrics) -> tuple:
    """A successful task's metrics as one row: its run time, then the `_SUMS` in order, then its peak memory."""
    r = m.Shuffle_Read_Metrics
    return (
        m.Executor_Run_Time / 1e3,
        m.Executor_CPU_Time / 1e9,
        r.Fetch_Wait_Time / 1e3,
        m.JVM_GC_Time / 1e3,
        m.Input_Metrics.Bytes_Read,
        r.Remote_Bytes_Read + r.Local_Bytes_Read,
        m.Shuffle_Write_Metrics.Shuffle_Bytes_Written,
        m.Output_Metrics.Bytes_Written,
        m.Memory_Bytes_Spilled,
        m.Disk_Bytes_Spilled,
        m.Peak_Execution_Memory,
    )


def _stage(si: StageInfo, buffer: array, cores: list[int]) -> Stage:
    """Reduce a stage attempt's task rows to totals and quantiles; the rows are then dropped."""
    rows = np.frombuffer(buffer, dtype=np.float64).reshape(-1, _WIDTH)
    run, size, n = rows[:, 0], rows[:, 4] + rows[:, 5], len(rows)
    quantiles = lambda x, q: np.quantile(x, q).tolist() if n else [0.0] * len(q)
    mean = size.mean() if n else 0.0
    return Stage(
        id=str(si.Stage_ID) + (f".{si.Stage_Attempt_ID}" if si.Stage_Attempt_ID else ""),
        parents=[str(p) for p in sorted(si.Parent_IDs)],
        tasks=si.Number_of_Tasks,
        tasks_done=n,
        failed=bool(si.Failure_Reason),
        duration_s=max(si.Completion_Time - si.Submission_Time, 0) / 1e3,
        task_time_s=quantiles(run, [0.5, 0.95, 1.0]) + [float(run.sum())],
        **dict(zip(_SUMS, rows[:, 1 : len(_SUMS) + 1].sum(axis=0).tolist())),
        peak_memory_max_bytes=quantiles(rows[:, len(_SUMS) + 1], [1.0])[0],
        size_deciles=(np.quantile(size, np.linspace(0, 1, 11)) / mean).tolist() if mean else [],
        first_wave_s=_first_wave(run, size, *rows[:, -2:].T, cores),
    )


def _first_wave(run: np.ndarray, size: np.ndarray, launch: np.ndarray, executor: np.ndarray, cores: list[int]) -> float:
    """Extra run time of each executor's first wave (the first task on each of its cores) over the median of the
    stage's later tasks. Every executor pays it once per stage, mostly JIT compilation. A task
    over 5x the median size is a hot partition, Spark's skew rule: its time is its data's, not warm-up."""
    first = np.zeros(len(run), bool)
    for e in np.unique(executor):
        on = np.flatnonzero(executor == e)
        first[on[np.argsort(launch[on], kind="stable")[: cores[int(e)]]]] = True
    later = ~first
    if later.sum() < 3:
        return 0.0
    cool = size <= SKEW_FACTOR * np.median(size)
    return float(np.clip(run[first & cool] - np.median(run[later]), 0, None).sum())


def _uncovered(start: int, end: int, intervals: list[tuple[int, int]]) -> float:
    """Seconds of the application that no stage covers."""
    covered, reach = 0, start
    for a, b in sorted(intervals):
        lo, hi = max(a, reach), min(b, end)
        covered += max(hi - lo, 0)
        reach = max(reach, hi)
    return max(end - start - covered, 0) / 1e3


def _bytes(value: str, unit: str = "") -> float:
    """Spark sizes such as 52g, 4096m or 128MB. A bare number is in `unit` (k, m, g, ...) or bytes."""
    if not (m := re.fullmatch(r"([\d.]+)\s*([kmgtp]?)i?b?", value.strip().lower())):
        raise ValueError(f"unreadable Spark size {value!r}")
    number, suffix = m.groups()
    return float(number) * 1024 ** " kmgtp".index(suffix or unit or " ")


def _config(props: dict[str, str], executors: dict[str, ExecutorInfo], peak: int, instance_type: str | None) -> Config:
    """The run's executor layout and partition settings, with Spark's defaults for any setting the log doesn't hold."""
    ex = [e for k, e in executors.items() if k != "driver"] or list(executors.values())  # local mode: driver runs tasks
    hosts = len({e.Host for e in ex}) or 1
    memory = _bytes(props.get("spark.executor.memory", "1g"), "m")
    if "spark.executor.memoryOverhead" in props:
        overhead = _bytes(props["spark.executor.memoryOverhead"], "m")
    else:
        factor = float(props.get("spark.executor.memoryOverheadFactor", DEFAULTS["overhead_factor"]))
        overhead = max(MIN_OVERHEAD, factor * memory)
    return Config(
        instance_type=instance_type,
        workers=hosts,
        executors_per_node=round((peak or len(ex)) / hosts),
        cores_per_executor=max((e.Total_Cores for e in ex), default=0),
        executor_memory_gib=memory / 2**30,
        overhead_gib=overhead / 2**30,
        input_split_bytes=int(_bytes(props.get("spark.sql.files.maxPartitionBytes", "128m"))),
        shuffle_partition_bytes=int(_bytes(props.get("spark.sql.adaptive.advisoryPartitionSizeInBytes", "64m"))),
    )


def settings(c: Config) -> str:
    """The Spark settings that give Config c, for a person or CI to apply. Tula never applies them itself."""
    return (
        f"spark.dynamicAllocation.enabled=false spark.executor.instances={c.workers * c.executors_per_node} "
        f"spark.executor.cores={c.cores_per_executor} spark.executor.memory={round(c.executor_memory_gib * 1024)}m "
        f"spark.sql.files.maxPartitionBytes={c.input_split_bytes >> 20}m "
        f"spark.sql.adaptive.advisoryPartitionSizeInBytes={c.shuffle_partition_bytes >> 20}m"
    )


class SparkCollector:
    """First-party collector plugin: Spark event logs on local disk."""

    find = staticmethod(find_logs)
    collect = staticmethod(collect)


class SparkAdapter:
    """First-party engine adapter: Spark's settings, and the runtime model with Spark's task-count rules."""

    engine = "spark"
    settings = staticmethod(settings)

    runtime = staticmethod(runtime)
