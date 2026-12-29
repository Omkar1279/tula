"""Spark event logs -> WorkloadProfile.

Streams each log and decodes only the events and fields Tula uses. Other lines, such as SQL-plan events that
can run to megabytes, are skipped by their first bytes without being decoded: Spark writes "Event" first.
"""

import io
import re
import sys
from array import array
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import get_args

import msgspec
import numpy as np
import zstandard

from .schema import DEFAULTS, MIN_OVERHEAD, SKEW_FACTOR, Config, Stage, WorkloadProfile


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
    Task_ID: int | None = None  # 0, 1, 2, ... over the whole application; None in a sanitized log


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
    Timestamp: int
    Executor_ID: str
    Executor_Info: ExecutorInfo


class ExecutorRemoved(_Event, tag="SparkListenerExecutorRemoved"):
    Timestamp: int
    Executor_ID: str
    Removed_Reason: str = ""


class StageSubmitted(_Event, tag="SparkListenerStageSubmitted"):
    Stage_Info: StageInfo


class StageCompleted(_Event, tag="SparkListenerStageCompleted"):
    Stage_Info: StageInfo


class JobResult(_S):
    Result: str


class JobStart(_Event, tag="SparkListenerJobStart"):
    Job_ID: int
    Stage_IDs: list[int] = []  # every stage it may need; Spark skips those whose output it still has


class JobEnd(_Event, tag="SparkListenerJobEnd"):
    Job_ID: int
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
    | JobStart
    | JobEnd
    | TaskEnd
)
_decode = msgspec.json.Decoder(_EVENTS).decode
_EVENT = b'{"Event":"'  # how Spark starts every line
_SPACED = re.compile(rb'\s*\{\s*"Event"\s*:\s*"')  # the same from a tool that rewrote the log, as to redact it
_DATABRICKS = b'{"Event":"DBCEventLoggingListenerMetadata"'  # the first event of a Databricks log
_STREAMING = b'{"Event":"org.apache.spark.sql.streaming.StreamingQueryListener$QueryStartedEvent"'
_QUERY_END = b'{"Event":"org.apache.spark.sql.execution.ui.SparkListenerSQLExecutionEnd"'
_QUERY_ERROR = re.compile(rb'"errorMessage"\s*:\s*"[^"]')  # that there is one: its text can hold SQL
_TASK_START = b'{"Event":"SparkListenerTaskStart"'  # counted, not decoded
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
RUN_TIME_SLACK_MS = 1000  # a task's run time and its start and end come from two machines' clocks
WASTED = 0.05  # report failed and killed attempts from this share of the task time
# Why an executor went, by the words in Spark's reason, in Tula's own: Spark's names hosts. None: released, not lost.
_LOSSES = (
    ("^$|killed by driver|scale down|explicit termination request", None),
    ("No space left", "no disk space left"),
    ("preempt", "preempted, or another YARN event"),
    (r"(?i)memory|exit.*\b(?:137|143)\b", "killed by the cluster, often for using too much memory"),
    ("", "the driver's log says why"),
)
# A layout is uneven when workers x executors per worker is off from the peak by more than this share: the error allowed
# in a forecast. One executor short of ten isn't: it was lost, or the driver runs on its worker.
UNEVEN = 0.1
# A stage's longest task is a long one from this many times the median task.
LONG_TASK = 5
# Two settings Spark takes from the cluster's size unless they are set, or one of the settings beside them is. On a
# smaller cluster they would change how many tasks there are.
SIZED_BY_CLUSTER = {
    "spark.sql.files.minPartitionNum": ("spark.sql.leafNodeDefaultParallelism", "spark.default.parallelism"),
    "spark.sql.adaptive.coalescePartitions.minPartitionNum": ("spark.default.parallelism",),
}
# How many executors dynamic allocation starts with: the largest of these, as in Spark's
# getDynamicAllocationInitialExecutors.
STARTING = (
    "spark.executor.instances",
    "spark.dynamicAllocation.initialExecutors",
    "spark.dynamicAllocation.minExecutors",
)


def find_logs(paths) -> tuple[list[list[Path]], list[tuple[Path, str]]]:
    """Each event log as its files in read order, plus the paths skipped and why."""
    logs, skipped = [], []
    unfinished = (
        "still running, or its driver was killed. If it was killed, take .inprogress off the end of the file's name and "
        "read it again"
    )

    def visit(p: Path) -> None:
        if not p.exists():
            return skipped.append((p, "no such file or directory"))
        if p.is_dir() and p.name.startswith("eventlog_v2_"):  # rolling log: events_1_<app>, events_2_<app>, ...
            parts = sorted((f for f in p.iterdir() if re.match(r"events_\d+_", f.name)), key=_part)
            if any(f.name.startswith("appstatus") and f.suffix == ".inprogress" for f in p.iterdir()):
                skipped.append((p, unfinished))
            elif why := _parts_gone(parts):
                skipped.append((p, why))
            else:
                logs.append(parts)
        elif p.is_dir():
            for child in sorted(p.iterdir()):
                if not child.name.startswith("."):
                    look(child)
        elif p.suffix == ".inprogress":
            skipped.append((p, unfinished))
        elif p.suffix in ("", ".zstd", ".zst"):
            logs.append([p])
        else:
            skipped.append((p, "not a plain or zstd event log"))

    def look(p: Path) -> None:
        try:
            visit(p)
        except OSError as error:  # one folder that can't be opened doesn't stop the others
            skipped.append((p, error.strerror or str(error)))

    for path in paths:
        look(Path(path))
    return logs, skipped


_part = lambda f: int(f.name.split("_")[1])


def _parts_gone(parts: list[Path]) -> str | None:
    """Why a rolling log's files, in order, aren't all of it."""
    if not parts:
        return "this rolling log has no events file"
    if any(f.suffix == ".compact" for f in parts):
        return (
            "Spark compacted this log, which drops the events of finished jobs: raise "
            "spark.history.fs.eventLog.rolling.maxFilesToRetain to keep them"
        )
    gone = set(range(1, _part(parts[-1]) + 1)) - set(map(_part, parts))
    return f"part {min(gone)} of this rolling log is missing" if gone else None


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
    applications: int = 0
    end: int | None = None
    props: dict[str, str] = field(default_factory=dict)
    executors: dict[str, ExecutorInfo] = field(default_factory=dict)
    slot_changes: list[tuple[int, int]] = field(default_factory=list)  # when executors came and went, and their cores
    running: set[str] = field(default_factory=set)
    counts: list[tuple[int, int]] = field(default_factory=list)  # each change: when, and the executors then running
    peak: int = 0  # the most executors running at once
    first_launch: int = sys.maxsize  # of any successful task
    last_finish: int = 0
    losses: list[tuple[int, str]] = field(default_factory=list)  # when an executor was lost, and why
    started_tasks: int = 0  # attempts
    task_ids: set[int] = field(default_factory=set)  # of every attempt that ended
    repeats: int = 0  # task ends and stage completions the log already had
    task_ms: int = 0  # every attempt, start to end
    wasted_ms: int = 0  # the attempts that didn't succeed
    open_jobs: dict[int, int | None] = field(default_factory=dict)  # each job that hasn't ended, and its last stage
    last_stages: set[int] = field(default_factory=set)  # of the jobs that succeeded: Spark never skips these
    open_stages: dict[tuple, StageInfo] = field(default_factory=dict)  # submitted, not completed
    completed: set[tuple] = field(default_factory=set)
    rows: dict[tuple, array] = field(default_factory=dict)  # task rows of each stage that hasn't completed
    attempts: dict[tuple, array] = field(default_factory=dict)  # each stage's attempts: launch, finish, ...
    executor_index: dict[str, int] = field(default_factory=dict)  # in the order of their first task
    stages: list[Stage] = field(default_factory=list)
    spans: list[tuple[tuple, int, int, int]] = field(default_factory=list)  # each completed stage: start, end, tasks
    stage_failures: list[str] = field(default_factory=list)
    records: int = 0  # input records read
    failed_jobs: int = 0
    failed_queries: int = 0
    streaming: bool = False
    bad_times: int = 0  # ends before their start, and tasks that ran for longer than they were up
    unreadable: int = 0  # lines that aren't an event, or not one Tula can decode
    lost_tasks: int = 0  # undecodable task ends

    def add(self, ev) -> None:
        match ev:
            case TaskEnd():
                self._end_attempt((ev.Stage_ID, ev.Stage_Attempt_ID), ev.Task_Info, ev.Task_End_Reason.Reason)
                if ev.Task_End_Reason.Reason == "Success" and ev.Task_Metrics:
                    self._add_task(ev, ev.Task_Info, ev.Task_Metrics)
            case StageSubmitted():
                self.open_stages[_key(ev.Stage_Info)] = ev.Stage_Info
            case StageCompleted():
                self._complete(ev.Stage_Info)
            case JobStart():
                self.open_jobs[ev.Job_ID] = max(ev.Stage_IDs, default=None)
            case JobEnd():
                last = self.open_jobs.pop(ev.Job_ID, None)
                if ev.Job_Result.Result != "JobSucceeded":
                    self.failed_jobs += 1
                elif last is not None:
                    self.last_stages.add(last)
            case ExecutorAdded():
                if ev.Executor_ID not in self.running:
                    self.slot_changes.append((ev.Timestamp, ev.Executor_Info.Total_Cores))
                self.executors[ev.Executor_ID] = ev.Executor_Info
                self.running.add(ev.Executor_ID)
                self._count(ev.Timestamp)
            case ExecutorRemoved():
                if ev.Executor_ID in self.running:
                    self.slot_changes.append((ev.Timestamp, -self.executors[ev.Executor_ID].Total_Cores))
                self.running.discard(ev.Executor_ID)
                self._count(ev.Timestamp)
                if why := next(why for words, why in _LOSSES if re.search(words, ev.Removed_Reason)):
                    self.losses.append((ev.Timestamp, why))
            case Environment():
                self.props = ev.Spark_Properties
            case AppStart():
                self.app = ev
                self.applications += 1
            case AppEnd():
                self.end = ev.Timestamp
            case LogStart():
                self.version = ev.Spark_Version

    def _count(self, at: int) -> None:
        """Dynamic allocation adds and removes executors: keep the most running at once, and when the count changed."""
        n = len(self.running - {"driver"})
        self.counts.append((at, n))
        self.peak = max(self.peak, n)

    def _end_attempt(self, stage: tuple, task: TaskInfo, reason: str) -> None:
        took = max(task.Finish_Time - task.Launch_Time, 0)
        self.wasted_ms += 0 if reason == "Success" else took
        if reason == "Resubmitted":  # a second end, for a finished task whose output was lost with its executor
            return
        self.task_ms += took
        self.attempts.setdefault(stage, array("q")).extend((task.Launch_Time, task.Finish_Time))
        if task.Task_ID is not None:
            self.repeats += task.Task_ID in self.task_ids
            self.task_ids.add(task.Task_ID)

    def _add_task(self, ev: TaskEnd, task: TaskInfo, metrics: Metrics) -> None:
        took, ran = task.Finish_Time - task.Launch_Time, metrics.Executor_Run_Time
        self.bad_times += took < 0 or not 0 <= ran <= took + RUN_TIME_SLACK_MS
        self.first_launch = min(self.first_launch, task.Launch_Time)
        self.last_finish = max(self.last_finish, task.Finish_Time)
        self.records += metrics.Input_Metrics.Records_Read
        executor = self.executor_index.setdefault(task.Executor_ID, len(self.executor_index))
        rows = self.rows.setdefault((ev.Stage_ID, ev.Stage_Attempt_ID), array("d"))
        rows.extend(_row(metrics) + (task.Launch_Time, executor))

    def _complete(self, si: StageInfo) -> None:
        self.open_stages.pop(_key(si), None)
        self.repeats += _key(si) in self.completed
        self.completed.add(_key(si))
        cores = [self.executors[e].Total_Cores if e in self.executors else 1 for e in self.executor_index]
        stage = _stage(si, self.rows.pop(_key(si), array("d")), cores)
        self.stages.append(stage)
        self.spans.append((_key(si), si.Submission_Time, si.Completion_Time, si.Number_of_Tasks))
        self.bad_times += si.Completion_Time < si.Submission_Time
        if si.Failure_Reason:
            self.stage_failures.append(f"stage {stage.id} failed")  # Spark's reason can name hosts and data

    def executor_use(self) -> dict:
        """The executors running from the first task's start to the last one's end: how many at each, the peak and the
        seconds it took to reach, and the slot-time they gave as a share of the peak's."""
        first, last = self.first_launch, self.last_finish
        if not self.peak or last <= first:
            return {}
        within = lambda t: min(max(t, first), last)
        running_at = lambda t: next((n for at, n in reversed(self.counts) if at <= t), 0)
        changes = pairwise([*self.counts, (last, 0)])
        up = sum(n * (within(end) - within(start)) for (start, n), (end, _) in changes)
        return {
            "first": running_at(first),
            "peak": self.peak,
            "full_s": (within(next(at for at, n in self.counts if n == self.peak)) - first) / 1e3,
            "last": running_at(last),
            "share": up / (self.peak * (last - first)),
        }

    def slot_time(self) -> dict[str, float]:
        """The share of slot time that was busy, and that sat idle for each cause, until the application ended. An idle
        slot counts for the first cause that fits: no stage running, tasks that haven't started, one long task, fewer
        tasks than slots, else the last tasks of a stage finishing."""
        if not self.slot_changes or not self.spans or not self.end:
            return {}
        # Each quantity as its changes over time: slots up, tasks running, and of the stages running how many there are,
        # how many have tasks still to start, how many have one long task, and how many tasks they have.
        slots, running, live, waiting, long, planned = ([] for _ in range(6))
        slots.append(np.array(self.slot_changes, np.int64).T)
        for key, start, end, tasks in self.spans:
            launch, finish = np.array(self.attempts.get(key, ()), np.int64).reshape(-1, 2).T
            running += [(launch, np.ones(len(launch))), (finish, -np.ones(len(finish)))]
            all_started = min(np.sort(launch)[tasks - 1], end) if 0 < tasks <= len(launch) else end
            took = finish - launch
            is_long = len(took) > 1 and took.max() > LONG_TASK * np.median(took)
            live.append(([start, end], [1, -1]))
            waiting.append(([start, max(all_started, start)], [1, -1]))
            long.append(([start, end], [is_long, -int(is_long)]))
            planned.append(([start, end], [tasks, -tasks]))
        series = [
            [np.concatenate(part) for part in zip(*moves)] for moves in (slots, running, live, waiting, long, planned)
        ]
        times = np.unique(np.clip(np.concatenate([at for at, _ in series] + [[self.end]]), None, self.end))
        value = lambda at, change: np.cumsum(
            np.bincount(np.searchsorted(times, np.minimum(at, self.end)), change, len(times))
        )[:-1]
        up, busy, live, waiting, long, planned = (value(at, change).round() for at, change in series)
        busy, seconds = np.minimum(busy, up), np.diff(times) / 1e3
        causes = [
            ("driver", live == 0),
            ("waiting", waiting > 0),
            ("long", long > 0),
            ("few", planned < up),
            ("tail", True),
        ]
        spent, left = {"busy": float(busy @ seconds)}, (up - busy) * seconds
        for name, fits in causes:
            spent[name] = float(np.sum(left, where=fits))
            left = np.where(fits, 0, left)
        total = sum(spent.values())
        return {name: round(x / total, 4) for name, x in spent.items()} if total else {}

    @property
    def ending(self) -> str:
        """How the run ended. A log with no end is a crash, or a log cut short."""
        if self.failed_jobs or self.failed_queries:
            return "failed"
        return "finished" if self.end else "cut"

    def task_counts(self) -> tuple[int, int]:
        """Tasks planned and done, those of stages that never completed included and those of failed attempts not. A gap
        in the tasks' numbers is a task of a stage the log lost, planned too, unless the log has its start: then the
        application stopped before a killed copy of a task did."""
        finished = [s for s in self.stages if not s.failed]
        planned = sum(s.tasks for s in finished) + sum(si.Number_of_Tasks for si in self.open_stages.values())
        done = sum(min(s.tasks_done, s.tasks) for s in finished)
        done += sum(len(self.rows.get(k, ())) // _WIDTH for k in self.open_stages)
        lost = max(self.task_ids, default=-1) + 1 - max(len(self.task_ids), self.started_tasks)
        return max(planned, done + lost), done

    def faults(self, planned: int, done: int) -> list[str]:
        """Why the log can't be trusted, or holds nothing Tula can forecast: such a run is stored and never used."""
        unfinished = self.open_stages.keys() | self.rows.keys() - self.completed
        unknown = self.executor_index.keys() - self.executors.keys()
        no_last_stage = self.last_stages - {stage for stage, _ in self.completed}
        checks = [
            (self.end is None, "no application-end event: the application crashed or the log was cut short"),
            (self.unreadable, f"{self.unreadable} event(s) could not be read"),
            (not self.version, "no log-start event: the Spark version is unknown"),
            (not self.props, "no settings event: memory and partition sizes would be guesses"),
            (self.applications > 1, f"{self.applications} applications in one log"),
            (self.repeats, f"{self.repeats} event(s) repeated: is part of the log in it twice?"),
            (
                self.failed_jobs,
                f"{self.failed_jobs} Spark job(s) failed: the application aborted, or went on without their results",
            ),
            (
                self.failed_queries,
                f"{self.failed_queries} SQL query(s) failed: the application aborted, or went on without their results",
            ),
            (self.end and self.open_jobs, f"{len(self.open_jobs)} Spark job(s) never ended"),
            (no_last_stage, f"{len(no_last_stage)} Spark job(s) succeeded without their last stage in the log"),
            (unfinished, f"{len(unfinished)} stage(s) never completed"),
            (not planned, "no task ran: there is nothing to forecast"),
            (
                done and not any(s.task_time_s[3] for s in self.stages),
                "the tasks took no time at all, by their metrics",
            ),
            (self.end and self.end < self.last_finish, "the application ends before its last task does"),
            (
                self.bad_times,
                f"{self.bad_times} impossible time(s): an end before its start, or a task running for longer than it lasted",
            ),
            (unknown, f"{len(unknown)} executor(s) ran tasks but were never added: the layout is unknown"),
            (
                len({e.Total_Cores for e in self.executors.values()}) > 1,
                "executors of different sizes: no one layout describes them",
            ),
            (self.streaming, "a streaming query: Tula forecasts batch jobs only"),
        ]
        return [message for failed, message in checks if failed]

    def doubts(self, planned: int, done: int, input_bytes: float) -> list[str]:
        """What went wrong in a run that can still be used, or makes one of its numbers doubtful."""
        per_record = input_bytes / max(self.records, 1)
        lost = Counter(why for at, why in self.losses if at < self.last_finish)  # later, the application was closing
        wasted = self.wasted_ms / max(self.task_ms, 1)
        checks = [
            (
                done < planned,
                f"{planned - done} of {planned} tasks missing, perhaps because Spark dropped events when it was busy",
            ),
            (
                lost,
                f"{lost.total()} executor(s) lost while tasks ran: "
                + "; ".join(f"{n} × {why}" for why, n in lost.most_common()),
            ),
            (wasted > WASTED, f"{wasted:.0%} of the task time went to attempts that failed or were killed"),
            (
                self.records and 0 < per_record < MIN_BYTES_PER_RECORD,
                (
                    f"input bytes look under-reported ({per_record:.2f} bytes per record read): shuffle ratio, workload "
                    "class and work per GB are unreliable"
                ),
            ),
        ]
        return [message for found, message in checks if found]


_key = lambda si: (si.Stage_ID, si.Stage_Attempt_ID)


def _read(files: list[Path]) -> _Log:
    """Add up a log's wanted events; the other lines, SQL text and plans among them, are never decoded."""
    log = _Log()
    for line in _lines(files):
        if not line.startswith(_EVENT):
            if not (spaced := _SPACED.match(line)):
                log.unreadable += not line.isspace()
                continue
            line = _EVENT + line[spaced.end() :]
        if line.startswith(_WANTED):
            try:
                log.add(_decode(line))
            except msgspec.DecodeError:
                log.unreadable += 1
                log.lost_tasks += line.startswith(_TASK_END)
        elif line.startswith(_TASK_START):
            log.started_tasks += 1
        elif line.startswith(_QUERY_END):
            log.failed_queries += bool(_QUERY_ERROR.search(line))
        elif line.startswith(_STREAMING):
            log.streaming = True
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
    faults = log.faults(planned, done)
    if end and log.lost_tasks and planned and not done:  # a log cut in its first task is a crash, not an old version
        raise ValueError(
            f"no task event could be read: Spark {log.version or '(version not logged)'} writes them without a metric "
            "Tula needs. Tula supports logs from Spark 3.5 and 4"
        )

    stages.sort(key=lambda s: [int(x) for x in s.id.split(".")])  # completion order varies between runs
    input_bytes = sum(s.input_bytes for s in stages)
    last = end or max((b for _, _, b, _ in log.spans), default=app.Timestamp)
    config, kept = _config(log.props, log.executors, log.peak, instance_type), _kept_settings(log.props)
    if kept["dynamic_allocation"]:
        kept["executors"] = log.executor_use()
    else:
        kept["partitions"] = _partitions(log.props, config, kept)
    # The executors asked for, when the log can show fewer: it crashed while starting, or it used only some.
    count = "spark.dynamicAllocation.maxExecutors" if kept["dynamic_allocation"] else "spark.executor.instances"
    if count in log.props and (kept["dynamic_allocation"] or log.ending != "finished"):
        kept["asked"] = int(_number(log.props, count, 0))
    layout = config.workers * config.executors_per_node
    if log.peak and abs(layout - log.peak) > UNEVEN * layout:
        kept["uneven"] = log.peak
    return WorkloadProfile(
        job=app.App_Name,
        # A restarted driver keeps its application id. Name later attempts as Spark names their logs.
        app_id=app.App_ID if app.App_Attempt_ID == "1" else f"{app.App_ID}_{app.App_Attempt_ID}",
        engine_version=log.version,
        started_at=datetime.fromtimestamp(app.Timestamp / 1e3, UTC).isoformat(timespec="seconds"),
        runtime_s=(last - app.Timestamp) / 1e3,
        # An aborted application, among others, still logs its end, and a short runtime that would pass for a fast one.
        completeness=0.0 if faults else done / planned,
        uncovered_s=_uncovered(app.Timestamp, last, [(a, b) for _, a, b, _ in log.spans]),
        problems=log.stage_failures + faults + log.doubts(planned, done, input_bytes),
        config=config,
        input_bytes=input_bytes,
        stages=stages,
        extensions={"spark": kept},
        ending=log.ending,
        slot_time=log.slot_time(),
    )


def _kept_settings(props: dict[str, str]) -> dict:
    """The Spark settings the model and the trial read, with Spark's default for any the log doesn't set: the only
    settings a profile keeps."""
    flag = lambda key, default: props.get(key, default).lower() == "true"
    size = lambda key, default: _bytes(props.get(key, str(default)))
    adaptive, dynamic = flag("spark.sql.adaptive.enabled", "true"), flag("spark.dynamicAllocation.enabled", "false")
    gpu = _number(props, "spark.executor.resource.gpu.amount", 0) > 0 or (
        # the RAPIDS plugin, unless it is off or only explains what it would run
        "com.nvidia.spark.SQLPlugin" in props.get("spark.plugins", "")
        and flag("spark.rapids.sql.enabled", "true")
        and props.get("spark.rapids.sql.mode", "").lower() != "explainonly"
    )
    return {
        "coalesce": adaptive and flag("spark.sql.adaptive.coalescePartitions.enabled", "true"),
        "parallelism_first": flag("spark.sql.adaptive.coalescePartitions.parallelismFirst", "true"),
        "dynamic_allocation": dynamic,
        "shuffle_partitions": int(_number(props, "spark.sql.shuffle.partitions", DEFAULTS["shuffle_partitions"])),
        "open_cost_bytes": size("spark.sql.files.openCostInBytes", DEFAULTS["open_cost_bytes"]),
        "min_partition_bytes": size(
            "spark.sql.adaptive.coalescePartitions.minPartitionSize", DEFAULTS["min_partition_bytes"]
        ),
        "memory_fraction": _number(props, "spark.memory.fraction", DEFAULTS["memory_fraction"]),
        **({"starting": {k: int(_number(props, k, 0)) for k in STARTING if k in props}} if dynamic else {}),
        **({"gpu": True} if gpu else {}),
        **({"task_cpus": cpus} if (cpus := int(_number(props, "spark.task.cpus", 1))) > 1 else {}),
    }


def _partitions(props: dict[str, str], c: Config, kept: dict) -> dict[str, int]:
    """The SIZED_BY_CLUSTER settings with the values this run had, so that a trial can keep them: as set, else the
    cluster's slots. One that Spark didn't take from the cluster's size, and nobody set, is left out."""
    merges = kept["coalesce"] and kept["parallelism_first"]  # only then does Spark merge down to one task per slot
    found = {}
    for name, instead in SIZED_BY_CLUSTER.items():
        if name in props:
            found[name] = int(_number(props, name, 0))
        elif not any(x in props for x in instead) and (merges or "coalesce" not in name):
            found[name] = max(c.slots, 2)  # Spark's least default parallelism on a cluster
    return found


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


def _number(props: dict[str, str], key: str, default: float) -> float:
    try:
        return float(props.get(key, default))
    except ValueError:
        raise ValueError(f"unreadable setting {key} = {props[key]!r}") from None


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
        factor = _number(props, "spark.executor.memoryOverheadFactor", DEFAULTS["overhead_factor"])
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


def settings(c: Config, source: WorkloadProfile) -> str:
    """The Spark settings that give Config c to the job that ran as `source`, for a person or CI to apply: Tula never
    applies them. They also keep the number of tasks as it was. With dynamic allocation on, only its cap changes, so the
    trial starts as its source did; a starting count above the cap comes down to it, or Spark wouldn't start."""
    executors, kept = c.workers * c.executors_per_node, source.extensions.get("spark", {})
    counts = {"spark.executor.instances": executors}
    if kept.get("dynamic_allocation"):
        above = {k: executors for k, n in kept.get("starting", {}).items() if n > executors}
        counts = {"spark.dynamicAllocation.maxExecutors": executors} | above
    size = lambda n: f"{n}b" if n % 2**20 else f"{n >> 20}m"
    every = counts | {
        "spark.executor.cores": c.cores_per_executor,
        "spark.executor.memory": f"{round(c.executor_memory_gib * 1024)}m",
        "spark.sql.files.maxPartitionBytes": size(c.input_split_bytes),
        "spark.sql.adaptive.advisoryPartitionSizeInBytes": size(c.shuffle_partition_bytes),
        **kept.get("partitions", {}),
    }
    return " \\\n".join(f"--conf {name}={value}" for name, value in every.items())


class SparkCollector:
    """First-party collector plugin: Spark event logs on local disk."""

    find = staticmethod(find_logs)
    collect = staticmethod(collect)


class SparkAdapter:
    """First-party engine adapter: a Config as Spark settings."""

    settings = staticmethod(settings)
