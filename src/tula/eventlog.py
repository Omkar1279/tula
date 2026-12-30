"""Adds up one application's event log, event by event: its stages, its executors, where slot time went, and whether the
log can be trusted.
"""

import re
import sys
from array import array
from collections import Counter
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import msgspec
import numpy as np

from . import events
from .schema import SKEW_FACTOR, Stage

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
    # Atomic, (?>…), so that a long reason isn't searched again from each "exit"
    (r"(?im)memory|^(?>.*?exit).*\b(?:137|143)\b", "killed by the cluster, often for using too much memory"),
    ("", "the driver's log says why"),
)
# A stage's longest task is a long one from this many times the median task.
LONG_TASK = 5


@dataclass(slots=True)
class EventLog:
    """What one application's event log says, added up event by event."""

    version: str = ""
    app: events.AppStart | None = None
    applications: int = 0
    end: int | None = None
    props: dict[str, str] = field(default_factory=dict)
    executors: dict[str, events.ExecutorInfo] = field(default_factory=dict)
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
    open_stages: dict[tuple, events.StageInfo] = field(default_factory=dict)  # submitted, not completed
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
            case events.TaskEnd():
                self._end_attempt((ev.Stage_ID, ev.Stage_Attempt_ID), ev.Task_Info, ev.Task_End_Reason.Reason)
                if ev.Task_End_Reason.Reason == "Success" and ev.Task_Metrics:
                    self._add_task(ev, ev.Task_Info, ev.Task_Metrics)
            case events.StageSubmitted():
                self.open_stages[_key(ev.Stage_Info)] = ev.Stage_Info
            case events.StageCompleted():
                self._complete(ev.Stage_Info)
            case events.JobStart():
                self.open_jobs[ev.Job_ID] = max(ev.Stage_IDs, default=None)
            case events.JobEnd():
                last = self.open_jobs.pop(ev.Job_ID, None)
                if ev.Job_Result.Result != "JobSucceeded":
                    self.failed_jobs += 1
                elif last is not None:
                    self.last_stages.add(last)
            case events.ExecutorAdded():
                if ev.Executor_ID not in self.running:
                    self.slot_changes.append((ev.Timestamp, ev.Executor_Info.Total_Cores))
                self.executors[ev.Executor_ID] = ev.Executor_Info
                self.running.add(ev.Executor_ID)
                self._count(ev.Timestamp)
            case events.ExecutorRemoved():
                if ev.Executor_ID in self.running:
                    self.slot_changes.append((ev.Timestamp, -self.executors[ev.Executor_ID].Total_Cores))
                self.running.discard(ev.Executor_ID)
                self._count(ev.Timestamp)
                if why := _why_lost(ev.Removed_Reason):
                    self.losses.append((ev.Timestamp, why))
            case events.Environment():
                self.props = ev.Spark_Properties
            case events.AppStart():
                self.app = ev
                self.applications += 1
            case events.AppEnd():
                self.end = ev.Timestamp
            case events.LogStart():
                self.version = ev.Spark_Version

    def _count(self, at: int) -> None:
        """Dynamic allocation adds and removes executors: keep the most running at once, and when the count changed."""
        n = len(self.running - {"driver"})
        self.counts.append((at, n))
        self.peak = max(self.peak, n)

    def _end_attempt(self, stage: tuple, task: events.TaskInfo, reason: str) -> None:
        took = max(task.Finish_Time - task.Launch_Time, 0)
        self.wasted_ms += 0 if reason == "Success" else took
        if reason == "Resubmitted":  # a second end, for a finished task whose output was lost with its executor
            return
        self.task_ms += took
        self.attempts.setdefault(stage, array("q")).extend((task.Launch_Time, task.Finish_Time))
        if task.Task_ID is not None:
            self.repeats += task.Task_ID in self.task_ids
            self.task_ids.add(task.Task_ID)

    def _add_task(self, ev: events.TaskEnd, task: events.TaskInfo, metrics: events.Metrics) -> None:
        took, ran = task.Finish_Time - task.Launch_Time, metrics.Executor_Run_Time
        self.bad_times += took < 0 or not 0 <= ran <= took + RUN_TIME_SLACK_MS
        self.first_launch = min(self.first_launch, task.Launch_Time)
        self.last_finish = max(self.last_finish, task.Finish_Time)
        self.records += metrics.Input_Metrics.Records_Read
        executor = self.executor_index.setdefault(task.Executor_ID, len(self.executor_index))
        rows = self.rows.setdefault((ev.Stage_ID, ev.Stage_Attempt_ID), array("d"))
        rows.extend(_row(metrics) + (task.Launch_Time, executor))

    def _complete(self, si: events.StageInfo) -> None:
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
        seconds it took to reach, and the slot-time they gave as a share of the peak's.
        """
        first, last = self.first_launch, self.last_finish
        if not self.peak or last <= first:
            return {}

        def within(t: int) -> int:
            return min(max(t, first), last)

        def running_at(t: int) -> int:
            return next((n for at, n in reversed(self.counts) if at <= t), 0)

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
        tasks than slots, else the last tasks of a stage finishing.
        """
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

        def value(at: np.ndarray, change: np.ndarray) -> np.ndarray:
            """A quantity between each of the `times` and the next: the sum of its changes until then."""
            steps = np.bincount(np.searchsorted(times, np.minimum(at, self.end)), change, len(times))
            return np.cumsum(steps)[:-1].round()

        up, busy, live, waiting, long, planned = (value(at, change) for at, change in series)
        busy, lasted = np.minimum(busy, up), np.diff(times)
        causes = [
            ("driver", live == 0),
            ("waiting", waiting > 0),
            ("long", long > 0),
            ("few", planned < up),
            ("tail", True),
        ]
        spent, left = {"busy": float(busy @ lasted)}, (up - busy) * lasted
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
        application stopped before a killed copy of a task did.
        """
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
                (
                    f"{self.bad_times} impossible time(s): an end before its start, or a task running for longer than "
                    "it lasted"
                ),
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
                    f"input bytes look under-reported ({per_record:.2f} bytes per record read): shuffle ratio, "
                    "workload class and work per GB are unreliable"
                ),
            ),
        ]
        return [message for found, message in checks if found]


def _why_lost(reason: str) -> str | None:
    return next(why for words, why in _LOSSES if re.search(words, reason))


def _key(si: events.StageInfo) -> tuple[int, int]:
    return si.Stage_ID, si.Stage_Attempt_ID


def read(files: list[Path]) -> EventLog:
    """Add up a log's wanted events; the other lines, SQL text and plans among them, are never decoded."""
    log = EventLog()
    for line in events.read_lines(files):
        if not line.startswith(events.LINE_START):
            if not (spaced := events.SPACED.match(line)):
                log.unreadable += not line.isspace()
                continue
            line = events.LINE_START + line[spaced.end() :]
        if line.startswith(events.WANTED):
            try:
                log.add(events.decode(line))
            except (msgspec.DecodeError, RecursionError):  # nested too deeply to decode
                log.unreadable += 1
                log.lost_tasks += line.startswith(events.TASK_END)
        elif line.startswith(events.TASK_START):
            log.started_tasks += 1
        elif line.startswith(events.QUERY_END):
            log.failed_queries += bool(events.QUERY_ERROR.search(line))
        elif line.startswith(events.STREAMING):
            log.streaming = True
        elif line.startswith(events.DATABRICKS):
            raise ValueError("a Databricks log, which Tula doesn't support yet: it never says how the run ended")
    return log


def _row(m: events.Metrics) -> tuple:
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


def _stage(si: events.StageInfo, buffer: array, cores: list[int]) -> Stage:
    """Reduce a stage attempt's task rows to totals and quantiles; the rows are then dropped."""
    rows = np.frombuffer(buffer, dtype=np.float64).reshape(-1, _WIDTH)
    run, size, n = rows[:, 0], rows[:, 4] + rows[:, 5], len(rows)
    mean = size.mean() if n else 0.0

    def quantiles(x: np.ndarray, q: list[float]) -> list[float]:
        return np.quantile(x, q).tolist() if n else [0.0] * len(q)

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
    """Extra run time of each executor's first wave (the first task on each of its cores) over the median of the stage's
    later tasks. Every executor pays it once per stage, mostly JIT compilation. A task over 5x the median size is a hot
    partition, Spark's skew rule: its time is its data's, not warm-up.
    """
    first = np.zeros(len(run), bool)
    for e in np.unique(executor):
        on = np.flatnonzero(executor == e)
        first[on[np.argsort(launch[on], kind="stable")[: cores[int(e)]]]] = True
    later = ~first
    if later.sum() < 3:
        return 0.0
    cool = size <= SKEW_FACTOR * np.median(size)
    return float(np.clip(run[first & cool] - np.median(run[later]), 0, None).sum())
