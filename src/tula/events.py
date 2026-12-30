"""Spark's event logs on disk: finding them, reading their lines, and the events and fields that Tula decodes.

Other lines, such as SQL-plan events that can run to megabytes, are skipped by their first bytes without being decoded:
Spark writes "Event" first.
"""

import io
import re
from collections.abc import Iterable, Iterator
from functools import partial
from itertools import count
from pathlib import Path
from typing import Annotated, get_args

import msgspec
import zstandard

# A whole number in an event. Spark's are 64-bit; past half that range, two of them might not add up in 64 bits.
Long = Annotated[int, msgspec.Meta(ge=-(2**62), le=2**62)]
# Bytes; the longest line in thousands of real logs has 1.1 MB. The rest of a longer one counts as an unreadable line.
LONGEST_LINE = 2**28


class _S(msgspec.Struct, rename=lambda name: name.replace("_", " ")):
    """Field names spell Spark's JSON keys with underscores for spaces: Stage_ID reads "Stage ID"."""


class ShuffleRead(_S):
    Fetch_Wait_Time: Long
    Remote_Bytes_Read: Long
    Local_Bytes_Read: Long


class ShuffleWrite(_S):
    Shuffle_Bytes_Written: Long


class InputMetrics(_S):
    Bytes_Read: Long
    Records_Read: Long


class OutputMetrics(_S):
    Bytes_Written: Long


class Metrics(_S):
    Executor_Run_Time: Long  # ms
    Executor_CPU_Time: Long  # ns
    JVM_GC_Time: Long  # ms
    Peak_Execution_Memory: Long
    Memory_Bytes_Spilled: Long
    Disk_Bytes_Spilled: Long
    Shuffle_Read_Metrics: ShuffleRead
    Shuffle_Write_Metrics: ShuffleWrite
    Input_Metrics: InputMetrics
    Output_Metrics: OutputMetrics


class TaskInfo(_S):
    Launch_Time: Long
    Finish_Time: Long
    Executor_ID: str
    Task_ID: Long | None = None  # 0, 1, 2, ... over the whole application; None in a sanitized log


class EndReason(_S):
    Reason: str


class StageInfo(_S):
    Stage_ID: Long
    Stage_Attempt_ID: Long
    Number_of_Tasks: Long
    Parent_IDs: list[Long] = []
    Submission_Time: Long = 0
    Completion_Time: Long = 0
    Failure_Reason: str = ""


class ExecutorInfo(_S):
    Host: str
    Total_Cores: Long


class _Event(_S, tag_field="Event"):
    pass


class LogStart(_Event, tag="SparkListenerLogStart"):
    Spark_Version: str


class AppStart(_Event, tag="SparkListenerApplicationStart"):
    App_Name: str
    App_ID: str
    Timestamp: Long
    App_Attempt_ID: str = "1"  # YARN cluster mode counts the driver's restarts


class AppEnd(_Event, tag="SparkListenerApplicationEnd"):
    Timestamp: Long


class Environment(_Event, tag="SparkListenerEnvironmentUpdate"):
    Spark_Properties: dict[str, str]


class ExecutorAdded(_Event, tag="SparkListenerExecutorAdded"):
    Timestamp: Long
    Executor_ID: str
    Executor_Info: ExecutorInfo


class ExecutorRemoved(_Event, tag="SparkListenerExecutorRemoved"):
    Timestamp: Long
    Executor_ID: str
    Removed_Reason: str = ""


class StageSubmitted(_Event, tag="SparkListenerStageSubmitted"):
    Stage_Info: StageInfo


class StageCompleted(_Event, tag="SparkListenerStageCompleted"):
    Stage_Info: StageInfo


class JobResult(_S):
    Result: str


class JobStart(_Event, tag="SparkListenerJobStart"):
    Job_ID: Long
    Stage_IDs: list[Long] = []  # every stage it may need; Spark skips those whose output it still has


class JobEnd(_Event, tag="SparkListenerJobEnd"):
    Job_ID: Long
    Job_Result: JobResult


class TaskEnd(_Event, tag="SparkListenerTaskEnd"):
    Stage_ID: Long
    Stage_Attempt_ID: Long
    Task_End_Reason: EndReason
    Task_Info: TaskInfo
    Task_Metrics: Metrics | None = None


EVENTS = (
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
decode = msgspec.json.Decoder(EVENTS).decode
LINE_START = b'{"Event":"'  # how Spark starts every line
SPACED = re.compile(rb'\s*\{\s*"Event"\s*:\s*"')  # the same from a tool that rewrote the log, as to redact it
DATABRICKS = b'{"Event":"DBCEventLoggingListenerMetadata"'  # the first event of a Databricks log
STREAMING = b'{"Event":"org.apache.spark.sql.streaming.StreamingQueryListener$QueryStartedEvent"'
QUERY_END = b'{"Event":"org.apache.spark.sql.execution.ui.SparkListenerSQLExecutionEnd"'
QUERY_ERROR = re.compile(rb'"errorMessage"\s*:\s*"[^"]')  # that there is one: its text can hold SQL
TASK_START = b'{"Event":"SparkListenerTaskStart"'  # counted, not decoded
TASK_END = b'{"Event":"SparkListenerTaskEnd"'
WANTED = tuple(b'{"Event":"%s"' % e.__struct_config__.tag.encode() for e in get_args(EVENTS))


def find_logs(paths: Iterable[Path | str]) -> tuple[list[list[Path]], list[tuple[Path, str]]]:
    """Each event log as its files in read order, plus the paths skipped and why."""
    logs, skipped, seen = [], [], set()
    unfinished = (
        "still running, or its driver was killed. If it was killed, take .inprogress off the end of the file's name "
        "and read it again"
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
            if (folder := p.resolve()) in seen:  # reached again, as through a link to a folder it is in
                return
            seen.add(folder)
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


def _part(f: Path) -> int:
    """The number of one file of a rolling log."""
    return int(f.name.split("_")[1])


def _parts_gone(parts: list[Path]) -> str | None:
    """Why a rolling log's files, in order, aren't all of it."""
    if not parts:
        return "this rolling log has no events file"
    if any(f.suffix == ".compact" for f in parts):
        return (
            "Spark compacted this log, which drops the events of finished jobs: raise "
            "spark.history.fs.eventLog.rolling.maxFilesToRetain to keep them"
        )
    there = set(map(_part, parts))
    gone = next(n for n in count(1) if n not in there)
    return f"part {gone} of this rolling log is missing" if gone < max(there) else None


def read_lines(files: Iterable[Path]) -> Iterator[bytes]:
    """Every line of a log's files in order, decompressing zstd ones."""
    for path in files:
        with open(path, "rb") as lines:
            if path.suffix in (".zstd", ".zst"):
                lines = io.BufferedReader(zstandard.ZstdDecompressor().stream_reader(lines, read_across_frames=True))
            try:
                yield from iter(partial(lines.readline, LONGEST_LINE), b"")
            except zstandard.ZstdError as e:  # a corrupt archive is one unusable log, not the end of the batch
                raise ValueError(f"not a readable zstd archive ({e})") from e
