"""Maintainer tool, not a demo step: reduce a raw Spark event log to a fixture safe to publish.

Keeps nine of the event types tula.spark reads and, in each, only the fields it reads; of the Spark settings, only those
it reads. Host names become worker-1, worker-2, ... in order of appearance. Everything else is dropped, never rewritten:
SQL text and plans, job descriptions, stage names, call sites, stack traces, user names, URLs, IP addresses, file and
bucket paths, the class path, JVM and Hadoop settings. Lines of other event types are skipped by their first bytes,
never decoded. Numbers, timestamps and event order are kept exactly. Before writing, it checks that Tula reads the
same WorkloadProfile from the result as from the raw log, so nothing the estimator uses is lost.

    uv run python examples/demo/sanitize.py RAW_LOG OUTPUT_FILE

RAW_LOG is a plain, zstd or rolling (eventlog_v2_*) log. The published demo logs were sanitized from separately stored
benchmark event logs.
"""

import json
import sys
from pathlib import Path

from tula import spark
from tula.events import find_logs, read_lines

SETTINGS = {  # every setting tula.spark needs for a run on CPUs; the rest can hold hosts, paths, buckets and secrets
    "spark.default.parallelism",
    "spark.dynamicAllocation.enabled",
    "spark.dynamicAllocation.initialExecutors",
    "spark.dynamicAllocation.maxExecutors",
    "spark.dynamicAllocation.minExecutors",
    "spark.executor.instances",
    "spark.executor.memory",
    "spark.executor.memoryOverhead",
    "spark.executor.memoryOverheadFactor",
    "spark.memory.fraction",
    "spark.sql.adaptive.enabled",
    "spark.sql.adaptive.advisoryPartitionSizeInBytes",
    "spark.sql.adaptive.coalescePartitions.enabled",
    "spark.sql.adaptive.coalescePartitions.minPartitionNum",
    "spark.sql.adaptive.coalescePartitions.minPartitionSize",
    "spark.sql.adaptive.coalescePartitions.parallelismFirst",
    "spark.sql.files.maxPartitionBytes",
    "spark.sql.files.minPartitionNum",
    "spark.sql.files.openCostInBytes",
    "spark.sql.leafNodeDefaultParallelism",
    "spark.sql.shuffle.partitions",
    "spark.task.cpus",
}
STAGE = {"Stage ID", "Stage Attempt ID", "Number of Tasks", "Parent IDs", "Submission Time", "Completion Time"}
METRICS = {
    "Executor Run Time": None,
    "Executor CPU Time": None,
    "JVM GC Time": None,
    "Peak Execution Memory": None,
    "Memory Bytes Spilled": None,
    "Disk Bytes Spilled": None,
    "Shuffle Read Metrics": {"Fetch Wait Time", "Remote Bytes Read", "Local Bytes Read"},
    "Shuffle Write Metrics": {"Shuffle Bytes Written"},
    "Input Metrics": {"Bytes Read", "Records Read"},
    "Output Metrics": {"Bytes Written"},
}
# Event type -> the fields kept: a set keeps values whole; a dict reduces each value by its own spec (None: whole).
KEEP = {
    "SparkListenerLogStart": {"Spark Version"},
    "SparkListenerApplicationStart": {"App Name", "App ID", "Timestamp"},
    "SparkListenerApplicationEnd": {"Timestamp"},
    "SparkListenerEnvironmentUpdate": {"Spark Properties": SETTINGS},
    "SparkListenerExecutorAdded": {"Timestamp": None, "Executor ID": None, "Executor Info": {"Host", "Total Cores"}},
    "SparkListenerExecutorRemoved": {"Timestamp", "Executor ID"},
    "SparkListenerStageSubmitted": {"Stage Info": STAGE},
    "SparkListenerStageCompleted": {"Stage Info": STAGE},
    "SparkListenerTaskEnd": {
        "Stage ID": None,
        "Stage Attempt ID": None,
        "Task End Reason": {"Reason"},
        "Task Info": {"Launch Time", "Finish Time", "Executor ID"},
        "Task Metrics": METRICS,
    },
}
_WANTED = tuple(b'{"Event":"%s"' % event.encode() for event in KEEP)


def keep(value: dict, spec) -> dict:
    """The keys of value that spec names, each reduced by its own spec."""
    return {k: keep(v, spec[k]) if isinstance(spec, dict) and spec[k] else v for k, v in value.items() if k in spec}


def sanitize(files: list[Path]) -> list[str]:
    hosts, lines = {}, []
    for line in read_lines(files):
        if not line.startswith(_WANTED):
            continue
        event = json.loads(line)
        if (
            event.get("Stage Info", {}).get("Failure Reason")
            or event.get("Task End Reason", {}).get("Reason", "Success") != "Success"
        ):
            raise ValueError(
                "a failed stage or task: its reason is dropped, which would hide the failure; pick a clean run"
            )
        event = {"Event": event["Event"], **keep(event, KEEP[event["Event"]])}
        if info := event.get("Executor Info"):
            info["Host"] = hosts.setdefault(info["Host"], f"worker-{len(hosts) + 1}")
        lines.append(json.dumps(event, separators=(",", ":")) + "\n")
    return lines


if __name__ == "__main__":
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    (files,), _ = find_logs([raw])
    text = "".join(sanitize(files))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    if spark.collect([out]) != spark.collect(files):
        out.unlink()
        sys.exit(f"{raw}: Tula reads a different profile from the sanitized log; nothing written")
    print(
        f"{out}: {len(text.splitlines())} events, {len(text.encode())} bytes; Tula reads the same profile as from "
        f"{raw.name}"
    )
