"""Turns an event log into a WorkloadProfile, and a Config into the Spark settings for a trial."""

import math
import re
from datetime import UTC, datetime
from pathlib import Path

from . import eventlog
from .eventlog import EventLog
from .events import find_logs
from .schema import DEFAULTS, MIN_OVERHEAD, Config, WorkloadProfile
from .wording import printable

LARGEST = 2**63  # the largest setting Spark takes. Past it, or not a number, JSON couldn't hold what is stored

# A layout is uneven when workers x executors per worker is off from the peak by more than this share: the error allowed
# in a forecast. One executor short of ten isn't: it was lost, or the driver runs on its worker.
UNEVEN = 0.1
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


def collect(files: list[Path], instance_type: str | None = None) -> WorkloadProfile:
    """Read one application's event log, given as its files in order, into a WorkloadProfile."""
    log = eventlog.read(files)
    app, end, stages = log.app, log.end, log.stages
    if app is None:
        raise ValueError("not a Spark event log: no application-start event")
    version = printable(log.version)
    planned, done = log.task_counts()
    faults = log.faults(planned, done)
    if end and log.lost_tasks and planned and not done:  # a log cut in its first task is a crash, not an old version
        raise ValueError(
            f"no task event could be read: Spark {version or '(version not logged)'} writes them without a metric "
            "Tula needs. Tula supports logs from Spark 3.5 and 4"
        )

    stages.sort(key=lambda s: [int(x) for x in s.id.split(".")])  # completion order varies between runs
    input_bytes = sum(s.input_bytes for s in stages)
    last = end or max((b for _, _, b, _ in log.spans), default=app.Timestamp)
    config = _config(log, instance_type)
    return WorkloadProfile(
        job=printable(app.App_Name),
        # A restarted driver keeps its application id. Name later attempts as Spark names their logs.
        app_id=app.App_ID if app.App_Attempt_ID == "1" else f"{app.App_ID}_{app.App_Attempt_ID}",
        engine_version=version,
        started_at=datetime.fromtimestamp(app.Timestamp / 1e3, UTC).isoformat(timespec="seconds"),
        runtime_s=(last - app.Timestamp) / 1e3,
        # An aborted application, among others, still logs its end, and a short runtime that would pass for a fast one.
        completeness=0.0 if faults else done / planned,
        uncovered_s=_uncovered(app.Timestamp, last, [(a, b) for _, a, b, _ in log.spans]),
        problems=log.stage_failures + faults + log.doubts(planned, done, input_bytes),
        config=config,
        input_bytes=input_bytes,
        stages=stages,
        extensions={"spark": _kept(log, config)},
        ending=log.ending,
        slot_time=log.slot_time(),
    )


def _kept(log: EventLog, config: Config) -> dict:
    """What a profile keeps beside its own fields: some settings, and how the executors came to be as they were."""
    kept = _kept_settings(log.props)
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
    return kept


def _kept_settings(props: dict[str, str]) -> dict:
    """The Spark settings the model and the trial read, with Spark's default for any the log doesn't set."""
    adaptive = _flag(props, "spark.sql.adaptive.enabled", True)
    dynamic = _flag(props, "spark.dynamicAllocation.enabled", False)
    gpu = _number(props, "spark.executor.resource.gpu.amount", 0) > 0 or (
        # the RAPIDS plugin, unless it is off or only explains what it would run
        "com.nvidia.spark.SQLPlugin" in props.get("spark.plugins", "")
        and _flag(props, "spark.rapids.sql.enabled", True)
        and props.get("spark.rapids.sql.mode", "").lower() != "explainonly"
    )
    return {
        "coalesce": adaptive and _flag(props, "spark.sql.adaptive.coalescePartitions.enabled", True),
        "parallelism_first": _flag(props, "spark.sql.adaptive.coalescePartitions.parallelismFirst", True),
        "dynamic_allocation": dynamic,
        "shuffle_partitions": int(_number(props, "spark.sql.shuffle.partitions", DEFAULTS["shuffle_partitions"])),
        "open_cost_bytes": _size(props, "spark.sql.files.openCostInBytes", DEFAULTS["open_cost_bytes"]),
        "min_partition_bytes": _size(
            props, "spark.sql.adaptive.coalescePartitions.minPartitionSize", DEFAULTS["min_partition_bytes"]
        ),
        "memory_fraction": _number(props, "spark.memory.fraction", DEFAULTS["memory_fraction"]),
        **({"starting": {k: int(_number(props, k, 0)) for k in STARTING if k in props}} if dynamic else {}),
        **({"gpu": True} if gpu else {}),
        **({"task_cpus": cpus} if (cpus := int(_number(props, "spark.task.cpus", 1))) > 1 else {}),
    }


def _partitions(props: dict[str, str], c: Config, kept: dict) -> dict[str, int]:
    """The SIZED_BY_CLUSTER settings with the values this run had, so that a trial can keep them: as set, else the
    cluster's slots. One that Spark didn't take from the cluster's size, and nobody set, is left out.
    """
    merges = kept["coalesce"] and kept["parallelism_first"]  # only then does Spark merge down to one task per slot
    found = {}
    for name, instead in SIZED_BY_CLUSTER.items():
        if name in props:
            found[name] = int(_number(props, name, 0))
        elif not any(x in props for x in instead) and (merges or "coalesce" not in name):
            found[name] = max(c.slots, 2)  # Spark's least default parallelism on a cluster
    return found


def _uncovered(start: int, end: int, intervals: list[tuple[int, int]]) -> float:
    """Seconds of the application that no stage covers."""
    covered, reach = 0, start
    for a, b in sorted(intervals):
        lo, hi = max(a, reach), min(b, end)
        covered += max(hi - lo, 0)
        reach = max(reach, hi)
    return max(end - start - covered, 0) / 1e3


def _flag(props: dict[str, str], key: str, default: bool) -> bool:
    return props.get(key, str(default)).lower() == "true"


def _size(props: dict[str, str], key: str, default: int) -> float:
    return _bytes(props.get(key, str(default)))


def _number(props: dict[str, str], key: str, default: float) -> float:
    try:
        number = float(props.get(key, default))
    except ValueError:
        number = math.nan
    if not abs(number) <= LARGEST:  # nor is nan
        raise ValueError(f"unreadable setting {key} = {props[key]!r}")
    return number


def _bytes(value: str, unit: str = "") -> float:
    """Spark sizes such as 52g, 4096m or 128MB. A bare number is in `unit` (k, m, g, ...) or bytes."""
    if m := re.fullmatch(r"([\d.]+)\s*([kmgtp]?)i?b?", value.strip().lower()):
        number, suffix = m.groups()
        size = float(number) * 1024 ** " kmgtp".index(suffix or unit or " ")
        if size <= LARGEST:
            return size
    raise ValueError(f"unreadable Spark size {value!r}")


def _config(log: EventLog, instance_type: str | None) -> Config:
    """The run's executor layout and partition settings, with Spark's defaults for any setting the log doesn't hold."""
    props, executors = log.props, log.executors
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
        executors_per_node=round((log.peak or len(ex)) / hosts),
        cores_per_executor=max((e.Total_Cores for e in ex), default=0),
        executor_memory_gib=memory / 2**30,
        overhead_gib=overhead / 2**30,
        input_split_bytes=int(_bytes(props.get("spark.sql.files.maxPartitionBytes", "128m"))),
        shuffle_partition_bytes=int(_bytes(props.get("spark.sql.adaptive.advisoryPartitionSizeInBytes", "64m"))),
    )


def settings(c: Config, source: WorkloadProfile) -> str:
    """The Spark settings that give Config c to the job that ran as `source`, for a person or CI to apply: Tula never
    applies them. They also keep the number of tasks as it was. With dynamic allocation on, only its cap changes, so the
    trial starts as its source did; a starting count above the cap comes down to it, or Spark wouldn't start.
    """
    executors, kept = c.workers * c.executors_per_node, source.spark
    counts = {"spark.executor.instances": executors}
    if kept.get("dynamic_allocation"):
        above = {k: executors for k, n in kept.get("starting", {}).items() if n > executors}
        counts = {"spark.dynamicAllocation.maxExecutors": executors} | above
    every = counts | {
        "spark.executor.cores": c.cores_per_executor,
        "spark.executor.memory": f"{round(c.executor_memory_gib * 1024)}m",
        "spark.sql.files.maxPartitionBytes": _in_spark(c.input_split_bytes),
        "spark.sql.adaptive.advisoryPartitionSizeInBytes": _in_spark(c.shuffle_partition_bytes),
        **kept.get("partitions", {}),
    }
    return " \\\n".join(f"--conf {name}={value}" for name, value in every.items())


def _in_spark(size: int) -> str:
    """A size as Spark writes it, in MiB when it is a whole number of them."""
    return f"{size}b" if size % 2**20 else f"{size >> 20}m"


class SparkCollector:
    """First-party collector plugin: Spark event logs on local disk."""

    find = staticmethod(find_logs)
    collect = staticmethod(collect)


class SparkAdapter:
    """First-party engine adapter: a Config as Spark settings."""

    settings = staticmethod(settings)
