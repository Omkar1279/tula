"""The records everything else passes around: what a run did, and what Tula expects of the next one."""

import tomllib
import uuid
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Annotated

import msgspec
from msgspec.structs import replace

# Spark's defaults for the settings Tula reads, used when a run's log doesn't set them (the log records only what was
# set), and two fixed sizes in Spark's memory manager that aren't settings.
DEFAULTS = {
    "shuffle_partitions": 200,
    "open_cost_bytes": 4 * 2**20,
    "min_partition_bytes": 2**20,
    "memory_fraction": 0.6,
    "overhead_factor": 0.1,
}
RESERVED_MEMORY, MIN_OVERHEAD = 300 * 2**20, 384 * 2**20  # per executor heap; minimum memory overhead


def data(name: str) -> dict:
    """A bundled data file (how clouds bill, or fitted constants), each recording its source and date."""
    return tomllib.loads(files("tula").joinpath(f"data/{name}.toml").read_text())


class Config(msgspec.Struct, frozen=True, kw_only=True):
    """The cluster a run had. Between a run and its trial only `workers` changes."""

    instance_type: str | None  # not in Spark event logs, so None until someone names it
    workers: int
    executors_per_node: int
    cores_per_executor: int
    executor_memory_gib: float
    overhead_gib: float
    input_split_bytes: int
    shuffle_partition_bytes: int

    @property
    def slots_per_worker(self) -> int:
        """The tasks a worker can run at once."""
        return self.executors_per_node * self.cores_per_executor

    @property
    def slots(self) -> int:
        return self.workers * self.slots_per_worker


# A skewed partition, by Spark AQE's defaults (spark.sql.adaptive.skewJoin.skewedPartitionFactor and
# skewedPartitionThresholdInBytes); Tula uses them to name a kind of work, so they don't follow a run's settings.
SKEW_FACTOR, SKEW_MIN_BYTES = 5.0, 256 * 2**20
SHUFFLE_HEAVY = 0.1  # shuffle bytes per input byte from which a job is shuffle-heavy


class Stage(msgspec.Struct, kw_only=True):
    """One stage attempt. Times in seconds, sizes in bytes, sums over its successful tasks."""

    id: str
    parents: list[str]
    tasks: int  # tasks Spark planned
    tasks_done: int  # successful task-end events found in the log
    failed: bool  # a failed attempt: its work was done, but a later attempt reruns the missing tasks
    duration_s: float
    task_time_s: list[float]  # p50, p95, max and sum of task run time
    cpu_s: float
    fetch_wait_s: float
    gc_s: float
    input_bytes: float
    shuffle_read_bytes: float
    shuffle_write_bytes: float
    output_bytes: float
    spill_memory_bytes: float
    spill_disk_bytes: float
    peak_memory_max_bytes: float = 0.0  # the largest task's peak execution memory; 0 when not recorded
    size_deciles: list[float]  # task partition size (input + shuffle read) / mean, at 0, 10, ..., 100%
    first_wave_s: float = 0.0  # extra run time of each executor's first wave over the later tasks' median: warm-up


class WorkloadProfile(msgspec.Struct, kw_only=True):
    """What one run did, reduced to what the model needs. Holds no SQL text and no raw Spark settings."""

    schema: str = "tula/WorkloadProfile/0.1"
    job: str
    app_id: str
    engine: str = "spark"
    engine_version: str
    started_at: str
    runtime_s: float
    completeness: float  # 0..1; runs below the threshold are never used for prediction
    uncovered_s: float  # wall-clock time no stage covers: driver planning, commits, gaps
    problems: list[str]
    config: Config
    input_bytes: float
    stages: list[Stage]
    extensions: dict
    ending: str = "finished"  # or 'failed': a Spark job or query did; 'cut': the log has no end
    slot_time: dict[str, float] = {}  # share of slot time that was busy, and that sat idle for each cause

    @property
    def spark(self) -> dict:
        """What spark.py keeps beside the fields above. Empty when another collector read the run."""
        return self.extensions.get("spark", {})

    @property
    def shuffle_ratio(self) -> float:
        """Shuffle bytes written per input byte; 0 when the log has no input size."""
        return sum(s.shuffle_write_bytes for s in self.stages) / self.input_bytes if self.input_bytes else 0.0

    @property
    def kind(self) -> str:
        """The kind of work: skewed when the largest partition of a shuffle stage is over SKEW_FACTOR x the median one
        and over SKEW_MIN_BYTES, else shuffle-heavy or narrow.
        """
        for s in self.stages:
            if s.shuffle_read_bytes and s.tasks_done and s.size_deciles:
                median, largest = s.size_deciles[5], s.size_deciles[-1]
                mean_bytes = (s.input_bytes + s.shuffle_read_bytes) / s.tasks_done
                if largest > SKEW_FACTOR * median and largest * mean_bytes > SKEW_MIN_BYTES:
                    return "skewed"
        return "shuffle-heavy" if self.shuffle_ratio >= SHUFFLE_HEAVY else "narrow"

    def with_config(self, **changed) -> "WorkloadProfile":
        """This run with these fields of its config changed."""
        return replace(self, config=replace(self.config, **changed))


Workers = Annotated[int, msgspec.Meta(ge=1)]
Seconds = Annotated[float, msgspec.Meta(gt=0)]


class Job(msgspec.Struct, forbid_unknown_fields=True):
    sla_s: Seconds | None = None  # the deadline
    instance_type: str | None = None  # the machine type its runs use; event logs don't record it


class Settings(msgspec.Struct, kw_only=True, forbid_unknown_fields=True):
    """tula.toml: optional; every field has a default, and command-line options win."""

    db: str = "~/.tula/history.db"
    # a price list, "<cloud>-<region>", from the price provider; unset: the machine type's cloud, in a US region
    prices: str | None = None
    price_provider: str = "list"  # plugins, by entry-point name
    collector: str = "spark"
    adapter: str = "spark"
    workers: list[Workers] = []  # the only worker counts to suggest; empty: any
    instance_type: str | None = None  # the machine type of jobs without their own
    # 'window': the application's share of a cluster that runs anyway. 'lifecycle': a cluster per run, which needs
    # cluster_overhead_s, the seconds of start-up and shutdown it is also billed for.
    billing: str = "window"
    cluster_overhead_s: float | None = None
    master: str | None = None  # the master's machine type; unset: the workers'
    jobs: dict[str, Job] = {}

    @classmethod
    def load(cls, path) -> "Settings":
        return msgspec.toml.decode(Path(path).read_bytes(), type=cls) if Path(path).exists() else cls()


class Terms(msgspec.Struct, frozen=True, kw_only=True):
    """What a cost was worked out on. Dollars are compared only when these are the same."""

    billing: str
    prices: str  # the price list's source
    price_fingerprint: str  # of its values, which can change under one source
    master: str | None
    overhead_s: float  # billed on top of the runtime
    minimum_s: float  # the least that is billed


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Prediction(msgspec.Struct, kw_only=True, omit_defaults=True):
    """One suggestion and its forecast, never changed once made. The trial is judged against its two limits."""

    id: str = msgspec.field(default_factory=lambda: uuid.uuid4().hex[:8])
    made_at: str = msgspec.field(default_factory=now)  # a run that starts later can be its trial
    job: str
    config: Config  # the current one with the worker count to try
    based_on: list[str]  # app ids of the runs it was made from
    point_s: float  # the fast end of the forecast
    high_s: float  # the slow end
    break_even_s: float  # the cost limit: at this runtime the smaller cluster costs as much as now
    sla_s: float | None  # the deadline, if there is one
    margin: float  # added to the slow end for the deadline only
    baseline_cost: float  # in dollars when `priced`, else in machine-hours
    priced: bool
    terms: Terms
    tula_version: str

    def saving(self, seconds: float) -> float:
        """What a run this long saves, as a share of the cost before, on the terms the suggestion was made on."""

        def billed(t: float) -> float:
            return max(t + self.terms.overhead_s, self.terms.minimum_s)

        return 1 - billed(seconds) / billed(self.break_even_s)

    @property
    def limit_s(self) -> float:
        return self.break_even_s if self.sla_s is None else min(self.break_even_s, self.sla_s)
