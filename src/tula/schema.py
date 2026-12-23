"""Tula's documents: a Run's body is a WorkloadProfile, and Config is the value runs and predictions share."""

import hashlib
import tomllib
import uuid
from importlib.resources import files
from pathlib import Path

import msgspec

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
    """A bundled data file (prices or fitted constants), each recording its source and date."""
    return tomllib.loads(files("tula").joinpath(f"data/{name}.toml").read_text())


class Config(msgspec.Struct, frozen=True, kw_only=True):
    """What you can change. Its hash is the key that matches a prediction to the run that checks it."""

    instance_type: str | None  # not in Spark event logs: given with `tula ingest --instance-type`
    workers: int
    executors_per_node: int
    cores_per_executor: int
    executor_memory_gib: float
    overhead_gib: float
    input_split_bytes: int
    shuffle_partition_bytes: int

    def hash(self) -> str:
        return hashlib.sha256(msgspec.json.encode(self)).hexdigest()[:16]


# A skewed partition, by Spark AQE's defaults (spark.sql.adaptive.skewJoin.skewedPartitionFactor and
# skewedPartitionThresholdInBytes); Tula uses them to name a workload class, so they don't follow a run's settings.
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

    def shape(self, skew_factor=SKEW_FACTOR, skew_min_bytes=SKEW_MIN_BYTES, shuffle_ratio=SHUFFLE_HEAVY) -> dict:
        """Workload shape and class. The thresholds are starting values to revisit on real logs.

        Skewed: a shuffle stage whose largest partition is over `skew_factor` x its median and over
        `skew_min_bytes`, Spark AQE's defaults for a skewed join partition. Otherwise shuffle-heavy when the
        job writes at least `shuffle_ratio` shuffle bytes per input byte, else narrow.
        """
        shuffled = [s for s in self.stages if s.shuffle_read_bytes and s.tasks_done]
        ratio = sum(s.shuffle_write_bytes for s in self.stages) / self.input_bytes if self.input_bytes else 0.0
        # (largest / median partition, largest partition bytes)
        skews = [
            (d[-1] / d[5] if d[5] else float("inf"), d[-1] * (s.input_bytes + s.shuffle_read_bytes) / s.tasks_done)
            for s in shuffled
            if (d := s.size_deciles)
        ]
        skewed = any(r > skew_factor and size > skew_min_bytes for r, size in skews)
        return {
            "class": "skewed" if skewed else "shuffle-heavy" if ratio >= shuffle_ratio else "narrow",
            "shuffle_ratio": round(ratio, 3),
            "shuffle_stages": len(shuffled),
            "worst_skew": round(max((r for r, _ in skews), default=0.0), 1),
        }


class Job(msgspec.Struct, forbid_unknown_fields=True):
    sla_s: float | None = None  # deadline in seconds, met by the guarded runtime (not a calibrated p95)
    instance_type: str | None = None  # the machine type its runs use; event logs don't record it


class Settings(msgspec.Struct, kw_only=True, forbid_unknown_fields=True):
    """tula.toml: optional; every field has a default, and command-line options win."""

    db: str = "tula.db"
    prices: str = "gcp-us-central1"  # a price file, from the price provider
    price_provider: str = "toml"  # plugins, by entry-point name
    collector: str = "spark"
    adapter: str = "spark"
    max_vcpus: int | None = None  # the cluster's vCPU quota, masters included; unset: not checked
    # counts recommend may test; empty: all from the price file's minimum
    workers: list[int] = msgspec.field(default_factory=list)
    instance_type: str | None = None  # the machine type of jobs without their own; `ingest --instance-type` wins
    # How runs are billed (docs/configuration.md): 'window' (the application's share of a cluster that runs anyway),
    # 'lifecycle' (a cluster per run, which needs cluster_overhead_s: provisioning, startup and teardown, measured or
    # stated, never estimated) or 'window+min' (the interim default: the window with the price file's minimum).
    billing: str = "window+min"
    cluster_overhead_s: float | None = None
    master: str | None = None  # the master's machine type; unset: the workers'
    jobs: dict[str, Job] = msgspec.field(default_factory=dict)

    @classmethod
    def load(cls, path) -> "Settings":
        return msgspec.toml.decode(Path(path).read_bytes(), type=cls) if Path(path).exists() else cls()


class Terms(msgspec.Struct, frozen=True, kw_only=True):
    """What a cost was priced on. A trial's saving is claimed only on the terms its prediction was made on."""

    billing: str
    prices: str  # the price file's source
    price_fingerprint: str  # of its values, which can change under one source
    master: str | None
    cluster_overhead_s: float | None


class Prediction(msgspec.Struct, kw_only=True, omit_defaults=True):
    """The forecast for one trial, never changed once made, and what became of it, which the history fills in."""

    id: str = msgspec.field(default_factory=lambda: uuid.uuid4().hex[:8])
    job: str
    config: Config  # the current one with the worker count to test
    based_on: list[str]  # app ids of the basis runs
    point_s: float  # the point estimate
    low_s: float  # the range
    high_s: float
    guarded_s: float  # the range end with the margin, checked against the SLA: not a calibrated p95
    sla_s: float
    margin: float
    cost: float  # at the point estimate
    baseline_cost: float
    terms: Terms
    constants: str  # the source of the fitted constants
    tula_version: str

    status: str = "open"  # or 'scored', 'failed' (its trial is incomplete) or 'superseded' (by a newer one, unchecked)
    checked_by: str | None = None  # app id of its trial
    actual_s: float | None = None
    changes: list[str] = []  # what else changed between the basis and the trial, or a failed trial's problems

    @property
    def held(self) -> bool:
        """Scored by a run with nothing else changed."""
        return self.status == "scored" and not self.changes

    @property
    def in_range(self) -> bool:
        return self.low_s <= self.actual_s <= self.high_s

    @property
    def covered(self) -> bool:
        return self.actual_s <= self.guarded_s

    @property
    def met_sla(self) -> bool:
        return self.actual_s <= self.sla_s

    @property
    def error(self) -> float:
        """The point estimate's absolute error, as a share of the actual runtime."""
        return abs(self.point_s - self.actual_s) / self.actual_s
