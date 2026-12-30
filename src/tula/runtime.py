"""Which runs count, how long the job would take on fewer workers, and what else changed between two runs."""

from typing import NamedTuple

import numpy as np

from .schema import Config, WorkloadProfile

MIN_COMPLETENESS = 0.99  # a run less complete than this is stored but never forecast from
INPUT_LOW, INPUT_HIGH = 0.8, 1.25  # an input size within these shares of another is about the same
SHUFFLE_CHANGE, SHUFFLE_FLOOR = 0.25, 0.1  # shuffle bytes per input byte may change by this share of itself, or of 0.1


def start_order(p: WorkloadProfile) -> tuple[str, str]:
    """The key that sorts runs by when they started."""
    return p.started_at, p.app_id


def usable(p: WorkloadProfile) -> bool:
    return p.completeness >= MIN_COMPLETENESS


def unsupported(p: WorkloadProfile) -> str | None:
    """Why a run that adds up still can't be forecast."""
    if p.spark.get("gpu"):
        return "it ran on GPUs, and Tula forecasts CPU work only"
    if n := p.spark.get("uneven"):
        return f"its executors were uneven: {n} on {p.config.workers} workers, so no one slot count fits every worker"
    if n := p.spark.get("task_cpus"):
        return f"each task took {n} CPUs (spark.task.cpus), which Tula doesn't support yet"
    return None


def unusable(p: WorkloadProfile) -> str:
    """Why nothing can be forecast from a run; empty when something can."""
    if usable(p):
        return unsupported(p) or ""
    return "; ".join(p.problems) or f"its log is {p.completeness:.0%} complete"


def basis(runs: list[WorkloadProfile]) -> list[WorkloadProfile]:
    """The runs a forecast starts from, in start order: a job's usable ones at the latest one's configuration, with
    about as much input. Runs with dynamic allocation on and off never mix, since it starts executors as work arrives,
    which makes a run slower.
    """

    def setup(p: WorkloadProfile) -> tuple[Config, bool]:
        return p.config, bool(p.spark.get("dynamic_allocation"))

    fine = sorted((p for p in runs if usable(p) and not unsupported(p)), key=start_order)
    return [p for p in fine if setup(p) == setup(fine[-1]) and about_the_same(p.input_bytes, fine[-1].input_bytes)]


def about_the_same(size: float, other: float) -> bool:
    """Whether two input sizes are close. A log can lack its input size, and then nothing says it changed."""
    return min(size, other) <= 0 or INPUT_LOW * other <= size <= INPUT_HIGH * other


def next_step(now: int, listed: list[int], smallest: int) -> int | None:
    """The worker count to look at next: one fewer, a fifth fewer from 10 workers up, or the next smaller one `listed`.
    None when that is under `smallest`.
    """
    fewer = max((n for n in listed if n < now), default=0) if listed else now - max(1, now // 5)
    return fewer if fewer >= smallest else None


def changes(before: list[WorkloadProfile], run: WorkloadProfile) -> list[str]:
    """What else changed between a suggestion's runs and its trial, apart from the input size. A run that didn't finish
    may not have started every executor or reached every stage, so only its settings are compared.
    """
    source, a, b = before[-1], before[-1].config, run.config

    def differs(x: float, y: float) -> bool:
        return abs(x - y) > 1 / 1024  # GiB: settings are written in MiB

    found = {
        "machine type": bool(a.instance_type and b.instance_type and a.instance_type != b.instance_type),
        "cores per executor": a.cores_per_executor != b.cores_per_executor and b.cores_per_executor > 0,
        "executor memory": differs(a.executor_memory_gib, b.executor_memory_gib)
        or differs(a.overhead_gib, b.overhead_gib),
        "partition size settings": (a.input_split_bytes, a.shuffle_partition_bytes)
        != (b.input_split_bytes, b.shuffle_partition_bytes),
        "Spark version": run.engine_version not in {p.engine_version for p in before},
        "dynamic allocation": bool(run.spark.get("dynamic_allocation")) != bool(source.spark.get("dynamic_allocation")),
        "GPUs": run.spark.get("gpu") != source.spark.get("gpu"),
        "CPUs per task": run.spark.get("task_cpus") != source.spark.get("task_cpus"),
    }
    if usable(run):
        # to 3 decimals, as 0.1.0 compared them, so that no verdict changes
        ratio = float(np.median([round(p.shuffle_ratio, 3) for p in before]))
        tolerance = SHUFFLE_CHANGE * max(ratio, SHUFFLE_FLOOR)
        found |= {
            "executors per worker": a.executors_per_node != b.executors_per_node or "uneven" in run.spark,
            "kind of work": run.kind != source.kind,
            "shuffle per input byte": abs(round(run.shuffle_ratio, 3) - ratio) > tolerance,
        }
    return [name for name, changed in found.items() if changed]


def input_size(runs: list[WorkloadProfile]) -> float:
    return float(np.median([p.input_bytes for p in runs]))


def task_seconds(p: WorkloadProfile) -> tuple[float, float]:
    """Task-seconds of p's completed stages: without each executor's first-wave warm-up (W), and with it (W + F)."""
    done = [st for st in p.stages if st.tasks_done]
    return sum(st.task_time_s[3] - st.first_wave_s for st in done), sum(st.task_time_s[3] for st in done)


class Range(NamedTuple):
    """A runtime forecast in seconds: for fewer workers, the point estimate is the fast end."""

    point: float  # warm-up as a fixed delay per first task
    low: float
    high: float


def two_number(p: WorkloadProfile, workers: int) -> Range:
    """Runtime of p's job with only the worker count changed, from p alone and with no fitted constant:
    T(N) = B + W / (s N), where s is the task slots per worker, W the task time that shrinks with slots and
    B = T₀ − W / (s N₀) the run's fixed time. It is computed as T₀ + (W / s)(1/N − 1/N₀), which gives T₀ exactly at N₀.
    Each executor's first-wave warm-up F is read both ways: as a fixed delay for the point, and as work for the other
    end (W + F). Not modelled: the speed of another cluster, more or fewer tasks, and long tasks that don't shrink.
    ValueError for a run outside the model.
    """
    c, s = p.config, p.config.slots_per_worker
    if workers < 1:
        raise ValueError(f"{workers} workers: the forecast needs at least one")
    if not usable(p):
        raise ValueError(f"the log is {p.completeness:.0%} complete, so its task time is partial")
    if why := unsupported(p):
        raise ValueError(why)
    if s < 1 or c.workers < 1:
        raise ValueError("its executors had no task slots")
    work, every = task_seconds(p)
    if p.runtime_s - every / c.slots < 0:
        raise ValueError(
            f"{every:.0f} seconds of tasks can't run in {p.runtime_s:.0f} s on {c.slots} slots, so the executors in "
            "the log aren't the ones that ran"
        )
    change = (c.workers - workers) / (s * workers * c.workers)  # 1/(s N) − 1/(s N₀), per task-second
    point, warm = p.runtime_s + work * change, p.runtime_s + every * change
    return Range(point, min(point, warm), max(point, warm))


def forecast(runs: list[WorkloadProfile], workers: int) -> Range:
    """two_number() for each run, then the median over the runs of each end of the range."""
    ends = zip(*(two_number(p, workers) for p in runs))
    return Range(*(float(np.median(x)) for x in ends))
