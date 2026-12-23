"""Which runs a prediction starts from, and the runtime estimate `tula recommend` uses: the two-number estimate, from
one run and with no fitted constant (docs/model.md#runtime-estimate)."""

from typing import NamedTuple

import numpy as np

from .schema import WorkloadProfile

MIN_COMPLETENESS = 0.99  # runs less complete are stored but never a basis (docs/model.md#runtime-estimate)
CONDITIONS = {"input_low": 0.8, "input_high": 1.25, "shuffle_change": 0.25, "shuffle_floor": 0.1}  # starting values
_dynamic = lambda p: p.extensions.get("spark", {}).get("dynamic_allocation", False)
_gpu = lambda p: p.extensions.get("spark", {}).get("gpu", False)


def basis(profiles: list[WorkloadProfile], job: str) -> list[WorkloadProfile]:
    """The job's complete runs at its latest config: every prediction for the job starts from these. CPU runs come
    first, since a GPU run can't be forecast. So do runs with fixed executors: dynamic allocation starts executors as
    work arrives, which made a run 18% slower on Dataproc in the saved benchmark grid."""
    runs = [p for p in profiles if p.job == job and p.completeness >= MIN_COMPLETENESS]
    if not runs:
        raise ValueError(f"no complete run of {job!r}; ingest its event logs first")
    runs = [p for p in runs if not _gpu(p)] or runs
    runs = [p for p in runs if not _dynamic(p)] or runs
    latest = max(runs, key=lambda p: p.started_at).config
    return [p for p in runs if p.config == latest]


def conditions(basis_runs: list[WorkloadProfile], run: WorkloadProfile) -> list[str]:
    """What changed between a prediction's basis runs and the run that scores it; empty when conditions held. Only
    trials where they held count towards forecast accuracy and savings. Thresholds are starting values."""
    inputs, shape = [p.input_bytes for p in basis_runs], run.shape()
    ratio = float(np.median([p.shape()["shuffle_ratio"] for p in basis_runs]))
    low, high = CONDITIONS["input_low"] * min(inputs), CONDITIONS["input_high"] * max(inputs)
    tolerance = CONDITIONS["shuffle_change"] * max(ratio, CONDITIONS["shuffle_floor"])
    changed = {
        "input size": not low <= run.input_bytes <= high,
        "Spark version": run.engine_version not in {p.engine_version for p in basis_runs},
        "workload class": shape["class"] != basis_runs[0].shape()["class"],
        "shuffle per input byte": abs(shape["shuffle_ratio"] - ratio) > tolerance,
        "dynamic allocation": _dynamic(run) != _dynamic(basis_runs[0]),
        "GPU": _gpu(run) != _gpu(basis_runs[0]),
    }
    return [k for k, v in changed.items() if v]


def task_seconds(p: WorkloadProfile) -> tuple[float, float]:
    """Task-seconds of p's completed stages: without each executor's first-wave warm-up (W), and with it (W + F)."""
    done = [st for st in p.stages if st.tasks_done]
    return sum(st.task_time_s[3] - st.first_wave_s for st in done), sum(st.task_time_s[3] for st in done)


class Range(NamedTuple):
    """A runtime forecast in seconds (docs/model.md#runtime-estimate): the point estimate and its warm-up range."""

    point: float  # warm-up as fixed latency per first task
    low: float
    high: float  # the range end


def two_number(p: WorkloadProfile, workers: int) -> Range:
    """Runtime of p's job with only the worker count changed, from p alone and with no fitted constant:
    T(N) = B + W / (s N), where s is the task slots per worker, W the task run time that shrinks with
    slots and B = T₀ − W / (s N₀) the run's measured fixed time. It is computed as T₀ + (W / s)(1/N − 1/N₀), which
    gives T₀ exactly at N₀. Each executor's first-wave warm-up F is read both ways: fixed latency for the point (W
    leaves F out) and work for the other end (W + F); the range is the two, zero wide at N₀, and for N < N₀ the point
    is its low end. Not modelled: cluster speed, task counts that follow the slots (parallelismFirst), and stages whose
    longest task outgrows the packed work as N rises. ValueError for a run outside the model: an incomplete log,
    dynamic allocation, a GPU, no task slots, or more task time than the slots hold (B′ = T₀ − (W + F)/(s N₀) < 0)."""
    c, s = p.config, p.config.executors_per_node * p.config.cores_per_executor
    if workers < 1:
        raise ValueError(f"{workers} workers: the estimate needs at least one")
    if p.completeness < MIN_COMPLETENESS:
        raise ValueError(
            f"the log is {p.completeness:.0%} complete, under {MIN_COMPLETENESS:.0%}: its task time is partial"
        )
    if _dynamic(p):
        raise ValueError("dynamic allocation: the run's task slots changed while it ran")
    if _gpu(p):
        raise ValueError("a GPU run (the RAPIDS plugin): the runtime model and the prices are for CPU work")
    if s < 1 or c.workers < 1:
        raise ValueError("the run's executor layout has no task slots")
    work, every = task_seconds(p)  # task-seconds, without and with the warm-up
    if p.runtime_s - every / (s * c.workers) < 0:
        raise ValueError(
            f"{every:.0f} task-seconds can't run in {p.runtime_s:.0f} s on {s * c.workers} slots: the "
            "recorded executors are not the ones that ran"
        )
    change = (c.workers - workers) / (s * workers * c.workers)  # 1/(s N) − 1/(s N₀), per task-second
    point, warm = p.runtime_s + work * change, p.runtime_s + every * change
    return Range(point, min(point, warm), max(point, warm))


def median_range(runs: list[WorkloadProfile], workers: int) -> Range:
    """two_number() for each run, then the median over the runs of each end of the range."""
    ends = zip(*(two_number(p, workers) for p in runs))
    return Range(*(float(np.median(x)) for x in ends))


def floor(p: WorkloadProfile) -> float:
    """The chain floor in seconds: driver time plus the longest chain of parent-linked completed stages, each at its
    longest task. No worker count runs faster if those tasks don't shrink; stages with no dependency between them may
    overlap, so their longest tasks don't add. Weak: the profile keeps completed stages only, so a stage whose parents
    were skipped starts a new chain. Reported beside the forecast, never used to decide."""
    done, memo = {s.id: s for s in p.stages if s.tasks_done}, {}

    def chain(i):
        if i not in memo:
            memo[i] = done[i].task_time_s[2] + max((chain(q) for q in done[i].parents if q in done), default=0.0)
        return memo[i]

    return p.uncovered_s + max((chain(i) for i in done), default=0.0)
