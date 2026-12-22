"""Runtime model: a job's runtime under another Config, predicted from one measured run.

Stage time is perfect packing or the slowest task, whichever is longer, plus an overhead per wave of tasks. Tasks slow
down as more of them run at once on a node: task time grows as (tasks at once) ** gamma, one number per instance type
fitted on its benchmark runs. The local grid found 0.55 on an Apple M5 for CPU, memory and I/O alike: memory stalls
count as CPU time, so splitting task time into CPU and I/O didn't explain it. Across machine types, one per-core speed
factor comes from the hardware job. That is the stage estimator; `tula recommend` uses two_number()
(docs/model.md#runtime-estimate).
"""

import math
import tomllib
from collections.abc import Callable
from importlib.resources import files
from typing import NamedTuple

import numpy as np
from msgspec.structs import replace

from .schema import Config, Stage, WorkloadProfile
from .spark import DEFAULTS, MIN_OVERHEAD, RESERVED_MEMORY

MB = 2**20
# Policy and model choices; data that varies by cloud or platform lives in
# the price and instance files, and Spark's settings come from each run's log.
MIN_COMPLETENESS = 0.99  # runs less complete are stored but never a basis (docs/model.md#runtime-estimate)
MEMORY_HEADROOM = 0.8  # share of a task's execution memory a grown task may use
# A hot partition's lone task: compare machine types at half load, one task per physical core (the calibration data).
LONE_LOAD = 0.5
SEARCH_GROWTH = 4  # with no vCPU quota set, search up to 4x the current cluster
CONDITIONS = {"input_low": 0.8, "input_high": 1.25, "shuffle_change": 0.25, "shuffle_floor": 0.1}  # starting values
GATE1 = {"predictions": 30, "mape": 0.25, "coverage": 0.9}  # the validation criteria
NAIVE = {"partition_bytes": 128 * MB, "partitions_per_node": 150}  # the volume-sizing baseline
GAMMA_GRID, BOOTSTRAP = np.arange(0, 1.01, 0.05), 2000  # fit resolution; resamples for savings intervals


def slots(c: Config) -> int:
    """The cluster's task slots, at least one."""
    return max(c.workers * c.executors_per_node * c.cores_per_executor, 1)


def tasks(
    s: Stage,
    old: Config,
    new: Config,
    shuffle_partitions: int = DEFAULTS["shuffle_partitions"],
    coalesce: bool = True,
    parallelism_first: bool = True,
    open_cost_bytes: float = DEFAULTS["open_cost_bytes"],
    min_partition_bytes: float = DEFAULTS["min_partition_bytes"],
) -> int:
    """Task count under `new`. Spark splits files into min(maxPartitionBytes, max(open cost, total / slots)),
    AQE merges shuffle partitions up to a target size, and other stages keep their count. The target is the advisory
    size, or with parallelismFirst (Spark's default) max(min(advisory, bytes / slots), 1 MB): a partition per core."""
    k = s.tasks_done
    same_split = (new.input_split_bytes, slots(new)) == (old.input_split_bytes, slots(old))
    same_target = (new.shuffle_partition_bytes, slots(new)) == (old.shuffle_partition_bytes, slots(old))
    # What Spark's rules read is unchanged.
    if new == old or (s.input_bytes and same_split) or (not s.input_bytes and same_target):
        return k
    if s.input_bytes:
        # Bytes the splits covered: k full splits if split-bound, else k open costs; never under bytes read.
        total = max(s.input_bytes, k * old.input_split_bytes if k > slots(old) else k * open_cost_bytes)
        return math.ceil(total / min(new.input_split_bytes, max(open_cost_bytes, total / slots(new))))
    if s.shuffle_read_bytes and coalesce:
        target = (
            max(min(new.shuffle_partition_bytes, s.shuffle_read_bytes / slots(new)), min_partition_bytes)
            if parallelism_first
            else new.shuffle_partition_bytes
        )
        return min(max(1, math.ceil(s.shuffle_read_bytes / target)), shuffle_partitions)
    return k


_spark = lambda p: {
    k: v
    for k, v in p.extensions.get("spark", {}).items()
    if k in ("shuffle_partitions", "coalesce", "parallelism_first", "open_cost_bytes", "min_partition_bytes")
}
# A shuffle partition bigger than the AQE target is one hot partition: merging or splitting can't shrink it, and its
# task finishes alone after the others, so it doesn't slow down with them.
_hot = lambda s, c: (
    s.shuffle_read_bytes and s.size_deciles[-1] * s.shuffle_read_bytes / s.tasks_done > c.shuffle_partition_bytes
)


class Move(NamedTuple):
    """How work moves from the old config's machine type to the new one's (machine-type calibration): the per-core speed
    ratio at full load, and each side's slowdown exponent and vCPUs. Within one type it is just gamma: see same()."""

    gamma_old: float
    gamma_new: float
    speed: float = 1.0  # old type's per-core speed / new type's
    vcpu_old: int = 1
    vcpu_new: int = 1


same = lambda gamma: Move(gamma, gamma)


def stage_time(s: Stage, old: Config, new: Config, delta_wave: float, m: Move, **spark) -> float:
    """The stage estimator's time for one stage at `new`, from its run at `old`: its steady work scaled by node load and
    machine type, plus the warm-up of each task in the new first wave, spread over the slots and never under the
    slowest task, then delta_wave per wave of tasks."""
    k0 = s.tasks_done
    if not k0:
        return 0.0
    k1, slowest = tasks(s, old, new, **spark), s.task_time_s[2]
    # Each executor's first wave pays a warm-up that doesn't scale with data or slots: more executors pay more of it.
    first = lambda c, k: min(k, slots(c))
    warm, steady = s.first_wave_s / first(old, k0), s.task_time_s[3] - s.first_wave_s  # warm-up per first-wave task
    # Tasks slow down with the share of a node that is busy, each type at its own gamma.
    busy = lambda c, k, vcpu: min(c.executors_per_node * c.cores_per_executor, k / c.workers) / vcpu
    scale = m.speed * busy(new, k1, m.vcpu_new) ** m.gamma_new / busy(old, k0, m.vcpu_old) ** m.gamma_old
    work = steady * scale
    if _hot(s, old):  # a lone task: compare the types at half load, one task per physical core
        slowest *= m.speed * LONE_LOAD**m.gamma_new / LONE_LOAD**m.gamma_old
    elif steady:
        slowest = (slowest - warm) * scale * k0 / k1 + warm * scale  # the slowest task is a first-wave one
    work += warm * scale * first(new, k1)
    return max(work / slots(new), slowest, work / k1) + delta_wave * math.ceil(k1 / slots(new))


def runtime(p: WorkloadProfile, new: Config, delta_wave: float, m: Move) -> float:
    """Model runtime of p's job under `new`, before the job bias. Stages are summed in order."""
    spark = _spark(p)
    return p.uncovered_s + sum(stage_time(s, p.config, new, delta_wave, m, **spark) for s in p.stages)


def predict(p: WorkloadProfile, new: Config, delta_wave: float, m: Move) -> float:
    """p50 runtime under `new`. The source run corrects its own bias, so its own config predicts its runtime."""
    return p.runtime_s * runtime(p, new, delta_wave, m) / runtime(p, p.config, delta_wave, same(m.gamma_old))


def fit_delta_wave(profiles: list[WorkloadProfile]) -> float:
    """Seconds per wave: least squares, through zero, of stage time beyond the packing and slowest-task bound."""
    xy = np.array(
        [
            (
                math.ceil(s.tasks_done / slots(p.config)),
                s.duration_s - max(s.task_time_s[3] / slots(p.config), s.task_time_s[2]),
            )
            for p in profiles
            for s in p.stages
            if s.tasks_done
        ]
    ).reshape(-1, 2)
    return max(float(xy[:, 0] @ xy[:, 1] / (xy[:, 0] @ xy[:, 0])), 0.0) if len(xy) else 0.0


def fit(profiles: list[WorkloadProfile]) -> tuple[float, float]:
    """Per-wave overhead and slowdown exponent for one platform: gamma minimises the median log error of
    predicting each run from the other runs of its job."""
    delta = fit_delta_wave(profiles)
    pairs = [
        (a, b)
        for a in profiles
        for b in profiles
        if a.job == b.job and a is not b and a.config.instance_type == b.config.instance_type
    ]
    error = lambda g: np.median([abs(math.log(predict(a, b.config, delta, same(g)) / b.runtime_s)) for a, b in pairs])
    return delta, float(min(GAMMA_GRID, key=error)) if pairs else 0.0


def change(a: Config, b: Config) -> str:
    """What differs between two configs: 'same config', 'partition size', 'cores' or 'both'."""
    cores = lambda c: (c.instance_type, c.workers, c.executors_per_node, c.cores_per_executor)
    partitions = lambda c: (c.input_split_bytes, c.shuffle_partition_bytes)
    cores_changed, partitions_changed = cores(a) != cores(b), partitions(a) != partitions(b)
    return ("same config", "partition size", "cores", "both")[2 * cores_changed + partitions_changed]


def backtest(
    profiles: list[WorkloadProfile], instances: dict | None = None, machines: dict | None = None
) -> list[tuple[str, str, WorkloadProfile, WorkloadProfile, float, float]]:
    """Predict every complete run from every other run of its job: (job, change, source, target, predicted, actual).
    The constants are fitted on the other jobs only, so no job's runs are used to predict that job. Across machine
    types, the measured factors apply as in estimate()."""
    runs = [p for p in profiles if p.completeness >= MIN_COMPLETENESS]
    rows = []
    for job in sorted({p.job for p in runs}):
        delta, gamma = fit([p for p in runs if p.job != job])
        mine = [p for p in runs if p.job == job]
        for a, b in [(a, b) for a in mine for b in mine if a is not b]:
            m = transfer(a.config.instance_type, b.config.instance_type, gamma, instances, machines)
            rows.append((job, change(a.config, b.config), a, b, predict(a, b.config, delta, m), b.runtime_s))
    return rows


def data(name: str) -> dict:
    """A bundled data file (prices or fitted constants), each recording its source and date."""
    return tomllib.loads(files("tula").joinpath(f"data/{name}.toml").read_text())


class Billing(NamedTuple):
    """How a run's cluster is billed (docs/model.md#cost-and-break-even). None of it is in an event log. Every node is
    billed for max(runtime + overhead_s, minimum) seconds, continuously, with the price file's minimum except on the
    window basis.
    'window': the application's share of a cluster that runs anyway: no overhead, no minimum.
    'lifecycle': a cluster per run, billed from creation to deletion. overhead_s, the provisioning, startup and
      teardown time outside the application, is required: measured or stated by the caller, never estimated here.
    'window+min': the minimum on the application window. It fits neither basis and stays the default of the decision,
      the CLI and the replays until the basis is selected explicitly.
    master: the master nodes' machine type; None prices them as the workers' type."""

    basis: str = "window+min"
    overhead_s: float | None = None
    master: str | None = None


def billed_terms(b: Billing, prices: dict) -> tuple[float, float]:
    """(overhead, minimum) in seconds for b, after checking that b states what its basis needs."""
    if b.basis not in ("window", "lifecycle", "window+min"):
        raise ValueError(f"unknown billing basis {b.basis!r}: window, lifecycle or window+min")
    if (b.basis == "lifecycle") != (b.overhead_s is not None):
        raise ValueError("the lifecycle basis needs the cluster's overhead_s, measured or stated; no other takes one")
    if b.overhead_s is not None and b.overhead_s < 0:
        raise ValueError(f"overhead_s {b.overhead_s} is negative")
    return b.overhead_s or 0, 0 if b.basis == "window" else prices["minimum_seconds"]


def rate(c: Config, prices: dict, master: str | None = None) -> float | None:
    """Price per second of c's cluster, in the price file's currency: every worker and each of the price file's master
    nodes at its machine's on-demand price plus the platform fee on its own vCPUs. The master is the workers' type
    unless `master` names another. Boot disks and storage are not included. None when a type isn't in the price file."""

    def node(t):  # per node-hour
        m = prices["machines"].get(t or "")
        return m and m["per_hour"] + m["vcpu"] * prices["platform_fee_per_vcpu_hour"]

    w, m = node(c.instance_type), node(master or c.instance_type)
    return None if w is None or m is None else (c.workers * w + prices["master_nodes"] * m) / 3600


def cost(c: Config, seconds: float, prices: dict, b: Billing = Billing()) -> float | None:
    """On-demand cost of one run of c taking `seconds`, in the price file's currency: rate × max(seconds + overhead,
    minimum). A measured, forecast or guarded runtime is costed the same way. None when c is unpriced."""
    overhead, minimum = billed_terms(b, prices)
    r = rate(c, prices, b.master)
    return None if r is None else r * max(seconds + overhead, minimum)


def current_cost(runs: list[WorkloadProfile], prices: dict, b: Billing = Billing()) -> float | None:
    """C₀, the baseline every saving is measured from: the median cost of the job's basis runs (one config)."""
    costs = [cost(runs[0].config, p.runtime_s, prices, b) for p in runs]
    return None if costs[0] is None else float(np.median(costs))


def break_even(baseline: float, c: Config, prices: dict, b: Billing = Billing()) -> float | None:
    """T_be in seconds: c costs less than `baseline` exactly when its runtime is under baseline / rate − overhead,
    and the same at T_be. None when no runtime is cheaper, because the overhead or the minimum alone costs the
    baseline or more, or when c is unpriced. T_be / T₀ is the most the job can slow down and still save; on the window
    basis it is rate(current) / rate(c), whatever the runtime model says."""
    overhead, minimum = billed_terms(b, prices)
    r = rate(c, prices, b.master)
    if r is None:
        return None
    affordable = baseline / r  # billed seconds per node the baseline pays for at c's rate
    return None if affordable <= max(overhead, minimum) else affordable - overhead


def move(c: Config, machine: str, machines: dict) -> Config:
    """c's executor layout on another machine type: the same cores per executor, as many executors as the vCPUs
    hold, and the same share of node memory for executors. Overhead keeps the run's ratio to the heap, which is what
    Spark will apply, unless the run had Spark's minimum overhead; then the default factor."""
    if machine == c.instance_type:
        return c
    m = machines[machine]
    share = c.executors_per_node * (c.executor_memory_gib + c.overhead_gib) / machines[c.instance_type]["memory_gib"]
    if c.overhead_gib * 2**30 > MIN_OVERHEAD:
        factor = c.overhead_gib / c.executor_memory_gib
    else:
        factor = DEFAULTS["overhead_factor"]
    cores = min(c.cores_per_executor, m["vcpu"])
    executors = m["vcpu"] // cores
    heap = round(share * m["memory_gib"] * 1024 / executors / (1 + factor))  # MiB; round, so float error loses none
    return replace(
        c,
        instance_type=machine,
        executors_per_node=executors,
        cores_per_executor=cores,
        executor_memory_gib=heap / 1024,
        overhead_gib=max(MIN_OVERHEAD / MB, heap * factor) / 1024,
    )


def search_space(c: Config, prices: dict, types: list[str], max_vcpus: int | None, sizes_mb: list[int]) -> list[Config]:
    """Machine types, worker counts and partition sizes: an experimental multi-configuration search used by no
    public command. Workers start
    at the platform's minimum, and the master nodes count against the vCPU quota; with no quota, the search goes up to
    SEARCH_GROWTH times the current cluster."""
    machines, floor, masters = prices["machines"], prices["min_workers"], prices["master_nodes"]
    quota = max_vcpus or SEARCH_GROWTH * (c.workers + masters) * machines[c.instance_type]["vcpu"]
    return [
        replace(n, workers=w, input_split_bytes=mb * MB, shuffle_partition_bytes=mb * MB)
        for n in (move(c, t, machines) for t in types)
        for w in range(floor, quota // machines[n.instance_type]["vcpu"] - masters + 1)
        for mb in sizes_mb
    ]


def fits_memory(p: WorkloadProfile, new: Config, headroom: float = MEMORY_HEADROOM) -> bool:
    """Memory check: bigger partitions mean more memory per task. Each stage's largest task memory, grown with its bytes
    per task (a hot partition's doesn't shrink), must stay under `headroom` of the execution memory a task gets, or
    under the share it used in the measured run: a lone task can borrow from idle cores, and that run succeeded. A stage
    that spilled never gets bigger tasks. A shuffle stage with no task memory recorded (older Spark builds) keeps its
    partition size and memory per task: there is nothing to check a change against."""
    fraction = p.extensions.get("spark", {}).get("memory_fraction", DEFAULTS["memory_fraction"])  # the run's setting
    per_task = lambda c: (c.executor_memory_gib * 2**30 - RESERVED_MEMORY) * fraction / c.cores_per_executor
    for s in p.stages:
        if not s.tasks_done or not (s.input_bytes or s.shuffle_read_bytes):
            continue
        grow = s.tasks_done / tasks(s, p.config, new, **_spark(p))
        missing = s.shuffle_read_bytes and not s.peak_memory_max_bytes
        had = s.peak_memory_max_bytes / per_task(p.config)
        needs = s.peak_memory_max_bytes * (1 if _hot(s, p.config) else grow) / per_task(new)
        if (
            needs > max(headroom, had)
            or (grow > 1 and (s.spill_disk_bytes or missing))
            or (missing and per_task(new) < per_task(p.config))
        ):
            return False
    return True


_dynamic = lambda p: p.extensions.get("spark", {}).get("dynamic_allocation", False)
_gpu = lambda p: p.extensions.get("spark", {}).get("gpu", False)


def basis(profiles: list[WorkloadProfile], job: str) -> list[WorkloadProfile]:
    """The job's complete runs at its latest config: every prediction for the job starts from these. CPU runs come
    first, since a GPU run can't be forecast. So do runs with fixed executors: dynamic allocation starts executors as work arrives, which made a run 18% slower on
    Dataproc in the saved benchmark grid."""
    runs = [p for p in profiles if p.job == job and p.completeness >= MIN_COMPLETENESS]
    if not runs:
        raise ValueError(f"no complete run of {job!r}; ingest its event logs first")
    runs = [p for p in runs if not _gpu(p)] or runs
    runs = [p for p in runs if not _dynamic(p)] or runs
    latest = max(runs, key=lambda p: p.started_at).config
    return [p for p in runs if p.config == latest]


def conditions(basis_runs: list[WorkloadProfile], run: WorkloadProfile) -> list[str]:
    """What changed between a prediction's basis runs and the run that scores it; empty when conditions held. Only
    scores where they held feed the job's own p95 bound. Thresholds are starting values."""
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


def conformal(residuals: list[float], q: float = 0.95) -> float | None:
    """Split-conformal bound on log(actual / predicted) residuals: the ceil(q (n + 1))-th smallest, counting from one.
    None when that rank is past the sample, below 19 residuals at q = 0.95: the sample has no finite bound, and clipping
    the rank to the largest residual would claim more coverage than it gives."""
    r, k = sorted(residuals), math.ceil(round(q * (len(residuals) + 1), 9))  # round: 0.95 x 40 must give rank 38
    return r[k - 1] if k <= len(r) else None


def factors(instances: dict | None, machine: str, constants: dict) -> tuple[float, float, bool]:
    """Per-core speed and gamma for a machine type, and whether they were measured; unmeasured types are assumed
    equal per core and get gamma from the constants."""
    instances = instances or {"machines": {}, "reference": ""}
    m = instances["machines"].get(machine)
    if m:
        return m["speed"], m.get("gamma", constants["gamma"]), True
    return 1.0, constants["gamma"], machine == instances["reference"]


def transfer(old: str, new: str, gamma: float, instances: dict | None, machines: dict | None) -> Move:
    """How work moves from the old machine type to the new: measured speed and gamma for each (else equal speed and
    the given gamma), and vCPUs, since tasks slow down with the share of a node that is busy. A full 8-vCPU node is
    then no slower per task than a full 4-vCPU one (machine-type calibration)."""
    (so, go, _), (sn, gn, _) = (factors(instances, t, {"gamma": gamma}) for t in (old, new))
    return same(gn) if old == new else Move(go, gn, so / sn, machines[old]["vcpu"], machines[new]["vcpu"])


def estimate(
    runs: list[WorkloadProfile],
    new: Config,
    constants: dict,
    own: list[float] = (),
    instances: dict | None = None,
    machines: dict | None = None,
) -> tuple[float, float]:
    """Point runtime (median over basis runs) and an empirical upper bound. Own residuals give a nominal
    conformal bound at 19 scores; otherwise use the in-sample class preset. Neither establishes p95 coverage
    on new workloads/clusters; calibration requires comparable, exchangeable scores and separate validation."""
    moved = lambda p: transfer(p.config.instance_type, new.instance_type, constants["gamma"], instances, machines)
    p50 = float(np.median([predict(p, new, constants["delta_wave_s"], moved(p)) for p in runs]))
    q = conformal(own)
    return p50, p50 * math.exp(constants["p95_log_residual"][runs[0].shape()["class"]] if q is None else q)


def _work(p: WorkloadProfile) -> tuple[float, float]:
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
    work, every = _work(p)  # task-seconds, without and with the warm-up
    if p.runtime_s - every / (s * c.workers) < 0:
        raise ValueError(
            f"{every:.0f} task-seconds can't run in {p.runtime_s:.0f} s on {s * c.workers} slots: the "
            "recorded executors are not the ones that ran"
        )
    change = (c.workers - workers) / (s * workers * c.workers)  # 1/(s N) − 1/(s N₀), per task-second
    point, warm = p.runtime_s + work * change, p.runtime_s + every * change
    return Range(point, min(point, warm), max(point, warm))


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


class Decision(NamedTuple):
    verdict: str  # 'test', 'keep', 'no supported downsizing decision', 'estimate only' or 'inspect only'
    workers: int  # the count to test, else the current one
    why: str
    evidence: str  # the runtime estimate, the trial policy with its margin, and the billing basis
    rows: list[dict]  # one per allowed count and the current one, most workers first
    analysis: dict  # the mathematics without the trial policy (docs/model.md); empty for 'inspect only'


def economic_optimum(A: float, D: float, r: float, minimum: float = 0) -> tuple[float | None, str]:
    """Continuous cost (N+r) max(D+A/N, minimum), N > 0; D includes lifecycle overhead.
    None means no unique positive minimizer: increasing costs approach an excluded zero boundary;
    flat costs have every positive N as a minimizer. Infinity denotes an unattained limit as N grows.
    For A*r > 0 the minimum clips the smooth optimum at the kink A/(minimum-D).
    Enumeration still decides over allowed positive counts, including ties and SLA/resource constraints."""
    if min(A, D, r, minimum) < 0:
        raise ValueError("economic inputs must be nonnegative")
    if A * r == 0:
        if max(D, minimum) == 0:
            return None, "flat"
        if D == 0 and A > 0:  # r=0: flat until the minimum binds, increasing thereafter
            return A / minimum, "flat through kink"
        return None, "increasing"
    smooth = math.sqrt(A * r / D) if D else math.inf
    kink = A / (minimum - D) if minimum > D else math.inf
    optimum = min(smooth, kink)
    return optimum, "decreasing" if math.isinf(optimum) else "interior"


RESOURCE = ("platform minimum", "task memory", "vCPU quota")  # checks a count fails whatever its runtime
# The numbers in each count's row of a Decision, between its "workers" and its "reason".
_ROW_KEYS = (
    "point",
    "low",
    "high",
    "guarded",
    "cost",
    "cost_point",
    "saving",
    "break_even",
    "sla_slack",
    "cost_slack",
    "loses_saving",
    "rank",
)


def _median_range(runs: list[WorkloadProfile], workers: int) -> Range:
    """two_number() for each run, then the median over the runs of each end of the range."""
    ends = zip(*(two_number(p, workers) for p in runs))
    return Range(*(float(np.median(x)) for x in ends))


def _economics(runs: list[WorkloadProfile], c: Config, prices: dict, billing: Billing, rows: list[dict]) -> dict:
    """decide()'s closed-form analysis for two_number() on the job's own runs: the medians of B, A = W/s and the
    chain floor, r = master price / worker price, and N_econ without and with the billing minimum."""
    s = c.executors_per_node * c.cores_per_executor
    overhead, minimum = billed_terms(billing, prices)
    A = float(np.median([_work(p)[0] / s for p in runs]))
    B = float(np.median([p.runtime_s - _work(p)[0] / (s * c.workers) for p in runs]))
    masters = rate(replace(c, workers=0), prices, billing.master)
    r = masters / (rate(replace(c, workers=1), prices, billing.master) - masters)
    n_econ, trend = economic_optimum(A, B + overhead, r)
    billed_econ, billed_trend = economic_optimum(A, B + overhead, r, minimum)
    return {
        "fixed_s": B,
        "work_s": A,
        "price_ratio": r,
        "n_econ": n_econ,
        "economic_shape": trend,
        "floor_s": float(np.median([floor(p) for p in runs])),
        "n_econ_billed": billed_econ,
        "billed_economic_shape": billed_trend,
        "minimum_binds": any(x["point"] is not None and x["point"] + overhead < minimum for x in rows),
    }


def decide(
    runs: list[WorkloadProfile],
    allowed: list[int],
    sla: float | None,
    prices: dict,
    constants: dict,
    own: list[float] = (),
    instances: dict | None = None,
    max_vcpus: int | None = None,
    billing: Billing = Billing(),
    margin: float | None = None,
    estimator: str = "two-number",
    forecast: Callable[[Config], Range] | None = None,
    guard_cost: bool = False,
) -> Decision:
    """The worker-count decision (docs/model.md#cost-and-break-even), the one `tula recommend`, evaluate() and the
    benchmark replays make. From the job's runs at its current config, every allowed count and the current one is
    forecast with only the worker count changed: by two_number() (the median over the runs of each end of the range), by
    the stage estimator kept for comparison (estimator='stage', a range of zero width), or by `forecast` in a what-if
    replay. Each is priced on `billing` against C₀, the median cost of the runs, and gets its break-even runtime and
    both margins at the range end.

    The trial policy is level B: cost compared at the range end, the SLA checked at the range end × (1 + margin), the
    "guarded" runtime. With no margin given it is the grid preset, e^q − 1 for the job's class from `constants`:
    empirical, fitted in-sample on one Dataproc grid. A count is rejected for the first of: the platform minimum, task
    memory, the vCPU quota (master included), a guarded runtime over the SLA (equal passes), a cost no lower than C₀, or
    more workers than now, which is outside the trial scope. The job's own scores (`own`) are reported, not used: they
    aren't yet filtered by model version.

    Verdicts: 'inspect only' for a run the estimate can't use or an unpriced machine; 'estimate only' without an SLA;
    'no supported downsizing decision' when the current count's median runtime misses the SLA; else 'test' with the
    cheapest eligible smaller count (ties: the lower guarded runtime, then the smaller change), else 'keep'.
    `analysis` holds the mathematics alone: C₀, the optimum over every allowed count at the point estimate with no
    margin, the smallest count meeting the SLA there, the margin the trial policy applied, and for two_number() on its
    own runs the medians of B, A = W/s and the chain floor (floor(), reported and never used to decide),
    r = master price / worker price and N_econ = √(A r / (B + overhead)): continuous, exact for one run, and
    not valid where the billing minimum binds, which `minimum_binds` flags. The decision enumerates; N_econ only
    explains it. `guard_cost` is the comparison policy that also prices candidates at the guarded runtime;
    it never inflates the measured baseline."""
    if max_vcpus is not None and max_vcpus < 1:
        raise ValueError("max_vcpus must be a positive integer")
    if not runs:
        return Decision("inspect only", 0, "no complete run of the job: ingest its event logs first", "", [], {})
    c, cls = runs[0].config, runs[0].shape()["class"]
    if any(p.config != c for p in runs):
        return Decision("inspect only", c.workers, "the runs are at more than one config", "", [], {})
    if rate(c, prices, billing.master) is None:
        return Decision(
            "inspect only",
            c.workers,
            f"no price for {billing.master or c.instance_type} in {prices['source']}",
            "",
            [],
            {},
        )
    if margin is not None and margin < 0:
        raise ValueError(f"margin {margin} is negative")
    analytic = forecast is None and estimator == "two-number"
    if forecast is not None:
        method = "a supplied forecast"
    elif analytic:
        try:
            for p in runs:
                two_number(p, c.workers)
        except ValueError as e:
            return Decision("inspect only", c.workers, str(e), "", [], {})
        forecast = lambda n: _median_range(runs, n.workers)
        method = "two-number estimate"
    elif estimator == "stage":
        forecast = lambda n: Range(*[estimate(runs, n, constants, (), instances, prices["machines"])[0]] * 3)
        method = "stage forecast"
    else:
        raise ValueError(f"unknown estimator {estimator!r}: two-number or stage")
    factor = math.exp(constants["p95_log_residual"][cls]) if margin is None else 1 + margin
    if margin is None:
        policy = (
            f"level B: the range end, with the grid margin +{factor - 1:.1%} for {cls} jobs on the SLA check "
            "(empirical, fitted in-sample on one Dataproc grid)"
        )
    else:
        policy = f"level B: the range end, with a stated margin +{margin:.1%} on the SLA check"
    evidence = [
        policy,
        f"cost at the {'guarded runtime' if guard_cost else 'range end'}",
        "guarded runtime is not a calibrated p95",
        method,
        f"billing {billing.basis}",
    ]
    q = conformal(own)
    if q is not None:
        evidence.append(
            f"the job's own {len(own)} scores would give level C at +{math.exp(q) - 1:.1%}, unused until "
            "they are filtered by model version"
        )

    baseline, now = current_cost(runs, prices, billing), float(np.median([p.runtime_s for p in runs]))
    vcpu = prices["machines"][c.instance_type]["vcpu"]
    least = max(1, prices["min_workers"])
    rows = []
    for w in sorted({*allowed, c.workers}, reverse=True):
        n = replace(c, workers=w)
        row = {"workers": w, **dict.fromkeys(_ROW_KEYS)}
        if w != c.workers and w < least:
            rows.append({**row, "reason": f"platform minimum: {prices['min_workers']} workers"})
            continue
        t = forecast(n)
        row.update(
            point=t.point,
            low=t.low,
            high=t.high,
            guarded=t.high * factor,
            cost=cost(n, t.high * (factor if guard_cost else 1), prices, billing),
            cost_point=cost(n, t.point, prices, billing),
            break_even=None if w == c.workers else break_even(baseline, n, prices, billing),
        )
        row.update(
            saving=baseline - row["cost"],
            sla_slack=None if sla is None or t.high == 0 else sla / t.high - 1,
            cost_slack=None if row["break_even"] is None or t.high == 0 else row["break_even"] / t.high - 1,
        )
        if w == c.workers:
            reason = "current count"
        elif not all(fits_memory(p, n) for p in runs):
            reason = "task memory"
        elif max_vcpus and (w + prices["master_nodes"]) * vcpu > max_vcpus:
            reason = "vCPU quota"
        elif sla is not None and row["guarded"] > sla:
            reason = "guarded runtime over the SLA"
        elif row["cost"] >= baseline:
            reason = "no cheaper than the baseline"
        elif w > c.workers:
            reason = "more workers than now: outside the trial scope"
        else:
            reason = ""
        # It meets the SLA guarded, but costs no less than now.
        row["loses_saving"] = (
            w != c.workers
            and sla is not None
            and row["guarded"] <= sla
            and cost(n, row["guarded"], prices, billing) >= baseline
        )
        rows.append({**row, "reason": reason})

    eligible = sorted(
        (r for r in rows if not r["reason"]), key=lambda r: (r["cost"], r["guarded"], c.workers - r["workers"])
    )
    for i, r in enumerate(eligible, 1):
        r["rank"] = i
    fits = [r for r in rows if r["point"] is not None and not r["reason"].startswith(RESOURCE)]
    meets = [r for r in fits if sla is None or r["point"] <= sla]
    best = min(
        meets,
        key=lambda r: (
            baseline if r["workers"] == c.workers else r["cost_point"],
            r["point"],
            abs(r["workers"] - c.workers),
            r["workers"],
        ),
        default=None,
    )
    analysis = {
        "baseline_cost": baseline,
        "runtime_s": now,
        "optimum": best and best["workers"],
        "margin": factor - 1,
        "n_sla": min((r["workers"] for r in meets), default=None) if sla is not None else None,
    }
    if analytic:
        analysis.update(_economics(runs, c, prices, billing, rows))

    decision = lambda verdict, workers, why: Decision(verdict, workers, why, "; ".join(evidence), rows, analysis)
    if sla is None:
        return decision(
            "estimate only",
            c.workers,
            f"no runtime limit (SLA): the cheapest allowed count is {analysis['optimum']} workers at the point "
            "estimate; give a limit for a trial",
        )
    if now > sla:
        if analysis["n_sla"]:
            sla_count = f"at the point estimate {analysis['n_sla']} workers would meet it"
        else:
            sla_count = "no allowed count meets it at the point estimate"
        return decision(
            "no supported downsizing decision",
            c.workers,
            f"the current count's median runtime, {now:.0f}s, is over the {sla:.0f}s limit; {sla_count}",
        )
    if eligible:
        pick = eligible[0]
        why = "the cheapest smaller count whose guarded runtime meets the limit"
        if pick["loses_saving"]:
            why += (
                f"; at its guarded runtime, {pick['guarded']:.0f}s, it would cost no less than now: the margin "
                "protects the limit, not the saving"
            )
        return decision("test", pick["workers"], why)
    if any(r["workers"] < c.workers for r in rows):
        return decision("keep", c.workers, "no smaller count passes every check")
    return decision("keep", c.workers, "no allowed count is below the current one")


def fit_instances(profiles: list[WorkloadProfile], reference: str) -> dict[str, dict]:
    """Per-core speed (relative to `reference`, all cores busy) and gamma per machine type, from hardware-job runs:
    every task does the same work on any machine, so mean task times compare machines directly."""
    times: dict[tuple, list] = {}
    for p in profiles:
        c = p.config
        times.setdefault((c.instance_type, c.executors_per_node * c.cores_per_executor), []).append(
            [s.task_time_s[3] / s.tasks_done for s in p.stages if s.tasks_done > 1]
        )
    mean = {k: np.exp(np.log(np.array(v)).mean(axis=0)) for k, v in times.items()}  # per stage, over repeats
    full = {t: mean[t, max(n for u, n in mean if u == t)] for t, _ in mean}
    out = {}
    for t, at_full in full.items():
        busy = sorted(n for u, n in mean if u == t)
        x = np.array([math.log(n / busy[0]) for n in busy[1:] for _ in at_full])
        y = np.concatenate([np.log(mean[t, n] / mean[t, busy[0]]) for n in busy[1:]]) if len(busy) > 1 else np.array([])
        out[t] = {"speed": round(float(np.exp(np.log(full[reference] / at_full).mean())), 3)}
        if len(x):
            out[t]["gamma"] = round(float(x @ y / (x @ x)), 2)
    return out


def held_out(
    profiles: list[WorkloadProfile], constants: dict, instances: dict | None = None, machines: dict | None = None
) -> dict[str, tuple[list[float], list[bool]]]:
    """Backtest errors and p95 coverage per workload class for a validation check on a grid. Each config's latest
    run is held out: its predictions from other configs are judged by a p95 bound fitted on predictions between the
    job's other runs, so no run checks a bound it helped fit, as target or as source. Repeats of one config only measure
    noise, so they are left out. A class with nothing else to fit on uses the bundled bound."""
    runs = sorted((p for p in profiles if p.completeness >= MIN_COMPLETENESS), key=lambda p: p.started_at)
    latest, cls = {(p.job, p.config): p for p in runs}, {p.job: p.shape()["class"] for p in runs}
    rows: dict[str, list] = {}
    for job, change_, a, b, predicted, actual in backtest(runs, instances, machines):
        held = b is latest[job, b.config]
        if change_ != "same config" and (held or a is not latest[job, a.config]):
            rows.setdefault(cls[job], []).append((held, math.log(actual / predicted)))
    out = {}
    for c, r in rows.items():
        fit = [x for held, x in r if not held]
        q = conformal(fit)
        q = constants["p95_log_residual"][c] if q is None else q
        out[c] = ([abs(1 - math.exp(-x)) for held, x in r if held], [x <= q for held, x in r if held])
    return out


def gate1(errors: list[float], covered: list[bool]) -> str:
    """Validation check for one workload class: enough predictions, low enough error, high enough p95 coverage."""
    n = len(errors)
    mape = float(np.mean(errors)) if errors else 0.0
    coverage = float(np.mean(covered)) if covered else 0.0
    if n < GATE1["predictions"]:
        verdict = "too few predictions"
    elif mape <= GATE1["mape"] and coverage >= GATE1["coverage"]:
        verdict = "pass"
    else:
        verdict = "fail"
    return f"{n:5} {mape:6.1%} {coverage:9.0%}   {verdict}"


def naive_workers(input_bytes: float, min_workers: int) -> int:
    """The volume-sizing baseline: fixed-size partitions and a fixed number of them per node."""
    return max(min_workers, math.ceil(input_bytes / NAIVE["partition_bytes"] / NAIVE["partitions_per_node"]))


def evaluate(
    runs: list[WorkloadProfile],
    job: str,
    source: Config,
    sla: float,
    constants: dict,
    prices: dict,
    instances: dict | None = None,
    seed: int = 0,
    estimator: str = "stage",
    billing: Billing = Billing(),
    margin: float | None = None,
    forecast: Callable[[Config], Range] | None = None,
    guard_cost: bool = False,
    intervals: bool = True,
) -> dict:
    """Benchmark decision check for one job on a benchmark grid, worker count only. decide() chooses from the runs at
    `source` alone, among the grid's worker counts at the source's other settings; the estimator, billing, margin,
    forecast and cost guard are passed to it unchanged. The stage estimator stays the default for this benchmark
    comparison. The grid's runs then judge the choice against
    the cheapest count at or below the source that met the SLA in every repeat, and against the source and naive
    volume-sizing counts. intervals=False skips the bootstrap."""
    by: dict[Config, list[WorkloadProfile]] = {}
    for p in runs:
        if p.job == job and p.completeness >= MIN_COMPLETENESS and replace(p.config, workers=source.workers) == source:
            by.setdefault(p.config, []).append(p)
    d = decide(
        by[source],
        [c.workers for c in by],
        sla,
        prices,
        constants,
        (),
        instances,
        estimator=estimator,
        billing=billing,
        margin=margin,
        forecast=forecast,
        guard_cost=guard_cost,
    )
    pick = replace(source, workers=d.workers)
    if not d.rows:
        return {"decision": d, "pick": pick, "best": None}  # no price: nothing to cost
    costs = {c: np.array([cost(c, p.runtime_s, prices, billing) for p in rs]) for c, rs in by.items()}
    best = min(
        (c for c, rs in by.items() if c.workers <= source.workers and max(p.runtime_s for p in rs) <= sla),
        key=lambda c: (np.median(costs[c]), c.workers),
        default=None,
    )
    if best is None:
        return {"decision": d, "pick": pick, "best": best}  # no count at or below the source met the SLA every time
    naive = min(by, key=lambda c: abs(c.workers - naive_workers(by[source][0].input_bytes, prices["min_workers"])))
    rng = np.random.default_rng(seed)
    # The saving against `base`: median and 95% interval over bootstrap resamples of each config's repeats.
    resampled = lambda base: [
        1 - rng.choice(costs[pick]).mean() / rng.choice(costs[base]).mean() for _ in range(BOOTSTRAP)
    ]
    saving = lambda base: np.percentile(resampled(base), [2.5, 50, 97.5]).round(3).tolist()
    return {
        "decision": d,
        "pick": pick,
        "best": best,
        "regret": float(np.median(costs[pick]) / np.median(costs[best]) - 1),
        "sla_misses": sum(p.runtime_s > sla for p in by[pick]),
        "repeats": len(by[pick]),
        "saving_vs_source": saving(source) if intervals else None,
        "saving_vs_naive": saving(naive) if intervals else None,
        "naive": naive,
    }


class TomlPrices:
    """First-party price provider plugin: the bundled price files."""

    def prices(self, name: str) -> dict:
        return data(f"prices/{name}")
