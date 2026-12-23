"""The stage estimator, experimental: a job's runtime under any other Config, stage by stage, from one measured run.

Stage time is perfect packing or the slowest task, whichever is longer, plus an overhead per wave of tasks. Tasks slow
down as more of them run at once on a node: task time grows as (tasks at once) ** gamma, one number per instance type
fitted on its benchmark runs. The local grid found 0.55 on an Apple M5 for CPU, memory and I/O alike: memory stalls
count as CPU time, so splitting task time into CPU and I/O didn't explain it. Across machine types, one per-core speed
factor comes from the hardware job. `tula recommend` uses it for the memory check only;
its runtime comes from runtime.two_number (docs/model.md#runtime-estimate).
"""

import math
from typing import NamedTuple

import numpy as np
from msgspec.structs import replace

from .schema import DEFAULTS, MIN_OVERHEAD, RESERVED_MEMORY, Config, Stage, WorkloadProfile

MB = 2**20
MEMORY_HEADROOM = 0.8  # share of a task's execution memory a grown task may use
# A hot partition's lone task: compare machine types at half load, one task per physical core (the calibration data).
LONE_LOAD = 0.5
SEARCH_GROWTH = 4  # with no vCPU quota set, search up to 4x the current cluster
GAMMA_GRID = np.arange(0, 1.01, 0.05)  # fit resolution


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
