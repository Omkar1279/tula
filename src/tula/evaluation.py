"""How good the estimates and decisions are, judged on saved runs: the replay backtest, the held-out validation check
and the benchmark decision check. `tula accuracy --research` and the benchmarks use it; no decision does."""

import math
from collections.abc import Callable

import numpy as np
from msgspec.structs import replace

from .cost import Billing, cost
from .decision import decide
from .runtime import MIN_COMPLETENESS, Range
from .schema import Config, WorkloadProfile
from .stage import MB, conformal, fit, predict, transfer

GATE1 = {"predictions": 30, "mape": 0.25, "coverage": 0.9}  # the validation criteria
NAIVE = {"partition_bytes": 128 * MB, "partitions_per_node": 150}  # the volume-sizing baseline
BOOTSTRAP = 2000  # resamples for savings intervals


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
