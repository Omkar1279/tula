"""The worker-count decision, decide(): the only one `tula recommend`, the benchmarks and evaluation.evaluate make."""

import math
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from msgspec.structs import replace

from .cost import Billing, billed_terms, break_even, cost, current_cost, economic_optimum, rate
from .runtime import Range, floor, median_range, task_seconds, two_number
from .schema import Config, WorkloadProfile
from .stage import conformal, estimate, fits_memory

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


class Decision(NamedTuple):
    verdict: str  # 'test', 'keep', 'no supported downsizing decision', 'estimate only' or 'inspect only'
    workers: int  # the count to test, else the current one
    why: str
    evidence: str  # the runtime estimate, the trial policy with its margin, and the billing basis
    rows: list[dict]  # one per allowed count and the current one, most workers first
    analysis: dict  # the mathematics without the trial policy (docs/model.md); empty for 'inspect only'


def _economics(runs: list[WorkloadProfile], c: Config, prices: dict, billing: Billing, rows: list[dict]) -> dict:
    """decide()'s closed-form analysis for two_number() on the job's own runs: the medians of B, A = W/s and the
    chain floor, r = master price / worker price, and N_econ without and with the billing minimum."""
    s = c.executors_per_node * c.cores_per_executor
    overhead, minimum = billed_terms(billing, prices)
    A = float(np.median([task_seconds(p)[0] / s for p in runs]))
    B = float(np.median([p.runtime_s - task_seconds(p)[0] / (s * c.workers) for p in runs]))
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
        forecast = lambda n: median_range(runs, n.workers)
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
