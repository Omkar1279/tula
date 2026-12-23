"""The worker-count decision, decide(): the only one `tula recommend`, the benchmarks and evaluation.evaluate make."""

import math
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from msgspec.structs import replace

from .cost import Billing, billed_terms, break_even, cost, current_cost, economic_optimum, rate
from .runtime import Range, floor, median_range, task_seconds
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


class _Case(NamedTuple):
    """What every count is judged on."""

    runs: list[WorkloadProfile]
    baseline: float  # C₀, the cost every candidate must beat
    forecast: Callable[[Config], Range]
    factor: float  # 1 + the margin on the SLA check
    sla: float | None
    max_vcpus: int | None
    prices: dict
    billing: Billing
    guard_cost: bool

    @property
    def now(self) -> Config:
        return self.runs[0].config

    def cost(self, c: Config, seconds: float) -> float:
        return cost(c, seconds, self.prices, self.billing)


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
    if why := _unusable(runs, prices, billing):
        return Decision("inspect only", runs[0].config.workers if runs else 0, why, "", [], {})
    if margin is not None and margin < 0:
        raise ValueError(f"margin {margin} is negative")
    analytic, method = forecast is None and estimator == "two-number", "a supplied forecast"
    if forecast is None:
        forecast, method = _forecaster(estimator, runs, prices, constants, instances)
    if analytic:
        try:
            forecast(runs[0].config)
        except ValueError as e:  # runs the two-number estimate can't use
            return Decision("inspect only", runs[0].config.workers, str(e), "", [], {})

    preset = constants["p95_log_residual"]
    factor = math.exp(preset[runs[0].shape()["class"]]) if margin is None else 1 + margin
    baseline = current_cost(runs, prices, billing)
    case = _Case(runs, baseline, forecast, factor, sla, max_vcpus, prices, billing, guard_cost)
    rows = [_row(case, w) for w in sorted({*allowed, case.now.workers}, reverse=True)]
    eligible = _rank(case, rows)
    analysis = _analysis(case, rows)
    if analytic:
        analysis.update(_economics(runs, case.now, prices, billing, rows))
    verdict, workers, why = _verdict(case, rows, eligible, analysis)
    return Decision(verdict, workers, why, "; ".join(_evidence(case, margin, method, own)), rows, analysis)


def _unusable(runs: list[WorkloadProfile], prices: dict, billing: Billing) -> str | None:
    """Why no decision can be made from these runs, whatever the estimator."""
    if not runs:
        return "no complete run of the job: ingest its event logs first"
    c = runs[0].config
    if any(p.config != c for p in runs):
        return "the runs are at more than one config"
    if rate(c, prices, billing.master) is None:
        return f"no price for {billing.master or c.instance_type} in {prices['source']}"
    return None


def _forecaster(
    estimator: str, runs: list[WorkloadProfile], prices: dict, constants: dict, instances: dict | None
) -> tuple[Callable[[Config], Range], str]:
    """The named estimator as a function of the config, and what the evidence calls it."""
    if estimator == "two-number":
        return lambda c: median_range(runs, c.workers), "two-number estimate"
    if estimator == "stage":
        point = lambda c: estimate(runs, c, constants, (), instances, prices["machines"])[0]
        return lambda c: Range(*[point(c)] * 3), "stage forecast"
    raise ValueError(f"unknown estimator {estimator!r}: two-number or stage")


def _row(case: _Case, workers: int) -> dict:
    """One count's forecast, costs and margins, and the first check it fails."""
    c, sla, current = replace(case.now, workers=workers), case.sla, workers == case.now.workers
    row = {"workers": workers, **dict.fromkeys(_ROW_KEYS)}
    if not current and workers < max(1, case.prices["min_workers"]):
        return {**row, "reason": f"platform minimum: {case.prices['min_workers']} workers"}
    t = case.forecast(c)
    guarded = t.high * case.factor
    spent = case.cost(c, guarded if case.guard_cost else t.high)
    slowest = None if current else break_even(case.baseline, c, case.prices, case.billing)
    row.update(
        point=t.point,
        low=t.low,
        high=t.high,
        guarded=guarded,
        cost=spent,
        cost_point=case.cost(c, t.point),
        saving=case.baseline - spent,
        break_even=slowest,
        sla_slack=None if sla is None or t.high == 0 else sla / t.high - 1,
        cost_slack=None if slowest is None or t.high == 0 else slowest / t.high - 1,
        # It meets the SLA guarded, but costs no less than now.
        loses_saving=(not current and sla is not None and guarded <= sla and case.cost(c, guarded) >= case.baseline),
    )
    return {**row, "reason": _rejection(case, c, guarded, spent)}


def _rejection(case: _Case, c: Config, guarded: float, spent: float) -> str:
    """The first check a count fails, in the policy's order; empty when it passes them all."""
    if c.workers == case.now.workers:
        return "current count"
    if not all(fits_memory(p, c) for p in case.runs):
        return "task memory"
    vcpus = (c.workers + case.prices["master_nodes"]) * case.prices["machines"][c.instance_type]["vcpu"]
    if case.max_vcpus and vcpus > case.max_vcpus:
        return "vCPU quota"
    if case.sla is not None and guarded > case.sla:
        return "guarded runtime over the SLA"
    if spent >= case.baseline:
        return "no cheaper than the baseline"
    if c.workers > case.now.workers:
        return "more workers than now: outside the trial scope"
    return ""


def _rank(case: _Case, rows: list[dict]) -> list[dict]:
    """The rows that pass every check, best first, each given its rank."""
    eligible = [r for r in rows if not r["reason"]]
    eligible.sort(key=lambda r: (r["cost"], r["guarded"], case.now.workers - r["workers"]))
    for i, r in enumerate(eligible, 1):
        r["rank"] = i
    return eligible


def _analysis(case: _Case, rows: list[dict]) -> dict:
    """The mathematics without the trial policy: the cheapest and the smallest count that meet the SLA at the point
    estimate with no margin."""
    now = case.now.workers
    fits = [r for r in rows if r["point"] is not None and not r["reason"].startswith(RESOURCE)]
    meets = [r for r in fits if case.sla is None or r["point"] <= case.sla]
    cheapest = lambda r: (
        case.baseline if r["workers"] == now else r["cost_point"],
        r["point"],
        abs(r["workers"] - now),
        r["workers"],
    )
    best = min(meets, key=cheapest, default=None)
    return {
        "baseline_cost": case.baseline,
        "runtime_s": float(np.median([p.runtime_s for p in case.runs])),
        "optimum": best and best["workers"],
        "margin": case.factor - 1,
        "n_sla": min((r["workers"] for r in meets), default=None) if case.sla is not None else None,
    }


def _verdict(case: _Case, rows: list[dict], eligible: list[dict], analysis: dict) -> tuple[str, int, str]:
    """The verdict, the count it names and why."""
    now, runtime = case.now.workers, analysis["runtime_s"]
    if case.sla is None:
        why = (
            f"no runtime limit (SLA): the cheapest allowed count is {analysis['optimum']} workers at the point "
            "estimate; give a limit for a trial"
        )
        return "estimate only", now, why
    if runtime > case.sla:
        meets = "no allowed count meets it at the point estimate"
        if analysis["n_sla"]:
            meets = f"at the point estimate {analysis['n_sla']} workers would meet it"
        why = f"the current count's median runtime, {runtime:.0f}s, is over the {case.sla:.0f}s limit; {meets}"
        return "no supported downsizing decision", now, why
    if eligible:
        pick, why = eligible[0], "the cheapest smaller count whose guarded runtime meets the limit"
        if pick["loses_saving"]:
            why += (
                f"; at its guarded runtime, {pick['guarded']:.0f}s, it would cost no less than now: the margin "
                "protects the limit, not the saving"
            )
        return "test", pick["workers"], why
    if any(r["workers"] < now for r in rows):
        return "keep", now, "no smaller count passes every check"
    return "keep", now, "no allowed count is below the current one"


def _evidence(case: _Case, margin: float | None, method: str, own: list[float]) -> list[str]:
    """What the decision rests on: the trial policy, the estimate and the billing basis."""
    if margin is None:
        policy = (
            f"the grid margin +{case.factor - 1:.1%} for {case.runs[0].shape()['class']} jobs on the SLA check "
            "(empirical, fitted in-sample on one Dataproc grid)"
        )
    else:
        policy = f"a stated margin +{margin:.1%} on the SLA check"
    evidence = [
        f"level B: the range end, with {policy}",
        f"cost at the {'guarded runtime' if case.guard_cost else 'range end'}",
        "guarded runtime is not a calibrated p95",
        method,
        f"billing {case.billing.basis}",
    ]
    q = conformal(own)
    if q is not None:
        evidence.append(
            f"the job's own {len(own)} scores would give level C at +{math.exp(q) - 1:.1%}, unused until "
            "they are filtered by model version"
        )
    return evidence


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
