"""The wording of every report: the messages grouped by kind, then the parts of each command's report, each a
function that returns its text. Every runtime, cost and decision is computed elsewhere; the commands in cli.py choose
what to print."""

import hashlib
import json
import statistics
from typing import NamedTuple

from .cost import Billing, billed_terms, cost, current_cost, rate
from .decision import Decision
from .evaluation import gate1
from .schema import Config, Prediction, WorkloadProfile

ERRORS = {
    "duration": "{!r} is not a positive duration such as 85s, 120m or 2h (a bare number is seconds)",
    "margin": "{!r} is not a margin of zero or more, such as 10% or 0.1",
    "margin unit": "{!r} would be a margin of {:.0%}: write {}% or {:g}",
    "billing": '{config}: billing: {error}. Give cluster_overhead_s with billing = "lifecycle" only.',
    "workers": "{config}: workers must be positive integers",
    "max_vcpus": "{config}: max_vcpus must be a positive integer",
    "no history": "no history at {db}: ingest event logs first: tula ingest <folder>",
    "empty history": "no runs of {job!r} in this history; ingest its event logs first: tula ingest <folder>",
    "unknown job": "no runs of {job!r} in this history; its jobs: {jobs}",
    "no complete run": "no complete run of {job!r}: {hint}",
    "unknown machine": (
        "{job}'s machine type is unknown, since event logs don't record it: pass --instance-type, or set "
        "instance_type under [jobs.{job}] in {config}"
    ),
    "all skipped": "nothing ingested: every input was skipped",
    "no logs": "nothing ingested: no Spark event logs found",
}
HINTS = {  # what to do about each input decide() can't use, keyed by its words
    "no complete run": "Tula plans from runs at least 99% complete: ingest a complete run of this job.",
    "dynamic allocation": (
        "Tula plans from fixed-executor runs only, and this job has none: with dynamic allocation the "
        "task slots changed while it ran, so its fixed and parallel time can't be separated."
    ),
    "no price": (
        "Name a machine type the price file lists. Runs keep the type they were ingested with, so for the workers "
        "ingest the logs into a new database (--db) with --instance-type; for the master, set master in tula.toml."
    ),
}
NEXT = {  # what to do after a decision without a trial
    "no SLA": "give a runtime limit, such as --sla 2h, or sla_s under [jobs.{job}] in tula.toml, to get a trial",
    "SLA missed": (
        "the current count misses the SLA already, and Tula never tests a larger count: raise the limit or speed the "
        "job up. List larger counts in workers in tula.toml to see where the point estimate meets it (analysis only)"
    ),
    "no smaller count": (
        "no count below the current {workers} is allowed: workers in tula.toml, else from the price file's minimum, "
        "{minimum}"
    ),
    "keep": (
        "nothing to test now: ingest new runs as they happen, and run recommend again when the code, the input or the "
        "SLA changes"
    ),
}
RISKS = {
    "class": (
        "{job} is {cls}: the available validation covers shuffle-heavy jobs only, so this result is unvalidated for "
        "its class."
    ),
    "one run": "One run is weak evidence: it can't show how much the runtime varies from run to run.",
    "assumed": (
        "Assumed: the same code, input size, machine type, executor layout and partition settings; fixed executors; a "
        "dedicated cluster; list prices. Unchecked: shuffle disk and output equivalence."
    ),
}
UNCHECKED = {  # a stored prediction's status before a run checks it
    "open": "no run has checked it yet",
    "superseded": (
        "runs that start after a newer prediction for this count check that one; a run that started before it still "
        "checks this one"
    ),
}
TAKES = "       takes prediction {} from {}, which started later and now checks none"
CHECKS_NONE = "       checks no prediction: {}"
BILLING = {
    "window": "the application's runtime, on a cluster that runs anyway",
    "lifecycle": "a cluster per run: the application's runtime + {overhead:.0f} s of cluster overhead per node",
    "window+min": "the application's runtime (the interim default; set billing in tula.toml)",
}
WHAT_IF_NOT_STORED = (
    "not stored: a what-if is never a trial prediction. tula recommend JOB --dry-run shows every count; tula recommend "
    "records the trial"
)
VALIDATION = (
    "\nvalidation check on the scored predictions with conditions held, trials and what-ifs pooled (cost = list "
    "price x actual runtime, not billed cost; coverage of the stored upper value: a guarded runtime or an empirical "
    "bound, neither a calibrated p95)"
)
HELD_OUT = (
    ", held out: each config's latest run, against a nominal p95 split-conformal bound fitted on the others (same "
    "grid, not validated on new clusters)"
)
NOT_YET = "none yet: no scored trial with conditions held"
DRY_RUN = (
    "\ndry run   nothing stored. Without --dry-run, tula recommend records this {workers}-worker trial as a "
    "prediction, and the first {workers}-worker run to start after that is scored against it."
)
RESEARCH_HINT = "\ntula accuracy --research adds the replay backtest and the validation check tables"

# Each table's columns, for its header and its rows alike
COUNTS = "{:>8}  {:>14}  {:>10}  {:>15}  {:>11}  {:>13}  {}"
EXPLAINED = "{:>8} {:>7} {:>7} {:>7} {:>8} {:>8} {:>8} {:>8} {:>7} {:>6} {:>6} {:>4}  {}"
CHECKED = f"  {'class':14} {'n':>5} {'MAPE':>6} {'coverage':>9}   validation check"  # its rows are gate1's

money = lambda x: "no price" if x is None else f"${x:.4f}"
plural = lambda n, word: f"{n} {word}{'s' * (n != 1)}"
# A range of two values, or one value when both ends print alike.
span = lambda lo, hi, f, between="–": f(lo) if f(lo) == f(hi) else f"{f(lo)}{between}{f(hi)}"


class Clock(NamedTuple):
    """Prints durations in one unit for a whole report: clock(x) with the unit, clock.bare(x) without."""

    unit: str
    seconds: int  # in one unit

    def __call__(self, x: float | None) -> str:
        return "—" if x is None else f"{self.bare(x)} {self.unit}"

    def bare(self, x: float | None) -> str:
        return "—" if x is None else f"{x / self.seconds:.1f}"


def clock(runtime_s: float) -> Clock:
    if runtime_s < 600:
        return Clock("s", 1)
    return Clock("min", 60) if runtime_s < 36000 else Clock("h", 3600)


def basis(billing: Billing, prices: dict) -> str:
    """The billing basis in words, with its minimum billed time per node."""
    overhead, minimum = billed_terms(billing, prices)
    at_least = f"at least {minimum:.0f} s per node" if minimum else "no minimum"
    return f"{billing.basis}, {BILLING[billing.basis].format(overhead=overhead)}, {at_least}"


# A stored prediction and the run that checked it, for ingest and accuracy


def score(r: Prediction, billing: Billing, prices: dict) -> str:
    """What was estimated, what was measured, and what that verifies."""
    workers, t = r.config.workers, clock(r.p50_s)
    if r.status == "failed":
        return (
            f"failed {r.id}: the {workers}-worker trial is incomplete ({', '.join(r.changes)}): it counts as a failed "
            "trial, and a later retry doesn't erase it"
        )
    if r.status != "scored":
        return f"{r.status} {r.id}: {workers} workers, {_estimate(r, t)}{_guarded(r, t)}: {UNCHECKED[r.status]}"
    held = "conditions held" if r.held else f"conditions changed: {', '.join(r.changes)}"
    return (
        f"scored {r.id}: {workers} workers, {_estimate(r, t)}, actual {t(r.actual_s)} ({_where(r)}"
        f"{r.actual_s / r.p50_s - 1:+.1%} against the point estimate)\n"
        f"       {_sla_met(r, t)}{_saving(r, billing, prices)}{held}. One run is not a repeatable saving; the bill may "
        "differ."
    )


def _estimate(r: Prediction, t: Clock) -> str:
    """A what-if that tula predict stored before what-ifs became read-only has a point and a bound, never a range."""
    if r.kind == "predict":
        return f"what-if point {t(r.p50_s)}, empirical upper {t(r.p95_s)}"
    low, high = r.range_s
    return f"predicted {t.bare(low)}–{t(high)}"


def _guarded(r: Prediction, t: Clock) -> str:
    if r.kind == "predict":
        return ""
    return f", guarded {t(r.p95_s)}" + (f" against the SLA {t(r.sla_s)}" if r.sla_s else "")


def _where(r: Prediction) -> str:
    if r.kind == "predict":
        return ""
    if r.in_range:
        return "inside the predicted range, "
    return "above the range, " if r.actual_s > r.range_s[1] else "below the range, "


def _sla_met(r: Prediction, t: Clock) -> str:
    if r.sla_s is None:
        return ""
    return f"SLA {t(r.sla_s)} {'met' if r.actual_s <= r.sla_s else 'MISSED'} · "


def _saving(r: Prediction, billing: Billing, prices: dict) -> str:
    """The trial's cost, priced now, and compared with the baseline only on the basis and prices it was made on."""
    spent, before = cost(r.config, r.actual_s, prices, billing), r.cost_current
    if spent is None:
        return ""
    if other := priced_otherwise(r, billing, prices):
        return (
            f"cost {money(spent)} on the {billing.basis} basis, not compared with before: the prediction was made on "
            f"{' and '.join(other)} · "
        )
    if not before:
        return ""
    if spent < before:
        saving = f"a verified saving of {money(before - spent)} ({1 - spent / before:.0%})"
    else:
        saving = f"no saving ({spent / before - 1:+.0%})"
    return (
        f"cost {money(spent)} against {money(before)} before: {saving} on one run, list price × measured runtime, "
        f"{billing.basis} basis · "
    )


def price_fingerprint(prices: dict) -> str:
    """Fingerprint the actual values, not just the price file's source label."""
    return hashlib.sha256(json.dumps(prices, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def priced_otherwise(r: Prediction, billing: Billing, prices: dict) -> list[str]:
    """The billing basis and price file a prediction was made on, where they differ from today's or weren't recorded:
    its baseline cost can't be compared with a trial priced today."""
    made_on, unrecorded = r.sources, object()
    today = {  # term: (its value now, what to call one that differs)
        "billing": (billing.basis, made_on.get("billing", "unrecorded billing")),
        "prices": (prices["source"], made_on.get("prices", "unrecorded prices")),
        "price_fingerprint": (price_fingerprint(prices), "different or unrecorded price values"),
        "master": (billing.master, "different or unrecorded master type"),
        "cluster_overhead_s": (billing.overhead_s, "different or unrecorded cluster overhead"),
    }
    return [name for term, (now, name) in today.items() if made_on.get(term, unrecorded) != now]


# ingest


def ingested(p: WorkloadProfile, new: bool) -> str:
    """One run as stored, then each problem with its log."""
    shape = p.shape()
    line = (
        f"{'added ' if new else 'exists'} {p.app_id}  {p.job}  {p.runtime_s:.1f}s  complete {p.completeness:.0%}  "
        f"{shape['class']} ({shape['shuffle_ratio']} shuffle bytes per input byte)"
    )
    return "\n       - ".join([line, *p.problems])


def ingest_total(added: int, stored: int, skipped: list[tuple]) -> str:
    """Each skipped input and why, then the count of runs added, already stored and skipped."""
    lines = [f"skipped {path}: {why}" for path, why in skipped]
    return "\n".join([*lines, f"{plural(added, 'run')} added, {stored} already stored, {len(skipped)} skipped"])


def recommend_next(job: str, has_sla: bool) -> str:
    return f"next: tula recommend {job}" + ("" if has_sla else " --sla <runtime limit, e.g. 2h>")


# recommend


class View(NamedTuple):
    """What recommend's report is made from. Each function below words one part of it."""

    p: WorkloadProfile  # the job's latest usable run, at its current config
    runs: list[WorkloadProfile]  # the job's complete runs at that config
    d: Decision
    sla: float | None
    billing: Billing
    prices: dict

    @property
    def c(self) -> Config:
        return self.p.config

    @property
    def t(self) -> Clock:
        return clock(self.d.analysis.get("runtime_s") or self.p.runtime_s)

    @property
    def trial(self) -> dict | None:
        """The row of the count to test."""
        return self.row(self.d.workers) if self.d.verdict == "test" else None

    def row(self, workers: int) -> dict:
        return next(r for r in self.d.rows if r["workers"] == workers)


def recommend(v: View, latest: list[WorkloadProfile], stored: list[Prediction], explained: bool) -> str:
    """The whole report, up to what to do about a trial: the job's `latest` runs matter only when none can be used."""
    parts = [verdict(v), context(v)]
    if v.d.verdict == "inspect only":
        return "\n".join([*parts, inspect_only(v, latest)])
    parts += [comparison(v), counts(v), risks(v), track_record(v, stored)]
    if explained:
        parts.append(explain(v))
    if not v.trial:
        parts.append(next_step(v))
    return "\n".join(parts)


def verdict(v: View) -> str:
    return f"{v.d.verdict}{f' {v.d.workers} workers' if v.trial else ''}: {v.d.why}"


def context(v: View) -> str:
    """The job, its current configuration, the billing basis and the prices."""
    c, per_second, cluster = v.c, rate(v.c, v.prices, v.billing.master), ""
    if per_second is not None:
        cluster = (
            f"; {plural(c.workers, 'worker')} + {v.prices['master_nodes']} master "
            f"({v.billing.master or c.instance_type}): {money(per_second * 3600)} per hour"
        )
    return (
        f"\n{v.p.job} · {plural(len(v.runs), 'complete run')} · {c.workers} × {c.instance_type}, "
        f"{plural(c.executors_per_node, 'executor')} × {plural(c.cores_per_executor, 'core')} per worker · "
        f"Spark {v.p.engine_version} · {v.p.shape()['class']}\n"
        f"billing   {basis(v.billing, v.prices)}\n"
        f"prices    {v.prices['source']}{cluster}"
    )


def inspect_only(v: View, latest: list[WorkloadProfile]) -> str:
    """The latest runs as measured, and what would let Tula decide. No cost when the current config has no price."""
    priced, lines = rate(v.c, v.prices, v.billing.master), []
    for p in latest:
        spent = money(cost(p.config, p.runtime_s, v.prices, v.billing) if priced else None)
        lines.append(f"measured  {p.app_id}: {v.t(p.runtime_s)}, complete {p.completeness:.0%}, {spent}")
        lines += [f"          - {x}" for x in p.problems]
    hint = next((h for words, h in HINTS.items() if words in v.d.why), "see docs/model.md for the supported setup.")
    return "\n".join([*lines, f"next      {hint}"])


def comparison(v: View) -> str:
    """Now against the trial, side by side: runtime, the SLA check, cost per run, the saving and break-even."""
    now, trial = _now(v), _trial(v) if v.trial else {}
    lines = [f"{label:20}{now.get(label, ''):32}{trial.get(label, '')}".rstrip() for label in now | trial]
    return "\n".join(["", *lines])


def _now(v: View) -> dict[str, str]:
    t, runtime = v.t, v.d.analysis["runtime_s"]
    column = {"": f"now: {plural(v.c.workers, 'worker')}, measured", "runtime": t(runtime)}
    if v.sla is not None:
        over = runtime > v.sla
        column[f"SLA {t(v.sla)}"] = f"{t(runtime - v.sla)} over" if over else f"{t(v.sla - runtime)} headroom"
    return column | {"cost per run": f"{money(v.d.analysis['baseline_cost'])} (list price)"}


def _trial(v: View) -> dict[str, str]:
    t, r, before = v.t, v.trial, v.d.analysis["baseline_cost"]
    amount = span(before - r["cost"], before - r["cost_point"], money, " to ")
    percent = span(r["saving"] / before, 1 - r["cost_point"] / before, "{:.0%}".format, " to ")
    return {
        "": f"trial: {plural(r['workers'], 'worker')}, estimated",
        "runtime": f"{span(r['point'], r['high'], t, ' to ')} (point to range end)",
        f"SLA {t(v.sla)}": (
            f"checked at {t(r['guarded'])}, the range end {v.d.analysis['margin']:+.1%}: "
            f"{t(v.sla - r['guarded'])} headroom"
        ),
        "cost per run": span(r["cost_point"], r["cost"], money, " to "),
        "saving per run": f"{amount} ({percent})",
        "break-even runtime": f"{t(r['break_even'])}: any slower costs more than now",
    }


def counts(v: View) -> str:
    """One row per count, then the chain floor and the optimum at the point estimate with no margin."""
    unit = v.t.unit
    header = COUNTS.format(
        "workers", f"runtime {unit}", f"guarded {unit}", "cost per run $", "vs now", f"break-even {unit}", "result"
    )
    lines = [f"\n{header}", *(_count(v, r) for r in v.d.rows)]
    if "floor_s" in v.d.analysis:
        lines.append(_floor(v))
    if v.d.analysis["optimum"] is not None:
        lines.append(_optimum(v))
    return "\n".join(lines)


def _count(v: View, r: dict) -> str:
    if r["point"] is None:
        return f"{r['workers']:8}  {'':73}  rejected: {r['reason']}"
    t, before = v.t, v.d.analysis["baseline_cost"]
    guarded = vs_now = break_even = "—"
    if r["workers"] != v.c.workers:
        guarded = t.bare(r["guarded"])
        vs_now = span(r["cost_point"] / before - 1, r["cost"] / before - 1, "{:+.0%}".format, "…")
        break_even = "never" if r["break_even"] is None else t.bare(r["break_even"])
    below = " (point estimate below the floor)" if r["point"] < v.d.analysis.get("floor_s", 0) else ""
    return COUNTS.format(
        f"{'>' if r is v.trial else ' '}{r['workers']:7}",
        span(r["low"], r["high"], t.bare),
        guarded,
        span(r["cost_point"], r["cost"], "{:.4f}".format),
        vs_now,
        break_even,
        _result(v, r) + below,
    )


def _result(v: View, r: dict) -> str:
    if r["workers"] == v.c.workers:
        return "current count"
    if r["reason"]:
        return f"rejected: {r['reason']}"
    if r is v.trial:
        return "TRIAL: the cheapest count that passes every check"
    return f"passes every check, #{r['rank']} by cost"


def _floor(v: View) -> str:
    floor = v.d.analysis["floor_s"]
    line = (
        f"floor     {v.t(floor)}: driver time + the longest chain of dependent stages, each at its longest task; "
        "reported, never used to decide"
    )
    if v.sla is None:
        return line
    if v.sla < floor:
        return f"{line}. The SLA is below it, so no worker count can meet it"
    return f"{line}. It doesn't rule the SLA out"


def _optimum(v: View) -> str:
    r = v.row(v.d.analysis["optimum"])
    line = f"optimum   {plural(r['workers'], 'worker')} at the point estimate with no margin (level A, analysis): "
    if r["workers"] == v.c.workers:
        return f"{line}the current count"
    if r is v.trial:
        return f"{line}the trial's count"
    change = r["cost_point"] / v.d.analysis["baseline_cost"] - 1
    not_trial = r["reason"] or ("no SLA was given" if v.sla is None else f"#{r['rank']} by cost at the range end")
    return f"{line}{v.t(r['point'])}, {money(r['cost_point'])} ({change:+.0%}); not the trial: {not_trial}"


def risks(v: View) -> str:
    """What could make the decision wrong, then the evidence it rests on."""
    found, cls = [], v.p.shape()["class"]
    if v.trial and v.trial["break_even"] < v.sla:
        found.append(_saving_at_risk(v))
    if cls != "shuffle-heavy":
        found.append(RISKS["class"].format(job=v.p.job, cls=cls))
    if len(v.runs) == 1:
        found.append(RISKS["one run"])
    if v.trial:
        found.append(RISKS["assumed"])
    listed = ["risks", *(f"  - {x}" for x in found)] if found else []
    return "\n".join(["", *listed, "evidence", *(f"  {x}" for x in v.d.evidence.split("; "))])


def _saving_at_risk(v: View) -> str:
    t, r = v.t, v.trial
    past = f"; the guarded runtime, {t(r['guarded'])}, is past break-even already" if r["loses_saving"] else ""
    return (
        f"Meeting the SLA doesn't guarantee the saving: a {r['workers']}-worker run that takes between "
        f"{t(r['break_even'])} (break-even) and {t(v.sla)} (the SLA) meets the SLA but costs more than now{past}. The "
        "margin protects the SLA, not the saving."
    )


def track_record(v: View, stored: list[Prediction]) -> str:
    """How many of the job's trials have been checked, and how the latest one went."""
    job, done = v.p.job, [r for r in stored if r.checked]
    if not done:
        return f"verified  none yet: no trial of {job} has been scored, so every number above is measured or estimated"
    last, outcome = done[-1], "failed"
    if last.status == "scored":
        outcome = (
            f"{v.t(last.actual_s)} against {v.t(last.p50_s)} estimated ({last.actual_s / last.p50_s - 1:+.1%}), "
            f"conditions {'held' if last.held else 'changed'}"
        )
    failed = sum(r.status == "failed" for r in done)
    return (
        f"verified  {plural(len(done), 'trial')} scored, {failed} failed; latest {last.id}: {outcome}. tula accuracy "
        f"{job} lists them."
    )


def explain(v: View) -> str:
    """recommend --explain: how each number is made, then every count's numbers and its first rejection."""
    a, t = v.d.analysis, v.t
    overhead, minimum = billed_terms(v.billing, v.prices)
    lines = ["\nhow these numbers are made (docs/model.md)"]
    if "fixed_s" in a:
        lines.append(
            f"  runtime    T(N) = B + A/N: B = {t(a['fixed_s'])} doesn't shrink with workers (driver, stage start-up, "
            f"tails); A = {a['work_s']:.1f} worker-s of work does. Warm-up read as either gives the range."
        )
    lines.append(
        f"  guarded    range end × (1 {a['margin']:+.1%}), checked against the SLA; cost is compared at the range end\n"
        f"  cost       rate(N) × max(runtime + {overhead:.0f} s, {minimum:.0f} s), every node; now "
        f"{money(a['baseline_cost'])} from the measured {t(a['runtime_s'])}\n"
        "  margins    SLA margin = SLA / range end − 1; cost margin = break-even / range end − 1, where break-even "
        "= now's cost / rate(N) − overhead"
    )
    if "n_econ" in a:
        lines.append(
            f"  economics  N_econ = √(A·r / (B + overhead)) = {a['n_econ']:.2f} ({a['economic_shape']}), r = master / "
            f"worker price = {a['price_ratio']:.2f}; with the billing minimum {a['n_econ_billed'] or 0:.3g} "
            f"({a['billed_economic_shape']}){', which binds at some counts' if a['minimum_binds'] else ''}. "
            "Enumeration decides; the closed form explains."
        )
    if v.sla is not None:
        lines.append(f"  N_SLA      {a['n_sla'] or 'no allowed count'} at the point estimate")
    header = EXPLAINED.format(
        *("workers", "point", "low", "high", "guarded", "cost@pt", "cost@end", "saving", "b-even"),
        *("SLA m", "cost m", "rank", "first rejection"),
    )
    return "\n".join([*lines, f"\n{header}", *(_explained(r, t) for r in v.d.rows)])


def _explained(r: dict, t: Clock) -> str:
    if r["point"] is None:
        return f"{r['workers']:8} {'':93}  {r['reason']}"
    percent = lambda x: "—" if x is None else f"{x:+.0%}"
    return EXPLAINED.format(
        r["workers"],
        t.bare(r["point"]),
        t.bare(r["low"]),
        t.bare(r["high"]),
        t.bare(r["guarded"]),
        f"{r['cost_point']:.4f}",
        f"{r['cost']:.4f}",
        f"{r['saving']:+.4f}",
        t.bare(r["break_even"]),
        percent(r["sla_slack"]),
        percent(r["cost_slack"]),
        r["rank"] or "",
        r["reason"] or "—",
    )


def next_step(v: View) -> str:
    """What to do after a decision without a trial."""
    if v.sla is None:
        key = "no SLA"
    elif v.d.verdict == "no supported downsizing decision":
        key = "SLA missed"
    elif not any(r["workers"] < v.c.workers for r in v.d.rows):
        key = "no smaller count"
    else:
        key = "keep"
    message = NEXT[key].format(job=v.p.job, workers=v.c.workers, minimum=v.prices["min_workers"])
    return f"\nnext      {message}"


def trial_steps(v: View, settings: str, pid: str, machine_known: bool) -> str:
    """How to run the trial and check its prediction. Ingest needs the machine type when no setting names it."""
    job, workers = v.p.job, v.d.workers
    option = "" if machine_known else f" --instance-type {v.c.instance_type}"
    return (
        f"\nverify\n  1. Run {job} once on {workers} workers, everything else unchanged, with these Spark "
        f"settings:\n     {settings}\n"
        f"  2. tula ingest <that run's event log>{option}\n"
        f"     The first {workers}-worker run to start after now is scored against prediction {pid}: its runtime "
        "against the range, the SLA, and its cost against now.\n"
        f"  Rerunning tula recommend for {job} replaces this prediction only for runs that start after that: a trial "
        "already running keeps it.\n"
        f"stored as prediction {pid}: the next run with this config is scored against it"
    )


# predict


def current_config(runs: list[WorkloadProfile], constants: dict, billing: Billing, prices: dict) -> str:
    p, c, t = runs[-1], runs[0].config, clock(runs[-1].runtime_s)
    return (
        f"{p.job}: {p.shape()['class']}, {len(runs)} run(s) at the current config, Spark {p.engine_version}, "
        f"{c.workers} x {c.instance_type}\n"
        f"model constants: {constants['source']}; prices: {prices['source']}; billing: {basis(billing, prices)}\n"
        f"  current:   {c.workers} workers, {_partitions(c)}  {t(statistics.median(p.runtime_s for p in runs))} "
        f"measured  {money(current_cost(runs, prices, billing))} per run"
    )


def worker_what_if(r: dict, now: int, t: Clock) -> str:
    """A what-if on the worker count alone, from decide()'s row for that count."""
    head = f"  what-if:   {plural(r['workers'], 'worker')}  "
    if r["point"] is None:
        return f"{head}not estimated: {r['reason']}"
    break_even = "" if r["break_even"] is None else f", break-even {t(r['break_even'])}"
    larger = ", more workers than now: an extrapolation, never a trial" if r["workers"] > now else ""
    return (
        f"{head}{span(r['low'], r['high'], t, ' to ')}, point {t(r['point'])} (two-number estimate, the same as "
        f"tula recommend's row)  {span(r['cost_point'], r['cost'], money, ' to ')} per run{break_even}{larger}"
    )


def stage_what_if(c: Config, p50: float, p95: float, spent: float | None, t: Clock) -> str:
    """A what-if on the machine type or the partition size, from the stage estimator."""
    return (
        f"  what-if:   {c.workers} x {c.instance_type}, {_partitions(c)}  point {t(p50)}, upper {t(p95)} (stage "
        "estimator, experimental: machine type and partition size are outside the supported worker-count trial; "
        f"empirical bound, p95 coverage unvalidated)  {money(spent)} per run"
    )


def _partitions(c: Config) -> str:
    return f"{c.input_split_bytes >> 20}/{c.shuffle_partition_bytes >> 20} MB"


# accuracy


def accuracy(job: str | None, stored: list[Prediction], billing: Billing, prices: dict) -> str:
    """Each stored prediction and what checked it, then forecast accuracy, guarded runtime coverage, SLA compliance and
    realized savings, each over its own trials."""
    lines = []
    for name in dict.fromkeys(r.job for r in stored):
        lines.append(name)
        lines += ["  " + score(r, billing, prices).replace("\n", "\n  ") for r in stored if r.job == name]
    if stored:
        lines.append("")
    # what-ifs that tula predict stored before 0.1 are listed only
    trials = [r for r in stored if r.kind == "recommend"]
    lines.append(_tally(job, trials, what_ifs=len(stored) - len(trials)))
    if trials:
        held = [r for r in trials if r.held]
        lines += [
            f"  forecast accuracy   {_forecast(held)}",
            f"  guarded coverage    {_coverage(held)}",
            f"  SLA compliance      {_compliance(trials)}",
            f"  realized saving     {_realized(held, billing, prices)}",
        ]
    return "\n".join(lines)


def _tally(job: str | None, trials: list[Prediction], what_ifs: int) -> str:
    listed = f"; {plural(what_ifs, 'what-if')} stored by tula predict before 0.1, listed and left out"
    if trials:
        scored, failed = (sum(r.status == status for r in trials) for status in ("scored", "failed"))
        line = (
            f"{plural(len(trials), 'trial prediction')} from tula recommend: {scored} scored, {failed} failed, "
            f"{len(trials) - scored - failed} not yet checked"
        )
    else:
        of = f" of {job}" if job else ""
        line = f"no trial predictions{of} yet: tula recommend stores one when it proposes a trial"
    return line + (listed if what_ifs else "")


def _forecast(held: list[Prediction]) -> str:
    if not held:
        return NOT_YET
    return (
        f"MAPE {statistics.mean(r.error for r in held):.1%} against the point estimate over "
        f"{plural(len(held), 'scored trial')} with conditions held; {sum(r.in_range for r in held)} inside the "
        "predicted range"
    )


def _coverage(held: list[Prediction]) -> str:
    if not held:
        return NOT_YET
    return (
        f"{sum(r.covered for r in held)} of {len(held)} ran within the guarded runtime, the range end with the margin: "
        "not a calibrated p95"
    )


def _compliance(trials: list[Prediction]) -> str:
    done = [r for r in trials if r.checked and r.sla_s is not None]
    if not done:
        return "none yet: no checked trial with an SLA"
    failed = sum(r.status == "failed" for r in done)
    met = sum(r.status == "scored" and r.actual_s <= r.sla_s for r in done)
    return f"{met} of {len(done)} checked trials met their SLA; {len(done) - met - failed} late, {failed} failed"


def _realized(held: list[Prediction], billing: Billing, prices: dict) -> str:
    comparable = [r for r in held if r.cost_current and not priced_otherwise(r, billing, prices)]
    paid = [(r.cost_current, cost(r.config, r.actual_s, prices, billing)) for r in comparable]
    paid = [(before, after) for before, after in paid if after is not None]
    line = f"{NOT_YET}, on the prices and basis it was predicted on"
    if paid:
        saved, spent_before = sum(before - after for before, after in paid), sum(before for before, _ in paid)
        line = (
            f"{money(saved)}, {saved / spent_before:.0%} of the baseline cost, over {plural(len(paid), 'trial run')} "
            f"with conditions held: list price × measured runtime on the {billing.basis} basis, one run each, not the "
            "bill"
        )
    if len(held) > len(paid):
        line += f"; {len(held) - len(paid)} not compared: predicted on other or unrecorded prices or billing"
    return line


# accuracy --research


def validation(stored: list[Prediction], runs: list[WorkloadProfile]) -> str:
    """The validation check on the scored predictions with conditions held; nothing when there are none."""
    classes = {p.job: p.shape()["class"] for p in runs}
    checks = {}  # class: (errors, whether each run stayed within its bound)
    for r in stored:
        if r.actual_s and not r.changes:
            errors, covered = checks.setdefault(classes[r.job], ([], []))
            errors.append(r.error)
            covered.append(r.covered)
    return "\n".join([VALIDATION, CHECKED, *_checked(checks)]) if checks else ""


def held_out(checks: dict[str, tuple[list[float], list[bool]]]) -> str:
    """evaluation.held_out's validation check, over every job."""
    none = ["  none: it needs several configs of a job, each with more than one run"]
    return "\n".join([f"\n{CHECKED}{HELD_OUT}", *(_checked(checks) or none)])


def _checked(checks: dict[str, tuple[list[float], list[bool]]]) -> list[str]:
    """One row per workload class, from its errors and whether each run stayed within its bound."""
    return [f"  {cls:14} {gate1(errors, covered)}" for cls, (errors, covered) in sorted(checks.items())]


def backtest(replays: list[tuple], job: str | None) -> str:
    """evaluation.backtest's errors per job and kind of change: every job's, or one's."""
    errors = {}
    for name, change, _, _, predicted, actual in replays:
        if job in (None, name):
            errors.setdefault((name, change), []).append(abs(predicted - actual) / actual)
    lines = [
        f"{name:24} {change:15} {len(e):5} {sum(e) / len(e):6.1%} {max(e):6.1%}"
        for (name, change), e in sorted(errors.items())
    ]
    none = ["none: the backtest predicts each run from the job's other complete runs"]
    header = f"\nreplay backtest\n{'job':24} {'change':15} {'pairs':>5} {'MAPE':>6} {'worst':>6}"
    return "\n".join([header, *(lines or none)])
