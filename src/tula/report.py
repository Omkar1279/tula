"""The wording of everything Tula prints. Every number and every decision comes from elsewhere."""

import shlex
import statistics
from typing import NamedTuple

from .cost import Billing, terms
from .decision import Decision
from .runtime import task_seconds, unsupported, usable
from .schema import WorkloadProfile
from .trial import Outcome

NAMED_FIRST = 0.3  # a cause of idle time comes first in the report from this share of slot time
CLOSE = 0.06  # two runs of the same job usually differ by about this much
CAUSES = {  # each cause of idle time, in the reader's words, and what it means
    "driver": (
        "driver working alone",
        "No Spark stage was running, so every worker waited. Fewer workers don't make this part any longer.",
    ),
    "waiting": (
        "tasks waiting to start",
        "Slots were free while a running stage still had tasks to start, as when executors are starting up.",
    ),
    "long": (
        "one long task",
        "One task ran for much longer than the others in its stage, and the other slots waited for it.",
    ),
    "few": (
        "too few tasks",
        "The running stages had fewer tasks than there were slots, so some slots had nothing to do.",
    ),
    "tail": ("last tasks finishing", "Most of a stage's tasks were done, and the free slots waited for the rest."),
}
EVIDENCE = "Forecasts have been checked on small Google Cloud jobs only, so your run is the real test."
START = "No runs yet. Start with the event log of a finished Spark job: tula <event log>"

workers = lambda n: f"{n} worker{'s' * (n != 1)}"
money = lambda x: f"${x:.2f}" if x >= 1 else f"${x:.4f}"
percent = lambda x: f"{abs(x):.0%}"
listed = lambda words: " and ".join([", ".join(words[:-1]), words[-1]] if len(words) > 1 else words)


def span(low: str, high: str) -> str:
    return low if low == high else f"{low}–{high}"


class Clock(NamedTuple):
    """Durations in one unit for a whole report: about(x) for a forecast, exact(x) for a limit or a measured run."""

    unit: str
    seconds: int  # in one unit

    def number(self, x: float) -> str:
        x /= self.seconds
        return f"{x:.0f}" if x >= 10 and self.unit != "h" else f"{x:.1f}"

    def about(self, low: float, high: float | None = None) -> str:
        return f"{span(self.number(low), self.number(low if high is None else high))} {self.unit}"

    def exact(self, x: float) -> str:
        return f"{x / self.seconds:.{2 if self.unit == 'h' else 1}f} {self.unit}"


def clock(runtime_s: float) -> Clock:
    if runtime_s < 600:
        return Clock("s", 1)
    return Clock("min", 60) if runtime_s < 36000 else Clock("h", 3600)


def change(low: float, high: float) -> str:
    """A saving between two shares, in words: 6–9% cheaper, 2–5% dearer, or between the two."""
    if max(abs(low), abs(high)) < 0.005:
        return "no cheaper" if low < 1e-9 else "less than 1% cheaper"
    if low >= 0:
        return f"{span(f'{low:.0%}'[:-1], f'{high:.0%}'[:-1])}% cheaper"
    if high <= 0:
        return f"{span(f'{-high:.0%}'[:-1], f'{-low:.0%}'[:-1])}% dearer"
    return f"between {percent(high)} cheaper and {percent(low)} dearer"


def deadline(x: float) -> str:
    """A deadline as someone would say it."""
    unit, seconds = clock(x)
    return f"{x / seconds:g} {unit}"


class Answer(NamedTuple):
    """What one job's report is made from."""

    job: str
    runs: list[WorkloadProfile]  # what the answer starts from: empty when no run can be used
    newest: WorkloadProfile  # the newest run that was read
    cannot: str  # why Tula can't tell; empty when it can
    decision: Decision | None  # None when there is no smaller count to look at, or it was tried and failed
    listed: bool  # the settings list the worker counts allowed
    tried: Outcome | None  # the failed trial that rules the next step out
    trial: Outcome | None  # the trial to report first
    early: int | None  # the suggested count, when the newest run has it but started before the suggestion
    sla: float | None
    sla_from: str
    prices: dict
    billing: Billing
    unpriced: list[str | None]  # the machine types without a price; None for one that wasn't named
    lifted: str  # why a failed trial no longer rules its step out: 'deadline' or 'input size'; empty when it does
    options: str  # the --db and --config to repeat in a command

    @property
    def clock(self) -> Clock:
        return clock(self.runs[-1].runtime_s)

    @property
    def now(self) -> int:
        return self.runs[-1].config.workers

    @property
    def retry(self) -> str:
        return f"tula --job {shlex.quote(self.job)} --retry{self.options}"


# After a trial


def verdict(a: Answer) -> str:
    """Whether to keep the smaller cluster, and why."""
    o = a.trial
    d, run, t = o.prediction, o.run, clock(o.run.runtime_s)
    was, tried = o.before[-1].config.workers, d.config.workers
    took = f"the run on {tried} took {t.exact(run.runtime_s)}"
    if o.verdict == "keep":
        lines = [
            (
                f"Keep {workers(tried)}: the run took {t.exact(run.runtime_s)}, under the {t.exact(d.limit_s)} limit, "
                f"and cost {percent(d.saving(run.runtime_s))} less than on {was}{_dollars(a)}."
            )
        ]
        if d.saving(run.runtime_s) < CLOSE:
            lines.append(
                f"Repeat runs usually differ by about {CLOSE:.0%}, so watch a few more before you count on this saving."
            )
        lines.append(
            "One run doesn't prove a lasting saving. Check that the output is right, and keep the settings it ran with."
        )
        return "\n".join(lines + _input(o))
    if o.verdict == "back":
        why = {
            "cost": (
                f"{took}, over the {t.exact(d.break_even_s)} limit, and cost {percent(d.saving(run.runtime_s))} "
                f"more{_dollars(a)}."
            ),
            "deadline": f"{took}, over your {deadline(d.sla_s or 0)} deadline.",
            "failed": f"the run on {tried} failed. {_sentences(run.problems)}",
            "cut": (
                f"the log of the run on {tried} has no end, so the run crashed or the log was cut short. If it "
                "finished, read its complete log and Tula will judge it again."
            ),
        }[o.why]
        unless = "the input size changes" + " or you raise the deadline" * (o.why == "deadline")
        if a.lifted:
            return f"Go back to {workers(was)}: {why}\nThe {a.lifted} has changed since, so {tried} can be tried again."
        return (
            f"Go back to {workers(was)}: {why}\nTula won't suggest {tried} again unless {unless}. To try it anyway: "
            f"{a.retry}"
        )
    why = {
        "damaged": f"the log of the run on {tried} can't be trusted. {_sentences(run.problems)}",
        "changed": f"the run on {tried} also changed its {listed(o.changed)}.",
        "input": (
            f"{took} on {_growth(o)}, so the change in cost could come from the input. The limit is "
            f"{t.exact(d.break_even_s)}."
        ),
    }[o.why]
    meant = f" If that change is meant to stay, start from this run: {a.retry}" if o.why == "changed" else ""
    return f"Can't tell yet: {why}\nRun the job on {workers(tried)} once more, with nothing else changed.{meant}"


def _sentences(problems: list[str]) -> str:
    return " ".join(f"{x[0].upper()}{x[1:]}." for x in problems)


def _growth(o: Outcome) -> str:
    """How much more or less the trial read; empty when that isn't known."""
    return f"{abs(o.grown - 1):.0%} {'more' if o.grown > 1 else 'less'} input" if o.grown else ""


def _input(o: Outcome) -> list[str]:
    """What the input size did to a saving."""
    if o.grown is None:
        return ["The logs don't give an input size: check that both runs read about as much."]
    return [f"It read {_growth(o)} than before, and saves money either way."] if abs(o.grown - 1) >= 0.01 else []


def _dollars(a: Answer) -> str:
    """The two costs, when both are at the same prices."""
    d = a.trial.prediction
    if not d.priced or d.terms != terms(a.billing, a.prices):
        return ""
    return f" ({money(d.baseline_cost * (1 - d.saving(a.trial.run.runtime_s)))} instead of {money(d.baseline_cost)})"


# Before a trial


def headline(a: Answer) -> str:
    """The answer in one line."""
    if a.cannot:
        return f"Can't tell: {a.cannot}."
    d = a.decision
    if not d or not d.tries:
        return f"Keep {workers(a.now)}: {_why_keep(a)}."
    costs = ""
    if not a.unpriced:
        slow, fast = (money(d.baseline_cost * (1 - x)) for x in d.saving)
        costs = f" ({span(fast, slow)} a run instead of {money(d.baseline_cost)})"
    return (
        f"Try {workers(d.fewer)}: about {a.clock.about(d.forecast.point, d.forecast.high)}, {change(*d.saving)}{costs}."
    )


def _why_keep(a: Answer) -> str:
    d, t = a.decision, a.clock
    if o := a.tried:
        result = {
            "cost": f"cost {percent(o.prediction.saving(o.run.runtime_s))} more",
            "deadline": f"took {t.exact(o.run.runtime_s)}, over the {deadline(o.prediction.sla_s or 0)} deadline",
            "failed": "failed",
            "cut": "left a log with no end",
        }[o.why]
        return (
            f"{o.prediction.config.workers} was tried on {o.run.started_at[:10]} and {result}. To try it again: "
            f"{a.retry}"
        )
    if not d:
        return _smallest(a)
    if d.why == "late now":
        return f"the job already takes longer than your {deadline(a.sla)} deadline, and fewer workers would be slower"
    if d.why == "memory":
        return f"on {d.fewer}, a task could need more memory than it gets"
    if d.why == "deadline":
        return (
            f"{d.fewer} could take up to {t.exact(d.guarded_s)} with the {d.margin:.0%} safety margin, over your "
            f"{deadline(a.sla)} deadline"
        )
    return f"{d.fewer} would take about {t.about(d.forecast.point, d.forecast.high)} and be {change(*d.saving)}"


def _smallest(a: Answer) -> str:
    least = a.prices["min_workers"]
    if a.now == 1:
        return "there is no smaller cluster"
    if a.listed and a.now > least:
        return "your settings list no smaller count that this platform allows"
    if a.newest.config.instance_type:
        return f"this platform needs at least {workers(least)}"
    return (
        f"Tula stops at {least}, because some platforms need that many. If yours runs on fewer, name its AWS or Azure "
        "machine type with --instance-type"
    )


def cannot(p: WorkloadProfile) -> str:
    """Why a run can't be used."""
    if usable(p):
        return unsupported(p) or ""
    return "; ".join(p.problems) or f"its log is {p.completeness:.0%} complete"


def status(a: Answer) -> list[str]:
    """Where the job is now and what its slots did. A cause of a lot of idle time comes first."""
    p, runtime = a.runs[-1], statistics.median(x.runtime_s for x in a.runs)
    median = f", the median of {len(a.runs)} runs" if len(a.runs) > 1 else ""
    line = f"{a.job}: {a.clock.about(runtime)} on {workers(a.now)}{median}."
    idle = {cause: share for cause, share in p.slot_time.items() if cause in CAUSES}
    if not idle:
        return [line]
    line += f" Task slots were busy {p.slot_time['busy']:.0%} of the time."
    top = max(idle, key=idle.get)
    name, meaning = CAUSES[top]
    waste = f"Biggest waste: {name}, {idle[top]:.0%}."
    return [f"{waste} {meaning}", "", line] if idle[top] >= NAMED_FIRST else [line, waste]


def full(a: Answer, settings: str, saved: str) -> str:
    """One job's whole report. `settings` are the trial's, and `saved` says where it was saved."""
    notes = _notes(a)
    first = [verdict(a), ""] if a.trial else []
    if a.trial and a.trial.verdict == "back" and a.tried:
        return "\n".join([first[0], *notes])
    if a.cannot:
        advice = [] if usable(a.newest) else ["Read the log of a finished run in which nothing failed."]
        return "\n".join([*first, f"{a.job}: {headline(a)}", *advice, *notes])
    lines, d = [*first, *status(a), "", headline(a)], a.decision
    if d and d.tries:
        limit = f"It saves money if the run takes under {a.clock.exact(d.break_even_s)}."
        if a.sla is not None and a.sla < d.break_even_s:
            limit += f" It also has to meet your {deadline(a.sla)} deadline."
        lines += [
            limit,
            "",
            f"1. Make the cluster {workers(d.fewer)}. Keeping {a.now} and using {d.fewer} saves nothing.",
            "2. Run the same job once, under the same name, with:",
            "   " + settings.replace("\n", "\n   "),
            f"3. Then run: tula <the new log>{a.options}",
        ]
    return "\n".join([*lines, "", *notes, *_limits(a), saved]).rstrip()


def _notes(a: Answer) -> list[str]:
    """What the reader should know about the runs behind the answer."""
    p, notes = a.runs[-1] if a.runs else None, []
    if p and a.newest is not p and not a.trial and (why := cannot(a.newest)):
        notes.append(f"Note: the newest run can't be used ({why}), so this starts from an earlier one.")
    if a.early:
        notes.append(f"Note: this run started before Tula suggested {workers(a.early)}, so it doesn't test that.")
    if p:
        notes += [f"Note: {problem}." for problem in p.problems]
    if p and p.extensions.get("spark", {}).get("dynamic_allocation"):
        notes.append(
            "Note: this job uses dynamic allocation, and its log shows only the workers that ran something. Check that "
            f"the cluster has {workers(a.now)} and doesn't autoscale."
        )
    return notes


def _limits(a: Answer) -> list[str]:
    """What the answer rests on: the deadline, the prices and the evidence."""
    d, found = a.decision, []
    if a.sla is None:
        found.append("No deadline, so cost is the only limit. To add one: --sla 2h")
    else:
        checked = f", checked against {a.clock.exact(d.guarded_s)}: the slow end plus {d.margin:.0%}" if d else ""
        found.append(f"Deadline: {deadline(a.sla)}, {a.sla_from}{checked}.")
    if not a.unpriced:
        found.append(f"Prices: {a.prices['source']}.")
    elif a.unpriced[0]:
        found.append(f"There is no price for {a.unpriced[0]}, so cost is runtime × machines.")
    else:
        found.append("Cost is runtime × machines, with one master like the workers. For dollars, add --instance-type.")
    return [*found, *([EVIDENCE] if d and d.tries else [])]


def explain(a: Answer) -> str:
    """How the numbers were made."""
    p, d, t = a.runs[-1], a.decision, a.clock
    s = p.config.executors_per_node * p.config.cores_per_executor
    work = task_seconds(p)[0] / s
    layout = f"{p.config.executors_per_node} executor(s) each with {p.config.cores_per_executor} cores"
    rows = [
        ("runs used", ", ".join(x.app_id for x in a.runs)),
        ("cluster", f"{workers(a.now)}, {layout}, Spark {p.engine_version}, {p.shape()['class']}"),
        ("idle time", ", ".join(f"{CAUSES[k][0]} {x:.0%}" for k, x in p.slot_time.items() if k in CAUSES)),
        ("runtime", f"{t.exact(p.runtime_s - work / a.now)} + {t.exact(work)} / workers, from the latest run"),
    ]
    if d:
        rows += [
            (
                "forecast",
                f"{span(t.exact(d.forecast.point), t.exact(d.forecast.high))} on {d.fewer}: warm-up as delay or as work",
            ),
            ("same cost at", t.exact(d.break_even_s) if d.break_even_s else "no runtime"),
            ("margin", f"{d.margin:.0%}, for a deadline only: {t.exact(d.guarded_s)}"),
            ("billing", f"{a.billing.basis}, {a.prices['source']}"),
        ]
    return "\n".join(["", "How the numbers were made (docs/model.md)", *(f"  {k:13} {v}" for k, v in rows if v)])


def line(a: Answer) -> str:
    """One job among several."""
    if a.trial:
        return f"{a.job}: {verdict(a).splitlines()[0]}"
    if a.cannot:
        return f"{a.job}: {headline(a)}"
    return f"{a.job}: {a.clock.about(a.runs[-1].runtime_s)} on {workers(a.now)}. {headline(a)}"


def several(answers: list[Answer]) -> str:
    more = f"For one job in full, and to save its trial: tula --job NAME{answers[0].options}"
    return "\n".join([*map(line, answers), "", f"No trial was saved. {more}"])


# The record


def record(jobs: list[tuple[Answer, list[Outcome]]]) -> str:
    """Where each job is now, and every trial it had."""
    if not jobs:
        return START
    lines, checked = [], []
    for a, found in jobs:
        lines.append(line(a))
        for o in found:
            d, t = o.prediction, clock(o.run.runtime_s)
            result = {"keep": "kept", "back": "went back", "unclear": "can't tell"}[o.verdict]
            lines.append(
                f"  {o.run.started_at[:10]}  {o.before[-1].config.workers} → {d.config.workers} workers, {result}: "
                f"{_result(o)} (forecast {t.about(d.point_s, d.high_s)}, limit {t.exact(d.limit_s)})"
            )
        checked += [o for o in found if o.why in ("cheaper", "cost", "deadline")]
    if checked:
        off = statistics.mean(abs(o.prediction.point_s / o.run.runtime_s - 1) for o in checked)
        inside = sum(o.prediction.point_s <= o.run.runtime_s <= o.prediction.high_s for o in checked)
        counted = f"{len(checked)} forecast{'s' * (len(checked) != 1)} checked"
        lines += ["", f"{counted}: {off:.0%} off on average, {inside} inside the range."]
    return "\n".join([*lines, "", f"For one job in full: tula --job NAME{jobs[0][0].options}"])


def _result(o: Outcome) -> str:
    took = clock(o.run.runtime_s).exact(o.run.runtime_s)
    if o.why in ("cheaper", "cost", "deadline"):
        saving = o.prediction.saving(o.run.runtime_s)
        return f"took {took} and cost {percent(saving)} {'less' if saving > 0 else 'more'}"
    if o.why == "changed":
        return f"its {listed(o.changed)} changed"
    return {
        "failed": "it failed",
        "cut": "its log has no end",
        "damaged": "its log can't be trusted",
        "input": f"took {took} on {_growth(o)}",
    }[o.why]
