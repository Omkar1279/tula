"""The wording of everything Tula prints. Every number and every decision comes from elsewhere."""

import shlex
import statistics

from .answer import Answer
from .cost import terms
from .runtime import task_seconds, unusable, usable
from .trial import Outcome
from .wording import NOTHING, Clock, change, clock, deadline, listed, money, percent, span, workers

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


def _clock(a: Answer) -> Clock:
    return clock(a.runs[-1].runtime_s)


def _retry(a: Answer) -> str:
    return f"tula --job {shlex.quote(a.job)} --retry{a.options}"


# After a trial


def verdict(a: Answer) -> str:
    """Whether to keep the smaller cluster, and why."""
    return {"keep": _keep, "back": _go_back, "unclear": _unclear}[a.trial.verdict](a, a.trial)


def _keep(a: Answer, o: Outcome) -> str:
    t = clock(o.run.runtime_s)
    took, limit = t.exact(o.run.runtime_s), t.exact(o.prediction.limit_s)
    cost = f"cost {percent(o.saving)} less than on {o.was}{_dollars(a)}"
    lines = [f"Keep {workers(o.tried)}: the run took {took}, under the {limit} limit, and {cost}."]
    if o.saving < CLOSE:
        lines.append(
            f"Repeat runs usually differ by about {CLOSE:.0%}, so watch a few more before you count on this saving."
        )
    lines.append(
        "One run doesn't prove a lasting saving. Check that the output is right, and keep the settings it ran with."
    )
    if o.grown is None:
        lines.append("The logs don't give an input size: check that both runs read about as much.")
    elif abs(o.grown - 1) >= 0.01:
        lines.append(f"It read {_growth(o)} than before, and saves money either way.")
    return "\n".join(lines)


def _go_back(a: Answer, o: Outcome) -> str:
    unless = "the input size changes"
    match o.why:
        case "cost":
            limit = clock(o.run.runtime_s).exact(o.prediction.break_even_s)
            why = f"{_took(o)}, over the {limit} limit, and cost {percent(o.saving)} more{_dollars(a)}."
        case "deadline":
            why = f"{_took(o)}, over your {deadline(o.prediction.sla_s)} deadline."
            unless += " or you raise the deadline"
        case "failed":
            why = f"the run on {o.tried} failed. {_sentences(o.run.problems)}"
        case "cut":
            why = (
                f"the log of the run on {o.tried} has no end, so the run crashed or the log was cut short. If it "
                "finished, read its complete log and Tula will judge it again."
            )
    if a.lifted:
        then = f"The {a.lifted} has changed since, so {o.tried} can be tried again."
    else:
        then = f"Tula won't suggest {o.tried} again unless {unless}. To try it anyway: {_retry(a)}"
    return f"Go back to {workers(o.was)}: {why}\n{then}"


def _unclear(a: Answer, o: Outcome) -> str:
    then = f"Run the job on {workers(o.tried)} once more, with nothing else changed."
    match o.why:
        case "damaged":
            why = f"the log of the run on {o.tried} can't be trusted. {_sentences(o.run.problems)}"
        case "changed":
            why = f"the run on {o.tried} also changed its {listed(o.changed)}."
            then += f" If that change is meant to stay, start from this run: {_retry(a)}"
        case "input":
            limit = clock(o.run.runtime_s).exact(o.prediction.break_even_s)
            why = f"{_took(o)} on {_growth(o)}, so the change in cost could come from the input. The limit is {limit}."
    return f"Can't tell yet: {why}\n{then}"


def _took(o: Outcome) -> str:
    return f"the run on {o.tried} took {clock(o.run.runtime_s).exact(o.run.runtime_s)}"


def _sentences(problems: list[str]) -> str:
    return " ".join(f"{x[0].upper()}{x[1:]}." for x in problems)


def _growth(o: Outcome) -> str:
    return f"{abs(o.grown - 1):.0%} {'more' if o.grown > 1 else 'less'} input"


def _dollars(a: Answer) -> str:
    """The two costs, when both are at the same prices."""
    d = a.trial.prediction
    if not d.priced or d.terms != terms(a.billing, a.prices):
        return ""
    return f" ({money(d.baseline_cost * (1 - a.trial.saving))} instead of {money(d.baseline_cost)})"


# Before a trial


def headline(a: Answer) -> str:
    """The answer in one line."""
    if a.cannot:
        return f"Can't tell: {a.cannot}."
    if not a.tries:
        return f"Keep {workers(a.now)}: {_why_keep(a)}."
    d, costs = a.decision, ""
    if not a.unpriced:
        slow, fast = (money(d.baseline_cost * (1 - x)) for x in d.saving)
        costs = f" ({span(fast, slow)} a run instead of {money(d.baseline_cost)})"
    takes = _clock(a).about(d.forecast.point, d.forecast.high)
    return f"Try {workers(d.fewer)}: about {takes}, {change(*d.saving)}{costs}."


def _why_keep(a: Answer) -> str:
    d, t = a.decision, _clock(a)
    if o := a.tried:
        return f"{o.tried} was tried on {o.run.started_at[:10]} and {_failure(o, t)}. To try it again: {_retry(a)}"
    if not d:
        return _smallest(a)
    match d.why:
        case "late now":
            return (
                f"the job already takes longer than your {deadline(a.sla)} deadline, and fewer workers would be slower"
            )
        case "memory":
            return f"on {d.fewer}, a task could need more memory than it gets"
        case "deadline":
            return (
                f"{d.fewer} could take up to {t.exact(d.guarded_s)} with the {d.margin:.0%} safety margin, over your "
                f"{deadline(a.sla)} deadline"
            )
    return f"{d.fewer} would take about {t.about(d.forecast.point, d.forecast.high)} and be {change(*d.saving)}"


def _failure(o: Outcome, t: Clock) -> str:
    """What was wrong with an earlier trial."""
    match o.why:
        case "deadline":
            return f"took {t.exact(o.run.runtime_s)}, over the {deadline(o.prediction.sla_s)} deadline"
        case "failed":
            return "failed"
        case "cut":
            return "left a log with no end"
    return f"cost {percent(o.saving)} more"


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


def status(a: Answer) -> list[str]:
    """Where the job is now and what its slots did. A cause of a lot of idle time comes first."""
    p, runtime = a.runs[-1], statistics.median(x.runtime_s for x in a.runs)
    median = f", the median of {len(a.runs)} runs" if len(a.runs) > 1 else ""
    line = f"{a.job}: {_clock(a).about(runtime)} on {workers(a.now)}{median}."
    idle = {cause: share for cause, share in p.slot_time.items() if cause in CAUSES}
    if not idle:
        return [line]
    line += f" Task slots were busy {p.slot_time['busy']:.0%} of the time."
    top = max(idle, key=idle.get)
    if idle[top] <= NOTHING:
        return [line]
    name, meaning = CAUSES[top]
    waste = f"Biggest waste: {name}, {idle[top]:.0%}."
    return [f"{waste} {meaning}", "", line] if idle[top] >= NAMED_FIRST else [line, waste]


def full(a: Answer, settings: str, saved: str) -> str:
    """One job's whole report. `settings` are those of a trial, and `saved` says where it was saved."""
    notes = _notes(a)
    first = [verdict(a), ""] if a.trial else []
    if a.trial and a.trial.verdict == "back" and a.tried:
        return "\n".join([first[0], *notes])
    if a.cannot:
        advice = [] if usable(a.newest) else ["Read the log of a finished run in which nothing failed."]
        return "\n".join([*first, f"{a.job}: {headline(a)}", *advice, *notes])
    lines, d = [*first, *status(a), "", headline(a)], a.decision
    if a.tries:
        limit = f"It saves money if the run takes under {_clock(a).exact(d.break_even_s)}."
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
    return "\n".join([*lines, "", *notes, *_limits(a), *([EVIDENCE, saved] if a.tries else [])])


def _notes(a: Answer) -> list[str]:
    """What the reader should know about the runs behind the answer."""
    p, notes = a.runs[-1] if a.runs else None, []
    if p and a.newest is not p and not a.trial and (why := unusable(a.newest)):
        notes.append(f"Note: the newest run can't be used ({why}), so this starts from an earlier one.")
    if a.early:
        notes.append(
            f"Note: this run started before Tula suggested {workers(a.newest.config.workers)}, so it doesn't test that."
        )
    if p:
        notes += [f"Note: {problem}." for problem in p.problems]
    if p and p.spark.get("dynamic_allocation"):
        notes.append(
            "Note: this job uses dynamic allocation, and its log shows only the workers that ran something. Check that "
            f"the cluster has {workers(a.now)} and doesn't autoscale."
        )
    return notes


def _limits(a: Answer) -> list[str]:
    """What the answer rests on: the deadline and the prices."""
    d, found = a.decision, []
    if a.sla is None:
        found.append("No deadline, so cost is the only limit. To add one: --sla 2h")
    else:
        checked = f", checked against {_clock(a).exact(d.guarded_s)}: the slow end plus {d.margin:.0%}" if d else ""
        found.append(f"Deadline: {deadline(a.sla)}, {a.sla_from}{checked}.")
    if not a.unpriced:
        found.append(f"Prices: {a.prices['source']}.")
    elif a.unpriced[0]:
        found.append(f"There is no price for {a.unpriced[0]}, so cost is runtime × machines.")
    else:
        found.append("Cost is runtime × machines, with one master like the workers. For dollars, add --instance-type.")
    return found


def explain(a: Answer) -> str:
    """How the numbers were made."""
    p, d, t = a.runs[-1], a.decision, _clock(a)
    work = task_seconds(p)[0] / p.config.slots_per_worker
    layout = f"{p.config.executors_per_node} executor(s) each with {p.config.cores_per_executor} cores"
    rows = [
        ("runs used", ", ".join(x.app_id for x in a.runs)),
        ("cluster", f"{workers(a.now)}, {layout}, Spark {p.engine_version}, {p.kind}"),
        ("idle time", ", ".join(f"{CAUSES[k][0]} {x:.0%}" for k, x in p.slot_time.items() if k in CAUSES)),
        ("runtime", f"{t.exact(p.runtime_s - work / a.now)} + {t.exact(work)} / workers, from the latest run"),
    ]
    if d:
        ends = span(t.exact(d.forecast.point), t.exact(d.forecast.high))
        rows += [
            ("forecast", f"{ends} on {d.fewer}: warm-up as delay or as work"),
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
    return f"{a.job}: {_clock(a).about(a.runs[-1].runtime_s)} on {workers(a.now)}. {headline(a)}"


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
                f"  {o.run.started_at[:10]}  {o.was} → {o.tried} workers, {result}: "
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
    took = f"took {clock(o.run.runtime_s).exact(o.run.runtime_s)}"
    match o.why:
        case "input":
            return f"{took} on {_growth(o)}"
        case "changed":
            return f"its {listed(o.changed)} changed"
        case "damaged":
            return "its log can't be trusted"
        case "failed":
            return "it failed"
        case "cut":
            return "its log has no end"
    return f"{took} and cost {percent(o.saving)} {'less' if o.saving > 0 else 'more'}"
