"""After a trial: keep the smaller cluster, go back, or can't tell yet. Nothing here is stored. It is worked out from
the runs and the suggestions each time, so the order the logs arrive in can't change an answer."""

from itertools import zip_longest
from typing import NamedTuple

from msgspec.structs import replace

from .runtime import about_the_same, changes, input_size, usable
from .schema import Prediction, WorkloadProfile


class Outcome(NamedTuple):
    """One trial of one suggestion."""

    prediction: Prediction
    run: WorkloadProfile
    verdict: str  # 'keep', 'back' or 'unclear'
    why: str  # 'cheaper'; 'cost', 'deadline', 'failed' or 'cut'; 'changed', 'input' or 'damaged'
    before: list[WorkloadProfile]  # the runs the suggestion was made from
    changed: list[str]
    grown: float | None  # the trial's input size over theirs; None when a log has none


def judge(d: Prediction, before: list[WorkloadProfile], run: WorkloadProfile) -> Outcome:
    """The run against the limits saved with the suggestion, and nothing else.

    The input size is seldom the same twice, so the cost is judged twice: on the runtime as measured, and as if all of
    it had grown with the input. The truth lies between, so the two have to agree."""
    changed, sizes = changes(before, run), (input_size(before), run.input_bytes)
    grown = sizes[1] / sizes[0] if all(sizes) and usable(run) else None
    outcome = lambda verdict, why: Outcome(d, run, verdict, why, before, changed, grown)
    if run.ending == "finished" and not usable(run):
        return outcome("unclear", "damaged")
    if changed:
        return outcome("unclear", "changed")
    if run.ending != "finished":
        return outcome("back", run.ending)
    cheaper = {t < d.break_even_s for t in (run.runtime_s, run.runtime_s / (grown or 1))}
    if cheaper == {False}:
        return outcome("back", "cost")
    if d.sla_s is not None and run.runtime_s > d.sla_s:
        return outcome("back", "deadline")
    return outcome("keep", "cheaper") if cheaper == {True} else outcome("unclear", "input")


def sized(runs: list[WorkloadProfile], predictions: list[Prediction]) -> list[WorkloadProfile]:
    """The runs, each with the worker count it was given. A log shows fewer when the run crashed while starting, or when
    dynamic allocation used only some. The number of executors it asked for tells, if a suggestion asked for as many."""
    suggested = {d.config.workers * d.config.executors_per_node: d.config.workers for d in predictions}

    def size(p: WorkloadProfile) -> WorkloadProfile:
        given = suggested.get(p.extensions.get("spark", {}).get("asked"), 0)
        return replace(p, config=replace(p.config, workers=given)) if given > p.config.workers else p

    return [size(p) for p in runs]


def outcomes(predictions: list[Prediction], runs: list[WorkloadProfile]) -> list[Outcome]:
    """Every trial of one job's suggestions, oldest first. A trial is a run at the suggested worker count that started
    after the suggestion and before the next one, or that the next one is based on, since the cluster's clock can be
    ahead. The first that gives an answer settles it."""
    found, runs = [], sorted(runs, key=lambda p: (p.started_at, p.app_id))
    by_id = {p.app_id: p for p in runs}
    for d, newer in zip_longest(predictions, predictions[1:]):
        for p in runs:
            before_next = newer is None or p.started_at <= newer.made_at or p.app_id in newer.based_on
            if p.config.workers == d.config.workers and before_next and d.made_at < p.started_at:
                found.append(judge(d, [by_id[i] for i in d.based_on], p))
                if found[-1].verdict != "unclear":
                    break
    return found


def remembered(found: list[Outcome], since: str) -> list[Outcome]:
    """The outcomes that still count: those of runs that started after the last --retry, or all when `since` is empty."""
    return [o for o in found if o.run.started_at > since]


def accepted(runs: list[WorkloadProfile], found: list[Outcome], counting: list[Outcome]) -> list[WorkloadProfile]:
    """The runs that say where the job is now. A trial that failed leaves it where it was, and so does one that can't be
    judged, until --retry takes that one as the new start. `counting` are the remembered() ones of `found`."""
    rejected = {o.run.app_id for o in found if o.verdict == "back"}
    rejected |= {o.run.app_id for o in counting if o.verdict == "unclear"}
    return [p for p in runs if p.app_id not in rejected]


def failed(found: list[Outcome], fewer: int, now: list[WorkloadProfile], sla: float | None) -> Outcome | None:
    """The failed trial that rules out trying `fewer` workers again. It stops counting when the input size is no longer
    about the same, or when the deadline it missed is raised or dropped."""
    last = next((o for o in reversed(found) if o.prediction.config.workers == fewer and o.verdict != "unclear"), None)
    if last is None or last.verdict == "keep":
        return None
    if not about_the_same(input_size(now), input_size(last.before)):
        return None
    if last.why == "deadline" and (sla is None or sla > last.prediction.sla_s):
        return None
    return last
