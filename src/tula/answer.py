"""One job's answer: judge its trials, look at one step down from where it is now, and save that as the next trial."""

import math
import sqlite3
from importlib.metadata import version as package_version
from pathlib import Path
from typing import NamedTuple

from msgspec.structs import replace

from . import plugins, store, trial
from .cost import Billing, counted, default_prices, terms
from .decision import Decision, decide
from .runtime import basis, next_step, unusable
from .schema import Job, Prediction, Settings, WorkloadProfile
from .trial import Outcome


class Session(NamedTuple):
    """What every answer is made with, checked."""

    settings: Settings
    path: Path | str  # of the history
    history: sqlite3.Connection
    billing: Billing
    sla: float | None  # the --sla of this call; infinite: none
    margin: float | None
    options: str  # the --db and --config to repeat in a command

    def machine(self, job: str) -> str | None:
        return self.settings.jobs.get(job, Job()).instance_type or self.settings.instance_type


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
    lifted: str  # what changed since that trial failed, so that its step can be tried again; empty when nothing did
    early: bool  # the newest run is at the suggested count and started before the suggestion
    sla: float | None
    sla_from: str
    prices: dict
    billing: Billing
    unpriced: list[str | None]  # the machine types without a price; None for one that wasn't named
    options: str  # the --db and --config to repeat in a command

    @property
    def now(self) -> int:
        return self.runs[-1].config.workers

    @property
    def tries(self) -> bool:
        return self.decision is not None and self.decision.tries


def price_list(settings: Settings, machine: str | None) -> dict:
    """The price list tula.toml names, else the one for the machine type's cloud."""
    return plugins.load("prices", settings.price_provider).prices(settings.prices or default_prices(machine))


def answer(s: Session, job: str, read: dict[str, bool], record: bool = False) -> tuple[Answer, list[Outcome]]:
    """Judge the job's trials, then look at one step down from where the job is now. With them comes every trial's
    outcome. For a `record`, no trial comes first.
    """
    suggested = store.predictions(s.history, job)
    stored = trial.sized(store.runs(s.history, job=job), suggested)
    found = trial.outcomes(suggested, stored)  # on the runs as they were read, so that naming a type changes no verdict
    counting = trial.remembered(found, store.choice(s.history, job, "retry"))

    machine = s.machine(job) or next((p.config.instance_type for p in reversed(stored) if p.config.instance_type), None)
    every = [p.with_config(instance_type=p.config.instance_type or machine) for p in stored]
    newest = next((p for p in reversed(every) if p.app_id in read), every[-1])
    runs = basis(trial.accepted(every, found, counting))
    p = runs[-1] if runs else newest
    sla, sla_from = _deadline(s, job)
    prices, billing, unpriced = _priced(s, p.config.instance_type)

    fewer = next_step(p.config.workers, s.settings.workers, prices["min_workers"]) if runs else None
    tried = trial.failed(counting, fewer, runs, sla) if fewer else None
    decision, cannot = None, "" if runs else unusable(newest)
    if fewer and not tried:
        try:
            decision = decide(runs, fewer, prices, billing, sla, s.margin)
        except ValueError as error:
            cannot = str(error)

    shown = [o for o in counting if o.run.app_id == newest.app_id or read.get(o.run.app_id)]
    first = shown[-1] if shown and not record else None
    result = Answer(
        job=job,
        runs=runs,
        newest=newest,
        cannot=cannot,
        decision=decision,
        listed=bool(s.settings.workers),
        tried=tried,
        trial=first,
        lifted=trial.lifted(first, counting, runs, sla) if first else "",
        early=trial.early(newest, suggested, found),
        sla=sla,
        sla_from=sla_from,
        prices=prices,
        billing=billing,
        unpriced=unpriced,
        options=s.options,
    )
    return result, found


def _priced(s: Session, machine: str | None) -> tuple[dict, Billing, list[str | None]]:
    """The price list for this machine type, how a run is billed, and which of its machine types have no price. When one
    has none, the list counts machines instead.
    """
    prices, billing = price_list(s.settings, machine), s.billing
    unpriced = [m for m in (machine, billing.master or machine) if m not in prices["machines"]]
    if unpriced:
        return counted(machine, prices), billing._replace(master=None), unpriced
    return prices, billing, unpriced


def _deadline(s: Session, job: str) -> tuple[float | None, str]:
    """The deadline and where it came from."""
    if s.sla is not None:
        sla, source = s.sla, "from --sla"
    elif sla := s.settings.jobs.get(job, Job()).sla_s:
        source = "from your settings"
    else:
        sla, source = float(store.choice(s.history, job, "sla") or "inf"), "the last one you gave (--sla none drops it)"
    return (None if math.isinf(sla) else sla), source


def suggest(s: Session, a: Answer, found: list[Outcome]) -> str:
    """Save the trial to run next, unless the same one is waiting already. Returns its settings."""
    d, p = a.decision, a.runs[-1]
    made = Prediction(
        job=a.job,
        config=replace(p.config, workers=d.fewer),
        based_on=[x.app_id for x in a.runs],
        point_s=d.forecast.point,
        high_s=d.forecast.high,
        break_even_s=d.break_even_s,
        sla_s=a.sla,
        margin=d.margin,
        baseline_cost=d.baseline_cost,
        priced=not a.unpriced,
        terms=terms(a.billing, a.prices),
        tula_version=package_version("tula"),
    )
    settings = plugins.load("adapters", s.settings.adapter).settings(made.config, p)
    last = next(reversed(store.predictions(s.history, a.job)), None)
    same = last and replace(made, id=last.id, made_at=last.made_at) == last
    if not same or any(o.prediction.id == last.id and o.verdict != "unclear" for o in found):
        store.add_prediction(s.history, made)
    return settings
