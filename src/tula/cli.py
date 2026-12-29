"""The command line: read the logs, judge the open trial, answer, and save the next one."""

import math
import re
import shlex
import sqlite3
from contextlib import contextmanager
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Annotated, NamedTuple, NoReturn

import typer
from msgspec.structs import replace

from . import plugins, report, store, trial
from .cost import Billing, billed_terms, counted, default_prices, terms
from .decision import decide
from .runtime import basis, next_step
from .schema import Job, Prediction, Settings, now

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)


def seconds(text: str) -> float:
    """A duration such as 85s, 120m or 2h, in seconds. A bare number is seconds, and none is no limit."""
    if text.strip().lower() == "none":
        return math.inf
    m = re.fullmatch(r"\s*(\d+(?:\.\d*)?)\s*(s|m|min|h)?\s*", text)
    if not m or not float(m[1]):
        raise typer.BadParameter(f"{text!r} is not a duration such as 85s, 120m or 2h, or none")
    return float(m[1]) * {"s": 1, "m": 60, "min": 60, "h": 3600}[m[2] or "s"]


def share(text: str) -> float:
    """A margin such as 10% or 0.1."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d*)?)\s*(%?)\s*", text)
    if not m or (not m[2] and float(m[1]) >= 1):
        raise typer.BadParameter(f"{text!r} is not a margin such as 10% or 0.1")
    return float(m[1]) / (100 if m[2] else 1)


Logs = Annotated[
    list[Path] | None,
    typer.Argument(help="Event logs, or folders of them. With none, show every job and its trials.", metavar="LOGS"),
]
OneJob = Annotated[str | None, typer.Option("--job", help="Answer for this job only, and save its trial.")]
Sla = Annotated[
    float | None,
    typer.Option(
        parser=seconds,
        metavar="TIME",
        help="Deadline, such as 85s, 120m or 2h; none drops it. Without this, tula.toml's, else the job's last one.",
    ),
]
InstanceType = Annotated[
    str | None, typer.Option(help="The workers' machine type, such as m5.xlarge: adds dollars. Logs don't record it.")
]
Margin = Annotated[
    float | None,
    typer.Option(
        parser=share, metavar="SHARE", help="Safety margin on the deadline. Without this, 20–28% by kind of job."
    ),
]
Retry = Annotated[
    bool, typer.Option("--retry", help="Forget the job's failed trials, so that they can be tried again.")
]
DryRun = Annotated[bool, typer.Option("--dry-run", help="Answer, and save nothing.")]
Explain = Annotated[bool, typer.Option("--explain", help="Show how the numbers were made.")]
Db = Annotated[Path | None, typer.Option(help="The history file. Without this, ~/.tula/history.db.")]
ConfigFile = Annotated[
    Path | None, typer.Option("--config", help="The settings file. Without this, tula.toml here, if there is one.")
]
Version = Annotated[bool, typer.Option("--version", help="Show the installed version.")]


class Session(NamedTuple):
    """What every answer is made with, checked."""

    settings: Settings
    history: sqlite3.Connection
    billing: Billing
    sla: float | None  # the --sla of this call; infinite: none
    margin: float | None
    options: str  # the --db and --config to repeat in a command

    def machine(self, job: str) -> str | None:
        return self.settings.jobs.get(job, Job()).instance_type or self.settings.instance_type


def fail(message: str) -> NoReturn:
    typer.echo(message, err=True)
    raise typer.Exit(1)


@contextmanager
def explained():
    """A file that can't be read or written, as a message instead of a traceback."""
    try:
        yield
    except BrokenPipeError:  # the reader of a pipe, such as head, stopped early
        raise
    except sqlite3.Error as error:
        fail(f"can't use the history: {error}")
    except OSError as error:
        fail(str(error))


@app.command()
@explained()
def tula(
    logs: Logs = None,
    job: OneJob = None,
    sla: Sla = None,
    instance_type: InstanceType = None,
    margin: Margin = None,
    retry: Retry = False,
    dry_run: DryRun = False,
    explain: Explain = False,
    db: Db = None,
    config: ConfigFile = None,
    version: Version = False,
):
    """Can this Spark job run with fewer workers? Give Tula a finished run's event log: it says where the time went and
    whether one step fewer should cost less. Try it once, give Tula the new log, and it says keep it or go back."""
    if version:
        return typer.echo(package_version("tula"))
    settings, billing = _settings(config)
    path, answering = db or settings.db, bool(logs or job)
    history = _history(path, "try" if dry_run else "write" if answering else "read")
    if history is None:
        return typer.echo(report.START)
    options = "".join(f" {k} {shlex.quote(str(v))}" for k, v in (("--db", db), ("--config", config)) if v)
    s = Session(settings, history, billing, sla, margin, options)
    if not answering:
        return typer.echo(report.record([_answer(s, name, {}, record=True) for name in store.jobs(history)]))

    read = _read(s, logs, instance_type) if logs else {}
    if job and not (known := store.runs(history, job)):
        fail(f"no runs of {job!r} in {path}. Its jobs: {', '.join(store.jobs(history)) or 'none yet'}")
    if job and instance_type and not logs:  # it names the machine type of the latest run
        store.add_run(history, replace(known[-1], config=replace(known[-1].config, instance_type=instance_type)))
    jobs = [job] if job else [n for n in store.jobs(history) if any(p.app_id in read for p in store.runs(history, n))]
    for name in jobs:
        if sla is not None:
            store.choose(history, name, "sla", str(sla))
        if retry:
            store.choose(history, name, "retry", max(now(), store.runs(history, name)[-1].started_at))
    answers = [_answer(s, name, read) for name in jobs]
    if len(answers) > 1:
        return typer.echo(report.several([a for a, _ in answers]))
    ((a, found),), spark_settings, saved = answers, "", ""
    if a.decision and a.decision.tries:
        spark_settings = plugins.load("adapters", settings.adapter).settings(
            replace(a.runs[-1].config, workers=a.decision.fewer), a.runs[-1]
        )
        _suggest(s, a, found)
        saved = "Dry run: nothing was saved." if dry_run else f"Saved in {path}"
    typer.echo(report.full(a, spark_settings, saved))
    if explain and a.runs:
        typer.echo(report.explain(a))


def _settings(config: Path | None) -> tuple[Settings, Billing]:
    """The settings file, how it says runs are billed, and the plugins it names, each checked."""
    path = config or Path("tula.toml")
    if config and not config.exists():
        fail(f"{config}: no such settings file")
    try:
        settings = Settings.load(path)
        billing = Billing(settings.billing, settings.cluster_overhead_s, settings.master)
        billed_terms(billing, _prices(settings, None))
        plugins.load("collectors", settings.collector)
        plugins.load("adapters", settings.adapter)
    except (OSError, ValueError) as error:
        fail(f"{path}: {error}")
    return settings, billing


def _prices(settings: Settings, machine: str | None) -> dict:
    """The price list tula.toml names, else the one for the machine type's cloud."""
    return plugins.load("prices", settings.price_provider).prices(settings.prices or default_prices(machine))


def _history(path, mode: str) -> sqlite3.Connection | None:
    """The history, or None when there is none to show."""
    try:
        return store.connect(path, mode)
    except store.UnsupportedSchemaError as error:
        fail(str(error))
    except (sqlite3.Error, OSError) as error:
        if mode == "read" and not Path(path).expanduser().exists():
            return None
        fail(f"can't open the history {path}: {error}")


def _read(s: Session, logs: list[Path], instance_type: str | None) -> dict[str, bool]:
    """Store each log's run. Returns the app id of every run read, and whether it was new."""
    collector, read = plugins.load("collectors", s.settings.collector), {}
    found, skipped = collector.find(logs)
    for files in found:
        try:
            p = collector.collect(files, instance_type)
        except (ValueError, OSError) as error:
            skipped.append((files[0], str(error)))
            continue
        machine = p.config.instance_type or s.machine(p.job)
        read[p.app_id] = store.add_run(s.history, replace(p, config=replace(p.config, instance_type=machine)))
    for path, why in skipped:
        typer.echo(f"skipped {path}: {why}", err=True)
    if not read:
        fail("Nothing was read: no usable Spark event log there.")
    return read


def _answer(
    s: Session, job: str, read: dict[str, bool], record: bool = False
) -> tuple[report.Answer, list[trial.Outcome]]:
    """Judge the job's trials, then look at one step down from where the job is now. With them comes every trial's
    outcome. For a `record`, no trial comes first."""
    suggested = store.predictions(s.history, job)
    stored = trial.sized(store.runs(s.history, job), suggested)
    found = trial.outcomes(suggested, stored)  # on the runs as they were read, so that naming a type changes no verdict
    counting = trial.remembered(found, store.choice(s.history, job, "retry"))

    named = [p.config.instance_type for p in stored if p.config.instance_type]
    machine = s.machine(job) or (named[-1] if named else None)
    every = [replace(p, config=replace(p.config, instance_type=p.config.instance_type or machine)) for p in stored]
    newest = next((p for p in reversed(every) if p.app_id in read), every[-1])
    runs = basis(trial.accepted(every, found, counting))
    sla, sla_from = _deadline(s, job)

    p = runs[-1] if runs else newest
    prices, billing = _prices(s.settings, p.config.instance_type), s.billing
    unpriced = [
        m for m in (p.config.instance_type, billing.master or p.config.instance_type) if m not in prices["machines"]
    ]
    if unpriced:
        prices, billing = counted(p.config.instance_type, prices), billing._replace(master=None)
    fewer = next_step(p.config.workers, s.settings.workers, prices["min_workers"])
    tried = trial.failed(counting, fewer, runs, sla) if runs and fewer else None
    decision, cannot = None, "" if runs else report.cannot(p)
    if runs and fewer and not tried:
        try:
            decision = decide(runs, fewer, prices, billing, sla, s.margin)
        except ValueError as error:
            cannot = str(error)

    shown = [o for o in counting if o.run.app_id == newest.app_id or read.get(o.run.app_id)]
    first = shown[-1] if shown and not record else None
    lifted = ""
    if first and first.verdict == "back" and not trial.failed(counting, first.prediction.config.workers, runs, sla):
        lifted = "deadline" if first.why == "deadline" else "input size"
    last = suggested[-1] if suggested else None
    early = last and newest.config.workers == last.config.workers and newest.started_at <= last.made_at
    untested = early and newest.app_id not in {o.run.app_id for o in found}
    answer = report.Answer(
        job=job,
        runs=runs,
        newest=newest,
        cannot=cannot,
        decision=decision,
        listed=bool(s.settings.workers),
        tried=tried,
        trial=first,
        early=last.config.workers if untested else None,
        sla=sla,
        sla_from=sla_from,
        prices=prices,
        billing=billing,
        unpriced=unpriced,
        lifted=lifted,
        options=s.options,
    )
    return answer, found


def _deadline(s: Session, job: str) -> tuple[float | None, str]:
    """The deadline and where it came from."""
    if s.sla is not None:
        sla, source = s.sla, "from --sla"
    elif sla := s.settings.jobs.get(job, Job()).sla_s:
        source = "from your settings"
    else:
        sla, source = float(store.choice(s.history, job, "sla") or "inf"), "the last one you gave (--sla none drops it)"
    return (None if math.isinf(sla) else sla), source


def _suggest(s: Session, a: report.Answer, found: list[trial.Outcome]) -> None:
    """Save the trial to run next, unless the same one is waiting already."""
    d = a.decision
    made = Prediction(
        job=a.job,
        config=replace(a.runs[-1].config, workers=d.fewer),
        based_on=[p.app_id for p in a.runs],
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
    last = next(reversed(store.predictions(s.history, a.job)), None)
    same = last and replace(made, id=last.id, made_at=last.made_at) == last
    if not same or any(o.prediction.id == last.id and o.verdict != "unclear" for o in found):
        store.add_prediction(s.history, made)
