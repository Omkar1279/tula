"""The command line: read the logs, judge the open trial, answer, and save the next one."""

import math
import re
import shlex
import sqlite3
from contextlib import contextmanager
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from . import plugins, report, store
from .answer import Session, answer, price_list, suggest
from .cost import Billing, billed_terms
from .schema import Settings, now
from .wording import printable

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
    whether one step fewer should cost less. Try it once, give Tula the new log, and it says keep it or go back.
    """
    if version:
        return typer.echo(package_version("tula"))
    settings, billing = _settings(config)
    path, answering = db or settings.db, bool(logs or job)
    history = _history(path, "try" if dry_run else "write" if answering else "read")
    if history is None:
        return typer.echo(report.START)
    options = "".join(f" {k} {shlex.quote(str(v))}" for k, v in (("--db", db), ("--config", config)) if v)
    s = Session(settings, path, history, billing, sla, margin, options)
    if not answering:
        return typer.echo(report.record([answer(s, name, {}, record=True) for name in store.jobs(history)]))
    jobs, read = _update(s, logs, job, instance_type, retry)
    answers = [answer(s, name, read) for name in jobs]
    if len(answers) > 1:
        return typer.echo(report.several([a for a, _ in answers]))
    ((a, found),) = answers
    to_run = suggest(s, a, found) if a.tries else ""
    typer.echo(report.full(a, to_run, "Dry run: nothing was saved." if dry_run else f"Saved in {path}"))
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
        billed_terms(billing, price_list(settings, None))
        plugins.load("collectors", settings.collector)
        plugins.load("adapters", settings.adapter)
    except (OSError, ValueError) as error:
        fail(f"{path}: {error}")
    return settings, billing


def _history(path: Path | str, mode: str) -> sqlite3.Connection | None:
    """The history, or None when there is none to show."""
    if mode == "read" and not Path(path).expanduser().exists():
        return None
    try:
        return store.connect(path, mode)
    except store.UnsupportedSchemaError as error:
        fail(str(error))
    except (sqlite3.Error, OSError) as error:
        fail(f"can't open the history {path}: {error}")


def _update(
    s: Session, logs: list[Path] | None, job: str | None, instance_type: str | None, retry: bool
) -> tuple[list[str], dict[str, bool]]:
    """Store what this call says: the logs' runs, and a machine type, a deadline or a --retry for their jobs. Returns
    the jobs to answer for, and the runs read, as _read() does.
    """
    read = _read(s, logs, instance_type) if logs else {}
    if job and not (known := store.runs(s.history, job=job)):
        fail(f"no runs of {job!r} in {s.path}. Its jobs: {', '.join(store.jobs(s.history)) or 'none yet'}")
    if job and instance_type and not logs:  # it names the machine type of the job's latest run
        store.add_run(s.history, known[-1].with_config(instance_type=instance_type))
    ran = {p.job for app_id in read for p in store.runs(s.history, app_id=app_id)}
    jobs = [job] if job else [name for name in store.jobs(s.history) if name in ran]
    for name in jobs:
        if s.sla is not None:
            store.choose(s.history, name, "sla", str(s.sla))
        if retry:
            store.choose(s.history, name, "retry", max(now(), store.runs(s.history, job=name)[-1].started_at))
    return jobs, read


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
        read[p.app_id] = store.add_run(s.history, p.with_config(instance_type=machine))
    for path, why in skipped:
        typer.echo(f"skipped {printable(str(path))}: {why}", err=True)
    if not read:
        fail("Nothing was read: no usable Spark event log there.")
    return read
