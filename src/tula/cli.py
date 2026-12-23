"""The command line. Every command loads a Session, decides or measures, shows a report and records at most one thing:
ingest stores runs, recommend stores the trial prediction, and accuracy and predict (deprecated) store nothing. The
calculations live in runtime, cost, decision and evaluation, and the wording in report."""

import re
import sqlite3
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Annotated, NamedTuple

import msgspec
import typer
from msgspec.structs import replace

from . import plugins, report, store
from .cost import Billing, billed_terms, cost
from .decision import decide
from .evaluation import backtest, held_out
from .report import ERRORS
from .runtime import MIN_COMPLETENESS, basis
from .schema import Config, Job, Settings, WorkloadProfile, data
from .stage import estimate, move

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    help="Know what a data job will cost before you run it.",
)


# Options


def seconds(text: str) -> float:
    """A duration such as 85s, 120m or 2h, in seconds; a bare number is seconds."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d*)?)\s*(s|m|min|h)?\s*", text)
    if not m or not float(m[1]):
        raise typer.BadParameter(ERRORS["duration"].format(text))
    return float(m[1]) * {"s": 1, "m": 60, "min": 60, "h": 3600}[m[2] or "s"]


def share(text: str) -> float:
    """A margin such as 10% or 0.1."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d*)?)\s*(%?)\s*", text)
    if not m:
        raise typer.BadParameter(ERRORS["margin"].format(text))
    if not m[2] and float(m[1]) >= 1:
        raise typer.BadParameter(ERRORS["margin unit"].format(text, float(m[1]), m[1], float(m[1]) / 100))
    return float(m[1]) / (100 if m[2] else 1)


Db = Annotated[Path | None, typer.Option(help="The SQLite history [default: from tula.toml, else tula.db].")]
ConfigFile = Annotated[Path, typer.Option("--config", help="Optional settings file.")]
InstanceType = Annotated[
    str | None,
    typer.Option(
        help="Machine type the runs used; event logs don't record it [default: the job's instance_type in tula.toml, "
        "else instance_type there]."
    ),
]
Sla = Annotated[
    float | None,
    typer.Option(
        parser=seconds,
        help="Runtime limit, such as 85s, 120m or 2h (a bare number is seconds), met by the guarded runtime "
        "[default: the job's sla_s in tula.toml].",
    ),
]
Margin = Annotated[
    float | None,
    typer.Option(
        parser=share,
        help="Margin on the SLA check, such as 10% [default: the grid preset for the job's class, fitted in-sample on "
        "one Dataproc grid].",
    ),
]
MaxVcpus = Annotated[
    int | None,
    typer.Option(help="vCPU quota for the cluster, masters included [default: max_vcpus in tula.toml]."),
]
Explain = Annotated[bool, typer.Option("--explain", help="Every count's numbers, the economics and the evidence.")]
DryRun = Annotated[
    bool,
    typer.Option(
        "--dry-run",
        help="The same report, with nothing recorded: the history is opened read-only, so a pending trial keeps its "
        "prediction.",
    ),
]
OneJob = Annotated[str | None, typer.Argument(help="Only this job's predictions [default: every job].")]
Research = Annotated[
    bool,
    typer.Option(
        "--research",
        help="Add the replay backtest and the validation check tables: benchmark evidence on the stage estimator, not "
        "checked predictions.",
    ),
]
PartitionMb = Annotated[int | None, typer.Option(help="Input split and AQE target size.")]
Version = Annotated[bool, typer.Option("--version", is_eager=True, help="Show the installed Tula version.")]
TULA_TOML = Path("tula.toml")


# What the commands share


class Session(NamedTuple):
    """What every command works with, each part checked."""

    settings: Settings
    history: sqlite3.Connection
    prices: dict
    billing: Billing
    constants: dict

    @property
    def instances(self) -> dict | None:
        """The measured machine factors the price file names; without them, machine types are assumed equal per core."""
        name = self.prices.get("instances")
        return data(f"instances/{name}") if name else None

    def job(self, name: str) -> Job:
        """The job's own settings, all unset when tula.toml doesn't name it."""
        return self.settings.jobs.get(name, Job())

    def instance_type(self, job: str) -> str | None:
        return self.job(job).instance_type or self.settings.instance_type


def fail(message: str):
    typer.echo(message, err=True)
    raise typer.Exit(1)


def _load(config: Path, db: Path | None, write: bool = False) -> Session:
    """Only a command that records opens the history for writing; the rest open it read-only, so they can't change
    it."""
    try:
        settings = Settings.load(config)
    except msgspec.DecodeError as e:
        fail(f"{config}: {e}")
    prices = plugins.load("prices", settings.price_provider).prices(settings.prices)
    billing = Billing(settings.billing, settings.cluster_overhead_s, settings.master)
    try:
        billed_terms(billing, prices)
    except ValueError as e:
        fail(ERRORS["billing"].format(config=config, error=e))
    path = db or settings.db
    try:
        history = store.connect(path, readonly=not write)
    except store.UnsupportedSchemaError as e:
        fail(str(e))
    except sqlite3.OperationalError:
        fail(ERRORS["no history"].format(db=path))
    return Session(settings, history, prices, billing, data("constants"))


def _runs(s: Session, job: str) -> tuple[list[WorkloadProfile], list[WorkloadProfile]]:
    """The job's basis runs (none when no run is complete) and every stored run of it; an unknown job is an error."""
    every = store.runs(s.history)
    mine = [p for p in every if p.job == job]
    if not mine:
        jobs = ", ".join(sorted({p.job for p in every}))
        fail(ERRORS["unknown job" if jobs else "empty history"].format(job=job, jobs=jobs))
    try:
        return basis(mine, job), mine
    except ValueError:
        return [], mine


@app.callback(invoke_without_command=True)
def main(version: Version = False):
    if version:
        typer.echo(package_version("tula"))
        raise typer.Exit()


# ingest


@app.command()
def ingest(paths: list[Path], db: Db = None, config: ConfigFile = TULA_TOML, instance_type: InstanceType = None):
    """Read Spark event logs, score their completeness, store each run once and check the predictions they are trials of.
    Exit 1 when no input was stored or already stored: every one skipped, or none found."""
    s = _load(config, db, write=True)
    collector = plugins.load("collectors", s.settings.collector)
    logs, skipped = collector.find(paths)
    stored, ready = {True: 0, False: 0}, set()  # runs by whether they are new; jobs with a new complete run
    for files in logs:
        try:
            p = _with_machine(s, collector.collect(files, instance_type), config)
        except (ValueError, OSError) as e:
            skipped.append((files[0], str(e)))
            continue
        new = _store_run(s, p)
        stored[new] += 1
        if new and p.completeness >= MIN_COMPLETENESS:
            ready.add(p.job)
    typer.echo(report.ingest_total(stored[True], stored[False], skipped))
    if not any(stored.values()):
        fail(ERRORS["all skipped" if skipped else "no logs"])
    if ready:
        job = ready.pop() if len(ready) == 1 else "<job>"
        typer.echo(report.recommend_next(job, has_sla=bool(s.job(job).sla_s)))


def _with_machine(s: Session, p: WorkloadProfile, config: Path) -> WorkloadProfile:
    """The run with its machine type, which event logs don't record; ValueError when nothing names it."""
    machine = p.config.instance_type or s.instance_type(p.job)
    if not machine:
        raise ValueError(ERRORS["unknown machine"].format(job=p.job, config=config))
    return replace(p, config=replace(p.config, instance_type=machine))


def _store_run(s: Session, p: WorkloadProfile) -> bool:
    """Store one run and show it with the predictions it checks. False when it was stored already."""
    before = store.trial(s.history, p)  # the prediction this run is a trial of, and the run that checks it until now
    new = store.add_run(s.history, p, cost(p.config, p.runtime_s, s.prices, s.billing))
    typer.echo(report.ingested(p, new))
    if new:
        for scored in store.predictions(s.history, scored_app_id=p.app_id):
            typer.echo(report.score(scored, s.billing, s.prices))
        if before and before[1] and before[2]:
            typer.echo(report.TAKES.format(*before))
        if why := store.unscored(s.history, p):
            typer.echo(report.CHECKS_NONE.format(why))
    return new


# recommend


@app.command()
def recommend(
    job: str,
    sla: Sla = None,
    margin: Margin = None,
    explain: Explain = False,
    db: Db = None,
    config: ConfigFile = TULA_TOML,
    max_vcpus: MaxVcpus = None,
    dry_run: DryRun = False,
):
    """Test a smaller worker count, keep the current one, or say what is missing (see docs/model.md). Only the worker
    count changes. A count to test is recorded as the trial prediction, its point estimate as p50 and its guarded
    runtime as the upper value, to be checked by the next run with it; --dry-run records nothing."""
    s = _load(config, db, write=not dry_run)
    runs, every = _runs(s, job)
    allowed, quota = _limits(s, config, max_vcpus)
    view = _decide(s, runs, every, allowed, sla if sla is not None else s.job(job).sla_s, quota, margin)
    typer.echo(report.recommend(view, every[-3:], store.predictions(s.history, job), explain))
    if view.trial and dry_run:
        typer.echo(report.DRY_RUN.format(workers=view.d.workers))
    elif view.trial:
        trial = replace(view.c, workers=view.d.workers)
        spark_settings = plugins.load("adapters", s.settings.adapter).settings(trial)
        pid = _store_trial(s, view, trial)
        typer.echo(report.trial_steps(view, spark_settings, pid, machine_known=bool(s.instance_type(job))))


def _limits(s: Session, config: Path, max_vcpus: int | None) -> tuple[list[int], int | None]:
    """The worker counts tula.toml allows (none: every count from the platform's minimum) and the vCPU quota."""
    if any(w < 1 for w in s.settings.workers):
        fail(ERRORS["workers"].format(config=config))
    quota = max_vcpus if max_vcpus is not None else s.settings.max_vcpus
    if quota is not None and quota < 1:
        fail(ERRORS["max_vcpus"].format(config=config))
    return s.settings.workers, quota


def _decide(
    s: Session,
    runs: list[WorkloadProfile],
    every: list[WorkloadProfile],
    allowed: list[int],
    sla: float | None,
    quota: int | None,
    margin: float | None,
) -> report.View:
    p = (runs or every)[-1]
    d = decide(
        runs,
        allowed or list(range(s.prices["min_workers"], p.config.workers + 1)),
        sla,
        s.prices,
        s.constants,
        store.residuals(s.history, p.job),
        s.instances,
        quota,
        s.billing,
        margin,
    )
    return report.View(p, runs, d, sla, s.billing, s.prices)


def _store_trial(s: Session, v: report.View, trial: Config) -> str:
    """Record the count to test as the job's trial prediction, with the terms its saving can later be compared on."""
    row, analysis = v.trial, v.d.analysis
    return store.add_prediction(
        s.history,
        v.p.job,
        "recommend",
        trial,
        [p.app_id for p in v.runs],
        v.runs[0].input_bytes,
        row["point"],
        row["guarded"],
        row["cost_point"],
        analysis["baseline_cost"],
        {
            "prices": s.prices["source"],
            "constants": s.constants["source"],
            "estimate": "two-number",
            "range": [row["low"], row["high"]],
            "sla_s": v.sla,
            "margin": analysis["margin"],
            "billing": s.billing.basis,
            "price_fingerprint": report.price_fingerprint(s.prices),
            "master": s.billing.master,
            "cluster_overhead_s": s.billing.overhead_s,
        },
    )


# accuracy


@app.command()
def accuracy(
    job: OneJob = None,
    db: Db = None,
    config: ConfigFile = TULA_TOML,
    research: Research = False,
):
    """Checked predictions, read-only: each stored prediction and what checked it, then forecast accuracy, guarded
    runtime coverage, SLA compliance and realized savings, each over its own trials."""
    s = _load(config, db)
    if job:
        _runs(s, job)  # a job the history doesn't hold is an error
    stored = store.predictions(s.history, job)
    typer.echo(report.accuracy(job, stored, s.billing, s.prices))
    typer.echo(_research(s, job, stored) if research else report.RESEARCH_HINT)


def _research(s: Session, job: str | None, stored: list) -> str:
    runs, machines = store.runs(s.history), s.prices["machines"]
    parts = [report.validation(stored, runs), report.backtest(backtest(runs, s.instances, machines), job)]
    if not job:  # the held-out check pools every job of a class
        parts.append(report.held_out(held_out(runs, s.constants, s.instances, machines)))
    return "\n".join(part for part in parts if part)


# predict


@app.command(hidden=True, deprecated=True)
def predict(
    job: str,
    workers: int | None = None,
    machine: str | None = None,
    db: Db = None,
    config: ConfigFile = TULA_TOML,
    partition_mb: PartitionMb = None,
):
    """Deprecated: use tula recommend JOB --dry-run. A what-if, never stored, so it can't supersede or take the score
    of a trial prediction. With only the worker count changed, its numbers are decide()'s, the ones tula recommend
    prints; a machine-type or partition what-if uses the stage estimator, experimental and outside the supported
    worker-count trial."""
    s = _load(config, db)
    runs, _ = _runs(s, job)
    if not runs:
        fail(ERRORS["no complete run"].format(job=job, hint=report.HINTS["no complete run"]))
    now, size = runs[0].config, partition_mb << 20 if partition_mb else None
    new = replace(
        move(now, machine or now.instance_type, s.prices["machines"]),
        workers=workers or now.workers,
        input_split_bytes=size or now.input_split_bytes,
        shuffle_partition_bytes=size or now.shuffle_partition_bytes,
    )
    typer.echo(report.current_config(runs, s.constants, s.billing, s.prices))
    only_workers = replace(new, workers=now.workers) == now
    typer.echo(_worker_what_if(s, runs, new) if only_workers else _stage_what_if(s, runs, new))
    typer.echo(report.WHAT_IF_NOT_STORED)


def _worker_what_if(s: Session, runs: list[WorkloadProfile], new: Config) -> str:
    """The worker-count estimate, as recommend's row."""
    d = decide(runs, [new.workers], None, s.prices, s.constants, billing=s.billing)
    unlisted = {"workers": new.workers, "point": None, "reason": d.why}
    row = next((r for r in d.rows if r["workers"] == new.workers), unlisted)
    return report.worker_what_if(row, runs[0].config.workers, report.clock(runs[-1].runtime_s))


def _stage_what_if(s: Session, runs: list[WorkloadProfile], new: Config) -> str:
    own = store.residuals(s.history, runs[0].job)
    p50, p95 = estimate(runs, new, s.constants, own, s.instances, s.prices["machines"])
    spent = cost(new, p50, s.prices, s.billing)
    return report.stage_what_if(new, p50, p95, spent, report.clock(runs[-1].runtime_s))
