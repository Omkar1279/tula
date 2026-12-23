"""Command line, one responsibility each: ingest measures runs and checks the predictions they are trials of;
recommend decides and records the trial prediction (--dry-run records nothing); accuracy reports checked predictions.
predict, deprecated, is a what-if that records nothing. Every runtime, cost and decision comes from the library
(model.decide, model.cost) and every report's wording from report.py; this module resolves settings, calls them and
prints."""

import re
import sqlite3
from importlib.metadata import version as package_version
from pathlib import Path

import msgspec
import typer
from msgspec.structs import replace

from . import model, plugins, report, store
from .report import ERRORS
from .schema import Job, Settings, WorkloadProfile

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    help="Know what a data job will cost before you run it.",
)


@app.callback(invoke_without_command=True)
def main(version: bool = typer.Option(False, "--version", is_eager=True, help="Show the installed Tula version.")):
    if version:
        typer.echo(package_version("tula"))
        raise typer.Exit()


DB = typer.Option(None, help="The SQLite history [default: from tula.toml, else tula.db].")
CONFIG = typer.Option(Path("tula.toml"), "--config", help="Optional settings file.")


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


def fail(message: str):
    typer.echo(message, err=True)
    raise typer.Exit(1)


def _setup(config: Path, db: Path | None, write: bool = False):
    """Settings, the history, the prices and the billing basis, each checked before any command uses them. Only a
    command that records opens the history for writing; the rest open it read-only, so they can't change it."""
    try:
        cfg = Settings.load(config)
    except msgspec.DecodeError as e:
        fail(f"{config}: {e}")
    prices = plugins.load("prices", cfg.price_provider).prices(cfg.prices)
    billing = model.Billing(cfg.billing, cfg.cluster_overhead_s, cfg.master)
    try:
        model.billed_terms(billing, prices)
    except ValueError as e:
        fail(ERRORS["billing"].format(config=config, error=e))
    try:
        return cfg, store.connect(db or cfg.db, readonly=not write), prices, billing
    except store.UnsupportedSchemaError as e:
        fail(str(e))
    except sqlite3.OperationalError:
        fail(ERRORS["no history"].format(db=db or cfg.db))


def _instances(prices: dict) -> dict | None:
    """The measured machine factors the price file names; without them, machine types are assumed equal per core."""
    return model.data(f"instances/{prices['instances']}") if prices.get("instances") else None


def _runs(con, job: str) -> tuple[list, list]:
    """The job's basis runs (none when no run is complete) and every stored run of it; an unknown job is an error."""
    every = store.runs(con)
    mine = [p for p in every if p.job == job]
    if not mine:
        jobs = ", ".join(sorted({p.job for p in every}))
        fail(ERRORS["unknown job" if jobs else "empty history"].format(job=job, jobs=jobs))
    try:
        return model.basis(mine, job), mine
    except ValueError:
        return [], mine


def _measured(collector, files: list[Path], instance_type: str | None, cfg: Settings, config: Path) -> WorkloadProfile:
    """One run's profile with its machine type, which event logs don't record; ValueError when nothing names it."""
    p = collector.collect(files, instance_type)
    machine = p.config.instance_type or cfg.jobs.get(p.job, Job()).instance_type or cfg.instance_type
    if not machine:
        raise ValueError(ERRORS["unknown machine"].format(job=p.job, config=config))
    return replace(p, config=replace(p.config, instance_type=machine))


@app.command()
def ingest(
    paths: list[Path],
    db: Path = DB,
    config: Path = CONFIG,
    instance_type: str = typer.Option(
        None,
        help="Machine type the runs used; event logs don't record it [default: "
        "the job's instance_type in tula.toml, else instance_type there].",
    ),
):
    """Read Spark event logs, score their completeness, store each run once and check the predictions they are trials of.
    Exit 1 when no input was stored or already stored: every one skipped, or none found."""
    cfg, con, prices, billing = _setup(config, db, write=True)
    collector = plugins.load("collectors", cfg.collector)
    logs, skipped = collector.find(paths)
    added, stored = [], [0, 0]  # stored: new runs, runs already in the history
    for files in logs:
        try:
            p = _measured(collector, files, instance_type, cfg, config)
        except (ValueError, OSError) as e:
            skipped.append((files[0], str(e)))
            continue
        before = store.trial(con, p)  # the prediction this run is a trial of, and the run that checks it until now
        new = store.add_run(con, p, model.cost(p.config, p.runtime_s, prices, billing))
        stored[not new] += 1
        typer.echo(report.ingested(p, new))
        if not new:
            continue
        for scored in store.predictions(con, scored_app_id=p.app_id):
            typer.echo(report.score(scored, billing, prices))
        if before and before[1] and before[2]:
            typer.echo(report.TAKES.format(*before))
        if why := store.unscored(con, p):
            typer.echo(report.CHECKS_NONE.format(why))
        if p.completeness >= model.MIN_COMPLETENESS:
            added.append(p.job)
    typer.echo(report.ingest_total(*stored, skipped))
    if not sum(stored):
        fail(ERRORS["all skipped" if skipped else "no logs"])
    if added:
        job = added[0] if len(set(added)) == 1 else "<job>"
        sla = "" if cfg.jobs.get(job, Job()).sla_s else " --sla <runtime limit, e.g. 2h>"
        typer.echo(f"next: tula recommend {job}{sla}")


@app.command(hidden=True, deprecated=True)
def predict(
    job: str,
    workers: int = typer.Option(None),
    machine: str = typer.Option(None),
    db: Path = DB,
    config: Path = CONFIG,
    partition_mb: int = typer.Option(None, help="Input split and AQE target size."),
):
    """Deprecated: use tula recommend JOB --dry-run. A what-if, never stored, so it can't supersede or take the score
    of a trial prediction. With only the worker count changed, its numbers are decide()'s, the ones tula recommend
    prints; a machine-type or partition what-if uses the stage estimator, experimental and outside the supported worker-count trial."""
    _, con, prices, billing = _setup(config, db)
    constants, (runs, _) = model.data("constants"), _runs(con, job)
    if not runs:
        fail(ERRORS["no complete run"].format(job=job, hint=report.HINTS["no complete run"]))
    c, p = runs[0].config, runs[-1]
    size = (partition_mb << 20) if partition_mb else None
    new = replace(
        model.move(c, machine or c.instance_type, prices["machines"]),
        workers=workers or c.workers,
        input_split_bytes=size or c.input_split_bytes,
        shuffle_partition_bytes=size or c.shuffle_partition_bytes,
    )
    t = report.clock(p.runtime_s)
    typer.echo(report.current_config(runs, constants, billing, prices))
    # Only the worker count changes: the worker-count estimate, as recommend's row.
    if replace(new, workers=c.workers) == c:
        d = model.decide(runs, [new.workers], None, prices, constants, billing=billing)
        unlisted = {"workers": new.workers, "point": None, "reason": d.why}
        row = next((r for r in d.rows if r["workers"] == new.workers), unlisted)
        typer.echo(report.worker_what_if(row, c.workers, t))
    else:
        p50, p95 = model.estimate(
            runs, new, constants, store.residuals(con, job), _instances(prices), prices["machines"]
        )
        typer.echo(report.stage_what_if(new, p50, p95, model.cost(new, p50, prices, billing), t))
    typer.echo(report.WHAT_IF_NOT_STORED)


@app.command()
def recommend(
    job: str,
    sla: float = typer.Option(
        None,
        parser=seconds,
        help="Runtime limit, such as 85s, 120m or 2h (a bare number "
        "is seconds), met by the guarded runtime [default: the job's sla_s in tula.toml].",
    ),
    margin: float = typer.Option(
        None,
        parser=share,
        help="Margin on the SLA check, such as 10% [default: the "
        "grid preset for the job's class, fitted in-sample on one Dataproc grid].",
    ),
    explain: bool = typer.Option(False, "--explain", help="Every count's numbers, the economics and the evidence."),
    db: Path = DB,
    config: Path = CONFIG,
    max_vcpus: int = typer.Option(
        None, help="vCPU quota for the cluster, masters included [default: max_vcpus in tula.toml]."
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="The same report, with nothing recorded: the history "
        "is opened read-only, so a pending trial keeps its prediction.",
    ),
):
    """Test a smaller worker count, keep the current one, or say what is missing (see docs/model.md). Only the worker
    count changes. A count to test is recorded as the trial prediction, its point estimate as p50 and its guarded
    runtime as the upper value, to be checked by the next run with it; --dry-run records nothing."""
    cfg, con, prices, billing = _setup(config, db, write=not dry_run)
    constants, (runs, every) = model.data("constants"), _runs(con, job)
    sla = sla if sla is not None else cfg.jobs.get(job, Job()).sla_s
    p = (runs or every)[-1]
    c = p.config
    if cfg.workers and any(w < 1 for w in cfg.workers):
        fail(ERRORS["workers"].format(config=config))
    quota = max_vcpus if max_vcpus is not None else cfg.max_vcpus
    if quota is not None and quota < 1:
        fail(ERRORS["max_vcpus"].format(config=config))
    d = model.decide(
        runs,
        cfg.workers or list(range(prices["min_workers"], c.workers + 1)),
        sla,
        prices,
        constants,
        store.residuals(con, job),
        _instances(prices),
        quota,
        billing,
        margin,
    )
    view = report.View(p, len(runs), d, sla, billing, prices)
    typer.echo(report.verdict(view))
    typer.echo(report.context(view))
    if d.verdict == "inspect only":
        typer.echo(report.inspect_only(view, every[-3:]))
        return
    typer.echo(report.comparison(view))
    typer.echo(report.counts(view))
    typer.echo(report.risks(view))
    typer.echo(report.track_record(view, store.predictions(con, job)))
    if explain:
        typer.echo(report.explain(view))
    trial = view.trial
    if not trial:
        typer.echo(report.next_step(view))
        return
    if dry_run:
        typer.echo(report.DRY_RUN.format(workers=d.workers))
        return
    new = replace(c, workers=d.workers)
    sources = {
        "prices": prices["source"],
        "constants": constants["source"],
        "estimate": "two-number",
        "range": [trial["low"], trial["high"]],
        "sla_s": sla,
        "margin": d.analysis["margin"],
        "billing": billing.basis,
        "price_fingerprint": report.price_fingerprint(prices),
        "master": billing.master,
        "cluster_overhead_s": billing.overhead_s,
    }
    pid = store.add_prediction(
        con,
        job,
        "recommend",
        new,
        [p.app_id for p in runs],
        runs[0].input_bytes,
        trial["point"],
        trial["guarded"],
        trial["cost_point"],
        d.analysis["baseline_cost"],
        sources,
    )
    known = cfg.jobs.get(job, Job()).instance_type or cfg.instance_type
    needs = "" if known else f" --instance-type {c.instance_type}"
    typer.echo(report.trial_steps(view, plugins.load("adapters", cfg.adapter).settings(new), needs, pid))


@app.command()
def accuracy(
    job: str = typer.Argument(None, help="Only this job's predictions [default: every job]."),
    db: Path = DB,
    config: Path = CONFIG,
    research: bool = typer.Option(
        False,
        "--research",
        help="Add the replay backtest and the validation check tables: "
        "benchmark evidence on the stage estimator, not checked predictions.",
    ),
):
    """Checked predictions, read-only: each stored prediction and what checked it, then forecast accuracy, guarded
    runtime coverage, SLA compliance and realized savings, each over its own trials."""
    _, con, prices, billing = _setup(config, db)
    if job:
        _runs(con, job)  # a job the history doesn't hold is an error
    rows = store.predictions(con, job)
    typer.echo(report.accuracy(job, rows, billing, prices))
    if not research:
        typer.echo(report.RESEARCH_HINT)
        return
    runs, factors, machines = store.runs(con), _instances(prices), prices["machines"]
    if check := report.validation(rows, runs):
        typer.echo(check)
    typer.echo(report.backtest(model.backtest(runs, factors, machines), job))
    if not job:  # the held-out check pools every job of a class
        typer.echo(report.held_out(model.held_out(runs, model.data("constants"), factors, machines)))
