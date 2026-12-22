"""Command line, one responsibility each: ingest measures runs and checks the predictions they are trials of;
recommend decides and records the trial prediction (--dry-run records nothing); accuracy reports checked predictions.
predict, deprecated, is a what-if that records nothing. Every runtime, cost and decision comes from the library
(model.decide, model.cost); this module resolves settings and prints."""

import hashlib
import json
import re
import sqlite3
import statistics
from importlib.metadata import version as package_version
from pathlib import Path

import msgspec
import typer
from msgspec.structs import replace

from . import model, plugins, store
from .schema import Config, Job, Settings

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
money = lambda x: "no price" if x is None else f"${x:.4f}"
plural = lambda n, word: f"{n} {word}{'s' * (n != 1)}"
# A range of two values, or one value when both ends print alike.
span = lambda lo, hi, f, between="–": f(lo) if f(lo) == f(hi) else f"{f(lo)}{between}{f(hi)}"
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


def seconds(text: str) -> float:
    """A duration such as 85s, 120m or 2h, in seconds; a bare number is seconds."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d*)?)\s*(s|m|min|h)?\s*", text)
    if not m or not float(m[1]):
        raise typer.BadParameter(
            f"{text!r} is not a positive duration such as 85s, 120m or 2h (a bare number is seconds)"
        )
    return float(m[1]) * {"s": 1, "m": 60, "min": 60, "h": 3600}[m[2] or "s"]


def share(text: str) -> float:
    """A margin such as 10% or 0.1."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d*)?)\s*(%?)\s*", text)
    if not m:
        raise typer.BadParameter(f"{text!r} is not a margin of zero or more, such as 10% or 0.1")
    if not m[2] and float(m[1]) >= 1:
        raise typer.BadParameter(
            f"{text!r} would be a margin of {float(m[1]):.0%}: write {m[1]}% or {float(m[1]) / 100:g}"
        )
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
        fail(f'{config}: billing: {e}. Give cluster_overhead_s with billing = "lifecycle" only.')
    try:
        return cfg, store.connect(db or cfg.db, readonly=not write), prices, billing
    except store.UnsupportedSchemaError as e:
        fail(str(e))
    except sqlite3.OperationalError:
        fail(f"no history at {db or cfg.db}: ingest event logs first: tula ingest <folder>")


def _instances(prices: dict) -> dict | None:
    """The measured machine factors the price file names; without them, machine types are assumed equal per core."""
    return model.data(f"instances/{prices['instances']}") if prices.get("instances") else None


def _runs(con, job: str) -> tuple[list, list]:
    """The job's basis runs (none when no run is complete) and every stored run of it; an unknown job is an error."""
    every = store.runs(con)
    mine = [p for p in every if p.job == job]
    if not mine:
        jobs = sorted({p.job for p in every})
        hint = f"its jobs: {', '.join(jobs)}" if jobs else "ingest its event logs first: tula ingest <folder>"
        fail(f"no runs of {job!r} in this history; {hint}")
    try:
        return model.basis(mine, job), mine
    except ValueError:
        return [], mine


def _clock(t0: float):
    """A duration formatter in one unit for a whole report, chosen from the current runtime, and the unit."""
    unit, div = ("s", 1) if t0 < 600 else ("min", 60) if t0 < 36000 else ("h", 3600)
    return (lambda x, u=True: "—" if x is None else f"{x / div:.1f}" + (f" {unit}" if u else "")), unit


def _basis(b: model.Billing, prices: dict) -> str:
    """The billing basis in words, with its minimum billed time per node."""
    overhead, minimum = model.billed_terms(b, prices)
    what = {
        "window": "the application's runtime, on a cluster that runs anyway",
        "lifecycle": f"a cluster per run: the application's runtime + {overhead:.0f} s of cluster overhead per node",
        "window+min": "the application's runtime (the interim default; set billing in tula.toml)",
    }[b.basis]
    return f"{b.basis}, {what}, " + (f"at least {minimum:.0f} s per node" if minimum else "no minimum")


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
            p = collector.collect(files, instance_type)
        except (ValueError, OSError) as e:
            skipped.append((files[0], str(e)))
            continue
        machine = p.config.instance_type or cfg.jobs.get(p.job, Job()).instance_type or cfg.instance_type
        if not machine:
            unknown = (
                f"{p.job}'s machine type is unknown, since event logs don't record it: pass "
                f"--instance-type, or set instance_type under [jobs.{p.job}] in {config}"
            )
            skipped.append((files[0], unknown))
            continue
        p, s = replace(p, config=replace(p.config, instance_type=machine)), p.shape()
        before = store.trial(con, p)  # the prediction this run is a trial of, and the run that checks it until now
        new = store.add_run(con, p, model.cost(p.config, p.runtime_s, prices, billing))
        stored[not new] += 1
        typer.echo(
            f"{'added ' if new else 'exists'} {p.app_id}  {p.job}  {p.runtime_s:.1f}s  complete {p.completeness:.0%}  "
            f"{s['class']} ({s['shuffle_ratio']} shuffle bytes per input byte)"
        )
        for problem in p.problems:
            typer.echo(f"       - {problem}")
        if not new:
            continue
        for row in store.predictions(con, scored_app_id=p.app_id):
            typer.echo(_score(row, billing, prices))
        if before and before[1] and before[2]:
            typer.echo(f"       takes prediction {before[0]} from {before[1]}, which started later and now checks none")
        if why := store.unscored(con, p):
            typer.echo(f"       checks no prediction: {why}")
        if p.completeness >= model.MIN_COMPLETENESS:
            added.append(p.job)
    for path, why in skipped:
        typer.echo(f"skipped {path}: {why}")
    typer.echo(f"{plural(stored[0], 'run')} added, {stored[1]} already stored, {len(skipped)} skipped")
    if not sum(stored):
        fail("nothing ingested: " + ("every input was skipped" if skipped else "no Spark event logs found"))
    if added:
        job = added[0] if len(set(added)) == 1 else "<job>"
        sla = "" if cfg.jobs.get(job, Job()).sla_s else " --sla <runtime limit, e.g. 2h>"
        typer.echo(f"next: tula recommend {job}{sla}")


def _price_fingerprint(prices: dict) -> str:
    """Fingerprint the actual values, not just the price file's source label."""
    return hashlib.sha256(json.dumps(prices, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def _priced_otherwise(src: dict, billing: model.Billing, prices: dict) -> list[str]:
    """The billing basis and price file a prediction was made on, where they differ from today's or weren't recorded:
    its baseline cost can't be compared with a trial priced today."""
    changed = [
        src.get(k, f"unrecorded {k}")
        for k, now in (("billing", billing.basis), ("prices", prices["source"]))
        if src.get(k) != now
    ]
    if src.get("price_fingerprint") != _price_fingerprint(prices):
        changed.append("different or unrecorded price values")
    if "master" not in src or src["master"] != billing.master:
        changed.append("different or unrecorded master type")
    if "cluster_overhead_s" not in src or src["cluster_overhead_s"] != billing.overhead_s:
        changed.append("different or unrecorded cluster overhead")
    return changed


def _score(row: tuple, billing: model.Billing, prices: dict) -> str:
    """A stored prediction and what checked it: what was estimated, what was measured, and what that verifies. A what-if
    that tula predict stored before what-ifs became read-only shows its point and empirical bound, never a range. The
    trial's cost is priced now, and compared with the baseline only on the basis and prices it was made on."""
    pid, _, kind, status, config, p50, p95, _, actual, _, changed, current, sources = row
    c, src, (t, _) = msgspec.json.decode(config, type=Config), json.loads(sources), _clock(p50)
    low, high, sla = *src.get("range", (p50, p95)), src.get("sla_s")
    if status == "failed":
        return (
            f"failed {pid}: the {c.workers}-worker trial is incomplete ({', '.join(json.loads(changed))}): it counts "
            "as a failed trial, and a later retry doesn't erase it"
        )
    if kind == "predict":
        head = f"{status} {pid}: {c.workers} workers, what-if point {t(p50)}, empirical upper {t(p95)}"
    else:
        head = f"{status} {pid}: {c.workers} workers, predicted {t(low, False)}–{t(high)}"
    if status != "scored":
        if kind != "predict":
            head += f", guarded {t(p95)}" + (f" against the SLA {t(sla)}" if sla else "")
        if status == "open":
            return f"{head}: no run has checked it yet"
        return (
            f"{head}: runs that start after a newer prediction for this count check that one; a run that started "
            "before it still checks this one"
        )
    if kind == "predict":
        where = ""
    elif low <= actual <= high:
        where = "inside the predicted range, "
    elif actual > high:
        where = "above the range, "
    else:
        where = "below the range, "
    held = "conditions held" if changed == "[]" else "conditions changed: " + ", ".join(json.loads(changed))
    line = f"{head}, actual {t(actual)} ({where}{actual / p50 - 1:+.1%} against the point estimate)\n       "
    if sla is not None:
        line += f"SLA {t(sla)} {'met' if actual <= sla else 'MISSED'} · "
    spent, other = model.cost(c, actual, prices, billing), _priced_otherwise(src, billing, prices)
    if spent is not None and other:
        line += (
            f"cost {money(spent)} on the {billing.basis} basis, not compared with before: the prediction was "
            f"made on {' and '.join(other)} · "
        )
    elif spent is not None and current:
        if spent < current:
            saving = f"a verified saving of {money(current - spent)} ({1 - spent / current:.0%})"
        else:
            saving = f"no saving ({spent / current - 1:+.0%})"
        line += (
            f"cost {money(spent)} against {money(current)} before: {saving} on one run, list price × measured "
            f"runtime, {billing.basis} basis · "
        )
    return line + held + ". One run is not a repeatable saving; the bill may differ."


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
        fail(f"no complete run of {job!r}: {HINTS['no complete run']}")
    c, p = runs[0].config, runs[-1]
    size = (partition_mb << 20) if partition_mb else None
    new = replace(
        model.move(c, machine or c.instance_type, prices["machines"]),
        workers=workers or c.workers,
        input_split_bytes=size or c.input_split_bytes,
        shuffle_partition_bytes=size or c.shuffle_partition_bytes,
    )
    t, current = _clock(p.runtime_s)[0], model.current_cost(runs, prices, billing)
    typer.echo(
        f"{job}: {p.shape()['class']}, {len(runs)} run(s) at the current config, Spark {p.engine_version}, "
        f"{c.workers} x {c.instance_type}"
    )
    typer.echo(
        f"model constants: {constants['source']}; prices: {prices['source']}; billing: {_basis(billing, prices)}"
    )
    typer.echo(
        f"  current:   {c.workers} workers, {c.input_split_bytes >> 20}/{c.shuffle_partition_bytes >> 20} MB  "
        f"{t(statistics.median(p.runtime_s for p in runs))} measured  {money(current)} per run"
    )
    # Only the worker count changes: the worker-count estimate, as recommend's row.
    if replace(new, workers=c.workers) == c:
        d = model.decide(runs, [new.workers], None, prices, constants, billing=billing)
        r = next((r for r in d.rows if r["workers"] == new.workers), {"point": None, "reason": d.why})
        if r["point"] is None:
            what_if = f"not estimated: {r['reason']}"
        else:
            what_if = (
                f"{span(r['low'], r['high'], t, ' to ')}, point {t(r['point'])} (two-number estimate, the same as "
                f"tula recommend's row)  {span(r['cost_point'], r['cost'], money, ' to ')} per run"
            )
            if r["break_even"] is not None:
                what_if += f", break-even {t(r['break_even'])}"
            if new.workers > c.workers:
                what_if += ", more workers than now: an extrapolation, never a trial"
        typer.echo(f"  what-if:   {plural(new.workers, 'worker')}  {what_if}")
    else:
        p50, p95 = model.estimate(
            runs, new, constants, store.residuals(con, job), _instances(prices), prices["machines"]
        )
        typer.echo(
            f"  what-if:   {new.workers} x {new.instance_type}, {new.input_split_bytes >> 20}/"
            f"{new.shuffle_partition_bytes >> 20} MB  point {t(p50)}, upper {t(p95)} (stage estimator, experimental: "
            "machine type and partition size are outside the supported worker-count trial; empirical bound, p95 "
            f"coverage unvalidated)  {money(model.cost(new, p50, prices, billing))} per run"
        )
    typer.echo(
        "not stored: a what-if is never a trial prediction. tula recommend JOB --dry-run shows every count; "
        "tula recommend records the trial"
    )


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
    c, p = (runs or every)[-1].config, (runs or every)[-1]
    if cfg.workers and any(w < 1 for w in cfg.workers):
        fail(f"{config}: workers must be positive integers")
    quota = max_vcpus if max_vcpus is not None else cfg.max_vcpus
    if quota is not None and quota < 1:
        fail(f"{config}: max_vcpus must be a positive integer")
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
    typer.echo(f"{d.verdict}{f' {d.workers} workers' if d.verdict == 'test' else ''}: {d.why}")
    cls, rate = p.shape()["class"], model.rate(c, prices, billing.master)
    typer.echo(
        f"\n{job} · {plural(len(runs), 'complete run')} · {c.workers} × {c.instance_type}, "
        f"{plural(c.executors_per_node, 'executor')} × {plural(c.cores_per_executor, 'core')} per worker · "
        f"Spark {p.engine_version} · {cls}"
    )
    typer.echo(f"billing   {_basis(billing, prices)}")
    cluster = ""
    if rate is not None:
        cluster = (
            f"; {plural(c.workers, 'worker')} + {prices['master_nodes']} master ({billing.master or c.instance_type}): "
            f"{money(rate * 3600)} per hour"
        )
    typer.echo(f"prices    {prices['source']}{cluster}")
    t, unit = _clock(d.analysis.get("runtime_s") or p.runtime_s)
    if d.verdict == "inspect only":
        for r in every[-3:]:
            spent = money(model.cost(r.config, r.runtime_s, prices, billing) if rate else None)
            problems = "".join(f"\n          - {x}" for x in r.problems)
            typer.echo(f"measured  {r.app_id}: {t(r.runtime_s)}, complete {r.completeness:.0%}, {spent}{problems}")
        hint = next((h for k, h in HINTS.items() if k in d.why), "see docs/model.md for the supported setup.")
        typer.echo(f"next      {hint}")
        return
    trial = {r["workers"]: r for r in d.rows}[d.workers] if d.verdict == "test" else None
    _comparison(c, d, trial, sla, t)
    _counts(c, d, trial, sla, t, unit)
    _risks(job, d, sla, trial, cls, len(runs), t)
    _verified(con, job, t)
    if explain:
        _explain(d, billing, prices, sla, t)
    if trial and dry_run:
        typer.echo(
            f"\ndry run   nothing stored. Without --dry-run, tula recommend records this {d.workers}-worker trial as a "
            f"prediction, and the first {d.workers}-worker run to start after that is scored against it."
        )
    elif trial:
        n = replace(c, workers=d.workers)
        pid = store.add_prediction(
            con,
            job,
            "recommend",
            n,
            [p.app_id for p in runs],
            runs[0].input_bytes,
            trial["point"],
            trial["guarded"],
            trial["cost_point"],
            d.analysis["baseline_cost"],
            {
                "prices": prices["source"],
                "constants": constants["source"],
                "estimate": "two-number",
                "range": [trial["low"], trial["high"]],
                "sla_s": sla,
                "margin": d.analysis["margin"],
                "billing": billing.basis,
                "price_fingerprint": _price_fingerprint(prices),
                "master": billing.master,
                "cluster_overhead_s": billing.overhead_s,
            },
        )
        needs = (
            "" if cfg.jobs.get(job, Job()).instance_type or cfg.instance_type else f" --instance-type {c.instance_type}"
        )
        typer.echo(
            f"\nverify\n  1. Run {job} once on {d.workers} workers, everything else unchanged, with these Spark "
            f"settings:\n     {plugins.load('adapters', cfg.adapter).settings(n)}"
            f"\n  2. tula ingest <that run's event log>{needs}"
            f"\n     The first {d.workers}-worker run to start after now is scored against prediction {pid}: its "
            f"runtime against the range, the SLA, and its cost against now.\n  Rerunning tula recommend for {job} "
            "replaces this prediction only for runs that start after that: a trial already running keeps it."
        )
        typer.echo(f"stored as prediction {pid}: the next run with this config is scored against it")
    elif sla is None:
        typer.echo(
            f"\nnext      give a runtime limit, such as --sla 2h, or sla_s under [jobs.{job}] in tula.toml, to get "
            "a trial"
        )
    elif d.verdict == "no supported downsizing decision":
        typer.echo(
            "\nnext      the current count misses the SLA already, and Tula never tests a larger count: raise the "
            "limit or speed the job up. List larger counts in workers in tula.toml to see where the point estimate "
            "meets it (analysis only)"
        )
    elif not any(r["workers"] < c.workers for r in d.rows):
        typer.echo(
            f"\nnext      no count below the current {c.workers} is allowed: workers in tula.toml, else from the "
            f"price file's minimum, {prices['min_workers']}"
        )
    else:
        typer.echo(
            "\nnext      nothing to test now: ingest new runs as they happen, and run recommend again when the "
            "code, the input or the SLA changes"
        )


def _comparison(c: Config, d: model.Decision, trial: dict | None, sla: float | None, t) -> None:
    """Now against the trial, side by side: runtime, the SLA check, cost per run, the saving and break-even."""
    t0, c0, margin = d.analysis["runtime_s"], d.analysis["baseline_cost"], d.analysis["margin"]
    numbers = [
        (
            "",
            f"now: {plural(c.workers, 'worker')}, measured",
            trial and f"trial: {plural(d.workers, 'worker')}, estimated",
        ),
        ("runtime", t(t0), trial and span(trial["point"], trial["high"], t, " to ") + " (point to range end)"),
    ]
    if sla is not None:
        headroom = f"{t(sla - t0)} headroom" if t0 <= sla else f"{t(t0 - sla)} over"
        checked = trial and (
            f"checked at {t(trial['guarded'])}, the range end {margin:+.1%}: {t(sla - trial['guarded'])} headroom"
        )
        numbers.append((f"SLA {t(sla)}", headroom, checked))
    numbers.append(
        ("cost per run", f"{money(c0)} (list price)", trial and span(trial["cost_point"], trial["cost"], money, " to "))
    )
    if trial:
        amount = span(c0 - trial["cost"], c0 - trial["cost_point"], money, " to ")
        percent = span(trial["saving"] / c0, 1 - trial["cost_point"] / c0, lambda x: f"{x:.0%}", " to ")
        numbers.append(("saving per run", "", f"{amount} ({percent})"))
        numbers.append(("break-even runtime", "", f"{t(trial['break_even'])}: any slower costs more than now"))
    typer.echo("")
    for label, now, estimate in numbers:
        typer.echo(f"{label:20}{now:32}{estimate or ''}".rstrip())


def _counts(c: Config, d: model.Decision, trial: dict | None, sla: float | None, t, unit: str) -> None:
    """One row per count, then the chain floor and the optimum at the point estimate with no margin."""
    a, c0 = d.analysis, d.analysis["baseline_cost"]
    typer.echo(
        f"\n{'workers':>8}  {'runtime ' + unit:>14}  {'guarded ' + unit:>10}  {'cost per run $':>15}  {'vs now':>11}  "
        f"{'break-even ' + unit:>13}  result"
    )
    for r in d.rows:
        if r["point"] is None:
            typer.echo(f"{r['workers']:8}  {'':73}  rejected: {r['reason']}")
            continue
        now = r["workers"] == c.workers
        if now:
            result = "current count"
        elif r["reason"]:
            result = f"rejected: {r['reason']}"
        elif r is trial:
            result = "TRIAL: the cheapest count that passes every check"
        else:
            result = f"passes every check, #{r['rank']} by cost"
        below = " (point estimate below the floor)" if r["point"] < a.get("floor_s", 0) else ""
        runtime = span(r["low"], r["high"], lambda x: t(x, False))
        spent = span(r["cost_point"], r["cost"], lambda x: f"{x:.4f}")
        if now:
            guarded = vs_now = break_even = "—"
        else:
            guarded = t(r["guarded"], False)
            vs_now = span(r["cost_point"] / c0 - 1, r["cost"] / c0 - 1, lambda x: f"{x:+.0%}", "…")
            break_even = "never" if r["break_even"] is None else t(r["break_even"], False)
        typer.echo(
            f"{'>' if r is trial else ' '}{r['workers']:7}  {runtime:>14}  {guarded:>10}  {spent:>15}  {vs_now:>11}  "
            f"{break_even:>13}  {result}{below}"
        )
    if "floor_s" in a:
        if sla is None:
            against = ""
        elif sla < a["floor_s"]:
            against = ". The SLA is below it, so no worker count can meet it"
        else:
            against = ". It doesn't rule the SLA out"
        typer.echo(
            f"floor     {t(a['floor_s'])}: driver time + the longest chain of dependent stages, each at its longest "
            f"task; reported, never used to decide{against}"
        )
    if a["optimum"] is not None:
        o = {r["workers"]: r for r in d.rows}[a["optimum"]]
        if o["workers"] == c.workers:
            why = "the current count"
        elif o is trial:
            why = "the trial's count"
        else:
            not_trial = o["reason"] or ("no SLA was given" if sla is None else f"#{o['rank']} by cost at the range end")
            change = f"{o['cost_point'] / c0 - 1:+.0%}"
            why = f"{t(o['point'])}, {money(o['cost_point'])} ({change}); not the trial: {not_trial}"
        typer.echo(
            f"optimum   {plural(o['workers'], 'worker')} at the point estimate with no margin (level A, analysis): "
            f"{why}"
        )


def _risks(job: str, d: model.Decision, sla: float | None, trial: dict | None, cls: str, runs: int, t) -> None:
    """What could make the decision wrong, then the evidence it rests on."""
    risks = []
    if trial and trial["break_even"] < sla:
        risk = (
            f"Meeting the SLA doesn't guarantee the saving: a {d.workers}-worker run that takes between "
            f"{t(trial['break_even'])} (break-even) and {t(sla)} (the SLA) meets the SLA but costs more than now"
        )
        if trial["loses_saving"]:
            risk += f"; the guarded runtime, {t(trial['guarded'])}, is past break-even already"
        risks.append(risk + ". The margin protects the SLA, not the saving.")
    if cls != "shuffle-heavy":
        risks.append(
            f"{job} is {cls}: the available validation covers shuffle-heavy jobs only, so this result is unvalidated "
            "for its class."
        )
    if runs == 1:
        risks.append("One run is weak evidence: it can't show how much the runtime varies from run to run.")
    if trial:
        risks.append(
            "Assumed: the same code, input size, machine type, executor layout and partition settings; fixed "
            "executors; a dedicated cluster; list prices. Unchecked: shuffle disk and output equivalence."
        )
    listed = "\nrisks\n" + "".join(f"  - {x}\n" for x in risks) if risks else "\n"
    evidence = "".join(f"  {x}\n" for x in d.evidence.split("; "))
    typer.echo(f"{listed}evidence\n{evidence}", nl=False)


def _verified(con, job: str, t) -> None:
    """How many of the job's trials have been checked, and how the latest one went."""
    done = [r for r in store.predictions(con, job) if r[3] in ("scored", "failed")]
    if not done:
        typer.echo(
            f"verified  none yet: no trial of {job} has been scored, so every number above is measured or estimated"
        )
        return
    pid, _, _, status, _, p50, _, _, actual, _, changed, *_ = done[-1]
    if status == "failed":
        latest = "failed"
    else:
        held = "conditions held" if changed == "[]" else "conditions changed"
        latest = f"{t(actual)} against {t(p50)} estimated ({actual / p50 - 1:+.1%}), {held}"
    failed = sum(r[3] == "failed" for r in done)
    typer.echo(
        f"verified  {plural(len(done), 'trial')} scored, {failed} failed; latest {pid}: {latest}. "
        f"tula accuracy {job} lists them."
    )


def _explain(d: model.Decision, b: model.Billing, prices: dict, sla: float | None, t) -> None:
    """recommend --explain: how each number is made, then every count's numbers and its first rejection."""
    a = d.analysis
    overhead, minimum = model.billed_terms(b, prices)
    typer.echo("\nhow these numbers are made (docs/model.md)")
    if "fixed_s" in a:
        typer.echo(
            f"  runtime    T(N) = B + A/N: B = {t(a['fixed_s'])} doesn't shrink with workers (driver, stage start-up, "
            f"tails); A = {a['work_s']:.1f} worker-s of work does. Warm-up read as either gives the range."
        )
    typer.echo(
        f"  guarded    range end × (1 {a['margin']:+.1%}), checked against the SLA; cost is compared at the range end"
    )
    typer.echo(
        f"  cost       rate(N) × max(runtime + {overhead:.0f} s, {minimum:.0f} s), every node; now "
        f"{money(a['baseline_cost'])} from the measured {t(a['runtime_s'])}"
    )
    typer.echo(
        "  margins    SLA margin = SLA / range end − 1; cost margin = break-even / range end − 1, where break-even "
        "= now's cost / rate(N) − overhead"
    )
    if "n_econ" in a:
        typer.echo(
            f"  economics  N_econ = √(A·r / (B + overhead)) = {a['n_econ']:.2f} ({a['economic_shape']}), r = master / "
            f"worker price = {a['price_ratio']:.2f}; with the billing minimum {a['n_econ_billed'] or 0:.3g} "
            f"({a['billed_economic_shape']}){', which binds at some counts' if a['minimum_binds'] else ''}. "
            "Enumeration decides; the closed form explains."
        )
    if sla is not None:
        typer.echo(f"  N_SLA      {a['n_sla'] or 'no allowed count'} at the point estimate")
    typer.echo(
        f"\n{'workers':>8} {'point':>7} {'low':>7} {'high':>7} {'guarded':>8} {'cost@pt':>8} {'cost@end':>8} "
        f"{'saving':>8} {'b-even':>7} {'SLA m':>6} {'cost m':>6} {'rank':>4}  first rejection"
    )
    pct = lambda x: "—" if x is None else f"{x:+.0%}"
    for r in d.rows:
        if r["point"] is None:
            typer.echo(f"{r['workers']:8} {'':93}  {r['reason']}")
            continue
        typer.echo(
            f"{r['workers']:8} {t(r['point'], False):>7} {t(r['low'], False):>7} {t(r['high'], False):>7} "
            f"{t(r['guarded'], False):>8} {r['cost_point']:8.4f} {r['cost']:8.4f} {r['saving']:+8.4f} "
            f"{t(r['break_even'], False):>7} {pct(r['sla_slack']):>6} {pct(r['cost_slack']):>6} "
            f"{r['rank'] or '':>4}  {r['reason'] or '—'}"
        )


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
    for name in dict.fromkeys(r[1] for r in rows):
        scores = "".join("\n  " + _score(r, billing, prices).replace("\n", "\n  ") for r in rows if r[1] == name)
        typer.echo(name + scores)
    trials = [r for r in rows if r[2] == "recommend"]  # what-ifs that tula predict stored before 0.1 are listed only
    done = [r for r in trials if r[3] in ("scored", "failed")]
    held = [r for r in done if r[3] == "scored" and r[10] == "[]"]
    src, failed = {r[0]: json.loads(r[12]) for r in rows}, sum(r[3] == "failed" for r in done)
    sla = [(r, src[r[0]]["sla_s"]) for r in done if src[r[0]].get("sla_s") is not None]
    paid = [
        (r[11], model.cost(msgspec.json.decode(r[4], type=Config), r[8], prices, billing))
        for r in held
        if r[11] and not _priced_otherwise(src[r[0]], billing, prices)
    ]
    paid = [(before, after) for before, after in paid if after is not None]
    saved, before = sum(b - a for b, a in paid), sum(b for b, _ in paid)
    inside = sum(lo <= r[8] <= hi for r in held for lo, hi in [src[r[0]].get("range", (r[5], r[6]))])
    if trials:
        summary = (
            f"{plural(len(trials), 'trial prediction')} from tula recommend: {len(done) - failed} scored, {failed} "
            f"failed, {len(trials) - len(done)} not yet checked"
        )
    else:
        summary = (
            f"no trial predictions{f' of {job}' if job else ''} yet: tula recommend stores one when it proposes a trial"
        )
    if len(rows) > len(trials):
        summary += (
            f"; {plural(len(rows) - len(trials), 'what-if')} stored by tula predict before 0.1, listed and left out"
        )
    typer.echo(("\n" if rows else "") + summary)
    if trials:
        yet = "none yet: no scored trial with conditions held"
        if held:
            mape = statistics.mean(abs(r[5] - r[8]) / r[8] for r in held)
            forecast = (
                f"MAPE {mape:.1%} against the point estimate over {plural(len(held), 'scored trial')} with conditions "
                f"held; {inside} inside the predicted range"
            )
            coverage = (
                f"{sum(r[8] <= r[6] for r in held)} of {len(held)} ran within the guarded runtime, the range end with "
                "the margin: not a calibrated p95"
            )
        else:
            forecast = coverage = yet
        if sla:
            met = sum(r[3] == "scored" and r[8] <= s for r, s in sla)
            late = sum(r[3] == "scored" and r[8] > s for r, s in sla)
            compliance = (
                f"{met} of {len(sla)} checked trials met their SLA; {late} late, "
                f"{sum(r[3] == 'failed' for r, _ in sla)} failed"
            )
        else:
            compliance = "none yet: no checked trial with an SLA"
        if paid:
            realized = (
                f"{money(saved)}, {saved / before:.0%} of the baseline cost, over {plural(len(paid), 'trial run')} "
                f"with conditions held: list price × measured runtime on the {billing.basis} basis, one run each, "
                "not the bill"
            )
        else:
            realized = yet + ", on the prices and basis it was predicted on"
        if len(held) > len(paid):
            realized += f"; {len(held) - len(paid)} not compared: predicted on other or unrecorded prices or billing"
        typer.echo(f"  forecast accuracy   {forecast}")
        typer.echo(f"  guarded coverage    {coverage}")
        typer.echo(f"  SLA compliance      {compliance}")
        typer.echo(f"  realized saving     {realized}")
    if research:
        _research(con, job, rows, prices)
    else:
        typer.echo("\ntula accuracy --research adds the replay backtest and the validation check tables")


def _research(con, job: str | None, rows: list[tuple], prices: dict) -> None:
    """accuracy --research: the validation check on the scored predictions, the replay backtest and, over every
    job, the held-out validation check."""
    factors, machines = _instances(prices), prices["machines"]
    runs, constants = store.runs(con), model.data("constants")
    shape = {p.job: p.shape()["class"] for p in runs}
    scored = [r for r in rows if r[8] and r[10] == "[]"]
    if scored:
        typer.echo(
            "\nvalidation check on the scored predictions with conditions held, trials and what-ifs pooled (cost = "
            "list price x actual runtime, not billed cost; coverage of the stored upper value: a guarded runtime or an "
            "empirical bound, neither a calibrated p95)"
        )
        typer.echo(f"  {'class':14} {'n':>5} {'MAPE':>6} {'coverage':>9}   validation check")
        for cls in sorted({shape[r[1]] for r in scored}):
            of = [r for r in scored if shape[r[1]] == cls]
            typer.echo(f"  {cls:14} " + model.gate1([abs(r[5] - r[8]) / r[8] for r in of], [r[8] <= r[6] for r in of]))
    errors = {}
    for name, change, _, _, predicted, actual in model.backtest(runs, factors, machines):
        if job in (None, name):
            errors.setdefault((name, change), []).append(abs(predicted - actual) / actual)
    typer.echo(f"\nreplay backtest\n{'job':24} {'change':15} {'pairs':>5} {'MAPE':>6} {'worst':>6}")
    for (name, change), e in sorted(errors.items()):
        typer.echo(f"{name:24} {change:15} {len(e):5} {sum(e) / len(e):6.1%} {max(e):6.1%}")
    if not errors:
        typer.echo("none: the backtest predicts each run from the job's other complete runs")
    if job:  # the held-out check pools every job of a class
        return
    held_out = sorted(model.held_out(runs, constants, factors, machines).items())
    typer.echo(
        f"\n  {'class':14} {'n':>5} {'MAPE':>6} {'coverage':>9}   validation check, held out: each config's latest "
        "run, against a nominal p95 split-conformal bound fitted on the others (same grid, not validated on new "
        "clusters)"
    )
    for cls, (e, covered) in held_out:
        typer.echo(f"  {cls:14} " + model.gate1(e, covered))
    if not held_out:
        typer.echo("  none: it needs several configs of a job, each with more than one run")
