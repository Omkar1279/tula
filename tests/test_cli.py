"""The report and settings (the CLI report contract): `tula recommend` prints decide()'s decision and nothing it didn't
compute, on each billing basis, with the chain floor beside the forecast; `tula ingest` says what a trial verified.
Golden outputs: set TULA_REGEN=1 after a deliberate change and review the diff in tests/fixtures/expected/."""
import json, os, re
from pathlib import Path

import msgspec
import pytest
from msgspec.structs import replace
from typer.testing import CliRunner

from tula import cli, model, spark, store
from tula.cli import app
from tula.schema import WorkloadProfile

ROOT = Path(__file__).parents[1]
EXPECTED, LOGS = ROOT / "tests/fixtures/expected", ROOT / "tests/fixtures/eventlogs"
GRID = msgspec.json.decode((ROOT / "benchmarks/results/dataproc-grid-n2.json").read_bytes(), type=list[WorkloadProfile])
SOURCE = next(p for p in GRID if p.app_id == "application_1797605853235_0003")  # the worker-count analysis §10's shuffle run
TRIAL = next(p for p in GRID if p.app_id == "application_1797602894442_0027")  # a 4-worker run of the same job
ALLOWED, prices, constants = [2, 3, 4, 5, 6, 8, 12], model.data("prices/gcp-us-central1"), model.data("constants")
BASES = {"window": model.Billing("window"), "lifecycle": model.Billing("lifecycle", overhead_s=275.0),
         "window+min": model.Billing()}
run = CliRunner().invoke


def agrees(out: str, d: model.Decision) -> None:
    """The report shows decide()'s decision: its verdict line first and unchanged (benchmarks/before_after.py and
    decision_paths.py read it), its evidence, and every count's numbers as the library computed them, to the printed
    precision (seconds here)."""
    lines, f1, f4 = out.splitlines(), "{:.1f}".format, "{:.4f}".format
    assert lines[0] == f"{d.verdict}{f' {d.workers} workers' if d.verdict == 'test' else ''}: {d.why}"
    assert all(f"  {part}" in lines for part in d.evidence.split("; "))
    table = {int(m[1]): m.groups()[1:] for m in (re.match(r"^[> ] *(\d+)  +(\S+) +(\S+) +(\S+) +(\S+) +(\S+)  (.*)$", x)
                                                  for x in lines) if m}
    span = lambda lo, hi, f: f(lo) if f(lo) == f(hi) else f"{f(lo)}–{f(hi)}"
    for r in (r for r in d.rows if r["point"] is not None):
        runtime, guarded, cost, _, be, result = table[r["workers"]]
        now = r["reason"] == "current count"
        assert runtime == span(r["low"], r["high"], f1) and cost == span(r["cost_point"], r["cost"], f4)
        assert guarded == ("—" if now else f1(r["guarded"]))
        assert be == ("—" if now else "never" if r["break_even"] is None else f1(r["break_even"]))
        assert (r["reason"] in result) if r["reason"] else ("TRIAL" in result) == (r["workers"] == d.workers and
                                                                                   d.verdict == "test")


def history(tmp_path, basis="window", runs=(SOURCE,), extra=""):
    """A history holding `runs` and a tula.toml on `basis` that allows the worker-count analysis's counts."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    db = store.connect(tmp_path / "t.db")
    for p in runs:
        store.add_run(db, p)
    config = tmp_path / "tula.toml"
    overhead = "\ncluster_overhead_s = 275" if basis == "lifecycle" else ""
    config.write_text(f'db = "{tmp_path / "t.db"}"\nworkers = {ALLOWED}\nbilling = "{basis}"{overhead}\n{extra}')
    return db, config


masked = lambda out: re.sub(r"prediction [0-9a-f]{8}", "prediction <id>", out)


def golden(name: str, text: str) -> None:
    path = EXPECTED / name
    if os.environ.get("TULA_REGEN"):
        path.write_text(text)
    assert text == path.read_text()


def test_golden_cli_output_on_the_bundled_logs(tmp_path):
    """The bundled 1-worker local runs can only be kept (Dataproc's minimum is 2 workers): ingest, then each job with a
    limit, without one, and with every detail."""
    db, text = str(tmp_path / "t.db"), ""
    for args in (["ingest", str(LOGS / "spark35"), str(LOGS / "spark4"), "--instance-type", "n2-standard-4"],
                 ["recommend", "fixture_shuffle", "--sla", "60"], ["recommend", "fixture_narrow"],
                 ["recommend", "fixture_skewed", "--sla", "1m", "--explain"]):
        result = run(app, [*args, "--db", db, "--config", str(tmp_path / "none.toml")])  # not the repository's tula.toml
        assert result.exit_code == 0, result.output
        text += f"$ tula {' '.join(args[:1] + [a.replace(str(LOGS), 'tests/fixtures/eventlogs') for a in args[1:]])}\n" \
                f"{result.output}\n"
    golden("cli-bundled.txt", text)


def test_golden_cli_output_on_research_15s_worked_example(tmp_path):
    """The worker-count analysis §10's report, through the CLI, on the window and lifecycle bases, with an SLA no count meets and
    without one."""
    text = ""
    for basis, args in [("window", ["--sla", "85s"]), ("lifecycle", ["--sla", "85s"]), ("window", ["--sla", "40"]),
                        ("window", [])]:
        _, config = history(tmp_path / f"{basis}{len(text)}", basis)
        result = run(app, ["recommend", "grid_shuffle", *args, "--config", str(config)])
        assert result.exit_code == 0, result.output
        text += f"$ tula recommend grid_shuffle {' '.join(args)}  # billing = {basis}\n{masked(result.output)}\n"
    golden("cli-worked-example.txt", text)


@pytest.mark.parametrize("basis, c0, guarded_loses", [("window", "$0.0206", True), ("lifecycle", "$0.1458", False)])
def test_worked_example_worked_example_through_the_cli(tmp_path, basis, c0, guarded_loses):
    """§10's numbers: now 45.2 s; trial 4 workers, 52.5 s to 56.0 s, SLA checked at 71.9 s; break-even 63.3 s on the
    window basis and 173.3 s with 275 s of lifecycle overhead; the level A optimum 2 workers; the floor 29.0 s. On the
    window basis meeting the SLA doesn't guarantee the saving, and the report says so."""
    _, config = history(tmp_path, basis)
    out = run(app, ["recommend", "grid_shuffle", "--sla", "85s", "--config", str(config)]).output
    d = model.decide([SOURCE], ALLOWED, 85.0, prices, constants, billing=BASES[basis])
    agrees(out, d)
    assert out.startswith("test 4 workers") and f"{c0} (list price)" in out and "52.5 s to 56.0 s" in out
    assert "checked at 71.9 s, the range end +28.3%: 13.1 s headroom" in out
    assert {"window": "63.3 s: any slower", "lifecycle": "173.3 s: any slower"}[basis] in out
    assert "optimum   2 workers at the point estimate with no margin (level A, analysis): 74.5 s" in out
    assert "floor     29.0 s" in out and f"billing   {basis}," in out
    assert ("doesn't guarantee the saving" in out) == (basis == "window")
    assert ("past break-even already" in out) == guarded_loses


@pytest.mark.parametrize("basis", BASES)
@pytest.mark.parametrize("margin", [None, "10%"])
@pytest.mark.parametrize("sla", [None, 40.0, 60.0, 70.0, 85.0])
def test_the_cli_shows_the_library_decision_on_every_basis(tmp_path, basis, margin, sla):
    """CLI = library on each billing basis, with the grid margin or a stated one, at limits that give estimate only,
    no supported decision, keep and test; a count to test is stored with the inputs it was decided with."""
    db, config = history(tmp_path, basis)
    out = run(app, ["recommend", "grid_shuffle", "--config", str(config), *(["--sla", str(sla)] if sla else []),
                    *(["--margin", margin] if margin else [])]).output
    d = model.decide([SOURCE], ALLOWED, sla, prices, constants, billing=BASES[basis], margin=0.1 if margin else None)
    agrees(out, d)
    stored = store.predictions(db, "grid_shuffle")
    assert len(stored) == (d.verdict == "test")
    if stored:
        r = next(r for r in d.rows if r["workers"] == d.workers)
        assert stored[0][5:8] == (r["point"], r["guarded"], r["cost_point"]) and stored[0][11] == d.analysis["baseline_cost"]
        saved = json.loads(stored[0][12])
        assert {k: v for k, v in saved.items() if k not in ("prices", "constants", "price_fingerprint",
                                                             "master", "cluster_overhead_s")} == {
            "estimate": "two-number", "range": [r["low"], r["high"]], "sla_s": sla,
            "margin": d.analysis["margin"], "billing": basis}
        assert saved["price_fingerprint"] == cli._price_fingerprint(prices)
        assert saved["master"] == BASES[basis].master
        assert saved["cluster_overhead_s"] == BASES[basis].overhead_s


def test_the_library_floor_reproduces_floor_txt():
    """The chain floor (docs/model.md §2) from model.floor matches benchmarks/results/analytic/floor.txt: no grid run
    finished below its own floor, the per-job medians of floor / runtime, and the shuffle example's 29.0 s."""
    saved = (ROOT / "benchmarks/results/analytic/floor.txt").read_text()
    runs = [p for p in GRID if p.job.startswith("grid_") and p.completeness >= model.MIN_COMPLETENESS]
    assert f"chain (driver + longest parent-linked chain)         own {sum(model.floor(p) > p.runtime_s for p in runs)}/81" in saved
    import numpy as np
    for job in ("grid_narrow", "grid_shuffle", "grid_skewed"):
        median = np.median([model.floor(p) / p.runtime_s for p in runs if p.job == job])
        assert re.search(rf"{job} .*chain {median:.2f} x T0", saved)
    assert f"chain floor {model.floor(SOURCE):.1f} s" in saved
    assert model.decide([SOURCE], ALLOWED, 85.0, prices, constants).analysis["floor_s"] == model.floor(SOURCE)


@pytest.mark.parametrize("text, seconds", [("85", 85), ("85s", 85), ("85.5", 85.5), ("120m", 7200), ("90min", 5400),
                                           ("2h", 7200), ("1.5h", 5400)])
def test_sla_units(text, seconds):
    assert cli.seconds(text) == seconds


@pytest.mark.parametrize("text", ["85x", "-5", "0", "0s", "", "2 hours", "1h30m"])
def test_sla_units_refused(text, tmp_path):
    with pytest.raises(Exception):
        cli.seconds(text)
    _, config = history(tmp_path)
    assert run(app, ["recommend", "grid_shuffle", "--sla", text, "--config", str(config)]).exit_code == 2


def test_margins_and_units_reach_the_decision(tmp_path):
    assert (cli.share("10%"), cli.share("0.1"), cli.share("0")) == (0.1, 0.1, 0.0)
    _, config = history(tmp_path)
    same = [run(app, ["recommend", "grid_shuffle", *a, "--config", str(config)]).output.splitlines()[0]
            for a in (["--sla", "2m"], ["--sla", "120"])]
    assert same[0] == same[1]
    out = run(app, ["recommend", "grid_shuffle", "--sla", "85", "--margin", "10%", "--config", str(config)]).output
    assert out.startswith("test 3 workers") and "a stated margin +10.0%" in out
    for bad in ("-5%", "28", "1"):  # a bare 28 is 2800%, not 28%
        assert run(app, ["recommend", "grid_shuffle", "--sla", "85", "--margin", bad, "--config", str(config)]).exit_code == 2
    with pytest.raises(Exception, match="would be a margin of 2800%: write 28% or 0.28"):
        cli.share("28")


def test_billing_settings_are_checked_before_any_command(tmp_path):
    config = tmp_path / "tula.toml"
    for text, words in [('billing = "lifecycle"\n', "needs the cluster's overhead_s"),
                        ('billing = "window"\ncluster_overhead_s = 275\n', "no other takes one"),
                        ('billing = "monthly"\n', "unknown billing basis"), ('bill = "window"\n', "unknown field")]:
        config.write_text(text)
        result = run(app, ["accuracy", "--config", str(config), "--db", str(tmp_path / "t.db")])
        assert result.exit_code == 1 and words in result.output, result.output


def test_the_machine_type_comes_from_the_flag_then_the_job_then_the_default(tmp_path):
    """Event logs don't record the machine type. A job's instance_type in tula.toml, else the top-level one, names it;
    --instance-type overrides both; a run with none is skipped with what to do, never stored unpriced."""
    config, db = tmp_path / "tula.toml", tmp_path / "t.db"
    config.write_text(f'db = "{db}"\n\n[jobs.fixture_shuffle]\ninstance_type = "n2-standard-8"\n')
    out = run(app, ["ingest", str(LOGS / "spark35"), "--config", str(config)]).output
    assert sum(x.startswith("skipped ") for x in out.splitlines()) == 2 and "set instance_type under [jobs.fixture_narrow]" in out
    assert {p.job: p.config.instance_type for p in store.runs(store.connect(db))} == {"fixture_shuffle": "n2-standard-8"}
    config.write_text(f'db = "{db}"\ninstance_type = "e2-standard-4"\n\n[jobs.fixture_shuffle]\ninstance_type = "n2-standard-8"\n')
    run(app, ["ingest", str(LOGS / "spark35"), "--config", str(config)])
    assert {p.job: p.config.instance_type for p in store.runs(store.connect(db))} == \
        {"fixture_shuffle": "n2-standard-8", "fixture_narrow": "e2-standard-4", "fixture_skewed": "e2-standard-4"}
    run(app, ["ingest", str(LOGS / "spark4"), "--config", str(config), "--instance-type", "c3-standard-4"])
    assert {p.config.instance_type for p in store.runs(store.connect(db)) if p.engine_version.startswith("4")} == {"c3-standard-4"}


def test_unsupported_inputs_say_what_to_do(tmp_path):
    """Exit 1 for a job the history doesn't hold; inspect only, exit 0, with the next step, for an unpriced machine,
    dynamic allocation and a job whose runs are all incomplete."""
    db, config = history(tmp_path)
    result = run(app, ["recommend", "nojob", "--config", str(config)])
    assert result.exit_code == 1 and "no runs of 'nojob' in this history; its jobs: grid_shuffle" in result.output
    dynamic = replace(SOURCE, app_id="d", job="dyn", extensions={"spark": {**SOURCE.extensions["spark"], "dynamic_allocation": True}})
    unpriced = replace(SOURCE, app_id="u", job="unpriced", config=replace(SOURCE.config, instance_type="laptop"))
    partial = replace(SOURCE, app_id="p", job="partial", completeness=0.6, problems=["no application-end event"])
    for p in (dynamic, unpriced, partial):
        store.add_run(db, p)
    for job, words in [("dyn", "fixed-executor runs only"), ("unpriced", "Name a machine type the price file lists"),
                       ("partial", "at least 99% complete")]:
        result = run(app, ["recommend", job, "--sla", "85", "--config", str(config)])
        assert result.exit_code == 0 and result.output.startswith("inspect only: ") and words in result.output
    assert "- no application-end event" in run(app, ["recommend", "partial", "--config", str(config)]).output


def test_ingest_says_what_a_trial_verified(tmp_path, monkeypatch):
    """the worker-count analysis §10, after the trial: the grid's 4-worker run, moved after the prediction, is scored once; ingest
    prints predicted against actual, the SLA, and the cost against now on the prediction's basis; recommend then
    counts it as verified. An incomplete trial closes the prediction as failed."""
    db, config = history(tmp_path, extra='\n[jobs.grid_shuffle]\nsla_s = 85\n')
    assert "stored as prediction" in run(app, ["recommend", "grid_shuffle", "--config", str(config)]).output
    trials = iter([replace(TRIAL, started_at="2999-01-01T00:00:00+00:00")])
    monkeypatch.setattr(spark.SparkCollector, "find", staticmethod(lambda paths: ([[Path("trial")]], [])))
    monkeypatch.setattr(spark.SparkCollector, "collect", staticmethod(lambda files, t=None: next(trials)))
    out = run(app, ["ingest", "trial", "--config", str(config)]).output
    assert re.search(r"scored [0-9a-f]{8}: 4 workers, predicted 52.5–56.0 s, actual 54.1 s \(inside the predicted range, "
                     r"\+3.0% against the point estimate\)", out)
    assert "SLA 85.0 s met · cost $0.0176 against $0.0206 before: a verified saving of $0.0030 (14%) on one run" in out
    assert "verified  1 trial scored, 0 failed" in run(app, ["recommend", "grid_shuffle", "--config", str(config)]).output
    trials = iter([replace(TRIAL, app_id="early", started_at="2998-01-01T00:00:00+00:00", completeness=0.5,
                           problems=["no application-end event"])])  # started first, after the prediction: the trial
    out = run(app, ["ingest", "trial", "--config", str(config)]).output
    assert re.search(r"failed [0-9a-f]{8}: the 4-worker trial is incomplete \(no application-end event\)", out)
    out = run(app, ["accuracy", "grid_shuffle", "--config", str(config)]).output  # supersedes the '| failed' column
    assert re.search(r"\n  failed [0-9a-f]{8}: the 4-worker trial is incomplete", out)
    assert "2 trial predictions from tula recommend: 0 scored, 1 failed, 1 not yet checked" in out
    assert "  SLA compliance      0 of 1 checked trials met their SLA; 0 late, 1 failed" in out
    assert [r[3] for r in store.predictions(db)] == ["failed", "open"]  # the second, from the 4-worker run, is another count


def test_recommending_again_during_a_trial_changes_neither_its_decision_nor_its_score(tmp_path, monkeypatch):
    """the replay analysis §4's gap through the CLI. The worker-count analysis §10's 4-worker trial starts; before its log is ingested,
    recommend runs again (the same report) and with a looser SLA (another count, pending beside it). The trial is
    scored against the prediction made before it started, with that prediction's SLA, and takes it from a later run
    ingested first; the other count's run scores its own; a repeat and a run from before the predictions say why they
    check none."""
    db, config = history(tmp_path, extra='\n[jobs.grid_shuffle]\nsla_s = 85\n')
    first = run(app, ["recommend", "grid_shuffle", "--config", str(config)]).output
    with db:  # made on Jan 1; the trial starts an hour later
        db.execute("UPDATE predictions SET created_at = '2026-01-01T00:00:00+00:00'")
    (made,) = [r[0] for r in store.predictions(db)]
    assert masked(run(app, ["recommend", "grid_shuffle", "--config", str(config)]).output) == masked(first)
    assert run(app, ["recommend", "grid_shuffle", "--sla", "120", "--config", str(config)]).output.startswith("test 2 workers")
    monkeypatch.setattr(spark.SparkCollector, "find", staticmethod(lambda paths: ([[Path("log")]], [])))

    def ingest(p):
        monkeypatch.setattr(spark.SparkCollector, "collect", staticmethod(lambda files, t=None: p))
        return run(app, ["ingest", "log", "--config", str(config)]).output
    assert f"scored {made}: 4 workers" in ingest(replace(TRIAL, app_id="later", started_at="2026-01-01T02:00:00+00:00"))
    out = ingest(replace(TRIAL, started_at="2026-01-01T01:00:00+00:00"))
    assert f"scored {made}: 4 workers, predicted 52.5–56.0 s" in out and "SLA 85.0 s met" in out
    assert f"takes prediction {made} from later, which started later and now checks none" in out
    out = ingest(replace(TRIAL, app_id="two", config=replace(TRIAL.config, workers=2), started_at="2999-01-01T00:00:00+00:00"))
    assert re.search(r"scored [0-9a-f]{8}: 2 workers, predicted 74.5–88.6 s, .*\n.*SLA 120.0 s", out)
    out = ingest(replace(TRIAL, app_id="repeat", started_at="2026-01-01T03:00:00+00:00"))
    assert f"checks no prediction: prediction {made} was checked by {TRIAL.app_id}, which started first" in out
    out = ingest(replace(TRIAL, app_id="before", started_at="2025-12-31T00:00:00+00:00"))
    assert f"checks no prediction: it started before prediction {made} was made, so it is history, not a trial" in out
    assert [r[3] for r in store.predictions(db)] == ["scored", "open", "scored"]


def test_a_trial_priced_on_another_basis_claims_no_saving(tmp_path, monkeypatch):
    """A prediction made on the window basis, its trial ingested after billing changed to lifecycle: the trial's cost is
    shown on the new basis and not compared with the baseline priced on the old one."""
    db, config = history(tmp_path, extra='\n[jobs.grid_shuffle]\nsla_s = 85\n')
    run(app, ["recommend", "grid_shuffle", "--config", str(config)])
    config.write_text(config.read_text().replace('billing = "window"', 'billing = "lifecycle"\ncluster_overhead_s = 275'))
    monkeypatch.setattr(spark.SparkCollector, "find", staticmethod(lambda paths: ([[Path("trial")]], [])))
    monkeypatch.setattr(spark.SparkCollector, "collect", staticmethod(
        lambda files, t=None: replace(TRIAL, started_at="2999-01-01T00:00:00+00:00")))
    out = run(app, ["ingest", "trial", "--config", str(config)]).output
    assert "on the lifecycle basis, not compared with before: the prediction was made on window" in out
    assert "verified saving" not in out and "no saving" not in out


def test_explain_adds_the_mathematics_and_every_column(tmp_path):
    _, config = history(tmp_path)
    plain, full = (run(app, ["recommend", "grid_shuffle", "--sla", "85", "--config", str(config), *x]).output
                   for x in ([], ["--explain"]))
    assert "N_econ" not in plain and "N_econ = √(A·r / (B + overhead)) = 1.70 (interior)" in full
    assert "B = 30.5 s doesn't shrink with workers" in full and "A = 88.1 worker-s" in full
    assert re.search(r"\n +2 +74.5 +74.5 +88.6 +113.6 +0.0146 +0.0173 .* -4% +\+19% +guarded runtime over the SLA", full)


WHAT_IFS = [["predict", "grid_shuffle", "--workers", n] for n in ("4", "2", "12", "1")] + [
    ["predict", "grid_shuffle", "--machine", "n2-standard-8", "--workers", "3"], ["predict", "grid_shuffle", "--partition-mb", "32"],
    ["recommend", "grid_shuffle", "--dry-run"], ["recommend", "grid_shuffle", "--dry-run", "--sla", "120"],
    ["recommend", "grid_shuffle", "--dry-run", "--margin", "10%", "--explain"], ["accuracy"], ["accuracy", "grid_shuffle"],
    ["accuracy", "--research"]]


def test_what_ifs_leave_the_history_unchanged_and_the_pending_trial_is_scored(tmp_path, monkeypatch):
    """Exploration is read-only (step 6B). recommend records the 4-worker trial; then predict at the trial's count and
    others, on another machine type and partition size, recommend --dry-run at other limits and margins, and accuracy
    leave the history byte-identical, so they can neither replace, supersede nor take the score of the pending trial:
    the next 4-worker run scores the prediction recommend made. The read-only connection refuses any write."""
    import hashlib, sqlite3
    db, config = history(tmp_path, extra='\n[jobs.grid_shuffle]\nsla_s = 85\n')
    assert "stored as prediction" in run(app, ["recommend", "grid_shuffle", "--config", str(config)]).output
    (pending,), digest = store.predictions(db), lambda: hashlib.sha256((tmp_path / "t.db").read_bytes()).hexdigest()
    before = digest()
    for args in WHAT_IFS:
        result = run(app, [*args, "--config", str(config)])
        assert result.exit_code == 0 and "stored as prediction" not in result.output, (args, result.output)
        assert digest() == before, args
    assert store.predictions(db) == [pending] and pending[3] == "open"
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        store.connect(tmp_path / "t.db", readonly=True).execute("DELETE FROM predictions")
    monkeypatch.setattr(spark.SparkCollector, "find", staticmethod(lambda paths: ([[Path("trial")]], [])))
    monkeypatch.setattr(spark.SparkCollector, "collect", staticmethod(
        lambda files, t=None: replace(TRIAL, started_at="2999-01-01T00:00:00+00:00")))
    out = run(app, ["ingest", "trial", "--config", str(config)]).output
    assert f"scored {pending[0]}: 4 workers, predicted 52.5–56.0 s, actual 54.1 s" in out
    assert [r[3] for r in store.predictions(db)] == ["scored"]


@pytest.mark.parametrize("basis", BASES)
def test_every_command_gives_a_worker_count_the_same_forecast(tmp_path, basis):
    """Requirement 1 of step 6B: for each allowed count, predict --workers, recommend and recommend --dry-run print the
    numbers of decide()'s row, the two-number estimate; recommend --dry-run prints recommend's report up to what it
    records. Only a change of machine type or partition size reaches the stage estimator, labelled experimental."""
    _, config = history(tmp_path, basis)
    d = model.decide([SOURCE], ALLOWED, 85.0, prices, constants, billing=BASES[basis])
    real, dry = (run(app, ["recommend", "grid_shuffle", "--sla", "85", "--config", str(config), *x]).output
                 for x in ([], ["--dry-run"]))
    agrees(real, d), agrees(dry, d)
    assert dry.split("\ndry run   nothing stored.")[0] == real.split("\nverify\n")[0]
    t, f4 = cli._clock(SOURCE.runtime_s)[0], "${:.4f}".format
    for r in d.rows:
        out = run(app, ["predict", "grid_shuffle", "--workers", str(r["workers"]), "--config", str(config)]).output
        assert cli.span(r["low"], r["high"], t, " to ") + f", point {t(r['point'])} (two-number estimate" in out
        assert cli.span(r["cost_point"], r["cost"], f4, " to ") + " per run" in out
        two = model.two_number(SOURCE, r["workers"])
        assert (r["point"], r["low"], r["high"]) == (two.point, two.low, two.high)
    out = run(app, ["predict", "grid_shuffle", "--machine", "n2-standard-8", "--config", str(config)]).output
    assert "stage estimator, experimental" in out and "two-number" not in out


def test_ingest_exit_codes(tmp_path):
    """Exit 1 when nothing was ingested: an empty folder, only unreadable files (another extension, JSON with no
    application, plain text, a corrupt zstd archive), a missing path (said, not a traceback), or no machine type for
    any log. A duplicate import stores nothing new and exits 0, as does a folder with bad files among good logs: a
    corrupt archive is one skipped log, never the end of the batch."""
    (tmp_path / "empty").mkdir(), (tmp_path / "bad").mkdir(), (tmp_path / "mixed").mkdir()
    (tmp_path / "bad/notes.txt").write_text("not a log"), (tmp_path / "bad/garbage").write_text('{"Event": "x"}\n')
    (tmp_path / "bad/plain").write_text("hello\nnot json\n"), (tmp_path / "bad/aaa.zst").write_bytes(bytes(range(256)) * 16)
    for log in (LOGS / "spark35").iterdir():
        (tmp_path / "mixed" / log.name).write_bytes(log.read_bytes())
    (tmp_path / "mixed/notes.txt").write_text("not a log"), (tmp_path / "mixed/aaa.zst").write_bytes(bytes(range(256)) * 16)
    ingest = lambda path, *x: run(app, ["ingest", str(path), "--db", str(tmp_path / "t.db"), "--config",
                                        str(tmp_path / "none.toml"), *x])
    for path, words in [("empty", "nothing ingested: no Spark event logs found"),
                        ("bad", "aaa.zst: not a readable zstd archive"), ("bad", "nothing ingested: every input was skipped"),
                        ("missing", "skipped " + str(tmp_path / "missing") + ": no such file or directory"),
                        ("mixed", "set instance_type under [jobs.fixture_narrow]")]:  # no machine type for any log
        result = ingest(tmp_path / path)
        assert result.exit_code == 1 and words in result.output and isinstance(result.exception, SystemExit), result.output
    first, again = (ingest(tmp_path / "mixed", "--instance-type", "n2-standard-4") for _ in range(2))
    assert first.exit_code == again.exit_code == 0
    assert "3 runs added, 0 already stored, 2 skipped" in first.output and "aaa.zst: not a readable zstd archive" in first.output
    assert "0 runs added, 3 already stored, 2 skipped" in again.output and "nothing ingested" not in again.output


def test_commands_on_an_empty_or_missing_history(tmp_path):
    """Reading commands never create a history: a missing one is exit 1 with what to do. An empty history has no
    predictions to report (exit 0); a job it doesn't hold is exit 1 with the jobs it does."""
    missing = str(tmp_path / "missing.db")
    for args in (["accuracy"], ["accuracy", "grid_shuffle"], ["predict", "grid_shuffle", "--workers", "4"],
                 ["recommend", "grid_shuffle", "--dry-run"]):
        result = run(app, [*args, "--db", missing, "--config", str(tmp_path / "none.toml")])
        assert result.exit_code == 1 and f"no history at {missing}: ingest event logs first" in result.output, args
    assert not Path(missing).exists()
    store.connect(tmp_path / "empty.db")
    result = run(app, ["accuracy", "--db", str(tmp_path / "empty.db"), "--config", str(tmp_path / "none.toml")])
    assert result.exit_code == 0 and result.output.startswith("no trial predictions yet")
    db, config = history(tmp_path / "h")
    result = run(app, ["accuracy", "nojob", "--config", str(config)])
    assert result.exit_code == 1 and "no runs of 'nojob' in this history; its jobs: grid_shuffle" in result.output


def test_accuracy_keeps_forecast_coverage_sla_and_saving_apart(tmp_path, monkeypatch):
    """The worker-count analysis §10's trial, scored: the four measures each over their own trials, and none called a p95. A what-if
    that tula predict stored before 0.1 is listed with its point and empirical bound and left out of all four. Priced on
    another basis, the trial claims no saving."""
    db, config = history(tmp_path, extra='\n[jobs.grid_shuffle]\nsla_s = 85\n')
    store.add_prediction(db, "grid_shuffle", "predict", replace(SOURCE.config, workers=2), [SOURCE.app_id],
                         SOURCE.input_bytes, 80.2, 102.9, 0.0157, 0.0206, {"estimate": "stage"})  # an old what-if
    run(app, ["recommend", "grid_shuffle", "--config", str(config)])
    monkeypatch.setattr(spark.SparkCollector, "find", staticmethod(lambda paths: ([[Path("trial")]], [])))
    monkeypatch.setattr(spark.SparkCollector, "collect", staticmethod(
        lambda files, t=None: replace(TRIAL, started_at="2999-01-01T00:00:00+00:00")))
    run(app, ["ingest", "trial", "--config", str(config)])
    out = run(app, ["accuracy", "--config", str(config)]).output
    assert re.search(r"\n  open [0-9a-f]{8}: 2 workers, what-if point 80.2 s, empirical upper 102.9 s: no run has", out)
    assert "1 trial prediction from tula recommend: 1 scored, 0 failed, 0 not yet checked; 1 what-if stored by tula " \
           "predict before 0.1, listed and left out" in out
    mape = abs(model.two_number(SOURCE, 4).point - TRIAL.runtime_s) / TRIAL.runtime_s
    for line in (f"  forecast accuracy   MAPE {mape:.1%} against the point estimate over 1 scored trial with conditions "
                 "held; 1 inside the predicted range",
                 "  guarded coverage    1 of 1 ran within the guarded runtime, the range end with the margin: not a "
                 "calibrated p95",
                 "  SLA compliance      1 of 1 checked trials met their SLA; 0 late, 0 failed",
                 "  realized saving     $0.0030, 14% of the baseline cost, over 1 trial run with conditions held: list "
                 "price × measured runtime on the window basis, one run each, not the bill"):
        assert line in out.splitlines(), line
    assert "\nreplay backtest\n" not in out and "validation check" not in out.replace("the validation check tables", "")
    assert "replay backtest" in run(app, ["accuracy", "--research", "--config", str(config)]).output
    config.write_text(config.read_text().replace('billing = "window"', 'billing = "lifecycle"\ncluster_overhead_s = 275'))
    out = run(app, ["accuracy", "--config", str(config)]).output
    assert "  realized saving     none yet: no scored trial with conditions held, on the prices and basis it was " \
           "predicted on; 1 not compared" in out and "not compared with before: the prediction was made on window" in out


def test_a_trial_predicted_before_its_basis_was_recorded_claims_no_saving(tmp_path, monkeypatch):
    """A history from before step 6 holds trial predictions with no billing basis or price file recorded: their
    baseline may be on another basis, so neither ingest nor accuracy subtracts a trial's cost from it."""
    db, config = history(tmp_path)
    store.add_prediction(db, "grid_shuffle", "recommend", replace(SOURCE.config, workers=5), [SOURCE.app_id],
                         SOURCE.input_bytes, 48.1, 63.5, 0.0188, 0.0206, {})
    monkeypatch.setattr(spark.SparkCollector, "find", staticmethod(lambda paths: ([[Path("trial")]], [])))
    monkeypatch.setattr(spark.SparkCollector, "collect", staticmethod(lambda files, t=None: replace(
        TRIAL, app_id="five", config=replace(TRIAL.config, workers=5), started_at="2999-01-01T00:00:00+00:00")))
    out = run(app, ["ingest", "trial", "--config", str(config)]).output
    assert "not compared with before: the prediction was made on unrecorded billing and unrecorded prices" in out
    out = run(app, ["accuracy", "--config", str(config)]).output
    assert "  realized saving     none yet: no scored trial with conditions held, on the prices and basis it was " \
           "predicted on; 1 not compared: predicted on other or unrecorded prices or billing" in out
    assert "  SLA compliance      none yet: no checked trial with an SLA" in out and "1 of 1 ran within the guarded" in out


def test_same_label_changed_price_values_suppresses_saving(tmp_path, monkeypatch):
    original_load = cli.plugins.load
    db, config = history(tmp_path, extra='\n[jobs.grid_shuffle]\nsla_s = 85\n')
    run(app, ["recommend", "grid_shuffle", "--config", str(config)])
    changed = {**prices, "machines": {**prices["machines"], "n2-standard-4":
               {**prices["machines"]["n2-standard-4"], "per_hour": 2.0}}}
    monkeypatch.setattr(cli.plugins, "load", lambda group, name: type("Price", (), {"prices": lambda self, x: changed})()
                        if group == "prices" else original_load(group, name))
    monkeypatch.setattr(spark.SparkCollector, "find", staticmethod(lambda paths: ([[Path("trial")]], [])))
    monkeypatch.setattr(spark.SparkCollector, "collect", staticmethod(
        lambda files, t=None: replace(TRIAL, started_at="2999-01-01T00:00:00+00:00")))
    out = run(app, ["ingest", "trial", "--config", str(config)]).output
    assert "different or unrecorded price values" in out and "verified saving" not in out


def test_invalid_worker_configuration_is_actionable(tmp_path):
    _, config = history(tmp_path)
    config.write_text(config.read_text().replace(f"workers = {ALLOWED}", "workers = [0, 4]"))
    result = run(app, ["recommend", "grid_shuffle", "--config", str(config)])
    assert result.exit_code == 1 and "workers must be positive integers" in result.output


def test_zero_quota_is_rejected_before_deciding(tmp_path):
    _, config = history(tmp_path)
    result = run(app, ["recommend", "grid_shuffle", "--max-vcpus", "0", "--config", str(config)])
    assert result.exit_code == 1 and "max_vcpus must be a positive integer" in result.output


def test_zero_allowed_count_is_rejected_by_platform_minimum():
    d = model.decide([SOURCE], [0, 4], 85, prices, constants)
    assert next(r for r in d.rows if r["workers"] == 0)["reason"].startswith("platform minimum")
