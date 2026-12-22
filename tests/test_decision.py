"""The worker-count decision (docs/model.md#cost-and-break-even, docs/model.md#checking-a-prediction): its boundaries,
one decision path for the CLI, the library and the benchmark replays (the replay analysis), the calibration rank, trial
accounting, and the n2 grid's measured forecast gap toward fewer workers, which crosses clusters (the cross-cluster
worker-count comparison)."""

import json, math, random, re
from fractions import Fraction
from pathlib import Path

import msgspec
import numpy as np
import pytest
from msgspec.structs import replace
from typer.testing import CliRunner

from tula import model, store
from tula.cli import app
from tula.schema import WorkloadProfile
from test_cli import agrees
from test_spark import profiles

MB, MINUTE, SHUFFLE_BOUND = 2**20, 60.0, 0.249  # the bundled shuffle-heavy bound, the docs' illustrative multiplier
prices = model.data("prices/gcp-us-central1")
p = profiles("spark35")["fixture_shuffle"]
four = replace(
    p.config,
    instance_type="n2-standard-4",
    workers=4,
    executors_per_node=2,
    cores_per_executor=2,
    executor_memory_gib=5.8193359375,
)
two = replace(four, workers=2)
GRID = Path(__file__).parents[1] / "benchmarks/results/dataproc-grid-n2.json"
REPLAY = Path(__file__).parents[1] / "benchmarks/results/regret-n2.json"
grid = lambda: msgspec.json.decode(GRID.read_bytes(), type=list[WorkloadProfile])
instances = model.data("instances/gcp")


def basis(config=four, minutes=70.0, repeats=1):
    return [replace(p, app_id=f"base{i}", config=config, runtime_s=minutes * MINUTE) for i in range(repeats)]


def decide(runs, allowed, sla, fixed_forecast, **options):
    """model.decide with a set forecast and margin."""
    forecast, margin = fixed_forecast
    return model.decide(
        runs, allowed, sla, prices, model.data("constants"), forecast=forecast, margin=margin, **options
    )


def fixed(p50_minutes: dict, bound=SHUFFLE_BOUND, seen=None):
    """A forecast with set runtimes (minutes, by worker count) and no range, and the margin e^bound − 1, the
    illustrative multiplier; records the configs it was asked."""

    def forecast(c):
        if seen is not None:
            seen.append(c)
        return model.Range(*[p50_minutes[c.workers] * MINUTE] * 3)

    return forecast, math.exp(bound) - 1


def test_boundary_fixture_95_minutes_keeps_four_and_93_tests_two():
    """4 workers + a master at 70 min against 2 + a master forecast at 95 or 93 min, 120 min SLA."""
    assert 4 * 70 + 70 == 350 and 2 * 95 + 95 == 285  # node-minutes, the master priced like a worker
    assert abs(1 - model.cost(two, 95 * MINUTE, prices) / model.cost(four, 70 * MINUTE, prices) - 0.186) < 1e-3
    assert abs(95 * math.exp(SHUFFLE_BOUND) - 121.86) < 0.01 and abs(93 * math.exp(SHUFFLE_BOUND) - 119.30) < 0.01
    verdict, workers, _, _, rows, _ = decide(basis(), [2, 4, 6], 120 * MINUTE, fixed({6: 60, 4: 70, 2: 95}))
    assert (verdict, workers) == ("keep", 4) and rows[-1]["reason"] == "guarded runtime over the SLA"
    verdict, workers, _, _, rows, _ = decide(basis(), [2, 4, 6], 120 * MINUTE, fixed({6: 60, 4: 70, 2: 93}))
    assert (verdict, workers) == ("test", 2) and rows[-1]["rank"] == 1 and rows[-1]["reason"] == ""


def test_two_workers_cheaper_but_forecast_to_miss_the_deadline():
    verdict, workers, _, _, rows, _ = decide(basis(), [2, 4], 120 * MINUTE, fixed({4: 70, 2: 125}, bound=0.0))
    assert (verdict, workers) == ("keep", 4) and rows[-1]["reason"] == "guarded runtime over the SLA"


def test_four_workers_justified_by_the_guarded_runtime():
    """From six: two workers' guarded runtime is over the SLA, four's is inside it, so four is the count to test."""
    verdict, workers, _, _, rows, _ = decide(
        basis(replace(four, workers=6), 60), [2, 4, 6], 120 * MINUTE, fixed({6: 60, 4: 80, 2: 100})
    )
    assert (verdict, workers) == ("test", 4)
    assert [(r["workers"], r["reason"], r["rank"]) for r in rows] == [
        (6, "current count", None),
        (4, "", 1),
        (2, "guarded runtime over the SLA", None),
    ]


def test_no_cheaper_count_is_pruned_before_it_is_priced():
    """Every allowed count gets a forecast and a trace row; the cheapest feasible smaller one wins. A larger count is
    priced as analysis and never tested (the worker-count analysis §7.7); before step 4 it had no row."""
    verdict, workers, _, _, rows, _ = decide(
        basis(replace(four, workers=6), 60), [2, 4, 6, 8], 120 * MINUTE, fixed({8: 50, 6: 60, 4: 70, 2: 80})
    )
    assert (verdict, workers) == ("test", 2) and [r["workers"] for r in rows] == [8, 6, 4, 2]
    assert [r["rank"] for r in rows] == [None, None, 2, 1] and rows[0]["reason"] == "no cheaper than the baseline"


def test_a_candidate_that_outgrows_task_memory_is_rejected():
    """AQE keeps about a partition per core: half the slots doubles each shuffle task, past 80% of its memory."""
    per_task = (four.executor_memory_gib * 2**30 - 300 * MB) * 0.6 / 2
    stage = replace(
        next(s for s in p.stages if s.shuffle_read_bytes),
        tasks_done=32,
        shuffle_read_bytes=2**30,
        peak_memory_max_bytes=0.5 * per_task,
        spill_disk_bytes=0.0,
        size_deciles=[1.0] * 11,
    )
    heavy = [
        replace(r, stages=[stage], extensions={"spark": {"coalesce": True, "parallelism_first": True}})
        for r in basis(replace(four, workers=8, shuffle_partition_bytes=64 * MB))
    ]
    verdict, workers, _, _, rows, _ = decide(heavy, [4, 8], 120 * MINUTE, fixed({8: 30, 4: 40}))
    assert (verdict, workers) == ("keep", 8) and rows[-1]["reason"] == "task memory"


def test_the_deadline_equal_to_the_guarded_runtime_passes_and_one_second_over_fails():
    upper = 95 * MINUTE * math.exp(SHUFFLE_BOUND)
    assert decide(basis(), [2, 4], upper, fixed({4: 70, 2: 95}))[:2] == ("test", 2)
    assert decide(basis(), [2, 4], upper - 1, fixed({4: 70, 2: 95}))[:2] == ("keep", 4)


def test_no_feasible_count_keeps_a_viable_current_one_and_refuses_otherwise():
    assert decide(basis(), [2, 4], 75 * MINUTE, fixed({4: 70, 2: 100}, bound=0.0))[:2] == ("keep", 4)
    assert decide(basis(), [2, 4], 60 * MINUTE, fixed({4: 70, 2: 100}))[:2] == ("no supported downsizing decision", 4)


def test_a_count_no_cheaper_than_the_baseline_is_rejected():
    """Two workers forecast at 3x the time cost more than four measured: not a saving."""
    rows = decide(basis(), [2, 4], 10**6, fixed({4: 70, 2: 210}, bound=0.0)).rows
    assert rows[-1]["reason"] == "no cheaper than the baseline"


def test_only_the_worker_count_changes():
    seen = []
    decide(basis(replace(four, workers=6)), [2, 4, 6], 120 * MINUTE, fixed({6: 60, 4: 70, 2: 80}, seen=seen))
    assert [c.workers for c in seen] == [6, 4, 2] and {replace(c, workers=6) for c in seen} == {
        replace(four, workers=6)
    }


def test_master_and_worker_billing():
    """(workers + 1 master) x (machine + 4 vCPUs x fee) x billed seconds, per second after the first minute."""
    node = 0.194236 + 4 * 0.01
    assert abs(model.cost(two, 3600, prices) - 3 * node) < 1e-12
    assert abs(model.cost(four, 90, prices) - 5 * node * 90 / 3600) < 1e-12
    assert model.cost(four, 30, prices) == model.cost(four, 60, prices)


def test_warm_up_is_counted_once():
    """Work at the new config is steady work plus warm-up per first task times the new first wave, nothing more."""
    # 8 first-wave tasks at 2 workers: 5 s each
    stage = replace(
        p.stages[2], tasks_done=96, task_time_s=[2.0, 3.0, 12.0, 240.0], input_bytes=96 * 64 * MB, first_wave_s=40.0
    )
    six = replace(four, workers=6)
    # the source predicts itself
    assert model.stage_time(stage, two, two, 0, model.same(0.77)) == model.stage_time(
        replace(stage, first_wave_s=0.0), two, two, 0, model.same(0.77)
    )
    assert abs(model.stage_time(stage, two, six, 0, model.same(0.77)) - (240 - 40 + 5 * 24) / 24) < 1e-9


def test_a_missing_price_is_inspect_only_and_no_sla_is_an_estimate_without_a_trial():
    """Supersedes 'insufficient evidence' for both (the worker-count analysis §9.4): a missing input is the only
    non-answer, and without a limit the cost curve and the cheapest count are given, with no trial."""
    unpriced = {**prices, "machines": {}}
    d = model.decide(
        basis(), [2, 4], 120 * MINUTE, unpriced, model.data("constants"), forecast=fixed({4: 70, 2: 93})[0]
    )
    assert (d.verdict, d.workers, d.rows, d.analysis) == (
        "inspect only",
        4,
        [],
        {},
    ) and "no price for n2-standard-4" in d.why
    d = decide(basis(), [2, 4], None, fixed({4: 70, 2: 93}))
    assert (d.verdict, d.workers, len(d.rows), d.analysis["optimum"]) == ("estimate only", 4, 2, 2)
    assert "no runtime limit (SLA): the cheapest allowed count is 2 workers" in d.why


def test_no_scores_are_needed_and_own_scores_change_nothing_yet():
    """Supersedes the gate that withheld a decision without the job's own 19 scores (the worker-count analysis §9.4):
    the grid margin decides from the first run. Own scores are reported, not used, until step 8 filters them by model
    version."""
    user = lambda sla, p50s, own=(): model.decide(
        basis(), [2, 4], sla, prices, model.data("constants"), list(own), forecast=fixed(p50s)[0]
    )
    assert user(120 * MINUTE, {4: 70, 2: 93})[:2] == ("test", 2)
    with_scores = user(120 * MINUTE, {4: 70, 2: 93}, [0.3] * 19)
    assert with_scores[:2] == ("test", 2) and with_scores.rows == user(120 * MINUTE, {4: 70, 2: 93}).rows
    assert "own 19 scores would give level C at +35.0%, unused" in with_scores.evidence
    assert user(10**6, {4: 70, 2: 210})[:2] == ("keep", 4)
    assert user(60 * MINUTE, {4: 70, 2: 93})[:2] == ("no supported downsizing decision", 4)


def test_input_order_never_changes_a_decision():
    runs = [
        r for r in grid() if r.job == "grid_shuffle" and r.config.workers == 6 and r.config.input_split_bytes == 64 * MB
    ]
    for estimator in ("two-number", "stage"):
        once = model.decide(runs, [2, 4, 6], 100.0, prices, model.data("constants"), (), instances, estimator=estimator)
        for seed in range(5):
            shuffled, allowed = (
                random.Random(seed).sample(runs, len(runs)),
                random.Random(seed).sample([2, 4, 6, 6, 2], 5),
            )
            assert (
                model.decide(
                    shuffled, allowed, 100.0, prices, model.data("constants"), (), instances, estimator=estimator
                )
                == once
            )


def test_the_published_replay_evaluate_and_decide_agree_on_every_grid_decision():
    """benchmarks/regret.py's 78 decisions (6 replayed limits and 72 frozen ones), its saved results, benchmark decision
    check's evaluate() and the library call: the same choice from the same inputs, with the stage estimator they were
    made with and the grid margin."""
    runs, constants, cases = grid(), model.data("constants"), json.loads(REPLAY.read_text())["cases"]
    assert len(cases) == 78
    for case in cases:
        mb, job = case["partition_mb"] * MB, case["job"]
        src = [
            r
            for r in runs
            if r.job == job
            and r.config.workers == case["source_workers"]
            and r.config.input_split_bytes == mb
            and r.completeness >= model.MIN_COMPLETENESS
        ]
        allowed = sorted({r.config.workers for r in runs if r.job == job and r.config.input_split_bytes == mb})
        d = model.decide(src, allowed, case["sla_s"], prices, constants, (), instances, estimator="stage")
        assert d.workers == case["outcome"]["original"]["workers"]
        assert (
            model.evaluate(runs, job, src[0].config, case["sla_s"], constants, prices, instances, estimator="stage")[
                "decision"
            ]
            == d
        )


def history(tmp_path, sla, scores=0):
    """A history with the shuffle job's 6-worker, 64 MB grid runs, a tula.toml allowing 2, 4 and 6 workers, and
    `scores` checked predictions with conditions held, each scored by a copy of a source run."""
    db, config = store.connect(tmp_path / "t.db"), tmp_path / "tula.toml"
    src = [
        r for r in grid() if r.job == "grid_shuffle" and r.config.workers == 6 and r.config.input_split_bytes == 64 * MB
    ]
    for r in src:
        store.add_run(db, r)
    for i in range(scores):
        store.add_prediction(
            db, r.job, "predict", r.config, [r.app_id], r.input_bytes, r.runtime_s, r.runtime_s, None, None, {}
        )
        store.add_run(
            db,
            replace(
                r,
                app_id=f"score{i}",
                runtime_s=r.runtime_s * (1 + i / 1000),
                started_at=f"2999-01-01T00:00:{i:02}+00:00",
            ),
        )
    config.write_text(f'db = "{tmp_path / "t.db"}"\nworkers = [2, 4, 6]\n\n[jobs.grid_shuffle]\nsla_s = {sla}\n')
    library = model.decide(
        model.basis(store.runs(db), "grid_shuffle"),
        [2, 4, 6],
        sla,
        prices,
        model.data("constants"),
        store.residuals(db, "grid_shuffle"),
        instances,
    )
    return db, CliRunner().invoke(app, ["recommend", "grid_shuffle", "--config", str(config)]).output, library


def test_the_cli_shows_and_stores_the_library_decision_from_the_first_runs(tmp_path):
    """Supersedes the CLI's 'insufficient evidence' without 19 own scores (the worker-count analysis §9.4): from the
    source runs alone it shows the library's decision, row by row, and stores the count to test with its point estimate
    as p50 and its guarded runtime as the upper value. Supersedes the check of the table's pre-step-6 layout: the
    report's rows are read back and compared with the library's (test_cli.agrees)."""
    db, out, d = history(tmp_path, 100)
    assert (d.verdict, d.workers) == ("test", 4)
    agrees(out, d)
    (stored,) = [r for r in store.predictions(db) if r[2] == "recommend"]
    row, src = next(r for r in d.rows if r["workers"] == 4), model.basis(store.runs(db), "grid_shuffle")
    # only the count changes
    assert msgspec.json.decode(stored[4], type=model.Config) == replace(src[0].config, workers=4)
    assert (stored[5], stored[6]) == (row["point"], row["guarded"])


def test_a_scored_trial_of_the_two_number_estimate_stays_out_of_the_stage_estimators_scores(tmp_path):
    """Stored predictions name their estimator, and the scores behind `tula predict`'s bound and the level C line are
    the stage estimator's alone, as before step 4."""
    db, _, _ = history(tmp_path, 100, scores=2)
    src = model.basis(store.runs(db), "grid_shuffle")
    assert [
        json.loads(x)["estimate"] for (x,) in db.execute("SELECT input_files FROM predictions WHERE kind = 'recommend'")
    ] == ["two-number"]
    store.add_run(
        db,
        replace(
            src[0], app_id="trial", config=replace(src[0].config, workers=4), started_at="2999-01-02T00:00:00+00:00"
        ),
    )
    assert [r[3] for r in store.predictions(db) if r[2] == "recommend"] == ["scored"]
    assert len(store.residuals(db, "grid_shuffle")) == 2


def test_the_cli_decides_the_same_with_19_own_scores(tmp_path):
    """Supersedes the CLI's qualified bound from 19 own scores: they are reported and not used until step 8 filters
    them by model version, so the decision is the one made without them."""
    db, out, d = history(tmp_path, 100, scores=19)
    runs = model.basis(store.runs(db), "grid_shuffle")
    none = model.decide(runs, [2, 4, 6], 100, prices, model.data("constants"), (), instances)
    assert (
        len(store.residuals(db, "grid_shuffle")) == 19 and "own 19 scores" in out and f"test 4 workers: {d.why}" in out
    )
    assert (d.verdict, d.workers, d.rows, d.analysis) == (none.verdict, none.workers, none.rows, none.analysis)


@pytest.mark.parametrize("sla, verdict", [(40, "no supported downsizing decision"), (70, "keep"), (85, "test")])
def test_the_cli_the_library_and_evaluate_decide_alike(tmp_path, sla, verdict):
    """Supersedes the check that 19 scores at the bundled bound made the CLI decide as evaluate() did: with the same
    forecast the CLI, the library and benchmark decision check's evaluate() make the same decision, with no scores at
    all."""
    db, out, d = history(tmp_path, sla)
    src = model.basis(store.runs(db), "grid_shuffle")
    gate2 = model.evaluate(
        grid(), "grid_shuffle", src[0].config, sla, model.data("constants"), prices, instances, estimator="two-number"
    )["decision"]
    assert gate2 == d and d.verdict == verdict
    assert f"{d.verdict}{f' {d.workers} workers' if d.verdict == 'test' else ''}: {d.why}" in out


def test_evaluate_passes_every_policy_to_decide_and_reads_target_runs_only_to_judge():
    """the replay analysis's replay through evaluate(): the basis, margin, cost guard and estimator reach decide()
    unchanged, and the grid's target runs, here slowed tenfold, change the judgement and never the decision."""
    runs, constants = grid(), model.data("constants")
    src = [
        r for r in runs if r.job == "grid_shuffle" and r.config.workers == 6 and r.config.input_split_bytes == 64 * MB
    ]
    slowed = [r if r.config == src[0].config else replace(r, runtime_s=r.runtime_s * 10) for r in runs]
    for billing in (model.Billing("window"), model.Billing(), model.Billing("lifecycle", overhead_s=275.0)):
        for policy in (
            {"estimator": "stage"},
            {"estimator": "two-number", "margin": 0.1},
            {"estimator": "two-number", "guard_cost": True},
        ):
            d = model.decide(src, [2, 4, 6], 100.0, prices, constants, (), instances, billing=billing, **policy)
            ev, other = (
                model.evaluate(
                    r,
                    "grid_shuffle",
                    src[0].config,
                    100.0,
                    constants,
                    prices,
                    instances,
                    billing=billing,
                    intervals=False,
                    **policy,
                )
                for r in (runs, slowed)
            )
            assert ev["decision"] == other["decision"] == d and ev["best"] != other["best"]
            paid = lambda c: np.median(
                [model.cost(c, r.runtime_s, prices, billing) for r in runs if r.job == "grid_shuffle" and r.config == c]
            )
            assert ev["regret"] == paid(ev["pick"]) / paid(ev["best"]) - 1


def test_accuracy_never_calls_a_guarded_runtime_a_p95(tmp_path):
    """Supersedes the 'upper/guarded' column: accuracy names a trial's guarded runtime as such, never a p95, and its
    coverage line says it is not a calibrated one."""
    _, out, d = history(tmp_path, 100)
    assert "  guarded runtime is not a calibrated p95" in out.splitlines()  # the evidence, one part per line
    result = CliRunner().invoke(app, ["accuracy", "--config", str(tmp_path / "tula.toml")])
    (line,) = [x for x in result.output.splitlines() if x.startswith("  open ")]
    guarded = next(r["guarded"] for r in d.rows if r["workers"] == d.workers)
    assert (
        result.exit_code == 0
        and f"guarded {guarded:.1f} s against the SLA 100.0 s" in line
        and "p95" not in line
        and "p50" not in line
    )
    assert "  guarded coverage    none yet" in result.output


@pytest.mark.parametrize("n, rank", [(10, None), (18, None), (19, 19), (20, 20), (39, 38)])
def test_calibration_rank(n, rank):
    """ceil(0.95 (n + 1)), counting from one: below 19 residuals there is no finite bound."""
    residuals = [i / 100 for i in reversed(range(1, n + 1))]  # the k-th smallest is k / 100
    assert model.conformal(residuals) == (rank and rank / 100)


def test_the_calibration_rank_matches_exact_arithmetic_and_covers_95_percent():
    """Independent of the implementation: the rank against ceil(19/20 (n + 1)) in exact fractions, and the bound's
    coverage of a next exchangeable draw, which split-conformal makes exactly k / (n + 1) for continuous scores."""
    for n in range(1, 501):
        k = math.ceil(Fraction(19, 20) * (n + 1))
        assert model.conformal([i / 10**4 for i in range(n, 0, -1)]) == (None if k > n else k / 10**4)
    rng = np.random.default_rng(0)
    for n in (19, 39, 99):
        x, k = rng.standard_normal((20000, n + 1)), math.ceil(Fraction(19, 20) * (n + 1))
        bound = np.array([model.conformal(list(row[:n])) for row in x[:200]])
        assert (bound == np.sort(x[:200, :n], axis=1)[:, k - 1]).all()
        covered = np.mean(x[:, n] <= np.sort(x[:, :n], axis=1)[:, k - 1])
        assert 0.95 <= k / (n + 1) <= 0.95 + 1 / (n + 1) and abs(covered - k / (n + 1)) < 4 * math.sqrt(
            0.05 * 0.95 / 20000
        )


def test_a_job_needs_19_held_scores_for_its_own_bound(tmp_path):
    db = store.connect(tmp_path / "tula.db")
    store.add_run(db, replace(p, config=two, app_id="basis"))
    for i in range(19):
        store.add_prediction(db, p.job, "predict", two, ["basis"], p.input_bytes, 1.0, 1.2, None, None, {})
        store.add_run(
            db,
            replace(
                p, config=two, app_id=f"run{i}", runtime_s=1.0 + i / 100, started_at=f"2999-01-01T00:00:{i:02}+00:00"
            ),
        )
        own = store.residuals(db, p.job)
        p50, p95 = model.estimate([p], p.config, model.data("constants"), own)
        expected = (
            math.exp(max(own))
            if len(own) >= 19
            else math.exp(model.data("constants")["p95_log_residual"][p.shape()["class"]])
        )
        assert abs(p95 / p50 - expected) < 1e-9


def test_duplicate_runs_are_one_observation(tmp_path):
    db = store.connect(tmp_path / "tula.db")
    store.add_run(db, replace(p, app_id="basis", config=four, started_at="2000-01-01T00:00:00+00:00"))
    store.add_prediction(db, p.job, "predict", two, ["basis"], p.input_bytes, 60.0, 80.0, 0.02, 0.03, {})
    run = replace(p, config=two, started_at="2999-01-01T00:00:00+00:00")
    assert store.add_run(db, run) and not store.add_run(db, run)
    assert len(store.runs(db)) == 2 and len(store.residuals(db, p.job)) == 1


def test_a_run_that_started_before_the_prediction_never_scores_it(tmp_path):
    """No future information: a late-imported earlier run is history, not the trial's outcome."""
    db = store.connect(tmp_path / "tula.db")
    store.add_prediction(db, p.job, "predict", two, ["x"], 1e9, 60.0, 80.0, 0.02, 0.03, {})
    store.add_run(db, replace(p, config=two, started_at="2000-01-01T00:00:00+00:00"))
    assert [r[3] for r in store.predictions(db)] == ["open"]


def test_a_failed_trial_is_not_erased_by_a_later_success(tmp_path):
    db = store.connect(tmp_path / "tula.db")
    pid = store.add_prediction(db, p.job, "recommend", two, ["x"], 1e9, 60.0, 80.0, 0.02, 0.03, {})
    store.add_run(
        db,
        replace(
            p,
            app_id="crashed",
            config=two,
            completeness=0.0,
            started_at="2999-01-01T00:00:00+00:00",
            problems=["no application-end event: the application crashed or the log was cut short"],
        ),
    )
    store.add_run(db, replace(p, app_id="retry", config=two, started_at="2999-01-02T00:00:00+00:00"))
    (row,) = [r for r in store.predictions(db) if r[0] == pid]
    assert row[3] == "failed" and row[8] is None  # the failure stays; the retry scores nothing
    assert db.execute("SELECT scored_app_id FROM predictions WHERE id = ?", (pid,)).fetchone()[0] == "crashed"


def test_a_failed_trial_holds_when_its_retry_is_ingested_first(tmp_path):
    """The trial is the first run to start after the prediction, whatever order the logs arrive in
    (docs/model.md#checking-a-prediction)."""
    db = store.connect(tmp_path / "tula.db")
    store.add_run(db, replace(p, app_id="basis", config=four, started_at="2000-01-01T00:00:00+00:00"))
    pid = store.add_prediction(db, p.job, "recommend", two, ["basis"], 1e9, 60.0, 80.0, 0.02, 0.03, {})
    store.add_run(db, replace(p, app_id="retry", config=two, started_at="2999-01-02T00:00:00+00:00"))
    assert [r[3] for r in store.predictions(db)] == ["scored"] and len(store.residuals(db, p.job)) == 1
    store.add_run(
        db,
        replace(
            p,
            app_id="crashed",
            config=two,
            completeness=0.0,
            started_at="2999-01-01T00:00:00+00:00",
            problems=["no application-end event"],
        ),
    )
    (row,) = store.predictions(db)
    assert row[3] == "failed" and row[8] is None and row[9] is None and store.residuals(db, p.job) == []
    assert db.execute("SELECT scored_app_id FROM predictions WHERE id = ?", (pid,)).fetchone()[0] == "crashed"


def test_the_earliest_run_scores_a_prediction_whatever_the_ingest_order(tmp_path):
    db = store.connect(tmp_path / "tula.db")
    store.add_prediction(db, p.job, "predict", two, ["x"], 1e9, 60.0, 80.0, 0.02, 0.03, {})
    first = replace(p, app_id="first", config=two, started_at="2999-01-01T00:00:00+00:00")
    later = replace(p, app_id="later", config=two, runtime_s=p.runtime_s * 2, started_at="2999-01-02T00:00:00+00:00")
    for run in (later, first, later):
        store.add_run(db, run)
    (row,) = store.predictions(db)
    assert row[3] == "scored" and row[8] == first.runtime_s


def test_a_trial_already_running_is_scored_after_its_prediction_is_superseded(tmp_path):
    """the prediction-matching analysis's open gap, closed: a newer prediction made while the trial runs doesn't take
    it, since a run checks the latest prediction made before it started."""
    db = store.connect(tmp_path / "tula.db")
    first = store.add_prediction(db, p.job, "recommend", two, ["x"], 1e9, 60.0, 80.0, 0.02, 0.03, {})
    db.execute("UPDATE predictions SET created_at = '2999-01-01T00:00:00+00:00' WHERE id = ?", (first,))
    second = store.add_prediction(db, p.job, "predict", two, ["x"], 1e9, 61.0, 81.0, 0.02, 0.03, {})
    db.execute("UPDATE predictions SET created_at = '2999-01-03T00:00:00+00:00' WHERE id = ?", (second,))
    # started in between
    store.add_run(db, replace(p, app_id="trial", config=two, started_at="2999-01-02T00:00:00+00:00"))
    assert {r[0]: r[3] for r in store.predictions(db)} == {first: "scored", second: "open"}


at = lambda minute: f"2999-01-01T00:{minute:02}:00+00:00"
# minute made, workers, SLA
MADE = {"a": (1, 2, 90), "b": (3, 2, 120), "c": (4, 2, 120), "d": (4, 4, 120), "e": (8, 2, 120), "f": (8, 2, 150)}
# app id, minute started, workers, complete
RAN = [
    ("r0", 1, 2, True),
    ("r1", 2, 2, True),
    ("r1b", 2, 2, True),
    ("r2", 5, 2, False),
    ("r3", 6, 2, True),
    ("r4", 7, 4, True),
    ("r5", 8, 2, True),
    ("r6", 9, 2, True),
]
CHECKED = {
    "a": ("scored", "r1"),
    "b": ("superseded", None),
    "c": ("failed", "r2"),
    "d": ("scored", "r4"),
    "e": ("superseded", None),
    "f": ("scored", "r6"),
}
UNSCORED = {
    "r0": "it started before prediction a was made",
    "r1b": "prediction a was checked by r1",
    "r3": "prediction c was checked by r2",
    "r5": "prediction c was checked by r2",
}


def timeline(schedule):
    """Make MADE's predictions and ingest RAN's runs in `schedule`'s order, each prediction stamped with its minute as
    a clock would. Returns each prediction's status and checking run, why each run checks none, and the forecasts."""
    db, ids = store.connect(":memory:"), {}
    for kind, name in schedule:
        if kind == "made":
            minute, workers, sla = MADE[name]
            ids[name] = store.add_prediction(
                db,
                p.job,
                "recommend",
                replace(four, workers=workers),
                ["x"],
                1e9,
                60.0 + minute,
                80.0,
                0.02,
                0.03,
                {"sla_s": sla},
            )
            db.execute("UPDATE predictions SET created_at = ? WHERE id = ?", (at(minute), ids[name]))
        else:
            app, minute, workers, complete = next(r for r in RAN if r[0] == name)
            store.add_run(
                db,
                replace(
                    p,
                    app_id=app,
                    config=replace(four, workers=workers),
                    started_at=at(minute),
                    completeness=1.0 if complete else 0.5,
                    problems=[] if complete else ["crashed"],
                ),
            )
    name = {v: k for k, v in ids.items()}
    checked = {name[i]: (s, by) for i, s, by in db.execute("SELECT id, status, scored_app_id FROM predictions")}
    why = {
        r.app_id: re.sub(r"\b[0-9a-f]{8}\b", lambda m: name[m[0]], w)
        for r in store.runs(db)
        if (w := store.unscored(db, r))
    }
    forecasts = {
        name[i]: tuple(rest)
        for i, *rest in db.execute(
            "SELECT id, created_at, config, input_files, runtime_p50_s, runtime_p95_s, cost, cost_current "
            "FROM predictions"
        )
    }
    return checked, why, forecasts


def test_each_run_checks_the_latest_prediction_made_before_it_started_whatever_the_ingest_order():
    """docs/model.md#checking-a-prediction on one job: a repeated recommendation before the trial (b), during it and
    before its log is ingested (a, r1), a tie on the start second (r1b), a crash and its retry (c, r2, r3), another
    count (d), newer predictions after a failure, made in the same second with different SLAs (e, f: the later stored is
    the trial's), runs that start exactly when a prediction is made (r0, r5), and duplicate imports.
    Logs ingested in any order after the predictions, or as they arrive between them, give the same scores, and no
    forecast changes."""
    made, ran = [("made", k) for k in sorted(MADE, key=lambda k: MADE[k][0])], [("ran", r[0]) for r in RAN]
    expected = timeline(made + ran)
    checked, why, forecasts = expected
    assert (
        checked == CHECKED and why.keys() == UNSCORED.keys() and all(why[r].startswith(w) for r, w in UNSCORED.items())
    )
    # as made, scored or not
    assert {k: (f[0], json.loads(f[2])["sla_s"], f[3:]) for k, f in forecasts.items()} == {
        k: (at(m), sla, (60.0 + m, 80.0, 0.02, 0.03)) for k, (m, _, sla) in MADE.items()
    }
    rng = random.Random(14)
    for i in range(60):
        runs = rng.sample(ran, len(ran)) if i else ran[::-1]
        if i % 2:  # as logs arrive: each run is ingested 1-4 minutes after it starts, between the predictions
            when = {r: next(x[1] for x in RAN if x[0] == r[1]) + rng.uniform(1, 4) for r in ran}
            when |= {m: MADE[m[1]][0] for m in made}
            runs = sorted(made + ran, key=lambda e: when[e])
        assert timeline((made if i % 2 == 0 else []) + runs + rng.sample(ran, 3)) == expected


def test_pending_predictions_are_matched_after_a_restart(tmp_path):
    """Nothing is held in memory: predictions made by one process are matched by the runs a later one ingests."""
    path = tmp_path / "tula.db"
    with store.connect(path) as db:
        ids = [
            store.add_prediction(db, p.job, "recommend", two, ["x"], 1e9, 60.0, 80.0, 0.02, 0.03, {}) for _ in range(2)
        ]
        for pid, minute in zip(ids, (1, 3)):
            db.execute("UPDATE predictions SET created_at = ? WHERE id = ?", (at(minute), pid))
    db.close()
    for app_id, minute in [("late", 4), ("trial", 2), ("late", 4)]:
        db = store.connect(path)
        store.add_run(db, replace(p, app_id=app_id, config=two, started_at=at(minute)))
        db.close()
    assert [(r[3], r[8]) for r in store.predictions(store.connect(path))] == [("scored", p.runtime_s)] * 2


def test_repeated_ingestion_scores_a_prediction_once(tmp_path):
    db = store.connect(tmp_path / "tula.db")
    store.add_prediction(db, p.job, "predict", two, ["x"], 1e9, 60.0, 80.0, 0.02, 0.03, {})
    first = replace(p, app_id="first", config=two, started_at="2999-01-01T00:00:00+00:00")
    later = replace(p, app_id="later", config=two, runtime_s=p.runtime_s * 2, started_at="2999-01-02T00:00:00+00:00")
    for run in (first, first, later, first):
        store.add_run(db, run)
    (row,) = store.predictions(db)
    assert row[3] == "scored" and row[8] == first.runtime_s


@pytest.mark.xfail(
    strict=True,
    reason="the cross-cluster comparison: measured +35%, but the 6- and 2-worker runs were on different "
    "clusters whose speeds differ by about 27%, so this records the gap without blaming the model",
)
def test_n2_grid_forecast_from_six_workers_to_two_is_within_25_percent():
    runs = msgspec.json.decode(GRID.read_bytes(), type=list[WorkloadProfile])
    six = [
        r for r in runs if r.job == "grid_shuffle" and r.config.workers == 6 and r.config.input_split_bytes == 64 * MB
    ]
    measured = [
        r.runtime_s
        for r in runs
        if r.job == "grid_shuffle" and r.config.workers == 2 and r.config.input_split_bytes == 64 * MB
    ]
    p50 = model.estimate(six, replace(six[0].config, workers=2), model.data("constants"), (), None, prices["machines"])[
        0
    ]
    assert abs(p50 / sorted(measured)[1] - 1) <= 0.25
