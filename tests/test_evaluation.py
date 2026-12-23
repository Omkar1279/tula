"""Judging estimates and decisions on saved runs: the replay backtest, the held-out validation check, and the benchmark
decision check, which makes the library's own decision (the replay analysis)."""

import json
from pathlib import Path

import numpy as np
from msgspec.structs import replace
from typer.testing import CliRunner

from tula.cli import app
from tula.cost import Billing, cost
from tula.decision import decide
from tula.evaluation import backtest, evaluate, gate1, held_out, naive_workers
from tula.runtime import MIN_COMPLETENESS
from tula.schema import data

from samples import LOGS, MB, prices, instances, profiles, grid, p

scan, join = p.stages[2], next(s for s in p.stages if s.shuffle_read_bytes)
config = lambda cores, mb: replace(
    p.config, cores_per_executor=cores, input_split_bytes=mb * MB, shuffle_partition_bytes=mb * MB
)
REPLAY = Path(__file__).parents[1] / "benchmarks/results/regret-n2.json"


def test_backtest_changes_and_cli(tmp_path):
    runs = [
        replace(q, config=config(c, 64), runtime_s=q.runtime_s * 4 / c)
        for q in profiles("spark35").values()
        for c in (2, 4)
    ]
    rows = backtest(runs)
    assert len(rows) == 6 and {r[1] for r in rows} == {"cores"} and all(r[4] > 0 for r in rows)

    db = tmp_path / "tula.db"
    CliRunner().invoke(app, ["ingest", str(LOGS / "spark35"), "--db", str(db), "--instance-type", "local"])
    out = CliRunner().invoke(app, ["accuracy", "--db", str(db)]).output  # the backtest is research, kept apart
    assert "\nreplay backtest\n" not in out and "--research adds the replay backtest" in out
    assert "MAPE" in CliRunner().invoke(app, ["accuracy", "--research", "--db", str(db)]).output


def test_gate2_evaluation_on_a_small_grid():
    """From six workers, with two and three beside it and two repeats each. Runtime falls as 1/workers, so the master's
    share of cost makes more workers cheaper per run; the fixture's stages are tiny, so the model can't see that and
    tests two: regret, through decide() like every other decision."""
    prices = data("prices/gcp-us-central1")
    runs = [
        replace(
            p,
            app_id=f"{w}-{r}",
            runtime_s=1200 / w * (1 + r / 50),  # over a minute: no billing minimum
            config=replace(p.config, instance_type="n2-standard-4", workers=w),
        )
        for w in (6, 3, 2)
        for r in range(2)
    ]
    result = evaluate(runs, p.job, runs[0].config, sla=2000, constants=data("constants"), prices=prices)
    assert result["decision"].verdict == "test" and result["pick"].workers == 2
    assert result["best"].workers == 6 and result["regret"] > 0.2
    assert result["repeats"] == 2 and result["sla_misses"] == 0
    late = evaluate(runs, p.job, runs[0].config, sla=1, constants=data("constants"), prices=prices)
    assert late["decision"].verdict == "no supported downsizing decision" and late["best"] is None
    assert naive_workers(10e12, 2) == 497  # 10^13 bytes / 128 MiB = 74,506 partitions, 150 per node
    assert naive_workers(1e9, 2) == 2  # under one node's partitions: the platform minimum
    assert "too few" in gate1([0.1] * 5, [True] * 5) and "pass" in gate1([0.1] * 30, [True] * 30)


def test_backtest_applies_machine_factors_across_types():
    """Runs on two machine types: a type twice as fast per core makes the other's run predict it faster, and back."""
    machines = data("prices/gcp-us-central1")["machines"]
    a = replace(p, app_id="a", config=replace(p.config, instance_type="n2-standard-4", workers=2))
    b = replace(p, app_id="b", config=replace(a.config, instance_type="c3-standard-4"))
    fast = {"reference": "n2-standard-4", "machines": {"c3-standard-4": {"speed": 2.0, "gamma": 0.5}}}
    plain = {r[2].app_id: r[4] for r in backtest([a, b], {"reference": "", "machines": {}}, machines)}
    scaled = {r[2].app_id: r[4] for r in backtest([a, b], fast, machines)}
    assert scaled["a"] < plain["a"] and scaled["b"] > plain["b"]


def test_held_out_gate_uses_only_predictions_across_configs():
    """Two runs at config A and one at B: the latest A run is predicted from B only (its repeat measures noise), B
    from both A runs, and no held-out run is the source of a calibration pair."""
    cls = p.shape()["class"]
    a1, a2 = (
        replace(p, app_id=f"a{i}", started_at=f"2026-01-0{i}T00:00:00+00:00", runtime_s=p.runtime_s * (1 + i / 10))
        for i in (1, 2)
    )
    b1 = replace(p, app_id="b1", started_at="2026-01-03T00:00:00+00:00", config=replace(p.config, workers=2))
    errors, covered = held_out([a1, a2, b1], data("constants"))[cls]
    assert len(errors) == 3 == len(covered)


def test_the_published_replay_evaluate_and_decide_agree_on_every_grid_decision():
    """benchmarks/regret.py's 78 decisions (6 replayed limits and 72 frozen ones), its saved results, benchmark decision
    check's evaluate() and the library call: the same choice from the same inputs, with the stage estimator they were
    made with and the grid margin."""
    runs, constants, cases = grid(), data("constants"), json.loads(REPLAY.read_text())["cases"]
    assert len(cases) == 78
    for case in cases:
        mb, job = case["partition_mb"] * MB, case["job"]
        src = [
            r
            for r in runs
            if r.job == job
            and r.config.workers == case["source_workers"]
            and r.config.input_split_bytes == mb
            and r.completeness >= MIN_COMPLETENESS
        ]
        allowed = sorted({r.config.workers for r in runs if r.job == job and r.config.input_split_bytes == mb})
        d = decide(src, allowed, case["sla_s"], prices, constants, (), instances, estimator="stage")
        assert d.workers == case["outcome"]["original"]["workers"]
        assert (
            evaluate(runs, job, src[0].config, case["sla_s"], constants, prices, instances, estimator="stage")[
                "decision"
            ]
            == d
        )


def test_evaluate_passes_every_policy_to_decide_and_reads_target_runs_only_to_judge():
    """the replay analysis's replay through evaluate(): the basis, margin, cost guard and estimator reach decide()
    unchanged, and the grid's target runs, here slowed tenfold, change the judgement and never the decision."""
    runs, constants = grid(), data("constants")
    src = [
        r for r in runs if r.job == "grid_shuffle" and r.config.workers == 6 and r.config.input_split_bytes == 64 * MB
    ]
    slowed = [r if r.config == src[0].config else replace(r, runtime_s=r.runtime_s * 10) for r in runs]
    for billing in (Billing("window"), Billing(), Billing("lifecycle", overhead_s=275.0)):
        for policy in (
            {"estimator": "stage"},
            {"estimator": "two-number", "margin": 0.1},
            {"estimator": "two-number", "guard_cost": True},
        ):
            d = decide(src, [2, 4, 6], 100.0, prices, constants, (), instances, billing=billing, **policy)
            ev, other = (
                evaluate(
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
                [cost(c, r.runtime_s, prices, billing) for r in runs if r.job == "grid_shuffle" and r.config == c]
            )
            assert ev["regret"] == paid(ev["pick"]) / paid(ev["best"]) - 1
