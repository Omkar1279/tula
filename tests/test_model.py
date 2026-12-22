"""Runtime model tests: Spark's task-count rules, the slowest task, and the replay backtest."""

from msgspec.structs import replace
from typer.testing import CliRunner

from tula import model
from tula.cli import app
from test_spark import LOGS, profiles

MB = 2**20
p = profiles("spark35")["fixture_shuffle"]
scan, join = p.stages[2], next(s for s in p.stages if s.shuffle_read_bytes)
config = lambda cores, mb: replace(
    p.config, cores_per_executor=cores, input_split_bytes=mb * MB, shuffle_partition_bytes=mb * MB
)


def test_a_run_predicts_itself_exactly():
    assert model.predict(p, p.config, 0.05, model.same(0.55)) == p.runtime_s


def test_scan_task_counts_follow_spark_file_splits():
    """Seen in the local grid smoke run: 777 MB of Parquet gave 48 tasks at 16 MB and 6 tasks at 128 MB."""
    facts = replace(scan, tasks_done=48)
    assert model.tasks(facts, config(1, 16), config(4, 128)) == 6
    assert model.tasks(replace(scan, tasks_done=6), config(4, 128), config(1, 16)) == 48
    assert model.tasks(replace(scan, tasks_done=4, input_bytes=MB), config(4, 16), config(1, 16)) == 1  # tiny table
    assert (
        model.tasks(replace(scan, tasks_done=4, input_bytes=MB), config(4, 16), config(1, 16), open_cost_bytes=8 * MB)
        == 2
    )
    # 10 GB read as 1,000 tasks on 1,000 cores: at 128 MB on 10 cores it is about 80 tasks, not 1,000 x 4 MB / 128 MB
    wide, few = replace(config(4, 128), workers=250), replace(config(4, 128), workers=1, cores_per_executor=10)
    assert model.tasks(replace(scan, tasks_done=1000, input_bytes=10 * 2**30), wide, few) == 80


def test_shuffle_task_counts_follow_aqe_merging():
    stage, honour = replace(join, shuffle_read_bytes=700 * MB), {"parallelism_first": False}
    assert model.tasks(stage, config(4, 128), config(4, 16), **honour) == 44
    assert model.tasks(stage, config(4, 128), config(4, 1), **honour) == 200  # capped by spark.sql.shuffle.partitions
    assert model.tasks(stage, config(4, 128), config(4, 16), coalesce=False) == stage.tasks_done


def test_spark_default_coalescing_keeps_a_partition_per_core():
    """With parallelismFirst (the default) a 700 MB shuffle on 32 cores gets 32 tasks, not 700 / 128; a small one
    on many cores still stops at 1 MB partitions."""
    big = replace(config(4, 128), workers=8)
    assert model.tasks(replace(join, shuffle_read_bytes=700 * MB), config(4, 16), big) == 32
    assert model.tasks(replace(join, shuffle_read_bytes=700 * MB), config(4, 16), replace(big, workers=1)) == 6
    assert model.tasks(replace(join, shuffle_read_bytes=10 * MB), config(4, 16), big) == 10


def test_a_hot_partition_keeps_its_slowest_task():
    """A 1 GB key can't be split by a smaller AQE target, so the stage can't finish before that task."""
    hot = replace(
        join,
        tasks_done=4,
        shuffle_read_bytes=1600 * MB,
        size_deciles=[0.1] * 10 + [2.5],
        cpu_s=40.0,
        task_time_s=[8.0, 20.0, 25.0, 40.0],
    )
    assert model.stage_time(hot, config(4, 128), config(4, 16), 0, model.same(0.55)) == 25.0
    cool = replace(hot, shuffle_read_bytes=400 * MB, size_deciles=[1.0] * 11)  # 100 MB partitions: AQE splits them
    assert model.stage_time(cool, config(4, 128), config(4, 16), 0, model.same(0.55)) < 25.0


def test_tasks_slow_down_when_more_share_a_node():
    """Four cores finish the stage faster than one, but less than four times faster when gamma > 0."""
    stage = replace(scan, tasks_done=64, task_time_s=[1.0, 1.2, 1.5, 64.0], size_deciles=[1.0] * 11)
    one, four = (model.stage_time(stage, config(1, 64), config(c, 64), 0, model.same(0.55)) for c in (1, 4))
    assert (
        four < one
        and four > one / 4
        and model.stage_time(stage, config(1, 64), config(4, 64), 0, model.same(0)) == one / 4
    )


def test_backtest_changes_and_cli(tmp_path):
    runs = [
        replace(q, config=config(c, 64), runtime_s=q.runtime_s * 4 / c)
        for q in profiles("spark35").values()
        for c in (2, 4)
    ]
    rows = model.backtest(runs)
    assert len(rows) == 6 and {r[1] for r in rows} == {"cores"} and all(r[4] > 0 for r in rows)

    db = tmp_path / "tula.db"
    CliRunner().invoke(app, ["ingest", str(LOGS / "spark35"), "--db", str(db), "--instance-type", "local"])
    out = CliRunner().invoke(app, ["accuracy", "--db", str(db)]).output  # the backtest is research, kept apart
    assert "\nreplay backtest\n" not in out and "--research adds the replay backtest" in out
    assert "MAPE" in CliRunner().invoke(app, ["accuracy", "--research", "--db", str(db)]).output


def test_fit_instances_finds_speed_and_gamma():
    """Hardware-job runs: a machine twice as fast per core, and tasks 2^0.5 slower with 4 at once than with 1."""

    def run(machine, cores, scale):
        stages = [replace(s, tasks_done=64, task_time_s=[1.0, 1.0, 1.0, 64.0 * scale]) for s in p.stages[:3]]
        return replace(
            p,
            job="hardware",
            stages=stages,
            config=replace(p.config, instance_type=machine, executors_per_node=1, cores_per_executor=cores),
        )

    runs = [run("n2", 4, 1.0), run("n2", 1, 0.5**1), run("c3", 4, 0.5)]
    factors = model.fit_instances(runs, "n2")
    assert factors["c3"] == {"speed": 2.0} and factors["n2"]["speed"] == 1.0 and factors["n2"]["gamma"] == 0.5


def test_gate2_evaluation_on_a_small_grid():
    """From six workers, with two and three beside it and two repeats each. Runtime falls as 1/workers, so the master's
    share of cost makes more workers cheaper per run; the fixture's stages are tiny, so the model can't see that and
    tests two: regret, through decide() like every other decision."""
    prices = model.data("prices/gcp-us-central1")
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
    result = model.evaluate(runs, p.job, runs[0].config, sla=2000, constants=model.data("constants"), prices=prices)
    assert result["decision"].verdict == "test" and result["pick"].workers == 2
    assert result["best"].workers == 6 and result["regret"] > 0.2
    assert result["repeats"] == 2 and result["sla_misses"] == 0
    late = model.evaluate(runs, p.job, runs[0].config, sla=1, constants=model.data("constants"), prices=prices)
    assert late["decision"].verdict == "no supported downsizing decision" and late["best"] is None
    assert model.naive_workers(10e12, 2) == 497  # 10^13 bytes / 128 MiB = 74,506 partitions, 150 per node
    assert model.naive_workers(1e9, 2) == 2  # under one node's partitions: the platform minimum
    assert "too few" in model.gate1([0.1] * 5, [True] * 5) and "pass" in model.gate1([0.1] * 30, [True] * 30)


def test_backtest_applies_machine_factors_across_types():
    """Runs on two machine types: a type twice as fast per core makes the other's run predict it faster, and back."""
    machines = model.data("prices/gcp-us-central1")["machines"]
    a = replace(p, app_id="a", config=replace(p.config, instance_type="n2-standard-4", workers=2))
    b = replace(p, app_id="b", config=replace(a.config, instance_type="c3-standard-4"))
    fast = {"reference": "n2-standard-4", "machines": {"c3-standard-4": {"speed": 2.0, "gamma": 0.5}}}
    plain = {r[2].app_id: r[4] for r in model.backtest([a, b], {"reference": "", "machines": {}}, machines)}
    scaled = {r[2].app_id: r[4] for r in model.backtest([a, b], fast, machines)}
    assert scaled["a"] < plain["a"] and scaled["b"] > plain["b"]


def test_more_executors_pay_more_warm_up():
    """A stage whose first wave carried 40 task-seconds of warm-up: tripling workers can't shrink that part, so the
    prediction falls less than with no warm-up, and a stage without it predicts as before."""
    big = replace(scan, tasks_done=96, task_time_s=[2.0, 3.0, 12.0, 240.0], input_bytes=96 * 64 * MB)
    one = replace(p.config, workers=2, executors_per_node=2, cores_per_executor=2)
    three = replace(one, workers=6)
    cold, warm = replace(big, first_wave_s=0.0), replace(big, first_wave_s=40.0)
    t = lambda s, c: model.stage_time(s, one, c, 0, model.same(0.7))
    assert t(warm, one) == t(cold, one)  # the source config predicts itself either way
    assert t(warm, three) > t(cold, three)  # 12 executors pay the warm-up 3x as often as 4 did


def test_a_hot_partition_runs_at_the_new_machine_speed():
    """The lone hot task doesn't slow with the others, but it does run on the new machine's cores."""
    hot = replace(
        join,
        tasks_done=4,
        shuffle_read_bytes=1600 * MB,
        size_deciles=[0.1] * 10 + [2.5],
        cpu_s=40.0,
        task_time_s=[8.0, 20.0, 25.0, 40.0],
        first_wave_s=0.0,
    )
    twice_as_fast = model.Move(0.7, 0.7, speed=0.5, vcpu_old=4, vcpu_new=4)
    assert model.stage_time(hot, config(4, 128), config(4, 16), 0, twice_as_fast) == 12.5


def test_each_machine_type_keeps_its_own_gamma():
    """Half of an 8-vCPU node busy at gamma 0.8, moved to a full 4-vCPU node at gamma 0.5: work scales by
    1 ** 0.5 / 0.5 ** 0.8, not by (1 / 0.5) ** 0.5."""
    cool = replace(scan, tasks_done=8, task_time_s=[10.0, 10.0, 10.0, 80.0], first_wave_s=0.0)
    c4 = config(4, 64)
    t = model.stage_time(cool, c4, c4, 0, model.Move(0.8, 0.5, 1.0, vcpu_old=8, vcpu_new=4))
    assert abs(t - 80 * 0.5**-0.8 / 4) < 1e-9


def test_held_out_gate_uses_only_predictions_across_configs():
    """Two runs at config A and one at B: the latest A run is predicted from B only (its repeat measures noise), B
    from both A runs, and no held-out run is the source of a calibration pair."""
    cls = p.shape()["class"]
    a1, a2 = (
        replace(p, app_id=f"a{i}", started_at=f"2026-01-0{i}T00:00:00+00:00", runtime_s=p.runtime_s * (1 + i / 10))
        for i in (1, 2)
    )
    b1 = replace(p, app_id="b1", started_at="2026-01-03T00:00:00+00:00", config=replace(p.config, workers=2))
    errors, covered = model.held_out([a1, a2, b1], model.data("constants"))[cls]
    assert len(errors) == 3 == len(covered)
