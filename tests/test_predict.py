"""Cost, the deferred search space, and the checked prediction: stored by predict and recommend, scored once by the
next matching run."""

from msgspec.structs import replace
from typer.testing import CliRunner

from tula import model, store
from tula.cli import app
from tula.schema import Settings
from test_spark import LOGS, profiles

prices = model.data("prices/gcp-us-central1")
p = profiles("spark35")["fixture_shuffle"]
c = replace(p.config, instance_type="n2-standard-4", workers=2)


def test_cost_counts_workers_master_and_platform_fee():
    hourly = 3 * (0.194236 + 4 * 0.01)  # 2 workers and a master, each n2-standard-4 plus the Dataproc fee per vCPU
    assert abs(model.cost(c, 3600, prices) - hourly) < 1e-9
    assert model.cost(c, 10, prices) == model.cost(c, 60, prices)  # the first minute is always billed
    assert model.cost(replace(c, instance_type="laptop"), 60, prices) is None


def test_search_space_stays_within_the_quota():
    space = model.search_space(c, prices, [c.instance_type], 32, [32, 64, 128, 256])
    assert {n.workers for n in space} == set(range(2, 8)) and len(
        space
    ) == 6 * 4  # Dataproc needs 2+; 7 + a master = 32 vCPUs
    unbounded = model.search_space(c, prices, [c.instance_type], None, [64])  # no quota: up to 4x the 3-node cluster
    assert max(n.workers for n in unbounded) == 4 * 3 - 1
    assert all(n.instance_type == c.instance_type and n.cores_per_executor == c.cores_per_executor for n in space)


def test_a_prediction_is_scored_once_by_the_next_matching_run(tmp_path):
    db = store.connect(tmp_path / "tula.db")
    run = replace(p, config=c, started_at="2999-01-01T00:00:00+00:00")  # starts after the prediction
    first = store.add_prediction(db, p.job, "predict", c, ["x"], 1e9, 60.0, 80.0, 0.02, 0.03, {})
    second = store.add_prediction(db, p.job, "predict", c, ["x"], 1e9, 50.0, 70.0, 0.02, 0.03, {})
    assert store.add_run(db, run, cost=0.025)
    rows = {r[0]: r for r in store.predictions(db)}
    assert rows[first][3] == "superseded" and rows[second][3] == "scored" and rows[second][8] == run.runtime_s
    assert not store.add_run(db, run)  # ingesting the same run again changes nothing


def test_predict_and_recommend_commands(tmp_path):
    """Supersedes 'predict stores a prediction': a what-if, deprecated, stores nothing; only a count to test is."""
    db, run = str(tmp_path / "tula.db"), CliRunner().invoke
    run(app, ["ingest", str(LOGS / "spark35"), "--db", db, "--instance-type", "n2-standard-4"])
    out = run(app, ["predict", "fixture_shuffle", "--workers", "3", "--db", db]).output
    assert "what-if:   3 workers" in out and "not stored" in out and "deprecated" in out
    out = run(app, ["recommend", "fixture_narrow", "--sla", "60", "--db", db]).output  # a 1-worker local run
    assert "keep: no allowed count is below the current one" in out and "level B: the range end" in out  # no gate
    assert (
        store.predictions(store.connect(db)) == []
        and "no trial predictions yet" in run(app, ["accuracy", "--db", db]).output
    )


def test_basis_prefers_fixed_executors():
    fixed = replace(p, app_id="fixed", started_at="2026-01-01T00:00:00+00:00", config=c)
    dynamic = replace(
        p,
        app_id="dynamic",
        started_at="2026-02-01T00:00:00+00:00",
        extensions={"spark": {**p.extensions["spark"], "dynamic_allocation": True}},
    )
    assert [r.app_id for r in model.basis([fixed, dynamic], p.job)] == ["fixed"]


def test_conditions_name_what_changed():
    assert model.conditions([p], p) == []
    # twice the input with the same shuffle also halves shuffle bytes per input byte
    assert model.conditions([p], replace(p, input_bytes=p.input_bytes * 2)) == ["input size", "shuffle per input byte"]
    assert model.conditions([p], replace(p, engine_version="4.0.0")) == ["Spark version"]
    dynamic = replace(p, extensions={"spark": {**p.extensions["spark"], "dynamic_allocation": True}})
    assert model.conditions([p], dynamic) == ["dynamic allocation"]


def test_memory_check_rejects_tasks_that_outgrow_executor_memory():
    join = next(s for s in p.stages if s.shuffle_read_bytes)
    small = replace(c, executor_memory_gib=1.0)  # 1 GiB executor, 4 cores: about 110 MB of execution memory per task
    heavy = replace(
        p,
        config=small,
        stages=[replace(join, peak_memory_max_bytes=50 * 2**20, spill_disk_bytes=0.0)],
        extensions={"spark": {"coalesce": True, "parallelism_first": False}},
    )  # AQE honours the target
    assert model.fits_memory(heavy, small)  # same partitions: 50 MB fits
    bigger = replace(small, shuffle_partition_bytes=small.shuffle_partition_bytes * 8)
    assert not model.fits_memory(heavy, replace(bigger, shuffle_partition_bytes=heavy.stages[0].shuffle_read_bytes))
    spilled = replace(heavy, stages=[replace(heavy.stages[0], spill_disk_bytes=1e9)])
    assert not model.fits_memory(spilled, replace(small, shuffle_partition_bytes=heavy.stages[0].shuffle_read_bytes))


def test_recommend_without_an_sla_is_an_estimate_without_a_trial(tmp_path):
    """Supersedes 'insufficient evidence' without an SLA (the worker-count analysis §9.4): the cheapest count, and no trial."""
    db, run = str(tmp_path / "tula.db"), CliRunner().invoke
    run(app, ["ingest", str(LOGS / "spark35"), "--db", db, "--instance-type", "n2-standard-4"])
    out = run(app, ["recommend", "fixture_narrow", "--db", db]).output
    assert "estimate only: no runtime limit (SLA)" in out and store.predictions(store.connect(db)) == []


def test_settings_file_sets_the_sla(tmp_path):
    assert Settings.load(tmp_path / "missing.toml") == Settings()
    config, db = tmp_path / "tula.toml", tmp_path / "t.db"
    config.write_text(f'db = "{db}"\nworkers = [2, 4]\n\n[jobs.fixture_narrow]\nsla_s = 60\n')
    run = CliRunner().invoke
    run(app, ["ingest", str(LOGS / "spark35"), "--config", str(config), "--instance-type", "n2-standard-4"])
    assert (
        "keep: no allowed count is below" in run(app, ["recommend", "fixture_narrow", "--config", str(config)]).output
    )
    config.write_text('dbb = "typo.db"\n')
    assert run(app, ["accuracy", "--config", str(config)]).exit_code != 0  # unknown keys are errors, not ignored
    config.write_text("partition_mb = [64]\n")  # the multi-config search's settings are gone, so they are errors too
    assert run(app, ["accuracy", "--config", str(config)]).exit_code != 0


def test_a_config_moves_to_another_machine_type():
    n2 = replace(
        c, executors_per_node=2, cores_per_executor=2, executor_memory_gib=5959 / 1024, overhead_gib=595.9 / 1024
    )
    big = model.move(n2, "n2-standard-8", prices["machines"])
    assert (big.executors_per_node, big.cores_per_executor) == (4, 2)  # twice the vCPUs, same cores per executor
    assert abs(big.executor_memory_gib - n2.executor_memory_gib) < 0.01  # twice the memory for twice the executors
    assert model.move(n2, n2.instance_type, prices["machines"]) is n2


def test_speed_factors_scale_predictions_and_unmeasured_types_are_labelled():
    constants, n2 = model.data("constants"), replace(p, config=c)
    fast = {"reference": "n2-standard-4", "machines": {"c3-standard-4": {"speed": 2.0, "gamma": constants["gamma"]}}}
    slow, quick = (
        model.estimate([n2], replace(c, instance_type=t), constants, (), fast, prices["machines"])[0]
        for t in ("n2-standard-4", "c3-standard-4")
    )
    assert quick < slow  # twice the per-core speed: every task's work halves; driver time doesn't
    assert model.factors(fast, "t2d-standard-4", constants) == (1.0, constants["gamma"], False)
    assert model.factors(fast, "n2-standard-4", constants)[2]  # the reference counts as measured


def test_a_full_bigger_node_is_no_slower_per_task():
    """Unmeasured types are equal per core at the same share of the node busy: 24 cores on 6 four-vCPU nodes or on 3
    eight-vCPU nodes predict the same runtime, though each eight-vCPU node runs twice the tasks at once."""
    constants, m = model.data("constants"), prices["machines"]
    four = replace(p, config=replace(c, workers=6, executors_per_node=2, cores_per_executor=2))
    eight = replace(model.move(four.config, "n2-standard-8", m), workers=3)
    p50 = lambda n: model.estimate([four], n, constants, (), None, m)[0]
    assert eight.executors_per_node * eight.cores_per_executor == 8
    assert abs(p50(eight) / p50(four.config) - 1) < 1e-9


def test_memory_check_is_cautious_without_task_memory_and_with_a_hot_partition():
    join, merge = (
        next(s for s in p.stages if s.shuffle_read_bytes),
        {"spark": {"coalesce": True, "parallelism_first": False}},
    )
    unknown = replace(
        p, config=c, stages=[replace(join, peak_memory_max_bytes=0.0, spill_disk_bytes=0.0)], extensions=merge
    )
    assert model.fits_memory(unknown, c)  # the measured config is always allowed
    assert not model.fits_memory(unknown, replace(c, executor_memory_gib=c.executor_memory_gib / 2))  # less per task
    assert not model.fits_memory(unknown, replace(c, shuffle_partition_bytes=join.shuffle_read_bytes))  # bigger tasks
    # A 1 GB hot key: smaller partitions shrink every task but that one, so its 300 MB must fit as it is.
    hot = replace(
        join,
        tasks_done=4,
        shuffle_read_bytes=1600 * 2**20,
        size_deciles=[0.1] * 10 + [2.5],
        peak_memory_max_bytes=300 * 2**20,
        spill_disk_bytes=0.0,
    )
    big = replace(
        c, executor_memory_gib=4.0, cores_per_executor=4, shuffle_partition_bytes=512 * 2**20
    )  # 400 MB isn't hot
    small = replace(big, executor_memory_gib=1.0, shuffle_partition_bytes=16 * 2**20)  # about 87 MB usable per task
    assert not model.fits_memory(replace(p, config=big, stages=[hot], extensions=merge), small)
    # A lone hot task that borrowed past its share from idle cores still fits the config it ran on.
    assert model.fits_memory(
        replace(p, config=big, stages=[replace(hot, peak_memory_max_bytes=2**30)], extensions=merge), big
    )
    assert model.fits_memory(
        replace(p, config=big, stages=[replace(hot, size_deciles=[1.0] * 11)], extensions=merge), small
    )


def test_a_runs_own_spark_settings_are_used():
    """spark.memory.fraction 0.8 instead of 0.6 gives a task a third more execution memory."""
    join = next(s for s in p.stages if s.shuffle_read_bytes)
    two = replace(c, executor_memory_gib=2.0)  # about 262 MB per task at 0.6; one GiB gives about 109 MB
    run = lambda fraction: replace(
        p,
        config=two,
        stages=[replace(join, peak_memory_max_bytes=100 * 2**20, spill_disk_bytes=0.0)],
        extensions={"spark": {"memory_fraction": fraction}},
    )
    one = replace(two, executor_memory_gib=1.0)
    assert not model.fits_memory(run(0.6), one) and model.fits_memory(run(0.8), one)
