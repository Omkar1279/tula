"""The stage estimator: Spark's task-count rules, the slowest task, warm-up, machine types, the memory check, and the
empirical and conformal bounds."""

import math
from fractions import Fraction

import msgspec
import numpy as np
import pytest
from msgspec.structs import replace

from tula import model
from tula.schema import WorkloadProfile

from samples import MB, GRID, prices, p, four, two

scan, join = p.stages[2], next(s for s in p.stages if s.shuffle_read_bytes)
config = lambda cores, mb: replace(
    p.config, cores_per_executor=cores, input_split_bytes=mb * MB, shuffle_partition_bytes=mb * MB
)
c = replace(p.config, instance_type="n2-standard-4", workers=2)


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


def test_search_space_stays_within_the_quota():
    space = model.search_space(c, prices, [c.instance_type], 32, [32, 64, 128, 256])
    # Dataproc needs 2+; 7 + a master = 32 vCPUs
    assert {n.workers for n in space} == set(range(2, 8)) and len(space) == 6 * 4
    unbounded = model.search_space(c, prices, [c.instance_type], None, [64])  # no quota: up to 4x the 3-node cluster
    assert max(n.workers for n in unbounded) == 4 * 3 - 1
    assert all(n.instance_type == c.instance_type and n.cores_per_executor == c.cores_per_executor for n in space)


def test_memory_check_rejects_tasks_that_outgrow_executor_memory():
    join = next(s for s in p.stages if s.shuffle_read_bytes)
    small = replace(c, executor_memory_gib=1.0)  # 1 GiB executor, 4 cores: about 110 MB of execution memory per task
    # AQE honours the target
    heavy = replace(
        p,
        config=small,
        stages=[replace(join, peak_memory_max_bytes=50 * 2**20, spill_disk_bytes=0.0)],
        extensions={"spark": {"coalesce": True, "parallelism_first": False}},
    )
    assert model.fits_memory(heavy, small)  # same partitions: 50 MB fits
    bigger = replace(small, shuffle_partition_bytes=small.shuffle_partition_bytes * 8)
    assert not model.fits_memory(heavy, replace(bigger, shuffle_partition_bytes=heavy.stages[0].shuffle_read_bytes))
    spilled = replace(heavy, stages=[replace(heavy.stages[0], spill_disk_bytes=1e9)])
    assert not model.fits_memory(spilled, replace(small, shuffle_partition_bytes=heavy.stages[0].shuffle_read_bytes))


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
    # 400 MB isn't hot
    big = replace(c, executor_memory_gib=4.0, cores_per_executor=4, shuffle_partition_bytes=512 * 2**20)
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
