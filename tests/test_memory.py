"""Task counts by Spark's rules, and whether bigger tasks fit in memory, on fewer workers with the same executors."""

import pytest
from msgspec.structs import replace

from samples import MB, p
from tula.memory import fits, tasks

scan, join = p.stages[2], next(s for s in p.stages if s.shuffle_read_bytes)
MERGE = {"coalesce": True, "parallelism_first": True}


def run(stage, workers=8, cores=4, mb=128, memory_gib=4.0, **settings):
    """The fixture run with one stage, on this cluster."""
    c = replace(
        p.config,
        workers=workers,
        executors_per_node=1,
        cores_per_executor=cores,
        input_split_bytes=mb * MB,
        shuffle_partition_bytes=mb * MB,
        executor_memory_gib=memory_gib,
    )
    return replace(p, config=c, stages=[stage], extensions={"spark": settings})


def test_scan_task_counts_follow_spark_file_splits():
    """A split is the bytes per slot, from the 4 MB a file costs to open up to maxPartitionBytes."""

    def count(tasks_done, mb, fewer, before=8):
        return tasks(s := replace(scan, tasks_done=tasks_done, input_bytes=mb * MB), run(s, before), fewer)

    assert count(80, 10 * 1024, 4) == 80  # the size limit set the count, so the slots don't change it
    assert count(32, 1024, 4) == 16 and count(32, 1024, 2) == 8  # the slots set it
    # 10 GB in 1,000 tasks on 1,000 cores is about 80 tasks on 8, not 1,000 x 4 MB / 128 MB
    assert count(1000, 10 * 1024, 2, before=250) == 80
    assert count(100, 10, 2, before=250) == 8  # each small file counts as 4 MB, so 400 MB on 8 slots
    assert count(5, 10, 8) == 5  # the same cluster


def test_shuffle_task_counts_follow_adaptive_merging():
    """By default a 700 MB shuffle gets a task per slot, and a small one stops at 1 MB partitions."""

    def count(mb, workers, **settings):
        return tasks(s := replace(join, tasks_done=100, shuffle_read_bytes=mb * MB), run(s, **settings), workers)

    assert count(700, 4, **MERGE) == 16 and count(700, 1, **MERGE) == 6 and count(10, 4, **MERGE) == 10
    assert count(700, 4, coalesce=False) == count(700, 4, parallelism_first=False) == 100


@pytest.mark.parametrize(
    "peak, workers, expected",
    [(0.41, 8, True), (0.39, 4, True), (0.41, 4, False)],  # half the slots doubles each task: over 80% of its memory
)
def test_a_task_that_outgrows_its_memory_does_not_fit(peak, workers, expected):
    per_task = (4 * 2**30 - 300 * MB) * 0.6 / 4
    stage = replace(join, tasks_done=32, shuffle_read_bytes=2**30, peak_memory_max_bytes=peak * per_task)
    assert fits(run(replace(stage, spill_disk_bytes=0.0, size_deciles=[1.0] * 11), **MERGE), workers) is expected


def test_a_stage_that_spilled_or_has_no_memory_record_gets_no_bigger_tasks():
    stage = replace(join, tasks_done=32, shuffle_read_bytes=2**30, peak_memory_max_bytes=1.0, spill_disk_bytes=0.0)
    assert fits(run(stage, **MERGE), 4)
    for risky in (replace(stage, spill_disk_bytes=1e9), replace(stage, peak_memory_max_bytes=0.0)):
        assert not fits(run(risky, **MERGE), 4) and fits(run(risky, **MERGE), 8)


def test_a_hot_partition_is_not_made_bigger_by_merging_the_others():
    """Its 1.2 GB is over the size Spark merges to, so it stays alone, on any number of workers."""
    hot = replace(
        join,
        tasks_done=32,
        shuffle_read_bytes=2**30 * 4,
        size_deciles=[0.5] * 10 + [10.0],
        peak_memory_max_bytes=400 * MB,
        spill_disk_bytes=0.0,
    )
    assert fits(run(hot, mb=512, **MERGE), 4)
    assert not fits(run(replace(hot, size_deciles=[1.0] * 11), mb=512, **MERGE), 4)


def test_a_runs_own_memory_fraction_is_used():
    stage = replace(join, tasks_done=32, shuffle_read_bytes=2**30, spill_disk_bytes=0.0, size_deciles=[1.0] * 11)
    stage = replace(stage, peak_memory_max_bytes=250 * MB)  # doubled: 500 MB, of 456 at 0.6 and 607 at 0.8
    assert not fits(run(stage, **MERGE, memory_fraction=0.6), 4) and fits(run(stage, **MERGE, memory_fraction=0.8), 4)


def test_partitions_of_no_size_do_not_stop_the_answer():
    assert tasks(scan, run(scan, mb=0), 2) > 0
    assert tasks(join, run(join, mb=0, min_partition_bytes=0), 2) > 0
