"""Which runs count, the two-number forecast (docs/model.md#runtime), the next step, and what changed between runs."""

from collections import defaultdict
from itertools import pairwise, product

import numpy as np
import pytest
from msgspec.structs import replace

from samples import example, p, published, runs
from tula.runtime import basis, changes, forecast, next_step, two_number

COUNTS = range(1, 65)


def spark(run, **settings):
    return replace(run, extensions={"spark": {**run.extensions["spark"], **settings}})


def test_a_basis_never_mixes_dynamic_allocation_on_and_off():
    """The latest run decides which, since the trial is run the same way. At one config, only the setting differs."""
    off, on, again = (
        replace(run, app_id=name, started_at=f"2026-0{month}-01T00:00:00+00:00")
        for month, name, run in (
            (1, "off", p),
            (2, "on", spark(p, dynamic_allocation=True)),
            (3, "again", spark(p, dynamic_allocation=True)),
        )
    )
    assert basis([again, off, on]) == [on, again] and basis([off]) == [off]


def test_a_basis_is_the_usable_runs_at_the_latest_ones_configuration():
    def day(n, **changed):
        return replace(p, app_id=str(n), started_at=f"2026-01-0{n}T00:00:00+00:00", **changed)

    old, first, second = day(1, config=replace(p.config, workers=9)), day(2), day(3)
    broken, uneven = day(4, completeness=0.5), replace(spark(p, uneven=3), started_at="2026-01-05T00:00:00+00:00")
    assert basis([old, second, first, broken, uneven]) == [first, second] and basis([broken, uneven]) == []
    assert basis([day(6, completeness=0.99)]) and not basis([day(6, completeness=0.989)])


def test_a_basis_is_of_runs_with_about_as_much_input():
    """Data grows. Runs on half of today's would make the job look faster than it is, and its trial dearer."""

    def run(n, size):
        return replace(p, app_id=str(n), started_at=f"2026-01-0{n}T00:00:00+00:00", input_bytes=size)

    assert basis([run(1, 50.0), run(2, 81.0), run(3, 126.0), run(4, 0.0), run(5, 100.0)]) == [
        run(2, 81.0),
        run(4, 0.0),
        run(5, 100.0),
    ]


def test_the_next_step_down():
    assert [next_step(n, [], 2) for n in (2, 3, 6, 9, 10, 16, 50)] == [None, 2, 5, 8, 8, 13, 40]
    assert next_step(2, [], 1) == 1 and next_step(1, [], 1) is None
    assert next_step(6, [2, 4, 6], 2) == 4 and next_step(2, [2, 4, 6], 2) is None and next_step(3, [1], 2) is None
    assert next_step(6, [6, 12], 1) is None


def test_changes_names_what_else_changed():
    smaller = p.with_config(workers=p.config.workers + 1)
    assert changes([p], p) == changes([p], smaller) == [] == changes([p], replace(p, input_bytes=p.input_bytes * 1.05))

    def layout(**changed):
        return p.with_config(**changed)

    for run, name in [
        (replace(p, engine_version="4.0.0"), "Spark version"),
        (spark(p, dynamic_allocation=True), "dynamic allocation"),
        (spark(p, gpu=True), "GPUs"),
        (spark(p, task_cpus=2), "CPUs per task"),
        (spark(p, uneven=3), "executors per worker"),
        (layout(executors_per_node=2), "executors per worker"),
        (layout(cores_per_executor=8), "cores per executor"),
        (layout(executor_memory_gib=16.0), "executor memory"),
        (layout(overhead_gib=p.config.overhead_gib + 1), "executor memory"),
        (layout(shuffle_partition_bytes=1), "partition size settings"),
    ]:
        assert changes([p], run) == [name]
    # half the shuffle for each byte read: another query, or another kind of data
    assert "shuffle per input byte" in changes([p], replace(p, input_bytes=p.input_bytes * 2))


def test_shuffle_may_change_by_a_quarter():
    """Of what it was, or of 0.1 bytes per input byte when it was less, since a small share varies more."""

    def wrote(share):
        return replace(
            p, input_bytes=100.0, stages=[replace(p.stages[0], shuffle_read_bytes=0.0, shuffle_write_bytes=100 * share)]
        )

    for before, same, other in [(1.0, 1.25, 1.26), (1.0, 0.75, 0.74), (0.05, 0.07, 0.08), (0.9996, 1.2504, 1.2506)]:
        assert changes([wrote(before)], wrote(same)) == []
        assert changes([wrote(before)], wrote(other)) == ["shuffle per input byte"]


def test_a_machine_type_counts_as_changed_only_when_both_are_named():
    def typed(name):
        return p.with_config(instance_type=name)

    assert changes([typed("m5.xlarge")], typed("c5.xlarge")) == ["machine type"]
    assert changes([typed("m5.xlarge")], p) == changes([p], typed("m5.xlarge")) == []


def test_memory_written_in_mib_is_the_same_memory():
    c = replace(p.config, executor_memory_gib=5.8193359375)
    near = replace(p, config=replace(c, executor_memory_gib=5959 / 1024))
    assert changes([replace(p, config=c)], near) == []
    assert changes([p], p.with_config(executor_memory_gib=p.config.executor_memory_gib + 2 / 1024)) == [
        "executor memory"
    ]


def test_a_run_that_did_not_finish_is_compared_on_its_settings_alone():
    """It may have started only some executors and never reached the shuffle."""
    crashed = replace(p, completeness=0.0, stages=[], input_bytes=0.0, config=replace(p.config, executors_per_node=9))
    assert changes([p], crashed) == []
    assert changes([p], replace(crashed, engine_version="4.0.0")) == ["Spark version"]


def numbers(p):
    """(s, N0, W, F, B, B') computed here, apart from the library: slots per worker, workers, task-seconds less
    warm-up, warm-up, and the fixed time under each reading of the warm-up.
    """
    s, n0 = p.config.executors_per_node * p.config.cores_per_executor, p.config.workers
    done = [x for x in p.stages if x.tasks_done]
    work, warm_up = sum(x.task_time_s[3] - x.first_wave_s for x in done), sum(x.first_wave_s for x in done)
    return s, n0, work, warm_up, p.runtime_s - work / (s * n0), p.runtime_s - (work + warm_up) / (s * n0)


def test_the_source_count_reproduces_the_source_runtime_exactly():
    assert len(runs) == 81
    for run in runs:
        assert two_number(run, run.config.workers) == (run.runtime_s,) * 3


def test_it_is_fixed_time_plus_work_over_slots():
    """T(N) = B + W/(sN) for the point and B' + (W + F)/(sN) for the other end, to within rounding."""
    for run in runs:
        s, n0, work, warm_up, fixed, fixed_low = numbers(run)
        for n in COUNTS:
            r, warm = two_number(run, n), fixed_low + (work + warm_up) / (s * n)
            assert r.point == pytest.approx(fixed + work / (s * n), rel=1e-12)
            assert (r.high if n < n0 else r.low) == pytest.approx(warm, rel=1e-12)
            assert r.low <= r.point <= r.high and r.point == (r.low if n < n0 else r.high)


def test_worked_example():
    """The demo's baseline: 352 task-seconds of work, 168 of warm-up and 30.5 s of fixed time."""
    s, n0, work, warm_up, fixed, _ = numbers(example)
    assert (s, n0, round(work), round(warm_up), round(fixed, 1)) == (4, 6, 352, 168, 30.5)
    for n, point, high in [(2, 74.5, 88.6), (4, 52.5, 56.0), (5, 48.1, 49.5)]:
        r = two_number(example, n)
        assert (round(r.point, 1), round(r.high, 1)) == (point, high)


def test_a_run_on_one_slot_is_forecast_too():
    one = replace(example.with_config(workers=1, cores_per_executor=1), runtime_s=1000.0)
    assert two_number(one, 1).point == 1000 > two_number(one, 2).point


def test_no_warm_up_gives_no_range():
    cold = replace(example, stages=[replace(x, first_wave_s=0.0) for x in example.stages])
    assert all(len(set(two_number(cold, n))) == 1 for n in COUNTS)


def test_more_workers_never_take_longer_and_never_beat_the_fixed_time():
    for run in runs:
        *_, fixed, fixed_low = numbers(run)
        ranges = [two_number(run, n) for n in COUNTS]
        assert all(x >= y for a, b in pairwise(ranges) for x, y in zip(a, b))
        assert all(r.point >= fixed and r.low >= fixed_low for r in ranges)


def test_a_forecast_is_the_median_over_the_runs():
    slower = replace(example, runtime_s=example.runtime_s + 10)
    assert forecast([example], 4) == two_number(example, 4)
    assert forecast([example, slower], 4).point == pytest.approx(two_number(example, 4).point + 5)


def test_runs_outside_the_model_are_refused():
    for n in (0, -2):
        with pytest.raises(ValueError, match="at least one"):
            two_number(example, n)
    with pytest.raises(ValueError, match="50% complete"):
        two_number(replace(example, completeness=0.5), 2)
    with pytest.raises(ValueError, match="no task slots"):
        two_number(example.with_config(executors_per_node=0), 2)
    with pytest.raises(ValueError, match="uneven: 7 on 6 workers"):
        two_number(spark(example, uneven=7), 2)
    s, n0, work, warm_up, *_ = numbers(example)
    squeezed = replace(example, runtime_s=(work + warm_up / 2) / (s * n0))  # its slots can't hold its tasks
    with pytest.raises(ValueError, match="can't run"):
        two_number(squeezed, 2)


def test_one_worker_fewer_is_forecast_within_six_percent_under_dynamic_allocation():
    """36 Dataproc runs with allocation on: four jobs on 4, 3 and 2 workers of two clusters, each resized. Only the cap
    on executors followed the worker count. Repeats of one job, step and cluster are averaged first.
    """
    found, errors = defaultdict(list), defaultdict(list)
    for run in published("dataproc-allocation-n2"):
        found[run.app_id.split("_")[1], run.job, run.config.workers].append(run)
    for (cluster, job, workers), sources in found.items():
        for run, trial in product(sources, found.get((cluster, job, workers - 1), [])):
            assert changes([run], trial) == []
            errors[cluster, job, workers].append(
                [abs(t / trial.runtime_s - 1) for t in (two_number(run, workers - 1).point, run.runtime_s)]
            )
    ours, unchanged = np.mean([np.mean(pairs, axis=0) for pairs in errors.values()], axis=0)
    assert (sum(map(len, found.values())), len(errors)) == (36, 16) and ours < 0.06 and unchanged > 0.08


def test_a_run_is_always_its_own_basis():
    """Even one whose log says that it read less than nothing."""
    odd = replace(example, input_bytes=-1.0)
    assert basis([odd]) == [odd]
