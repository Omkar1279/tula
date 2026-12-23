"""Which runs a prediction starts from and when its conditions hold, then the two-number runtime estimator, model.two_number (docs/model.md#runtime-estimate; the worker-count analysis §7.1
and §7.3): the source runtime, the worked example, the warm-up range, dimensions, boundaries, monotonicity, refusals,
and its errors on the n2 grid against the existing estimator and inverse scaling. No fitted constant and no target run
enter a forecast."""

import inspect
from itertools import pairwise
from pathlib import Path

import msgspec
import numpy as np
import pytest
from msgspec.structs import replace

from tula import model
from tula.schema import WorkloadProfile

from samples import profiles, runs, example, numbers

p = profiles("spark35")["fixture_shuffle"]
c = replace(p.config, instance_type="n2-standard-4", workers=2)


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


COUNTS = range(1, 65)


def scaled(p, k):
    """p with every time multiplied by k."""
    return replace(
        p,
        runtime_s=p.runtime_s * k,
        uncovered_s=p.uncovered_s * k,
        stages=[
            replace(
                x,
                duration_s=x.duration_s * k,
                task_time_s=[t * k for t in x.task_time_s],
                first_wave_s=x.first_wave_s * k,
            )
            for x in p.stages
        ],
    )


def test_the_source_count_reproduces_the_source_runtime_exactly():
    assert len(runs) == 81
    for p in runs:
        assert model.two_number(p, p.config.workers) == (p.runtime_s,) * 3


def test_it_is_b_plus_w_over_slots():
    """T(N) = B + W/(sN) and B' + (W + F)/(sN): the library's T0 + (W/s)(1/N − 1/N0) to within rounding."""
    for p in runs:
        s, n0, W, F, B, Bp = numbers(p)
        for n in COUNTS:
            r, warm = model.two_number(p, n), Bp + (W + F) / (s * n)
            assert r.point == pytest.approx(B + W / (s * n), rel=1e-12)
            assert (r.high if n < n0 else r.low) == pytest.approx(warm, rel=1e-12)


def test_worked_example():
    """§7.1 and §7.3: W 352 task-s, F 168, B 30.5 s of which 14.6 s is driver time; 74.5 s at 2 workers and 52.5 s at
    4; the range at 2 workers 74.5 to 88.6 s, F (1/8 − 1/24) = 14.0 s wide."""
    s, n0, W, F, B, _ = numbers(example)
    assert (s, n0, round(W), round(F), round(B, 1), round(example.uncovered_s, 1), round(W / s, 1)) == (
        4,
        6,
        352,
        168,
        30.5,
        14.6,
        88.1,
    )
    two, four = model.two_number(example, 2), model.two_number(example, 4)
    assert (round(two.point, 1), round(two.low, 1), round(two.high, 1), round(four.point, 1)) == (
        74.5,
        74.5,
        88.6,
        52.5,
    )
    assert round(two.high - two.low, 1) == round(F * (1 / 8 - 1 / 24), 1) == 14.0


def test_the_range_is_the_warm_up_times_the_change_in_inverse_slots():
    for p in runs:
        s, n0, _, F, _, _ = numbers(p)
        for n in COUNTS:
            r = model.two_number(p, n)
            assert r.low <= r.point <= r.high and r.high - r.low == pytest.approx(
                F * abs(1 / (s * n) - 1 / (s * n0)), abs=1e-9
            )
            assert r.point == (r.low if n < n0 else r.high)  # fewer workers: the point is the optimistic end
    cold = replace(example, stages=[replace(x, first_wave_s=0.0) for x in example.stages])
    assert all(len(set(model.two_number(cold, n))) == 1 for n in COUNTS)  # no warm-up, no range


def test_dimensions():
    """Every output is in seconds: scaling every time by k scales it by k. Slots per worker and workers enter only
    through their product: s = 2 at 12 workers predicting 4 is s = 4 at 6 predicting 2."""
    for k in (0.5, 3.0, 3600.0):
        for n in (1, 2, 4, 9):
            assert model.two_number(scaled(example, k), n) == pytest.approx(
                tuple(k * x for x in model.two_number(example, n)), rel=1e-12
            )
    half = replace(example, config=replace(example.config, executors_per_node=1, workers=12))
    assert model.two_number(half, 4) == pytest.approx(model.two_number(example, 2), rel=1e-12)


def test_monotonic_and_bounded_under_fixed_assumptions():
    for p in runs:
        *_, B, Bp = numbers(p)
        ranges = [model.two_number(p, n) for n in COUNTS]
        for end in range(3):  # point, low, high never rise with more workers
            assert all(a[end] >= b[end] for a, b in pairwise(ranges))
        assert all(r.point >= B and r.low >= Bp for r in ranges)
        far = model.two_number(p, 10**9)
        assert far.point == pytest.approx(B, abs=1e-6) and far.low == pytest.approx(Bp, abs=1e-6)  # T -> B, B'
        later = replace(p, runtime_s=p.runtime_s + 10.0)  # dT/dT0 = 1
        assert all(
            model.two_number(later, n).point == pytest.approx(r.point + 10.0, abs=1e-9) for n, r in zip(COUNTS, ranges)
        )
    # dT/dW = 1/(sN) − 1/(sN0) at a fixed T0: more measured work raises the forecast for fewer workers, and lowers it
    # for more.
    more = replace(
        example, stages=[replace(x, task_time_s=x.task_time_s[:3] + [x.task_time_s[3] * 1.1]) for x in example.stages]
    )
    assert model.two_number(more, 2).point > model.two_number(example, 2).point
    assert model.two_number(more, 12).point < model.two_number(example, 12).point
    idle = replace(example, stages=[replace(x, tasks_done=0) for x in example.stages])  # W = F = 0: all fixed time
    assert all(model.two_number(idle, n) == (example.runtime_s,) * 3 for n in COUNTS)


def test_refusals_and_negative_fixed_time():
    for n in (0, -2):
        with pytest.raises(ValueError, match="at least one"):
            model.two_number(example, n)
    with pytest.raises(ValueError, match="complete"):
        model.two_number(replace(example, completeness=0.5), 2)
    with pytest.raises(ValueError, match="no task slots"):
        model.two_number(replace(example, config=replace(example.config, executors_per_node=0)), 2)
    dynamic_grid = msgspec.json.decode(
        (Path(__file__).parents[1] / "benchmarks/results/dataproc-dynamic-n2.json").read_bytes(),
        type=list[WorkloadProfile],
    )
    dynamic = [p for p in dynamic_grid if p.extensions["spark"]["dynamic_allocation"]]
    assert len(dynamic) == 3
    for p in dynamic:
        with pytest.raises(ValueError, match="dynamic allocation"):
            model.two_number(p, 2)
    s, n0, W, F = numbers(example)[:4]
    every = sum(x.task_time_s[3] for x in example.stages if x.tasks_done)
    # B > 0 but B' < 0: the slots can't hold the task time
    squeezed = replace(example, runtime_s=(W + F / 2) / (s * n0))
    assert numbers(squeezed)[4] > 0 > numbers(squeezed)[5]
    with pytest.raises(ValueError, match="can't run"):
        model.two_number(squeezed, 2)
    full = replace(example, runtime_s=every / (s * n0))  # B' = 0 exactly: every slot busy all the time, still valid
    assert model.two_number(full, n0) == (full.runtime_s,) * 3


def test_forecasts_take_only_the_source_run_and_a_worker_count():
    assert list(inspect.signature(model.two_number).parameters) == ["p", "workers"]


def test_grid_errors_against_the_existing_estimator_and_inverse_scaling():
    """benchmarks/results/analytic/runtime.txt §7, raw: every source run to every target at another worker count and
    the same partition size, 243 pairs per direction group. The existing estimator is scored in-sample."""
    constants, instances = model.data("constants"), model.data("instances/gcp")
    machines = model.data("prices/gcp-us-central1")["machines"]
    forecast = {
        "inverse": lambda p, n: p.runtime_s * p.config.workers / n.workers,
        "point": lambda p, n: model.two_number(p, n.workers).point,
        "existing": lambda p, n: model.estimate([p], n, constants, (), instances, machines)[0],
    }
    err = {(name, g): [] for name in forecast for g in ("down", "up")}
    for a in runs:
        for b in runs:
            if (
                b.job == a.job
                and b.config.workers != a.config.workers
                and b.config.input_split_bytes == a.config.input_split_bytes
            ):
                for name, f in forecast.items():
                    err[name, "down" if b.config.workers < a.config.workers else "up"].append(
                        f(a, b.config) / b.runtime_s - 1
                    )
    mape = {k: round(float(np.mean(np.abs(v))), 3) for k, v in err.items()}
    assert all(len(v) == 243 for v in err.values())
    assert mape == {
        ("inverse", "down"): 0.934,
        ("inverse", "up"): 0.442,
        ("point", "down"): 0.163,
        ("point", "up"): 0.12,
        ("existing", "down"): 0.217,
        ("existing", "up"): 0.142,
    }
