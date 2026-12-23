"""The cost engine (docs/model.md#cost-and-break-even; the worker-count analysis §3.2, §3.6, §7.5 and §7.6): billing
bases, their boundaries, the current and candidate cost, break-even runtime, savings and affordable slowdown, checked
against the worker-count analysis's worked examples, the original worked example, exact arithmetic and floats. Runtimes
here are inputs, never forecasts."""

from fractions import Fraction

import pytest
from msgspec.structs import replace

from tula import model
from samples import four, grid, p, prices

WINDOW, LEGACY = model.Billing("window"), model.Billing()
STATED = model.Billing("lifecycle", overhead_s=275.0)  # the replay analysis §8: 120 s and 90 s assumed, 65 s measured
NODE = 0.194236 + 4 * 0.01  # n2-standard-4 per hour, with the Dataproc fee on its 4 vCPUs
example = next(r for r in grid() if r.app_id == "application_1797605853235_0003")  # shuffle, 6 workers, T0 = 45.194 s
six, T0 = example.config, example.runtime_s
at = lambda n: replace(six, workers=n)


def near(value, shown, digits):
    """value prints as `shown` at `digits` decimals, the precision the worker-count analysis reports."""
    return round(value, digits) == shown


def costs_near(n, seconds, shown, b=WINDOW):
    """A cost from a runtime the report rounded to 0.1 s: within that rounding, then the report's own."""
    return abs(model.cost(at(n), seconds, prices, b) - shown) <= model.rate(at(n), prices) * 0.05 + 0.5e-5


def test_worked_example_window():
    """§7.6, first-log-sla85-window.txt: C0, break-even per count, costs and savings at the reported runtimes."""
    c0 = model.cost(six, T0, prices, WINDOW)
    assert near(c0, 0.02058, 5) and c0 == model.current_cost([example], prices, WINDOW)
    for n, shown in {2: 105.5, 3: 79.1, 4: 63.3, 5: 52.7, 8: 35.2, 12: 24.3}.items():
        t_be = model.break_even(c0, at(n), prices, WINDOW)
        # slowdown (N0 + 1)/(N + 1): no runtime model
        assert near(t_be, shown, 1) and abs(t_be / T0 - 7 / (n + 1)) < 1e-12
    for n, t, shown in [
        (2, 74.5, 0.01455),
        (3, 66.9, 0.01741),
        (4, 56.0, 0.01823),
        (5, 48.1, 0.01879),
        (8, 41.5, 0.02432),
    ]:
        assert costs_near(n, t, shown)
    assert near(1 - model.cost(at(2), 74.5, prices, WINDOW) / c0, 0.29, 2)  # level A: 29% saved
    assert near(1 - model.cost(at(4), 56.0, prices, WINDOW) / c0, 0.11, 2)  # the interim default: 11%


def test_worked_example_lifecycle():
    """§7.6 with 275 s billed on every node: C0, break-even at 4 and 2 workers, 8 never cheaper, the picks' savings."""
    c0 = model.cost(six, T0, prices, STATED)
    assert near(c0, 0.1458, 4)
    assert near(model.break_even(c0, at(4), prices, STATED), 173, 0)
    assert near(model.break_even(c0, at(2), prices, STATED), 472, 0)
    assert model.break_even(c0, at(8), prices, STATED) is None and model.cost(at(8), 0.0, prices, STATED) > c0
    for n, t, saved in [(2, 74.5, 0.53), (3, 66.9, 0.39), (4, 56.0, 0.26)]:
        assert near(1 - model.cost(at(n), t, prices, STATED) / c0, saved, 2)


def test_node_minute_example_and_the_regression_fixture():
    """One unit per node-minute, a master priced like a worker; 4 workers at 70 min cost 350 and 2 at 95 min 285."""
    unit = {**prices, "platform_fee_per_vcpu_hour": 0, "machines": {"u": {"vcpu": 1, "memory_gib": 1, "per_hour": 60}}}
    c, minutes = replace(six, instance_type="u"), lambda m: 60.0 * m
    now, forecast, trial = (
        model.cost(replace(c, workers=w), minutes(m), unit, WINDOW) for w, m in [(6, 72), (4, 85), (4, 89)]
    )
    assert (now, forecast, trial) == pytest.approx((504, 425, 445), abs=1e-9)
    assert near(1 - forecast / now, 0.157, 3) and near(1 - trial / now, 0.117, 3) and trial - now == pytest.approx(-59)
    t_be = model.break_even(now, replace(c, workers=4), unit, WINDOW)
    assert t_be == pytest.approx(minutes(100.8)) and near(t_be / minutes(85) - 1, 0.186, 3)  # 504 / 5 nodes
    two = model.cost(replace(c, workers=2), minutes(95), unit, WINDOW)
    assert model.cost(replace(c, workers=4), minutes(70), unit, WINDOW) == pytest.approx(350) and two == pytest.approx(
        285
    )


def test_billing_boundaries_minimum_and_no_rounding():
    r = model.rate(four, prices)
    assert r == pytest.approx(5 * NODE / 3600, rel=1e-15)
    # window+min, today's rule: the minimum on the application window
    assert model.cost(four, 1, prices) == model.cost(four, 59.999, prices) == model.cost(four, 60, prices) == r * 60
    assert model.cost(four, 60.001, prices) == r * 60.001
    # window: no minimum, billed continuously
    assert model.cost(four, 1, prices, WINDOW) == r and model.cost(four, 30, prices, WINDOW) == r * 30
    # lifecycle: the minimum applies to the cluster's lifetime, runtime plus overhead
    short = model.Billing("lifecycle", overhead_s=20.0)
    # lifetime 50 s, then 60 s
    assert model.cost(four, 30, prices, short) == model.cost(four, 40, prices, short) == r * 60
    assert model.cost(four, 41, prices, short) == r * 61
    assert model.cost(four, 30, prices, model.Billing("lifecycle", overhead_s=0.0)) == r * 60  # zero overhead, stated
    assert model.cost(four, 0, prices, STATED) == r * 275  # the overhead alone is past the minimum
    # no rounding to whole seconds or cents: GCP bills per second, so a lifecycle cost is low by under 1 s per node
    assert model.cost(four, 45.194, prices, WINDOW) == r * 45.194 != model.cost(four, 46, prices, WINDOW)


def test_billing_states_what_its_basis_needs():
    for b, why in [
        (model.Billing("lifecycle"), "needs the cluster's overhead_s"),
        (model.Billing("window", overhead_s=275.0), "no other takes one"),
        (model.Billing("lifecycle", overhead_s=-1.0), "negative"),
        (model.Billing("hourly"), "unknown"),
    ]:
        with pytest.raises(ValueError, match=why):
            model.cost(four, 60, prices, b)
        with pytest.raises(ValueError, match=why):
            model.break_even(1.0, four, prices, b)


def test_unpriced_types_and_the_master():
    laptop = replace(four, instance_type="laptop")
    assert model.rate(laptop, prices) is model.cost(laptop, 60, prices) is model.break_even(1.0, laptop, prices) is None
    assert model.current_cost([replace(p, config=laptop)], prices) is None
    assert model.cost(four, 60, prices, model.Billing("window", master="laptop")) is None
    big = model.Billing("window", master="n2-standard-16")  # the fee on the master's own 16 vCPUs
    assert model.cost(four, 3600, prices, big) == pytest.approx(4 * NODE + 0.776944 + 16 * 0.01, rel=1e-15)


@pytest.mark.parametrize(
    "b",
    [
        model.Billing("window"),
        model.Billing("window+min"),
        model.Billing("lifecycle", overhead_s=Fraction(275)),
        model.Billing("lifecycle", overhead_s=Fraction(20)),
    ],
)
def test_break_even_exactly(b):
    """In exact fractions, through the same code: the cost at T_be is C0, a rational epsilon either side is cheaper or
    dearer, and T_be is the closed form ((N0 + r)(T0 + overhead) / (N + r)) − overhead, with r = master / worker
    price."""
    q = {
        **prices,
        "minimum_seconds": Fraction(60),
        "platform_fee_per_vcpu_hour": Fraction(1, 100),
        "machines": {
            "n2-standard-4": {"vcpu": 4, "memory_gib": 16, "per_hour": Fraction("0.194236")},
            "n2-standard-16": {"vcpu": 16, "memory_gib": 64, "per_hour": Fraction("0.776944")},
        },
    }
    b = b._replace(master="n2-standard-16")
    r = (Fraction("0.776944") + Fraction(16, 100)) / (Fraction("0.194236") + Fraction(4, 100))
    eps, ovh = Fraction(1, 10**9), b.overhead_s or 0
    for t0 in (Fraction(30), Fraction(45194, 1000), Fraction(600)):
        c0 = model.cost(six, t0, q, b)
        for n in (2, 3, 4, 5, 6, 8, 12):  # at 6 with the minimum binding, every runtime costs C0: none is cheaper
            t_be = model.break_even(c0, at(n), q, b)
            billed0 = max(t0 + ovh, 60 if b.basis != "window" else 0)
            if (n + r) * max(ovh, 60 if b.basis != "window" else 0) >= (6 + r) * billed0:
                assert t_be is None and model.cost(at(n), Fraction(0), q, b) >= c0  # no runtime is cheaper
                continue
            assert t_be == (6 + r) * billed0 / (n + r) - ovh
            assert model.cost(at(n), t_be, q, b) == c0 and model.cost(at(n), t_be + eps, q, b) > c0
            assert model.cost(at(n), t_be - eps, q, b) < c0


def test_break_even_in_floats():
    for b in (WINDOW, LEGACY, STATED):
        c0 = model.cost(six, T0, prices, b)
        for n in (2, 3, 4, 5):
            t_be = model.break_even(c0, at(n), prices, b)
            assert (
                model.cost(at(n), t_be * (1 - 1e-9), prices, b) < c0 < model.cost(at(n), t_be * (1 + 1e-9), prices, b)
            )
            assert model.cost(at(n), t_be, prices, b) == pytest.approx(c0, rel=1e-14)
    quick = model.cost(six, 30.0, prices)  # a 30 s run billed at the 60 s minimum: 7 nodes x 60 s
    assert model.break_even(quick, at(8), prices) is None  # 9 nodes x 60 s cost more, at any runtime
    assert model.break_even(quick, at(4), prices) == pytest.approx(7 * 60 / 5)


def test_meeting_the_deadline_can_lose_money():
    """Each count below meets its runtime limit and costs more than now: the deadline and the saving are separate
    checks."""
    c0 = model.cost(six, T0, prices, WINDOW)
    eight, sla = 41.5, 85  # the worker-count analysis §10: 8 workers' point estimate meets --sla 85s
    # It meets the SLA past break-even: 18% dearer than now.
    assert eight <= sla and eight > model.break_even(c0, at(8), prices, WINDOW) and costs_near(8, eight, 0.02432)
    assert model.break_even(model.cost(six, T0, prices, STATED), at(8), prices, STATED) is None  # lifecycle: never
    # the worker-count analysis §10: only 10 workers meet --sla 40s, which the current count misses
    ten, tight = 39.3, 40
    assert (
        ten <= tight < T0
        and costs_near(10, ten, 0.02814)
        and near(model.cost(at(10), ten, prices, WINDOW) / c0 - 1, 0.37, 2)
    )
    loose = model.cost(replace(four, workers=2), 210 * 60, prices, WINDOW) / model.cost(four, 70 * 60, prices, WINDOW)
    assert loose == pytest.approx(630 / 350)  # 2 workers at 3x the time: 630 node-minutes against 350
    # A guarded runtime: five workers save at the point estimate, 48.1 s, and lose at the range end with the shuffle
    # preset, 49.5 s x 1.283, which still meets 85 s. The margin protects the deadline, not the saving.
    guarded, t_be = 49.5 * 1.283, model.break_even(c0, at(5), prices, WINDOW)
    assert 48.1 < t_be < guarded <= 85 and model.cost(at(5), guarded, prices, WINDOW) > c0 > model.cost(
        at(5), 48.1, prices, WINDOW
    )


def test_current_cost_is_the_median_run_cost_for_the_decision_and_the_cli():
    """Two runs of 30 s and 80 s: under today's rule the median cost bills 70 s, while the cost at the median runtime,
    55 s, bills the 60 s minimum. decide() and the CLI share the first. With a linear basis the two agree."""
    runs = [replace(p, config=four, runtime_s=t) for t in (30.0, 80.0)]
    r = model.rate(four, prices)
    assert model.current_cost(runs, prices) == pytest.approx(r * 70) and model.cost(four, 55.0, prices) == r * 60
    assert model.current_cost(runs, prices, WINDOW) == pytest.approx(model.cost(four, 55.0, prices, WINDOW))


c = replace(p.config, instance_type="n2-standard-4", workers=2)


def test_cost_counts_workers_master_and_platform_fee():
    hourly = 3 * (0.194236 + 4 * 0.01)  # 2 workers and a master, each n2-standard-4 plus the Dataproc fee per vCPU
    assert abs(model.cost(c, 3600, prices) - hourly) < 1e-9
    assert model.cost(c, 10, prices) == model.cost(c, 60, prices)  # the first minute is always billed
    assert model.cost(replace(c, instance_type="laptop"), 60, prices) is None
