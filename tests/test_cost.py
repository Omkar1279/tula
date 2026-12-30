"""What a run costs (docs/model.md#cost): each way of billing, break-even in floats and in exact fractions, machines
counted when there is no price, and the bundled price lists.
"""

from fractions import Fraction

import pytest
from msgspec.structs import replace

from samples import example, four, p, prices
from tula.cost import Billing, ListPrices, break_even, cost, counted, current_cost, default_prices, rate, terms

WINDOW, LIFECYCLE = Billing(), Billing("lifecycle", overhead_s=275.0)
NODE = 0.194236 + 4 * 0.01  # n2-standard-4 per hour, with the Dataproc fee on its 4 vCPUs
six, T0 = example.config, example.runtime_s  # the demo's baseline: 6 workers, 45.194 s


def at(n):
    return replace(six, workers=n)


def test_worked_example():
    """The baseline costs $0.0206, and N workers cost as much at (6 + 1) / (N + 1) times its runtime."""
    now = cost(six, T0, prices, WINDOW)
    assert round(now, 4) == 0.0206 and now == current_cost([example], prices, WINDOW)
    for n, shown in {2: 105.5, 3: 79.1, 4: 63.3, 5: 52.7}.items():
        limit = break_even(now, at(n), prices, WINDOW)
        assert round(limit, 1) == shown and abs(limit / T0 - 7 / (n + 1)) < 1e-12


def test_a_cluster_for_each_run_also_bills_its_startup():
    """With 275 s billed on every node, the smaller cluster can take much longer and still cost less."""
    now = cost(six, T0, prices, LIFECYCLE)
    assert round(now, 4) == 0.1458 and round(break_even(now, at(4), prices, LIFECYCLE)) == 173
    assert break_even(now, at(8), prices, LIFECYCLE) is None and cost(at(8), 0.0, prices, LIFECYCLE) > now


def test_the_minimum_applies_to_the_life_of_the_cluster_and_nothing_is_rounded():
    r = rate(four, prices)
    assert r == pytest.approx(5 * NODE / 3600, rel=1e-15)
    assert cost(four, 1, prices, WINDOW) == r and cost(four, 45.194, prices, WINDOW) == r * 45.194
    short = Billing("lifecycle", overhead_s=20.0)
    assert cost(four, 30, prices, short) == cost(four, 40, prices, short) == r * 60  # up for 50 s, then 60 s
    assert cost(four, 41, prices, short) == r * 61
    assert cost(four, 30, prices, Billing("lifecycle", overhead_s=0.0)) == r * 60


def test_billing_says_what_it_needs():
    for b, why in [
        (Billing("lifecycle"), "needs cluster_overhead_s"),
        (Billing("window", overhead_s=275.0), "no other billing takes it"),
        (Billing("lifecycle", overhead_s=-1.0), "negative"),
        (Billing("hourly"), "unknown billing 'hourly'"),
    ]:
        with pytest.raises(ValueError, match=why):
            cost(four, 60, prices, b)
        with pytest.raises(ValueError, match=why):
            break_even(1.0, four, prices, b)


def test_unpriced_types_and_the_master():
    laptop = replace(four, instance_type="laptop")
    assert rate(laptop, prices) is cost(laptop, 60, prices) is break_even(1.0, laptop, prices) is None
    assert current_cost([replace(p, config=laptop)], prices) is None
    assert cost(four, 60, prices, Billing(master="laptop")) is None
    big = Billing(master="n2-standard-16")  # the fee on the master's own 16 vCPUs
    assert cost(four, 3600, prices, big) == pytest.approx(4 * NODE + 0.776944 + 16 * 0.01, rel=1e-15)


@pytest.mark.parametrize("machine", [None, "laptop"])
def test_without_a_price_machines_are_counted(machine):
    """When every machine costs the same, the price cancels out: each limit is the one real prices give."""
    count, c = counted(machine, prices), replace(six, instance_type=machine)
    assert cost(c, 3600, count) == 7  # six workers and a master for an hour
    for n in (2, 3, 4, 5):
        priced = break_even(cost(six, T0, prices), at(n), prices)
        assert break_even(cost(c, T0, count), replace(c, workers=n), count) == pytest.approx(priced, rel=1e-12)


@pytest.mark.parametrize(
    "b",
    [
        Billing("window"),
        Billing("lifecycle", overhead_s=Fraction(275)),
        Billing("lifecycle", overhead_s=Fraction(20)),
    ],
)
def test_break_even_exactly(b):
    """In exact fractions, through the same code: the cost at T_be is C0, a rational epsilon either side is cheaper or
    dearer, and T_be is the closed form ((N0 + r)(T0 + overhead) / (N + r)) − overhead, with r = master / worker
    price.
    """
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
        c0 = cost(six, t0, q, b)
        for n in (2, 3, 4, 5, 6, 8, 12):  # at 6 with the minimum binding, every runtime costs C0: none is cheaper
            t_be = break_even(c0, at(n), q, b)
            billed0 = max(t0 + ovh, 60 if b.basis == "lifecycle" else 0)
            if (n + r) * max(ovh, 60 if b.basis == "lifecycle" else 0) >= (6 + r) * billed0:
                assert t_be is None and cost(at(n), Fraction(0), q, b) >= c0  # no runtime is cheaper
                continue
            assert t_be == (6 + r) * billed0 / (n + r) - ovh
            assert cost(at(n), t_be, q, b) == c0 and cost(at(n), t_be + eps, q, b) > c0
            assert cost(at(n), t_be - eps, q, b) < c0


def test_break_even_in_floats():
    for b in (WINDOW, LIFECYCLE):
        now = cost(six, T0, prices, b)
        for n in (2, 3, 4, 5):
            limit = break_even(now, at(n), prices, b)
            assert cost(at(n), limit * (1 - 1e-9), prices, b) < now < cost(at(n), limit * (1 + 1e-9), prices, b)
            assert cost(at(n), limit, prices, b) == pytest.approx(now, rel=1e-14)


def test_the_cost_now_is_the_median_run():
    runs = [replace(p, config=four, runtime_s=t) for t in (30.0, 80.0, 50.0)]
    assert current_cost(runs, prices, WINDOW) == pytest.approx(rate(four, prices) * 50)


def test_terms_name_the_prices_by_their_values():
    """A price can change under the same source and date, and a dollar saving across that isn't one."""
    dearer = {**prices, "platform_fee_per_vcpu_hour": 0.02}
    assert terms(WINDOW, prices) == terms(WINDOW, ListPrices().prices("gcp-us-central1")) != terms(WINDOW, dearer)
    assert terms(WINDOW, dearer).prices == prices["source"] and terms(LIFECYCLE, prices).minimum_s == 60


def test_list_prices_of_the_three_clouds():
    """Prices checked by hand on Dec 27, 2026 against each cloud's own price list: EC2's 0.192 plus EMR's 0.048, Azure's
    Linux price and Compute Engine's. The Dataproc fee is per vCPU, so it stays apart from the machine's price.
    """
    for name, machine, shown in [
        ("aws-us-east-1", "m5.xlarge", (4, 16, 0.24)),
        ("azure-eastus", "Standard_D4s_v5", (4, 16, 0.192)),
        ("gcp-us-central1", "n2-standard-4", (4, 16, 0.194236)),
    ]:
        listed = ListPrices().prices(name)
        assert tuple(listed["machines"][machine].values()) == shown and name.partition("-")[2] in listed["source"]
        assert default_prices(machine) == name
    assert default_prices(None) == "gcp-us-central1"
    # a type a region doesn't sell has no price there, rather than another region's
    assert "a1.2xlarge" not in ListPrices().prices("aws-af-south-1")["machines"]


def test_an_unknown_price_list_names_the_ones_there_are():
    for name, why in [
        ("oracle-us-ashburn-1", "aws, azure or gcp"),
        ("aws", "us-east-1"),
        ("aws-eastus", "eu-west-1"),
        ("azure-us-east-1", "eastus"),
    ]:
        with pytest.raises(ValueError, match=why):
            ListPrices().prices(name)
