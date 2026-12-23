"""The worker-count decision, decide() (docs/model.md#cost-and-break-even; the worker-count analysis §3, §7.5, §7.8 and
§9.2): its policy at the boundaries, on set forecasts; then the closed forms in exact arithmetic, and decide() against
brute-force enumeration on the grid runs, the worked example, its edge cases and inputs it can't use."""

import math, random
from fractions import Fraction as Q
from pathlib import Path

import msgspec
import pytest
from msgspec.structs import replace

from tula import model
from tula.schema import WorkloadProfile

from samples import MB, prices, constants, instances, profiles, grid, runs, example, numbers, four, two

MINUTE, SHUFFLE_BOUND = 60.0, 0.249  # the bundled shuffle-heavy bound, the docs' illustrative multiplier
p = profiles("spark35")["fixture_shuffle"]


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


anywhere = {**prices, "min_workers": 1}  # contiguous counts from one worker, for the closed forms
WINDOW, LIFECYCLE = model.Billing("window"), model.Billing("lifecycle", overhead_s=275.0)
SETS = {"contiguous": range(1, 41), "2, 4, 6": (2, 4, 6), "even": range(2, 41, 2), "gapped": (1, 3, 4, 9, 10, 17, 30)}


def node_hour(t="n2-standard-4"):
    m = prices["machines"][t]
    return Q(m["per_hour"]) + m["vcpu"] * Q(prices["platform_fee_per_vcpu_hour"])


def brute(T, rate, sla, allowed, n0, overhead=0, minimum=0):
    """The cheapest allowed count by enumeration, in exact arithmetic: T(n) and rate(n) are exact, billed max(T +
    overhead, minimum), the SLA checked at T, and ties to the lower runtime, then the smaller change, then fewer
    workers, as decide() breaks them."""
    ok = [n for n in allowed if sla is None or T(n) <= sla]
    return min(ok, key=lambda n: (rate(n) * max(T(n) + overhead, minimum), T(n), abs(n - n0), n), default=None)


def bracket(n_star_squared, feasible, cost):
    """H5: the cheaper of the nearest feasible counts on each side of N* (the worker-count analysis §7.5), N* given by
    its square."""
    below = [n for n in feasible if n * n <= n_star_squared]
    above = [n for n in feasible if n * n >= n_star_squared]
    return min([x for x in (max(below, default=None), min(above, default=None)) if x is not None], key=cost)


def test_downsizing_saves_exactly_when_b_over_t0_exceeds_r_over_n_plus_r():
    """Window basis, point estimate: C(N)/P_w = (N + r)(B + A/N), with A = W/s and r = masters' price / a worker's.
    C(N) − C(N₀) = P_w (N − N₀)(B − A r / (N N₀)), so for N < N₀ a saving ⇔ B(N + r) > r T₀ ⇔ N N₀ > N_econ²."""
    rng = random.Random(4)
    for _ in range(4000):
        B, A, r = Q(rng.randint(0, 400), 4), Q(rng.randint(0, 4000), 4), Q(rng.randint(0, 12), 4)
        n0 = rng.randint(2, 30)
        T0, C = B + A / n0, lambda n: (n + r) * (B + A / n)
        for n in range(1, n0):
            assert C(n) - C(n0) == (n - n0) * (B - A * r / (n * n0))
            assert (
                (C(n) < C(n0))
                == (B / T0 > r / (n + r) if T0 else False)
                == (B * (n + r) > r * T0)
                == (n * n0 * B > A * r)
            )
    B, A, r, n0 = Q(10), Q(120), Q(1), 6  # T₀ = 30: at N = 2, B(N + r) = 30 = r T₀, so the cost is equal, not a saving
    assert (2 + r) * (B + A / 2) == (n0 + r) * (B + A / n0)


def test_the_economic_optimum_is_where_the_cost_stops_falling():
    """dC/dN = P_w (B − A r / N²) is zero at N_econ = √(A r / B), and C is convex for N > 0 when A r ≥ 0. B = 0 or
    r = 0 needs a boundary or flat-cost classification; zero workers is never an optimum."""
    B, A, r = Q(2), Q(50), Q(1)  # N_econ = 5
    C = lambda n: (n + r) * (B + A / n)
    assert B - A * r / 25 == 0 and C(4) > C(5) < C(6)
    rng = random.Random(5)
    for _ in range(2000):
        B, A, r = Q(rng.randint(1, 400), 4), Q(rng.randint(1, 4000), 4), Q(rng.randint(1, 12), 4)
        C = lambda n: (n + r) * (B + A / n)
        assert all(C(n - 1) + C(n + 1) >= 2 * C(n) for n in range(2, 60))  # convex
        best = min(range(1, 400), key=lambda n: (C(n), n))
        assert best == bracket(A * r / B, range(1, 400), C)
    # B = 0: more is cheaper
    assert all((n + 1) * (Q(0) + Q(100) / n) > (n + 2) * (Q(100) / (n + 1)) for n in range(1, 50))
    # r = 0: fewer
    assert all((n + 0) * (Q(5) + Q(100) / n) < (n + 1) * (Q(5) + Q(100) / (n + 1)) for n in range(1, 50))


def test_the_sla_is_met_from_n_sla_up():
    """B + A/N ≤ SLA ⇔ N ≥ A / (SLA − B) when SLA > B, so N_SLA = ⌈A / (SLA − B)⌉; equality passes. SLA ≤ B with A > 0:
    no count meets it. A = 0: every count or none. B = 0: N ≥ A / SLA."""
    T = lambda B, A: lambda n: B + A / n
    smallest = lambda B, A, sla: next((n for n in range(1, 10**4) if T(B, A)(n) <= sla), None)
    rng = random.Random(6)
    for _ in range(3000):
        B, A, sla = Q(rng.randint(0, 200), 2), Q(rng.randint(0, 2000), 2), Q(rng.randint(1, 400), 2)
        if A == 0:
            expected = 1 if B <= sla else None
        elif sla <= B:
            expected = None
        else:
            expected = max(1, math.ceil(A / (sla - B)))
        assert smallest(B, A, sla) == expected
    assert smallest(Q(30), Q(120), Q(50)) == 6 and T(Q(30), Q(120))(6) == 50  # equal to the limit at 6: it passes
    assert smallest(Q(0), Q(120), Q(50)) == 3 and smallest(Q(50), Q(120), Q(50)) is None


def test_the_bracket_rule_matches_enumeration_on_restricted_counts():
    """H5 (the worker-count analysis §7.5, C2): with C convex, the cheapest of the counts that meet the SLA is the
    cheaper of the two nearest each side of N*, on contiguous, {2, 4, 6}, even and gapped sets, window and lifecycle
    billing."""
    rng = random.Random(7)
    for _ in range(1500):
        B, A, r = Q(rng.randint(1, 400), 4), Q(rng.randint(1, 8000), 4), Q(rng.randint(0, 12), 4)
        sla, overhead = B + A / rng.randint(1, 40) + rng.randint(0, 40), rng.choice((0, 275))
        T, rate = (lambda n: B + A / n), (lambda n: n + r)
        for allowed in SETS.values():
            feasible = [n for n in allowed if T(n) <= sla]
            if feasible:
                cost = lambda n: rate(n) * (T(n) + overhead)
                assert cost(brute(T, rate, sla, allowed, 6, overhead)) == cost(
                    bracket(A * r / (B + overhead), feasible, cost)
                )


@pytest.mark.parametrize(
    "billing, price_file",
    [(WINDOW, anywhere), (model.Billing(), prices), (LIFECYCLE, prices)],
    ids=["window", "window+min, the CLI's default", "lifecycle 275 s"],
)
def test_decide_matches_brute_force_on_every_grid_run(billing, price_file):
    """Each of the 81 runs alone, every count from 1 to 3 N₀, SLAs from none to 4 T₀: 486 decisions per basis, the
    platform minimum of 2 workers on the price file's bases. T(N) is computed here, exactly, from the run's task times;
    no float near-tie occurs. The optimum is the cheapest count at the point estimate with no margin; the trial the
    cheapest smaller count at the range end with the grid margin; N_SLA and N_econ as in the worker-count analysis
    §7.5."""
    ovh, minimum = model.billed_terms(billing, price_file)
    for p in runs:
        s, n0, W, F, _, _ = numbers(p)
        T0, Ws, Fs, allowed = Q(p.runtime_s), Q(W) / s, Q(F) / s, range(1, 3 * n0 + 1)
        usable = [n for n in allowed if n >= price_file["min_workers"] or n == n0]
        point = lambda n: T0 + Ws * (Q(1, n) - Q(1, n0))
        high = lambda n: max(point(n), T0 + (Ws + Fs) * (Q(1, n) - Q(1, n0)))
        rate = lambda n: (n + 1) * node_hour() / 3600
        bill = lambda n, t: rate(n) * max(t + Q(ovh), Q(minimum))
        guard = Q(math.exp(constants["p95_log_residual"][p.shape()["class"]]))
        B = T0 - Ws / n0
        for f in (None, 0.9, 1.1, 1.5, 2.5, 4.0):
            sla = None if f is None else Q(round(f * p.runtime_s, 1))
            d = model.decide(
                [p], list(allowed), None if sla is None else float(sla), price_file, constants, billing=billing
            )
            C0 = bill(n0, T0)
            assert d.analysis["optimum"] == brute(point, rate, sla, usable, n0, Q(ovh), Q(minimum))
            assert d.analysis["n_sla"] == (
                None if sla is None else min((n for n in usable if point(n) <= sla), default=None)
            )
            assert d.analysis["minimum_binds"] == any(point(n) + ovh < minimum for n in usable)
            trial = min(
                (n for n in usable if n < n0 and (sla is None or high(n) * guard <= sla) and bill(n, high(n)) < C0),
                key=lambda n: (bill(n, high(n)), high(n) * guard, n0 - n),
                default=None,
            )
            assert (d.verdict, d.workers) == (
                ("estimate only", n0)
                if sla is None
                else ("no supported downsizing decision", n0)
                if T0 > sla
                else ("test", trial)
                if trial
                else ("keep", n0)
            )
            for row in d.rows:  # profitability: cheaper at the point estimate exactly when B' / T₀' > r / (N + r),
                if d.analysis["minimum_binds"] or row["workers"] >= n0 or row["point"] is None:
                    continue  # with B' = B + T_ovh and T₀' = T₀ + T_ovh, where no minimum binds
                assert (row["cost_point"] < d.analysis["baseline_cost"]) == (
                    (B + ovh) / (T0 + ovh) > Q(1) / (row["workers"] + 1)
                )
        a = d.analysis
        assert math.isclose(
            a["n_econ"], math.sqrt(a["work_s"] * a["price_ratio"] / (a["fixed_s"] + ovh)), rel_tol=1e-12
        )
        assert math.isclose(a["n_econ"] ** 2, float(Ws / (B + ovh)), rel_tol=1e-9) and a[
            "price_ratio"
        ] == pytest.approx(1, abs=1e-12)


def test_the_optimum_is_the_bracket_of_n_econ_without_a_limit():
    """With no SLA the cheapest allowed count is the bracket of N_econ, on the window and lifecycle bases."""
    for p in runs:
        for billing in (WINDOW, LIFECYCLE):
            for name, allowed in SETS.items():
                d = model.decide([p], list(allowed), None, anywhere, constants, billing=billing)
                rows = {r["workers"]: r for r in d.rows}
                cost = lambda n: (d.analysis["baseline_cost"] if n == p.config.workers else rows[n]["cost_point"], n)
                assert d.analysis["optimum"] == bracket(d.analysis["n_econ"] ** 2, sorted(rows), cost), (p.app_id, name)


@pytest.mark.parametrize(
    "billing, c0, n_econ, rows",
    [
        (
            WINDOW,
            0.02058,
            1.70,
            {
                2: (74.5, 88.6, 0.01455, 0.01729, 105.5),
                3: (59.9, 66.9, 0.01558, 0.01741, 79.1),
                4: (52.5, 56.0, 0.01709, 0.01823, 63.3),
                5: (48.1, 49.5, 0.01879, 0.01934, 52.7),
                8: (41.5, 41.5, 0.02432, 0.02432, 35.2),
                12: (37.9, 37.9, 0.03202, 0.03202, 24.3),
            },
        ),
        (
            LIFECYCLE,
            0.14584,
            0.54,
            {
                2: (74.5, 88.6, 0.06823, 0.07097, 472.1),
                3: (59.9, 66.9, 0.08715, 0.08898, 285.3),
                4: (52.5, 56.0, 0.10656, 0.10770, 173.3),
                5: (48.1, 49.5, 0.12615, 0.12670, 98.6),
                8: (41.5, 41.5, 0.18535, 0.18535, None),
                12: (37.9, 37.9, 0.26463, 0.26463, None),
            },
        ),
    ],
)
def test_worked_example_from_one_log(billing, c0, n_econ, rows):
    """One run, no scores, SLA 85 s: the optimum is 2 workers at the point estimate; the trial at the grid margin is 4,
    whose guarded runtime, 71.9 s, meets the SLA but not break-even; the range end with no margin picks 3."""
    allowed = [2, 3, 4, 5, 6, 8, 12]
    d = model.decide([example], allowed, 85.0, prices, constants, billing=billing)
    assert (d.verdict, d.workers, d.analysis["optimum"], d.analysis["n_sla"]) == ("test", 4, 2, 2)
    assert round(d.analysis["baseline_cost"], 5) == c0 and round(d.analysis["n_econ"], 2) == n_econ
    got = {r["workers"]: r for r in d.rows}
    for n, (point, high, cost_point, cost, be) in rows.items():
        r = got[n]
        assert (round(r["point"], 1), round(r["high"], 1), round(r["cost_point"], 5), round(r["cost"], 5)) == (
            point,
            high,
            cost_point,
            cost,
        ) and (r["break_even"] if be is None else round(r["break_even"], 1)) == be
    four = got[4]
    assert round(four["guarded"], 1) == 71.9 and four["loses_saving"] == (billing is WINDOW)
    assert ("protects the limit, not the saving" in d.why) == (billing is WINDOW)
    assert [got[n]["reason"] for n in (12, 8, 6, 2)] == ["no cheaper than the baseline"] * 2 + [
        "current count",
        "guarded runtime over the SLA",
    ]
    assert model.decide([example], allowed, 85.0, prices, constants, billing=billing, margin=0.0)[:2] == ("test", 3)
    for r in d.rows:  # complete, from the first log
        assert None not in [v for k, v in r.items() if k not in ("break_even", "cost_slack", "rank")]


def test_scores_change_no_estimate():
    """The mathematics is the same with or without the job's own scores; only the evidence line notes them."""
    plain = model.decide([example], [2, 3, 4, 6], 85.0, prices, constants, billing=WINDOW)
    scored = model.decide([example], [2, 3, 4, 6], 85.0, prices, constants, [0.1] * 25, billing=WINDOW)
    assert plain[:3] == scored[:3] and plain.rows == scored.rows and plain.analysis == scored.analysis
    assert "level C" not in plain.evidence and "own 25 scores would give level C" in scored.evidence


def test_every_rejected_count_says_why():
    rows = model.decide([example], [1, 2, 4, 8], 85.0, prices, constants, max_vcpus=28, billing=WINDOW).rows
    assert {r["workers"]: r["reason"] for r in rows} == {
        8: "vCPU quota",
        6: "current count",
        4: "",
        2: "guarded runtime over the SLA",
        1: "platform minimum: 2 workers",
    }
    assert rows[-1]["point"] is None  # below the platform minimum: not forecast


def test_no_fixed_time_makes_more_workers_the_optimum_but_never_a_trial():
    """B = 0 (T₀ = W / P₀, no warm-up): cost (N + r) A / N falls with N, so N_econ is infinite and the optimum is the
    largest allowed count, which is outside the trial scope: keep."""
    s, n0, W, F, _, _ = numbers(example)
    flat = replace(example, runtime_s=(W + F) / (s * n0), stages=[replace(x, first_wave_s=0.0) for x in example.stages])
    d = model.decide([flat], [2, 4, 6, 8, 12], 1000.0, prices, constants, billing=WINDOW)
    assert (d.verdict, d.analysis["optimum"], d.analysis["fixed_s"], d.analysis["n_econ"]) == (
        "keep",
        12,
        0.0,
        math.inf,
    )
    assert {r["workers"]: r["reason"] for r in d.rows}[12] == "more workers than now: outside the trial scope"


def test_no_work_makes_the_fewest_workers_the_optimum():
    """W = F = 0: cost increases; there is no positive continuous minimizer on the open domain."""
    idle = replace(example, stages=[replace(x, tasks_done=0) for x in example.stages])
    d = model.decide([idle], [2, 4, 6], 85.0, prices, constants, billing=WINDOW)
    assert (d.verdict, d.workers, d.analysis["optimum"], d.analysis["n_econ"]) == ("test", 2, 2, None)
    assert d.analysis["economic_shape"] == "increasing"
    assert {r["point"] for r in d.rows} == {example.runtime_s}


def test_a_limit_at_or_under_the_fixed_time_is_met_by_no_count():
    d = model.decide([example], [2, 4, 6, 8, 12, 24], 30.0, prices, constants, billing=WINDOW)  # B is 30.5 s
    assert (d.verdict, d.analysis["n_sla"], d.analysis["optimum"]) == ("no supported downsizing decision", None, None)
    assert d.why.endswith("no allowed count meets it at the point estimate")
    over = model.decide([example], [2, 4, 6, 8, 12], 44.0, prices, constants, billing=WINDOW)  # T₀ = 45.2 s
    assert (over.verdict, over.analysis["n_sla"]) == ("no supported downsizing decision", 8)
    assert over.why.endswith("at the point estimate 8 workers would meet it")


def test_where_the_billing_minimum_binds_the_closed_form_does_not_decide():
    """Window with the 60 s minimum: a 20 s job is billed 60 s at every count, so the cost is proportional to the
    node count and the fewest workers are cheapest, while N_econ, which ignores the minimum, says about 11."""
    W, F = numbers(example)[2:4]  # rescaled to 456 task-seconds on 24 slots in 20 s: B = 1 s, A = 114 worker-s
    short = replace(
        example,
        runtime_s=20.0,
        stages=[
            replace(x, task_time_s=x.task_time_s[:3] + [x.task_time_s[3] * 456 / (W + F)], first_wave_s=0.0)
            for x in example.stages
        ],
    )
    d = model.decide([short], list(range(2, 13)), None, prices, constants)
    assert d.analysis["optimum"] == 2 and round(d.analysis["n_econ"], 1) == 10.7 and "window+min" in d.evidence
    # 114 / (60 − 1): it brackets 2
    assert round(d.analysis["n_econ_billed"], 2) == 1.93 and d.analysis["minimum_binds"]
    assert model.decide([short], list(range(2, 13)), None, prices, constants, billing=WINDOW).analysis["optimum"] == 11


def test_inputs_decide_cannot_use_are_inspect_only():
    dynamic_grid = msgspec.json.decode(
        (Path(__file__).parents[1] / "benchmarks/results/dataproc-dynamic-n2.json").read_bytes(),
        type=list[WorkloadProfile],
    )
    dynamic = next(p for p in dynamic_grid if p.extensions["spark"]["dynamic_allocation"])
    s, n0, W, F, _, _ = numbers(example)
    cases = {
        "no complete run": [],
        "more than one config": [example, replace(example, config=replace(example.config, workers=4))],
        "dynamic allocation": [dynamic],
        "complete": [replace(example, completeness=0.5)],
        "can't run": [replace(example, runtime_s=(W + F / 2) / (s * n0))],
    }
    for why, rs in cases.items():
        d = model.decide(rs, [2, 4], 85.0, prices, constants)
        assert d.verdict == "inspect only" and why in d.why and d.rows == [] and d.analysis == {}
    assert (
        "no price for m9-unknown"
        in model.decide([example], [2], 85.0, prices, constants, billing=model.Billing(master="m9-unknown")).why
    )
    for bad in ({"estimator": "magic"}, {"margin": -0.1}, {"billing": model.Billing("lifecycle")}):
        with pytest.raises(ValueError):
            model.decide([example], [2], 85.0, prices, constants, **bad)


def test_the_current_count_is_always_the_baseline():
    d = model.decide([example], [], 85.0, prices, constants, billing=WINDOW)
    (row,) = d.rows
    assert (d.verdict, d.why, row["reason"], row["saving"]) == (
        "keep",
        "no allowed count is below the current one",
        "current count",
        0.0,
    )
    assert d.analysis["baseline_cost"] == model.current_cost([example], prices, WINDOW) == row["cost"]


def test_exact_ties_go_to_the_lower_guarded_runtime_then_the_smaller_change():
    """Equal cost and equal guarded runtime need a rate that doesn't change with N: here free workers and a priced
    master. Two smaller counts forecast alike: the smaller change wins."""
    free = {
        **prices,
        "platform_fee_per_vcpu_hour": 0.0,
        "machines": {**prices["machines"], "n2-standard-4": {**prices["machines"]["n2-standard-4"], "per_hour": 0.0}},
    }
    flat = lambda c: model.Range(*[30.0] * 3)
    d = model.decide(
        [replace(example, runtime_s=40.0)],
        [2, 4],
        60.0,
        free,
        constants,
        billing=model.Billing("window", master="n2-standard-8"),
        forecast=flat,
    )
    assert (d.verdict, d.workers, [r["rank"] for r in d.rows]) == ("test", 4, [None, 1, 2])


def test_every_forecast_config_differs_from_now_in_its_workers_only():
    """Every candidate decide() forecasts, and so every count it can recommend, is the current config with only the
    worker count changed: machine type, executor layout and partition sizes stay."""
    seen = []

    def forecast(n):
        seen.append(n)
        return model.two_number(example, n.workers)

    d = model.decide([example], [1, 2, 3, 4, 5, 8, 12], 85.0, prices, constants, forecast=forecast)
    assert sorted(n.workers for n in seen) == [2, 3, 4, 5, 6, 8, 12] and d.verdict == "test"
    assert all(n == replace(example.config, workers=n.workers) for n in seen)
    assert "a supplied forecast" in d.evidence


@pytest.mark.parametrize(
    "A,D,r,expected",
    [
        (0, 0, 0, (None, "flat")),
        (0, 0, 1, (None, "flat")),
        (1, 0, 0, (None, "flat")),
        (1, 0, 1, (math.inf, "decreasing")),
        (0, 1, 0, (None, "increasing")),
        (0, 1, 1, (None, "increasing")),
        (1, 1, 0, (None, "increasing")),
        (1, 1, 1, (1, "interior")),
    ],
)
def test_economic_zero_boundaries(A, D, r, expected):
    assert model.economic_optimum(A, D, r) == expected
    C = lambda n: (n + r) * (D + A / n)
    assert min((1, 2, 4), key=C) == (4 if expected[1] == "decreasing" else 1)


def test_billing_minimum_counterexample():
    A, B, r, overhead, minimum = 128, 1, 1, 1, 60
    allowed = [2, 4, 6, 8]
    C = lambda n: (n + r) * max(B + overhead + Q(A, n), minimum)
    assert model.economic_optimum(A, B + overhead, r) == (8, "interior")
    assert bracket(64, allowed, C) == 8
    assert [C(n) for n in allowed] == [198, 300, 420, 540]
    optimum, _ = model.economic_optimum(A, B + overhead, r, minimum)
    assert optimum == pytest.approx(128 / 58)
    assert bracket(Q(128, 58) ** 2, allowed, C) == min(allowed, key=C) == 2
    # Exercise the actual library with a one-stage profile yielding exactly A=128, B=1.
    s, n0, *_ = numbers(example)
    stage = replace(example.stages[0], tasks_done=1, task_time_s=[1, 1, 1, 128 * s], first_wave_s=0)
    p = replace(example, runtime_s=1 + 128 / n0, stages=[stage])
    d = model.decide([p], allowed, 1000, prices, constants, margin=0, billing=model.Billing("lifecycle", overhead_s=1))
    assert d.analysis["n_econ"] == 8 and d.analysis["optimum"] == d.workers == 2
    assert d.analysis["n_econ_billed"] == pytest.approx(128 / 58)


def test_the_saving_sign_test_fails_where_a_floor_binds():
    """N N₀ B > A r decides the sign of a downsizing saving only where no floor or minimum binds (the replay analysis
    §1): with a floor F binding at both counts, ΔC = (N − N₀) F, a saving whatever the test says."""
    B, A, r, n0, n, F = Q(1), Q(100), Q(1), 4, 2, Q(60)
    C = lambda k: (k + r) * max(B + A / k, F)
    assert F > B + A / n and C(n) == 180 < C(n0) == 300 and not n * n0 * B > A * r


def test_minimum_aware_bracket_matches_enumeration():
    rng = random.Random(51)
    for _ in range(500):
        A, D, r, minimum = [Q(rng.randrange(1, 300)) for _ in range(4)]
        smooth_sq = A * r / D
        corrected_sq = min(smooth_sq, (A / (minimum - D)) ** 2) if minimum > D else smooth_sq
        C = lambda n: (n + r) * max(D + A / n, minimum)
        for allowed in SETS.values():
            feasible = [n for n in allowed if D + A / n <= D + A / 3]
            if feasible:
                assert C(bracket(corrected_sq, feasible, C)) == min(map(C, feasible))
    assert model.economic_optimum(12, 0, 0, 6) == (2, "flat through kink")
    assert model.economic_optimum(12, 0, 1, 6) == (2, "interior")
    assert model.economic_optimum(0, 0, 0, 6) == (None, "increasing")


def test_zero_runtime_and_workers_never_select_zero():
    idle = replace(example, runtime_s=0, stages=[])
    d = model.decide([idle], [0, 2, 4, 6], 1, prices, constants, billing=WINDOW)
    assert d.workers > 0 and d.analysis["n_econ"] is None and d.analysis["economic_shape"] == "flat"
    assert next(r for r in d.rows if r["workers"] == 0)["point"] is None
