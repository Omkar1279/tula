"""Whether to try one step fewer workers: each check, its boundary, and the published runs as a whole."""

import runpy

import pytest
from msgspec.structs import replace

from tula import spark
from tula.cost import Billing
from tula.decision import decide

from samples import ROOT, event_log, example, prices

margin = 0.283  # of the demo's kind of job


def test_a_step_that_costs_less_at_the_slow_end_is_tried():
    """No deadline and one run: 6 workers to 5 takes 48.1 to 49.5 s, and costs as much as now at 52.7 s."""
    d = decide([example], 5, prices)
    assert (d.tries, d.why, d.now, d.fewer) == (True, "", 6, 5)
    assert [round(x, 1) for x in (d.forecast.point, d.forecast.high, d.break_even_s)] == [48.1, 49.5, 52.7]
    assert [round(x, 2) for x in d.saving] == [0.06, 0.09]


@pytest.fixture
def parallel(tmp_path):
    """60 s on 4 workers with every slot busy, so 2 workers take twice as long."""
    p = spark.collect([event_log(tmp_path / "log", alone_s=0, workers=4)])
    return replace(p, config=replace(p.config, instance_type="n2-standard-4"))


def test_a_step_that_costs_more_is_not(parallel):
    """The work costs the same on 2 workers, and the master runs for twice as long."""
    d = decide([parallel], 2, prices)
    assert (d.tries, d.why, d.forecast.point, d.break_even_s) == (False, "cost", 120, pytest.approx(100))
    assert d.saving == (pytest.approx(-0.2),) * 2


def test_the_same_cost_is_not_a_saving(parallel):
    """With a master that costs nothing, 4 workers for 60 s cost what 2 do for 120 s."""
    free = {**prices, "machines": {**prices["machines"], "free": {"vcpu": 0, "memory_gib": 1, "per_hour": 0.0}}}
    d = decide([parallel], 2, free, Billing(master="free"))
    assert (d.tries, d.why, d.saving) == (False, "cost", (0, 0))


def test_the_margin_counts_against_the_deadline_only():
    """49.5 s and 28% is 63.5 s: over the cost limit of 52.7 s, which doesn't matter, and inside a deadline of 64 s."""
    guarded = decide([example], 5, prices, sla=64).guarded_s
    assert guarded == pytest.approx(decide([example], 5, prices).forecast.high * (1 + margin), rel=1e-3)
    assert decide([example], 5, prices, sla=64).tries and decide([example], 5, prices, sla=guarded).tries
    late = decide([example], 5, prices, sla=guarded - 0.01)
    assert (late.tries, late.why) == (False, "deadline")
    assert decide([example], 5, prices, sla=50, margin=0.0).tries


def test_a_job_already_past_its_deadline_gets_no_smaller_cluster():
    assert decide([example], 5, prices, sla=45).why == "late now"
    assert decide([example], 5, prices, sla=example.runtime_s, margin=0.0).why == "deadline"  # just in time


def test_a_task_that_would_not_fit_in_memory_rules_the_step_out():
    """Half the slots doubles the tasks of a stage whose partitions follow the slot count, and this one is near full."""
    heavy = replace(
        max(example.stages, key=lambda s: s.shuffle_read_bytes),
        tasks_done=24,
        shuffle_read_bytes=2**29,
        size_deciles=[1.0] * 11,
        peak_memory_max_bytes=2**30 * 1.2,
        spill_disk_bytes=0.0,
    )
    merge = {"spark": {**example.extensions["spark"], "coalesce": True, "parallelism_first": True}}
    full = replace(
        example, extensions=merge, stages=[*example.stages, replace(heavy, task_time_s=[0.0] * 4, first_wave_s=0.0)]
    )
    assert decide([full], 3, prices).why == "memory" and decide([example], 3, prices).why != "memory"


def test_the_order_of_the_runs_does_not_matter():
    other = replace(example, app_id="other", runtime_s=example.runtime_s + 1)
    assert decide([example, other], 5, prices) == decide([other, example], 5, prices)


def test_every_step_it_would_have_suggested_on_the_published_runs_was_cheaper():
    """benchmarks/replay.py: 34 steps between runs that both happened. It doesn't show that Tula refuses a dearer step,
    because on these jobs a smaller cluster always cost less."""
    found = runpy.run_path(str(ROOT / "benchmarks/replay.py"))["steps"]()
    tried = [(d, took, saved) for _, d, took, saved in found if d.tries]
    assert (len(found), len(tried)) == (34, 34) and all(saved > 0 for *_, saved in tried)
    assert max(took / d.runtime_s for d, took, _ in tried) < 1.21
