"""What a trial shows: every verdict and its boundary, which runs are trials, and which failures are remembered.

The runs are built to order (samples.event_log): 60 s on 6 workers and 68 s on 5, where the cost limit is 70 s.
"""

from itertools import permutations

import pytest
from msgspec.structs import replace

from samples import day, event_log, prices, suggest
from tula import spark
from tula.cost import Billing, terms
from tula.runtime import basis
from tula.trial import accepted, early, failed, judge, lifted, outcomes, remembered, sized


@pytest.fixture
def run(tmp_path):
    """A run on a day of January 2026, whose app id is that day."""
    return lambda on, **how: spark.collect([event_log(tmp_path / "log", start=day(on), app=str(on), **how)])


def verdict(run, sla=None, **how):
    before = run(1)
    o = judge(suggest(before, 2, sla=sla), [before], run(3, workers=5, **how))
    return o.verdict, o.why


def test_a_trial_under_the_limit_is_kept(run):
    assert verdict(run) == ("keep", "cheaper") and verdict(run, alone_s=21.999) == ("keep", "cheaper")


def test_a_trial_at_the_limit_or_over_it_goes_back(run):
    """At 70 s it costs the same, which is no saving."""
    assert verdict(run, alone_s=22) == verdict(run, alone_s=30) == ("back", "cost")


def test_a_trial_past_the_deadline_goes_back_even_when_it_is_cheaper(run):
    assert verdict(run, sla=67) == ("back", "deadline") and verdict(run, sla=68) == ("keep", "cheaper")


def test_a_trial_that_crashed_goes_back(run):
    assert verdict(run, failed=True) == ("back", "failed") and verdict(run, end=False) == ("back", "cut")


def test_a_run_is_given_the_workers_it_asked_for(run):
    """Its log shows only two, because it crashed while starting. A crash on another count isn't the trial's."""
    before = run(1)
    made = [suggest(before, 2)]

    def start(workers):
        return run(3, workers=workers, started=2, end=False)

    def judged(p):
        return [(o.verdict, o.why) for o in outcomes(made, sized([before, p], made))]

    assert start(5).config.workers == 2 and judged(start(5)) == [("back", "cut")]
    assert judged(start(6)) == judged(run(3, workers=3, failed=True)) == []
    # with two executors on each worker, 5 workers are 10 executors
    two = replace(start(5).with_config(executors_per_node=2), extensions={"spark": {"asked": 10}})
    assert sized([two], [suggest(before.with_config(executors_per_node=2), 2)])[0].config.workers == 5


def test_dynamic_allocation_may_use_only_some_of_the_workers_given(run):
    """The trial's cap says it had 5. The log shows 4, and later runs with that cap have 5 too."""
    on = {"spark.dynamicAllocation.enabled": "true"}
    before, capped = run(1, settings=on), on | {"spark.dynamicAllocation.maxExecutors": "5"}
    made = [suggest(before, 2)]
    every = sized([before, run(3, workers=4, settings=capped), run(4, workers=4, settings=capped)], made)
    assert [p.config.workers for p in every] == [6, 5, 5]
    assert [o.run for o in outcomes(made, every)] == [every[1]]


def test_a_damaged_log_shows_nothing(run):
    """The run finished, and its log doesn't add up: no reason to go back."""
    before, damaged = run(1), replace(run(3, workers=5), completeness=0.0)
    assert judge(suggest(before, 2), [before], damaged)[2:4] == ("unclear", "damaged")


def test_a_trial_that_changed_something_else_shows_nothing(run):
    """Not even a crash counts, since the other change may have caused it."""
    memory = {"spark.executor.memory": "4g"}
    before = run(1)
    o = judge(suggest(before, 2), [before], run(3, workers=5, settings=memory, failed=True))
    assert (o.verdict, o.why, o.changed) == ("unclear", "changed", ["executor memory"])
    assert verdict(run, spark_version="4.1.0") == ("unclear", "changed")


@pytest.mark.parametrize(
    "input_mb, alone_s, expected",
    [
        (26_400, 20, ("keep", "cheaper")),  # 10% more data and still cheaper
        (26_400, 24, ("unclear", "input")),  # 72 s is over the limit, and 65.5 s for the same data is under it
        (26_400, 30, ("back", "cost")),  # 78 s is over it either way: 70.9 s for the same data
        (21_600, 20, ("unclear", "input")),  # 10% less data: 68 s would have been 75.6 s
        (21_600, 14, ("keep", "cheaper")),
        (0, 20, ("keep", "cheaper")),  # no input size: judged as measured
    ],
)
def test_a_changed_input_is_judged_both_ways(run, input_mb, alone_s, expected):
    """As measured, and as if the whole runtime had grown with the data. The truth is between the two."""
    assert verdict(run, input_mb=input_mb, alone_s=alone_s) == expected


def test_a_missed_deadline_goes_back_whatever_the_input(run):
    assert verdict(run, sla=71, input_mb=26_400, alone_s=24) == ("back", "deadline")


def test_which_runs_are_trials(run):
    """A run at the suggested count, after the suggestion and before the next one."""
    before = run(1)
    early, other, trial, later = run(2, workers=5), run(4, workers=4), run(5, workers=5), run(6, workers=5)
    found = outcomes([suggest(before, 3)], [before, early, other, trial, later])
    assert [o.run for o in found] == [trial]  # it settles the matter, so the next run at 5 is an ordinary one
    replaced = outcomes([suggest(before, 3), suggest(before, 4, workers=3)], [before, trial])
    assert replaced == []
    # in the second of a suggestion, a run can test only the one before
    assert outcomes([suggest(before, 5)], [before, trial]) == []
    assert [o.run for o in outcomes([suggest(before, 3), suggest(before, 5, workers=3)], [before, trial])] == [trial]


def test_an_unclear_trial_leaves_the_question_open(run):
    before, changed, trial = run(1), run(3, workers=5, spark_version="4.1.0"), run(4, workers=5)
    found = outcomes([suggest(before, 2)], [before, changed, trial])
    assert [(o.run, o.verdict) for o in found] == [(changed, "unclear"), (trial, "keep")]


def test_the_order_logs_arrive_in_changes_nothing(run):
    """Also when the cluster's clock is ahead, so that a trial seems to start after the suggestion made from it."""
    before, trial, late = run(1), run(3, workers=5), run(9, workers=5)
    made = [suggest(before, 2)]
    assert len({str(outcomes(made, list(order))) for order in permutations([before, trial, late])}) == 1
    ahead = [suggest(before, 2), suggest(trial, 3, workers=4)]
    ahead[1] = replace(ahead[1], made_at="2026-01-02T23:59:00+00:00")
    assert [o.verdict for o in outcomes(ahead, [before, trial])] == ["keep"]


def test_a_failed_or_unclear_trial_leaves_the_job_where_it_was(run):
    before, dearer, changed = run(1), run(3, workers=5, alone_s=30), run(3, workers=5, spark_version="4.1.0")
    for trial, start in [(dearer, 6), (changed, 6), (run(3, workers=5), 5)]:
        every, made = [before, trial], [suggest(before, 2)]
        found = outcomes(made, every)
        assert basis(accepted(every, found, found))[-1].config.workers == start
    every = [before, dearer, run(4, workers=5, alone_s=30)]  # the user chose 5 anyway: that is where the job is now
    found = outcomes([suggest(before, 2)], every)
    assert basis(accepted(every, found, found))[-1].app_id == "4"


def test_retry_forgets_failures_and_takes_an_unclear_run_as_the_new_start(run):
    before, dearer, changed = run(1), run(3, workers=5, alone_s=30), run(3, workers=5, spark_version="4.1.0")
    for trial, start in [(dearer, 6), (changed, 5)]:
        every = [before, trial]
        found = outcomes([suggest(before, 2)], every)
        assert remembered(found, "") == remembered(found, day(2)) == found and remembered(found, day(3)) == []
        assert basis(accepted(every, found, []))[-1].config.workers == start


def test_when_a_failed_step_is_suggested_again(run):
    """When the input size leaves 0.8 to 1.25 times what it was, or the deadline it missed is raised or dropped."""
    before, dearer, late = run(1), run(3, workers=5, alone_s=30), run(3, workers=5, alone_s=21)
    dear = outcomes([suggest(before, 2)], [before, dearer])
    assert failed(dear, 5, [before], None).why == "cost" and failed(dear, 4, [before], None) is None
    assert failed(dear, 5, [run(4, input_mb=30_000)], None) and failed(dear, 5, [run(4, input_mb=19_200)], None)
    assert not failed(dear, 5, [run(4, input_mb=30_240)], None) and not failed(dear, 5, [run(4, input_mb=18_960)], None)
    # a log without an input size doesn't say that it changed
    assert failed(dear, 5, [run(4, input_mb=0)], None)
    missed = outcomes([suggest(before, 2, sla=68.5)], [before, late])
    assert failed(missed, 5, [before], 68.5).why == "deadline" and failed(missed, 5, [before], 60)
    assert failed(missed, 5, [before], 69) is failed(missed, 5, [before], None) is None
    kept = outcomes([suggest(before, 2)], [before, run(3, workers=5)])
    assert failed(kept, 5, [before], None) is None


def test_what_changed_since_a_step_failed(run):
    before = run(1)
    (dear,) = found = outcomes([suggest(before, 2)], [before, run(3, workers=5, alone_s=30)])
    assert lifted(dear, found, [before], None) == ""
    assert lifted(dear, found, [run(4, input_mb=48_000)], None) == "input size"
    (missed,) = found = outcomes([suggest(before, 2, sla=68.5)], [before, run(3, workers=5, alone_s=21)])
    assert lifted(missed, found, [before], 68.5) == "" and lifted(missed, found, [before], 69) == "deadline"
    (kept,) = found = outcomes([suggest(before, 2)], [before, run(3, workers=5)])
    assert lifted(kept, found, [before], None) == ""


def test_a_run_that_started_before_the_suggestion_is_too_early(run):
    """Or in the same second. A run that is a trial of an earlier suggestion isn't."""
    before = run(1)
    made = [suggest(before, 3)]
    assert early(run(2, workers=5), made, []) and early(run(3, workers=5), made, [])
    assert not early(run(4, workers=5), made, []) and not early(run(2, workers=4), made, [])
    trial = run(3, workers=5)
    made = [suggest(before, 2), suggest(trial, 4)]
    assert not early(trial, made, outcomes(made, [before, trial])) and not early(trial, [], [])


def test_the_saving_is_worked_out_on_the_terms_of_the_suggestion(run):
    """At the limit it is 0. A cluster for each run is also billed for its start-up."""
    d = suggest(run(1), 2)
    assert (d.saving(70), d.saving(35), d.saving(77)) == (0, 0.5, pytest.approx(-0.1))
    d = replace(d, terms=terms(Billing("lifecycle", overhead_s=30.0), prices))
    assert d.saving(20) == pytest.approx(0.4) and d.saving(35) == pytest.approx(0.35)  # at least 60 s, then 65 of 100
