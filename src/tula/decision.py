"""Before a trial: would one step fewer workers cost less? decide() is the only place that says so."""

import math
from typing import NamedTuple

import numpy as np
from msgspec.structs import replace

from . import memory
from .cost import Billing, break_even, cost, current_cost
from .runtime import Range, forecast
from .schema import WorkloadProfile, data


class Decision(NamedTuple):
    """Whether to try `fewer` workers, and every number behind it."""

    tries: bool
    why: str  # the check it failed: 'late now', 'memory', 'deadline' or 'cost'; empty when it passed them all
    now: int
    fewer: int
    runtime_s: float  # the median of the runs
    forecast: Range
    guarded_s: float  # the slow end plus the margin: checked against the deadline
    margin: float
    baseline_cost: float
    break_even_s: float | None  # None: no runtime is cheaper
    saving: tuple[float, float]  # as a share of the cost now, at the slow and the fast end


def margin_for(p: WorkloadProfile) -> float:
    """The margin on a deadline for p's kind of work, fitted on 81 runs on one Dataproc grid (data/constants.toml)."""
    return math.exp(data("constants")["p95_log_residual"][p.shape()["class"]]) - 1


def decide(
    runs: list[WorkloadProfile],
    fewer: int,
    prices: dict,
    billing: Billing = Billing(),
    sla: float | None = None,
    margin: float | None = None,
) -> Decision:
    """Try `fewer` workers if the slow end of the forecast costs less than now and the tasks still fit in memory. With a
    deadline, the slow end plus the margin has to meet it too. `runs` are the job's runs at one configuration, which
    `prices` has a price for. ValueError for a run the forecast can't use."""
    c = replace(runs[0].config, workers=fewer)
    expected = forecast(runs, fewer)
    margin = margin_for(runs[0]) if margin is None else margin
    baseline, guarded = current_cost(runs, prices, billing), expected.high * (1 + margin)
    fast, slow = (cost(c, t, prices, billing) for t in (expected.point, expected.high))
    runtime = float(np.median([p.runtime_s for p in runs]))
    if sla is not None and runtime > sla:
        why = "late now"
    elif not all(memory.fits(p, fewer) for p in runs):
        why = "memory"
    elif sla is not None and guarded > sla:
        why = "deadline"
    else:
        why = "" if slow < baseline and not math.isclose(slow, baseline) else "cost"
    return Decision(
        tries=not why,
        why=why,
        now=runs[0].config.workers,
        fewer=fewer,
        runtime_s=runtime,
        forecast=expected,
        guarded_s=guarded,
        margin=margin,
        baseline_cost=baseline,
        break_even_s=break_even(baseline, c, prices, billing),
        saving=(1 - slow / baseline, 1 - fast / baseline),
    )
