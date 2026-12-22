"""Regression guard (docs/model.md §7): the replay backtest on the committed local grid must not get worse for any job
and kind of change. Raise a number here only after a deliberate model change, and say why in the commit."""

import collections
from pathlib import Path

import msgspec
import pytest

from tula import model
from tula.schema import WorkloadProfile

GRID = Path(__file__).parents[1] / "benchmarks/results/local-grid-m5.json"
LIMITS = {  # mean absolute percentage error on Dec 18, 2026, plus one point
    ("grid_narrow", "same config"): 16.2,
    ("grid_narrow", "partition size"): 21.6,
    ("grid_narrow", "cores"): 18.7,
    ("grid_narrow", "both"): 21.2,
    ("grid_shuffle", "same config"): 18.1,
    ("grid_shuffle", "partition size"): 25.0,
    ("grid_shuffle", "cores"): 23.3,
    ("grid_shuffle", "both"): 25.9,
    ("grid_skewed", "same config"): 12.5,
    ("grid_skewed", "partition size"): 12.0,
    ("grid_skewed", "cores"): 13.5,
    ("grid_skewed", "both"): 13.7,
}


@pytest.fixture(scope="module")
def errors():
    runs = msgspec.json.decode(GRID.read_bytes(), type=list[WorkloadProfile])
    out = collections.defaultdict(list)
    for job, change, _, _, predicted, actual in model.backtest(runs):
        out[job, change].append(abs(predicted - actual) / actual * 100)
    return {k: sum(v) / len(v) for k, v in out.items()}


@pytest.mark.parametrize("key", sorted(LIMITS))
def test_backtest_does_not_get_worse(errors, key):
    assert errors[key] <= LIMITS[key], f"{key}: {errors[key]:.1f}% > {LIMITS[key]}%"
