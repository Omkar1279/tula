"""Sample data the test modules share: the fixture logs' profiles, the saved n2 grid and the bundled data files."""

from pathlib import Path

import msgspec
from msgspec.structs import replace

from tula import spark
from tula.runtime import MIN_COMPLETENESS
from tula.cost import Billing, terms
from tula.schema import Prediction, WorkloadProfile, data

ROOT = Path(__file__).parents[1]
FIXTURES = Path(__file__).parent / "fixtures"
LOGS = FIXTURES / "eventlogs"
MB = 2**20
prices, constants = data("prices/gcp-us-central1"), data("constants")
instances = data("instances/gcp")


def profiles(version: str) -> dict:
    logs, skipped = spark.find_logs([LOGS / version])
    assert len(logs) == 3 and not skipped
    return {p.job: p for p in map(spark.collect, logs)}


# The fixture shuffle job, and its config as four and two workers
p = profiles("spark35")["fixture_shuffle"]
four = replace(
    p.config,
    instance_type="n2-standard-4",
    workers=4,
    executors_per_node=2,
    cores_per_executor=2,
    executor_memory_gib=5.8193359375,
)
two = replace(four, workers=2)

# The n2 grid's runs, and the worker-count analysis's worked example among them
GRID = ROOT / "benchmarks/results/dataproc-grid-n2.json"
grid = lambda: msgspec.json.decode(GRID.read_bytes(), type=list[WorkloadProfile])
# without the warm-up job
runs = [p for p in grid() if p.job.startswith("grid_") and p.completeness >= MIN_COMPLETENESS]
# shuffle, 6 workers, the worker-count analysis §7.1
example = next(p for p in runs if p.app_id == "application_1797605853235_0003")


def numbers(p):
    """(s, N0, W, F, B, B') computed here, apart from the library: slots per worker, workers, task-seconds less
    warm-up, warm-up, and the fixed time under each reading of the warm-up."""
    s, n0, done = (
        p.config.executors_per_node * p.config.cores_per_executor,
        p.config.workers,
        [x for x in p.stages if x.tasks_done],
    )
    W, F = sum(x.task_time_s[3] - x.first_wave_s for x in done), sum(x.first_wave_s for x in done)
    return s, n0, W, F, p.runtime_s - W / (s * n0), p.runtime_s - (W + F) / (s * n0)


def prediction(config, **changes) -> Prediction:
    """A prediction of the fixture shuffle job for a trial at `config`, with made-up numbers."""
    made = {
        "job": p.job,
        "based_on": ["x"],
        "point_s": 60.0,
        "low_s": 60.0,
        "high_s": 70.0,
        "guarded_s": 80.0,
        "sla_s": 90.0,
        "margin": 0.1,
        "cost": 0.02,
        "baseline_cost": 0.03,
        "terms": terms(Billing(), prices),
        "constants": constants["source"],
        "tula_version": "test",
    }
    return Prediction(config=config, **{**made, **changes})
