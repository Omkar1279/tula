"""Sample data the test modules share: event logs built to order, the fixture logs' profiles and the published runs."""

import json
from datetime import datetime
from pathlib import Path

import msgspec
from msgspec.structs import replace

from tula import spark
from tula.cost import Billing, ListPrices, counted, terms
from tula.events import find_logs
from tula.runtime import usable
from tula.schema import Prediction, WorkloadProfile

ROOT = Path(__file__).parents[1]
FIXTURES = Path(__file__).parent / "fixtures"
LOGS = FIXTURES / "eventlogs"
MB = 2**20
prices = ListPrices().prices("gcp-us-central1")


def event_log(
    path: Path,
    workers=6,
    alone_s=20.0,
    start="2026-01-01T00:00:00+00:00",
    app="app-1",
    job="daily",
    input_mb=24_000,
    tasks=None,
    started=None,
    settings=(),
    spilled=0,
    failed=False,
    end=True,
    spark_version="4.0.0",
) -> Path:
    """The event log of a run made to be easy to work out by hand. The driver works alone for `alone_s`, then 240 equal
    tasks keep every slot busy with 960 task-seconds. A worker has one executor with 4 cores, so the run takes
    `alone_s` + 240 / workers seconds: 60 on 6 workers, 68 on 5, 80 on 4.
    `tasks`: other tasks, as the seconds each starts and ends after the driver's part. `started`: the run ended when
    only this many executors had come up. `spilled`: the bytes each task spilled to disk.
    """
    zero = round(datetime.fromisoformat(start).timestamp() * 1000)
    begin, slots = zero + round(alone_s * 1000), workers * 4
    tasks = tasks or [(n // slots * 4, n // slots * 4 + 4) for n in range(240)]
    done, count = begin + 1000 * max(b for _, b in tasks), len(tasks)
    stage = {"Stage ID": 0, "Stage Attempt ID": 0, "Number of Tasks": count, "Parent IDs": [], "Submission Time": begin}
    props = {
        "spark.executor.instances": str(workers),
        "spark.executor.cores": "4",
        "spark.executor.memory": "8g",
        "spark.executor.memoryOverhead": "1g",
    }
    events = [
        {"Event": "SparkListenerLogStart", "Spark Version": spark_version},
        {"Event": "SparkListenerEnvironmentUpdate", "Spark Properties": props | dict(settings)},
        {"Event": "SparkListenerApplicationStart", "App Name": job, "App ID": app, "Timestamp": zero},
    ]
    for i in range(workers if started is None else started):
        info = {"Host": f"worker-{i}", "Total Cores": 4}
        added = {"Event": "SparkListenerExecutorAdded", "Timestamp": zero, "Executor ID": str(i), "Executor Info": info}
        events.append(added)
    if started is None:
        events.append({"Event": "SparkListenerStageSubmitted", "Stage Info": stage})
        for n, (a, b) in enumerate(tasks):
            took = 1000 * (b - a)
            metrics = {
                "Executor Run Time": took,
                "Executor CPU Time": took * 10**6,
                "JVM GC Time": 0,
                "Peak Execution Memory": 0,
                "Memory Bytes Spilled": 0,
                "Disk Bytes Spilled": spilled,
                "Shuffle Read Metrics": {"Fetch Wait Time": 0, "Remote Bytes Read": 0, "Local Bytes Read": 0},
                "Shuffle Write Metrics": {"Shuffle Bytes Written": 0},
                "Input Metrics": {"Bytes Read": input_mb * MB // count, "Records Read": 1000},
                "Output Metrics": {"Bytes Written": 0},
            }
            events.append(
                {
                    "Event": "SparkListenerTaskEnd",
                    "Stage ID": 0,
                    "Stage Attempt ID": 0,
                    "Task End Reason": {"Reason": "Success"},
                    "Task Info": {
                        "Task ID": n,
                        "Launch Time": begin + 1000 * a,
                        "Finish Time": begin + 1000 * b,
                        "Executor ID": str(n % slots // 4),
                    },
                    "Task Metrics": metrics,
                }
            )
        events.append({"Event": "SparkListenerStageCompleted", "Stage Info": stage | {"Completion Time": done}})
    if failed:
        result = {"Result": "JobFailed", "Exception": {"Message": "Job aborted: SELECT secret", "Stack Trace": []}}
        events.append({"Event": "SparkListenerJobEnd", "Job ID": 0, "Job Result": result})
    if end:
        events.append({"Event": "SparkListenerApplicationEnd", "Timestamp": done})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e, separators=(",", ":")) + "\n" for e in events))
    return path


def fixtures(version: str) -> dict[str, WorkloadProfile]:
    """The profiles of the three fixture jobs, by name."""
    logs, skipped = find_logs([LOGS / version])
    assert len(logs) == 3 and not skipped
    return {p.job: p for p in map(spark.collect, logs)}


p = fixtures("spark35")["fixture_shuffle"]


def published(name: str) -> list[WorkloadProfile]:
    """Benchmark runs as Tula read them from their logs: benchmarks/README.md."""
    return msgspec.json.decode((ROOT / f"benchmarks/{name}.json").read_bytes(), type=list[WorkloadProfile])


# The 81 runs of the grid, without its warm-up job, and the demo's baseline among them: 45.2 s on 6 workers
runs = [p for p in published("dataproc-grid-n2") if p.job.startswith("grid_") and usable(p)]
example = next(p for p in runs if p.app_id == "application_1797605853235_0003")
four = replace(example.config, workers=4)


def day(n):
    return f"2026-01-{n:02}T00:00:00+00:00"


def suggest(before, on, workers=5, limit=70.0, sla=None) -> Prediction:
    """The suggestion made on that day from one run."""
    return Prediction(
        id=f"made {on}",
        made_at=day(on),
        job=before.job,
        config=replace(before.config, workers=workers),
        based_on=[before.app_id],
        point_s=68.0,
        high_s=68.0,
        break_even_s=limit,
        sla_s=sla,
        margin=0.25,
        baseline_cost=0.117,
        priced=False,
        terms=terms(Billing(), counted(None, prices)),
        tula_version="test",
    )


def log_file(job: str) -> Path:  # the Spark 3.5 log, a single plain file, of one fixture job
    return next(f for f in (LOGS / "spark35").iterdir() if spark.collect([f]).job == job)


def edited(folder: Path, change, job="fixture_shuffle") -> Path:
    """A copy of a fixture job's log with its list of events changed in place by `change`."""
    events = [json.loads(line) for line in log_file(job).read_bytes().splitlines()]
    change(events)
    path = folder / "edited"
    path.write_text("\n".join(json.dumps(e, separators=(",", ":")) for e in events))
    return path


def add_jobs(events, *results):
    """Add job-end events, which the sanitized fixtures leave out, before the application's end."""
    error = {"Exception": {"Message": "Job aborted: SELECT secret", "Stack Trace": []}}
    events[-1:-1] = [
        {"Event": "SparkListenerJobEnd", "Job ID": i, "Job Result": {"Result": r} | (error if r == "JobFailed" else {})}
        for i, r in enumerate(results)
    ]


def allocated(tmp_path, executors, **settings):
    """The shuffle fixture run with dynamic allocation on. Each executor event is (id, kind, when), `when` as a share of
    the time from the first task's start to the last one's end; the hosts take turns. Executors 0 and 1 run tasks.
    """

    def change(events):
        props = next(e for e in events if e["Event"] == "SparkListenerEnvironmentUpdate")["Spark Properties"]
        props |= {"spark.dynamicAllocation.enabled": "true"} | settings
        tasks = [e["Task Info"] for e in events if e["Event"] == "SparkListenerTaskEnd"]
        first, last = min(t["Launch Time"] for t in tasks), max(t["Finish Time"] for t in tasks)
        for n, task in enumerate(tasks):
            task["Executor ID"] = str(n % 2)
        at = next(i for i, e in enumerate(events) if e["Event"] == "SparkListenerExecutorAdded")
        events[at : at + 1] = [
            {
                "Event": f"SparkListenerExecutor{kind}",
                "Timestamp": round(first + share * (last - first)),
                "Executor ID": str(i),
                "Executor Info": {"Host": f"h{i % 2}", "Total Cores": 4},
            }
            for i, kind, share in executors
        ]

    return spark.collect([edited(tmp_path, change)], "n2-standard-4")


def at(events, kind) -> list[int]:
    return [i for i, e in enumerate(events) if e["Event"] == f"SparkListener{kind}"]


def drop(events, kind, which=slice(None)):
    for i in reversed(at(events, kind)[which]):
        del events[i]


def whole(events):
    """Add what the sanitized logs leave out and Spark writes: each task's number and start, and a job around the
    stages.
    """
    for n, end in enumerate([events[i] for i in at(events, "TaskEnd")]):
        end["Task Info"]["Task ID"] = n
        started = {"Event": "SparkListenerTaskStart", "Stage ID": end["Stage ID"], "Task Info": {"Task ID": n}}
        events.insert(events.index(end), started)
    stages = [events[i]["Stage Info"]["Stage ID"] for i in at(events, "StageCompleted")]
    result = {"Event": "SparkListenerJobEnd", "Job ID": 0, "Job Result": {"Result": "JobSucceeded"}}
    events.insert(-1, result)
    started = {"Event": "SparkListenerJobStart", "Job ID": 0, "Stage IDs": stages, "Properties": {"token": "secret"}}
    events.insert(at(events, "ApplicationStart")[0] + 1, started)
