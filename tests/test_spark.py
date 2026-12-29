"""Golden and edge-case tests on real Spark 3.5 and 4.x event logs (made by fixtures/make_eventlogs.py)."""

import json
import os
from pathlib import Path

import msgspec
import numpy as np
import pytest
import zstandard
from msgspec.structs import replace

from tula import spark
from tula.runtime import MIN_COMPLETENESS, basis, two_number

from samples import FIXTURES, LOGS, ROOT, event_log, fixtures, runs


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


def abort(events):
    add_jobs(events, "JobSucceeded", "JobFailed")


@pytest.mark.parametrize("version", ["spark35", "spark4"])
def test_golden_profiles(version):
    """Set TULA_REGEN=1 to rewrite the expected profiles after a deliberate change, then review the diff."""
    got = {job: msgspec.to_builtins(p) for job, p in fixtures(version).items()}
    expected = FIXTURES / "expected" / f"{version}.json"
    if os.environ.get("TULA_REGEN"):
        expected.parent.mkdir(exist_ok=True)
        expected.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n")
    assert got == json.loads(expected.read_text())


def test_spark_versions_agree_on_the_same_jobs():
    old, new = fixtures("spark35"), fixtures("spark4")
    for job in old:
        a, b = old[job], new[job]
        assert a.completeness == b.completeness == 1.0
        work = lambda p: sorted((s.tasks, s.shuffle_read_bytes, s.shuffle_write_bytes) for s in p.stages)
        assert work(a) == work(b)  # stage ids differ: the versions submit the two scans in a different order
        assert a.shape()["class"] == b.shape()["class"]
    # Spark 4.3 reads Parquet without counting most input bytes; Tula says so instead of trusting the ratio.
    assert not any(p.problems for p in old.values())
    assert all("under-reported" in p.problems[0] for p in new.values())


def test_classes_and_skew_on_real_logs():
    p = fixtures("spark35")
    assert [p[j].shape()["class"] for j in p] == ["narrow", "shuffle-heavy", "shuffle-heavy"]  # skew is under 256 MB
    join_skew = lambda job: next(s.size_deciles[-1] / s.size_deciles[5] for s in p[job].stages if len(s.parents) == 2)
    assert join_skew("fixture_skewed") > 5 and join_skew("fixture_shuffle") < 2


@pytest.mark.parametrize(
    "largest, median, read, written, cls",
    [
        (1, 1, 2**30, 5, "narrow"),  # 0.05 shuffle bytes per input byte
        (1, 1, 2**30, 10, "shuffle-heavy"),  # exactly 0.1
        (12, 1, 10 * 2**30, 10, "skewed"),  # 12x the median, 12 GiB
        (5, 1, 10 * 2**30, 10, "shuffle-heavy"),  # 5x is not over 5x
        (12, 1, 10 * 20 * 2**20, 10, "shuffle-heavy"),  # 12x, but only 240 MiB
    ],
)
def test_class_edges(largest, median, read, written, cls):
    p = fixtures("spark35")["fixture_shuffle"]
    stage = replace(
        p.stages[0],
        tasks_done=10,
        input_bytes=0,
        shuffle_read_bytes=read,
        shuffle_write_bytes=written,
        size_deciles=[0.1] * 5 + [median] + [1.0] * 4 + [largest],
    )
    assert replace(p, input_bytes=100, stages=[stage]).shape()["class"] == cls


def test_cut_logs_score_lower(tmp_path):
    lines = log_file("fixture_shuffle").read_bytes().splitlines(keepends=True)
    task_ends = [i for i, line in enumerate(lines) if line.startswith(b'{"Event":"SparkListenerTaskEnd"')]
    dropped = tmp_path / "dropped"
    dropped.write_bytes(b"".join(line for i, line in enumerate(lines) if i not in task_ends[:2]))
    p = spark.collect([dropped])
    assert 0 < p.completeness < 1 and any("2 of" in x for x in p.problems)

    cut = tmp_path / "cut"  # killed driver: the log stops halfway, mid-line
    cut.write_bytes(b"".join(lines)[: len(b"".join(lines)) // 2])
    p = spark.collect([cut])
    assert p.completeness == 0 and any("application-end" in x for x in p.problems)


def test_a_run_with_a_failed_spark_job_is_never_a_baseline(tmp_path):
    """Spark writes its application-end event after an abort too, so every task it planned can be there."""
    fine = spark.collect([edited(tmp_path, lambda events: add_jobs(events, "JobSucceeded"))])
    assert fine.completeness == 1 and not fine.problems
    p = spark.collect([edited(tmp_path, abort)])
    assert p.completeness == 0
    assert [x for x in p.problems if "Spark job" in x] == [
        "1 Spark job(s) failed: the application aborted, or went on without their results"
    ]
    assert "secret" not in str(p) and basis([p]) == []


def test_how_a_run_ended(tmp_path):
    """A failure Spark recorded counts for more than a log that also stops early."""
    ending = lambda **how: spark.collect([event_log(tmp_path / "log", **how)]).ending
    assert ending() == "finished" and ending(failed=True) == "failed"
    assert ending(end=False) == "cut" and ending(failed=True, end=False) == "failed"


def test_a_gpu_run_neither_blocks_nor_joins_a_cpu_job():
    cpu = replace(spark.collect([log_file("fixture_shuffle")]), started_at="2026-01-01T00:00:00+00:00")
    extensions = {"spark": cpu.extensions["spark"] | {"gpu": True}}
    gpu = replace(cpu, app_id="gpu", started_at="2026-01-02T00:00:00+00:00", extensions=extensions)
    assert basis([cpu, gpu]) == [cpu] and basis([gpu]) == []


def test_a_restarted_driver_is_a_run_of_its_own(tmp_path):
    """YARN restarts a crashed driver under the same application id. The first attempt
    keeps the plain id."""

    def attempt(n, crashed=False):
        def change(events):
            start = next(e for e in events if e["Event"] == "SparkListenerApplicationStart")
            start["App Attempt ID"] = str(n)
            if crashed:
                events.pop()

        return spark.collect([edited(tmp_path, change)])

    plain, first, second = spark.collect([log_file("fixture_shuffle")]), attempt(1, crashed=True), attempt(2)
    assert first.app_id == plain.app_id and second.app_id == f"{plain.app_id}_2"
    assert basis([first, second]) == [second]


def test_a_databricks_log_is_refused_by_name(tmp_path):
    """Its log has no application-end event, which read as a crash, and its version is in an event of its own."""

    def change(events):
        events[0] = {"Event": "DBCEventLoggingListenerMetadata", "Spark Version": "3.5.0", "Rollover Number": 1}
        events.pop()

    with pytest.raises(ValueError, match="Databricks log, which Tula doesn't support yet"):
        spark.collect([edited(tmp_path, change)])


@pytest.mark.parametrize(
    "setting, gpu",
    [
        ({}, True),
        ({"spark.rapids.sql.enabled": "true"}, True),
        ({"spark.rapids.sql.enabled": "false"}, False),
        ({"spark.rapids.sql.mode": "explainOnly"}, False),
        ({"spark.plugins": "", "spark.executor.resource.gpu.amount": "1"}, True),
        ({"spark.plugins": "", "spark.executor.resource.gpu.amount": "0"}, False),
    ],
)
def test_a_gpu_run_gets_no_forecast(tmp_path, setting, gpu):
    """The RAPIDS plugin moves work to a GPU, which neither the runtime model nor the prices cover. Its explain-only
    mode runs on the CPU. A run without the plugin can ask Spark for GPUs too."""

    def change(events):
        props = next(e for e in events if e["Event"] == "SparkListenerEnvironmentUpdate")["Spark Properties"]
        props["spark.plugins"] = "com.example.Other,com.nvidia.spark.SQLPlugin"
        props.update(setting)

    p = spark.collect([edited(tmp_path, change)])
    if not gpu:
        assert two_number(p, p.config.workers).point == p.runtime_s
        return
    with pytest.raises(ValueError, match="it ran on GPUs"):
        two_number(p, p.config.workers)


def test_a_log_with_no_readable_task_names_its_spark_version(tmp_path):
    """Spark 1 and 2 wrote fewer task metrics. Every task failed to decode, and the message blamed lost events."""

    def change(events):
        events[0]["Spark Version"] = "2.2.3"
        for e in events:
            if e["Event"] == "SparkListenerTaskEnd":
                del e["Task Metrics"]["Peak Execution Memory"]

    with pytest.raises(ValueError, match=r"Spark 2\.2\.3 .* supports logs from Spark 3\.5 and 4"):
        spark.collect([edited(tmp_path, change)])


def test_a_run_whose_tasks_all_failed_is_not_an_old_version(tmp_path):
    """An unreadable event of another kind doesn't make it one: it is stored, so that its trial counts as failed."""

    def change(events):
        del next(e for e in events if e["Event"] == "SparkListenerExecutorAdded")["Executor Info"]
        for e in events:
            if e["Event"] == "SparkListenerTaskEnd":
                e["Task End Reason"] = {"Reason": "ExceptionFailure"}

    assert spark.collect([edited(tmp_path, change)]).completeness == 0


def test_a_log_cut_in_its_first_task_is_still_a_crash(tmp_path):
    """It has to be stored, so that a trial that died at once counts as failed."""
    log = log_file("fixture_shuffle").read_bytes()
    cut = tmp_path / "cut"
    cut.write_bytes(log[: log.index(b'{"Event":"SparkListenerTaskEnd"') + 200])
    p = spark.collect([cut])
    assert p.completeness == 0 and any("application-end" in x for x in p.problems)


def test_a_retried_stage_is_complete(tmp_path):
    """A fetch failure fails attempt 0 of the join stage; attempt 1 reruns only the tasks it lost."""
    events = [json.loads(line) for line in log_file("fixture_shuffle").read_bytes().splitlines()]
    join = next(
        e["Stage Info"]
        for e in events
        if e["Event"] == "SparkListenerStageCompleted" and len(e["Stage Info"]["Parent IDs"]) == 2
    )
    ends = [e for e in events if e["Event"] == "SparkListenerTaskEnd" and e["Stage ID"] == join["Stage ID"]]
    lost, out = ends[len(ends) // 2 :], []
    for e in events:
        if any(e is t for t in lost):
            continue
        out.append(e)
        if e["Event"] == "SparkListenerStageCompleted" and e["Stage Info"] is join:
            retry = dict(join, **{"Stage Attempt ID": 1, "Number of Tasks": len(lost)})
            join["Failure Reason"] = "FetchFailed(BlockManagerId(1, host, 7337), shuffleId=0)"
            out += [
                {"Event": "SparkListenerStageSubmitted", "Stage Info": retry},
                *[dict(t, **{"Stage Attempt ID": 1}) for t in lost],
                {"Event": "SparkListenerStageCompleted", "Stage Info": retry},
            ]
    path = tmp_path / "retried"
    path.write_text("\n".join(json.dumps(e, separators=(",", ":")) for e in out))
    p = spark.collect([path])
    assert p.completeness == 1.0 and not any("missing" in x for x in p.problems)
    assert [s.failed for s in p.stages if s.id.split(".")[0] == str(join["Stage ID"])] == [True, False]


def test_executor_churn_keeps_the_layout(tmp_path):
    """Dynamic allocation removes idle executors and adds new ones; Config counts the most running at once."""
    event = lambda **e: json.dumps(e, separators=(",", ":")).replace("_", " ").encode() + b"\n"
    added = lambda i: event(
        Event="SparkListenerExecutorAdded",
        Timestamp=0,
        Executor_ID=str(i),
        Executor_Info={"Host": f"h{i % 2}", "Total_Cores": 4},
    )
    removed = lambda i: event(Event="SparkListenerExecutorRemoved", Timestamp=0, Executor_ID=str(i))
    four = [added(i) for i in range(4)]
    lines = log_file("fixture_shuffle").read_bytes().splitlines(keepends=True)
    configs = []
    for name, executors in [("static", four), ("dynamic", four + [removed(0), removed(1), added(4), added(5)])]:
        (tmp_path / name).write_bytes(lines[0] + b"".join(executors) + b"".join(lines[1:]))
        configs.append(spark.collect([tmp_path / name], "m6i.xlarge").config)
    assert configs[0] == configs[1] and (configs[0].workers, configs[0].executors_per_node) == (2, 2)


def allocated(tmp_path, executors, **settings):
    """The shuffle fixture run with dynamic allocation on. Each executor event is (id, kind, when), `when` as a share of
    the time from the first task's start to the last one's end; the hosts take turns. Executors 0 and 1 run tasks."""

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


@pytest.mark.parametrize(
    "later, share, first, full, last",
    [
        ([(2, "Added", -1), (3, "Added", -1)], 1, 4, 0, 4),
        ([(2, "Added", 0.5), (3, "Added", 0.5)], 0.75, 2, 0.5, 4),  # started late
        ([(2, "Added", -1), (3, "Added", -1), (2, "Removed", 0.5), (3, "Removed", 0.5)], 0.75, 4, 0, 2),  # released
        ([(2, "Added", -1), (3, "Added", -1), (3, "Removed", 0.2), (3, "Added", 0.6)], 0.9, 4, 0, 4),  # came back
    ],
)
def test_a_run_records_what_dynamic_allocation_did(tmp_path, later, share, first, full, last):
    """Two executors are up throughout. The run is forecast as any other, from its peak."""
    p = allocated(tmp_path, [(0, "Added", -1), (1, "Added", -1), *later])
    use = p.extensions["spark"]["executors"]
    assert p.extensions["spark"]["dynamic_allocation"] and (use["first"], use["peak"], use["last"]) == (first, 4, last)
    assert use["share"] == pytest.approx(share, abs=1e-3) and (use["full_s"] > 0) == (full > 0)
    assert (p.config.workers, p.config.executors_per_node) == (2, 2)
    assert two_number(p, 2).point == p.runtime_s < two_number(p, 1).point


def test_a_run_without_dynamic_allocation_records_none_of_it():
    assert all("executors" not in p.extensions["spark"] for p in fixtures("spark35").values())


def test_executors_spread_unevenly_give_no_forecast(tmp_path):
    """Three executors on two workers would be read as 2 x 2: a slot count no worker has."""
    p = allocated(tmp_path, [(i, "Added", -1) for i in range(3)])
    with pytest.raises(ValueError, match="its executors were uneven: 3 on 2 workers"):
        two_number(p, 1)


def test_a_layout_one_executor_short_is_still_forecast(tmp_path):
    """The driver can take one executor's place, or one is lost: 19 executors on two workers are read as 2 x 10."""
    p = allocated(tmp_path, [(i, "Added", -1) for i in range(19)])
    assert p.config.executors_per_node == 10 and "uneven" not in p.extensions["spark"]
    assert two_number(p, 2).point == p.runtime_s


def test_a_trial_changes_only_the_executor_cap_under_dynamic_allocation(tmp_path):
    """It then starts as its baseline did, so the slow start is in both. Spark refuses to start with more executors than
    the cap, so a starting count above it comes down too."""
    four = [(i, "Added", -1) for i in range(4)]
    p = allocated(tmp_path, four, **{"spark.executor.instances": "1"})
    one = replace(p.config, workers=1)
    counts = lambda p: [s for s in spark.settings(one, p).split() if "xecutors=" in s or "instances=" in s]
    assert counts(p) == ["spark.dynamicAllocation.maxExecutors=2"]
    high = {"spark.executor.instances": "4", "spark.dynamicAllocation.minExecutors": "3"}
    assert counts(allocated(tmp_path, four, **high)) == [
        "spark.dynamicAllocation.maxExecutors=2",
        "spark.executor.instances=2",
        "spark.dynamicAllocation.minExecutors=2",
    ]


def test_a_trial_sets_the_executor_count_without_dynamic_allocation():
    p = fixtures("spark35")["fixture_shuffle"]
    for source in (p, replace(p, extensions={})):  # the second as another collector may write it
        settings = spark.settings(p.config, source)
        assert "spark.executor.instances=1 " in settings and "dynamicAllocation" not in settings


def test_a_trial_keeps_the_number_of_tasks(tmp_path):
    """Spark takes two settings from the cluster's size unless they are set, so a trial sets them to what its source
    had: 24 slots on 6 workers. The third such setting, spark.default.parallelism, would change jobs that use RDDs."""

    def fixed(**settings):
        names = {k.replace("__", "."): v for k, v in settings.items()}
        p = spark.collect([event_log(tmp_path / "log", settings=names)])
        printed = spark.settings(replace(p.config, workers=5), p)
        assert "default.parallelism" not in printed
        return [x.rpartition(".")[2] for x in printed.split() if "PartitionNum" in x], p

    assert fixed()[0] == ["minPartitionNum=24", "minPartitionNum=24"]
    # as the user set it, since then the cluster's size doesn't change it
    assert fixed(spark__sql__files__minPartitionNum="7")[0] == ["minPartitionNum=7", "minPartitionNum=24"]
    # Spark takes both from here when it is set
    assert fixed(spark__default__parallelism="99")[0] == []
    assert fixed(spark__sql__leafNodeDefaultParallelism="99")[0] == ["minPartitionNum=24"]
    # Spark then merges to a size, whatever the cluster
    assert fixed(spark__sql__adaptive__coalescePartitions__parallelismFirst="false")[0] == ["minPartitionNum=24"]
    # the cluster's size varies during the run, so there is no one value to keep
    assert fixed(spark__dynamicAllocation__enabled="true")[0] == []


def test_more_than_one_cpu_per_task_gives_no_forecast(tmp_path):
    """The task slots would be counted twice over."""
    p = spark.collect([event_log(tmp_path / "log", settings={"spark.task.cpus": "2"})])
    with pytest.raises(ValueError, match=r"each task took 2 CPUs \(spark.task.cpus\)"):
        two_number(p, 5)


@pytest.mark.parametrize(
    "cause, share, tasks",
    [
        ("long", 27 / 40, [(0, 1), (0, 1), (0, 1), (0, 10)]),  # over 5x the median task
        ("few", 20 / 40, [(0, 10), (0, 10)]),  # two tasks on four slots
        ("waiting", 20 / 40, [(5, 10)] * 4),  # the stage's tasks started 5 s late
        ("tail", 6 / 40, [(0, 6), (0, 8), (0, 10), (0, 10)]),  # nothing left to start, and none much longer
    ],
)
def test_an_idle_slot_is_put_down_to_one_cause(tmp_path, cause, share, tasks):
    """One worker with four slots, for ten seconds."""
    p = spark.collect([event_log(tmp_path / "log", workers=1, alone_s=0, tasks=tasks)])
    assert p.slot_time[cause] == pytest.approx(share) and sum(p.slot_time.values()) == pytest.approx(1)
    assert p.slot_time["busy"] == pytest.approx(1 - share)  # every other cause is 0


def test_one_long_task_is_named_in_every_skewed_run_and_nothing_in_the_others():
    """The published grid: 27 runs of a job made skewed on purpose, and 54 of two that aren't. In those, no cause of
    idle time reaches the 30% from which the report names it first."""
    for p in runs:
        top = max((cause for cause in p.slot_time if cause != "busy"), key=p.slot_time.get)
        assert (top == "long" and p.slot_time[top] >= 0.3) if p.job == "grid_skewed" else p.slot_time[top] < 0.3


def test_every_slot_is_idle_while_the_driver_works_alone(tmp_path):
    """20 of the 60 seconds have no stage running, and the other 40 keep every slot busy."""
    p = spark.collect([event_log(tmp_path / "log")])
    assert (p.runtime_s, p.slot_time["driver"], p.slot_time["busy"]) == (60, 0.3333, 0.6667)


def test_rolling_zstd_log_matches_the_plain_file(tmp_path):
    src = log_file("fixture_shuffle")
    lines = src.read_bytes().splitlines(keepends=True)
    folder = tmp_path / f"eventlog_v2_{src.name}"
    folder.mkdir()
    (folder / f"appstatus_{src.name}").touch()
    step = len(lines) // 11 + 1  # 11 files, so events_10 must come after events_2
    for n, i in enumerate(range(0, len(lines), step), 1):
        chunk, z = lines[i : i + step], zstandard.ZstdCompressor()
        half = len(chunk) // 2  # two zstd frames per file
        (folder / f"events_{n}_{src.name}.zstd").write_bytes(
            z.compress(b"".join(chunk[:half])) + z.compress(b"".join(chunk[half:]))
        )
    logs, _ = spark.find_logs([tmp_path])
    assert msgspec.to_builtins(spark.collect(logs[0])) == msgspec.to_builtins(spark.collect([src]))


def test_running_and_unsupported_logs_are_skipped(tmp_path):
    (tmp_path / "app-1.inprogress").touch()
    (tmp_path / "app-2.lz4").touch()
    running = tmp_path / "eventlog_v2_app-3"
    running.mkdir()
    (running / "appstatus_app-3.inprogress").touch()
    logs, skipped = spark.find_logs([tmp_path])
    assert logs == [] and sorted(p.name for p, _ in skipped) == ["app-1.inprogress", "app-2.lz4", "eventlog_v2_app-3"]


@pytest.mark.parametrize(
    "value, unit, expected",
    [
        ("52g", "m", 52 * 2**30),
        ("4096", "m", 4096 * 2**20),
        ("128MB", "", 128 * 2**20),
        ("134217728b", "", 134217728),
        ("1.5g", "", 1.5 * 2**30),
        ("64MiB", "", 64 * 2**20),
    ],
)
def test_spark_sizes(value, unit, expected):
    assert spark._bytes(value, unit) == expected


def test_first_wave_warm_up_is_measured_per_core_and_skips_hot_partitions():
    """Two executors of 2 cores: each core's first task runs 10 s, later ones 3 s, so the warm-up is 4 x 7 s. A first
    task over 5x the median size is a hot partition, and too few later tasks give no estimate."""
    run = np.array([10, 10, 10, 10, 3, 3, 3, 3.0])
    launch, executor, size = np.array([0, 0, 0, 0, 11, 11, 11, 11.0]), np.array([0, 0, 1, 1, 0, 0, 1, 1.0]), np.ones(8)
    assert spark._first_wave(run, size, launch, executor, [2, 2]) == 28.0
    hot = size.copy()
    hot[0] = 50
    assert spark._first_wave(run, hot, launch, executor, [2, 2]) == 21.0
    assert spark._first_wave(run[:6], size[:6], launch[:6], executor[:6], [2, 2]) == 0.0


# Logs that don't add up


def at(events, kind) -> list[int]:
    return [i for i, e in enumerate(events) if e["Event"] == f"SparkListener{kind}"]


def drop(events, kind, which=slice(None)):
    for i in reversed(at(events, kind)[which]):
        del events[i]


def whole(events):
    """Add what the sanitized logs leave out and Spark writes: each task's number and start, and a job around the
    stages."""
    for n, end in enumerate([events[i] for i in at(events, "TaskEnd")]):
        end["Task Info"]["Task ID"] = n
        started = {"Event": "SparkListenerTaskStart", "Stage ID": end["Stage ID"], "Task Info": {"Task ID": n}}
        events.insert(events.index(end), started)
    stages = [events[i]["Stage Info"]["Stage ID"] for i in at(events, "StageCompleted")]
    result = {"Event": "SparkListenerJobEnd", "Job ID": 0, "Job Result": {"Result": "JobSucceeded"}}
    events.insert(-1, result)
    started = {"Event": "SparkListenerJobStart", "Job ID": 0, "Stage IDs": stages, "Properties": {"token": "secret"}}
    events.insert(at(events, "ApplicationStart")[0] + 1, started)


def lose_stage(events, position, *kinds):
    """Drop the events of these kinds of one stage: 0 for the first to complete, -1 for the last."""
    stage = events[at(events, "StageCompleted")[position]]["Stage Info"]["Stage ID"]
    of = lambda e: e.get("Stage ID", e.get("Stage Info", {}).get("Stage ID"))
    events[:] = [e for e in events if not (e["Event"].removeprefix("SparkListener") in kinds and of(e) == stage)]


def set_task(events, **metrics):
    events[at(events, "TaskEnd")[3]]["Task Metrics"] |= {k.replace("_", " "): v for k, v in metrics.items()}


def no_run_time(events):
    for i in at(events, "TaskEnd"):
        events[i]["Task Metrics"]["Executor Run Time"] = 0


def second_application(events):
    more = json.loads(json.dumps(events))
    more[at(more, "ApplicationStart")[0]]["App ID"] = "another"
    events += more


def unequal_executors(events):
    added = events[at(events, "ExecutorAdded")[0]]
    bigger = {"Host": "other", "Total Cores": added["Executor Info"]["Total Cores"] * 2}
    events.insert(at(events, "TaskEnd")[0], added | {"Executor ID": "9", "Executor Info": bigger})


def end_at(events, seconds_after_start):
    start = events[at(events, "ApplicationStart")[0]]["Timestamp"]
    events[at(events, "ApplicationEnd")[0]]["Timestamp"] = start + 1000 * seconds_after_start


STAGE = ("StageSubmitted", "TaskStart", "TaskEnd", "StageCompleted")
SQL_END = "org.apache.spark.sql.execution.ui.SparkListenerSQLExecutionEnd"
QUERY_STARTED = "org.apache.spark.sql.streaming.StreamingQueryListener$QueryStartedEvent"
DAMAGE = {
    "the application's end lost": (lambda e: drop(e, "ApplicationEnd"), "no application-end event"),
    "two tasks lost": (lambda e: drop(e, "TaskEnd", slice(2)), "2 of 42 tasks missing"),
    "a stage's completion lost": (lambda e: lose_stage(e, 0, "StageCompleted"), "1 stage(s) never completed"),
    "a stage's start and completion lost": (
        lambda e: lose_stage(e, 0, "StageSubmitted", "StageCompleted"),
        "1 stage(s) never completed",
    ),
    "a whole stage lost": (lambda e: lose_stage(e, 0, *STAGE), "tasks missing"),
    "the whole last stage lost": (
        lambda e: lose_stage(e, -1, *STAGE),
        "1 Spark job(s) succeeded without their last stage in the log",
    ),
    "a job's end lost": (lambda e: drop(e, "JobEnd"), "1 Spark job(s) never ended"),
    "the settings lost": (lambda e: drop(e, "EnvironmentUpdate"), "no settings event"),
    "the version lost": (lambda e: drop(e, "LogStart"), "no log-start event"),
    "the executors lost": (lambda e: drop(e, "ExecutorAdded"), "1 executor(s) ran tasks but were never added"),
    "the log pasted twice": (lambda e: e.extend(json.loads(json.dumps(e))), "48 event(s) repeated"),
    "a few tasks repeated": (lambda e: e.extend([e[i] for i in at(e, "TaskEnd")[:2]]), "2 event(s) repeated"),
    "a stage's completion repeated": (
        lambda e: e.insert(-1, e[at(e, "StageCompleted")[0]]),
        "1 event(s) repeated",
    ),
    "two applications in one file": (second_application, "2 applications in one log"),
    "an end before the start": (lambda e: end_at(e, -60), "the application ends before its last task"),
    "an end before the last task": (lambda e: end_at(e, 1), "the application ends before its last task"),
    "a task longer than it was up": (lambda e: set_task(e, Executor_Run_Time=36_000_000), "1 impossible time(s)"),
    "a negative run time": (lambda e: set_task(e, Executor_Run_Time=-500_000), "1 impossible time(s)"),
    "no run time at all": (no_run_time, "the tasks took no time at all"),
    "no tasks": (lambda e: [drop(e, k) for k in ("TaskEnd", "StageSubmitted", "StageCompleted")], "no task ran"),
    "executors of two sizes": (unequal_executors, "executors of different sizes"),
    "a streaming query": (lambda e: e.insert(-1, {"Event": QUERY_STARTED, "id": "x"}), "a streaming query"),
    "a failed SQL query": (
        lambda e: e.insert(-1, {"Event": SQL_END, "executionId": 0, "time": 1, "errorMessage": "SELECT secret"}),
        "1 SQL query(s) failed",
    ),
}


def test_a_whole_log_has_nothing_wrong(tmp_path):
    """What the damage below is done to. A finished query, and a rerun of the settings event, are ordinary."""

    def change(events):
        whole(events)
        events.insert(-1, {"Event": SQL_END, "executionId": 0, "time": 1, "errorMessage": ""})
        events.insert(-1, events[at(events, "EnvironmentUpdate")[0]])

    p = spark.collect([edited(tmp_path, change)])
    assert (p.completeness, p.problems) == (1, []) and "secret" not in str(p)
    assert p == spark.collect([log_file("fixture_shuffle")])


@pytest.mark.parametrize("damage", DAMAGE)
def test_a_log_that_does_not_add_up_is_named_and_never_used(tmp_path, damage):
    change, words = DAMAGE[damage]
    p = spark.collect([edited(tmp_path, lambda events: (whole(events), change(events)))])
    assert p.completeness < MIN_COMPLETENESS and any(words in x for x in p.problems), p.problems
    assert "secret" not in str(p)
    assert basis([p]) == []


def test_a_copy_still_running_at_the_end_is_not_a_lost_task(tmp_path):
    """With speculation on, the application can stop before Spark hears that the slower copy of a task was killed."""

    def change(events):
        whole(events)
        for e in events:
            if e["Event"] in ("SparkListenerTaskStart", "SparkListenerTaskEnd") and e["Task Info"]["Task ID"] >= 10:
                e["Task Info"]["Task ID"] += 1
        copy = {"Event": "SparkListenerTaskStart", "Stage ID": 0, "Task Info": {"Task ID": 10, "Speculative": True}}
        events.insert(at(events, "TaskStart")[10], copy)

    p = spark.collect([edited(tmp_path, change)])
    assert (p.completeness, p.problems) == (1, [])


DEMO = ROOT / "examples/demo/logs/baseline"
BREAK = {
    "dropped": lambda line: b"",
    "repeated": lambda line: line + line,
    "cut": lambda line: line[: len(line) // 2] + b"\n",
    "beheaded": lambda line: line[len(line) // 2 :],
    "overwritten": lambda line: line[: len(line) // 3] + b"\0" * 40 + line[len(line) // 3 + 40 :],
}


@pytest.mark.parametrize("how", BREAK)
@pytest.mark.parametrize("source", ["one machine", "cluster"])
def test_breaking_any_one_line_is_noticed_or_changes_nothing(tmp_path, source, how):
    """Every line of a log in turn. A run Tula would use must have the numbers of the unbroken log."""
    if source == "cluster":
        events = [json.loads(line) for files in spark.find_logs([DEMO])[0] for line in spark._lines(files)]
        whole(events)
        lines = [json.dumps(e, separators=(",", ":")).encode() + b"\n" for e in events]
    else:
        lines = edited(tmp_path, whole).read_bytes().splitlines(keepends=True)
    log = tmp_path / "log"
    log.write_bytes(b"".join(lines))
    good, used = spark.collect([log]), []
    assert good.completeness == 1 and not good.problems
    for i, line in enumerate(lines):
        log.write_bytes(b"".join([*lines[:i], BREAK[how](line), *lines[i + 1 :]]))
        try:
            p = spark.collect([log])
        except ValueError as e:
            assert "application-start" in str(e)
            continue
        if p.completeness >= MIN_COMPLETENESS:
            assert p == good, line[:60]
            used.append(line)
        else:
            assert p.problems, line[:60]
    kinds = {json.loads(line)["Event"].removeprefix("SparkListener") for line in used}
    # A start says nothing the end doesn't, and only tasks and applications are counted.
    starts = {"StageSubmitted", "JobStart", "TaskStart"}
    assert not kinds & {"TaskEnd", "ApplicationStart"} if how == "repeated" else kinds <= starts


def test_a_rewritten_log_reads_the_same(tmp_path):
    """A tool that redacts a log writes its JSON with spaces, and may leave blank lines."""
    events = [json.loads(line) for line in log_file("fixture_shuffle").read_bytes().splitlines()]
    settings = events[at(events, "EnvironmentUpdate")[0]]["Spark Properties"]
    settings["spark.executor.memory"] = "7g"
    paths = [tmp_path / "compact", tmp_path / "spaced"]
    paths[0].write_text("\n".join(json.dumps(e, separators=(",", ":")) for e in events))
    paths[1].write_text("\n\n".join(json.dumps(e) for e in events))
    compact, spaced = (spark.collect([path]) for path in paths)
    assert compact == spaced and spaced.config.executor_memory_gib == 7 and not spaced.problems


def test_a_line_that_is_not_an_event_is_noticed(tmp_path):
    path = edited(tmp_path, whole)
    path.write_bytes(path.read_bytes() + b"\n\x00\x00half a line")
    p = spark.collect([path])
    assert p.completeness == 0 and "1 event(s) could not be read" in p.problems[0]


def lose_executors(*removals):
    """A change that removes executors halfway, each with (reason, share of the way through the tasks)."""

    def change(events):
        whole(events)
        times = [events[i]["Task Info"] for i in at(events, "TaskEnd")]
        first, last = min(t["Launch Time"] for t in times), max(t["Finish Time"] for t in times)
        events[-1:-1] = [
            {
                "Event": "SparkListenerExecutorRemoved",
                "Timestamp": round(first + share * (last - first)),
                "Executor ID": str(i),
                "Removed Reason": reason,
            }
            for i, (reason, share) in enumerate(removals)
        ]

    return change


@pytest.mark.parametrize(
    "reason, words",
    [
        ("Unable to create executor due to No space left on device", "no disk space left"),
        ("Container from a bad node: c_1 on host: secret. Exit status: 143. Diagnostics: ", "killed by the cluster"),
        ("Container killed by YARN for exceeding memory limits. 5.6 GB of 5.5 GB", "killed by the cluster"),
        ("The executor with id 3 exited with exit code 137(SIGKILL, possible container OOM).", "killed by the cluster"),
        ("Command exited with code 1", "the driver's log says why"),
        ("Executor for container c_1 exited because of a YARN event (e.g., preemption)", "preempted"),
        ("Remote RPC client disassociated on secret", "the driver's log says why"),
    ],
)
def test_lost_executors_are_reported_and_the_run_is_used(tmp_path, reason, words):
    """It happened, and may happen again. The reason is put in Tula's words: Spark's names hosts."""
    p = spark.collect([edited(tmp_path, lose_executors((reason, 0.5), (reason, 0.6)))])
    assert p.completeness == 1 and basis([p]) == [p]
    assert len(p.problems) == 1 and p.problems[0].startswith("2 executor(s) lost") and words in p.problems[0]
    assert "secret" not in str(p)


@pytest.mark.parametrize(
    "reason, share",
    [
        ("Executor killed by driver.", 0.5),  # dynamic allocation released it
        ("Executor decommission: spark scale down", 0.5),
        ("Container c_1 exited from explicit termination request.", 0.5),
        ("Executor Process Lost", 1.1),  # the application was closing
    ],
)
def test_a_released_executor_is_not_lost(tmp_path, reason, share):
    assert not spark.collect([edited(tmp_path, lose_executors((reason, share)))]).problems


def test_a_finished_task_lost_with_its_executor_is_not_a_repeat(tmp_path):
    """Its output went too, so Spark ends it a second time, as Resubmitted, and runs it again under a new number."""

    def change(events):
        whole(events)
        first, ends = at(events, "TaskEnd")[0], len(at(events, "TaskEnd"))
        lost, again = (json.loads(json.dumps(events[first])) for _ in range(2))
        lost["Task End Reason"] = {"Reason": "Resubmitted"}
        del lost["Task Metrics"]
        again["Task Info"]["Task ID"] = ends
        events[first + 1 : first + 1] = [lost, again]

    p = spark.collect([edited(tmp_path, change)])
    assert p.completeness == 1 and not any("repeated" in x for x in p.problems), p.problems


def test_wasted_work_is_reported(tmp_path):
    """Half the tasks ran twice: the first attempt of each failed."""

    def change(events):
        whole(events)
        ends = [events[i] for i in at(events, "TaskEnd")]
        for n, e in enumerate(ends[::2]):
            failed = json.loads(json.dumps(e)) | {"Task End Reason": {"Reason": "ExceptionFailure"}}
            failed["Task Info"]["Task ID"] = len(ends) + n
            events.insert(events.index(e), failed)

    p = spark.collect([edited(tmp_path, change)])
    assert p.completeness == 1 and len(p.problems) == 1
    assert "of the task time went to attempts that failed or were killed" in p.problems[0]


@pytest.mark.parametrize(
    "keep, words",
    [
        ({1: "", 3: ""}, "part 2 of this rolling log is missing"),
        ({2: "", 3: ""}, "part 1 of this rolling log is missing"),
        ({2: ".compact", 3: ""}, "Spark compacted this log"),
        ({}, "this rolling log has no events file"),
    ],
)
def test_a_rolling_log_with_parts_gone_is_skipped(tmp_path, keep, words):
    """Compaction, off by default, drops the events of finished jobs: the runtime stays and the work vanishes."""
    lines = edited(tmp_path, whole).read_bytes().splitlines(keepends=True)
    folder = tmp_path / "eventlog_v2_app"
    folder.mkdir()
    for n, suffix in keep.items():
        (folder / f"events_{n}_app{suffix}").write_bytes(b"".join(lines[(n - 1) * 20 : n * 20]))
    logs, skipped = spark.find_logs([folder])
    assert not logs and len(skipped) == 1 and words in skipped[0][1]


def test_a_setting_tula_cannot_read_is_named(tmp_path):
    """Databricks allows shuffle partitions of auto."""

    def change(events):
        events[at(events, "EnvironmentUpdate")[0]]["Spark Properties"]["spark.sql.shuffle.partitions"] = "auto"

    with pytest.raises(ValueError, match="unreadable setting spark.sql.shuffle.partitions = 'auto'"):
        spark.collect([edited(tmp_path, change)])


def test_a_run_with_no_finished_stage_is_read(tmp_path):
    """Its driver failed while the first stage ran, and Spark still wrote the end."""

    def change(events):
        whole(events)
        lose = {"StageCompleted", "JobEnd"}
        events[:] = [e for e in events if e["Event"].removeprefix("SparkListener") not in lose]

    p = spark.collect([edited(tmp_path, change)])
    assert p.completeness == 0 and p.slot_time == {}


def test_why_a_stage_failed_is_not_repeated(tmp_path):
    """Spark's reason can name hosts, and the message of an exception can hold data."""

    def change(events):
        info = events[at(events, "StageCompleted")[0]]["Stage Info"]
        info["Failure Reason"] = "Job aborted: Failed to connect to ip-10-0-1-23.secret.internal/10.0.1.23:7337"

    p = spark.collect([edited(tmp_path, change)])
    assert any(x.endswith("failed") for x in p.problems) and "secret" not in str(p) and "10.0.1.23" not in str(p)


def test_a_folder_the_user_names_is_read_whatever_its_name(tmp_path):
    """Hidden files inside a folder are left out, such as a file manager's."""
    log = log_file("fixture_shuffle").read_bytes()
    hidden = tmp_path / ".logs"
    hidden.mkdir()
    for name in ("app-1", ".app-2"):
        (hidden / name).write_bytes(log)
    assert spark.find_logs([hidden]) == ([[hidden / "app-1"]], [])


def test_a_folder_that_cannot_be_opened_does_not_stop_the_others(tmp_path):
    (tmp_path / "app-1").write_bytes(log_file("fixture_shuffle").read_bytes())
    closed = tmp_path / "closed"
    closed.mkdir(mode=0o000)
    logs, skipped = spark.find_logs([tmp_path])
    closed.chmod(0o700)
    assert logs == [[tmp_path / "app-1"]] and skipped == [(closed, "Permission denied")]
