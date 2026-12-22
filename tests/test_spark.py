"""Golden and edge-case tests on real Spark 3.5 and 4.x event logs (made by fixtures/make_eventlogs.py)."""

import json
import os
from pathlib import Path

import msgspec
import numpy as np
import pytest
import zstandard
from msgspec.structs import replace
from typer.testing import CliRunner

from tula import model, spark, store
from tula.cli import app

FIXTURES = Path(__file__).parent / "fixtures"
LOGS = FIXTURES / "eventlogs"


def profiles(version: str) -> dict:
    logs, skipped = spark.find_logs([LOGS / version])
    assert len(logs) == 3 and not skipped
    return {p.job: p for p in map(spark.collect, logs)}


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
    got = {job: msgspec.to_builtins(p) for job, p in profiles(version).items()}
    expected = FIXTURES / "expected" / f"{version}.json"
    if os.environ.get("TULA_REGEN"):
        expected.parent.mkdir(exist_ok=True)
        expected.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n")
    assert got == json.loads(expected.read_text())


def test_spark_versions_agree_on_the_same_jobs():
    old, new = profiles("spark35"), profiles("spark4")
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
    p = profiles("spark35")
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
    p = profiles("spark35")["fixture_shuffle"]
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
    assert "secret" not in str(p)
    with pytest.raises(ValueError, match="no complete run"):
        model.basis([p], p.job)


def test_an_aborted_trial_is_a_failed_trial(tmp_path):
    """An abort ends early, so its runtime would look fast and cheap."""
    p = replace(spark.collect([edited(tmp_path, abort)]), started_at="2999-01-01T00:00:00+00:00")
    db = store.connect(tmp_path / "tula.db")
    store.add_prediction(db, p.job, "recommend", p.config, ["x"], 1e9, 60.0, 80.0, 0.02, 0.03, {})
    store.add_run(db, p)
    assert db.execute("SELECT status, actual_runtime_s FROM predictions").fetchall() == [("failed", None)]


def test_a_gpu_run_neither_blocks_nor_checks_a_cpu_job():
    cpu = replace(spark.collect([log_file("fixture_shuffle")]), started_at="2026-01-01T00:00:00+00:00")
    extensions = {"spark": cpu.extensions["spark"] | {"gpu": True}}
    gpu = replace(cpu, app_id="gpu", started_at="2026-01-02T00:00:00+00:00", extensions=extensions)
    assert model.basis([cpu, gpu], cpu.job) == [cpu] and model.basis([gpu], cpu.job) == [gpu]
    assert model.conditions([cpu], gpu) == ["GPU"] and model.conditions([gpu], gpu) == []


def test_a_restarted_driver_is_a_run_of_its_own(tmp_path):
    """YARN restarts a crashed driver under the same application id. The first attempt keeps the plain id, so a log
    ingested before attempts were told apart is still recognised."""

    def attempt(n, crashed=False):
        def change(events):
            start = next(e for e in events if e["Event"] == "SparkListenerApplicationStart")
            start["App Attempt ID"] = str(n)
            if crashed:
                events.pop()

        return spark.collect([edited(tmp_path, change)])

    plain, first, second = spark.collect([log_file("fixture_shuffle")]), attempt(1, crashed=True), attempt(2)
    assert first.app_id == plain.app_id and second.app_id == f"{plain.app_id}_2"
    db = store.connect(tmp_path / "tula.db")
    assert store.add_run(db, first) and store.add_run(db, second) and not store.add_run(db, second)
    assert [p.app_id for p in model.basis(store.runs(db), plain.job)] == [second.app_id]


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
    ],
)
def test_a_gpu_run_gets_no_worker_count(tmp_path, setting, gpu):
    """The RAPIDS plugin moves work to a GPU, which neither the runtime model nor the prices cover. Its explain-only
    mode runs on the CPU."""

    def change(events):
        props = next(e for e in events if e["Event"] == "SparkListenerEnvironmentUpdate")["Spark Properties"]
        props["spark.plugins"] = "com.example.Other,com.nvidia.spark.SQLPlugin"
        props.update(setting)

    p = spark.collect([edited(tmp_path, change)])
    if not gpu:
        assert model.two_number(p, p.config.workers).point == p.runtime_s
        return
    with pytest.raises(ValueError, match="GPU"):
        model.two_number(p, p.config.workers)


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
    """It has to be stored, so that a trial which died at once counts as failed."""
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


def test_executor_churn_keeps_the_config_hash(tmp_path):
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


def test_ingest_stores_each_run_once(tmp_path):
    """A second import is harmless: it stores nothing, says the runs are already stored, and exits 0."""
    db, run = tmp_path / "tula.db", CliRunner().invoke
    args = ["ingest", str(LOGS), "--db", str(db), "--instance-type", "local"]
    first, second = run(app, args), run(app, args)
    lines = lambda out, word: sum(x.startswith(word + " ") for x in out.splitlines())
    assert first.exit_code == second.exit_code == 0
    assert lines(first.output, "added") == 6 and lines(second.output, "exists") == 6
    assert "6 runs added, 0 already stored, 0 skipped" in first.output
    assert "0 runs added, 6 already stored, 0 skipped" in second.output
    assert store.connect(db).execute("SELECT count(*), count(DISTINCT config_hash) FROM runs").fetchone() == (6, 1)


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
