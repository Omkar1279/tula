"""What a log says once it is added up, and which logs can't be trusted."""

import json
import time

import numpy as np
import pytest

from samples import ROOT, add_jobs, allocated, at, drop, edited, event_log, fixtures, log_file, runs, whole
from tula import eventlog, spark
from tula.events import find_logs, read_lines
from tula.runtime import MIN_COMPLETENESS, basis, two_number


def abort(events):
    add_jobs(events, "JobSucceeded", "JobFailed")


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

    def ending(**how):
        return spark.collect([event_log(tmp_path / "log", **how)]).ending

    assert ending() == "finished" and ending(failed=True) == "failed"
    assert ending(end=False) == "cut" and ending(failed=True, end=False) == "failed"


def test_a_restarted_driver_is_a_run_of_its_own(tmp_path):
    """YARN restarts a crashed driver under the same application id. The first attempt
    keeps the plain id.
    """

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


def test_a_run_without_dynamic_allocation_records_none_of_it(tmp_path):
    """And there is nothing to say when no task ran."""
    assert all("executors" not in p.spark for p in fixtures("spark35").values())
    crashed = event_log(tmp_path / "log", started=2, end=False, settings={"spark.dynamicAllocation.enabled": "true"})
    assert spark.collect([crashed]).spark["executors"] == {}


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
    idle time reaches the 30% from which the report names it first.
    """
    for p in runs:
        top = max((cause for cause in p.slot_time if cause != "busy"), key=p.slot_time.get)
        assert (top == "long" and p.slot_time[top] >= 0.3) if p.job == "grid_skewed" else p.slot_time[top] < 0.3


def test_every_slot_is_idle_while_the_driver_works_alone(tmp_path):
    """20 of the 60 seconds have no stage running, and the other 40 keep every slot busy."""
    p = spark.collect([event_log(tmp_path / "log")])
    assert (p.runtime_s, p.slot_time["driver"], p.slot_time["busy"]) == (60, 0.3333, 0.6667)


def test_first_wave_warm_up_is_measured_per_core_and_skips_hot_partitions():
    """Two executors of 2 cores: each core's first task runs 10 s, later ones 3 s, so the warm-up is 4 x 7 s. A first
    task over 5x the median size is a hot partition, and too few later tasks give no estimate.
    """
    run = np.array([10, 10, 10, 10, 3, 3, 3, 3.0])
    launch, executor, size = np.array([0, 0, 0, 0, 11, 11, 11, 11.0]), np.array([0, 0, 1, 1, 0, 0, 1, 1.0]), np.ones(8)
    assert eventlog._first_wave(run, size, launch, executor, [2, 2]) == 28.0
    hot = size.copy()
    hot[0] = 50
    assert eventlog._first_wave(run, hot, launch, executor, [2, 2]) == 21.0
    assert eventlog._first_wave(run[:6], size[:6], launch[:6], executor[:6], [2, 2]) == 0.0


def lose_stage(events, position, *kinds):
    """Drop the events of these kinds of one stage: 0 for the first to complete, -1 for the last."""
    stage = events[at(events, "StageCompleted")[position]]["Stage Info"]["Stage ID"]

    def of(e):
        return e.get("Stage ID", e.get("Stage Info", {}).get("Stage ID"))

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
        events = [json.loads(line) for files in find_logs([DEMO])[0] for line in read_lines(files)]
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

    p, clean = spark.collect([edited(tmp_path, change)]), spark.collect([log_file("fixture_shuffle")])
    assert p.completeness == 1 and p.stages == clean.stages  # the failed attempts add no work to them
    assert p.problems == ["33% of the task time went to attempts that failed or were killed"]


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


@pytest.mark.parametrize("number", [2**63, -(2**63), 10**400], ids=["2^63", "-2^63", "10^400"])
@pytest.mark.parametrize(
    "kind, keys",
    [
        ("ApplicationEnd", ["Timestamp"]),
        ("TaskEnd", ["Task Info", "Finish Time"]),
        ("TaskEnd", ["Task Metrics", "Input Metrics", "Bytes Read"]),
        ("StageCompleted", ["Stage Info", "Number of Tasks"]),
        ("ExecutorAdded", ["Executor Info", "Total Cores"]),
    ],
)
def test_a_number_spark_can_not_write_is_an_unreadable_event(tmp_path, kind, keys, number):
    def change(events):
        *path, last = keys
        found = events[at(events, kind)[0]]
        for key in path:
            found = found[key]
        found[last] = number

    p = spark.collect([edited(tmp_path, change)])
    assert p.completeness == 0 and "1 event(s) could not be read" in p.problems


def test_an_event_nested_too_deeply_is_unreadable(tmp_path):
    """Each Python version has its own limit, and 3.14's is by far the highest."""
    log, levels = event_log(tmp_path / "log"), 5_000_000
    deep = b'{"Event":"SparkListenerApplicationEnd","x":' + b"[" * levels + b"]" * levels + b',"Timestamp":1}\n'
    log.write_bytes(log.read_bytes() + deep)
    p = spark.collect([log])
    assert p.completeness == 0 and "1 event(s) could not be read" in p.problems


def test_a_long_reason_for_a_lost_executor_is_searched_once():
    """Searching again from each "exit" would take minutes."""
    start = time.perf_counter()
    exits = "exit" * 250_000
    assert eventlog._why_lost(exits) == "the driver's log says why"
    assert "too much memory" in eventlog._why_lost(f"{exits} code 137")
    assert time.perf_counter() - start < 5
