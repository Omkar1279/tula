"""Profiles and settings, on real Spark 3.5 and 4.x event logs (made by fixtures/make_eventlogs.py)."""

import json
import os

import msgspec
import pytest
from msgspec.structs import replace

from samples import FIXTURES, allocated, edited, event_log, fixtures, log_file
from tula import spark
from tula.runtime import basis, two_number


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

        def work(p):
            return sorted((s.tasks, s.shuffle_read_bytes, s.shuffle_write_bytes) for s in p.stages)

        assert work(a) == work(b)  # stage ids differ: the versions submit the two scans in a different order
        assert a.kind == b.kind
    # Spark 4.3 reads Parquet without counting most input bytes; Tula says so instead of trusting the ratio.
    assert not any(p.problems for p in old.values())
    assert all("under-reported" in p.problems[0] for p in new.values())


def test_classes_and_skew_on_real_logs():
    p = fixtures("spark35")
    assert [p[j].kind for j in p] == ["narrow", "shuffle-heavy", "shuffle-heavy"]  # skew is under 256 MB

    def join_skew(job):
        return next(s.size_deciles[-1] / s.size_deciles[5] for s in p[job].stages if len(s.parents) == 2)

    assert join_skew("fixture_skewed") > 5 and join_skew("fixture_shuffle") < 2


@pytest.mark.parametrize(
    "largest, median, read, written, cls",
    [
        (1, 1, 2**30, 5, "narrow"),  # 0.05 shuffle bytes per input byte
        (1, 1, 2**30, 10, "shuffle-heavy"),  # exactly 0.1
        (12, 1, 10 * 2**30, 10, "skewed"),  # 12x the median, 12 GiB
        (5, 1, 10 * 2**30, 10, "shuffle-heavy"),  # 5x is not over 5x
        (5.1, 1, 10 * 2**30, 10, "skewed"),
        (4, 0.5, 10 * 2**30, 10, "skewed"),  # 8x the median, 4x the mean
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
    assert replace(p, input_bytes=100, stages=[stage]).kind == cls


def test_a_gpu_run_neither_blocks_nor_joins_a_cpu_job():
    cpu = replace(spark.collect([log_file("fixture_shuffle")]), started_at="2026-01-01T00:00:00+00:00")
    extensions = {"spark": cpu.extensions["spark"] | {"gpu": True}}
    gpu = replace(cpu, app_id="gpu", started_at="2026-01-02T00:00:00+00:00", extensions=extensions)
    assert basis([cpu, gpu]) == [cpu] and basis([gpu]) == []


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
    mode runs on the CPU. A run without the plugin can ask Spark for GPUs too.
    """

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


def test_executor_churn_keeps_the_layout(tmp_path):
    """Dynamic allocation removes idle executors and adds new ones; Config counts the most running at once."""

    def event(**e):
        return json.dumps(e, separators=(",", ":")).replace("_", " ").encode() + b"\n"

    def added(i):
        return event(
            Event="SparkListenerExecutorAdded",
            Timestamp=0,
            Executor_ID=str(i),
            Executor_Info={"Host": f"h{i % 2}", "Total_Cores": 4},
        )

    def removed(i):
        return event(Event="SparkListenerExecutorRemoved", Timestamp=0, Executor_ID=str(i))

    four = [added(i) for i in range(4)]
    lines = log_file("fixture_shuffle").read_bytes().splitlines(keepends=True)
    configs = []
    for name, executors in [("static", four), ("dynamic", four + [removed(0), removed(1), added(4), added(5)])]:
        (tmp_path / name).write_bytes(lines[0] + b"".join(executors) + b"".join(lines[1:]))
        configs.append(spark.collect([tmp_path / name], "m6i.xlarge").config)
    assert configs[0] == configs[1] and (configs[0].workers, configs[0].executors_per_node) == (2, 2)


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
    the cap, so a starting count above it comes down too.
    """
    four = [(i, "Added", -1) for i in range(4)]
    p = allocated(tmp_path, four, **{"spark.executor.instances": "1"})
    one = replace(p.config, workers=1)

    def counts(p):
        return [s for s in spark.settings(one, p).split() if "xecutors=" in s or "instances=" in s]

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


def test_the_executors_asked_for_are_kept_when_a_log_can_show_fewer(tmp_path):
    """When the run didn't finish, or dynamic allocation had a cap. A trial is recognised by them."""

    def asked(**how):
        return spark.collect([event_log(tmp_path / "log", **how)]).spark.get("asked")

    on = {"spark.dynamicAllocation.enabled": "true"}
    assert asked() is None and asked(started=2, end=False) == asked(failed=True) == 6
    assert asked(settings=on) is None and asked(settings=on | {"spark.dynamicAllocation.maxExecutors": "5"}) == 5


def test_a_trial_keeps_the_number_of_tasks(tmp_path):
    """Spark takes two settings from the cluster's size unless they are set, so a trial sets them to what its source
    had: 24 slots on 6 workers. The third such setting, spark.default.parallelism, would change jobs that use RDDs.
    """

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


@pytest.mark.parametrize(
    "name, value, words",
    [
        ("spark.sql.shuffle.partitions", "auto", "unreadable setting spark.sql.shuffle.partitions = 'auto'"),
        ("spark.executor.memory", "a lot", "unreadable Spark size 'a lot'"),
    ],
)
def test_a_setting_tula_cannot_read_is_named(tmp_path, name, value, words):
    """Databricks allows shuffle partitions of auto."""
    with pytest.raises(ValueError, match=words):
        spark.collect([event_log(tmp_path / "log", settings={name: value})])


@pytest.mark.parametrize("value", ["inf", "nan", "1e400", "9" * 400, "-1e400"])
@pytest.mark.parametrize("name", ["spark.sql.shuffle.partitions", "spark.memory.fraction", "spark.executor.memory"])
def test_a_setting_no_history_could_hold_is_refused(tmp_path, name, value):
    """JSON has no infinity: stored, it would come back as nothing and break every later answer."""
    with pytest.raises(ValueError, match="unreadable"):
        spark.collect([event_log(tmp_path / "log", settings={name: value})])


def test_a_setting_can_be_as_large_as_spark_allows(tmp_path):
    p = spark.collect([event_log(tmp_path / "log", settings={"spark.sql.files.maxPartitionBytes": str(2**63 - 1)})])
    assert p.config.input_split_bytes == 2**63


def test_a_name_can_not_give_the_terminal_orders(tmp_path):
    """The report prints the job's name, also in a command to copy."""

    def named(name):
        return spark.collect([event_log(tmp_path / "log", job=name)]).job

    assert named("daily\x1b[2K\nKeep 1 worker\u202e") == "daily\ufffd[2K\ufffdKeep 1 worker\ufffd"
    assert named("Täglich\u00a0日次\u3000job (v2)") == "Täglich\u00a0日次\u3000job (v2)"
