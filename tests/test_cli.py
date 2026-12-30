"""The command as people use it: what it prints for each answer, what it stores, and its exit codes. Every answer's
wording is in fixtures/expected/answers.txt: set TULA_REGEN=1 after a deliberate change and review the diff.

The runs are built to order (samples.event_log): 60 s on 6 workers and 68 s on 5, where the cost limit is 70 s.
"""

import os
import re
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from msgspec.structs import replace
from typer.testing import CliRunner

from samples import FIXTURES, LOGS, event_log
from tula import spark, store
from tula.cli import app, seconds, share

DEMO = Path(__file__).parents[1] / "examples/demo/logs/baseline"


def later(minutes):
    return (datetime.now(UTC) + timedelta(minutes=minutes)).isoformat(timespec="seconds")


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """An empty home folder and an empty working folder, so no test can meet a real history or tula.toml."""
    for name in ("home", "work"):
        (tmp_path / name).mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path / "work")
    return tmp_path / "home"


def tula(*args, code=0) -> str:
    result = CliRunner().invoke(app, [str(a) for a in args])
    assert result.exit_code == code, result.output
    return result.output


def log(name, workers=6, minutes=None, **how) -> Path:
    """A log in the working folder. `minutes` from now is when the run started; none: in January."""
    start = {} if minutes is None else {"start": later(minutes)}
    return event_log(Path(name), workers=workers, app=name, **start, **how)


def test_a_first_log_needs_no_settings(home):
    """An empty home folder, no tula.toml and the demo's first log."""
    out = tula(DEMO)
    assert out.startswith(
        "grid_shuffle: 45 s on 6 workers. Task slots were busy 70% of the time.\n"
        "Biggest waste: driver working alone, 11%.\n\n"
        "Try 5 workers: about 48–50 s, 6–9% cheaper.\nIt saves money if the run takes under 52.7 s.\n"
    )
    assert "3. Then run: tula <the new log>\n" in out and "$" not in out
    assert out.endswith("Saved in ~/.tula/history.db\n") and (home / ".tula/history.db").exists()


def test_the_runtime_is_fixed_time_plus_work_over_workers():
    """The worked example of docs/model.md: 352 task-seconds on 4 slots a worker."""
    assert "runtime       30.5 s + 88.1 s / workers" in tula(DEMO, "--explain")


def test_a_dry_run_answers_and_leaves_no_file(home):
    out = tula(DEMO, "--dry-run")
    assert "Try 5 workers" in out and out.endswith("Dry run: nothing was saved.\n") and not list(home.iterdir())
    assert tula() == tula("--dry-run") and "No runs yet" in tula() and not list(home.iterdir())


ANSWERS = [
    ("A first log. The driver's part comes first, because it is over 30%", [["before"]]),
    ("A trial under the limit, by less than 6%", [["before"], ["kept"]]),
    ("A trial that cost more", [["before"], ["dearer"]]),
    ("The failed step isn't suggested again", [["before"], ["dearer"], ["next"]]),
    ("Unless you ask", [["before"], ["dearer"], ["--job", "daily", "--retry"]]),
    ("Nor is one whose log had no end", [["before"], ["cut"], ["next"]]),
    (
        "Nor is one that missed the deadline. This is also how the numbers were made",
        [["before", "--sla", "68.5s", "--margin", "0"], ["late"], ["next", "--explain"]],
    ),
    ("A trial that failed", [["before"], ["failed"]]),
    ("A trial whose log has no end", [["before"], ["cut"]]),
    ("A trial with a damaged log", [["before"], ["damaged"]]),
    ("A trial that ran with other settings too", [["before"], ["changed"]]),
    ("A trial with 10% more data, between the limits", [["before"], ["bigger"]]),
    ("A trial with 10% more data that is cheaper either way", [["before"], ["bigger, fast"]]),
    ("A trial whose log has no input size", [["before"], ["no input"]]),
    ("A step whose tasks may not fit in memory", [["spilled"]]),
    ("A step that may cost more or less", [["cold"]]),
    ("A run of hours, in dollars", [["long", "--instance-type", "m5.xlarge"]]),
    ("A deadline the step can't be sure to meet", [["before", "--sla", "80s"]]),
    ("A deadline, a machine type and its price", [["before", "--sla", "2m", "--instance-type", "m5.xlarge"]]),
    ("A trial that missed the deadline", [["before", "--sla", "68.5s", "--margin", "0"], ["late"]]),
    (
        "And then the deadline is raised",
        [["before", "--sla", "68.5s", "--margin", "0"], ["late"], ["--job", "daily", "--sla", "2h"]],
    ),
    ("A machine type without a price", [["before", "--instance-type", "laptop"]]),
    ("The smallest cluster", [["two"]]),
    ("The smallest cluster on a platform that is known", [["two", "--instance-type", "n2-standard-4"]]),
    ("A run on AWS can go down to one worker, if that is cheaper", [["two", "--instance-type", "m5.xlarge"]]),
    ("A run that failed", [["broken"]]),
    ("A run that failed after one that didn't", [["before"], ["broken"]]),
    ("A run Tula doesn't support", [["cpus"]]),
    ("Dynamic allocation", [["dynamic"]]),
    ("A run at the suggested count that was already over", [["before"], ["earlier"]]),
    ("A run whose tasks don't fit its slots", [["squeezed"]]),
    ("Several jobs at once", [["before", "other", "broken"]]),
    ("Several jobs at once: a trial, a run that failed, and a job to try", [["before"], ["dearer", "crash", "other"]]),
    ("How the numbers were made", [["before", "--explain", "--dry-run"]]),
    ("The record", [["before"], ["dearer"], ["other"], []]),
    ("The record of a trial whose log had no end", [["before"], ["cut"], []]),
    ("The record of a step that took four trials", [["before"], ["bigger", "changed", "damaged", "failed"], []]),
]


def answers(folder: Path) -> str:
    log("before")
    log("two", 2)
    log("next", 6, 9)
    log("kept", 5, 5)
    log("dearer", 5, 5, alone_s=30)
    log("late", 5, 5, alone_s=21)
    log("failed", 5, 8, failed=True)
    log("cut", 5, 5, end=False)
    whole = log("damaged", 5, 7).read_text().splitlines(keepends=True)
    Path("damaged").write_text("".join(whole[:50] + whole[60:]))
    log("changed", 5, 6, settings={"spark.executor.memory": "4g"}, spark_version="4.1.0")
    log("bigger", 5, 5, alone_s=24, input_mb=26_400)
    log("bigger, fast", 5, 5, input_mb=26_400)
    log("no input", 5, 5, input_mb=0)
    # a task for each slot, so 5 workers get bigger ones
    log("spilled", tasks=[(0, 10)] * 24, input_mb=2_400, spilled=1)
    log("cold", alone_s=0, tasks=[(0, 10)] * 24 + [(n, n + 4) for n in (10, 14, 18, 22) for _ in range(24)])
    log("long", alone_s=36_000)
    log("squeezed", tasks=[(0, 4)] * 240)  # ten tasks at once on each slot
    log("crash", job="monthly", failed=True)
    log("broken", start="2026-01-02T00:00:00+00:00", failed=True)
    log("earlier", 5, start="2026-01-02T00:00:00+00:00", alone_s=30)
    log("cpus", settings={"spark.task.cpus": "2"})
    log("dynamic", settings={"spark.dynamicAllocation.enabled": "true"})
    log("other", 4, job="weekly")
    text = ""
    for n, (title, calls) in enumerate(ANSWERS):
        db = f"{n}.db"
        for call in calls:
            printed = tula(*call, "--db", db)
        shown = " ".join(["tula", *(f"'{x}'" if " " in x else x for x in calls[-1])])
        text += f"## {title}\n\n$ {shown}\n{printed.replace(f' --db {db}', '').replace(db, 'the history')}\n"
    return re.sub(r"\d{4}-\d\d-\d\d(?=  | and)", "<today>", text)


def test_every_answer_reads_as_expected(tmp_path):
    got, path = answers(tmp_path), FIXTURES / "expected/answers.txt"
    if os.environ.get("TULA_REGEN"):
        path.write_text(got)
    assert got == path.read_text() and "secret" not in got


def test_reading_a_log_again_stores_nothing_and_answers_again():
    log("before"), log("kept", 5, 5)
    tula("before")
    first, history = tula("kept"), Path(os.environ["HOME"], ".tula/history.db")
    stored = history.read_bytes()
    assert tula("kept") == first and history.read_bytes() == stored
    assert "Keep 5 workers: the run took 68.0 s, under the 70.0 s limit, and cost 3% less than on 6." in first


def test_naming_the_machine_type_on_a_second_read_adds_dollars():
    """As the first answer says to. The trial already saved keeps its limit, since a price doesn't change it."""
    log("before"), log("kept", 5, 5)
    assert "For dollars, add --instance-type." in tula("before")
    out = tula("before", "--instance-type", "m5.xlarge")
    assert "3% cheaper ($0.0272 a run instead of $0.0280)" in out and "Prices: AWS list prices" in out
    with store.connect("~/.tula/history.db", "read") as db:
        assert len(store.runs(db)) == 1 and all(round(d.break_even_s, 6) == 70 for d in store.predictions(db, "daily"))
    # the trial's log doesn't name one, and is billed like its baseline
    assert "and cost 3% less than on 6 ($0.0272 instead of $0.0280)." in tula("kept")
    assert "$" in tula("--job", "daily") and "Prices: AWS" in tula("--job", "daily")


def test_the_machine_type_can_be_named_without_the_log():
    log("before")
    tula("before")
    assert "Prices: AWS list prices" in tula("--job", "daily", "--instance-type", "m5.xlarge")
    assert "Prices: AWS list prices" in tula("--job", "daily")


def test_the_settings_can_name_the_machine_types():
    """One for every job, or one job's own."""
    log("before"), log("other", 4, job="weekly")
    Path("tula.toml").write_text('instance_type = "m5.xlarge"\n[jobs.weekly]\ninstance_type = "n2-standard-4"\n')
    assert "Prices: AWS list prices" in tula("before") and "Prices: Google Cloud list prices" in tula("other")


def test_a_deadline_is_kept_until_it_is_changed_or_dropped():
    log("before"), Path("tula.toml").write_text("[jobs.daily]\nsla_s = 7200\n")

    def shown(*args):
        return next(x for x in tula("--job", "daily", *args).splitlines() if "eadline" in x)

    assert "from your settings" in next(x for x in tula("before").splitlines() if "eadline" in x)
    assert shown("--sla", "3h").startswith("Deadline: 180 min, from --sla")
    Path("tula.toml").unlink()
    assert shown().startswith("Deadline: 180 min, the last one you gave (--sla none drops it)")
    assert shown("--sla", "none").startswith("No deadline") and shown().startswith("No deadline")


def test_a_deadline_given_with_the_trials_log_is_for_the_next_step():
    log("before"), log("kept", 5, 5)
    tula("before")
    out = tula("kept", "--sla", "50s")
    assert out.startswith("Keep 5 workers: ") and "the job already takes longer than your 50 s deadline" in out


def test_a_deadline_is_kept_when_it_ruled_the_step_out():
    log("before")
    assert "over your 80 s deadline" in tula("before", "--sla", "80s")
    assert "over your 80 s deadline" in tula("before")


def test_a_step_tried_again_is_a_new_suggestion_and_one_still_open_is_not():
    """A run tests only what was suggested before it started, so --retry has to suggest the step anew."""
    log("before"), log("changed", 5, 5, settings={"spark.executor.memory": "4g"}), log("dearer", 5, 5, alone_s=30)

    def saved(db):
        return len(store.predictions(store.connect(db, "read"), "daily"))

    for name in ("before", "changed", "before"):
        tula(name, "--db", "open.db")
    assert saved("open.db") == 1
    tula("before", "--db", "failed.db"), tula("dearer", "--db", "failed.db")
    assert saved("failed.db") == 1
    assert "Try 5 workers" in tula("--job", "daily", "--retry", "--db", "failed.db") and saved("failed.db") == 2


def test_a_change_accepted_with_retry_stays_accepted():
    """The new memory setting makes the run a new start, whether or not a step follows."""
    log("before"), log("changed", 5, 5, alone_s=0, settings={"spark.executor.memory": "4g"})
    tula("before")
    assert "start from this run: tula --job daily --retry" in tula("changed")
    assert "Keep 5 workers: 4 would" in tula("--job", "daily", "--retry")
    assert "Keep 5 workers: 4 would" in tula("--job", "daily") and "can't tell" in tula()


def test_a_trial_that_changed_and_failed_or_read_nothing_is_still_reported():
    log("before"), log("both", 5, 5, settings={"spark.executor.memory": "4g"}, failed=True)
    log("no input", 5, 6, settings={"spark.executor.memory": "4g"}, input_mb=0)
    tula("before")
    for name in ("both", "no input"):
        assert "Can't tell yet: the run on 5 also changed its executor memory" in tula(name)


def test_data_that_grew_is_compared_with_runs_on_as_much():
    """60 s until the data doubled, and 140 s since. The trial then takes 148 s, which is 9% cheaper."""
    for n in range(1, 4):
        log(f"small {n}", start=f"2026-01-0{n}T00:00:00+00:00")
    log("grown", start="2026-02-01T00:00:00+00:00", alone_s=100, input_mb=48_000)
    log("kept", 5, 5, alone_s=100, input_mb=48_000)
    tula("small 1", "small 2", "small 3")
    assert "the job already takes longer than your 120 s deadline" in tula("grown", "--sla", "2m")
    tula("--job", "daily", "--sla", "none")
    assert "Keep 5 workers: the run took 148.0 s" in tula("kept")


def test_naming_a_machine_type_later_changes_no_verdict():
    log("before"), log("dearer", 5, 5, alone_s=30), log("next", 6, 9)
    tula("before")
    assert tula("dearer", "--instance-type", "m5.xlarge").startswith("Go back to 6 workers")
    assert "Keep 6 workers: 5 was tried on" in tula("next", "--instance-type", "r5.xlarge")
    assert "went back" in tula()


def test_a_history_that_cannot_be_written_is_said(home):
    log("before"), log("kept", 5, 5)
    tula("before")
    history = home / ".tula/history.db"
    history.chmod(0o400)
    assert "can't use the history: attempt to write a readonly database" in tula("kept", code=1)
    assert "Keep 5 workers" in tula("kept", "--dry-run")


def test_a_closed_folder_is_said():
    """In words that depend on the Python version. So is a history that can't be read."""
    log("before"), Path("closed").mkdir(mode=0o000), Path("locked").touch(mode=0o000)
    Path("tula.toml").write_text('db = "locked"\n')
    said = [tula("before", option, "closed/file", code=1) for option in ("--config", "--db")]
    Path("closed").chmod(0o700)
    assert all("closed/file" in out for out in said)
    assert "can't open the history locked: " in tula("before", code=1)


def test_a_run_another_collector_read_is_answered_too():
    """A plugin fills in only the profile's own fields."""
    p = replace(spark.collect([log("before")]), extensions={}, slot_time={})
    store.add_run(store.connect(Path.home() / "history.db"), p)
    out = tula("--job", "daily", "--db", "~/history.db", "--explain")
    assert out.startswith("daily: 60 s on 6 workers.\n\nTry 5 workers: about 68 s, 3% cheaper.")


def test_a_pipe_that_closes_early_is_no_error():
    """As in tula LOGS | head -1. Only the message is left out: the trial was saved before it."""
    log("before")
    command = [sys.executable, "-c", "from tula.cli import app; app()", "before"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        process.stdout.close()
        assert process.stderr.read() == b""
    assert "Try 5 workers" in tula("before")


def test_several_jobs_save_no_trial_and_one_named_does():
    log("before"), log("other", 5, job="weekly report")
    out = tula(".")
    assert "daily: 60 s on 6 workers. Try 5 workers" in out and "No trial was saved." in out

    def suggested():
        return [
            job for job in ("daily", "weekly report") if store.predictions(store.connect("~/.tula/history.db"), job)
        ]

    assert suggested() == []
    tula("--job", "weekly report")
    assert suggested() == ["weekly report"]
    log("dearer", 4, 5, job="weekly report", alone_s=50)
    assert "tula --job 'weekly report' --retry" in tula("dearer")


def test_the_history_is_the_one_named_and_commands_repeat_it():
    log("before")
    assert "tula <the new log> --db 'my history.db'" in tula("before", "--db", "my history.db")
    Path("tula.toml").write_text('db = "team.db"\n')
    assert tula("before").endswith("Saved in team.db\n") and Path("team.db").exists()
    Path("tula.toml").rename("team.toml")
    assert "tula <the new log> --config team.toml\n" in tula("before", "--config", "team.toml")


def test_only_listed_worker_counts_are_suggested():
    log("before"), Path("tula.toml").write_text("workers = [3, 6, 12]\n")
    assert "Try 3 workers: about 100 s, 5% cheaper." in tula("before")
    Path("tula.toml").write_text("workers = [6, 12]\n")
    assert "Keep 6 workers: your settings list no smaller count" in tula("before")
    log("two", 2), Path("tula.toml").write_text('workers = [2, 3]\ninstance_type = "n2-standard-4"\n')
    assert "Keep 2 workers: this platform needs at least 2 workers." in tula("two")


def test_a_cause_of_idle_time_comes_first_from_30_percent():
    log("before", 1, alone_s=12, tasks=[(0, 28)] * 4)
    assert tula("before").startswith("Biggest waste: driver working alone, 30%. No Spark stage was running")


def test_a_cause_that_would_show_as_0_percent_is_left_out():
    log("idle", 1, alone_s=1, tasks=[(0, 199)] * 4), log("idler", 1, alone_s=1, tasks=[(0, 165)] * 4)
    assert "Biggest waste" not in tula("idle", "--db", "a.db")
    assert "Biggest waste: driver working alone, 1%." in tula("idler", "--db", "b.db")


def test_durations_and_margins_are_read_as_people_write_them():
    assert [seconds(x) for x in ("85", "85s", "2m", "2 min", "1.5h", "none")] == [85, 85, 120, 120, 5400, float("inf")]
    assert [share(x) for x in ("10%", "0.1", "0", "150%")] == [0.1, 0.1, 0, 1.5]


def test_a_failed_trial_read_with_its_whole_folder_is_old_news_after_newer_runs():
    log("before"), log("next", 6, 9)
    tula("before")
    log("dearer", 5, 5, alone_s=30)
    assert tula("dearer").startswith("Go back to 6 workers")
    assert tula(".").startswith("Biggest waste") and "Keep 6 workers: 5 was tried on" in tula(".")


@pytest.mark.parametrize(
    "args, settings, code, words",
    [
        (["nothing-here"], "", 1, "Nothing was read"),
        (["tula.toml"], "", 1, "Nothing was read"),
        (["--job", "x"], "", 1, "no runs of 'x' in ~/.tula/history.db. Its jobs: none yet"),
        (["before", "--job", "x"], "", 1, "Its jobs: daily"),
        (["before"], "worker = [2]", 1, "tula.toml: Object contains unknown field `worker`"),
        (["before"], "workers = [0]", 1, "tula.toml: Expected `int` >= 1"),
        (["before"], "workers = ", 1, "tula.toml: "),
        (["before"], "[jobs.daily]\nsla_s = 0", 1, "Expected `float` > 0"),
        (["before"], 'billing = "lifecycle"', 1, "needs cluster_overhead_s"),
        (["before"], 'prices = "aws"', 1, "its regions are aws-"),
        (["before"], 'adapter = "flink"', 1, "no adapters plugin 'flink'"),
        (["before", "--config", "typo.toml"], "", 1, "typo.toml: no such settings file"),
        (["before", "--db", "before"], "", 1, "not a Tula history"),
        (["before", "--db", "."], "", 1, "can't open the history ."),
        (["before", "--sla", "soon"], "", 2, "not a duration"),
        (["before", "--sla", "0"], "", 2, "not a duration"),
        (["before", "--margin", "2"], "", 2, "not a margin"),
    ],
)
def test_what_is_wrong_is_said(args, settings, code, words):
    log("before"), Path("tula.toml").write_text(settings)
    assert words in re.sub(r"[│\s]+", " ", tula(*args, code=code))


def test_a_log_that_cannot_be_read_does_not_stop_the_others():
    log("before"), Path("notes.txt").write_text("not a log"), Path("notes").write_text("not a log")
    out = tula("before", "notes.txt", "notes")
    assert "skipped notes.txt: not a plain or zstd event log" in out and "Try 5 workers" in out
    assert "skipped notes: not a Spark event log: no application-start event" in out


def test_the_fixture_logs_of_both_spark_versions_are_read():
    """Six real logs of three small local jobs, on one machine: there is no smaller cluster."""
    out = tula(LOGS)
    assert sum(line.startswith("fixture_") for line in out.splitlines()) == 3 and "no smaller cluster" in out


def test_the_version_and_the_help():
    assert re.fullmatch(r"\d+\.\d+\.\d+\S*\n", tula("--version"))
    plain = re.sub(r"\x1b\[[\d;]*m", "", tula("--help"))  # GitHub Actions gets it in colour
    out = re.sub(r"[│\s]+", " ", plain)
    assert all(x in out for x in ("--job", "--sla", "--retry", "--dry-run", "Without this, ~/.tula/history.db"))
