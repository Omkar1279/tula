"""The history: what is stored, that reading a log again changes nothing, and that no other file is ever touched."""

import sqlite3
import subprocess
import sys

import pytest
from msgspec.structs import replace

from samples import day, event_log, p, suggest
from tula import spark, store
from tula.store import UnsupportedSchemaError


@pytest.fixture
def path(tmp_path):
    return tmp_path / "folder/history.db"


def test_a_run_is_stored_once_and_comes_back_whole(path):
    with store.connect(path) as db:
        assert store.add_run(db, p) and not store.add_run(db, p)
        before = path.read_bytes()
        assert not store.add_run(db, replace(p, runtime_s=1.0)) and store.runs(db) == [p]
    assert path.read_bytes() == before


def test_runs_come_in_start_order_by_job(path):
    db = store.connect(path)

    def run(n, job):
        return replace(p, app_id=str(n), started_at=day(n), job=job)

    for r in (run(3, "b"), run(1, "a"), run(2, "a")):
        store.add_run(db, r)
    assert [r.app_id for r in store.runs(db)] == ["1", "2", "3"] and [r.app_id for r in store.runs(db, job="a")] == [
        "1",
        "2",
    ]
    assert store.jobs(db) == ["b", "a"]


def test_naming_the_machine_type_later_adds_it(path):
    """No log records it, so a run can be read before anyone says."""
    db, typed = store.connect(path), p.with_config(instance_type="m5.xlarge")
    store.add_run(db, p)
    assert not store.add_run(db, typed) and store.runs(db) == [typed]
    assert not store.add_run(db, p) and store.runs(db) == [typed]  # reading it again without one keeps it


def test_a_finished_log_replaces_one_that_was_cut_short(path, tmp_path):
    db = store.connect(path)
    cut, whole = (spark.collect([event_log(tmp_path / "log", end=end)]) for end in (False, True))
    store.add_run(db, cut.with_config(instance_type="m5.xlarge"))
    store.add_run(db, whole)
    (stored,) = store.runs(db)
    assert stored.ending == "finished" and stored.config.instance_type == "m5.xlarge"
    store.add_run(db, cut)
    assert store.runs(db) == [stored]


def test_suggestions_come_back_as_made_oldest_first(path):
    db = store.connect(path)
    first, second = suggest(p, 1), suggest(p, 2)
    for d in (second, first):
        store.add_prediction(db, d)
    assert store.predictions(db, first.job) == [first, second] and store.predictions(db, "another") == []


def test_reading_needs_a_file_and_cannot_write(path):
    with pytest.raises(sqlite3.OperationalError):
        store.connect(path, "read")
    assert not path.parent.exists()
    store.connect(path).close()
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        store.add_run(store.connect(path, "read"), p)


def test_trying_leaves_no_trace(path):
    """With no history yet, and with one."""
    store.add_run(store.connect(path, "try"), p)
    assert not path.parent.exists()
    store.connect(path).close()
    before = path.read_bytes()
    store.add_run(db := store.connect(path, "try"), p)
    assert store.runs(db) == [p] and path.read_bytes() == before


OTHERS = {
    "an older history": "CREATE TABLE runs (app_id TEXT); PRAGMA user_version = 3;",
    "a newer history": store._DDL + "PRAGMA user_version = 99;",
    "one more column": store._DDL + "ALTER TABLE runs ADD COLUMN note TEXT;",
    "a trigger": store._DDL + "CREATE TRIGGER t AFTER INSERT ON runs BEGIN DELETE FROM runs; END;",
    "a missing index": store._DDL + "DROP INDEX runs_by_job;",
    "another program's database": "CREATE TABLE mine (x);",
}


@pytest.mark.parametrize("mode", ["write", "read", "try"])
@pytest.mark.parametrize("other", OTHERS)
def test_a_file_that_is_not_this_versions_history_is_refused_unchanged(path, other, mode):
    path.parent.mkdir()
    path.touch()
    db = sqlite3.connect(path)
    db.executescript(OTHERS[other])
    db.close()
    before = path.read_bytes()
    with pytest.raises(UnsupportedSchemaError, match="was not changed"):
        store.connect(path, mode)
    assert path.read_bytes() == before


def test_a_file_that_is_no_database_is_refused_unchanged(path):
    path.parent.mkdir()
    path.write_text("my notes, which are long enough to not look like an empty database" * 9)
    with pytest.raises(UnsupportedSchemaError, match="not a Tula history"):
        store.connect(path)
    assert path.read_text().startswith("my notes")


def test_a_file_in_which_nothing_was_made_yet_becomes_the_history(path):
    """Tula was killed right after the file appeared, or someone made an empty one."""
    path.parent.mkdir()
    path.touch()
    for mode in ("read", "try"):
        assert store.jobs(store.connect(path, mode)) == [] and path.read_bytes() == b""
    assert store.add_run(store.connect(path), p) and store.runs(store.connect(path, "read")) == [p]


@pytest.mark.parametrize("mode", ["write", "read", "try"])
def test_a_history_is_whole_again_after_tula_was_killed_while_writing(path, mode):
    """SQLite leaves a journal beside the file, and undoes the half write with it. Without synchronous writes the
    journal counts from its first byte, as it does when Tula is killed while it commits.
    """
    store.add_run(store.connect(path), p)
    script = (
        "import os, sqlite3, sys; db = sqlite3.connect(sys.argv[1]); db.execute('PRAGMA synchronous = OFF');"
        "db.execute('DELETE FROM runs'); os._exit(9)"
    )
    subprocess.run([sys.executable, "-c", script, str(path)], check=False)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True).execute("SELECT * FROM runs")
    assert store.runs(store.connect(path, mode)) == [p]


def test_the_last_choice_for_a_job_is_kept(path):
    db = store.connect(path)
    store.choose(db, "daily", "sla", "60"), store.choose(db, "daily", "sla", "90")
    assert store.choice(db, "daily", "sla") == "90" and store.choice(db, "daily", "retry") == ""
    before = path.read_bytes()
    store.choose(db, "daily", "sla", "90")
    assert path.read_bytes() == before


def test_the_folder_tula_makes_is_for_its_user_alone(tmp_path):
    """The history holds job names, and a cluster's edge node has other users."""
    store.connect(tmp_path / "new/history.db").close()
    assert (tmp_path / "new").stat().st_mode & 0o777 == 0o700
