"""Opening historical SQLite files must not rewrite or relabel unsupported data."""

import hashlib
import sqlite3
from importlib.metadata import version

import pytest
from typer.testing import CliRunner

from tula import store
from tula.cli import app


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_cli_version_matches_package_metadata():
    result = CliRunner().invoke(app, ["--version"])
    assert result.exit_code == 0 and result.output.strip() == version("tula")


def test_current_history_is_supported_without_a_schema_write(tmp_path):
    path = tmp_path / "current.db"
    with store.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 2
        db.execute(
            "INSERT INTO runs (app_id, job, started_at, runtime_s, config, config_hash, "
            "completeness, profile, profile_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("historical", "job", "2026-01-01", 1, "{}", "hash", 1, "{}", "v1"),
        )
    before = digest(path)
    with store.connect(path, readonly=True) as db:
        assert db.execute("SELECT app_id FROM runs").fetchone() == ("historical",)
    assert digest(path) == before
    with store.connect(path) as db:
        assert db.execute("SELECT app_id FROM runs").fetchone() == ("historical",)
    assert digest(path) == before


@pytest.mark.parametrize(
    "damage, reason",
    [
        ("PRAGMA user_version = 1; DROP TABLE predictions;", "version 1"),
        ("ALTER TABLE predictions DROP COLUMN cost_current;", "predictions columns"),
        ("DROP INDEX one_open_prediction;", "predictions indexes"),
        ("CREATE UNIQUE INDEX unexpected_unique ON runs(job);", "runs indexes"),
        ("CREATE TRIGGER erase_history AFTER INSERT ON runs BEGIN DELETE FROM predictions; END;", "unexpected trigger"),
        ("PRAGMA user_version = 3;", "version 3"),
    ],
)
def test_unsupported_history_is_refused_unchanged(tmp_path, damage, reason):
    path = tmp_path / "old.db"
    with store.connect(path) as db:
        db.execute(
            "INSERT INTO runs (app_id, job, started_at, runtime_s, config, config_hash, "
            "completeness, profile, profile_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("historical", "job", "2026-01-01", 1, "{}", "hash", 1, "{}", "v1"),
        )
    with sqlite3.connect(path) as db:
        db.executescript(damage)
    before = digest(path)
    for readonly in (True, False):
        with pytest.raises(store.UnsupportedSchemaError, match=reason):
            store.connect(path, readonly=readonly)
        assert digest(path) == before
    result = CliRunner().invoke(app, ["accuracy", "--db", str(path)])
    assert result.exit_code == 1
    assert "reingest event logs into a new --db path" in result.output
    assert digest(path) == before
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT app_id FROM runs").fetchone() == ("historical",)


def test_missing_readonly_history_is_not_created(tmp_path):
    path = tmp_path / "missing.db"
    with pytest.raises(sqlite3.OperationalError):
        store.connect(path, readonly=True)
    assert not path.exists()
