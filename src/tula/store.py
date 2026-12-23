"""The history: one SQLite file. A run is stored once and never changed; a prediction is checked once, by the first
run with its job and config to start after it and before a newer prediction for them was made."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import msgspec
from msgspec.structs import replace

from .runtime import MIN_COMPLETENESS, conditions
from .schema import Prediction, WorkloadProfile

VERSION = 3  # of the tables below; raise it with any change to them
_DDL = f"""
CREATE TABLE IF NOT EXISTS runs (
  app_id          TEXT PRIMARY KEY,  -- Spark application id
  job             TEXT NOT NULL,     -- spark.app.name
  started_at      TEXT NOT NULL,     -- ISO 8601
  runtime_s       REAL NOT NULL,
  config          TEXT NOT NULL,     -- Config, JSON
  config_hash     TEXT NOT NULL,
  input_bytes     INTEGER,
  completeness    REAL NOT NULL,     -- 0..1; below the threshold, not used for prediction
  spark_version   TEXT,
  profile         TEXT NOT NULL,     -- WorkloadProfile, JSON
  profile_version TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS runs_by_job ON runs (job, started_at);
CREATE TABLE IF NOT EXISTS predictions (
  id               TEXT PRIMARY KEY,
  job              TEXT NOT NULL,
  created_at       TEXT NOT NULL,           -- ISO 8601: a run that started later can be its trial
  config_hash      TEXT NOT NULL,
  prediction       TEXT NOT NULL,           -- Prediction as made, JSON; the columns below are what became of it
  status           TEXT NOT NULL DEFAULT 'open',
  scored_app_id    TEXT REFERENCES runs (app_id),
  actual_runtime_s REAL,
  conditions       TEXT NOT NULL DEFAULT '[]'  -- JSON list
);
CREATE INDEX IF NOT EXISTS predictions_by_job ON predictions (job, config_hash, status);
CREATE UNIQUE INDEX IF NOT EXISTS one_open_prediction ON predictions (job, config_hash) WHERE status = 'open';
PRAGMA user_version = {VERSION};
"""


class UnsupportedSchemaError(ValueError):
    """An existing history cannot be used without an explicit migration."""


def _unsupported(path, problem: str) -> UnsupportedSchemaError:
    return UnsupportedSchemaError(
        f"unsupported Tula history schema at {path} ({problem}). "
        "The file was not changed. Keep it as a backup and reingest event logs into a new --db path."
    )


def _columns(con: sqlite3.Connection, table: str) -> list[tuple]:
    """Each column's name, type, NOT NULL flag, primary-key position and hidden flag."""
    return [(r[1], r[2], r[3], r[5], r[6]) for r in con.execute(f"PRAGMA table_xinfo({table})")]


def _foreign_keys(con: sqlite3.Connection, table: str) -> list[tuple]:
    return con.execute(f"PRAGMA foreign_key_list({table})").fetchall()


def _indexes(con: sqlite3.Connection, table: str) -> dict[str, tuple]:
    """Each index by name: its unique, origin and partial flags, its columns and its SQL."""
    indexes = {}
    for r in con.execute(f"PRAGMA index_list({table})"):
        name = r[1]
        columns = tuple(x[2] for x in con.execute(f'PRAGMA index_info("{name}")'))
        sql = con.execute("SELECT sql FROM sqlite_master WHERE type = 'index' AND name = ?", (name,)).fetchone()[0]
        indexes[name] = (r[2], r[3], r[4], columns, sql)
    return indexes


def _check_schema(db: sqlite3.Connection, path) -> None:
    """Check an existing file without changing its schema or version."""
    found = db.execute("PRAGMA user_version").fetchone()[0]
    if found != VERSION:
        raise _unsupported(path, f"version {found}; expected {VERSION}")
    expected = sqlite3.connect(":memory:")
    try:
        expected.executescript(_DDL)
        for table in ("runs", "predictions"):
            if _columns(db, table) != _columns(expected, table):
                raise _unsupported(path, f"{table} columns differ from version {VERSION}")
            if _foreign_keys(db, table) != _foreign_keys(expected, table):
                raise _unsupported(path, f"{table} foreign keys differ from version {VERSION}")
        if db.execute("SELECT 1 FROM sqlite_master WHERE type = 'trigger' LIMIT 1").fetchone():
            raise _unsupported(path, "unexpected trigger")
        for table in ("runs", "predictions"):
            if _indexes(db, table) != _indexes(expected, table):
                raise _unsupported(path, f"{table} indexes differ from version {VERSION}")
    finally:
        expected.close()


def connect(path, readonly: bool = False) -> sqlite3.Connection:
    """Create a new history or open a verified history without altering its schema.

    Read-only opens never create a file. Existing unsupported files are refused before any write.
    """
    path = Path(path)
    if path.exists() or readonly:
        check = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            _check_schema(check, path)
        finally:
            check.close()
        if readonly:
            return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        db = sqlite3.connect(path)
        try:
            _check_schema(db, path)
        except BaseException:
            db.close()
            raise
        return db
    db = sqlite3.connect(path)
    try:
        db.executescript(_DDL)
    except BaseException:
        db.close()
        raise
    return db


_json = lambda x: msgspec.json.encode(x).decode()


_COLUMNS = "d.prediction, d.status, d.scored_app_id, d.actual_runtime_s, d.conditions"


def _prediction(made: str, status: str, checked_by: str | None, actual_s: float | None, changes: str) -> Prediction:
    """A row of _COLUMNS as the prediction made and what became of it."""
    prediction = msgspec.json.decode(made, type=Prediction)
    return replace(
        prediction, status=status, checked_by=checked_by, actual_s=actual_s, changes=msgspec.json.decode(changes)
    )


def trial_of(db: sqlite3.Connection, p: WorkloadProfile) -> Prediction | None:
    """The prediction run p is a trial of: the latest with its job and config made before it started (the later stored
    on a tie), so a newer prediction never takes a run already started."""
    row = db.execute(
        f"SELECT {_COLUMNS} FROM predictions d WHERE d.job = ? AND d.config_hash = ? AND d.created_at < ? "
        "ORDER BY d.created_at DESC, d.rowid DESC LIMIT 1",
        (p.job, p.config.hash(), p.started_at),
    ).fetchone()
    return row and _prediction(*row)


def add_run(db: sqlite3.Connection, p: WorkloadProfile) -> bool:
    """Store a run and score the prediction it is a trial of (`trial_of`) when it is that prediction's first run to
    start (ties: the lower app id), whatever order the logs arrive in. An incomplete run is a failed trial: it closes
    the prediction as 'failed' with its problems, so a later successful retry can't erase the failure
    (docs/limitations.md). Returns False when the run was already stored, so ingesting twice changes nothing."""
    with db:
        cur = db.execute(
            "INSERT OR IGNORE INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                p.app_id,
                p.job,
                p.started_at,
                p.runtime_s,
                _json(p.config),
                p.config.hash(),
                int(p.input_bytes),
                p.completeness,
                p.engine_version,
                _json(p),
                p.schema,
            ),
        )
        if not cur.rowcount:
            return False
        prediction = trial_of(db, p)
        if not prediction:
            return True
        earlier = runs(db, [prediction.checked_by]) if prediction.checked_by else []
        if earlier and (earlier[0].started_at, earlier[0].app_id) < (p.started_at, p.app_id):
            return True
        if p.completeness < MIN_COMPLETENESS:
            status, actual_s, changes = "failed", None, p.problems or [f"{p.completeness:.0%} complete"]
        else:
            basis = runs(db, prediction.based_on)
            status, actual_s = "scored", p.runtime_s
            changes = conditions(basis, p) if basis else ["basis runs missing"]
        db.execute(
            "UPDATE predictions SET status = ?, scored_app_id = ?, actual_runtime_s = ?, conditions = ? WHERE id = ?",
            (status, p.app_id, actual_s, _json(changes), prediction.id),
        )
    return True


def unscored(db: sqlite3.Connection, p: WorkloadProfile) -> str | None:
    """Why stored run p scores no prediction although one has its job and config; None when it scores one, or none
    has."""
    if d := trial_of(db, p):
        if d.checked_by == p.app_id:
            return None
        return f"prediction {d.id} was checked by {d.checked_by}, which started first"
    first = db.execute(
        "SELECT id FROM predictions WHERE job = ? AND config_hash = ? ORDER BY created_at, rowid LIMIT 1",
        (p.job, p.config.hash()),
    ).fetchone()
    return first and f"it started before prediction {first[0]} was made, so it is history, not a trial"


def add_prediction(db: sqlite3.Connection, d: Prediction) -> None:
    """Store a prediction as made now. Runs with its config that start later are its trials, until a newer one for the
    same job and config is made; the older open one is then labelled 'superseded', and a run that started before the
    newer one can still score it (`trial_of`)."""
    now, key = datetime.now(UTC).isoformat(timespec="seconds"), (d.job, d.config.hash())
    with db:
        db.execute(
            "UPDATE predictions SET status = 'superseded' WHERE job = ? AND config_hash = ? AND status = 'open'", key
        )
        db.execute(
            "INSERT INTO predictions (id, job, config_hash, created_at, prediction) VALUES (?,?,?,?,?)",
            (d.id, *key, now, _json(d)),
        )


def predictions(db: sqlite3.Connection, job: str | None = None, checked_by: str | None = None) -> list[Prediction]:
    """Stored predictions, oldest first: all of them, one job's, or the ones a run scored or closed as failed."""
    rows = db.execute(
        f"SELECT {_COLUMNS} FROM predictions d WHERE (?1 IS NULL OR job = ?1) AND (?2 IS NULL OR scored_app_id = ?2) "
        "ORDER BY created_at, rowid",
        (job, checked_by),
    )
    return [_prediction(*r) for r in rows]


def runs(db: sqlite3.Connection, ids: list[str] | None = None) -> list[WorkloadProfile]:
    """Stored runs in start order: all of them, or the ones with these app ids."""
    where = f" WHERE app_id IN ({','.join('?' * len(ids))})" if ids is not None else ""
    return [
        msgspec.json.decode(r, type=WorkloadProfile)
        for (r,) in db.execute(f"SELECT profile FROM runs{where} ORDER BY started_at", ids or ())
    ]
