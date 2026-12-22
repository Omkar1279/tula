"""The history: one SQLite file. A run is stored once and never changed; a prediction is checked once, by the first
run with its job and config to start after it and before a newer prediction for them was made."""

import math
import sqlite3
import uuid
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import msgspec

from . import model
from .schema import WorkloadProfile

_DDL = """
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
  created_at       TEXT NOT NULL,
  kind             TEXT NOT NULL,           -- 'predict' | 'recommend'
  status           TEXT NOT NULL,           -- 'open' | 'scored' | 'failed' | 'superseded': unscored, a newer one made
                                            -- (a run that started before it can still score this one)
  config           TEXT NOT NULL,           -- the configuration predicted for, JSON
  config_hash      TEXT NOT NULL,
  based_on         TEXT NOT NULL,           -- JSON list of app_ids the prediction used
  input_bytes      INTEGER,                 -- input size the prediction assumed
  tula_version     TEXT NOT NULL,           -- the model version that made it
  input_files      TEXT NOT NULL,           -- sources of the prices and constants, the estimator and, from recommend,
                                            -- the range, SLA, margin and billing basis it decided with, JSON
  runtime_p50_s    REAL,
  runtime_p95_s    REAL,
  cost             REAL,
  cost_current     REAL,                    -- predicted cost of the config the job ran with
  explanation      TEXT,
  scored_app_id    TEXT REFERENCES runs (app_id),  -- the first complete later run with this job and config
  actual_runtime_s REAL,
  actual_cost      REAL,
  conditions       TEXT                     -- what changed between the basis and the scoring run (week 5)
);
CREATE INDEX IF NOT EXISTS predictions_by_job ON predictions (job, config_hash, status);
CREATE UNIQUE INDEX IF NOT EXISTS one_open_prediction ON predictions (job, config_hash) WHERE status = 'open';
PRAGMA user_version = 2;
"""


class UnsupportedSchemaError(ValueError):
    """An existing history cannot be used without an explicit migration."""


def _check_schema(db: sqlite3.Connection, path) -> None:
    """Check an existing file without changing its schema or version."""
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version != 2:
        raise UnsupportedSchemaError(
            f"unsupported Tula history schema at {path} (version {version}; expected 2). "
            "The file was not changed. Keep it as a backup and reingest event logs into a new --db path."
        )
    expected = sqlite3.connect(":memory:")
    try:
        expected.executescript(_DDL)
        for table in ("runs", "predictions"):
            columns = lambda con, table=table: [
                (r[1], r[2], r[3], r[5], r[6]) for r in con.execute(f"PRAGMA table_xinfo({table})")
            ]
            if columns(db) != columns(expected):
                raise UnsupportedSchemaError(
                    f"unsupported Tula history schema at {path} ({table} columns differ from version 2). "
                    "The file was not changed. Keep it as a backup and reingest event logs into a new --db path."
                )
            foreign_keys = lambda con, table=table: con.execute(f"PRAGMA foreign_key_list({table})").fetchall()
            if foreign_keys(db) != foreign_keys(expected):
                raise UnsupportedSchemaError(
                    f"unsupported Tula history schema at {path} ({table} foreign keys differ from version 2). "
                    "The file was not changed. Keep it as a backup and reingest event logs into a new --db path."
                )
        if db.execute("SELECT 1 FROM sqlite_master WHERE type = 'trigger' LIMIT 1").fetchone():
            raise UnsupportedSchemaError(
                f"unsupported Tula history schema at {path} (unexpected trigger). "
                "The file was not changed. Keep it as a backup and reingest event logs into a new --db path."
            )
        for table in ("runs", "predictions"):
            indexes = lambda con, table=table: {
                r[1]: (
                    r[2],
                    r[3],
                    r[4],
                    tuple(x[2] for x in con.execute(f'PRAGMA index_info("{r[1]}")')),
                    con.execute("SELECT sql FROM sqlite_master WHERE type = 'index' AND name = ?", (r[1],)).fetchone()[
                        0
                    ],
                )
                for r in con.execute(f"PRAGMA index_list({table})")
            }
            actual, required = indexes(db), indexes(expected)
            if actual != required:
                raise UnsupportedSchemaError(
                    f"unsupported Tula history schema at {path} ({table} indexes differ from version 2). "
                    "The file was not changed. Keep it as a backup and reingest event logs into a new --db path."
                )
    finally:
        expected.close()


def connect(path, readonly: bool = False) -> sqlite3.Connection:
    """Create a new history or open a verified version 2 history without altering its schema.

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


def trial(db: sqlite3.Connection, p: WorkloadProfile) -> tuple | None:
    """The prediction run p is a trial of: the latest with its job and config made before it started (the later stored
    on a tie), so a newer prediction never takes a run already started. Its id, the run that checks it now (None while
    unchecked), whether p started before that run, which then gives way (ties: the lower app id), and its basis."""
    return db.execute(
        "SELECT d.id, d.scored_app_id, d.scored_app_id IS NULL OR (r.started_at, r.app_id) > (?, ?), d.based_on FROM "
        "predictions d LEFT JOIN runs r ON r.app_id = d.scored_app_id WHERE d.job = ? AND d.config_hash = ? AND "
        "d.created_at < ? ORDER BY d.created_at DESC, d.rowid DESC LIMIT 1",
        (p.started_at, p.app_id, p.job, p.config.hash(), p.started_at),
    ).fetchone()


def add_run(db: sqlite3.Connection, p: WorkloadProfile, cost: float | None = None) -> bool:
    """Store a run and score the prediction it is a trial of (`trial`) when it is that prediction's first run to start,
    whatever order the logs arrive in. An incomplete run is a failed trial: it closes the prediction as 'failed' with
    its problems, so a later successful retry can't erase the failure (docs/model.md §5). Returns False when the run
    was already stored, so ingesting twice changes nothing."""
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
        if not (t := trial(db, p)) or not t[2]:
            return True
        if p.completeness < model.MIN_COMPLETENESS:
            db.execute(
                "UPDATE predictions SET status = 'failed', scored_app_id = ?, conditions = ?, actual_runtime_s "
                "= NULL, actual_cost = NULL WHERE id = ?",
                (p.app_id, _json(p.problems or [f"{p.completeness:.0%} complete"]), t[0]),
            )
            return True
        basis = runs(db, msgspec.json.decode(t[3]))
        db.execute(
            "UPDATE predictions SET status = 'scored', scored_app_id = ?, actual_runtime_s = ?, "
            "actual_cost = ?, conditions = ? WHERE id = ?",
            (p.app_id, p.runtime_s, cost, _json(model.conditions(basis, p) if basis else ["basis runs missing"]), t[0]),
        )
    return True


def unscored(db: sqlite3.Connection, p: WorkloadProfile) -> str | None:
    """Why stored run p scores no prediction although one has its job and config; None when it scores one, or none
    has."""
    if t := trial(db, p):
        return None if t[1] == p.app_id else f"prediction {t[0]} was checked by {t[1]}, which started first"
    first = db.execute(
        "SELECT id FROM predictions WHERE job = ? AND config_hash = ? ORDER BY created_at, rowid LIMIT 1",
        (p.job, p.config.hash()),
    ).fetchone()
    return first and f"it started before prediction {first[0]} was made, so it is history, not a trial"


def add_prediction(
    db: sqlite3.Connection,
    job: str,
    kind: str,
    config,
    based_on: list,
    input_bytes: float,
    p50: float,
    p95: float,
    cost: float | None,
    cost_current: float | None,
    sources: dict,
) -> str:
    """Store a prediction, never changed afterwards but for its score. Runs with its config that start after it are
    its trials, until a newer one for the same job and config is made; the older open one is then labelled
    'superseded', and a run that started before the newer one can still score it (`trial`)."""
    pid, now = uuid.uuid4().hex[:8], datetime.now(UTC).isoformat(timespec="seconds")
    with db:
        db.execute(
            "UPDATE predictions SET status = 'superseded' WHERE job = ? AND config_hash = ? AND status = 'open'",
            (job, config.hash()),
        )
        db.execute(
            "INSERT INTO predictions (id, job, created_at, kind, status, config, config_hash, based_on, input_bytes, "
            "tula_version, input_files, runtime_p50_s, runtime_p95_s, cost, cost_current) "
            "VALUES (?,?,?,?,'open',?,?,?,?,?,?,?,?,?,?)",
            (
                pid,
                job,
                now,
                kind,
                _json(config),
                config.hash(),
                _json(based_on),
                int(input_bytes),
                version("tula"),
                _json(sources),
                p50,
                p95,
                cost,
                cost_current,
            ),
        )
    return pid


def predictions(db: sqlite3.Connection, job: str | None = None, scored_app_id: str | None = None) -> list[tuple]:
    """Stored predictions, oldest first: all of them, one job's, or the ones a run scored or closed as failed."""
    return db.execute(
        "SELECT id, job, kind, status, config, runtime_p50_s, runtime_p95_s, cost, actual_runtime_s, "
        "actual_cost, conditions, cost_current, input_files FROM predictions WHERE (?1 IS NULL OR job = ?1) "
        "AND (?2 IS NULL OR scored_app_id = ?2) ORDER BY created_at, rowid",
        (job, scored_app_id),
    ).fetchall()


def runs(db: sqlite3.Connection, ids: list[str] | None = None) -> list[WorkloadProfile]:
    """Stored runs in start order: all of them, or the ones with these app ids."""
    where = f" WHERE app_id IN ({','.join('?' * len(ids))})" if ids is not None else ""
    return [
        msgspec.json.decode(r, type=WorkloadProfile)
        for (r,) in db.execute(f"SELECT profile FROM runs{where} ORDER BY started_at", ids or ())
    ]


def residuals(db: sqlite3.Connection, job: str) -> list[float]:
    """log(actual / predicted p50) of the job's scores where conditions held, one per scoring run: the stage
    estimator's only, which every prediction stored without an estimator's name came from (docs/model.md §7)."""
    rows = db.execute(
        "SELECT scored_app_id, runtime_p50_s, actual_runtime_s FROM predictions WHERE job = ? AND "
        "status = 'scored' AND conditions = '[]' AND "
        "coalesce(json_extract(input_files, '$.estimate'), 'stage') = 'stage' ORDER BY created_at",
        (job,),
    ).fetchall()
    return [math.log(actual / p50) for _, p50, actual in {r[0]: r for r in rows}.values()]
