"""The history: one SQLite file holding the runs and the suggestions, each as first made. What became of a suggestion
isn't stored: trial.py works it out.
"""

import sqlite3
from contextlib import closing
from pathlib import Path

import msgspec

from .schema import Prediction, WorkloadProfile

VERSION = 4  # raise it with any change to the SQL below, or to what a stored record holds
# Times are ISO 8601, and `profile` and `prediction` are the records as JSON. A run's id is Spark's application id, and
# its job is spark.app.name. `choices` has the last --sla and --retry of each job.
_DDL = f"""
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS runs (
  app_id TEXT PRIMARY KEY, job TEXT NOT NULL, started_at TEXT NOT NULL, profile TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS runs_by_job ON runs (job, started_at);
CREATE TABLE IF NOT EXISTS predictions (
  id TEXT PRIMARY KEY, job TEXT NOT NULL, made_at TEXT NOT NULL, prediction TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS predictions_by_job ON predictions (job, made_at);
CREATE TABLE IF NOT EXISTS choices (
  job TEXT NOT NULL, option TEXT NOT NULL, value TEXT NOT NULL, PRIMARY KEY (job, option)
);
PRAGMA user_version = {VERSION};
COMMIT;
"""
_EMPTY = (0, set())  # the schema of a file in which nothing was made yet


def _json(record: WorkloadProfile | Prediction) -> str:
    return msgspec.json.encode(record).decode()


class UnsupportedSchemaError(ValueError):
    """An existing file that this version of Tula can't use as its history."""


def _schema(db: sqlite3.Connection) -> tuple:
    """The version, and the SQL of every table, index and trigger."""
    version = db.execute("PRAGMA user_version").fetchone()[0]
    return version, {sql for (sql,) in db.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL")}


def _new() -> sqlite3.Connection:
    db = sqlite3.connect(":memory:")
    db.executescript(_DDL)
    return db


def _read(path: Path) -> tuple[sqlite3.Connection, tuple]:
    """An existing file, open to read only, and its schema. When Tula was killed while it wrote, SQLite has to undo that
    half write before anyone can read the file, and that alone takes a connection that can write.
    """
    uri = path.resolve().as_uri()
    db = sqlite3.connect(f"{uri}?mode=ro", uri=True)
    try:
        return db, _schema(db)
    except sqlite3.OperationalError as error:
        if error.sqlite_errorcode != sqlite3.SQLITE_READONLY_ROLLBACK:
            raise
        with closing(sqlite3.connect(f"{uri}?mode=rw", uri=True)) as repair:
            _schema(repair)
        return db, _schema(db)
    except sqlite3.DatabaseError as error:
        raise UnsupportedSchemaError(f"{path} is not a Tula history ({error})") from None


def connect(path, mode: str = "write") -> sqlite3.Connection:
    """Open a history to 'write', to 'read', or to 'try': a copy in memory, so that nothing is kept. Only 'write'
    creates a missing file. A file from another version, or another program's, is refused before anything is written.
    """
    path, schema = Path(path).expanduser(), _EMPTY
    if path.exists() or mode == "read":
        db, schema = _read(path)
        if schema not in (_EMPTY, _schema(_new())):
            raise UnsupportedSchemaError(
                f"the history at {path} is from another version of Tula. It was not changed: keep it as a backup, "
                "and read your event logs into a new one with --db"
            )
        if mode == "read" and schema != _EMPTY:
            return db
        if mode == "try" and schema != _EMPTY:
            db.backup(copy := sqlite3.connect(":memory:"))
            return copy
    if mode != "write":
        return _new()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)  # it holds job names, so not for other users
    db = sqlite3.connect(path)
    if schema == _EMPTY:
        db.executescript(_DDL)
    return db


def add_run(db: sqlite3.Connection, p: WorkloadProfile) -> bool:
    """Store a run, unless it is there already. A stored run changes in two ways only: it takes the machine type when
    one is named, since no log records it, and a log that was cut short is replaced by a finished one. Returns whether
    the run was new.
    """
    stored = next(iter(runs(db, app_id=p.app_id)), None)
    if stored:
        machine = p.config.instance_type or stored.config.instance_type
        kept = p if stored.ending == "cut" and p.ending != "cut" else stored
        p = kept.with_config(instance_type=machine)
    if p != stored:
        with db:
            db.execute("INSERT OR REPLACE INTO runs VALUES (?,?,?,?)", (p.app_id, p.job, p.started_at, _json(p)))
    return stored is None


def add_prediction(db: sqlite3.Connection, d: Prediction) -> None:
    with db:
        db.execute("INSERT INTO predictions VALUES (?,?,?,?)", (d.id, d.job, d.made_at, _json(d)))


def choose(db: sqlite3.Connection, job: str, option: str, value: str) -> None:
    if value != choice(db, job, option):
        with db:
            db.execute("INSERT OR REPLACE INTO choices VALUES (?,?,?)", (job, option, value))


def choice(db: sqlite3.Connection, job: str, option: str) -> str:
    """The last value given for this job, or an empty string."""
    row = db.execute("SELECT value FROM choices WHERE job = ? AND option = ?", (job, option)).fetchone()
    return row[0] if row else ""


def runs(db: sqlite3.Connection, **only: str) -> list[WorkloadProfile]:
    """Stored runs in start order: all of them, or only those of this `job` or `app_id`."""
    where = " AND ".join(f"{column} = :{column}" for column in only) or "true"
    rows = db.execute(f"SELECT profile FROM runs WHERE {where} ORDER BY started_at, app_id", only)
    return [msgspec.json.decode(row, type=WorkloadProfile) for (row,) in rows]


def predictions(db: sqlite3.Connection, job: str) -> list[Prediction]:
    """One job's suggestions, oldest first."""
    rows = db.execute("SELECT prediction FROM predictions WHERE job = ? ORDER BY made_at, rowid", (job,))
    return [msgspec.json.decode(row, type=Prediction) for (row,) in rows]


def jobs(db: sqlite3.Connection) -> list[str]:
    """Every job, the one that ran last first."""
    return [job for (job,) in db.execute("SELECT job FROM runs GROUP BY job ORDER BY max(started_at) DESC, job")]
