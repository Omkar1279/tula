"""The history: which run checks which prediction, whatever the order the logs arrive in, and an unsupported file is
refused unchanged."""

import hashlib, json, math, random, re, sqlite3

import pytest
from msgspec.structs import replace
from typer.testing import CliRunner

from tula import store
from tula.cli import app
from tula.schema import data
from tula.stage import estimate

from samples import p, four, two

c = replace(p.config, instance_type="n2-standard-4", workers=2)


def test_a_prediction_is_scored_once_by_the_next_matching_run(tmp_path):
    db = store.connect(tmp_path / "tula.db")
    run = replace(p, config=c, started_at="2999-01-01T00:00:00+00:00")  # starts after the prediction
    first = store.add_prediction(db, p.job, "predict", c, ["x"], 1e9, 60.0, 80.0, 0.02, 0.03, {})
    second = store.add_prediction(db, p.job, "predict", c, ["x"], 1e9, 50.0, 70.0, 0.02, 0.03, {})
    assert store.add_run(db, run, cost=0.025)
    rows = {r[0]: r for r in store.predictions(db)}
    assert rows[first][3] == "superseded" and rows[second][3] == "scored" and rows[second][8] == run.runtime_s
    assert not store.add_run(db, run)  # ingesting the same run again changes nothing


def test_a_job_needs_19_held_scores_for_its_own_bound(tmp_path):
    db = store.connect(tmp_path / "tula.db")
    store.add_run(db, replace(p, config=two, app_id="basis"))
    for i in range(19):
        store.add_prediction(db, p.job, "predict", two, ["basis"], p.input_bytes, 1.0, 1.2, None, None, {})
        store.add_run(
            db,
            replace(
                p, config=two, app_id=f"run{i}", runtime_s=1.0 + i / 100, started_at=f"2999-01-01T00:00:{i:02}+00:00"
            ),
        )
        own = store.residuals(db, p.job)
        p50, p95 = estimate([p], p.config, data("constants"), own)
        expected = (
            math.exp(max(own))
            if len(own) >= 19
            else math.exp(data("constants")["p95_log_residual"][p.shape()["class"]])
        )
        assert abs(p95 / p50 - expected) < 1e-9


def test_duplicate_runs_are_one_observation(tmp_path):
    db = store.connect(tmp_path / "tula.db")
    store.add_run(db, replace(p, app_id="basis", config=four, started_at="2000-01-01T00:00:00+00:00"))
    store.add_prediction(db, p.job, "predict", two, ["basis"], p.input_bytes, 60.0, 80.0, 0.02, 0.03, {})
    run = replace(p, config=two, started_at="2999-01-01T00:00:00+00:00")
    assert store.add_run(db, run) and not store.add_run(db, run)
    assert len(store.runs(db)) == 2 and len(store.residuals(db, p.job)) == 1


def test_a_run_that_started_before_the_prediction_never_scores_it(tmp_path):
    """No future information: a late-imported earlier run is history, not the trial's outcome."""
    db = store.connect(tmp_path / "tula.db")
    store.add_prediction(db, p.job, "predict", two, ["x"], 1e9, 60.0, 80.0, 0.02, 0.03, {})
    store.add_run(db, replace(p, config=two, started_at="2000-01-01T00:00:00+00:00"))
    assert [r[3] for r in store.predictions(db)] == ["open"]


def test_a_failed_trial_is_not_erased_by_a_later_success(tmp_path):
    db = store.connect(tmp_path / "tula.db")
    pid = store.add_prediction(db, p.job, "recommend", two, ["x"], 1e9, 60.0, 80.0, 0.02, 0.03, {})
    store.add_run(
        db,
        replace(
            p,
            app_id="crashed",
            config=two,
            completeness=0.0,
            started_at="2999-01-01T00:00:00+00:00",
            problems=["no application-end event: the application crashed or the log was cut short"],
        ),
    )
    store.add_run(db, replace(p, app_id="retry", config=two, started_at="2999-01-02T00:00:00+00:00"))
    (row,) = [r for r in store.predictions(db) if r[0] == pid]
    assert row[3] == "failed" and row[8] is None  # the failure stays; the retry scores nothing
    assert db.execute("SELECT scored_app_id FROM predictions WHERE id = ?", (pid,)).fetchone()[0] == "crashed"


def test_a_failed_trial_holds_when_its_retry_is_ingested_first(tmp_path):
    """The trial is the first run to start after the prediction, whatever order the logs arrive in
    (docs/model.md#checking-a-prediction)."""
    db = store.connect(tmp_path / "tula.db")
    store.add_run(db, replace(p, app_id="basis", config=four, started_at="2000-01-01T00:00:00+00:00"))
    pid = store.add_prediction(db, p.job, "recommend", two, ["basis"], 1e9, 60.0, 80.0, 0.02, 0.03, {})
    store.add_run(db, replace(p, app_id="retry", config=two, started_at="2999-01-02T00:00:00+00:00"))
    assert [r[3] for r in store.predictions(db)] == ["scored"] and len(store.residuals(db, p.job)) == 1
    store.add_run(
        db,
        replace(
            p,
            app_id="crashed",
            config=two,
            completeness=0.0,
            started_at="2999-01-01T00:00:00+00:00",
            problems=["no application-end event"],
        ),
    )
    (row,) = store.predictions(db)
    assert row[3] == "failed" and row[8] is None and row[9] is None and store.residuals(db, p.job) == []
    assert db.execute("SELECT scored_app_id FROM predictions WHERE id = ?", (pid,)).fetchone()[0] == "crashed"


def test_the_earliest_run_scores_a_prediction_whatever_the_ingest_order(tmp_path):
    db = store.connect(tmp_path / "tula.db")
    store.add_prediction(db, p.job, "predict", two, ["x"], 1e9, 60.0, 80.0, 0.02, 0.03, {})
    first = replace(p, app_id="first", config=two, started_at="2999-01-01T00:00:00+00:00")
    later = replace(p, app_id="later", config=two, runtime_s=p.runtime_s * 2, started_at="2999-01-02T00:00:00+00:00")
    for run in (later, first, later):
        store.add_run(db, run)
    (row,) = store.predictions(db)
    assert row[3] == "scored" and row[8] == first.runtime_s


def test_a_trial_already_running_is_scored_after_its_prediction_is_superseded(tmp_path):
    """the prediction-matching analysis's open gap, closed: a newer prediction made while the trial runs doesn't take
    it, since a run checks the latest prediction made before it started."""
    db = store.connect(tmp_path / "tula.db")
    first = store.add_prediction(db, p.job, "recommend", two, ["x"], 1e9, 60.0, 80.0, 0.02, 0.03, {})
    db.execute("UPDATE predictions SET created_at = '2999-01-01T00:00:00+00:00' WHERE id = ?", (first,))
    second = store.add_prediction(db, p.job, "predict", two, ["x"], 1e9, 61.0, 81.0, 0.02, 0.03, {})
    db.execute("UPDATE predictions SET created_at = '2999-01-03T00:00:00+00:00' WHERE id = ?", (second,))
    # started in between
    store.add_run(db, replace(p, app_id="trial", config=two, started_at="2999-01-02T00:00:00+00:00"))
    assert {r[0]: r[3] for r in store.predictions(db)} == {first: "scored", second: "open"}


at = lambda minute: f"2999-01-01T00:{minute:02}:00+00:00"
# minute made, workers, SLA
MADE = {"a": (1, 2, 90), "b": (3, 2, 120), "c": (4, 2, 120), "d": (4, 4, 120), "e": (8, 2, 120), "f": (8, 2, 150)}
# app id, minute started, workers, complete
RAN = [
    ("r0", 1, 2, True),
    ("r1", 2, 2, True),
    ("r1b", 2, 2, True),
    ("r2", 5, 2, False),
    ("r3", 6, 2, True),
    ("r4", 7, 4, True),
    ("r5", 8, 2, True),
    ("r6", 9, 2, True),
]
CHECKED = {
    "a": ("scored", "r1"),
    "b": ("superseded", None),
    "c": ("failed", "r2"),
    "d": ("scored", "r4"),
    "e": ("superseded", None),
    "f": ("scored", "r6"),
}
UNSCORED = {
    "r0": "it started before prediction a was made",
    "r1b": "prediction a was checked by r1",
    "r3": "prediction c was checked by r2",
    "r5": "prediction c was checked by r2",
}


def timeline(schedule):
    """Make MADE's predictions and ingest RAN's runs in `schedule`'s order, each prediction stamped with its minute as
    a clock would. Returns each prediction's status and checking run, why each run checks none, and the forecasts."""
    db, ids = store.connect(":memory:"), {}
    for kind, name in schedule:
        if kind == "made":
            minute, workers, sla = MADE[name]
            ids[name] = store.add_prediction(
                db,
                p.job,
                "recommend",
                replace(four, workers=workers),
                ["x"],
                1e9,
                60.0 + minute,
                80.0,
                0.02,
                0.03,
                {"sla_s": sla},
            )
            db.execute("UPDATE predictions SET created_at = ? WHERE id = ?", (at(minute), ids[name]))
        else:
            app, minute, workers, complete = next(r for r in RAN if r[0] == name)
            store.add_run(
                db,
                replace(
                    p,
                    app_id=app,
                    config=replace(four, workers=workers),
                    started_at=at(minute),
                    completeness=1.0 if complete else 0.5,
                    problems=[] if complete else ["crashed"],
                ),
            )
    name = {v: k for k, v in ids.items()}
    checked = {name[i]: (s, by) for i, s, by in db.execute("SELECT id, status, scored_app_id FROM predictions")}
    why = {
        r.app_id: re.sub(r"\b[0-9a-f]{8}\b", lambda m: name[m[0]], w)
        for r in store.runs(db)
        if (w := store.unscored(db, r))
    }
    forecasts = {
        name[i]: tuple(rest)
        for i, *rest in db.execute(
            "SELECT id, created_at, config, input_files, runtime_p50_s, runtime_p95_s, cost, cost_current "
            "FROM predictions"
        )
    }
    return checked, why, forecasts


def test_each_run_checks_the_latest_prediction_made_before_it_started_whatever_the_ingest_order():
    """docs/model.md#checking-a-prediction on one job: a repeated recommendation before the trial (b), during it and
    before its log is ingested (a, r1), a tie on the start second (r1b), a crash and its retry (c, r2, r3), another
    count (d), newer predictions after a failure, made in the same second with different SLAs (e, f: the later stored is
    the trial's), runs that start exactly when a prediction is made (r0, r5), and duplicate imports.
    Logs ingested in any order after the predictions, or as they arrive between them, give the same scores, and no
    forecast changes."""
    made, ran = [("made", k) for k in sorted(MADE, key=lambda k: MADE[k][0])], [("ran", r[0]) for r in RAN]
    expected = timeline(made + ran)
    checked, why, forecasts = expected
    assert (
        checked == CHECKED and why.keys() == UNSCORED.keys() and all(why[r].startswith(w) for r, w in UNSCORED.items())
    )
    # as made, scored or not
    assert {k: (f[0], json.loads(f[2])["sla_s"], f[3:]) for k, f in forecasts.items()} == {
        k: (at(m), sla, (60.0 + m, 80.0, 0.02, 0.03)) for k, (m, _, sla) in MADE.items()
    }
    rng = random.Random(14)
    for i in range(60):
        runs = rng.sample(ran, len(ran)) if i else ran[::-1]
        if i % 2:  # as logs arrive: each run is ingested 1-4 minutes after it starts, between the predictions
            when = {r: next(x[1] for x in RAN if x[0] == r[1]) + rng.uniform(1, 4) for r in ran}
            when |= {m: MADE[m[1]][0] for m in made}
            runs = sorted(made + ran, key=lambda e: when[e])
        assert timeline((made if i % 2 == 0 else []) + runs + rng.sample(ran, 3)) == expected


def test_pending_predictions_are_matched_after_a_restart(tmp_path):
    """Nothing is held in memory: predictions made by one process are matched by the runs a later one ingests."""
    path = tmp_path / "tula.db"
    with store.connect(path) as db:
        ids = [
            store.add_prediction(db, p.job, "recommend", two, ["x"], 1e9, 60.0, 80.0, 0.02, 0.03, {}) for _ in range(2)
        ]
        for pid, minute in zip(ids, (1, 3)):
            db.execute("UPDATE predictions SET created_at = ? WHERE id = ?", (at(minute), pid))
    db.close()
    for app_id, minute in [("late", 4), ("trial", 2), ("late", 4)]:
        db = store.connect(path)
        store.add_run(db, replace(p, app_id=app_id, config=two, started_at=at(minute)))
        db.close()
    assert [(r[3], r[8]) for r in store.predictions(store.connect(path))] == [("scored", p.runtime_s)] * 2


def test_repeated_ingestion_scores_a_prediction_once(tmp_path):
    db = store.connect(tmp_path / "tula.db")
    store.add_prediction(db, p.job, "predict", two, ["x"], 1e9, 60.0, 80.0, 0.02, 0.03, {})
    first = replace(p, app_id="first", config=two, started_at="2999-01-01T00:00:00+00:00")
    later = replace(p, app_id="later", config=two, runtime_s=p.runtime_s * 2, started_at="2999-01-02T00:00:00+00:00")
    for run in (first, first, later, first):
        store.add_run(db, run)
    (row,) = store.predictions(db)
    assert row[3] == "scored" and row[8] == first.runtime_s


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
