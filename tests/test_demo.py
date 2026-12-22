"""The offline demo, examples/demo: its two logs are Dataproc grid runs holding only what Tula reads; replaying the
trial moves its clock and nothing else; and its README's commands run the whole workflow through the public CLI, twice,
without touching another history. Golden transcript: set TULA_REGEN=1 after a deliberate change and review the diff."""

import contextlib, hashlib, io, json, os, re, runpy, shutil
from pathlib import Path

import msgspec
from msgspec.structs import replace
from typer.testing import CliRunner

from tula import spark
from tula.cli import app
from tula.schema import WorkloadProfile

ROOT = Path(__file__).parents[1]
DEMO, EXPECTED = ROOT / "examples/demo", ROOT / "tests/fixtures/expected"
GRID = {
    p.app_id: p
    for p in msgspec.json.decode(
        (ROOT / "benchmarks/results/dataproc-grid-n2.json").read_bytes(), type=list[WorkloadProfile]
    )
}
LOGS = sorted(DEMO.glob("logs/*/application_*"))
KEEP = runpy.run_path(str(DEMO / "sanitize.py"))["KEEP"]
TIMES = runpy.run_path(str(DEMO / "replay_trial.py"))["TIMES"]


def test_the_demo_logs_are_the_grid_runs_tula_measured():
    """Tula reads each demo log as the profile it read from the raw grid log (benchmarks/results/dataproc-grid-n2.json),
    which the demo's machine type completes: nothing the estimator uses was lost in sanitizing."""
    assert [p.name for p in LOGS] == ["application_1797605853235_0003", "application_1797602894442_0027"]
    for log in LOGS:
        p = spark.collect([log], "n2-standard-4")
        assert p == GRID[p.app_id] and p.completeness == 1 and not p.problems


def within(value, spec) -> bool:
    """Every key of value is one spec names, at every depth."""
    return all(
        k in spec and (not isinstance(spec, dict) or not spec[k] or within(v, spec[k])) for k, v in value.items()
    )


def strings(value):
    if isinstance(value, dict):
        for v in value.values():
            yield from strings(v)
    elif isinstance(value, str):
        yield value


def test_the_demo_logs_hold_only_what_tula_reads():
    """The fields sanitize.py keeps, the Spark settings tula.spark reads and nothing else; no free text: every string is
    an event name, the Spark version, the job, an id, an anonymous host, a task's success or a setting's value."""
    for log in LOGS:
        text = log.read_text()
        assert not re.search(
            r"\d{1,3}(\.\d{1,3}){3}|://|\.internal|/home/|/Users/|@|User|SELECT|[Pp]assword|[Ss]ecret", text
        )
        for line in text.splitlines():
            event = json.loads(line)
            name, *rest = event.items()
            assert name[0] == "Event" and within(dict(rest), KEEP[event["Event"]])
            settings = event.get("Spark Properties", {})
            free = set(strings(event)) - {event["Event"]} - set(settings.values())
            assert all(
                re.fullmatch(r"4\.0\.0|grid_shuffle|application_\d+_\d{4}|\d+|worker-\d+|Success", s) for s in free
            )


def demo_copy(tmp_path) -> Path:
    """examples/demo copied under a folder that holds someone's own tula.toml and tula.db, which no demo step may
    touch."""
    shutil.copytree(DEMO, tmp_path / "examples/demo", ignore=shutil.ignore_patterns("work", "*.db", "__pycache__"))
    (tmp_path / "tula.toml").write_text('db = "tula.db"\nbilling = "lifecycle"\ncluster_overhead_s = 99\n')
    (tmp_path / "tula.db").write_bytes(b"someone's own history")
    return tmp_path / "examples/demo"


def replay(demo: Path) -> str:
    with contextlib.redirect_stdout(out := io.StringIO()):
        runpy.run_path(str(demo / "replay_trial.py"), run_name="__main__")
    return out.getvalue()


def test_replaying_the_trial_moves_its_clock_and_nothing_else(tmp_path):
    """One constant is added to every absolute time, so the run starts at the next whole second; Tula reads the same
    profile but for its start, and every line keeps its place, its event and every other value."""
    demo = demo_copy(tmp_path)
    (log,) = demo.glob("logs/trial/application_*")
    replay(demo)
    shifted = demo / "work/trial" / log.name
    before, after = spark.collect([log]), spark.collect([shifted])
    assert after.started_at > before.started_at and replace(after, started_at=before.started_at) == before
    by, start = set(), None
    for a, b in zip(log.read_text().splitlines(), shifted.read_text().splitlines(), strict=True):
        (x, old), (y, new) = untimed(json.loads(a)), untimed(json.loads(b))
        assert x == y and len(old) == len(new)
        by |= {n - o for o, n in zip(old, new)}
        start = new[0] if x["Event"] == "SparkListenerApplicationStart" else start
    assert len(by) == 1 and start % 1000 == 0


def untimed(event: dict) -> tuple[dict, list]:
    """The event with every absolute time replaced by None, and those times in order."""
    times = []

    def strip(value):
        return (
            {k: times.append(v) if k in TIMES else strip(v) for k, v in value.items()}
            if isinstance(value, dict)
            else value
        )

    return strip(event), times


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


STEPS = [
    ["ingest", "logs/baseline", "--db", "demo.db"],
    ["recommend", "grid_shuffle", "--db", "demo.db"],
    ["recommend", "grid_shuffle", "--sla", "2m", "--dry-run", "--db", "demo.db"],
    ["accuracy", "--db", "demo.db"],
    "replay",
    ["ingest", "work/trial", "--db", "demo.db"],
    ["accuracy", "grid_shuffle", "--db", "demo.db"],
    ["recommend", "grid_shuffle", "--dry-run", "--db", "demo.db"],
]


def transcript(demo: Path) -> str:
    """The README's commands in order, from examples/demo, as one masked transcript."""
    text, readonly = "", {}
    for step in STEPS:
        if step == "replay":
            text += "$ uv run python replay_trial.py\n" + replay(demo)
            continue
        hashed = sha(demo / "demo.db") if (demo / "demo.db").exists() else None
        result = CliRunner().invoke(app, step)
        assert result.exit_code == 0, result.output
        if "--dry-run" in step or step[0] == "accuracy":
            readonly[" ".join(step)] = hashed == sha(demo / "demo.db")
        text += f"$ uv run tula {' '.join(step)}\n{result.output}"
    assert all(readonly.values()), readonly  # exploring opens the history read-only: byte-identical
    text = re.sub(r"(prediction|scored|open|latest) [0-9a-f]{8}\b", r"\1 <id>", text)
    return re.sub(r"moved \+[\d.]+ days, from (\S+) to \S+;", r"moved <days>, from \1 to <now>;", text)


def test_the_demo_runs_twice_from_its_readme_without_touching_another_history(tmp_path, monkeypatch):
    """Baseline, recommendation, read-only exploration, the trial and its score, accuracy, then keep: as the README
    shows it (tests/fixtures/expected/demo.txt). Deleting demo.db starts over, and the second run prints the same. The
    folder above holds its own tula.toml and tula.db, both unchanged afterwards."""
    demo = demo_copy(tmp_path)
    mine = {p: sha(p) for p in (tmp_path / "tula.toml", tmp_path / "tula.db")}
    monkeypatch.chdir(demo)
    first = transcript(demo)
    (demo / "demo.db").unlink()
    assert transcript(demo) == first
    assert {p: sha(p) for p in mine} == mine and sorted(x.name for x in tmp_path.iterdir()) == [
        "examples",
        "tula.db",
        "tula.toml",
    ]
    path = EXPECTED / "demo.txt"
    if os.environ.get("TULA_REGEN"):
        path.write_text(first)
    assert first == path.read_text()
    assert "scored <id>: 4 workers, predicted 52.5–56.0 s, actual 54.1 s (inside the predicted range" in first
