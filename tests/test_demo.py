"""The demo, examples/demo: its two logs are published grid runs holding only what Tula reads, replaying the trial moves
its clock and nothing else, and its README's commands run twice without touching another history. The transcript is in
fixtures/expected/demo.txt: set TULA_REGEN=1 after a deliberate change and review the diff.
"""

import contextlib
import hashlib
import io
import json
import os
import re
import runpy
import shutil
import sys
from pathlib import Path
from unittest import mock

from msgspec.structs import replace
from typer.testing import CliRunner

from samples import FIXTURES, ROOT, published
from tula import spark
from tula.cli import app

DEMO = ROOT / "examples/demo"
GRID = {p.app_id: p for p in published("dataproc-grid-n2")}
LOGS = sorted(DEMO.glob("logs/*/application_*"))
KEEP = runpy.run_path(str(ROOT / "scripts/sanitize.py"))["KEEP"]
TIMES = runpy.run_path(str(DEMO / "replay_trial.py"))["TIMES"]


def test_the_demo_logs_are_the_grid_runs_tula_measured():
    """Tula reads each demo log as it read the raw one (benchmarks/dataproc-grid-n2.json), so nothing was lost."""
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
    an event name, the Spark version, the job, an id, an anonymous host, a task's success or a setting's value.
    """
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
    """examples/demo copied under a folder that holds someone's own tula.toml and history, which no step may touch."""
    shutil.copytree(DEMO, tmp_path / "examples/demo", ignore=shutil.ignore_patterns("work", "*.db", "__pycache__"))
    (tmp_path / "tula.toml").write_text('db = "tula.db"\nbilling = "lifecycle"\ncluster_overhead_s = 99\n')
    (tmp_path / "tula.db").write_bytes(b"someone's own history")
    return tmp_path / "examples/demo"


def replay(demo: Path) -> str:
    with contextlib.redirect_stdout(out := io.StringIO()), mock.patch.object(sys, "argv", ["replay_trial.py"]):
        runpy.run_path(str(demo / "replay_trial.py"), run_name="__main__")
    return out.getvalue()


def test_replaying_the_trial_moves_its_clock_and_nothing_else(tmp_path):
    """One constant is added to every absolute time, so the run starts at the next whole second; Tula reads the same
    profile but for its start, and every line keeps its place, its event and every other value.
    """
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


STEPS = [["logs/baseline"], "replay", ["work/trial"], [], ["work/trial", "--dry-run"]]


def transcript(demo: Path) -> str:
    """The README's commands in order, from examples/demo, with today's times left out."""
    text = ""
    for step in STEPS:
        if step == "replay":
            text += "$ uv run python replay_trial.py\n" + replay(demo) + "\n"
            continue
        before = sha(demo / "demo.db") if (demo / "demo.db").exists() else None
        result = CliRunner().invoke(app, step)
        assert result.exit_code == 0, result.output
        if not step or "--dry-run" in step:
            assert sha(demo / "demo.db") == before  # looking changes nothing
        text += f"$ {' '.join(['uv run tula', *step])}\n{result.output}\n"
    text = re.sub(r"moved \+[\d.]+ days, from (\S+) to \S+;", r"moved <days>, from \1 to <now>;", text)
    return re.sub(r"^  \d{4}-\d\d-\d\d", "  <today>", text, flags=re.MULTILINE)


def test_the_demo_runs_twice_without_touching_another_history(tmp_path, monkeypatch):
    """The first log, the trial, the record, and the trial's log again. Deleting demo.db starts over, and the second run
    prints the same.
    """
    demo = demo_copy(tmp_path)
    mine = {p: sha(p) for p in (tmp_path / "tula.toml", tmp_path / "tula.db")}
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(demo)
    first = transcript(demo)
    (demo / "demo.db").unlink()
    assert transcript(demo) == first
    assert {p: sha(p) for p in mine} == mine
    assert sorted(x.name for x in tmp_path.iterdir()) == ["examples", "tula.db", "tula.toml"]
    path = FIXTURES / "expected/demo.txt"
    if os.environ.get("TULA_REGEN"):
        path.write_text(first)
    assert first == path.read_text()
    assert "Try 4 workers: about 53–56 s, 11–17% cheaper." in first
    assert "Keep 4 workers: the run took 54.1 s, under the 63.3 s limit, and cost 14% less than on 6." in first
