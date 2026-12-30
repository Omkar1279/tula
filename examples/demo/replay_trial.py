"""Replay the demo's recorded 4-worker run as a trial that starts now.

A trial has to start after the suggestion it tests, and the recorded run started on 18 Dec 2026. This copies logs/trial/
into work/trial/ with one constant added to every absolute time in it, so the application starts at the next whole
second. Durations, the gaps between events and the order of lines are unchanged, and so is everything else in the log.
Nothing else is read or written; the history isn't touched.

    uv run python replay_trial.py      (from examples/demo, after tula has suggested the trial)
"""

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).parent
TIMES = {"Timestamp", "Submission Time", "Completion Time", "Launch Time", "Finish Time"}  # every absolute time, in ms


def shift(event, by: int):
    """The event with `by` ms added to every absolute time in it, at any depth."""
    if isinstance(event, dict):
        return {k: v + by if k in TIMES else shift(v, by) for k, v in event.items()}
    return [shift(v, by) for v in event] if isinstance(event, list) else event


def main() -> None:
    parser = argparse.ArgumentParser(description="Shift the recorded trial into a new output folder")
    parser.add_argument("--output", type=Path, default=HERE / "work/trial")
    args = parser.parse_args()
    (log,) = (HERE / "logs/trial").glob("application_*")
    events = [json.loads(line) for line in log.read_text().splitlines()]
    start = next(e["Timestamp"] for e in events if e["Event"] == "SparkListenerApplicationStart")
    by = (int(time.time()) + 1) * 1000 - start  # the next whole second: after any suggestion made before now
    out = args.output / log.name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(shift(e, by), separators=(",", ":")) + "\n" for e in events))

    def when(ms):
        return datetime.fromtimestamp(ms / 1000, UTC).isoformat(timespec="seconds")

    shown = out.relative_to(HERE) if out.is_relative_to(HERE) else out
    print(
        f"wrote {shown}: the recorded run {log.name}, every time moved {by / 86400000:+.2f} days, from "
        f"{when(start)} to {when(start + by)}; durations and event order unchanged"
    )


if __name__ == "__main__":
    main()
