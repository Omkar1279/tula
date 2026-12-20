#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
cd "$here"
uv run --frozen tula ingest logs/baseline --db "$tmp/demo.db"
uv run --frozen tula recommend grid_shuffle --db "$tmp/demo.db"
uv run --frozen tula recommend grid_shuffle --sla 2m --dry-run --explain --db "$tmp/demo.db"
uv run --frozen tula accuracy grid_shuffle --db "$tmp/demo.db"
uv run --frozen python replay_trial.py --output "$tmp/trial"
uv run --frozen tula ingest "$tmp/trial" --db "$tmp/demo.db"
uv run --frozen tula accuracy grid_shuffle --db "$tmp/demo.db"
