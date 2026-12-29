#!/bin/sh
# The demo from start to end, in a temporary folder: a first log, its trial's log, then the record.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
cd "$here"
uv run --frozen tula logs/baseline --db "$tmp/demo.db"
uv run --frozen python replay_trial.py --output "$tmp/trial"
uv run --frozen tula "$tmp/trial" --db "$tmp/demo.db"
uv run --frozen tula --db "$tmp/demo.db"
