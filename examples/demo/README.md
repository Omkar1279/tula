# Offline demonstration

From the repository root:

```sh
uv sync --frozen
sh examples/demo/run.sh
```

The wrapper creates a temporary SQLite history, calls the public `tula` CLI, replays a sanitized historical trial with shifted absolute timestamps, and removes its temporary files. Durations and event order stay unchanged. After installation, no Spark, cloud account, credentials, or external service is needed.

The real sanitized Spark event logs record a synthetic Dataproc `grid_shuffle` job. The measured six-worker baseline took 45.2 seconds. Tula estimated 52.5–56.0 seconds on four workers and checked a guarded 71.9 seconds against an 85-second SLA. The replayed four-worker run took 54.1 seconds. Its application-window list cost was about 14% lower than the baseline. This is one historical replay, not a prospective accuracy or repeatability claim.

To follow the steps manually, change to `examples/demo` and use a fresh temporary database path:

```sh
cd examples/demo
uv run --frozen tula ingest logs/baseline --db /tmp/tula-demo.db
uv run --frozen tula recommend grid_shuffle --db /tmp/tula-demo.db
uv run --frozen tula recommend grid_shuffle --sla 2m --dry-run --explain --db /tmp/tula-demo.db
uv run --frozen tula accuracy grid_shuffle --db /tmp/tula-demo.db
uv run --frozen python replay_trial.py --output /tmp/tula-demo-trial
uv run --frozen tula ingest /tmp/tula-demo-trial --db /tmp/tula-demo.db
uv run --frozen tula accuracy grid_shuffle --db /tmp/tula-demo.db
```

Run replay after `recommend`: a trial must start after its prediction to match it. Use a fresh database path for each manual replay. The observed cost comparison is list price multiplied by application-window runtime; it is not a cloud bill. See [the model](../../docs/model.md) and [limitations](../../docs/limitations.md).
