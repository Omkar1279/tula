# Offline demonstration

From the repository root, run `uv sync --frozen` followed by `sh examples/demo/run.sh`. The wrapper creates a temporary history, calls the ordinary public CLI, replays a sanitized historical trial with shifted absolute timestamps, and removes its temporary files. The original event logs and duration fields stay unchanged. No Spark, cloud account, credentials or external service is needed after installation.

To follow the steps manually, work from this directory with a fresh temporary database path and the bundled `tula.toml`:

```sh
uv run --frozen tula ingest logs/baseline --db /tmp/tula-demo.db
uv run --frozen tula recommend grid_shuffle --db /tmp/tula-demo.db
uv run --frozen tula recommend grid_shuffle --sla 2m --dry-run --explain --db /tmp/tula-demo.db
uv run --frozen tula accuracy grid_shuffle --db /tmp/tula-demo.db
uv run --frozen python replay_trial.py --output /tmp/tula-demo-trial
uv run --frozen tula ingest /tmp/tula-demo-trial --db /tmp/tula-demo.db
uv run --frozen tula accuracy grid_shuffle --db /tmp/tula-demo.db
```

Run replay after recommend: the production matching rule needs the trial to start after its prediction. The two logs are sanitized recordings of a synthetic Dataproc job, selected from an existing grid. The observed saving is one list-price calculation, not a bill or a prospective validation. Repeat with a fresh temporary database to see the same decisions with new prediction IDs and replay dates.
