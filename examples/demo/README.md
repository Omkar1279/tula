# Demo

Two real Spark runs of one job, on 6 workers and then on 4, through the whole of Tula: suggest, try, keep. It needs no
Spark, no cloud account and no network. From the repository root:

```sh
uv sync --frozen
sh examples/demo/run.sh
```

Or step by step:

```sh
cd examples/demo
uv run tula logs/baseline            # Try 4 workers: about 53–56 s, 11–17% cheaper
uv run python replay_trial.py        # the recorded 4-worker run, moved to start now
uv run tula work/trial               # Keep 4 workers: the run took 54.1 s, under the 63.3 s limit
uv run tula                          # the record
```

[`tula.toml`](tula.toml) keeps the demo's history apart from your own, and allows only the worker counts that were
recorded. Without that list the first answer is one step down, 5 workers.

## Where the logs come from

Both are runs of `grid_shuffle`, a synthetic job, on Google Cloud Dataproc on 18 December 2026. They are two of the
[published benchmark runs](../../benchmarks/README.md), chosen because the trial worked. [`sanitize.py`](../../scripts/sanitize.py)
reduced them to the fields Tula reads: no SQL, paths, host names or user names. A trial has to start after its
suggestion, so [`replay_trial.py`](replay_trial.py) moves every time in the second log by one constant. Durations and
the order of events stay as recorded.

This shows how Tula works, not how often it is right. For that, see [what it was tested on](../../docs/limitations.md).
