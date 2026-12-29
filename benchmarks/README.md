# Published runs

Real Spark runs, as Tula read them from their event logs. They hold times, sizes and settings, and no SQL, paths or
names of machines or people. Every run is a synthetic job on Google Cloud Dataproc, `n2-standard-4` workers, Spark 4.0,
and lasts 34 to 218 seconds. The three warm-up runs are shorter.

| File | Runs | What varies |
| --- | --- | --- |
| `dataproc-grid-n2.json` | 81, and 3 to warm the clusters up (18 December 2026) | Three jobs on 6, 4 and 2 workers and three partition sizes, three times each. Every worker count had a cluster of its own |
| `dataproc-allocation-n2.json` | 36 (23 December 2026) | Four jobs on 4, 3 and 2 workers, with dynamic allocation on. Two clusters, each resized |

[`replay.py`](replay.py) asks Tula about each worker count and compares its answer with the run on the next smaller one:

```sh
uv run --frozen python benchmarks/replay.py
```

What the result does and doesn't show is in [limitations](../docs/limitations.md#what-it-was-tested-on). To add runs of
your own, see [CONTRIBUTING.md](../CONTRIBUTING.md#sharing-a-result).
