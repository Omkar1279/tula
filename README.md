# Tula

**Can a recurring Spark batch job run with fewer workers and still meet its runtime limit?**

Tula reads a Spark event log, estimates runtime and list-price cost at smaller worker counts, and suggests one trial under your runtime limit. Ingest the trial log to check the forecast.

**Experimental alpha (0.1.0a1).** Tula never changes a cluster. Its runtime guard comes from one benchmark grid and is not a guarantee.

## Try it offline

Python 3.12+ and [uv](https://docs.astral.sh/uv/) are required. From this folder:

```sh
uv sync --frozen
sh examples/demo/run.sh
```

The demo replays two sanitized historical runs using a temporary database. It shifts timestamps, preserving durations. No Spark, cloud account or credentials are needed. See the [demo guide](examples/demo/README.md).

Selected lines from a real demo run (the full report includes costs and trial instructions):

```text
$ uv run --frozen tula recommend grid_shuffle --db demo.db
test 4 workers: the cheapest smaller count whose guarded runtime meets the limit; ...
$ uv run --frozen tula ingest work/trial --db demo.db
scored <id>: 4 workers, predicted 52.5–56.0 s, actual 54.1 s ...
```

## Use your own event logs

Save this `tula.toml` in the working directory (see all [configuration options](docs/configuration.md)):

```toml
db = "tula.db"
prices = "gcp-us-central1"
instance_type = "n2-standard-4"
billing = "window"
```

Then run:

```sh
uv run --frozen tula ingest /path/to/spark-event-logs --instance-type n2-standard-4
uv run --frozen tula recommend YOUR_SPARK_APP_NAME --sla 2h
uv run --frozen tula accuracy YOUR_SPARK_APP_NAME
```

`recommend` saves a prediction. Run the suggested count yourself with the same job, input and Spark settings; ingest its log and run `accuracy` again. `recommend --dry-run` and the deprecated, experimental `predict` what-if leave the database unchanged. The demo's roughly 14% list-price saving is from **one replayed run**, not an invoice or prospective result.

## How the calculation works

Tula splits task time into parallel work `A` and fixed time `B`; at `N` workers its point estimate is `T(N) = B + A/N`. Another treatment of warm-up gives a range. An empirical margin on the range end checks the runtime limit. Worker and master rates times billed seconds give list-price cost. Tula selects the cheapest smaller count passing resource, runtime and cost checks. See [the mathematics](docs/model.md).

Choose `window` for application time on an existing cluster or `lifecycle` for a dedicated cluster including stated overhead; `window+min` is the default. Bundled prices omit discounts, disks and other charges.

Recommendations require fixed executors, a complete log and a known machine type. Dynamic allocation is unsupported. Skew, layout or input changes, and cluster differences can invalidate forecasts; output equivalence is unchecked. Older SQLite schemas are refused unchanged; reingest into a new `--db`. Evidence is **insufficient** for reliable decisions on new jobs. See [limitations](docs/limitations.md).

See [CONTRIBUTING.md](CONTRIBUTING.md) to contribute and [SECURITY.md](SECURITY.md) to report a vulnerability. License: [Apache-2.0](LICENSE).
