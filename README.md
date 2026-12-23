# Tula

Can your Spark job run with fewer workers?

Tula analyzes a Spark event log to estimate how many workers you need, how much you could save, and whether the proposed configuration can meet your runtime limit. Run the suggested configuration and ingest the next event log to check the prediction.

[![CI](https://github.com/Omkar1279/tula/actions/workflows/ci.yml/badge.svg)](https://github.com/Omkar1279/tula/actions/workflows/ci.yml) ![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue) [![Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue)](LICENSE) ![Version 0.1.0a1](https://img.shields.io/badge/Version-0.1.0a1-orange)

**Experimental Alpha · 0.1.0a1.** Tula advises a trial; it never changes your cluster. Its estimates and guard are not reliability guarantees.

## What Tula does

Tula ingests a complete Spark event log, estimates runtime and list-price cost across smaller worker counts, and recommends one trial that passes its resource, runtime, and cost checks. After you run that configuration, `tula accuracy` compares the observed run with the saved prediction.

## Why Tula exists

A smaller cluster can cost less per second yet take longer to finish. A runtime limit and the cost break-even point therefore both matter. Tula makes these tradeoffs inspectable before a trial and records what happened afterward. Evidence for decisions on new jobs remains insufficient; see [limitations](docs/limitations.md).

## A real terminal example

This is a **historical replay using real sanitized Spark event logs**, with a six-worker baseline and a four-worker trial. Selected lines from `sh examples/demo/run.sh`:

```text
grid_shuffle · 1 complete run · 6 × n2-standard-4
runtime             45.2 s                          52.5 s to 56.0 s
SLA 85.0 s          39.8 s headroom                 checked at 71.9 s
scored 9f4e3802: 4 workers, predicted 52.5–56.0 s, actual 54.1 s
```

The replayed trial met the 85-second SLA. Its application-window list cost was about **14% lower** than the baseline on these two observed runs. That is one historical comparison, not a promised saving, production validation, or a billing result.

## Installation

Use Python 3.12 or newer and [uv](https://docs.astral.sh/uv/):

```sh
git clone https://github.com/Omkar1279/tula.git
cd tula
uv sync --frozen
```

## Quickstart

From the repository root:

```sh
sh examples/demo/run.sh
```

The script creates a temporary SQLite history, runs the public CLI, checks the prediction against the trial log, and removes its temporary files.

## Offline demonstration

The [demo guide](examples/demo/README.md) explains each step. After dependencies are installed, the demonstration needs no Spark installation, cloud account, credentials, or network access. The recorded logs come from a synthetic Dataproc workload and have been sanitized; replay shifts absolute timestamps while preserving durations.

## Using your own Spark event logs

Put a `tula.toml` in your working directory:

```toml
db = "tula.db"
prices = "gcp-us-central1"
instance_type = "n2-standard-4"
billing = "window"
```

Then, from the repository root:

```sh
uv run --frozen tula ingest /path/to/spark-event-logs --instance-type n2-standard-4
uv run --frozen tula recommend YOUR_SPARK_APP_NAME --sla 2h
uv run --frozen tula accuracy YOUR_SPARK_APP_NAME
```

Run the suggested count yourself with comparable code, input, hardware, and Spark settings. Ingest that trial's event log and run `accuracy` again. Review event logs for sensitive content before sharing them. See [configuration](docs/configuration.md) for price, billing, and job settings.

## Understanding recommendations

`recommend` reports the measured baseline, estimated runtime range, guarded runtime for the SLA check, list-price cost, and cost break-even runtime. The guard applies to the **SLA**, while cost is compared at the range end; a trial can meet the SLA and still cost more. `--dry-run` shows a recommendation without storing a prediction.

## How the mathematics works

For fixed task slots per worker, Tula models runtime at `N` workers as:

$$T(N) = B + \frac{A}{N}$$

`A` is task work that can scale with worker count; `B` is the fixed-time residual. Two treatments of first-wave warm-up form the displayed range. A benchmark-derived margin expands its upper end for the SLA check. Cost uses node rates and billed seconds under the selected billing basis. Tula enumerates allowed integer worker counts and applies the checks; the [model guide](docs/model.md) gives the equations and assumptions.

## Configuration

Choose `window` for application time on an existing cluster, `lifecycle` for a dedicated cluster with stated overhead, or the interim default `window+min`. Bundled on-demand prices omit discounts, disks, storage, idle time, and retries. See [configuration](docs/configuration.md) and `uv run --frozen tula --help`.

## Supported workloads

Tula targets recurring Spark batch jobs with complete event logs, fixed executors, a known machine type, and comparable runs. It reads plain JSON-line logs, zstd-compressed logs, and Spark rolling-log directories. It changes only the proposed worker count.

## Limitations

Dynamic allocation is unsupported. Skew, changed inputs or partitions, memory or disk pressure, and differences between clusters can invalidate forecasts. Output equivalence is unchecked. The warm-up range is not a confidence interval, the guard is not a calibrated p95, and list-price cost is not an invoice. The [evidence and limitations](docs/limitations.md) explain the benchmark and why independent validation is still needed.

## Contributing

Start with [how the code is organized](docs/architecture.md). See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, tests, and sanitized feedback. Report security issues privately as described in [SECURITY.md](SECURITY.md).

## License

Tula is licensed under [Apache-2.0](LICENSE).
