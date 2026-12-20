# Contributing to Tula

Tula is an experimental alpha. Focus improvements on event-log ingestion, worker-count estimates, cost decisions, documentation, and checked predictions.

## Development setup

Use Python 3.12 or newer and [uv](https://docs.astral.sh/uv/):

```sh
git clone https://github.com/Omkar1279/tula.git
cd tula
uv sync --frozen
uv run --frozen pytest -q
sh examples/demo/run.sh
```

The [offline demo](examples/demo/README.md) uses a temporary database. The CI workflow also checks the [price-provider plugin example](examples/plugin-template/README.md).

## Issues and pull requests

Open a bug report with the command, expected behavior, actual behavior, Tula and Spark versions, and a minimal sanitized reproduction. For prediction errors, include worker counts, predicted and observed runtimes, SLA, billing basis, and costs where available. Describe input size, shuffle volume, executor layout, machine type, and partition settings without revealing customer data. Sanitized benchmark feedback from independent runs is especially useful; say whether runs shared a cluster and whether code and input were held constant.

For a change, open an issue first when its behavior or scope is substantial. Keep pull requests focused, explain the evidence, add a regression test for behavior changes, and run the commands above. Keep benchmark observations distinct from fitted assumptions. Do not change a decision policy only to improve presentation or an in-sample result.

**Never submit credentials, customer data, raw production Spark event logs, unsanitized excerpts, local databases, or private paths.** Spark logs can include SQL text, host names, bucket names, user names, and configuration secrets. Share a synthetic example or a carefully reviewed sanitized excerpt instead. See [SECURITY.md](SECURITY.md) for private vulnerability reports.
