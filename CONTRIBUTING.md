# Contributing

Use Python 3.12 and `uv sync --frozen`, then run `uv run --frozen pytest -q`. Keep changes focused on event-log ingestion, worker-count estimation, cost decisions and checked predictions. Add a regression test for behavior changes and keep benchmark observations separate from fitted assumptions. Do not commit raw event logs, credentials, databases or generated outputs. Open an issue with a reproducible log excerpt sanitized of project, bucket, host, user and query details before proposing a new model or policy.
