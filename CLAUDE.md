# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# Tula: instructions for Claude

Tula predicts what a Spark job will cost under another configuration and checks each prediction against the next run. `README.md` says what it does today and `docs/limitations.md` what it doesn't. A maintainer's checkout may also hold private notes and benchmarks, ignored by Git; `CLAUDE.local.md` describes them when present.

## Coding priorities

Simple first, then fewer lines of code, then optimisation. Never trade simplicity for fewer lines, or either for speed.

- A few flat modules in `src/tula/`, one job each. Add a module only for a new job, and an abstraction or plugin seam only when a second use needs it.
- Few dependencies (msgspec, numpy, typer, zstandard). Prefer the standard library, or one library that does several jobs.
- Prefer declarative code when it is also shorter, such as msgspec structs whose field names spell Spark's JSON keys.
- Cut code that duplicates another check. Keep correctness checks, the history's schema check, the privacy rules and idempotent ingest even when they cost lines. The privacy rules: never decode SQL text or plans, and store no raw Spark settings.
- Optimise only after measuring on real data. Report `wc -l src/tula/*.py` and the measured speed.

## Product rules

- **One core idea: a checked prediction.** Every feature is built from Config, Run, Prediction and Score. A feature that needs another primitive is out of scope.
- **Keep the alpha small.** A change of behaviour or scope that is substantial starts as an issue (`CONTRIBUTING.md`).
- **No backward compatibility in the alpha.** Replace old code, commands and stored formats outright: no re-exports, deprecated aliases or migrations. A changed history format raises `store.VERSION`, and old files are refused unchanged.
- **Tula is read-only.** It never writes to production.
- **Public files cite only public material.** Code, tests, fixtures and docs in Git name no private note, plan or benchmark path. Use the published terms: "validation check", "benchmark decision check", "the supported worker-count trial".

## Commits

- Never add "Co-Authored-By: Claude" or any other Claude attribution line to commit messages. Ask before adding Claude attribution to a pull request description.
- Commit only when asked, on a branch, not on `main`.
- Stage files by name after reviewing them. Never commit a path that `.gitignore` lists, and never use `git add -f`.

## Architecture

`docs/architecture.md` maps the modules and lists the rules that must hold. Update it with any change that moves a job between files.

@docs/architecture.md

## Development

```bash
uv sync --frozen
uv run --frozen pytest -q                              # about 20 s: all pass but one strict xfail in test_stage.py, which is expected
uv run --frozen pytest tests/test_decision.py -k <name>  # one test
sh examples/demo/run.sh                                # the offline demo, as CI runs it
uv pip install --python .venv/bin/python --no-deps -e examples/plugin-template && .venv/bin/python -m pytest -q examples/plugin-template   # CI's plugin-contract step; uv sync removes the install
uvx ruff@0.17.8 check src tests benchmarks examples    # must report nothing
uvx ruff@0.17.8 format --check src tests benchmarks examples   # must report nothing; drop --check to format
uv build                                               # wheel and sdist into dist/
uv run --frozen tula ingest <logs> --instance-type <type>
uv run --frozen tula recommend <job> --sla 2m [--dry-run] [--explain]
uv run --frozen tula accuracy [<job>]
```

- Golden outputs live in `tests/fixtures/expected/`, and each comes from its own inputs:
    - profiles (`test_spark`) from the sanitized Spark 3.5 and 4.3 event logs in `tests/fixtures/eventlogs/`;
    - the CLI reports (`test_cli`) from those logs and from the saved grid runs in `benchmarks/results/dataproc-grid-n2.json`;
    - the demo transcript (`test_demo`) from `examples/demo/logs/`.
- Any change to report wording needs a regen. After a deliberate change, run `TULA_REGEN=1 uv run --frozen pytest` and review the diff.
- `tests/test_regression.py` checks that the replay backtest on `benchmarks/results/local-grid-m5.json` gets no worse for any job and kind of change. Raise one of its numbers only after a deliberate model change, and say why in the commit.
- `benchmarks/results/` holds the published benchmark results that tests read. Keep them tracked.

## Fixtures

- Regenerating the logs needs Java 17 and PySpark run through uv; see `tests/fixtures/make_eventlogs.py`.
- Committed event logs are sanitized. Review a regenerated log for host names, paths, user names and SQL before committing it (`CONTRIBUTING.md`).

## Maintenance

Writing, changing, reviewing or refactoring any code, tests included, must follow the two files below. Their "Done means" steps finish every code change. `/maintain` runs the full pass; give it a path, `deslop` or `optimize` to narrow it.

@.claude/skills/maintain/references/coding-standards.md
@.claude/skills/maintain/references/invariants.md
