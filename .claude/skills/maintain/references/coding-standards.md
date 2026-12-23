# Coding standards

CLAUDE.md's "Coding priorities" rank the trade-offs. This file adds the Python rules. It covers `src/`, `tests/`, `benchmarks/` and `examples/`.

## Every line earns its place

Before keeping a line, ask three questions:

- **Can it be deleted, simplified or replaced by code that already exists?** Search `src/tula/` before writing a helper.
- **Does this abstraction solve a problem that exists today?** A function, class or parameter needs a second caller or a name that explains a concept. Otherwise inline it.
- **Does this comment say something the code can't?** Good comments give a unit, a Spark default, a source (`docs/model.md` or Spark's own), an edge case or a reason. A comment in a public file never cites private material (see CLAUDE.md's "Product rules"). Delete comments that restate the code. Keep a docstring in prose; leave out "Args:" and "Returns:" sections.

## Python in this repository

- **Records.** Use `msgspec.Struct` for stored documents and `NamedTuple` for small immutable results. Use plain functions for behaviour. Otherwise add a class only for a plugin, or for state that builds up over many events, as `_Log` does in `spark.py`.
- **Control flow.**
  - Prefer an early return to nesting.
  - Use a chained conditional expression only for a priority list of short values, like the workload class in `WorkloadProfile.shape()`. Otherwise use `if`/`elif`.
  - Never nest a comprehension more than two `for` clauses deep.
- **Errors.**
  - The library raises `ValueError` saying what is wrong and what would fix it.
  - `cli.fail` turns an error into a message and exit 1; `typer.BadParameter` gives exit 2.
  - Catch only exceptions a caller can act on, at a boundary: event logs, settings or the history file.
  - Don't add defensive checks for states the types or earlier checks rule out.
- **Names** say what a value is. Units go in the name or its comment (`_s`, `_bytes`, `_gib`).
- **Constants.** Name a number at module level, with a comment giving its source. Don't leave magic numbers in function bodies.
- **Imports.**
  - Order the groups standard library, third-party, then `tula`.
  - `src/` imports one module per line; tests and benchmarks put a group on one line (`import json, math, re`), so Ruff's I001 is off there.
  - Use a local import only to break a cycle.
- **Tests.**
  - Name each test as a sentence about one behaviour, with a docstring for the scenario.
  - Assert exact values where they are known.
  - Test a module in the file named after it. Data or a helper that two test modules need lives in `tests/samples.py`.
- **Speed.** A change made for speed follows [the optimizer's checklist](../roles/optimizer.md).

## Ruff

`uvx ruff@0.17.8 check src tests benchmarks examples` must report nothing, and `uvx ruff@0.17.8 format --check src tests benchmarks examples` must find nothing to reformat. The line length, 120, and the lint exceptions with their reasons are in `pyproject.toml`.

Run `uvx ruff@0.17.8 format` on the files you change. It leaves comments and docstrings as written, so wrap those at 120 columns yourself.

## Done means

Finish every code change, however small, with these steps:

1. Review your own diff, hunk by hunk, against this file and `invariants.md`.
2. Ruff's check and format check are clean.
3. Run the tests for what changed. Run the full `uv run --frozen pytest` after any change to `src/` or a shared test helper. A golden test is never fixed by regenerating it, unless the change in output was the point.
4. If `src/` changed, report `wc -l src/tula/*.py`, as CLAUDE.md asks.
5. No added line in a public file names private material.
