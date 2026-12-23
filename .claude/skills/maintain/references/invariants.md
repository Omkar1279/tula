# Invariants

A refactor changes none of the behaviour below, and neither do the "Rules that must hold" in `docs/architecture.md`. To change any of it on purpose, the change has to be the point of the work, and the commit says why.

## Numbers

- **Formulas.** The formulas are those of `docs/model.md`, as implemented.
  - Keep each expression's operand order. Golden reports and `Decision` equality compare floats exactly.
  - Keep the reduction functions: `np.median`, `sum` and `max`.
- **Exact pricing.** `rate`, `cost`, `break_even` and `billed_terms` stay generic over numbers. `test_cost.py` runs `Fraction`s through them, so they must use no `float()` and no numpy.
- **Two-number estimate.** `two_number` computes T₀ + W·(1/N − 1/N₀)/s, so N₀ gives T₀ exactly. Its range is zero wide at N₀.
- **Conformal bound.** `conformal` ranks at `ceil(round(q·(n+1), 9))`. Below 19 residuals there is no bound: it returns `None` and never clips.
- **Comparisons in `decide()`.**
  - A count is rejected when its guarded runtime is over the SLA; equal passes.
  - It is rejected when its cost is at or above the baseline.
  - Rejections are checked in the order of `RESOURCE`, then the SLA, then cost, then more workers than now.
  - Ties go to cost, then the guarded runtime, then the smaller change.
  - The optimum's tie keys are cost, point, distance from now, then workers.
- **Determinism.** Input order never changes a decision. The bootstrap is seeded with 0. The only clock read is a prediction's `created_at`, and the only unseeded random value is its `uuid4` id.

## Event logs (`spark.py`)

- **Privacy.**
  - A line is decoded only if it starts with one of the `_WANTED` prefixes, so SQL and plan events are never decoded.
  - A profile stores only the Spark settings that `_kept_settings` returns, which `collect` puts in `extensions["spark"]`.
- **Field names.** The names of `_S` fields spell Spark's JSON keys, with `_` for a space.
- **Task rows.** Each task row is laid out as `_row` writes it, `_SUMS` order and `_WIDTH` columns.
- **Rules kept as they are:**
  - Spark's `DEFAULTS` when a setting isn't in the log;
  - the completeness formula;
  - each `problems` message;
  - stage ids sorted numerically;
  - `first_wave_s`'s skew rule.

## Documents and the history

- **Struct fields.** Field names, their order and their defaults stay as they are for `Config`, `Stage`, `WorkloadProfile`, `Job` and `Settings`.
  - Profiles live in SQLite and in the golden JSON.
  - `Settings` refuses unknown keys.
- **SQLite.**
  - The `runs` column order in `_DDL` is fixed, because its `INSERT` is positional. Raise `store.VERSION` with any
    change to `_DDL`.
  - A `Prediction` is stored as JSON, as made. The columns after it hold what became of it, and `store.predictions`
    joins the two.
- **`Decision`.**
  - Its field order is fixed; tests unpack it as a 6-tuple.
  - Its verdict strings are fixed.
  - Its row keys are fixed.
  - `evidence` is split on `"; "`.
  - `report.HINTS` matches substrings of `decide()`'s `why`.

## Safety checks

These protect a user's history and their saving figures. Keep each check, its order and its message.

- **History schema.** `store.connect` checks an existing file before anything writes to it: `store.VERSION`, then
  the columns, foreign keys, triggers and indexes of `_DDL`. An unsupported file raises `UnsupportedSchemaError`
  and is left byte-identical. A read-only open never creates a file. `test_store.py` pins this.
- **Like-for-like savings.** A trial prediction's `Terms` record the billing basis, the price source, the price
  fingerprint (the SHA-256 of the whole price data, not just its source label), the master type and the cluster
  overhead. `report.priced_otherwise` names every one that differs from today's, and such a trial claims no saving.
- **Settings.** `recommend` refuses `workers` below 1 and `max_vcpus` below 1 before it decides anything.

## Command line

- **Output.** Output and `--help` stay byte-identical: `tests/fixtures/expected/` pins the reports and the demo transcript.
  - The first line of `recommend` is `<verdict>[ N workers]: <why>`. Scripts parse it.
  - `tula --version` prints the installed package's version, read from its metadata.
- **Exit codes.**
  - 0: success, including a duplicate ingest.
  - 1: a `fail()`, for nothing ingested, a missing history, an unsupported history schema, an unknown job or bad
    settings, such as a worker count or `max_vcpus` below 1.
  - 2: a bad argument.

## Public API

Some names look unused inside the repository but are part of the API. Keep:

- the entry-point plugins (`SparkCollector`, `SparkAdapter`, `TomlPrices`);
- the `plugins.py` Protocols;
- `testing.py`;
- every calculation function a benchmark imports, public or private;
- `Stage` fields that only the stored profile reads.

## Coupling between files

- **Benchmarks.** Private benchmarks, when present, import `tula` functions and each other by name; the maintainer's
  private notes (see CLAUDE.md) list those couplings.
- **Tests.**
  - Each module has one test file. `tests/samples.py` holds the data and helpers that several of them share; test
    modules never import from one another.
  - There is no `conftest.py` and no `__init__.py`, and none should be added.
