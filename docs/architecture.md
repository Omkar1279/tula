# Architecture

**Calculations and wording are plain functions: they never open an event log, touch the history or print.** `spark.py` reads logs, `store.py` keeps the history, and the commands in `cli.py` connect the parts. Every command has the same shape: load → decide → show → record.

```text
event log ──▶ spark.py ──▶ WorkloadProfile ──▶ store.py ──▶ the history (SQLite)
                                                                 │ the job's runs
                                                                 ▼
             runtime.py  how long would it take?    ┐
             cost.py     what would it cost?        ├──▶ decision.py ──▶ report.py ──▶ terminal
             stage.py    would its tasks fit?       ┘          │
                                                               └──▶ store.py: the trial prediction,
                                                                    which the next matching run checks
```

## What each file does

All of them are in `src/tula/`. Read them in this order:

| File | Its one job |
| --- | --- |
| `schema.py` | The records everything else passes around: `Config`, `WorkloadProfile`, `Prediction`, `Settings` |
| `cli.py` | The commands and their options |
| `spark.py` | Turns a Spark event log into a `WorkloadProfile` |
| `runtime.py` | Which runs count, and the two-number runtime estimate |
| `cost.py` | Billing, prices and break-even |
| `decision.py` | `decide()`: judges every worker count and picks at most one to test |
| `store.py` | The history, and which run checks which prediction |
| `report.py` | The wording of everything Tula prints |
| `stage.py` | The experimental stage estimator, and the memory check that `decide()` uses |
| `evaluation.py` | Judges estimates and decisions on saved runs, for `accuracy --research` and the benchmarks |
| `plugins.py`, `testing.py` | The plugin interfaces, and the checks a plugin's own tests call |
| `model.py` | Re-exports the calculation modules' names for benchmarks and notebooks; `src/` never imports it |

Imports point one way: `schema` imports nothing from Tula, the calculations never import `store`, `report` or `cli`, and nothing imports `cli`.

## To change X, edit Y

| To change | Edit | Its tests |
| --- | --- | --- |
| A message or a table | `report.py`; fixed messages are grouped at its top | `test_cli.py`, golden files in `tests/fixtures/expected/` |
| A command or an option | `cli.py` | `test_cli.py` |
| What is read from an event log | `spark.py` | `test_spark.py` |
| A setting in `tula.toml` | `Settings` in `schema.py`, and `docs/configuration.md` | `test_cli.py` |
| The runtime estimate | `runtime.py`, and `docs/model.md` | `test_runtime.py` |
| Prices or billing | `cost.py`; the price files are in `data/prices/` | `test_cost.py` |
| Why a worker count is rejected | `_rejection()` in `decision.py` | `test_decision.py` |
| How a trial is matched to its prediction | `store.py` | `test_store.py` |

Each module's tests are in the file named after it, and the data they share is in `tests/samples.py`. To add a collector or a price source without changing Tula, start from the [plugin template](../examples/plugin-template/README.md).

## Style

- Write functions. Use a class for a record (`NamedTuple` or `msgspec.Struct`), for a plugin, or for state that builds up over many events, as `_Log` does in `spark.py`. There are no base classes to extend.
- A name starting with `_` is used only in its own file.
- Give a file one job. Add a file for a new job, not for a few more functions.

## Rules that must hold

- **One decision path.** `decision.decide` serves `tula recommend` and `evaluation.evaluate`, the benchmark decision check. Defaults differ: `decide` uses the `two-number` estimator; `evaluate` keeps the `stage` estimator for that benchmark comparison. The golden reports check that `recommend` prints nothing `decide()` didn't compute. `tula predict` is hidden and deprecated; `recommend --dry-run` replaces it.
- **Trial matching.** A run is the trial of the latest prediction made before it started with the same job and `Config.hash()`. Only one prediction per (job, config hash) is open at a time. A run under `MIN_COMPLETENESS` (0.99) marks its trial failed. Adding or changing a `Config` field changes every hash.
- **Ingesting twice changes nothing.** `store.add_run` inserts or ignores by application id.
- **Read-only exploring.** Only `ingest`, and `recommend` without `--dry-run`, open the history for writing. Every other command opens SQLite with `?mode=ro`, and a read-only open never creates a file.
- **The history's schema.** `store.connect` checks an existing file (version 2, its columns, foreign keys and indexes, no triggers) before anything writes, and refuses an unsupported one unchanged with `UnsupportedSchemaError`.
- **Savings are compared like for like.** A trial prediction records its billing basis, price source, price fingerprint, master type and cluster overhead. A trial priced on anything else, or on unrecorded terms, claims no saving.
- **Privacy.** SQL text and plans in an event log are never decoded, and raw Spark settings are never stored.
- **Plugins.** Collectors, price providers and engine adapters load by entry point (`tula.collectors`, `tula.prices`, `tula.adapters` in `pyproject.toml`). The first-party ones register the same way.
- **Fitted data.** `data/constants.toml` and `data/instances/gcp.toml` are fitted from benchmark grids; don't hand-edit them.

## Words used in the code

- **Basis runs**: a job's complete runs at its latest configuration; every prediction starts from them.
- **Billing basis**: how a run is billed: `window`, `lifecycle` or `window+min` ([configuration](configuration.md)).
- **Break-even**: the runtime at which a smaller cluster costs as much as now.
- **Completeness**: the share of a run's planned tasks found in its log.
- **Guarded runtime**: the high end of the estimate plus a margin; this is what is checked against the SLA. It is not a calibrated p95.
- **SLA**: the runtime limit the user gives.
- **Trial**: one run at the worker count Tula proposed. **Scored** means a run has checked the prediction, and **conditions held** means nothing else changed.
- **Warm-up**: the extra time of each executor's first tasks, mostly JIT compilation.

The equations are in [the model guide](model.md), and what Tula can't do is in [limitations](limitations.md).
