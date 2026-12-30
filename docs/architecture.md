# Architecture

**Calculations and wording are plain functions: they never open an event log, touch the history or print.** `spark.py`
reads logs, `store.py` keeps the history, `answer.py` works out one job's answer from it, and `cli.py` takes the options
and prints.

```text
event log ──▶ spark.py ──▶ WorkloadProfile ──▶ store.py ──▶ answer.py: the job's runs and suggestions
                                                                 │
                          trial.py     what did the trial show?  ▼
                          runtime.py   how long on fewer workers?   ┐
                          memory.py    would its tasks fit?         ├──▶ decision.py ──▶ report.py ──▶ terminal
                          cost.py      what would it cost?          ┘        │
                                                                             └──▶ store.py: the suggestion,
                                                                                  which the next run tests
```

## Where files go

| Folder | What belongs in it |
| --- | --- |
| `src/tula/` | The package: one flat module for each job |
| `src/tula/data/` | The data that ships with it: list prices, how each cloud bills, and the deadline margin, which is fitted and not edited by hand |
| `tests/` | A test file for each module, and what they share in `samples.py`. `fixtures/` holds only data: event logs and expected output |
| `benchmarks/` | The published runs, and the replay that checks Tula against them |
| `examples/` | What a user runs or copies: the demo and the plugin template |
| `scripts/` | What a maintainer runs: refreshing prices, making and sanitizing event logs |
| `docs/` | How Tula works, how to set it up, and its limits |

## What each file does

All of them are in `src/tula/`. Read them in this order:

| File | Its one job |
| --- | --- |
| `schema.py` | The records everything else passes around: `Config`, `WorkloadProfile`, `Prediction`, `Settings` |
| `cli.py` | The command and its options, and storing what a call says |
| `answer.py` | One job's answer: judges its trials, looks at the next step and saves the suggestion |
| `spark.py` | Turns an event log into a `WorkloadProfile`, and a `Config` into Spark settings |
| `eventlog.py` | Adds up one event log: its stages, its executors, its idle slots, and whether it can be trusted |
| `events.py` | Finds event logs, reads their lines and names the events and fields that Tula decodes |
| `runtime.py` | Which runs count, the runtime forecast, the next step, and what else changed between two runs |
| `memory.py` | Whether tasks still fit in memory on fewer workers |
| `cost.py` | Billing, the bundled price lists and break-even |
| `decision.py` | `decide()`: try one step fewer, or keep |
| `trial.py` | What a trial showed: keep, go back or can't tell yet, and which failures still count |
| `store.py` | The history |
| `report.py` | The wording of everything Tula prints |
| `wording.py` | Numbers, durations and lists as people read them |
| `plugins.py`, `testing.py` | The plugin interfaces, and the checks a plugin's own tests call |

Imports point one way: `data`, `schema`, `events` and `wording` import nothing from Tula, the calculations never import
`store`, `answer`, `report` or `cli`, and nothing imports `cli`.

## To change X, edit Y

| To change | Edit | Its tests |
| --- | --- | --- |
| A message | `report.py` | `test_cli.py`, and `tests/fixtures/expected/answers.txt` |
| An option | `cli.py` | `test_cli.py` |
| What goes into a job's answer, or when a suggestion is saved | `answer.py` | `test_cli.py` |
| How a number is written | `wording.py` | `test_wording.py`, `answers.txt` |
| Which event logs are found, and how they are read | `events.py` | `test_events.py` |
| Which event logs can be trusted, and where slot time went | `eventlog.py` | `test_eventlog.py` |
| What a run's profile or a trial's settings hold | `spark.py` | `test_spark.py` |
| A setting in `tula.toml` | `Settings` in `schema.py`, and `docs/configuration.md` | `test_cli.py` |
| The forecast | `runtime.py`, and `docs/model.md` | `test_runtime.py`, `benchmarks/replay.py` |
| When a step is suggested | `decision.py` | `test_decision.py`, `benchmarks/replay.py` |
| How a trial is judged | `trial.py` | `test_trial.py` |
| Prices or billing | `cost.py`. The price lists in `data/prices/` come from `scripts/update_prices.py`, except how each cloud bills, in `clouds.toml` | `test_cost.py`, `test_plugins.py` |

A module's tests are in the file named after it, except those of `answer.py` and `report.py`, which `test_cli.py` tests
through the command. The data they share is in `tests/samples.py`. To add a log source or a price list without changing
Tula, start from the [plugin template](../examples/plugin-template/README.md).

## Style

- Write functions. Use a class for a record (`NamedTuple` or `msgspec.Struct`), for a plugin, or for state that builds
  up over many events, as `EventLog` does. There are no base classes to extend.
- A name starting with `_` is used only in its own file.
- Give a file one job. Add a file for a new job, not for a few more functions.
- Follow PEP 8. Ruff checks it, with lines of up to 120 characters.

## Rules that must hold

- **Read-only.** Tula never changes a cluster or a job. It prints settings for a person to use.
- **Privacy.** SQL text and plans in an event log are never decoded, and Spark's reason for a failure is never kept. Of
  a SQL query, Tula checks only whether its end event has an error. Of the Spark settings, it stores only the
  numbers and switches that `_config`, `_kept` and `_kept_settings` in `spark.py` name.
- **A log is untrusted.** Its numbers are bounded (`Long` in `events.py`, `LARGEST` in `spark.py`), its lines have a
  largest size, and its text goes through `wording.printable` before it is stored or printed.
- **One decision path.** `decision.decide` serves the command and `benchmarks/replay.py`.
- **A suggestion is never changed.** It is stored as made, with its two limits, and the trial is judged on those alone.
  A later price or deadline can't change a verdict.
- **Verdicts aren't stored.** `trial.outcomes` works them out from the runs and suggestions, so the order in which logs
  are read can't matter. Beside those two, the history keeps only the last `--sla` and `--retry` of each job.
- **Reading a log twice changes nothing.** A stored run changes in two ways only: it takes a machine type when one is
  named, and a log that was cut short is replaced by the finished one.
- **A log that doesn't add up is never used.** `EventLog.faults` lists why, and any fault sets the run's
  completeness to 0. `EventLog.doubts` only reports. A new check must not flag an ordinary log.
- **The history's schema.** `store.connect` checks an existing file before anything writes, and refuses one from another
  version unchanged. A change to the tables or records raises `store.VERSION`.
- **Dollars are compared like for like.** A suggestion records what its cost was worked out on (`Terms`). A trial shows
  dollars only when today's prices are the same.

## Words used in the code

- **Basis**: the runs a forecast starts from: a job's usable ones at its latest configuration, on about
  as much input.
- **Break-even**: the runtime at which the smaller cluster costs as much as now. It is the cost limit of a trial.
- **Completeness**: the share of a run's planned tasks found in its log, or 0 for a log that doesn't add up.
- **Guarded runtime**: the slow end of the forecast plus a margin, which is checked against the deadline.
- **Slot**: room for one task: executors × cores.
- **Warm-up**: the extra time of each executor's first tasks, mostly the JVM compiling code.
