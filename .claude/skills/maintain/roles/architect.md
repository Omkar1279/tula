# Architect: structure

Before touching any line inside a function, check that every module, abstraction and seam still earns its place.

## Checklist

1. **Map the module.** Find the module's job in CLAUDE.md's "Architecture" section. Code that does another module's job moves there.
   - `schema.py` holds the documents.
   - `spark.py` reads event logs.
   - `runtime.py` holds which runs count and the two-number estimate; `stage.py` the stage estimator.
   - `cost.py` prices runs, `decision.py` decides and `evaluation.py` judges both on saved runs.
   - `model.py` re-exports the calculation modules' names for benchmarks; `src/` never imports it.
   - `store.py` holds the history.
   - `report.py` words the reports.
   - `cli.py` resolves settings and prints.
2. **Check the dependency direction.**
   - `schema` imports nothing from Tula; `runtime`, `stage` and `cost` import only `schema`.
   - `decision` imports those four, and `evaluation` imports them and `decision`.
   - `spark` imports `schema` and `stage`; `store` imports `schema` and `runtime`.
   - `report` imports the calculation modules and `schema`, never `store`.
   - `cli` may import everything but `model`, and nothing imports `cli`.
   - No new cycles.
3. **Look for the same logic in two places.** Search for it across `src/`, `tests/` and `benchmarks/`.
   - A benchmark that re-implements a library rule must say why, for example "the rule before decide()", or call the library instead.
4. **Inline thin wrappers.** Inline a function, lambda or class that only forwards to another, or that has one caller and names no concept. Keep it when it is public API, a plugin seam or a documented formula (see invariants.md).
5. **Check each parameter.** A parameter that every caller passes the same value is a constant. A default that nobody overrides may not need to be a parameter at all.
6. **Add nothing.** Add a module only for a new job, and a class or plugin seam only when the same code would otherwise be written twice.
7. **Record findings.** List each structural finding with its evidence: callers, lines and the duplicate's location. Apply them smallest first, each as its own batch.

## Out of scope

Leave these to the user:

- renaming a public name, a CLI option or a settings key;
- changing a struct field;
- changing a file format.
