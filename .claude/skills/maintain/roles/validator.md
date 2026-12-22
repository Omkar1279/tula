# Validator: prove nothing changed

Run the commands from the repository root. Put every capture in a temporary directory, never in the repository.

## Baseline

1. **Copy the tree.** Copy the working tree, without `.git`, `.venv`, caches or the private benchmarks' raw logs, to compare against at the end.
2. **Record the metrics:** `wc -l src/tula/*.py`, `uvx radon cc -s -a src/tula`, `uvx ruff@0.17.8 check src tests benchmarks examples --statistics` and `uv run --frozen pytest -q --durations=10`.
3. **Capture every output:**
   - `--help` for each command;
   - `tula --version`, and `sh examples/demo/run.sh` with its prediction ids, dates and temporary paths masked;
   - when the private benchmarks are present, each capture that the maintainer's private notes (see CLAUDE.md) list.
4. **Protect the repository.** Copy `benchmarks/results/`, the private benchmarks' results (when present) and `src/tula/data/` aside first, because the benchmarks overwrite them. Copy each output to the temporary directory. Restore the directories with a shell `trap`, even when a benchmark fails, and check that `git status` is unchanged.

## Verify, after each batch

Run Ruff, then the tests for what changed. If `src/` or a benchmark changed, also run the full suite and the capture. Compare the captures with `diff -r`, masking only elapsed seconds, pytest timings, the capture's path, and the demo's prediction ids, dates and temporary paths. Any other difference fails the batch.

## Final

1. **Compare** a last capture with the baseline.
2. **Check the plugin contract,** as CI does. `uv sync --frozen` removes the template again:

   ```bash
   uv pip install --python .venv/bin/python --no-deps -e examples/plugin-template
   .venv/bin/python -m pytest -q examples/plugin-template
   uv sync --frozen
   ```

3. **Check the tree.** `git status` must match the baseline, apart from this pass's files.
4. **Report** before and after: lines, average and worst complexity, the Ruff count, tests and the measured speeds. Then give the equivalence result and the unresolved issues.
