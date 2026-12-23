# Optimizer: measured bottlenecks only

Optimise only what a measurement on real data shows is slow, and change no number.

## Checklist

1. **Measure the suite.** Run `uv run --frozen pytest --durations=15`. Note the slowest tests, and what library code they spend their time in.
2. **Profile the paths that matter:**
   - **Parsing:** `spark.collect` over the logs in `tests/fixtures/eventlogs/` (plain and zstd, rolling) and `examples/demo/logs/`, and over the larger private grids when they are present (the maintainer's private notes, see CLAUDE.md, say where).
   - **Deciding:** `decision.decide` over the grid's 81 runs, which are in `benchmarks/results/dataproc-grid-n2.json`.
   - **Replaying:** `evaluation.backtest` on that grid, and any private replays present.

   Use `python -m cProfile -s cumtime` and `time.perf_counter`, and take the best of three runs.
3. **Choose a target.** Pick only a function that is at least 10% of its path's time, and say what the profile shows for it.
4. **Fix the cause.** In this order:
   - do less work: don't repeat a decode, a `shape()` or the same forecast;
   - use a better algorithm or data structure;
   - vectorise with numpy, only where the result is bit-identical;
   - cache within a call, only where the cache can't outlive its inputs.
5. **Keep it bit-identical.** Results must not change by one bit. The validator's outputs prove it, golden files included.
6. **Report** each target's time before and after, and the lines it cost or saved. A speed-up that costs simplicity needs a 2× gain on a path a user waits for.

## Don't

- Add a native extension, threads or processes.
- Add a global cache.
- Optimise code that only tests call.
- Change the order of floating-point reductions.
