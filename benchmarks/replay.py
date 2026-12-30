"""Would Tula have been right? This asks it about each published run, then checks the answer against the run that really
happened on the smaller cluster.

    uv run --frozen python benchmarks/replay.py

It prints one line per step down, and it exits with an error if a step that Tula suggested cost more.
"""

from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import fmean, median

import msgspec

from tula.cost import ListPrices
from tula.decision import Decision, decide
from tula.schema import WorkloadProfile

HERE = Path(__file__).parent


def steps() -> list[tuple[str, Decision, float, float]]:
    """(job, Tula's decision, the runtime there really was, what it saved) for each worker count and the next smaller
    one that ran, with everything else the same.
    """
    groups = defaultdict(lambda: defaultdict(list))
    for name in ("dataproc-grid-n2", "dataproc-allocation-n2"):
        for p in msgspec.json.decode((HERE / f"{name}.json").read_bytes(), type=list[WorkloadProfile]):
            # the grid ran each worker count on a cluster of its own; the other set resized two clusters
            cluster = p.app_id.split("_")[1] if "allocation" in name else "grid"
            if p.job.startswith("grid_"):
                key = cluster, p.job, p.config.input_split_bytes >> 20
                groups[key][p.config.workers].append(p)
    prices, found = ListPrices().prices("gcp-us-central1"), []
    for (_, job, _), counts in sorted(groups.items()):
        for now, fewer in pairwise(sorted(counts, reverse=True)):
            d, took = decide(counts[now], fewer, prices), median(p.runtime_s for p in counts[fewer])
            found.append((job, d, took, 1 - (fewer + 1) * took / ((now + 1) * d.runtime_s)))  # with one master
    return found


def main() -> None:
    found = steps()
    for job, d, took, saved in found:
        answer = f"try {d.fewer}" if d.tries else f"keep {d.now} ({d.why})"
        print(
            f"{job:13} {d.now} → {d.fewer} workers: {answer:9} forecast {d.forecast.point:5.1f}–{d.forecast.high:5.1f}"
            f" s, took {took:5.1f} s, saved {saved:4.0%}"
        )
    tried = [(d, took, saved) for _, d, took, saved in found if d.tries]
    cheaper = [saved for *_, saved in tried if saved > 0]
    off = fmean(abs(d.forecast.point / took - 1) for d, took, _ in tried)
    slower = max(took / d.runtime_s - 1 for d, took, _ in tried)
    print(
        f"\n{len(found)} steps, {len(tried)} tried, {len(cheaper)} of them cheaper, by {min(cheaper):.0%} to "
        f"{max(cheaper):.0%}. Forecasts were off by {off:.0%} on average, and the slowest trial took {slower:.0%} more."
    )
    if len(cheaper) < len(tried):
        raise SystemExit("a suggested step cost more")


if __name__ == "__main__":
    main()
