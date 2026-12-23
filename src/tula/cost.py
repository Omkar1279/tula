"""What a run costs (docs/model.md#cost-and-break-even): the billing basis, the price of a cluster, break-even and the
cheapest count in closed form."""

import hashlib
import json
import math
from typing import NamedTuple

import numpy as np

from .schema import Config, Terms, WorkloadProfile, data


class Billing(NamedTuple):
    """How a run's cluster is billed (docs/model.md#cost-and-break-even). None of it is in an event log. Every node is
    billed for max(runtime + overhead_s, minimum) seconds, continuously, with the price file's minimum except on the
    window basis.
    'window': the application's share of a cluster that runs anyway: no overhead, no minimum.
    'lifecycle': a cluster per run, billed from creation to deletion. overhead_s, the provisioning, startup and
      teardown time outside the application, is required: measured or stated by the caller, never estimated here.
    'window+min': the minimum on the application window. It fits neither basis and stays the default of the decision,
      the CLI and the replays until the basis is selected explicitly.
    master: the master nodes' machine type; None prices them as the workers' type."""

    basis: str = "window+min"
    overhead_s: float | None = None
    master: str | None = None


def billed_terms(b: Billing, prices: dict) -> tuple[float, float]:
    """(overhead, minimum) in seconds for b, after checking that b states what its basis needs."""
    if b.basis not in ("window", "lifecycle", "window+min"):
        raise ValueError(f"unknown billing basis {b.basis!r}: window, lifecycle or window+min")
    if (b.basis == "lifecycle") != (b.overhead_s is not None):
        raise ValueError("the lifecycle basis needs the cluster's overhead_s, measured or stated; no other takes one")
    if b.overhead_s is not None and b.overhead_s < 0:
        raise ValueError(f"overhead_s {b.overhead_s} is negative")
    return b.overhead_s or 0, 0 if b.basis == "window" else prices["minimum_seconds"]


def terms(b: Billing, prices: dict) -> Terms:
    """What costs are priced on today, for a prediction to record and a trial's cost to be compared on."""
    values = json.dumps(prices, sort_keys=True, separators=(",", ":"), default=str)
    return Terms(
        billing=b.basis,
        prices=prices["source"],
        price_fingerprint=hashlib.sha256(values.encode()).hexdigest(),
        master=b.master,
        cluster_overhead_s=b.overhead_s,
    )


def rate(c: Config, prices: dict, master: str | None = None) -> float | None:
    """Price per second of c's cluster, in the price file's currency: every worker and each of the price file's master
    nodes at its machine's on-demand price plus the platform fee on its own vCPUs. The master is the workers' type
    unless `master` names another. Boot disks and storage are not included. None when a type isn't in the price file."""

    def node(t):  # per node-hour
        m = prices["machines"].get(t or "")
        return m and m["per_hour"] + m["vcpu"] * prices["platform_fee_per_vcpu_hour"]

    w, m = node(c.instance_type), node(master or c.instance_type)
    return None if w is None or m is None else (c.workers * w + prices["master_nodes"] * m) / 3600


def cost(c: Config, seconds: float, prices: dict, b: Billing = Billing()) -> float | None:
    """On-demand cost of one run of c taking `seconds`, in the price file's currency: rate × max(seconds + overhead,
    minimum). A measured, forecast or guarded runtime is costed the same way. None when c is unpriced."""
    overhead, minimum = billed_terms(b, prices)
    r = rate(c, prices, b.master)
    return None if r is None else r * max(seconds + overhead, minimum)


def current_cost(runs: list[WorkloadProfile], prices: dict, b: Billing = Billing()) -> float | None:
    """C₀, the baseline every saving is measured from: the median cost of the job's basis runs (one config)."""
    costs = [cost(runs[0].config, p.runtime_s, prices, b) for p in runs]
    return None if costs[0] is None else float(np.median(costs))


def break_even(baseline: float, c: Config, prices: dict, b: Billing = Billing()) -> float | None:
    """T_be in seconds: c costs less than `baseline` exactly when its runtime is under baseline / rate − overhead,
    and the same at T_be. None when no runtime is cheaper, because the overhead or the minimum alone costs the
    baseline or more, or when c is unpriced. T_be / T₀ is the most the job can slow down and still save; on the window
    basis it is rate(current) / rate(c), whatever the runtime model says."""
    overhead, minimum = billed_terms(b, prices)
    r = rate(c, prices, b.master)
    if r is None:
        return None
    affordable = baseline / r  # billed seconds per node the baseline pays for at c's rate
    return None if affordable <= max(overhead, minimum) else affordable - overhead


def economic_optimum(A: float, D: float, r: float, minimum: float = 0) -> tuple[float | None, str]:
    """Continuous cost (N+r) max(D+A/N, minimum), N > 0; D includes lifecycle overhead.
    None means no unique positive minimizer: increasing costs approach an excluded zero boundary;
    flat costs have every positive N as a minimizer. Infinity denotes an unattained limit as N grows.
    For A*r > 0 the minimum clips the smooth optimum at the kink A/(minimum-D).
    Enumeration still decides over allowed positive counts, including ties and SLA/resource constraints."""
    if min(A, D, r, minimum) < 0:
        raise ValueError("economic inputs must be nonnegative")
    if A * r == 0:
        if max(D, minimum) == 0:
            return None, "flat"
        if D == 0 and A > 0:  # r=0: flat until the minimum binds, increasing thereafter
            return A / minimum, "flat through kink"
        return None, "increasing"
    smooth = math.sqrt(A * r / D) if D else math.inf
    kink = A / (minimum - D) if minimum > D else math.inf
    optimum = min(smooth, kink)
    return optimum, "decreasing" if math.isinf(optimum) else "interior"


class TomlPrices:
    """First-party price provider plugin: the bundled price files."""

    def prices(self, name: str) -> dict:
        return data(f"prices/{name}")
