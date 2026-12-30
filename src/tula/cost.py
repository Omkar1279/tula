"""What a run costs (docs/model.md#cost): how it is billed, the price of a cluster, and break-even."""

import csv
import hashlib
import json
from importlib.resources import files
from typing import NamedTuple

import numpy as np

from .schema import Config, Terms, WorkloadProfile, data


class Billing(NamedTuple):
    """How a run's cluster is billed. None of it is in an event log.
    'window': the application's share of a cluster that runs anyway, so its runtime alone.
    'lifecycle': a cluster per run, billed from creation to deletion. It needs overhead_s, the start-up and shutdown
      time outside the application, and the price list's minimum applies.
    master: the master's machine type; None: the workers'.
    """

    basis: str = "window"
    overhead_s: float | None = None
    master: str | None = None


def billed_terms(b: Billing, prices: dict) -> tuple[float, float]:
    """(overhead, minimum) in seconds for b, after checking that b states what its basis needs."""
    if b.basis not in ("window", "lifecycle"):
        raise ValueError(f"unknown billing {b.basis!r}: window or lifecycle")
    if (b.basis == "lifecycle") != (b.overhead_s is not None):
        raise ValueError('billing = "lifecycle" needs cluster_overhead_s, and no other billing takes it')
    if b.overhead_s is not None and b.overhead_s < 0:
        raise ValueError(f"cluster_overhead_s {b.overhead_s} is negative")
    return b.overhead_s or 0, 0 if b.basis == "window" else prices["minimum_seconds"]


def counted(machine: str | None, prices: dict) -> dict:
    """The price list with every machine at 1 an hour, for a type it has no price for: when all machines cost the same,
    the price cancels out of any comparison, so counting them is enough.
    """
    one = {"vcpu": 1, "memory_gib": 1, "per_hour": 1.0}
    return {**prices, "source": "machines counted", "platform_fee_per_vcpu_hour": 0.0, "machines": {machine: one}}


def terms(b: Billing, prices: dict) -> Terms:
    """What costs are worked out on today, for a suggestion to record and its trial to be compared on."""
    values = json.dumps(prices, sort_keys=True, separators=(",", ":"), default=str)
    overhead, minimum = billed_terms(b, prices)
    return Terms(
        billing=b.basis,
        prices=prices["source"],
        price_fingerprint=hashlib.sha256(values.encode()).hexdigest(),
        master=b.master,
        overhead_s=overhead,
        minimum_s=minimum,
    )


def rate(c: Config, prices: dict, master: str | None = None) -> float | None:
    """Price per second of c's cluster, in the price list's currency: every worker and each of the price list's master
    nodes at its machine's on-demand price plus the platform fee on its own vCPUs. The master is the workers' type
    unless `master` names another. Boot disks and storage are not included. None when a type isn't in the price list.
    """

    def node(t):  # per node-hour
        m = prices["machines"].get(t)
        return m and m["per_hour"] + m["vcpu"] * prices["platform_fee_per_vcpu_hour"]

    w, m = node(c.instance_type), node(master or c.instance_type)
    return None if w is None or m is None else (c.workers * w + prices["master_nodes"] * m) / 3600


def cost(c: Config, seconds: float, prices: dict, b: Billing = Billing()) -> float | None:
    """On-demand cost of one run of c taking `seconds`: rate × max(seconds + overhead, minimum). None when c is
    unpriced.
    """
    overhead, minimum = billed_terms(b, prices)
    r = rate(c, prices, b.master)
    return None if r is None else r * max(seconds + overhead, minimum)


def current_cost(runs: list[WorkloadProfile], prices: dict, b: Billing = Billing()) -> float | None:
    """What the job costs now: the median cost of its runs at one config."""
    costs = [cost(runs[0].config, p.runtime_s, prices, b) for p in runs]
    return None if costs[0] is None else float(np.median(costs))


def break_even(baseline: float, c: Config, prices: dict, b: Billing = Billing()) -> float | None:
    """The runtime at which c costs as much as `baseline`: any faster is cheaper. None when no runtime is, because the
    overhead or the minimum alone costs that much, or when c is unpriced.
    """
    overhead, minimum = billed_terms(b, prices)
    r = rate(c, prices, b.master)
    if r is None:
        return None
    affordable = baseline / r  # billed seconds per node the baseline pays for at c's rate
    return None if affordable <= max(overhead, minimum) else affordable - overhead


def default_prices(machine: str | None) -> str:
    """The price list for a machine type when none is named: its cloud, by how the clouds spell their types (m5.xlarge,
    Standard_D4s_v5, n2-standard-4), in one of its US regions.
    """
    if machine and "." in machine:
        return "aws-us-east-1"
    return "azure-eastus" if machine and machine.startswith("Standard_") else "gcp-us-central1"


class ListPrices:
    """The bundled list prices, named by cloud and region, such as aws-us-east-1.
    data/prices/ holds a CSV file per cloud, with a column per region, and clouds.toml, how each cloud bills.
    """

    def prices(self, name: str) -> dict:
        shared = data("prices/clouds")
        clouds, (cloud, _, region) = shared.pop("clouds"), name.partition("-")
        if cloud not in clouds:
            raise ValueError(f"no price list {name!r}: write aws, azure or gcp, then its region, such as aws-us-east-1")
        header, *rows = csv.reader(files("tula").joinpath(f"data/prices/{cloud}.csv").read_text().splitlines())
        regions = header[3:]
        if region not in regions:
            raise ValueError(f"no price list {name!r}: its regions are {', '.join(f'{cloud}-{r}' for r in regions)}")
        column = header.index(region)
        return {
            **shared,
            **clouds[cloud],
            "source": f"{clouds[cloud]['source']}, {region}, {shared['fetched']}",
            "machines": {
                row[0]: {"vcpu": float(row[1]), "memory_gib": float(row[2]), "per_hour": float(row[column])}
                for row in rows
                if row[column]
            },
        }
