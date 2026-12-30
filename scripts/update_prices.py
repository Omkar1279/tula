"""Refresh the bundled list prices, src/tula/data/prices/, in about 4 minutes and without a cloud account:

    uv run --frozen python scripts/update_prices.py
    TULA_REGEN=1 uv run --frozen pytest tests/test_cli.py   # the expected answers show the prices' date
    uv run --frozen pytest

- AWS and Google Cloud: Vantage's open data, https://instances.vantage.sh (MIT, see LICENSE-vantage.txt beside the
  prices). An AWS price is EC2 plus the EMR fee, for the machine types EMR offers in that region.
- Azure: Microsoft's Retail Prices API, https://learn.microsoft.com/rest/api/cost-management/retail-prices. It has no
  machine sizes, so the vCPUs and memory come from Vantage.

Prices are Linux, on demand, in USD per hour. Left out: GPU and shared-core machines, which Tula doesn't support; local
and wavelength zones; and Azure's constrained-core sizes, whose names give two vCPU counts.
"""

import csv
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

PRICES = Path(__file__).parents[1] / "src/tula/data/prices"
VANTAGE = "https://instances.vantage.sh/{}instances.json"
AZURE = "https://prices.azure.com/api/retail/prices?"
REGION = re.compile(r"[a-z]+(-[a-z]+)+-?\d+")  # us-gov-west-1 or europe-west10, but no us-east-1-atl-1
NOT_LINUX_ON_DEMAND = re.compile(r"Windows|Spot|Low Priority|Dedicated Host|Cloud ?Services")


def fetch(url: str):
    """The JSON at url; waits and tries again when the server is busy or the connection drops."""
    request = urllib.request.Request(url, headers={"User-Agent": "price-list-update/1.0"})
    for wait in (5, 10, 20, 40, None):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.load(response)
        except urllib.error.URLError as error:
            refused = isinstance(error, urllib.error.HTTPError) and error.code < 500 and error.code != 429
            if refused or wait is None:
                raise
            time.sleep(wait)


def vantage(cloud: str) -> list[dict]:
    """A cloud's machine types, by the folder its data is in, without the GPU ("2X K80") and shared-core ones."""
    return [m for m in fetch(VANTAGE.format(cloud)) if m["GPU"] in (0, "0", "", None) and not m.get("shared_cpu")]


def by_region(machine: dict) -> dict[str, float]:
    """The machine's price in each region, with the EMR fee where there is one."""
    return {
        region: float(price["linux"]["ondemand"]) + float(price.get("emr", {}).get("emr") or 0)
        for region, price in machine["pricing"].items()
        if REGION.fullmatch(region) and float(price.get("linux", {}).get("ondemand") or 0)
    }


def azure(region: str) -> dict[str, float]:
    """Each machine type's price in one region. Where a Windows price slips through, the Linux one is lower."""
    query = f"serviceName eq 'Virtual Machines' and priceType eq 'Consumption' and armRegionName eq '{region}'"
    url, prices = AZURE + urllib.parse.urlencode({"$filter": query}), {}
    while url:
        page = fetch(url)
        for item in page["Items"]:
            name, price = item["armSkuName"].strip(), item["retailPrice"]
            if price and not NOT_LINUX_ON_DEMAND.search(f"{item['productName']} {item['skuName']}"):
                prices[name] = min(price, prices.get(name, price))
        url = page["NextPageLink"]
    return prices


def azure_name(machine: dict) -> str:
    """The name Azure's own tools use: Standard_D4s_v5 for Vantage's "D4s v5"."""
    return "Standard_" + machine["pretty_name_azure"].removeprefix("Standard ").replace(" ", "_")


def write(cloud: str, machines: list[tuple[str, float, float, dict[str, float]]]) -> None:
    """One row per (type, vCPUs, GiB, price by region) and one column per region, blank where it isn't sold."""
    machines = sorted(m for m in machines if m[3])
    regions = sorted({region for *_, prices in machines for region in prices})
    with (PRICES / f"{cloud}.csv").open("w", newline="") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(["type", "vcpu", "memory_gib", *regions])
        for name, vcpu, memory, prices in machines:
            cells = (f"{prices[r]:.6f}".rstrip("0") if r in prices else "" for r in regions)
            out.writerow([name, f"{vcpu:g}", f"{memory:g}", *cells])
    print(f"{cloud}: {len(machines)} machine types, {len(regions)} regions")


def main() -> None:
    for cloud, path in (("aws", ""), ("gcp", "gcp/")):
        write(cloud, [(m["instance_type"], m["vCPU"], m["memory"], by_region(m)) for m in vantage(path)])
    sizes = [m for m in vantage("azure/") if not re.search(r"\d-\d", m["pretty_name_azure"])]
    regions = sorted({name.replace(" ", "").lower() for m in sizes for name in m["regions"].values()})
    with ThreadPoolExecutor(4) as pool:
        prices = dict(zip(regions, pool.map(azure, regions)))
    write(
        "azure",
        [
            (name, m["vcpu"], m["memory"], {r: found[name] for r, found in prices.items() if name in found})
            for m in sizes
            for name in [azure_name(m)]
        ],
    )
    clouds = PRICES / "clouds.toml"
    clouds.write_text(re.sub(r"(?m)^fetched = .*", f"fetched = {date.today()}", clouds.read_text(), count=1))


if __name__ == "__main__":
    main()
