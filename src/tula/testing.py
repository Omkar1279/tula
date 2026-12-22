"""Contract checks for plugin authors (the plugin contract): call them from the plugin's own tests."""

from pathlib import Path

import msgspec

from .schema import WorkloadProfile


def check_price_provider(provider, name: str) -> None:
    """Prices have a source, a currency, billing and platform terms, and positive vCPUs, memory and hourly price per
    machine. `instances`, naming a bundled file of measured machine factors, is optional."""
    p = provider.prices(name)
    assert p["source"] and p["currency"] and p["minimum_seconds"] >= 0 and p["platform_fee_per_vcpu_hour"] >= 0
    assert p["min_workers"] >= 1 and p["master_nodes"] >= 0
    assert p["machines"], "no machine types"
    for machine, m in p["machines"].items():
        assert m["vcpu"] > 0 and m["memory_gib"] > 0 and m["per_hour"] > 0, machine


def check_collector(collector, logs: Path, jobs: set[str]) -> None:
    """A golden folder of telemetry yields complete profiles of the expected jobs, which survive a JSON round trip."""
    found, _ = collector.find([logs])
    profiles = [collector.collect(files, "test-machine") for files in found]
    assert {p.job for p in profiles} >= jobs and all(0 <= p.completeness <= 1 for p in profiles)
    for p in profiles:
        assert msgspec.json.decode(msgspec.json.encode(p), type=WorkloadProfile) == p
