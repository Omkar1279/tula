"""Plugin seams: first-party plugins load through entry points and pass the same contract checks as third parties."""

import importlib.util

import pytest

from samples import LOGS, ROOT, p
from tula import plugins, testing

EXAMPLE = ROOT / "examples/plugin-template/tula_example_prices.py"


def test_first_party_plugins_load_through_entry_points():
    assert "spark.executor.instances=" in plugins.load("adapters", "spark").settings(p.config, p)
    testing.check_collector(
        plugins.load("collectors", "spark"), LOGS / "spark35", {"fixture_narrow", "fixture_shuffle", "fixture_skewed"}
    )
    with pytest.raises(ValueError, match="installed"):
        plugins.load("prices", "missing")


def test_every_bundled_price_list_meets_the_contract():
    """Each region of each cloud, so that a refresh by scripts/update_prices.py can't ship an empty or broken list. The
    shortest, gcp-europe-west5, had 89 machine types on Dec 27, 2026.
    """
    provider = plugins.load("prices", "list")
    for path in (ROOT / "src/tula/data/prices").glob("*.csv"):
        for region in path.read_text().partition("\n")[0].split(",")[3:]:
            name = f"{path.stem}-{region}"
            testing.check_price_provider(provider, name)
            assert len(provider.prices(name)["machines"]) > 50, name


def test_the_example_plugin_meets_the_contract():
    spec = importlib.util.spec_from_file_location("tula_example_prices", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    testing.check_price_provider(module.ExamplePrices(), "any")
