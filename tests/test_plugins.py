"""Plugin seams: first-party plugins load through entry points and pass the same contract checks as third parties."""

import importlib.util
from pathlib import Path

import pytest

from tula import plugins, testing
from samples import LOGS, p

EXAMPLE = Path(__file__).parents[1] / "examples/plugin-template/tula_example_prices.py"


def test_first_party_plugins_load_through_entry_points():
    assert "spark.executor.instances=" in plugins.load("adapters", "spark").settings(p.config)
    testing.check_price_provider(plugins.load("prices", "toml"), "gcp-us-central1")
    testing.check_collector(
        plugins.load("collectors", "spark"), LOGS / "spark35", {"fixture_narrow", "fixture_shuffle", "fixture_skewed"}
    )
    with pytest.raises(ValueError, match="installed"):
        plugins.load("prices", "missing")


def test_the_example_plugin_meets_the_contract():
    spec = importlib.util.spec_from_file_location("tula_example_prices", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    testing.check_price_provider(module.ExamplePrices(), "any")
