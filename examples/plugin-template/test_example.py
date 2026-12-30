from tula_example_prices import ExamplePrices

from tula.testing import check_price_provider


def test_example_prices_meet_the_contract():
    check_price_provider(ExamplePrices(), "any")
