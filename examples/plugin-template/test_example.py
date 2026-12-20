from tula.testing import check_price_provider
from tula_example_prices import ExamplePrices


def test_example_prices_meet_the_contract():
    check_price_provider(ExamplePrices(), "any")
