"""A third-party price provider. Installed, it is chosen with `price_provider = "example"` in tula.toml.

The numbers below are made up to show the shape; a real plugin would load them from its cloud's price list, with the
source and date of every price.
"""


class ExamplePrices:
    def prices(self, name: str) -> dict:
        return {
            "source": "example values, not real prices",
            "currency": "USD",
            "platform_fee_per_vcpu_hour": 0.0,
            "minimum_seconds": 60,
            "min_workers": 1,  # self-managed Spark: one worker is a cluster
            "master_nodes": 1,
            "machines": {"example-4": {"vcpu": 4, "memory_gib": 16, "per_hour": 0.2}},
        }
