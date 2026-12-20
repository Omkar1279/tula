# tula-example-prices

A minimal Tula price-provider plugin. Copy this folder to write your own:

1. Rename the package and the class, and load real prices with their source and date.
2. Register the class under the `tula.prices` entry-point group in `pyproject.toml`.
3. Keep `test_example.py`: it runs Tula's contract checks (`tula.testing.check_price_provider`).
4. From the Tula repository root, run `uv pip install --python .venv/bin/python --no-deps -e examples/plugin-template`, then set `price_provider = "example"` in `tula.toml`. The local Tula package is installed by `uv sync --frozen` first.

Collectors (`tula.collectors`) and engine adapters (`tula.adapters`) register the same way; see `tula.plugins`.
