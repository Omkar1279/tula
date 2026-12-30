"""Reads the files bundled in this folder."""

import csv
import tomllib
from importlib.resources import files

_HERE = files(__name__)


def toml(name: str) -> dict:
    """What a TOML file holds, by its path in this folder: prices/clouds."""
    return tomllib.loads(_HERE.joinpath(f"{name}.toml").read_text())


def table(name: str) -> list[list[str]]:
    """The rows of a CSV file, its header first."""
    return list(csv.reader(_HERE.joinpath(f"{name}.csv").read_text().splitlines()))
