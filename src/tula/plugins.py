"""Plugin seams (proposal §4): collectors turn engine telemetry into WorkloadProfiles, price providers return price
files, engine adapters own the engine's settings and runtime model. Plugins register through entry points in the
groups tula.collectors, tula.prices and tula.adapters; the first-party ones register the same way."""
from importlib.metadata import entry_points
from pathlib import Path
from typing import Protocol

from .schema import Config, WorkloadProfile


class Collector(Protocol):
    def find(self, paths: list[Path]) -> tuple[list[list[Path]], list[tuple[Path, str]]]: ...
    def collect(self, files: list[Path], instance_type: str | None) -> WorkloadProfile: ...


class PriceProvider(Protocol):
    def prices(self, name: str) -> dict: ...  # the shape of data/prices/*.toml; tula.testing checks it


class EngineAdapter(Protocol):
    engine: str
    def settings(self, config: Config) -> str: ...
    def runtime(self, profile: WorkloadProfile, new: Config, delta_wave: float, move) -> float: ...  # move: model.Move


def load(group: str, name: str):
    """An instance of the plugin registered as `name` in the entry-point group tula.<group>."""
    found = {e.name: e for e in entry_points(group=f"tula.{group}")}
    if name not in found:
        raise ValueError(f"no {group} plugin {name!r}; installed: {sorted(found)}")
    return found[name].load()()
