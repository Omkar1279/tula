"""Numbers, durations and lists as people read them."""

import unicodedata
from typing import NamedTuple

NOTHING = 0.005  # a share up to this is shown as 0%
# Control characters, invisible ones such as those that turn text around, halves of characters, and line breaks
UNPRINTABLE = {"Cc", "Cf", "Cs", "Zl", "Zp"}


def printable(text: str) -> str:
    """Text from a file, without the characters that would give a terminal orders or forge a line of the report."""
    return "".join("\ufffd" if unicodedata.category(c) in UNPRINTABLE else c for c in text)


def workers(n: int) -> str:
    return f"{n} worker{'s' * (n != 1)}"


def money(x: float) -> str:
    return f"${x:.2f}" if x >= 1 else f"${x:.4f}"


def percent(x: float) -> str:
    return f"{abs(x):.0%}"


def listed(words: list[str]) -> str:
    return " and ".join([", ".join(words[:-1]), words[-1]] if len(words) > 1 else words)


def span(low: str, high: str) -> str:
    return low if low == high else f"{low}–{high}"


class Clock(NamedTuple):
    """Durations in one unit for a whole report: about(x) for a forecast, exact(x) for a limit or a measured run."""

    unit: str
    seconds: int  # in one unit

    def number(self, x: float) -> str:
        x /= self.seconds
        return f"{x:.0f}" if x >= 10 and self.unit != "h" else f"{x:.1f}"

    def about(self, low: float, high: float | None = None) -> str:
        return f"{span(self.number(low), self.number(low if high is None else high))} {self.unit}"

    def exact(self, x: float) -> str:
        return f"{x / self.seconds:.{2 if self.unit == 'h' else 1}f} {self.unit}"


def clock(runtime_s: float) -> Clock:
    if runtime_s < 600:
        return Clock("s", 1)
    return Clock("min", 60) if runtime_s < 36000 else Clock("h", 3600)


def change(low: float, high: float) -> str:
    """A saving between two shares, in words: 6–9% cheaper, 2–5% dearer, or between the two."""
    if max(abs(low), abs(high)) <= NOTHING:
        return "no cheaper" if low < 1e-9 else "less than 1% cheaper"
    if low < 0 < high:
        return f"between {percent(high)} cheaper and {percent(low)} dearer"
    less, more = sorted((abs(low), abs(high)))
    return f"{span(f'{100 * less:.0f}', f'{100 * more:.0f}')}% {'cheaper' if high > 0 else 'dearer'}"


def deadline(x: float) -> str:
    """A deadline as someone would say it."""
    unit, seconds = clock(x)
    return f"{x / seconds:g} {unit}"
