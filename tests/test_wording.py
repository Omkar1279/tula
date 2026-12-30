"""Numbers and durations as people read them."""

from tula.wording import change, clock, money


def test_numbers_are_as_short_as_they_can_be():
    def exact(x):
        return clock(x).exact(x)

    assert [exact(x) for x in (599, 600, 35_999, 36_000)] == ["599.0 s", "10.0 min", "600.0 min", "10.00 h"]
    assert clock(60).about(9.9, 10) == "9.9–10 s" and clock(36_000).about(36_000) == "10.0 h"
    assert [money(x) for x in (0.99, 1)] == ["$0.9900", "$1.00"]
    assert [change(x, x) for x in (0, 0.005, 0.006)] == ["no cheaper", "less than 1% cheaper", "1% cheaper"]
