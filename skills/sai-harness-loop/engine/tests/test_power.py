"""What the rule does to a candidate that is better, the same or worse in truth: the share of simulated comparisons it keeps.

30 tasks (tests/power.py), seeded. The bounds are generous: they hold the shape of the rule, not the digits, which keep-rule.md
gives. With its gain test off (the screen for harm alone) a real gain is kept almost always, a loss rarely, and a change that does
nothing about as often as a coin lands heads. With the test on, which is the default, a real gain is kept from four attempts
at least four times in five, a change that does nothing about one time in twenty, and a loss almost never."""
from __future__ import annotations

import pytest

from tests.power import keep_rate

RUNS = {2: 400, 4: 300, 8: 250}
SCREEN = {            # (delta, attempts): (lowest, highest) share kept with the gain test off; about 0.98, 0.48, 0.10 at two attempts
    (0.15, 2): (0.90, 1.00), (0.00, 2): (0.30, 0.65), (-0.10, 2): (0.00, 0.25),
    (0.15, 4): (0.90, 1.00), (0.00, 4): (0.30, 0.65), (-0.10, 4): (0.00, 0.12),
    (0.15, 8): (0.85, 1.00), (0.00, 8): (0.20, 0.60), (-0.10, 8): (0.00, 0.05),
}
DEFAULT = {           # the same with the gain test at its default level: about 0.63, 0.04, 0.00 at two attempts, 0.88, 0.05, 0.00 at four
    (0.15, 2): (0.48, 0.78), (0.00, 2): (0.00, 0.12), (-0.10, 2): (0.00, 0.03),
    (0.15, 4): (0.76, 0.97), (0.00, 4): (0.00, 0.13), (-0.10, 4): (0.00, 0.03),
    (0.15, 8): (0.88, 1.00), (0.00, 8): (0.00, 0.13), (-0.10, 8): (0.00, 0.03),
}


@pytest.mark.parametrize("delta,attempts", sorted(SCREEN))
def test_the_screen_alone_keeps_a_real_gain_and_rarely_a_loss_but_a_null_change_as_often_as_a_coin(delta, attempts):
    low, high = SCREEN[(delta, attempts)]
    assert low <= keep_rate(delta, attempts, RUNS[attempts], gain_alpha=1.0) <= high


@pytest.mark.parametrize("delta,attempts", sorted(DEFAULT))
def test_the_default_rule_keeps_a_real_gain_from_four_attempts_and_almost_never_a_null_change_or_a_loss(delta, attempts):
    low, high = DEFAULT[(delta, attempts)]
    assert low <= keep_rate(delta, attempts, RUNS[attempts]) <= high


def test_more_attempts_do_not_make_a_real_gain_unreachable():
    """The old rule, a no-task-passes-fewer rule, kept a +15 point gain 1.2 % of the time at two attempts and never at eight."""
    assert keep_rate(0.15, 8, RUNS[8]) > 0.8 and keep_rate(0.15, 2, RUNS[2]) > 0.4


def test_the_gain_test_is_what_takes_a_null_change_from_a_coin_to_one_in_twenty():
    screen, gain = keep_rate(0.0, 4, RUNS[4], gain_alpha=1.0), keep_rate(0.0, 4, RUNS[4])
    assert screen > 0.30 and gain < 0.13
