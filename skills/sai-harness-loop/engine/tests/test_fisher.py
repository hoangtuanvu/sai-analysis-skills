"""fisher_less: the one-sided Fisher exact test the keep rule applies to a task's passes and to a check's, candidate against
baseline. The probability that the candidate passes as rarely as it did, or more rarely, if both agents passed at the same rate."""
from __future__ import annotations

import itertools
from math import comb

import pytest
from sai_loop.stats import fisher_less, fisher_less_exact, significant_drop


def exact(c_pass: int, c_n: int, b_pass: int, b_n: int) -> float:
    """The same test by exact integer arithmetic, written apart from the engine's."""
    total, passes = c_n + b_n, c_pass + b_pass
    low = max(0, passes - b_n)
    return sum(comb(passes, x) * comb(total - passes, c_n - x) for x in range(low, c_pass + 1)) / comb(total, c_n)


def test_two_of_two_against_none_of_two_is_one_in_six():
    assert fisher_less(0, 2, 2, 2) == pytest.approx(1 / 6, rel=1e-12)


def test_a_hard_drop_at_small_k_is_not_significant_and_at_larger_k_it_is():
    assert fisher_less(0, 2, 2, 2) > 0.05 and fisher_less(0, 3, 3, 3) >= 0.05
    assert fisher_less(0, 4, 4, 4) == pytest.approx(1 / 70, rel=1e-12) and fisher_less(0, 4, 4, 4) < 0.05
    assert fisher_less(0, 8, 8, 8) == pytest.approx(1 / 12870, rel=1e-9)


def test_three_of_three_against_none_is_exactly_alpha_and_does_not_block():
    """1 / C(6, 3) is exactly 0.05: the rule says below alpha, so a float that lands a hair under must not decide it."""
    assert fisher_less(0, 3, 3, 3) == 0.05 and str(fisher_less_exact(0, 3, 3, 3)) == "1/20"
    assert significant_drop(0, 3, 3, 3, 0.05) == (0.05, False)
    assert significant_drop(0, 3, 3, 3, 0.06)[1] is True and significant_drop(0, 3, 3, 3, 0.04)[1] is False
    assert significant_drop(0, 4, 4, 4, 0.05)[1] is True


def test_the_boundary_is_decided_exactly_where_there_are_many_trials():
    """Past 60 trials the p is a float: within 1e-9 of alpha the exact fraction decides, against alpha as it was written."""
    from fractions import Fraction
    for table in ((20, 40, 30, 40), (10, 40, 22, 40), (25, 50, 36, 50)):
        p, flagged = significant_drop(*table, 0.05)
        exact_p = fisher_less_exact(*table)
        assert flagged == (exact_p < Fraction("0.05")) and p == pytest.approx(float(exact_p), rel=1e-9)


def test_the_same_or_a_better_rate_is_nowhere_near_significant():
    assert fisher_less(3, 8, 3, 8) > 0.5
    assert fisher_less(2, 2, 0, 2) == pytest.approx(1.0)
    assert fisher_less(5, 5, 0, 5) == pytest.approx(1.0)


def test_a_bigger_drop_is_a_smaller_p():
    series = [fisher_less(passes, 10, 9, 10) for passes in range(0, 10)]
    assert series == sorted(series) and series[0] < series[5] < series[9]


@pytest.mark.parametrize("c_n,b_n", [(2, 2), (4, 4), (5, 3), (8, 8), (12, 12)])
def test_it_is_the_exact_test_over_every_small_table(c_n, b_n):
    for c_pass, b_pass in itertools.product(range(c_n + 1), range(b_n + 1)):
        assert fisher_less(c_pass, c_n, b_pass, b_n) == pytest.approx(exact(c_pass, c_n, b_pass, b_n), rel=1e-9, abs=1e-15)


def test_it_stays_exact_where_a_check_counts_hundreds_of_trials():
    for table in ((100, 240, 130, 240), (28, 60, 40, 60), (0, 240, 20, 240), (200, 240, 205, 240)):
        assert fisher_less(*table) == pytest.approx(exact(*table), rel=1e-9)


def test_it_is_a_probability():
    for table in ((0, 1, 1, 1), (1, 1, 0, 1), (0, 5, 0, 5), (5, 5, 5, 5), (60, 60, 60, 60)):
        assert 0.0 <= fisher_less(*table) <= 1.0


@pytest.mark.parametrize("table", [(3, 2, 1, 2), (-1, 2, 1, 2), (1, 2, 3, 2), (0, 0, 0, 2), (0, 2, 0, 0)])
def test_impossible_counts_are_refused(table):
    with pytest.raises(ValueError):
        fisher_less(*table)
