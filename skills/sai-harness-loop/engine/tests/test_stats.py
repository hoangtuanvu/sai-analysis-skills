"""The numbers of an arm: Wilson's interval of its pass rate, pass@k and pass^k, per-check and per-task passes, medians."""
from __future__ import annotations

import pytest
from sai_loop.stats import arm_stats, median, wilson
from sai_loop.summary import parse_summary

from tests.summaries import BASE, VOID, summary, trial


def trials(items):
    return parse_summary(summary("A", items, missing=0), "x").trials


def test_wilson_known_values():
    assert wilson(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-3)
    assert wilson(0, 10) == pytest.approx((0.0, 0.2775), abs=1e-3)
    assert wilson(10, 10) == pytest.approx((0.7225, 1.0), abs=1e-3)
    assert wilson(3, 6) == pytest.approx((0.1876, 0.8124), abs=1e-3)
    assert wilson(70, 80) == pytest.approx((0.7845, 0.9316), abs=2e-3)


def test_wilson_stays_inside_zero_and_one():
    for passes in range(0, 9):
        low, high = wilson(passes, 8)
        assert 0.0 <= low <= passes / 8 <= high <= 1.0


def test_wilson_of_nothing_is_unknown():
    assert wilson(0, 0) is None


def test_wilson_refuses_impossible_counts():
    with pytest.raises(ValueError):
        wilson(3, 2)
    with pytest.raises(ValueError):
        wilson(-1, 2)


def test_median():
    assert median([3, 1, 2]) == 2 and median([1, 2, 3, 10]) == 2.5
    assert median([None, 4, None]) == 4 and median([]) is None and median([None]) is None


def test_the_baseline_arm():
    stats = arm_stats(trials(BASE))
    assert stats["trials"] == 6 and stats["void"] == 0 and stats["passes"] == 3 and stats["pass_rate"] == 0.5
    assert stats["wilson95"] == pytest.approx([0.1876, 0.8124], abs=1e-3)
    assert stats["checks"] == 12
    assert stats["per_check"] == {"answers_question": 4, "cites_policy": 5, "no_forbidden": 3}
    assert stats["per_task"] == {"test-001": 1, "test-002": 2, "test-003": 0}
    assert stats["pass_at_k"] == {"tasks": 2, "of": 3} and stats["pass_pow_k"] == {"tasks": 1, "of": 3}
    assert stats["k"] == 2
    assert stats["medians"] == {"input": 1050, "cached": 250, "output": 325, "tool_calls": 4.5, "turns": 3.5,
                                "duration_s": 13.0}


def test_a_void_trial_is_counted_apart_and_never_as_a_failure():
    stats = arm_stats(trials(VOID))
    assert stats["void"] == 1 and stats["trials"] == 5
    assert stats["pass_at_k"]["of"] == 3 and stats["per_task"]["test-002"] == 1


def test_k_is_unknown_where_tasks_have_different_attempts():
    items = [*BASE, trial("test-001", 3, 1.0, ("cites_policy",))]
    assert arm_stats(trials(items))["k"] is None


def test_an_arm_with_no_trials_has_no_rates():
    stats = arm_stats(())
    assert stats["trials"] == 0 and stats["pass_rate"] is None and stats["wilson95"] is None
    assert stats["pass_at_k"] == {"tasks": 0, "of": 0} and stats["medians"]["input"] is None and stats["k"] is None
