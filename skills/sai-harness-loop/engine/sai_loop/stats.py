"""The numbers of an arm: its trials counted the way the keep rule counts them, and the statistics beside them.

A trial passes when its reward is 1. A void trial (one the infrastructure lost) is counted apart and never as a failure. The
Wilson interval is of the pass rate over trials; it ignores that trials of one task are alike, so it is advice and never part
of the rule.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from fractions import Fraction

from .summary import Trial

Z95 = 1.96


def wilson(passes: int, n: int, z: float = Z95) -> tuple[float, float] | None:
    """Wilson's score interval of a pass rate, or None for no trials."""
    if passes < 0 or passes > n:
        raise ValueError(f"{passes} passes of {n} trials")
    if n == 0:
        return None
    p = passes / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


EXACT_UP_TO = 60                                                    # trials, both sides together, summed in exact integers


def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _check_counts(c_pass: int, c_n: int, b_pass: int, b_n: int) -> None:
    if not (0 <= c_pass <= c_n and 0 <= b_pass <= b_n and c_n > 0 and b_n > 0):
        raise ValueError(f"{c_pass} of {c_n} against {b_pass} of {b_n}: passes within trials, and trials on both sides")


def fisher_less_exact(c_pass: int, c_n: int, b_pass: int, b_n: int) -> Fraction:
    """`fisher_less` as the exact fraction it is, by integer arithmetic."""
    _check_counts(c_pass, c_n, b_pass, b_n)
    together, total = c_pass + b_pass, c_n + b_n
    floor = max(0, together - b_n)
    return Fraction(sum(math.comb(together, x) * math.comb(total - together, c_n - x) for x in range(floor, c_pass + 1)),
                    math.comb(total, c_n))


def fisher_less(c_pass: int, c_n: int, b_pass: int, b_n: int) -> float:
    """The one-sided Fisher exact p-value that the candidate passes less often than the baseline: the probability, if both
    drew their trials from agents that pass at the same rate, of passes as few as the candidate's (c_pass of c_n trials) or fewer,
    given the passes the two have together (c_pass + b_pass of c_n + b_n). It is the keep rule's test of a drop, for a task's
    passes and for a check's; read the other way round (the baseline's arguments first) it is the chance of a gain this large.
    Summed in exact integers up to 60 trials, which is every task, and in log space beyond, which is accurate to about 1e-12."""
    _check_counts(c_pass, c_n, b_pass, b_n)
    if c_n + b_n <= EXACT_UP_TO:
        return float(fisher_less_exact(c_pass, c_n, b_pass, b_n))
    together, total = c_pass + b_pass, c_n + b_n
    floor = max(0, together - b_n)
    log_all = _log_comb(total, c_n)
    terms = (math.exp(_log_comb(together, x) + _log_comb(total - together, c_n - x) - log_all) for x in range(floor, c_pass + 1))
    return min(1.0, math.fsum(terms))


def significant_drop(c_pass: int, c_n: int, b_pass: int, b_n: int, alpha: float) -> tuple[float, bool]:
    """(the p-value of the candidate's drop, and whether it is below alpha). Strictly below: 3 of 3 against 0 of 3 is exactly
    0.05, which is not below alpha = 0.05. Where the float is within 1e-9 of alpha, the exact fraction decides, against alpha
    read as the decimal it was written as."""
    p = fisher_less(c_pass, c_n, b_pass, b_n)
    if abs(p - alpha) > 1e-9:
        return p, p < alpha
    return p, fisher_less_exact(c_pass, c_n, b_pass, b_n) < Fraction(str(alpha))


def significant_gain(c_pass: int, c_n: int, b_pass: int, b_n: int, alpha: float) -> tuple[float, bool]:
    """(the chance of a gain this large if the two agents were the same, and whether it is below alpha): the candidate's
    passes against the baseline's, the test of a drop read the other way round, with the same strictness at the boundary."""
    return significant_drop(b_pass, b_n, c_pass, c_n, alpha)


def median(values: Iterable[float | None]) -> float | None:
    """The median of the numbers among `values`, or None for none."""
    numbers = sorted(value for value in values if value is not None)
    if not numbers:
        return None
    middle = len(numbers) // 2
    return numbers[middle] if len(numbers) % 2 else (numbers[middle - 1] + numbers[middle]) / 2


def passed(trial: Trial) -> bool:
    return trial.reward == 1


def arm_stats(trials: Sequence[Trial]) -> dict:
    """The statistics of one arm, over its trials that are not void."""
    counted = [trial for trial in trials if not trial.void]
    per_task: dict[str, list[bool]] = defaultdict(list)
    per_check: Counter[str] = Counter()
    for trial in counted:
        per_task[trial.task].append(passed(trial))
        per_check.update(name for name, ok in trial.checks.items() if ok)
    passes = sum(passed(trial) for trial in counted)
    interval = wilson(passes, len(counted))
    attempts = {len(outcomes) for outcomes in per_task.values()}
    return {
        "trials": len(counted), "void": len(trials) - len(counted), "passes": passes,
        "pass_rate": round(passes / len(counted), 4) if counted else None,
        "wilson95": [round(interval[0], 4), round(interval[1], 4)] if interval else None,
        "checks": sum(per_check.values()),
        "per_check": dict(sorted(per_check.items())),
        "per_task": {task: sum(outcomes) for task, outcomes in sorted(per_task.items())},
        "k": attempts.pop() if len(attempts) == 1 else None,
        "pass_at_k": {"tasks": sum(any(outcomes) for outcomes in per_task.values()), "of": len(per_task)},
        "pass_pow_k": {"tasks": sum(all(outcomes) for outcomes in per_task.values()), "of": len(per_task)},
        "medians": {"input": median(t.tokens["input"] for t in counted), "cached": median(t.tokens["cached"] for t in counted),
                    "output": median(t.tokens["output"] for t in counted),
                    "tool_calls": median(t.tool_calls for t in counted), "turns": median(t.turns for t in counted),
                    "duration_s": median(t.duration_s for t in counted)},
    }
