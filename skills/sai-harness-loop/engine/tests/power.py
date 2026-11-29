"""How often the keep rule keeps, for a candidate whose true pass rate is a given number of points above or below the agent under
study's: the rule applied to simulated summaries of 30 tasks, as sai-loop compare would apply it, with its gain test at the default
level and with the test off (the screen for harm alone). Synthetic only, and seeded.

The tasks are the review's: a base of 12 tasks the agent passes 80 % of the time, 9 it passes half the time and 9 it passes 15 % of
the time, and each of three checks passes whenever the trial does and half the time otherwise. The candidate's pass rate on every
task is the base's plus `delta` (no rate leaves 0 to 1 for a delta from -0.10 to +0.15), so `delta` is the true difference in
the pass rate of the whole set."""
from __future__ import annotations

import random

from sai_loop.compare import KEEP, compare_summaries
from sai_loop.rules import DEFAULT_ALPHA, DEFAULT_GAIN_ALPHA
from sai_loop.summary import Summary, Trial

BASE_RATES = [0.80] * 12 + [0.50] * 9 + [0.15] * 9
CHECKS = ("c1", "c2", "c3")
SHA = "0" * 64
SEED = 20261128
GAIN_TRUE = 0.15                  # the gain the table is about: points of pass rate, the same on every task
RUNS = {1: 2000, 2: 2000, 3: 2000, 4: 2000, 5: 1000, 6: 1000, 7: 1000, 8: 1000}      # comparisons simulated for each attempts


def simulate(rng: random.Random, rates, attempts: int, arm: str) -> Summary:
    trials = []
    for number, rate in enumerate(rates):
        for attempt in range(1, attempts + 1):
            ok = rng.random() < rate
            trials.append(Trial(f"t{number:02d}", attempt, 1.0 if ok else 0.0, False, None,
                                {name: ok or rng.random() < 0.5 for name in CHECKS},
                                {"input": 1, "cached": 0, "output": 1}, 1, 1, 1.0, f"t{number:02d}__{arm}{attempt}"))
    return Summary("job", arm, "test", SHA, 0, tuple(trials))


def keep_rates(delta: float, attempts: int, runs: int, seed: int = SEED) -> dict[str, float]:
    """The share of `runs` simulated comparisons in which the rule says KEEP, with the gain test at its default level
    ("default") and with it off ("screen"): the same simulated pairs, judged both ways."""
    rng = random.Random(seed)
    candidate = [round(rate + delta, 10) for rate in BASE_RATES]
    kept = {"default": 0, "screen": 0}
    for _ in range(runs):
        baseline, changed = simulate(rng, BASE_RATES, attempts, "base"), simulate(rng, candidate, attempts, "cand")
        kept["default"] += compare_summaries(baseline, changed, min_judged=10).decision == KEEP
        kept["screen"] += compare_summaries(baseline, changed, min_judged=10, gain_alpha=1.0).decision == KEEP
    return {name: count / runs for name, count in kept.items()}


def reference_rate(tasks: int, attempts: int, runs: int, *, delta: float = GAIN_TRUE, alpha: float = DEFAULT_ALPHA,
                   gain_alpha: float = DEFAULT_GAIN_ALPHA, seed: int = SEED) -> float:
    """The share of `runs` simulated comparisons the rule keeps for `tasks` judged tasks (the table's mix of pass rates, in
    proportion), as sai-loop compare would work each out: compare_summaries over the simulated summaries. The reference that
    sai_loop.power.simulate, which works the same decision out from the counts, is held to on the same draws."""
    from sai_loop.power import base_rates
    rng = random.Random(seed)
    base = base_rates(tasks)
    candidate = [round(rate + delta, 10) for rate in base]
    minimum = max(1, min(10, -(-tasks // 2)))                        # the default of init: 10, or half of the tasks where fewer than 20
    kept = 0
    for _ in range(runs):
        baseline, changed = simulate(rng, base, attempts, "base"), simulate(rng, candidate, attempts, "cand")
        kept += compare_summaries(baseline, changed, min_judged=minimum, alpha=alpha, gain_alpha=gain_alpha).decision == KEEP
    return kept / runs


def keep_rate(delta: float, attempts: int, runs: int, seed: int = SEED, *, gain_alpha: float = DEFAULT_GAIN_ALPHA) -> float:
    """The share of `runs` simulated comparisons in which the rule says KEEP, its gain test at `gain_alpha` (1: off)."""
    rng = random.Random(seed)
    candidate = [round(rate + delta, 10) for rate in BASE_RATES]
    kept = 0
    for _ in range(runs):
        baseline, changed = simulate(rng, BASE_RATES, attempts, "base"), simulate(rng, candidate, attempts, "cand")
        kept += compare_summaries(baseline, changed, min_judged=10, gain_alpha=gain_alpha).decision == KEEP
    return kept / runs
