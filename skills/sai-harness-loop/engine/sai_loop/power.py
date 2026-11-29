"""What the keep rule does to a change that is really better, as the engine reads it: the notes `init` and `status` print.

The rule screens for harm and, by default, asks for evidence of a gain (compare.py). Whether a real gain can be shown depends on how many
judged test tasks measure it and on the attempts each gets, and both are sealed for the run, so a run that has too few is told so before
it measures anything, and again by every `status`.

The chance is a seeded simulation: `simulate` works the rule's decision out from the counts of simulated pairs of agents (the same
decision compare.py works out from their trials, which tests/test_underpowered.py holds it to, draw for draw), for the scenario of
references/keep-rule.md scaled to the run's own number of judged tasks. The pass rates are TABLE_MIX in proportion (12 of 30 tasks the
agent passes 80 % of the time, 9 half the time, 9 15 % of the time: a base pass rate of 51.5 %), each of three checks passes whenever the
trial does and half the time otherwise, and the candidate passes TABLE_GAIN more than the agent under study on every task. A grid of it,
GRID, is cached for the common sizes (judged test tasks in GRID_TASKS by one to eight attempts, at the default alpha and gain_alpha; its
30-task row is the table of the document, GAIN_KEPT), and any other size, or the run's own levels, is simulated here and kept for the
process. A run is underpowered where the chance, for its own judged tasks, attempts, alpha and gain_alpha, is under POWERED.

More tasks do not always keep a real gain more often: each task and each check is tested for a drop on its own at alpha, with no
correction for how many there are, so at many tasks and many attempts a drop by chance blocks more often (keep-rule.md).
"""
from __future__ import annotations

import random
from functools import lru_cache

from .rules import DEFAULT_ALPHA, DEFAULT_GAIN_ALPHA, Rules
from .stats import significant_drop, significant_gain

SEED = 20261128
TABLE_TASKS = 30
TABLE_MIX = ((12, 0.80), (9, 0.50), (9, 0.15))              # (tasks, the share of trials each passes), of TABLE_TASKS tasks
TABLE_BASE_RATE = 0.515
TABLE_GAIN = 0.15
CHECKS = 3                                                   # each passes whenever the trial does, and half the time otherwise
POWERED = 0.80
RUNS = {1: 2000, 2: 2000, 3: 2000, 4: 2000, 5: 1000, 6: 1000, 7: 1000, 8: 1000}      # comparisons simulated for each attempts
WORK = 2_000_000                                             # the most trials (a side's, over all runs) a simulation off the grid works on
MIN_RUNS = 100
GRID_TASKS = (10, 20, 30, 50, 100)
GRID = {
    (10, 1): 0.131, (10, 2): 0.212, (10, 3): 0.369, (10, 4): 0.443, (10, 5): 0.488, (10, 6): 0.633, (10, 7): 0.670, (10, 8): 0.731,
    (20, 1): 0.212, (20, 2): 0.443, (20, 3): 0.633, (20, 4): 0.735, (20, 5): 0.815, (20, 6): 0.865, (20, 7): 0.897, (20, 8): 0.933,
    (30, 1): 0.369, (30, 2): 0.633, (30, 3): 0.775, (30, 4): 0.878, (30, 5): 0.902, (30, 6): 0.927, (30, 7): 0.954, (30, 8): 0.963,
    (50, 1): 0.490, (50, 2): 0.823, (50, 3): 0.930, (50, 4): 0.960, (50, 5): 0.959, (50, 6): 0.903, (50, 7): 0.958, (50, 8): 0.948,
    (100, 1): 0.823, (100, 2): 0.977, (100, 3): 0.997, (100, 4): 0.974, (100, 5): 0.915, (100, 6): 0.851, (100, 7): 0.912, (100, 8): 0.910,
}
GAIN_KEPT = {attempts: GRID[(TABLE_TASKS, attempts)] for attempts in sorted(RUNS)}      # the table of references/keep-rule.md
MULTIPLICITY = ("each task and each check is tested for a drop on its own at alpha, with no correction for how many there are, so a drop "
                "by chance blocks a real gain more often the more tasks and attempts there are (references/keep-rule.md)")
GAIN_OFF = ("the gain test is off (gain_alpha 1): a KEEP says only that nothing was lost, and a change that does nothing is kept "
            "about 40 to 50 % of the time (references/keep-rule.md)")


def base_rates(tasks: int) -> list[float]:
    """The pass rates of `tasks` judged tasks: TABLE_MIX in proportion, the largest remainder going to the first of any tie (12, 9 and
    9 at 30 tasks, 4, 3 and 3 at 10, 1, 1 and 1 at 3)."""
    exact = [count * tasks for count, _ in TABLE_MIX]
    counts = [value // TABLE_TASKS for value in exact]
    for index in sorted(range(len(exact)), key=lambda i: (-(exact[i] % TABLE_TASKS), i))[:tasks - sum(counts)]:
        counts[index] += 1
    return [rate for count, (_, rate) in zip(counts, TABLE_MIX, strict=True) for _ in range(count)]


@lru_cache(maxsize=None)
def _drop(passes: int, baseline: int, trials: int, alpha: float) -> bool:
    return significant_drop(passes, trials, baseline, trials, alpha)[1]


@lru_cache(maxsize=None)
def _gain(passes: int, baseline: int, trials: int, alpha: float) -> bool:
    return significant_gain(passes, trials, baseline, trials, alpha)[1]


def _arm(draw, rates: list[float], attempts: int) -> tuple[list[int], list[int]]:
    """One simulated agent's passes of each task, and of each check over all its trials. The draws are made in the order
    tests/power.py makes them: a trial's pass, then (where it failed) one for each check."""
    per_task, per_check = [], [0] * CHECKS
    for rate in rates:
        passes = 0
        for _ in range(attempts):
            if draw() < rate:
                passes += 1
                for index in range(CHECKS):
                    per_check[index] += 1
            else:
                for index in range(CHECKS):
                    per_check[index] += draw() < 0.5
        per_task.append(passes)
    return per_task, per_check


def simulate(tasks: int, attempts: int, runs: int = 1000, *, delta: float = TABLE_GAIN, alpha: float = DEFAULT_ALPHA,
             gain_alpha: float = DEFAULT_GAIN_ALPHA, min_judged: int | None = None, seed: int = SEED) -> float:
    """The share of `runs` simulated comparisons of two agents on `tasks` judged tasks, `attempts` each, in which the keep rule says
    KEEP, the candidate's pass rate on every task being `delta` above the agent under study's (a negative one is a loss). The rule is
    compare.py's: the candidate passes more trials (or as many and more checks), no task and no check passes significantly fewer times
    (alpha), and, unless gain_alpha is 1, its gain in total passes is shown. A run with fewer judged tasks than `min_judged` (the
    run's min_judged_tasks) gets NO DECISION from every compare, so keeps nothing."""
    if min_judged is not None and tasks < min_judged:
        return 0.0
    draw = random.Random(seed).random
    base = base_rates(tasks)
    candidate = [round(rate + delta, 10) for rate in base]
    trials, kept = tasks * attempts, 0
    for _ in range(runs):
        base_tasks, base_checks = _arm(draw, base, attempts)
        cand_tasks, cand_checks = _arm(draw, candidate, attempts)
        passes_b, passes_c = sum(base_tasks), sum(cand_tasks)
        if not (passes_c > passes_b or (passes_c == passes_b and sum(cand_checks) > sum(base_checks))):
            continue
        if gain_alpha < 1 and not (passes_c > passes_b and _gain(passes_c, passes_b, trials, gain_alpha)):
            continue
        if any(c < b and _drop(c, b, attempts, alpha) for b, c in zip(base_tasks, cand_tasks, strict=True)):
            continue
        if any(c < b and _drop(c, b, trials, alpha) for b, c in zip(base_checks, cand_checks, strict=True)):
            continue
        kept += 1
    return kept / runs


def runs_for(tasks: int, attempts: int) -> int:
    """The comparisons a chance is simulated from: RUNS' for one to eight attempts, fewer where the work (the trials of all the runs)
    would pass WORK, and never fewer than MIN_RUNS."""
    return max(MIN_RUNS, min(RUNS.get(attempts, RUNS[max(RUNS)]), WORK // max(1, tasks * attempts)))


@lru_cache(maxsize=None)
def _simulated(tasks: int, attempts: int, alpha: float, gain_alpha: float) -> float:
    return round(simulate(tasks, attempts, runs_for(tasks, attempts), alpha=alpha, gain_alpha=gain_alpha), 3)


def chance_of_keeping_a_gain(tasks: int, attempts: int, *, alpha: float = DEFAULT_ALPHA, gain_alpha: float = DEFAULT_GAIN_ALPHA,
                             min_judged: int | None = None) -> float:
    """The chance that the rule keeps a change that really adds TABLE_GAIN, for a run of `tasks` judged tasks at `attempts` each: the
    grid's where the size is on it and the levels are the defaults, else simulated at the run's own levels, once. Zero where the run
    has fewer judged tasks than min_judged_tasks."""
    if min_judged is not None and tasks < min_judged:
        return 0.0
    if alpha == DEFAULT_ALPHA and gain_alpha == DEFAULT_GAIN_ALPHA and (tasks, attempts) in GRID:
        return GRID[(tasks, attempts)]
    return _simulated(tasks, attempts, float(alpha), float(gain_alpha))


def least_attempts(tasks: int, *, alpha: float = DEFAULT_ALPHA, gain_alpha: float = DEFAULT_GAIN_ALPHA) -> int | None:
    """The fewest attempts per task, of one to eight, at which a run of `tasks` judged tasks keeps a real gain at least POWERED of
    the time; None where no number of them does (the tasks are too few)."""
    return next((attempts for attempts in sorted(RUNS)
                 if chance_of_keeping_a_gain(tasks, attempts, alpha=alpha, gain_alpha=gain_alpha) >= POWERED), None)


def attempts_reaching(tasks: int, *, alpha: float = DEFAULT_ALPHA, gain_alpha: float = DEFAULT_GAIN_ALPHA) -> list[int]:
    """Every number of attempts per task, of one to eight, at which a run of `tasks` judged tasks keeps a real gain at least POWERED
    of the time, fewest first. More attempts are not always among them: at many tasks the chance falls again (MULTIPLICITY), so a run
    sealed with too many is told to use fewer."""
    return [attempts for attempts in sorted(RUNS)
            if chance_of_keeping_a_gain(tasks, attempts, alpha=alpha, gain_alpha=gain_alpha) >= POWERED]


def _spans(numbers: list[int]) -> str:
    """Sorted whole numbers as the runs they make: 4, 5, 6, 7, 8 as `4 to 8`; 1, 2, 3, 5 as `1 to 3 and 5`."""
    runs: list[list[int]] = []
    for number in numbers:
        if runs and number == runs[-1][-1] + 1:
            runs[-1].append(number)
        else:
            runs.append([number])
    parts = [str(run[0]) if len(run) == 1 else f"{run[0]} to {run[-1]}" for run in runs]
    return parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"


def _percent(share: float) -> str:
    return f"{share * 100:.0f} %"


def _fix(rules: Rules, count: int, attempts: int, share: float) -> str:
    """What a new `init` should give a run whose own cell is under POWERED, as the simulation says it, never as a rule of thumb: the
    attempts that reach it (the nearest to the run's own, and the range), and more judged tasks only where a larger size raises the
    chance; where no number of attempts reaches it, the size that does, or, where none does, what lowers the blocks (a smaller
    alpha). More is not always better, and the note says so where it is not (MULTIPLICITY)."""
    levels = {"alpha": rules.alpha, "gain_alpha": rules.gain_alpha}
    split = rules.keep_split
    reach = attempts_reaching(count, **levels)
    if reach:
        nearest = min(reach, key=lambda number: (abs(number - attempts), number))
        fix = f"--attempts {split}={nearest} (" + ("the only number of attempts that does" if len(reach) == 1
                                                   else f"any of {_spans(reach)} would do") + ")"
        bigger = next((size for size in GRID_TASKS if size > count), None)
        if bigger is not None and chance_of_keeping_a_gain(bigger, attempts, **levels) > share:
            fix += f", or more judged {split} tasks"
        if reach[-1] < max(RUNS) or len(reach) != reach[-1] - reach[0] + 1:
            fix += f". More is not better here: {MULTIPLICITY}"
        return fix
    sized = next(((size, fewest) for size in GRID_TASKS if size > count
                  and (fewest := least_attempts(size, **levels)) is not None), None)
    if sized is not None:
        return (f"more judged {split} tasks (no number of attempts up to {max(RUNS)} is enough with {count}; {sized[0]} would do, "
                f"at {sized[1]} attempts)")
    return (f"no number of attempts up to {max(RUNS)} is enough with {count} tasks at alpha {rules.alpha:g} and gain_alpha "
            f"{rules.gain_alpha:g}, and no larger size the table has (up to {GRID_TASKS[-1]} judged tasks) reaches it: {MULTIPLICITY}. "
            "Either a smaller --alpha (it blocks fewer chance drops, and fewer real ones) or a larger --gain-alpha (it asks for less "
            "evidence of a gain) raises it")


def notes(rules: Rules, judged: int | None = None) -> list[str]:
    """What `init` and `status` say of the run's power to keep a real gain: one line where the gain test is off, one where the run has
    fewer judged tasks than its min_judged_tasks (every compare gives NO DECISION), two where the judged tasks and the attempts on
    the keep split are too few for its alpha and gain_alpha (what is wrong, and the simulation's assumptions), none otherwise.
    `judged` is the run's judged test tasks (its test tasks less those no check judges), the test tasks where it is not given."""
    if rules.gain_alpha >= 1:
        return [GAIN_OFF]
    split = rules.keep_split
    attempts = rules.attempts[split]
    count = rules.tasks[split].count if judged is None else judged
    if count < rules.min_judged_tasks:
        return [f"underpowered: this run has {count} judged {split} tasks, fewer than the {rules.min_judged_tasks} its min_judged_tasks "
                f"asks for, so every compare will give NO DECISION. The tasks and min_judged_tasks are sealed for the run, so a new "
                f"`init` with more judged {split} tasks (a task no check judges is left out of the count) is the fix"]
    share = chance_of_keeping_a_gain(count, attempts, alpha=rules.alpha, gain_alpha=rules.gain_alpha)
    if share >= POWERED:
        return []
    fix = _fix(rules, count, attempts, share)
    first = (f"underpowered: with {count} judged {split} tasks at {attempts} {'attempt' if attempts == 1 else 'attempts'} per task, a "
             f"change that really adds {TABLE_GAIN * 100:.0f} points is kept about {_percent(share)} of the time, under the "
             f"{_percent(POWERED)} a run needs. The tasks and the attempts are sealed for the run, so a new `init` is the fix: {fix}")
    mix = ", ".join((f"{TABLE_MIX[0][0] / TABLE_TASKS * 100:.0f} % pass {TABLE_MIX[0][1] * 100:.0f} % of the time",
                     f"{TABLE_MIX[1][0] / TABLE_TASKS * 100:.0f} % half the time",
                     f"{TABLE_MIX[2][0] / TABLE_TASKS * 100:.0f} % {TABLE_MIX[2][1] * 100:.0f} %"))
    second = (f"that is a seeded simulation of the rule (references/keep-rule.md): {count} judged tasks in the table's proportions "
              f"({mix}: a base pass rate of {TABLE_BASE_RATE * 100:.1f} %), a gain of {TABLE_GAIN * 100:.0f} points on every task, "
              f"alpha {rules.alpha:g} and gain_alpha {rules.gain_alpha:g} as this run has them")
    return [first, second]
