"""What the keep rule does to a change that is really better, as the engine reads it: the notes `init` and `status` print.

The rule screens for harm and, by default, asks for evidence of a gain (compare.py). Whether a real gain can be shown depends on
how many trials measure it, and the attempts per task on the test split are sealed for the run, so a run that has too few is told
so before it measures anything, and again by every `status`. The table below is the share of simulated comparisons the default
rule keeps for a candidate whose true pass rate is 15 points above the agent under study's, for each number of attempts per
task: the "with the gain test" column of references/keep-rule.md, which tests/power.py simulates (seeded) and test_docs holds this
table to. A run is underpowered where that share is under POWERED.

The table is for one scenario: TABLE_TASKS judged tasks, the pass rates of TABLE_MIX (a base pass rate of TABLE_BASE_RATE), the same
gain on every task, alpha and gain_alpha at their defaults. It is the best case in that a real fix helps some tasks and not others,
so a run whose own numbers differ (fewer tasks, another gain_alpha) has another chance, and the note says where it does.
"""
from __future__ import annotations

from .rules import DEFAULT_ALPHA, DEFAULT_GAIN_ALPHA, Rules

TABLE_TASKS = 30
TABLE_MIX = ((12, 0.80), (9, 0.50), (9, 0.15))              # (tasks, the share of trials each passes)
TABLE_BASE_RATE = 0.515
TABLE_GAIN = 0.15
POWERED = 0.80
GAIN_KEPT = {1: 0.369, 2: 0.633, 3: 0.775, 4: 0.878, 5: 0.902, 6: 0.927, 7: 0.954, 8: 0.963}
GAIN_OFF = ("the gain test is off (gain_alpha 1): a KEEP says only that nothing was lost, and a change that does nothing is kept "
            "about 40 to 50 % of the time (references/keep-rule.md)")


def chance_of_keeping_a_gain(attempts: int) -> float | None:
    """The table's share for this many attempts per task, or None above its last row (where every share is well above POWERED)."""
    return GAIN_KEPT.get(attempts)


def least_attempts() -> int:
    """The fewest attempts per task at which the table keeps a real gain at least POWERED of the time."""
    return min(attempts for attempts, share in GAIN_KEPT.items() if share >= POWERED)


def _percent(share: float) -> str:
    return f"{share * 100:.0f} %"


def notes(rules: Rules) -> list[str]:
    """What `init` and `status` say of the run's power to keep a real gain: one line where the gain test is off, two where the
    attempts on the keep split are too few (what is wrong, and the table's assumptions), none otherwise."""
    if rules.gain_alpha >= 1:
        return [GAIN_OFF]
    split = rules.keep_split
    attempts = rules.attempts[split]
    share = chance_of_keeping_a_gain(attempts)
    if share is None or share >= POWERED:
        return []
    first = (f"underpowered: at {attempts} {'attempt' if attempts == 1 else 'attempts'} per task on the {split} split, a change that "
             f"really adds {TABLE_GAIN * 100:.0f} points is kept about {_percent(share)} of the time, under the {_percent(POWERED)} a "
             f"run needs. The attempts are sealed for the run, so a new `init` with --attempts {split}={least_attempts()} (or "
             f"more) is the fix, or more {split} tasks")
    mix = ", ".join(text for text in (f"{TABLE_MIX[0][0]} tasks pass {TABLE_MIX[0][1] * 100:.0f} % of the time",
                                      f"{TABLE_MIX[1][0]} half the time", f"{TABLE_MIX[2][0]} {TABLE_MIX[2][1] * 100:.0f} %"))
    second = (f"that is the table of references/keep-rule.md: {TABLE_TASKS} judged tasks ({mix}: a base pass rate of "
              f"{TABLE_BASE_RATE * 100:.1f} %), a gain of {TABLE_GAIN * 100:.0f} points on every task, alpha {DEFAULT_ALPHA:g} and "
              f"gain_alpha {DEFAULT_GAIN_ALPHA:g}")
    if rules.gain_alpha != DEFAULT_GAIN_ALPHA:
        second += f"; this run's gain_alpha is {rules.gain_alpha:g}, the table's is {DEFAULT_GAIN_ALPHA:g}, so the chance differs"
    if rules.alpha != DEFAULT_ALPHA:
        second += f"; this run's alpha is {rules.alpha:g}, the table's is {DEFAULT_ALPHA:g}, so the chance differs"
    count = rules.tasks[split].count
    if count < TABLE_TASKS:
        second += f"; this run has {count} {split} tasks, fewer than that, which lowers the chance further"
    return [first, second]
