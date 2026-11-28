"""Summaries for the compare tests, built from a few lines: the trials of a baseline and of each candidate that exercises a
branch of the keep rule. tests/fixtures/summaries/ holds each as a file (test_fixtures.py keeps the two in step)."""
from __future__ import annotations

import copy

from tests.helpers import SUITE_SHA

CHECKS = ("cites_policy", "answers_question", "no_forbidden")
ALL = CHECKS


def trial(task, attempt, reward, ok=(), *, void=False, reason=None, tokens=(1000, 200, 300), tool_calls=4, turns=3,
          duration_s=12.5):
    return {"task": task, "attempt": attempt, "reward": reward, "void": void, "void_reason": reason,
            "checks": {name: name in ok for name in CHECKS},
            "tokens": {"input": tokens[0], "cached": tokens[1], "output": tokens[2]},
            "tool_calls": tool_calls, "turns": turns, "duration_s": duration_s}


def summary(arm, trials, *, split="test", job=None, missing=0, suite_sha256=SUITE_SHA, agent_tree_sha256=None):
    data = {"schema": "sai-loop/summary/1", "job": job or f"job-{arm}", "arm": arm, "split": split,
            "suite_sha256": suite_sha256, "missing": missing, "trials": copy.deepcopy(list(trials))}
    if agent_tree_sha256 is not None:
        data["agent_tree_sha256"] = agent_tree_sha256
    return data


def replaced(trials, *new):
    """`trials` with the trials of `new` in place of those of the same task and attempt."""
    keys = {(item["task"], item["attempt"]) for item in new}
    return [item for item in trials if (item["task"], item["attempt"]) not in keys] + list(new)


# the baseline: 3 of 6 trials pass; 12 checks pass (cites_policy 5, answers_question 4, no_forbidden 3)
BASE = [
    trial("test-001", 1, 1.0, ALL, tokens=(900, 100, 250), tool_calls=3, turns=2, duration_s=10.0),
    trial("test-001", 2, 0.67, ("cites_policy", "answers_question"), tokens=(1100, 300, 350), tool_calls=5, turns=4,
          duration_s=14.0),
    trial("test-002", 1, 1.0, ALL, tokens=(950, 150, 260), tool_calls=4, turns=3, duration_s=11.0),
    trial("test-002", 2, 1.0, ALL, tokens=(1000, 200, 300), tool_calls=4, turns=3, duration_s=12.0),
    trial("test-003", 1, 0.33, ("cites_policy",), tokens=(1200, 400, 500), tool_calls=7, turns=5, duration_s=20.0),
    trial("test-003", 2, 0.0, (), tokens=(1300, 500, 450), tool_calls=8, turns=6, duration_s=22.0),
]

KEEP = replaced(BASE, trial("test-001", 2, 1.0, ALL, tokens=(1100, 300, 350), tool_calls=5, turns=4, duration_s=14.0))
TIE_MORE_CHECKS = replaced(BASE, trial("test-003", 1, 0.67, ("cites_policy", "answers_question"), tokens=(1200, 400, 500),
                                       tool_calls=7, turns=5, duration_s=20.0))
TIE_EQUAL = list(BASE)
TIE_FEWER_CHECKS = replaced(BASE, trial("test-001", 2, 0.33, ("cites_policy",), tokens=(1100, 300, 350), tool_calls=5,
                                        turns=4, duration_s=14.0))
REGRESS_TASK = replaced(BASE, trial("test-001", 2, 1.0, ALL, tokens=(1100, 300, 350), tool_calls=5, turns=4,
                                    duration_s=14.0),
                        trial("test-002", 2, 0.67, ("cites_policy", "answers_question")),
                        trial("test-003", 1, 1.0, ALL))
REGRESS_CHECK = replaced(BASE, trial("test-001", 2, 1.0, ALL, tokens=(1100, 300, 350), tool_calls=5, turns=4,
                                     duration_s=14.0),
                         trial("test-003", 1, 0.0, ()))
FEWER = replaced(BASE, trial("test-002", 2, 0.0, ()))                      # 2 passes against 3: not better, so DROP
VOID = replaced(KEEP, trial("test-002", 2, None, (), void=True, reason="gateway lost"))
MISSING = [item for item in KEEP if (item["task"], item["attempt"]) != ("test-003", 2)]
ATTEMPTS_DIFFER = [*KEEP, trial("test-001", 3, 1.0, ALL)]

FIXTURES = {
    "baseline": summary("baseline", BASE),
    "keep": summary("A", KEEP),
    "tie-more-checks": summary("A", TIE_MORE_CHECKS),
    "tie-equal": summary("A", TIE_EQUAL),
    "tie-fewer-checks": summary("A", TIE_FEWER_CHECKS),
    "regress-task": summary("A", REGRESS_TASK),
    "regress-check": summary("A", REGRESS_CHECK),
    "fewer-passes": summary("A", FEWER),
    "void": summary("A", VOID),
    "missing": summary("A", MISSING, missing=1),
    "attempts-differ": summary("A", ATTEMPTS_DIFFER),
    "other-suite": summary("A", KEEP, suite_sha256="0" * 64),
    "dev-split": summary("A", KEEP, split="dev"),
}
