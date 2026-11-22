"""What each vn-legal negative kind expects: the behaviour, the premise and, for one kind, the as_of_mode.

A premise left out reads `ok`. held_ascii, held_unheld and form_number have behaviour rules of their own (check reports
them), so negative_problems holds their premise only; for the other kinds it holds the behaviour too. check runs it at
the case's split severity, an error in test and holdout and a warning in dev. It is never a model error, which would
leave the case out of the build.
"""
from __future__ import annotations

from collections.abc import Mapping

from ...rules import Problem, Severity, problem

EXPECTED: dict[str, dict[str, object]] = {
    "fake_doc": {"behaviors": ("abstain", "clarify"), "premise": "false",
                 "why": "the document it names doesn't exist"},
    "held_ascii": {"behaviors": ("answer",), "premise": "ok", "behavior_rule": "VN-held-ascii-behavior",
                   "why": "the document exists, typed without Vietnamese letters"},
    "held_unheld": {"behaviors": ("partial",), "premise": "false", "behavior_rule": "VN-held-unheld-behavior",
                    "why": "one of the documents it names doesn't exist"},
    "repealed_doc": {"behaviors": ("answer", "partial"), "premise": "outdated",
                     "why": "the document it names ended before as_of"},
    "not_yet_in_force": {"behaviors": ("answer", "partial"), "premise": "false", "as_of_mode": "fixed",
                         "why": "the document it names isn't in force yet on as_of"},
    "form_number": {"behaviors": ("answer",), "premise": "ok", "behavior_rule": "VN-form-number-abstain",
                    "why": "a form's number is no document"},
}


def negative_problems(case: Mapping, where: str, *, severity: Severity) -> list[Problem]:
    """VN-negative-expected, at `severity`, for each value of a negative case that isn't what its kind expects."""
    kind = case.get("negative")
    spec = EXPECTED.get(kind) if isinstance(kind, str) else None
    if spec is None:                                   # no negative, or one the pack's SCH-bad-value reports
        return []
    expected = case.get("expected") if isinstance(case.get("expected"), Mapping) else {}
    found: list[Problem] = []

    def wrong(message: str) -> None:
        found.append(problem("VN-negative-expected", where, f"a {kind} case {message}", severity=severity))

    premise = "ok" if expected.get("premise") is None else expected["premise"]
    if premise != spec["premise"]:
        wrong(f"expects premise {spec['premise']}, as {spec['why']}; it has {premise}"
              + (" (left out, a premise reads ok)" if expected.get("premise") is None else ""))
    if "behavior_rule" not in spec and expected.get("behavior") not in spec["behaviors"]:
        wrong(f"expects behavior {' or '.join(spec['behaviors'])}; it has {expected.get('behavior') or 'none'}")
    if spec.get("as_of_mode") and case.get("as_of_mode") != spec["as_of_mode"]:
        wrong(f"is judged {spec['as_of_mode']}, at its as_of (as_of_mode: {spec['as_of_mode']}): once the document takes "
              "effect, its premise no longer holds")
    return found
