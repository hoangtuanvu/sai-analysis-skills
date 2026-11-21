"""The rule registry: every problem a command reports names a rule, which gives its severity and what it holds."""

from pathlib import Path

import pytest
from sai_evalset.rules import RULES, format_problem, problem


def test_every_rule_is_reached_by_a_behaviour_test():
    """Each rule of the registry is named by some test outside the registry's and the docs' own: a rule no test makes
    fire may not fire at all."""
    tests = Path(__file__).parent
    text = "".join(p.read_text(encoding="utf-8") for p in tests.glob("test_*.py")
                   if p.name not in ("test_rules.py", "test_docs.py"))
    missing = [rule for rule in RULES if rule not in text]
    assert not missing, missing


def test_problem_takes_the_rules_severity_and_text():
    p = problem("VN-ref-grammar", "cases/qa.yaml#1")
    assert p.severity == "error" and p.rule == "VN-ref-grammar"
    assert format_problem(p) == f"error VN-ref-grammar cases/qa.yaml#1: {RULES['VN-ref-grammar'].text}"


def test_a_message_and_a_severity_can_be_given():
    p = problem("VN-ref-grammar", "w", "not a ref: x", severity="warning")
    assert format_problem(p) == "warning VN-ref-grammar w: not a ref: x"


def test_unknown_rule_raises():
    with pytest.raises(KeyError):
        problem("nope", "w")


def test_problems_sort_errors_first():
    warning = problem("VN-ref-grammar", "b", severity="warning")
    error = problem("VN-not-canonical", "a")
    assert sorted([warning, error])[0] == error


def test_every_rule_is_one_line_with_a_known_severity():
    assert all(rule.severity in ("error", "warning") and rule.text and "\n" not in rule.text and rule.id == key
               for key, rule in RULES.items())
