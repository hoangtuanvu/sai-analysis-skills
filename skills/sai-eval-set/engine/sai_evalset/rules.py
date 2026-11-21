"""The rules that problems are reported by.

Each rule has an id, a severity, the group it belongs to and one line on what it holds. A Problem names its rule, where it
was found and, when the rule's own line isn't enough, a message. The model, build and check report Problems, and
format_problem prints one as `<severity> <rule> <where>: <message>`. references/cases.md lists every rule (a test holds
the list to RULES).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Severity = Literal["error", "warning"]


@dataclass(frozen=True)
class Rule:
    id: str
    severity: Severity
    group: str
    text: str          # one line: what the rule holds


@dataclass(frozen=True, order=True)
class Problem:
    severity: Severity
    rule: str
    where: str
    message: str


_RULES: tuple[Rule, ...] = (
    Rule("SCH-yaml", "error", "schema", "a file that isn't UTF-8 YAML, or a case that isn't a mapping"),
    Rule("SCH-duplicate-key", "error", "schema", "a key given twice in one mapping"),
    Rule("SCH-not-nfc", "error", "schema", "text that isn't NFC (composed accents)"),
    Rule("SCH-unknown-field", "error", "schema", "a field the case format doesn't have"),
    Rule("SCH-missing-field", "error", "schema", "a field the case's kind needs, absent or empty"),
    Rule("SCH-engine-owned", "error", "schema", "a field only the engine writes, in a draft"),
    Rule("SCH-bad-value", "error", "schema", "a value outside the field's range"),
    Rule("SCH-duplicate-id", "error", "schema",
         "an id used twice: a case's in the set, or a rubric item's or a check's in its case"),
    Rule("SCH-undeclared", "error", "schema", "a persona, domain, job, slice, kind, tool or list the plan doesn't declare"),
    Rule("SCH-behavior-evidence", "error", "schema",
         "an answer without the evidence it rests on, or a claimless behaviour with required or acceptable evidence"),
    Rule("SCH-check", "error", "schema", "a typed check of an unknown type, or without the fields its type needs"),
    Rule("SCH-reserved-kind", "error", "schema", "a kind reserved for a later version"),
    Rule("SCH-ref", "error", "schema", "an evidence reference the pack can't read"),
    Rule("PLN-missing", "error", "plan", "a part of the plan still to fill in (a TODO, or a field left out)"),
    Rule("PLN-bad-value", "error", "plan", "a plan value outside its range"),
    Rule("PLN-target-below-n", "warning", "plan", "a target's min below the cases its stats need"),
    Rule("BLD-unknown-from", "error", "build", "a draft's `from` names no candidate"),
    Rule("BLD-from-kind", "error", "build", "a draft's `from` names a candidate of the wrong kind for the case"),
    Rule("BLD-not-clean", "error", "build", "a candidate's text used word for word though the engine didn't mark it clean"),
    Rule("BLD-conversation-later", "warning", "build", "a conversation draft, which this version of build doesn't compose"),
    Rule("BLD-duplicate-question", "warning", "build", "two cases asking the same question (folded), with no link"),
    Rule("INT-source-changed", "error", "integrity", "a pinned source no longer holds the bytes it was added with"),
    Rule("INT-derived-changed", "error", "integrity", "a file the engine wrote was changed by someone else"),
    Rule("INT-pack-version", "error", "integrity", "the set was made with another version of its pack"),
    Rule("PRV-detector", "error", "privacy", "personal data the masker finds, in a text a case carries"),
    Rule("PRV-mask-token", "warning", "privacy", "a mask token (<phone>, <name>) left in a case's text"),
    Rule("PRV-name-personal", "error", "privacy", "personal data in the name of the set's folder or a cases file"),
    Rule("PRV-hidden-candidate", "error", "privacy",
         "a stored candidate holding a name privacy.yaml hides: run mine and import again"),
    Rule("ISO-cluster-large", "warning", "isolation", "one cluster of cases (same question, source or article) holds "
                                                      "more than a tenth of the set"),
    Rule("COV-below-min", "error", "coverage", "fewer eligible cases than a target's min"),
    Rule("COV-below-target", "warning", "coverage", "fewer eligible cases than a target's target"),
    Rule("COV-plan-n", "warning", "coverage", "a target's min below what its stats need, clusters counted"),
    Rule("TIM-as-of-future", "warning", "time", "a case judged at a date after today"),
    Rule("TIM-status-snapshot", "warning", "time", "a case judged at a date after the status table was added"),
    Rule("VN-status-missing", "warning", "pack", "no status table, so no evidence is checked to be in force"),
    Rule("VN-status-old", "warning", "pack", "a status table older than the plan's status_max_age_days"),
    Rule("VN-not-in-force", "warning", "pack", "required or acceptable evidence not in force on the case's as_of"),
    Rule("VN-stale", "warning", "pack", "a case judged now whose evidence is no longer in force today"),
    Rule("VN-fake-doc-held", "error", "pack", "a fake_doc case naming a document the status table holds"),
    Rule("VN-fake-doc-ascii", "warning", "pack", "no fake_doc case types its number without Vietnamese letters"),
    Rule("VN-repealed-not-ended", "error", "pack", "a repealed_doc case naming a document still in force on as_of"),
    Rule("VN-held-unheld-behavior", "error", "pack", "a held_unheld case not expecting a partial answer"),
    Rule("VN-held-ascii-behavior", "error", "pack", "a held_ascii case not expecting an answer"),
    Rule("VN-form-number-abstain", "warning", "pack", "a form_number case expecting the agent to abstain"),
    Rule("VN-as-of-missing", "error", "pack", "no as_of: the date the law is judged at, in the case or the plan"),
    Rule("VN-pin-after-as-of", "error", "pack", "required or acceptable evidence pinned to a version after as_of"),
    Rule("VN-required-forbidden-overlap", "error", "pack",
         "the same provision required (or acceptable) and forbidden (a bare forbidden reference covers every version)"),
    Rule("VN-ref-grammar", "error", "pack",
         "not a provision reference: a canonical document number, then #path (d5.k2.a), then @YYYY-MM-DD"),
    Rule("VN-not-canonical", "error", "pack", "a document number with a canonical form written another way: write that"),
)
RULES: dict[str, Rule] = {rule.id: rule for rule in _RULES}


def problem(rule_id: str, where: str, message: str = "", *, severity: Severity | None = None) -> Problem:
    """A Problem of the rule `rule_id` (a KeyError for an unknown id), with the rule's severity unless one is given."""
    rule = RULES[rule_id]
    return Problem(severity or rule.severity, rule.id, where, message)


def format_problem(p: Problem) -> str:
    return f"{p.severity} {p.rule} {p.where}: {p.message or RULES[p.rule].text}"
