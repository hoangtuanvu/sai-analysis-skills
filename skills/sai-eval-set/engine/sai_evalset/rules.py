"""The rules that problems are reported by.

Each rule has an id, a severity, the group it belongs to and one line on what it holds. A Problem names its rule, where it
was found and, when the rule's own line isn't enough, a message. The model, build and check report Problems, and
format_problem prints one as `<severity> <rule> <where>: <message>`; check's command line prints a warning rule
found on many cases once, with its count. references/cases.md lists every rule (a test holds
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
    Rule("SCH-inherits-expected", "error", "schema", "an inheriting conversation writing what it takes from its parent: "
                                                     "expected beyond rubric items and checks, negative, as_of or as_of_mode"),
    Rule("SCH-variant-expected", "error", "schema", "a variant writing its own expected: it takes its parent's"),
    Rule("CNV-numbering", "error", "conversation", "a conversation's turns are not numbered 1 to N"),
    Rule("CNV-target", "error", "conversation", "the last turn isn't a user turn without a reply, or an inheriting "
                                                "conversation's last turn doesn't ask its parent's question"),
    Rule("CNV-replay-reply", "error", "conversation", "a replayed history turn without the assistant's reply"),
    Rule("CNV-live-reply", "error", "conversation", "a live conversation with a written reply or tool call"),
    Rule("CNV-k-past-end", "error", "conversation", "a session that doesn't hold every turn up to the conversation's k"),
    Rule("CNV-log-altered", "error", "conversation",
         "a message given as the user's own words (origin log or import) that its source doesn't bear out"),
    Rule("CNV-replay-cut", "warning", "conversation",
         "a replayed answer, or a tool call's arguments or result, that mining cut short"),
    Rule("SCH-copies-value", "error", "schema",
         "a copies_value check whose value is a mask token, or isn't in the user's words at its from_turn"),
    Rule("SCH-link", "error", "schema", "an inherits, variant_of or derived_from that names no compiled case, names one "
                                        "of the wrong kind, names a case that didn't build, or makes a cycle"),
    Rule("PLN-missing", "error", "plan", "a part of the plan still to fill in (a TODO, or a field left out)"),
    Rule("PLN-bad-value", "error", "plan", "a plan value outside its range"),
    Rule("PLN-target-below-n", "warning", "plan", "a target's min below the cases its stats need"),
    Rule("BLD-unknown-from", "error", "build", "a draft's `from` names no candidate"),
    Rule("BLD-from-kind", "error", "build", "a draft's `from` names a candidate of the wrong kind for the case"),
    Rule("BLD-not-clean", "error", "build", "a candidate's text used word for word though the engine didn't mark it clean"),
    Rule("BLD-duplicate-question", "warning", "build", "two cases asking the same question (folded), with no link"),
    Rule("INT-source-changed", "error", "integrity", "a pinned source no longer holds the bytes it was added with"),
    Rule("INT-derived-changed", "error", "integrity", "a file the engine wrote was changed by someone else"),
    Rule("INT-pack-version", "error", "integrity", "the set was made with another version of its pack"),
    Rule("INT-label-chain", "error", "integrity",
         "labels.jsonl's chain doesn't hold: an event was changed, dropped or moved after merge wrote it"),
    Rule("PRV-detector", "error", "privacy", "personal data the masker finds, in a text a case carries"),
    Rule("PRV-mask-token", "warning", "privacy", "a mask token (<phone>, <name>) left in a case's text"),
    Rule("PRV-name-personal", "error", "privacy", "personal data in the name of the set's folder or a cases file"),
    Rule("PRV-hidden-candidate", "error", "privacy",
         "a stored candidate holding a name privacy.yaml hides: run mine and import again"),
    Rule("ISO-cluster-large", "warning", "isolation", "one cluster of cases (same question, source or article) holds "
                                                      "more than a tenth of the set"),
    Rule("ISO-key-across", "error", "isolation",
         "one question, or history turn of 8 words or more, folded, in two splits"),
    Rule("ISO-cluster-across", "error", "isolation",
         "a cluster of cases in two splits, on the current evidence: run split --reconcile"),
    Rule("ISO-near-duplicate", "warning", "isolation", "near-duplicate questions in two splits"),
    Rule("ISO-split-share", "warning", "isolation", "a split more than 5 points off the plan's share"),
    Rule("ISO-holdout-changed", "error", "isolation",
         "a holdout case whose content changed after it was frozen: restore it, or retire it and draft anew"),
    Rule("ISO-case-missing", "error", "isolation",
         "a holdout or exported case whose draft no longer builds (deleted or renamed): restore it, or retire it on a "
         "sheet"),
    Rule("CNV-tool-undeclared", "warning", "conversation", "a tool in a replayed history the plan's agent tools don't name"),
    Rule("CNV-history-reused", "warning", "conversation",
         "one history replayed by more than a fifth of a split's conversations"),
    Rule("DOC-not-in-corpus", "error", "documents", "a document the corpus map doesn't hold (a warning in dev)"),
    Rule("INT-sheet-unmerged", "warning", "integrity", "a sheet in sheets/returned/ that set.json doesn't record as merged"),
    Rule("TIM-expired", "error", "time", "a case past its expires_on (a warning in dev)"),
    Rule("ELG-not-eligible", "error", "eligibility", "a case in test or holdout that isn't eligible: the message says why"),
    Rule("ELG-unknown-labeller", "error", "eligibility", "a label event from an id the plan's labellers don't list"),
    Rule("ELG-future-review", "error", "eligibility", "a case reviewed on a date after today"),
    Rule("ELG-dev-unsigned", "warning", "eligibility", "dev cases holding unsigned items: results on dev rest on drafts"),
    Rule("ELG-accept-all", "warning", "eligibility",
         "a labeller with 50 or more item events on rows whose drafts showed, every one an accept"),
    Rule("AGR-double-share", "error", "agreement",
         "the share of labelled cases labelled twice, blind, below the plan's double_share"),
    Rule("AGR-kappa", "error", "agreement", "κ on behaviour below the plan's kappa_min, or undefined"),
    Rule("AGR-kappa-low-bound", "warning", "agreement", "the low bound of κ's interval below the plan's kappa_min, or no "
                                                        "interval"),
    Rule("AGR-few-pairs", "warning", "agreement", "fewer than 50 double-labelled pairs"),
    Rule("AGR-not-measured", "warning", "agreement", "a plan whose double_share is 0: the experts' agreement isn't measured"),
    Rule("COV-below-min", "error", "coverage", "fewer eligible cases than a target's min"),
    Rule("COV-below-target", "warning", "coverage", "fewer eligible cases than a target's target"),
    Rule("COV-plan-n", "warning", "coverage", "a target's min below what its stats need, clusters counted"),
    Rule("COV-slice-n", "warning", "coverage", "a reported slice whose eligible cases are below the n its stats need"),
    Rule("TIM-as-of-future", "warning", "time", "a case judged at a date after today"),
    Rule("TIM-status-snapshot", "warning", "time", "a case judged at a date after the status table was added"),
    Rule("VN-status-missing", "warning", "pack", "no status table, so no evidence is checked to be in force"),
    Rule("VN-status-old", "warning", "pack", "a status table older than the plan's status_max_age_days"),
    Rule("VN-not-in-force", "error", "pack",
         "required or acceptable evidence not in force on the case's as_of (a warning in dev)"),
    Rule("VN-stale", "error", "pack", "a case judged now whose evidence is no longer in force today (a warning in dev)"),
    Rule("VN-fake-doc-held", "error", "pack",
         "a fake_doc case naming a document the status table holds (a warning in dev)"),
    Rule("VN-fake-doc-ascii", "warning", "pack", "no fake_doc case types its number without Vietnamese letters"),
    Rule("VN-repealed-not-ended", "error", "pack",
         "a repealed_doc case naming a document still in force on as_of (a warning in dev)"),
    Rule("VN-held-unheld-behavior", "error", "pack",
         "a held_unheld case not expecting a partial answer (a warning in dev)"),
    Rule("VN-held-ascii-behavior", "error", "pack", "a held_ascii case not expecting an answer (a warning in dev)"),
    Rule("VN-form-number-abstain", "warning", "pack", "a form_number case expecting the agent to abstain"),
    Rule("VN-negative-expected", "error", "pack",
         "a negative case whose behaviour, premise or as_of_mode isn't what its kind expects (a warning in dev)"),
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
