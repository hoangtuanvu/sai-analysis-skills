"""card: a candidate's pre-registration, written before it is measured.

A card names the one lever the candidate changes, the hypothesis it tests, what it changes, and the evidence it rests on
(Compass insights, a trace review, traces or eval results). One lever at a time is what lets a measurement say what worked;
a lever outside the run's change scope is refused, and a with-approval lever needs a human's approval. A card is never
rewritten, so the hypothesis can't follow the result.
"""
from __future__ import annotations

import re
import shutil
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

import yaml

from .frozen import require_sealed_rules
from .protect import guard_texts
from .refusals import Refusal
from .rules import APPROVAL, LEVERS, Rules
from .workspace import Run, atomic_write, check_text, copy_agent, now_iso
from .yamlio import dump_yaml

SCHEMA = "sai-loop/card/1"
EVIDENCE_KINDS = ("compass", "review", "trace", "eval")
MAX_HYPOTHESIS = 600
MAX_CHANGE = 1200
MAX_REF = 200
MAX_NAME = 40
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
CARD_FILE = "card.yaml"


@dataclass(frozen=True)
class Card:
    round: int
    candidate: str
    lever: str
    hypothesis: str
    change: str
    evidence: tuple[tuple[str, str], ...]
    approved: bool
    created: str


def check_name(name: str) -> str:
    if not NAME.match(name) or len(name) > MAX_NAME:
        raise Refusal("candidate-name", name=name, most=MAX_NAME)
    return name


def parse_evidence(values: Sequence[str]) -> list[tuple[str, str]]:
    """KIND:REF, once for each: the kind one of EVIDENCE_KINDS, the ref up to MAX_REF characters with no spaces (it may
    hold colons)."""
    found = []
    for value in values:
        kind, sep, ref = value.partition(":")
        if not sep or kind not in EVIDENCE_KINDS or not ref or len(ref) > MAX_REF or re.search(r"\s", ref):
            raise Refusal("evidence", problem=f"{value[:60]!r} isn't a kind and a ref", most=MAX_REF)
        found.append((kind, ref))
    return found


def check_lever(rules: Rules, given: Sequence[str], approved: bool) -> str:
    """The one lever a card names, which the change scope allows."""
    if len(given) != 1 or re.search(r"[,+\s]", given[0]):
        raise Refusal("one-lever", given=", ".join(given))
    lever = given[0]
    if lever not in LEVERS:
        raise Refusal("unknown-lever", lever=lever, levers=", ".join(LEVERS))
    scope = rules.change_scope.get(lever, "no")
    if scope == "no":
        allowed = ", ".join(name for name in LEVERS if rules.change_scope.get(name, "no") != "no")
        raise Refusal("lever-off", lever=lever, allowed=allowed)
    if scope == APPROVAL and not approved:
        raise Refusal("lever-approval", lever=lever)
    return lever


def card_names(run: Run, number: int) -> list[str]:
    """The candidates of a round that have a card."""
    folder = run.round_dir(number) / "candidates"
    return sorted(entry.name for entry in folder.iterdir() if (entry / CARD_FILE).is_file()) if folder.is_dir() else []


def write_card(run: Run, *, number: int, name: str, levers: Sequence[str], hypothesis: str, change: str,
               evidence: Sequence[str], approved: bool) -> tuple[Card, bool]:
    """Write a candidate's card, and seed its agent folder from the round's agent unless it exists. The Card, and whether
    the agent folder was seeded."""
    run.require_round(number)
    run.require_open(number)
    source = run.agent_dir(number)
    if not source.is_dir():
        raise Refusal("no-round-agent", round=number, path=f"round-{number}/agent", previous=number - 1)
    require_sealed_rules(run)                        # the scope a card is held to is the one that was sealed
    check_name(name)
    lever = check_lever(run.rules, levers, approved)
    refs = parse_evidence(evidence)
    hypothesis = check_text(hypothesis, "hypothesis", MAX_HYPOTHESIS)
    change = check_text(change, "change", MAX_CHANGE)
    guard_texts(run.rules, {"hypothesis": hypothesis, "change": change, "candidate name": name,
                            "evidence": " ".join(ref for _, ref in refs)})
    existing = card_names(run, number)
    if name in existing:
        raise Refusal("card-exists", round=number, name=name)
    if len(existing) >= run.rules.candidates:
        raise Refusal("candidates-full", round=number, n=len(existing))
    folder = run.candidate_dir(number, name)
    seeded = not (folder / "agent").exists()
    if seeded:
        try:
            copy_agent(source, folder / "agent")
        except BaseException:                        # no half-made copy, and no card for a candidate that has none
            shutil.rmtree(folder / "agent", ignore_errors=True)
            with suppress(OSError):
                folder.rmdir()
            raise
    card = Card(number, name, lever, hypothesis, change, tuple(refs), approved, now_iso())
    atomic_write(folder / CARD_FILE, dump_yaml({
        "schema": SCHEMA, "round": number, "candidate": name, "lever": lever, "hypothesis": hypothesis,
        "change": change, "evidence": [{"kind": kind, "ref": ref} for kind, ref in refs], "approved": approved,
        "created": card.created}))
    run.log(number, f"card {name} (lever {lever}): {hypothesis}")
    return card, seeded


def load_card(run: Run, number: int, name: str) -> Card:
    """A candidate's card; refused where there is none, or it isn't one this engine wrote."""
    check_name(name)                       # a name goes into paths: never one that leaves the candidates' folder
    path = run.candidate_dir(number, name) / CARD_FILE
    if not path.is_file():
        raise Refusal("no-card", round=number, name=name)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if data["schema"] != SCHEMA:
            raise ValueError(data["schema"])
        return Card(int(data["round"]), str(data["candidate"]), str(data["lever"]), str(data["hypothesis"]),
                    str(data["change"]), tuple((str(e["kind"]), str(e["ref"])) for e in data["evidence"]),
                    bool(data["approved"]), str(data["created"]))
    except (yaml.YAMLError, UnicodeDecodeError, KeyError, TypeError, ValueError):
        raise Refusal("bad-input", name=str(Path(path).name),
                      problem=f"isn't a {SCHEMA} card this engine wrote: don't edit a card, write a new candidate") from None
