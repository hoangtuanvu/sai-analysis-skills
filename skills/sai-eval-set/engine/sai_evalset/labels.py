"""labels.jsonl: every label an expert gave, one event a line, each chained to the line before it; and what the events
make of each case: its effective labels, the set's agreement, and whether the case is eligible.

An event is {seq, prev, kind, sheet, sheet_sha, labeller, role, case_id, item, action, value, case_sha, item_sha, blind,
labelled_on, merged_at}. `seq` counts from 1, `prev` is the sha256 of the line before ("" for the first), and set.json's
labels_head is the sha256 of the last line, so an event changed, dropped or moved is seen: chain_breaks says where, and
check reports it as INT-label-chain. Only merge appends.

**Effective labels.** Only events on the case's current content count (their case_sha is the case's); for each item,
each labeller's latest. An adjudication decides; two signers who agree make a human_expert label (evidence agrees on the
articles its required references rest on, see agreed_evidence), two who don't a dispute; one signer who wrote or edited
a value makes a human_expert label, one who accepted a draft a human_adjudicated one; an item nobody signed keeps its
draft's origin.

**Eligibility.** A case counts toward the gate in test or holdout, with every gating item signed and none disputed, its
confirmations given, not retired, expired or stale, its parent eligible, and the set's agreement met.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date

from .agreement import Interval, article_jaccard, kappa, kappa_interval
from .packs import Pack, RefError
from .workspace import Workspace

LABEL_ORIGINS = ("human_expert", "human_adjudicated", "imported", "current_system", "llm_drafted", "synthetic")
SIGNED = ("human_expert", "human_adjudicated")
RETIRING = ("reject", "unsure", "retire")
CONFIRMATIONS = ("history_neutral", "variant_ok", "documents_ok")


@dataclass(frozen=True)
class Label:
    item: str
    value: object
    origin: str
    by: tuple[str, ...] = ()
    adjudicator: str | None = None
    signed_on: str | None = None
    event: int | None = None
    disputed: bool = False

    @property
    def signed(self) -> bool:
        return self.origin in SIGNED and not self.disputed


@dataclass(frozen=True)
class Agreement:
    pairs: int
    kappa: float | None
    interval: Interval | None
    premise_kappa: float | None
    jaccard_mean: float | None
    double_share: float | None
    labelled: int

LABELS_FILE = "labels.jsonl"
EVENT_KEYS = ("seq", "prev", "kind", "sheet", "sheet_sha", "labeller", "role", "case_id", "item", "action", "value",
              "case_sha", "item_sha", "blind", "labelled_on", "merged_at")


def _line(event: Mapping) -> bytes:
    return (json.dumps({key: event.get(key) for key in EVENT_KEYS}, ensure_ascii=False, sort_keys=True)
            + "\n").encode("utf-8")


def read_events(ws: Workspace) -> list[dict]:
    path = ws.root / LABELS_FILE
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def chain_breaks(ws: Workspace) -> list[str]:
    """Where the chain doesn't hold, one line each; nothing when it does."""
    path = ws.root / LABELS_FILE
    head = ws.data.get("labels_head")
    if not path.is_file():
        return ["labels.jsonl is missing, though set.json records labels"] if head else []
    found, prev = [], ""
    for n, line in enumerate(path.read_bytes().splitlines(keepends=True), 1):
        try:
            event = json.loads(line)
        except ValueError:
            found.append(f"line {n}: not JSON")
            event = {}
        if event and event.get("seq") != n:
            found.append(f"line {n}: seq is {event.get('seq')}, not {n}")
        if event and event.get("prev") != prev:
            found.append(f"line {n}: prev doesn't match line {n - 1}" if n > 1 else "line 1: prev isn't empty")
        prev = hashlib.sha256(line).hexdigest()
    if (prev or None) != head:
        found.append("labels_head differs from the last line")
    return found


def append_events(ws: Workspace, events: Sequence[Mapping], *, fresh: bool = False) -> None:
    """Number and chain `events` after the last line (or from scratch, `fresh`), and record the new head."""
    path = ws.root / LABELS_FILE
    existing = b"" if fresh or not path.is_file() else path.read_bytes()
    lines = existing.splitlines(keepends=True)
    prev = hashlib.sha256(lines[-1]).hexdigest() if lines else ""
    out = [existing]
    for seq, event in enumerate(events, len(lines) + 1):
        line = _line({**event, "seq": seq, "prev": prev})
        out.append(line)
        prev = hashlib.sha256(line).hexdigest()
    ws.data["labels_head"] = prev or None
    ws.write_derived(LABELS_FILE, b"".join(out))


def current(events: Sequence[Mapping], case: Mapping) -> list[Mapping]:
    """The case's events on its current content, in order."""
    return sorted((event for event in events if event["case_id"] == case["case_id"]
                   and event.get("case_sha") == case.get("case_sha")), key=lambda event: event["seq"])


def stale_signers(events: Sequence[Mapping], case: Mapping) -> list[str]:
    """Who signed the case before its content changed."""
    return sorted({event["labeller"] for event in events if event["case_id"] == case["case_id"]
                   and event.get("case_sha") != case.get("case_sha") and event["item"] != "comment"})


def gating_items(case: Mapping) -> list[str]:
    """The items a case is labelled on (its confirmations aside): what a sheet asks and eligibility needs signed."""
    if case.get("generated") or case.get("origin") in ("derived", "variant") or case.get("inherits"):
        return []
    if case["kind"] == "retrieval":
        return ["evidence"]
    essential = [f"rubric:{item['id']}" for item in (case.get("expected") or {}).get("rubric") or []
                 if item.get("weight") == "essential"]
    return ["behavior", "evidence", "reference_answer", *essential]


def has_documents(case: Mapping) -> bool:
    return bool(case.get("documents")) or any(turn["user"].get("documents")
                                              for turn in (case.get("input") or {}).get("turns") or [])


def confirmations(case: Mapping) -> list[str]:
    """The yes-or-no items a case needs."""
    found = []
    if case.get("inherits"):
        found.append("history_neutral")
    if case.get("origin") == "variant" and not case.get("generated"):
        found.append("variant_ok")
    if has_documents(case) and not case.get("generated"):
        found.append("documents_ok")
    return found


def draft_value(case: Mapping, item: str) -> object:
    expected = case.get("expected") or {}
    if item == "evidence":
        evidence = expected.get("evidence") or {}
        return {"required": list(evidence.get("required") or []), "acceptable": list(evidence.get("acceptable") or []),
                "forbidden": list(evidence.get("forbidden") or []), "as_of": case.get("as_of")}
    if item == "premise":
        return expected.get("premise") or "ok"
    if item.startswith("rubric:"):
        return next((rubric for rubric in expected.get("rubric") or [] if f"rubric:{rubric.get('id')}" == item), None)
    return expected.get(item) if item in ("behavior", "reference_answer") else None


def _parsed(refs: Sequence[str], pack: Pack) -> list:
    found = []
    for ref in refs or []:
        try:
            found.append(pack.parse_ref(ref))
        except RefError:
            continue
    return found


def _forbids(forbidden: Sequence, refs: Sequence) -> bool:
    return any((ref.doc, ref.path) == (bar.doc, bar.path) and bar.pin in (None, ref.pin) for bar in forbidden
               for ref in refs)


def agreed_evidence(a: Mapping, b: Mapping, *, jaccard_min: float, pack: Pack) -> dict | None:
    """The evidence two labellers agree on, or None when they don't: the articles their required references rest on
    overlap by jaccard_min or more, neither forbids what the other requires or accepts, and their as_of match. Then
    required holds the references both require, and the article of each article both require without a shared
    reference; acceptable, every other reference either requires or accepts; forbidden, both labellers' forbidden."""
    if (a or {}).get("as_of") != (b or {}).get("as_of"):
        return None
    required_a, required_b = list(a.get("required") or []), list(b.get("required") or [])
    if article_jaccard(required_a, required_b, pack.cluster_key) < jaccard_min:
        return None
    claims_a = _parsed(required_a + list(a.get("acceptable") or []), pack)
    claims_b = _parsed(required_b + list(b.get("acceptable") or []), pack)
    if _forbids(_parsed(a.get("forbidden") or [], pack), claims_b) or \
            _forbids(_parsed(b.get("forbidden") or [], pack), claims_a):
        return None
    both = set(required_a) & set(required_b)
    articles = ({pack.cluster_key(ref) for ref in required_a} & {pack.cluster_key(ref) for ref in required_b}) - \
        {pack.cluster_key(ref) for ref in both}
    required = sorted(both | articles)
    either = set(required_a) | set(required_b) | set(a.get("acceptable") or []) | set(b.get("acceptable") or [])
    return {"required": required, "acceptable": sorted(either - set(required)),
            "forbidden": sorted(set(a.get("forbidden") or []) | set(b.get("forbidden") or [])), "as_of": a.get("as_of")}


def _value(event: Mapping) -> object:
    return event["action"] if event["item"] == "case" else event["value"]


def effective(events: Sequence[Mapping], case: Mapping, *, jaccard_min: float, pack: Pack) -> dict[str, Label]:
    """Each item's effective label, its gating items and confirmations included when nobody signed them."""
    mine = current(events, case)
    latest: dict[str, dict[str, Mapping]] = {}
    decided: dict[str, Mapping] = {}
    for event in mine:
        if event["item"] == "comment":
            continue
        if event["kind"] == "adjudicate":
            decided[event["item"]] = event
        else:
            latest.setdefault(event["item"], {})[event["labeller"]] = event
    drafts = case.get("drafts") or {}
    labels: dict[str, Label] = {}
    for item in sorted(set(latest) | set(decided) | set(gating_items(case)) | set(confirmations(case))):
        by = latest.get(item, {})
        signers = tuple(sorted(by))
        if item in decided:
            event = decided[item]
            labels[item] = Label(item, event["value"], "human_adjudicated", signers, event["labeller"],
                                 event["labelled_on"], event["seq"])
        elif not by:
            labels[item] = Label(item, draft_value(case, item), drafts.get(item) or "llm_drafted")
        elif len(signers) == 1:
            event = by[signers[0]]
            labels[item] = Label(item, _value(event), "human_adjudicated" if event["action"] == "accept" else "human_expert",
                                 signers, None, event["labelled_on"], event["seq"])
        else:
            first, second = by[signers[0]], by[signers[1]]
            last = max(first, second, key=lambda event: event["seq"])
            if item == "evidence":
                value = agreed_evidence(first["value"], second["value"], jaccard_min=jaccard_min, pack=pack)
                agree = value is not None
            else:
                value, agree = _value(first), _value(first) == _value(second)
            labels[item] = Label(item, value, "human_expert", signers[:2], None, last["labelled_on"], last["seq"]) \
                if agree else Label(item, None, drafts.get(item) or "llm_drafted", signers[:2], None, None, last["seq"],
                                    disputed=True)
    return labels


def agreement(events: Sequence[Mapping], cases: Sequence[Mapping], *, pack: Pack, seed: int, jaccard_min: float,
              with_interval: bool = False) -> Agreement:
    """The set's agreement on its blind double share: κ on behaviour (with its cluster-bootstrap interval when asked),
    κ on premise, the mean article Jaccard of evidence, and the share of labelled cases labelled twice, blind (a
    retrieval case, with no behaviour to pair, counts by its evidence)."""
    behaviour, premise, jaccards, clusters = [], [], [], []
    labelled = doubled = 0
    for case in cases:
        mine = current(events, case)
        labelled += any(event["kind"] == "label" for event in mine)
        blind: dict[str, dict[str, object]] = {}
        for event in mine:
            if event.get("blind") and event["kind"] == "label":
                blind.setdefault(event["item"], {})[event["labeller"]] = event["value"]
        doubled += any(len(by) > 1 for by in blind.values())
        pair = [blind.get("behavior", {})[name] for name in sorted(blind.get("behavior", {}))[:2]]
        if len(pair) == 2:
            behaviour.append(pair)
            clusters.append(case.get("cluster_id") or case["case_id"])
        pair = [blind.get("premise", {})[name] for name in sorted(blind.get("premise", {}))[:2]]
        if len(pair) == 2:
            premise.append(pair)
        pair = [blind.get("evidence", {})[name] for name in sorted(blind.get("evidence", {}))[:2]]
        if len(pair) == 2:
            jaccards.append(article_jaccard((pair[0] or {}).get("required") or [], (pair[1] or {}).get("required") or [],
                                            pack.cluster_key))
    value = kappa([a for a, _ in behaviour], [b for _, b in behaviour]) if behaviour else None
    interval = kappa_interval([a for a, _ in behaviour], [b for _, b in behaviour], clusters, seed=f"{seed}:kappa") \
        if with_interval and behaviour else None
    return Agreement(len(behaviour), value, interval,
                     kappa([a for a, _ in premise], [b for _, b in premise]) if premise else None,
                     sum(jaccards) / len(jaccards) if jaccards else None,
                     doubled / labelled if labelled else None, labelled)


def _said(label: Label | None, yes: str, no: str, missing: str) -> str | None:
    if label is None or not label.signed:
        return missing
    if label.value == "no":
        return no.format(by=", ".join(label.by) or label.adjudicator or "an expert")
    return None


def eligibility(case: Mapping, labels: Mapping[str, Label], *, agreement: Agreement, plan, today: date,
                stale: Sequence[str], parent_eligible: bool | None, signers_before: Sequence[str] = ()
                ) -> tuple[bool, list[str]]:
    """Whether a case counts toward the gate, and every reason it doesn't, in a fixed order."""
    why: list[str] = []
    split = case.get("split")
    if split is None:
        why.append("no split yet")
    elif split == "dev":
        why.append("in dev: only test and holdout cases count")
    retired = labels.get("case")
    if retired is not None and retired.value in RETIRING:
        why.append(f"retired ({retired.value} by {', '.join(retired.by)})")
    gating = gating_items(case)
    signed = {item for item in gating if labels.get(item) is not None and labels[item].signed}
    disputed = [item for item in gating if labels.get(item) is not None and labels[item].disputed]
    answers = [item for item in gating if item == "reference_answer" or item.startswith("rubric:")]
    unsigned = [item for item in gating if item not in answers and item not in signed and item not in disputed]
    if answers and not signed & set(answers) and not set(answers) & set(disputed):
        unsigned.append("reference_answer")              # a reference answer, or an essential rubric item instead
    if unsigned:
        why.append(f"not signed: {', '.join(unsigned)}")
    if disputed:
        why.append(f"disputed: {', '.join(disputed)}")
    if signers_before and (unsigned or disputed or any(labels.get(item) is None or not labels[item].signed
                                                       for item in confirmations(case))):
        why.append(f"labels stale: the case changed after {', '.join(signers_before)} signed it")
    for item, said in (("history_neutral", ("history not confirmed neutral", "history changes the answer ({by} said no)")),
                       ("variant_ok", ("variant not confirmed", "variant asks something else ({by} said no)")),
                       ("documents_ok", ("documents not confirmed", "documents wrong ({by} said no)"))):
        if item in confirmations(case) and (reason := _said(labels.get(item), "yes", said[1], said[0])):
            why.append(reason)
    expires = case.get("expires_on")
    if expires and expires < today.isoformat():
        why.append(f"expired on {expires}")
    why += [f"stale: {ref} isn't in force on {today.isoformat()}" for ref in stale]
    if parent_eligible is False:
        parent = case.get("inherits") or case.get("variant_of") or case.get("derived_from")
        why.append(f"parent {parent} isn't eligible")
    if agreement.labelled and plan.double_share > 0:
        if agreement.pairs == 0:
            why.append("agreement: no double-labelled pairs yet")
        elif agreement.kappa is None:
            why.append("agreement: κ undefined")
        elif agreement.kappa < plan.kappa_min:
            why.append(f"agreement: κ {agreement.kappa:.2f} below {plan.kappa_min:.2f}")
        if agreement.double_share is not None and agreement.double_share + 1e-9 < plan.double_share:
            why.append(f"agreement: double share {agreement.double_share:.2f} below {plan.double_share:.2f}")
    return not why, why
