"""build: the agent's case drafts (cases/*.yaml) compiled into build/set.jsonl, every problem reported at once.

A draft is held to the model (model.validate_case). Its `from` is resolved to the candidate it names, whose masked text
becomes the case's question only when the engine marked it clean; otherwise the draft must write the question itself
(`rewritten` then says the case doesn't quote its source). A compiled case carries:
- its sources (an import row, or a trace and observation);
- its slices, with the computed ones (unaccented, negative:<kind>);
- where each drafted value came from (`drafts`: imported, when it is the source's own, else llm_drafted);
- a case_sha of its content.

Conversations compile last (conversation.py), so the qa case one inherits has compiled first; an `inherits` that names
no compiled qa case is SCH-link. A copies_value check whose value isn't the user's words is SCH-copies-value, for every
kind. Splits and expert labels come later, so every case is ineligible for now and says why.
"""
from __future__ import annotations

import copy
import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta

from .candidates import load_candidates
from .clusters import clusters_of
from .conversation import _inherited_expected, compile_conversation, copies_value_problems
from .corpus import CorpusMap, load_corpus_map
from .labels import (CONFIRMATIONS, LABEL_ORIGINS, Label, agreement, confirmations, current, draft_value, effective,
                     eligibility, gating_items, read_events, stale_signers)
from .status import load_status, stale_refs
from .limits import MAX_VERBATIM_USER_CHARS
from .masking import Masker
from .model import ENGINE_OWNED, Plan, load_yaml, validate_case
from .packs import Pack
from .rules import Problem, problem
from .split import load_splits
from .workspace import Workspace, dumps_jsonl, sha256_bytes

BUILT = "build/set.jsonl"
NOT_YET = ["no split yet", "no expert labels yet"]
VARIANT_TAKES = ("kind", "persona", "domain", "job", "expected", "documents", "sources", "as_of", "as_of_mode",
                 "negative", "rewritten")             # what the engine's unaccented variant takes from its parent


@dataclass
class Built:
    cases: list[dict] = field(default_factory=list)
    problems: list[Problem] = field(default_factory=list)
    skipped: Counter = field(default_factory=Counter)


def load_drafts(ws: Workspace) -> tuple[list[tuple[str, object]], list[Problem]]:
    """Every draft in cases/*.yaml, in file order, with where it is ("cases/qa.yaml#3")."""
    drafts: list[tuple[str, object]] = []
    problems: list[Problem] = []
    for path in sorted((ws.root / "cases").glob("*.yaml")):
        where = f"cases/{path.name}"
        data, found = load_yaml(path, where)
        problems += found
        if data is None:
            continue
        if not isinstance(data, list):
            problems.append(problem("SCH-yaml", where, "a cases file is a list of case drafts"))
            continue
        drafts += [(f"{where}#{n}", item) for n, item in enumerate(data, 1)]
    return drafts, problems


def case_sha(case: Mapping) -> str:
    """The sha256 of a case's content: everything but the fields the engine owns."""
    content = {key: value for key, value in case.items() if key not in ENGINE_OWNED}
    return sha256_bytes(json.dumps(content, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8"))


def build(ws: Workspace, *, write: bool = True) -> Built:
    plan, plan_problems = ws.plan()
    drafts, problems = load_drafts(ws)
    result = Built(problems=list(plan_problems) + problems)
    candidates = load_candidates(ws)
    pack, masker, lists, corpus = ws.pack, ws.masker(), ws.lists(), load_corpus_map(ws)
    seen: dict[str, str] = {}
    valid: list[tuple[str, Mapping]] = []
    for where, draft in drafts:
        found = validate_case(draft, where=where, plan=plan, pack=pack, lists=lists)
        case_id = draft.get("case_id") if isinstance(draft, Mapping) else None
        if isinstance(case_id, str):
            if case_id in seen:
                found.append(problem("SCH-duplicate-id", f"{where} {case_id}", f"case_id is used at {seen[case_id]} too"))
            else:
                seen[case_id] = where
        result.problems += found
        if any(p.severity == "error" for p in found):
            result.skipped["invalid"] += 1
        else:
            valid.append((f"{where} {case_id}", draft))
    compiled: dict[str, dict] = {}
    wheres: dict[str, str] = {}

    def keep(case: dict | None, more: list[Problem], at: str) -> None:
        if _keep(result, case, more, at):
            compiled[case["case_id"]], wheres[case["case_id"]] = case, at

    def broken(at: str, link: str, named: str, why: str | None = None) -> None:
        why = why or ("which didn't build" if named in seen else "which no draft is")
        keep(None, [problem("SCH-link", at, f"{link} names {named}, {why}")], at)

    def engine_made(parent: Mapping, suffix: str) -> str | None:
        """Where the engine's case `<parent>-<suffix>` is reported, or None when a draft holds its case_id."""
        case_id, at = f"{parent['case_id']}-{suffix}", wheres[parent["case_id"]]
        if case_id in seen or case_id in compiled:
            keep(None, [problem("SCH-duplicate-id", at, f"{case_id} is a draft's case_id, and the engine makes a case "
                                                        f"of {parent['case_id']} with it: rename that draft")], at)
            return None
        return f"{at.rsplit(' ', 1)[0]} {case_id}"

    # 1. qa and retrieval drafts that aren't variants; one derived from a case after the rest
    plain = [(at, d) for at, d in valid if d["kind"] != "conversation" and d.get("origin") != "variant"]
    for at, draft in sorted(plain, key=lambda item: item[1].get("derived_from") is not None):
        named = draft.get("derived_from")
        if named is not None and (compiled.get(named) or {}).get("kind") != "qa":
            broken(at, "derived_from", named, f"a {compiled[named]['kind']} case: a case derives from a qa case"
                   if named in compiled else None)
            continue
        keep(*_compile(draft, at, candidates, pack, masker, plan, corpus), at)
    # 2. authored variants, each once the case it rewords has compiled
    waiting = [(at, d) for at, d in valid if d.get("origin") == "variant"]
    while ready := [item for item in waiting if item[1]["variant_of"] not in {d["case_id"] for _, d in waiting}]:
        for item in ready:
            waiting.remove(item)
            at, draft = item
            parent = compiled.get(draft["variant_of"])
            if parent is None:
                broken(at, "variant_of", draft["variant_of"])
            elif parent["kind"] != draft["kind"]:
                broken(at, "variant_of", parent["case_id"], f"a {parent['kind']} case: a variant rewords a case of its "
                                                            "own kind")
            else:
                case, more = _compile(draft, at, candidates, pack, masker, plan, corpus)
                keep(_variant(case, draft, parent, plan) if case is not None else None, more, at)
    by_id = {draft["case_id"]: draft for _, draft in waiting}
    for at, draft in waiting:                     # each waits on another that waits: a cycle, or a case waiting on one
        chain, named = [draft["case_id"]], draft["variant_of"]
        while named in by_id and named not in chain:
            chain.append(named)
            named = by_id[named]["variant_of"]
        broken(at, "variant_of", draft["variant_of"], f"which makes a cycle: {' → '.join(chain + [named])}"
               if named == draft["case_id"] else "which didn't build")
    # 3. the engine's variants typed without accents, when the plan reports that slice
    if plan is not None and "unaccented" in plan.reported:
        for parent in sorted(list(compiled.values()), key=lambda c: c["case_id"]):
            question = parent.get("question") or ""
            if parent["kind"] in ("qa", "retrieval") and parent.get("origin") != "variant" and \
                    pack.unaccent(question) != question and (at := engine_made(parent, "unaccented")):
                keep(_unaccented(parent, pack.unaccent(question), pack, plan), [], at)
    # 4. conversations, after every case one may inherit
    substitutions = ws.substitutions()
    own: dict[str, Mapping] = {}                 # what each inheriting conversation adds to its parent's expected
    for at, draft in [(at, d) for at, d in valid if d["kind"] == "conversation"]:
        parent = None
        if draft.get("inherits") is not None:
            own[draft["case_id"]] = draft.get("expected") or {}
            parent = compiled.get(draft["inherits"])
            if parent is None or parent["kind"] != "qa":
                broken(at, "inherits", draft["inherits"], f"a {parent['kind']} case: a conversation inherits a qa case"
                       if parent is not None else None)
                continue
        case, more = compile_conversation(
            draft, at, candidates=candidates, parent=parent, masker=masker, pack=pack, substitutions=substitutions,
            max_verbatim_user_chars=plan.max_verbatim_user_chars if plan is not None else MAX_VERBATIM_USER_CHARS)
        if case is not None:
            for turn in case["input"]["turns"]:
                if turn["user"].get("documents"):
                    turn["user"]["documents"] = _documents(turn["user"]["documents"], corpus)
            reference = (case.get("expected") or {}).get("reference_answer")
            _finish(case, plan, dict(parent["drafts"]) if parent is not None else
                    {"behavior": "llm_drafted", "evidence": "llm_drafted",
                     "reference_answer": None if reference is None else "llm_drafted"})
        keep(case, more, at)
    # 5. retrieval cases derived from the qa cases that answer, when a target derives them
    if plan is not None and any(target.derive_from == "qa" for target in plan.targets):
        for parent in sorted(list(compiled.values()), key=lambda c: c["case_id"]):
            expected = parent.get("expected") or {}
            if parent["kind"] == "qa" and parent.get("origin") != "variant" and \
                    expected.get("behavior") in ("answer", "partial") and \
                    (expected.get("evidence") or {}).get("required") and (at := engine_made(parent, "ret")):
                keep(_derived(parent, plan), [], at)
    assigned = load_splits(ws)["cases"]
    cluster_ids = clusters_of(result.cases, pack, cluster_by=plan.cluster_by if plan is not None else "article")
    for case in result.cases:                                    # the split `split` gave it, and its cluster now
        case["cluster_id"] = cluster_ids[case["case_id"]]
        if case["case_id"] in assigned:
            case["split"] = assigned[case["case_id"]]["split"]
            case["why_not"] = [reason for reason in case["why_not"] if reason != "no split yet"]
    if plan is not None:
        _apply_labels(ws, result.cases, plan, pack, own)
    firsts: dict[str, dict] = {}
    for case in result.cases:
        key = pack.fold(case.get("question") or "")
        if not key or case.get("generated") or case.get("origin") == "derived":     # the engine's: its parent's say
            continue
        if key in firsts and not _linked(case, firsts[key]):
            result.problems.append(problem("BLD-duplicate-question", case["case_id"],
                                           f"folds the same as {firsts[key]['case_id']}: link them (variant_of) or "
                                           "keep one"))
        firsts.setdefault(key, case)
    result.cases.sort(key=lambda c: c["case_id"])
    if write:
        ws.write_derived(BUILT, dumps_jsonl(result.cases))
    return result


def _keep(result: Built, case: dict | None, problems: list[Problem], where: str) -> bool:
    """A compiled case joins the build unless it, or a copies_value check of its, has an error."""
    if case is not None:
        problems = problems + copies_value_problems(case, where)
    result.problems += problems
    if case is None or any(p.severity == "error" for p in problems):
        result.skipped["unresolved"] += 1
        return False
    result.cases.append(case)
    return True


def _from_parent(case: dict, parent: Mapping, own: Mapping | None, pack: Pack) -> None:
    """A child's expectations from its parent's effective ones (the child's case_sha stays its drafts'): a variant the
    parent's, an inheriting conversation the parent's with its own rubric items and checks after, a derived case the
    parent's evidence."""
    expected = copy.deepcopy(parent.get("expected") or {})
    if case.get("inherits"):
        target = case["input"]["target_turn"]
        case["expected"] = _inherited_expected(parent, own or {}, target, lambda *_: None)
    elif case.get("origin") == "derived":
        case["expected"] = {"evidence": expected.get("evidence") or {}}
    elif case.get("generated"):
        checks = expected.get("checks")
        if checks:
            expected["checks"] = [{**check, "value": pack.unaccent(str(check["value"]))}
                                  if check.get("type") == "copies_value" else check for check in checks]
        case["expected"] = expected
    else:
        case["expected"] = expected
    if case.get("inherits") or case.get("generated") or case.get("origin") == "derived":
        for key in ("as_of", "as_of_mode"):
            if parent.get(key) is not None:
                case[key] = parent[key]


def _signed(case: dict, labels: Mapping[str, Label]) -> None:
    """The case's expected with every signed value in place of its draft."""
    expected = case.setdefault("expected", {})
    for item, label in labels.items():
        if not label.signed:
            continue
        if item in ("behavior", "premise", "reference_answer"):
            expected[item] = label.value
        elif item == "evidence" and isinstance(label.value, Mapping):
            expected["evidence"] = {role: list(label.value.get(role) or []) for role in ("required", "acceptable",
                                                                                         "forbidden")}
            if label.value.get("as_of"):
                case["as_of"] = label.value["as_of"]
        elif item.startswith("rubric:"):
            rubric = [entry for entry in expected.get("rubric") or [] if f"rubric:{entry.get('id')}" != item]
            expected["rubric"] = rubric + ([label.value] if label.value is not None else [])


def _apply_labels(ws: Workspace, cases: list[dict], plan: Plan, pack: Pack, own: Mapping[str, Mapping]) -> None:
    """Each case's effective labels and what follows from them: its expected (signed values; a child's from its
    parent's effective ones), label_origin, reviewed_on, expires_on, corrections, comments, then eligibility. Cases come
    in compile order, so a parent's labels are in place before its children's."""
    events = read_events(ws)
    try:
        status = load_status(ws)
    except ValueError:                           # check reports a status table that doesn't read
        status = None
    by_id = {case["case_id"]: case for case in cases}
    refresh = plan.raw.get("refresh") if isinstance(plan.raw.get("refresh"), Mapping) else {}
    max_age = refresh.get("max_age_days") if isinstance(refresh.get("max_age_days"), int) else None
    labels_of: dict[str, dict[str, Label]] = {}
    for case in cases:
        parent = by_id.get(case.get("inherits") or case.get("variant_of") or case.get("derived_from"))
        if parent is not None:
            _from_parent(case, parent, own.get(case["case_id"]), pack)
        labels = effective(events, case, jaccard_min=plan.jaccard_min, pack=pack)
        labels_of[case["case_id"]] = labels
        case["corrections"] = [{"item": item, "event": label.event} for item, label in sorted(labels.items())
                               if label.origin == "human_expert" and item not in CONFIRMATIONS + ("case", "reconfirm")
                               and label.event is not None and label.value != draft_value(case, item)]
        _signed(case, labels)
        case["labels"] = {item: {"origin": label.origin, "by": list(label.by), "adjudicator": label.adjudicator,
                                 "signed_on": label.signed_on, "event": label.event,
                                 **({"disputed": True} if label.disputed else {})} for item, label in labels.items()}
        items = gating_items(case) + confirmations(case)
        answers = [item for item in items if item == "reference_answer" or item.startswith("rubric:")]
        if any(item in labels and labels[item].signed for item in answers):     # one signed answer stands for the
            items = [item for item in items if item not in answers or labels[item].signed]   # others, as in eligibility
        gating = [labels[item] for item in items if item in labels]
        if gating:
            case["label_origin"] = max((label.origin for label in gating), key=LABEL_ORIGINS.index)
            dates = [label.signed_on for label in gating if label.signed and label.signed_on]
            reviewed = max(dates) if dates else None
        else:
            case["label_origin"] = (parent or {}).get("label_origin", "llm_drafted")
            reviewed = (parent or {}).get("reviewed_on")
        again = labels.get("reconfirm")
        if reviewed and again is not None and again.signed and again.value == "yes" and again.signed_on > reviewed:
            reviewed = again.signed_on
        case["reviewed_on"] = reviewed
        case["expires_on"] = (date.fromisoformat(reviewed) + timedelta(days=max_age)).isoformat() \
            if reviewed and max_age else None
        case["comments"] = [{"by": event["labeller"], "sheet": event["sheet"], "text": event["value"]}
                            for event in current(events, case) if event["item"] == "comment"]
    agreed = agreement(events, cases, pack=pack, seed=ws.data["seed"], jaccard_min=plan.jaccard_min)
    for case in cases:
        parent = by_id.get(case.get("inherits") or case.get("variant_of") or case.get("derived_from"))
        case["eligible"], case["why_not"] = eligibility(
            case, labels_of[case["case_id"]], agreement=agreed, plan=plan, today=ws.today,
            stale=stale_refs(case, status, pack, ws.today), parent_eligible=parent["eligible"] if parent else None,
            signers_before=stale_signers(events, case))
        if case.get("origin") == "derived" and parent is not None:
            expected = parent.get("expected") or {}
            if expected.get("behavior") not in ("answer", "partial") or \
                    not (expected.get("evidence") or {}).get("required"):
                case["eligible"] = False                # nothing left to find: experts took its parent off answering
                case["why_not"].append(f"parent {parent['case_id']} no longer answers on required evidence")


def _documents(documents: list, corpus: CorpusMap | None) -> list[dict]:
    """Documents as a case carries them: {ref, role, name, corpus_id}, the corpus id the map gives the ref, or null."""
    resolved = []
    for document in documents:
        row = corpus.by_ref(document["ref"]) if corpus is not None and document.get("ref") else None
        resolved.append({"ref": document.get("ref"), "role": document.get("role"), "name": document.get("name"),
                         "corpus_id": row.corpus_id if row is not None else None})
    return resolved


def _variant(case: dict, draft: Mapping, parent: Mapping, plan: Plan | None) -> dict:
    """An authored variant: its own question and slices, and the expected, facets, documents, negative and as_of of
    the case it rewords (each of the last five unless it writes its own)."""
    case["expected"] = copy.deepcopy(parent.get("expected") or {})
    for key in ("persona", "domain", "job", "documents", "negative", "as_of", "as_of_mode"):
        if draft.get(key) is None and parent.get(key) is not None:
            case[key] = copy.deepcopy(parent[key])
    if case.get("negative"):
        case["slices"] = sorted(set(case["slices"]) | {f"negative:{case['negative']}"})
    return _finish(case, plan, dict(parent["drafts"]))


def _unaccented(parent: Mapping, question: str, pack: Pack, plan: Plan | None) -> dict:
    """The engine's variant of `parent` typed without accents: the parent's but for its question and slices, and a
    copies_value check's value, which the user now types without accents too."""
    case = {key: copy.deepcopy(parent[key]) for key in VARIANT_TAKES if key in parent}
    case.update(case_id=f"{parent['case_id']}-unaccented", origin="variant", variant_of=parent["case_id"],
                generated="unaccented", question=question, slices=sorted(set(parent["slices"]) | {"unaccented"}))
    checks = (case.get("expected") or {}).get("checks")
    if checks:
        case["expected"]["checks"] = [{**check, "value": pack.unaccent(str(check["value"]))}
                                      if check.get("type") == "copies_value" else check for check in checks]
    return _finish(case, plan, dict(parent["drafts"]))


def _derived(parent: Mapping, plan: Plan | None) -> dict:
    """The retrieval case a qa case that answers stands for: its question, and the evidence a search must find."""
    case = {key: copy.deepcopy(parent[key]) for key in ("question", "domain", "as_of", "as_of_mode", "sources",
                                                        "slices", "rewritten") if key in parent}
    case.update(case_id=f"{parent['case_id']}-ret", kind="retrieval", origin="derived", derived_from=parent["case_id"],
                expected={"evidence": copy.deepcopy(parent["expected"]["evidence"])})
    return _finish(case, plan, {"evidence": parent["drafts"]["evidence"]})


def _linked(case: Mapping, other: Mapping) -> bool:
    links = {case.get("variant_of"), case.get("derived_from"), case.get("inherits"), case.get("cluster")}
    return other["case_id"] in links or (case.get("cluster") is not None and case.get("cluster") == other.get("cluster"))


def _compile(draft: Mapping, where: str, candidates: Mapping[str, dict], pack: Pack, masker: Masker,
             plan: Plan | None, corpus: CorpusMap | None) -> tuple[dict | None, list[Problem]]:
    case = json.loads(json.dumps({k: v for k, v in draft.items() if k != "from"}, ensure_ascii=False, default=str))
    if case.get("documents"):
        case["documents"] = _documents(case["documents"], corpus)
    source = draft.get("from")
    candidate = None
    case["sources"], case["rewritten"] = [], False
    if source is not None:
        candidate = candidates.get(source)
        if candidate is None:
            return None, [problem("BLD-unknown-from", where, f"{source}: no such candidate (list shows them)")]
        if candidate["kind"] not in ("question", "turn"):
            return None, [problem("BLD-from-kind", where, f"{source} is a {candidate['kind']}: a qa or retrieval case "
                                                          "comes from a question or a turn")]
        if candidate["kind"] == "question":
            case["sources"] = [{"source": candidate["source"], "row": candidate["row"], "candidate": source}]
            text = candidate["question"]["text"]
        else:                                     # the session (a hash) clusters a conversation's turns together
            case["sources"] = [{"source": candidate["source"], "trace": candidate["trace"],
                                "observation": candidate["observation"], "path": candidate.get("path"),
                                "candidate": source, "session": candidate.get("session")}]
            text = candidate["user"]["text"]
        clean = "clean" in candidate["flags"] and masker.clean(text)        # privacy.yaml may have grown since
        written = draft.get("question")
        if isinstance(written, str) and written.strip():
            if not clean and pack.fold(written) == pack.fold(text):
                return None, [problem("BLD-not-clean", where, f"{source} isn't clean, and `question:` copies its text: "
                                                              "write the question in your own words")]
            case["rewritten"] = written != text
        elif clean:
            case["question"] = text
        else:
            return None, [problem("BLD-not-clean", where, f"{source} isn't clean: write the question in your own words "
                                                          "under `question:`")]
    slices = set(draft.get("slices") or [])
    if pack.unaccented(case.get("question") or ""):
        slices.add("unaccented")
    if draft.get("negative"):
        slices.add(f"negative:{draft['negative']}")
    case["slices"] = sorted(slices)
    expected = case.get("expected") or {}
    required = sorted((expected.get("evidence") or {}).get("required") or [])
    reference = expected.get("reference_answer")
    imported = candidate is not None and candidate["kind"] == "question"
    return _finish(case, plan, {
        "behavior": "llm_drafted",
        "evidence": "imported" if imported and required and required == sorted(candidate["cited"]) else "llm_drafted",
        "reference_answer": None if reference is None else
        "imported" if imported and candidate.get("answer") and reference == candidate["answer"]["text"] else "llm_drafted",
    }), []


def _finish(case: dict, plan: Plan | None, drafts: dict) -> dict:
    """What every compiled case gets: the plan's as_of when it has none, where its drafted values came from, no split
    or eligibility yet, and its sha."""
    if case.get("as_of") is None and plan is not None and plan.as_of is not None:
        case["as_of"] = plan.as_of.isoformat()
    if case.get("as_of_mode") is None and plan is not None:                     # the plan's, as as_of is
        case["as_of_mode"] = plan.as_of_mode
    case["drafts"] = drafts
    case["split"], case["eligible"], case["why_not"] = None, False, list(NOT_YET)
    case["case_sha"] = case_sha(case)
    return case
