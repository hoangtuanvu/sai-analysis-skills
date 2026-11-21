"""build: the agent's case drafts (cases/*.yaml) compiled into build/set.jsonl, every problem reported at once.

A draft is held to the model (model.validate_case). Its `from` is resolved to the candidate it names, whose masked text
becomes the case's question only when the engine marked it clean; otherwise the draft must write the question itself
(`rewritten` then says the case doesn't quote its source). A compiled case carries:
- its sources (an import row, or a trace and observation);
- its slices, with the computed ones (unaccented, negative:<kind>);
- where each drafted value came from (`drafts`: imported, when it is the source's own, else llm_drafted);
- a case_sha of its content.

Splits and expert labels come later, so every case is ineligible for now and says why. Conversation drafts wait for the
version of build that composes them.
"""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field

from .candidates import load_candidates
from .masking import Masker
from .model import ENGINE_OWNED, Plan, load_yaml, validate_case
from .packs import Pack
from .rules import Problem, problem
from .workspace import Workspace, dumps_jsonl, sha256_bytes

BUILT = "build/set.jsonl"
NOT_YET = ["no split yet", "no expert labels yet"]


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
    pack, masker, lists = ws.pack, ws.masker(), ws.lists()
    seen: dict[str, str] = {}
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
            continue
        if draft.get("kind") == "conversation":
            result.problems.append(problem("BLD-conversation-later", f"{where} {case_id}"))
            result.skipped["conversation"] += 1
            continue
        case, more = _compile(draft, f"{where} {case_id}", candidates, pack, masker, plan)
        result.problems += more
        if case is None:
            result.skipped["unresolved"] += 1
            continue
        result.cases.append(case)
    firsts: dict[str, dict] = {}
    for case in result.cases:
        key = pack.fold(case.get("question") or "")
        if not key:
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


def _linked(case: Mapping, other: Mapping) -> bool:
    links = {case.get("variant_of"), case.get("derived_from"), case.get("inherits"), case.get("cluster")}
    return other["case_id"] in links or (case.get("cluster") is not None and case.get("cluster") == other.get("cluster"))


def _compile(draft: Mapping, where: str, candidates: Mapping[str, dict], pack: Pack, masker: Masker,
             plan: Plan | None) -> tuple[dict | None, list[Problem]]:
    case = json.loads(json.dumps({k: v for k, v in draft.items() if k != "from"}, ensure_ascii=False, default=str))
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
    if case.get("as_of") is None and plan is not None and plan.as_of is not None:
        case["as_of"] = plan.as_of.isoformat()
    if case.get("as_of_mode") is None and plan is not None:                     # the plan's, as as_of is
        case["as_of_mode"] = plan.as_of_mode
    expected = case.get("expected") or {}
    required = sorted((expected.get("evidence") or {}).get("required") or [])
    reference = expected.get("reference_answer")
    imported = candidate is not None and candidate["kind"] == "question"
    case["drafts"] = {
        "behavior": "llm_drafted",
        "evidence": "imported" if imported and required and required == sorted(candidate["cited"]) else "llm_drafted",
        "reference_answer": None if reference is None else
        "imported" if imported and candidate.get("answer") and reference == candidate["answer"]["text"] else "llm_drafted",
    }
    case["split"], case["eligible"], case["why_not"] = None, False, list(NOT_YET)
    case["case_sha"] = case_sha(case)
    return case, []
