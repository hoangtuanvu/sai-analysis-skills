"""check: the gate, and what is still owed.

check builds the set first, so every problem build finds is one check reports. It then holds the set to every rule this
version knows:
- **integrity:** pinned sources and engine-written files unchanged;
- **privacy:** nothing the masker finds in any text a case carries;
- **the pack's rules:** for vn-legal, the evidence in force on as_of, by the team's status table, and the negative cases
  set up as the pack says;
- **an isolation preview:** the largest cluster of cases that share a question, a source or an article;
- **coverage:** eligible cases against each target of the plan;
- **time.**

No case is eligible until it has a split and expert labels, which come in the next version, so a set fails the gate here
on coverage until then. check says so, target by target, in what it lists as owed. check.json keeps the result, which
the card reads.
"""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date

from . import __version__
from .build import build, load_drafts
from .candidates import load_candidates
from .limits import LARGEST_CLUSTER_SHARE
from .masking import MASK_TOKEN, Masker
from .privacy import strings
from .model import FACETS, Plan, required_n
from .packs import RefError, as_date
from .packs.vn_legal.refs import find_document_numbers, normalize_text
from .rules import Problem, problem
from .stats import with_design_effect
from .status import in_force, load_status
from .workspace import Workspace, atomic_write, dumps_json

CHECK_FILE = "check.json"


@dataclass
class CheckResult:
    problems: list[Problem] = field(default_factory=list)
    coverage: list[dict] = field(default_factory=list)
    owed: list[str] = field(default_factory=list)
    largest_cluster: tuple[int, int] = (0, 0)

    @property
    def errors(self) -> int:
        return sum(p.severity == "error" for p in self.problems)

    @property
    def warnings(self) -> int:
        return sum(p.severity == "warning" for p in self.problems)


def _texts(value: object, path: str = "") -> Iterator[tuple[str, str]]:
    """Every string a case or a draft carries, with where it is (its hash aside): where privacy is checked. A typed
    check's arguments, an evidence reference and a conversation's turns are text a person wrote too."""
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            if key != "case_sha":
                yield from _texts(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from _texts(item, f"{path}[{i}]")


class _Clusters:
    def __init__(self, ids: list[str]) -> None:
        self.parent = {i: i for i in ids}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, a: str, b: str) -> None:
        self.parent[self.find(a)] = self.find(b)

    def sizes(self) -> Counter:
        return Counter(self.find(x) for x in self.parent)


def _clusters(cases: list[dict], ws: Workspace) -> Counter:
    pack = ws.pack
    clusters = _Clusters([c["case_id"] for c in cases])
    first: dict[str, str] = {}
    for case in cases:
        expected = case.get("expected") or {}
        evidence = expected.get("evidence") or {}
        keys = [f"q:{pack.fold(case.get('question') or '')}"] if case.get("question") else []
        keys += [f"s:{json.dumps(s, sort_keys=True)}" for s in case.get("sources") or []]
        keys += [f"session:{s['session']}" for s in case.get("sources") or [] if isinstance(s, dict) and s.get("session")]
        keys += [f"a:{pack.cluster_key(ref)}" for ref in (evidence.get("required") or []) + (evidence.get("acceptable") or [])]
        keys += [f"c:{case['cluster']}"] if case.get("cluster") else []
        keys += [f"l:{case[link]}" for link in ("variant_of", "derived_from", "inherits") if case.get(link)]
        for key in keys:
            if key.startswith("l:") and key[2:] in clusters.parent:
                clusters.join(case["case_id"], key[2:])
            elif key in first:
                clusters.join(case["case_id"], first[key])
            else:
                first[key] = case["case_id"]
    return clusters.sizes()


def _named_docs(question: str) -> list[tuple[str, str]]:
    """(canonical, as typed) for each document number a question names."""
    return [(m.canonical, m.surface) for m in find_document_numbers(normalize_text(question))]


def _vn_rules(ws: Workspace, cases: list[dict], plan: Plan | None, today: date) -> list[Problem]:
    problems: list[Problem] = []
    try:
        status = load_status(ws)
    except ValueError as exc:
        return [problem("INT-source-changed", "inputs/status.csv", f"can't be read ({exc}): add it again with `inputs`")]
    if status is None:
        if cases:
            problems.append(problem("VN-status-missing", "inputs/status.csv",
                                    "add the team's status table with `sai-evalset inputs`, to check that evidence is "
                                    "in force"))
    else:
        entry = next((s for s in ws.data["sources"] if s["kind"] == "status"), None)
        added = as_date(entry["added"]) if entry else None
        max_age = ((plan.raw.get("refresh") or {}).get("status_max_age_days", 30)) if plan else 30
        if added is not None and (today - added).days > max_age:
            problems.append(problem("VN-status-old", "inputs/status.csv", f"added {added}, over {max_age} days ago: "
                                                                          "add a fresh one"))
    held = set(status or {})
    for case in cases:
        where = case["case_id"]
        as_of = as_date(case.get("as_of"))
        expected = case.get("expected") or {}
        evidence = expected.get("evidence") or {}
        if status is not None and as_of is not None:
            for ref_text in (evidence.get("required") or []) + (evidence.get("acceptable") or []):
                try:
                    ref = ws.pack.parse_ref(ref_text)
                except RefError:
                    continue
                if in_force(status, ref, as_of) is False:
                    problems.append(problem("VN-not-in-force", where, f"{ref_text} isn't in force on {as_of}"))
                elif case.get("as_of_mode", "now") == "now" and in_force(status, ref, today) is False:
                    problems.append(problem("VN-stale", where, f"{ref_text} is no longer in force on {today}"))
            if as_of > (as_date(entry["added"]) if entry else as_of):
                problems.append(problem("TIM-status-snapshot", where, f"as_of {as_of} is after the status table was "
                                                                     "added: add a fresher one"))
        negative = case.get("negative")
        behavior = expected.get("behavior")
        docs = [doc for doc, _ in _named_docs(case.get("question") or "")]
        if negative == "fake_doc" and status is not None and any(doc in held for doc in docs):
            problems.append(problem("VN-fake-doc-held", where, "a fake_doc case names a document the status table holds"))
        if negative == "repealed_doc" and status is not None and as_of is not None:
            for doc in docs:
                ref = ws.pack.parse_ref(doc)
                if in_force(status, ref, as_of) is not False:
                    problems.append(problem("VN-repealed-not-ended", where, f"{doc} hasn't ended by {as_of}"))
        if negative == "held_unheld" and behavior != "partial":
            problems.append(problem("VN-held-unheld-behavior", where, "a held_unheld case expects a partial answer"))
        if negative == "held_ascii" and behavior != "answer":
            problems.append(problem("VN-held-ascii-behavior", where, "a held_ascii case expects an answer"))
        if negative == "form_number" and behavior == "abstain":
            problems.append(problem("VN-form-number-abstain", where, "a form's number isn't a document: the agent "
                                                                    "should answer, not abstain"))
    fakes = [c for c in cases if c.get("negative") == "fake_doc"]
    if fakes and not any(surface != canonical for c in fakes for canonical, surface in
                         _named_docs(c.get("question") or "") if "Đ" in canonical):
        problems.append(problem("VN-fake-doc-ascii", "cases", "no fake_doc case types its number without Vietnamese "
                                                              "letters (ND-CP for NĐ-CP): add one"))
    return problems


def _coverage(plan: Plan | None, cases: list[dict], mean_cluster: float) -> tuple[list[dict], list[Problem], list[str]]:
    rows, problems, owed = [], [], []
    if plan is None:
        return rows, problems, ["plan.yaml: fill in every TODO and fix what check lists (the plan's owner)"]
    declared = {"persona": plan.personas, "domain": plan.domains, "job": plan.jobs}
    for target in plan.targets:
        needed = with_design_effect(required_n(plan, target), mean_cluster)    # clustered cases count less, as the
        for value in (declared[target.per] if target.per in FACETS else [None]):   # spec multiplies each n
            chosen = [c for c in cases if c.get("kind") == target.kind
                      and (value is None or c.get(target.per) == value)
                      and (target.slice is None or target.slice in (c.get("slices") or []))]
            eligible = sum(1 for c in chosen if c.get("eligible") and c.get("split") == target.split)
            name = target.id + (f"/{value}" if value else "")
            rows.append({"target": target.id, "facet": value, "kind": target.kind, "split": target.split,
                         "min": target.min, "target_n": target.target, "drafted": len(chosen), "eligible": eligible,
                         "required_n": needed})
            if eligible < target.min:
                problems.append(problem("COV-below-min", name, f"owed: {target.min - eligible} more eligible "
                                                               f"{target.kind} cases ({len(chosen)} drafted)"))
                owed.append(f"{name}: {eligible}/{target.min} eligible, {len(chosen)} drafted: they need a split and "
                            "expert labels (the experts, then the adjudicator)")
            elif eligible < target.target:
                problems.append(problem("COV-below-target", name, f"{eligible} eligible, {target.target} targeted"))
        if target.min < needed:
            problems.append(problem("COV-plan-n", target.id, f"min {target.min} is below the {needed} its "
                                                             f"stats need with clusters of {mean_cluster:.1f} cases"))
    return rows, problems, owed


def check(ws: Workspace, *, today: date) -> CheckResult:
    result = CheckResult()
    problems = result.problems
    for entry in ws.data["sources"]:
        if not ws.pin_holds(entry):
            problems.append(problem("INT-source-changed", entry["id"], f"{entry['name']} changed since it was added: "
                                                                       "add the new export as a new file"))
    for rel in ws.changed_derived():
        if rel != "build/set.jsonl":
            problems.append(problem("INT-derived-changed", rel, "changed outside the engine: run the command that "
                                                                "wrote it again"))
    if ws.data["pack"]["version"] != ws.pack.version:
        problems.append(problem("INT-pack-version", "set.json", f"made with pack version {ws.data['pack']['version']}, "
                                                                f"not {ws.pack.version}: make a new set"))
    built = build(ws)
    problems += built.problems
    plan, _ = ws.plan()
    masker = ws.masker()
    for name in [ws.root.name] + [p.name for p in (ws.root / "cases").glob("*.yaml")]:
        if masker.find(name.replace("_", " ")):
            problems.append(problem("PRV-name-personal", name, "holds personal data: rename it"))
    hidden = ws.hidden()
    if hidden:
        names_only = Masker((), hide=hidden)
        holding = sum(any(names_only.find(text) for text in strings(record)) for record in load_candidates(ws).values())
        if holding:
            problems.append(problem("PRV-hidden-candidate", "candidates/", f"{holding} stored candidates hold a name "
                                                                           "privacy.yaml hides: run mine and import again"))
    built_ids = {case["case_id"] for case in built.cases}
    scanned = [(case["case_id"], case) for case in built.cases]
    scanned += [(draft["case_id"] if isinstance(draft.get("case_id"), str) else where, draft)   # drafts build kept
                for where, draft in load_drafts(ws)[0]                                       # back, conversations too
                if isinstance(draft, dict) and draft.get("case_id") not in built_ids]
    for owner, item in scanned:
        for path, text in _texts(item):
            kinds = sorted({kind for kind, _ in masker.find(text)})
            if kinds:
                problems.append(problem("PRV-detector", owner, f"{path} holds {', '.join(kinds)}: write it without"))
            elif MASK_TOKEN.search(text):
                problems.append(problem("PRV-mask-token", owner, f"{path} holds a mask token: write the sentence "
                                                                 "without it"))
    for case in built.cases:
        as_of = as_date(case.get("as_of"))
        if as_of is not None and as_of > today:
            problems.append(problem("TIM-as-of-future", case["case_id"], f"as_of {as_of} is after today"))
    if ws.pack.id == "vn-legal":
        problems += _vn_rules(ws, built.cases, plan, today)
    sizes = _clusters(built.cases, ws)
    largest = max(sizes.values(), default=0)
    result.largest_cluster = (largest, len(built.cases))
    if built.cases and largest / len(built.cases) > LARGEST_CLUSTER_SHARE:
        problems.append(problem("ISO-cluster-large", "cases", f"one cluster holds {largest} of {len(built.cases)} "
                                                              "cases: add cases that rest on other articles"))
    mean_cluster = len(built.cases) / len(sizes) if sizes else 1.0
    result.coverage, more, result.owed = _coverage(plan, built.cases, mean_cluster)
    problems += more
    if any(p.rule == "VN-status-missing" for p in problems):
        result.owed.append("inputs/status.csv: the status table of the law's versions (the data owner)")
    result.problems = sorted(problems)
    atomic_write(ws.root / CHECK_FILE, dumps_json({
        "checked": today.isoformat(), "engine": __version__, "errors": result.errors, "warnings": result.warnings,
        "problems": [{"severity": p.severity, "rule": p.rule, "where": p.where, "message": p.message}
                     for p in result.problems],
        "coverage": result.coverage, "owed": result.owed, "largest_cluster": list(result.largest_cluster)}))
    return result
