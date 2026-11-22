"""check: the gate, and what is still owed.

check builds the set first, so every problem build finds is one check reports. It then holds the set to every rule:
- **integrity:** pinned sources, engine-written files and the label chain unchanged; every returned sheet merged;
- **privacy:** nothing the masker finds in any text a case carries, a document's name included;
- **the pack's rules:** for vn-legal, the evidence in force on as_of, by the team's status table, and the negative cases
  set up as the pack says;
- **isolation:** no question, long history turn, cluster or near-duplicate in two splits; each split near its share;
  holdout cases as they were frozen;
- **conversations:** tools the plan names; no history replayed by too many of a split's conversations;
- **documents:** each in the corpus map;
- **coverage:** eligible cases against each target of the plan;
- **time:** no case judged in the future, or past its expiry.

A rule held by split (severity_in) is an error for a case in test or holdout, the cases the gate counts, and a warning
for one in dev or not split yet. check lists what is owed, target by target; check.json keeps the result, which the card
reads.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import date

from . import __version__
from .build import build, load_drafts
from .candidates import load_candidates
from .clusters import clusters_of, isolation_keys
from .conversation import lead_in_key
from .corpus import load_corpus_map
from .labels import LABELS_FILE, SIGNED, Agreement, agreement, chain_breaks, gating_items, read_events
from .limits import (ACCEPT_ALL_MIN_ITEMS, AUTHORED_HISTORY_SHARE, LARGEST_CLUSTER_SHARE, MIN_PAIRS,
                     SPLIT_SHARE_TOLERANCE_PP)
from .masking import MASK_TOKEN, WRITTEN, Masker, is_identifier
from .privacy import strings
from .model import DEFAULT_K, FACETS, SPLITS, Plan, Target, required_n
from .near import near_pairs
from .packs import RefError, as_date
from .packs.vn_legal.negatives import negative_problems
from .packs.vn_legal.refs import find_document_numbers, normalize_text
from .rules import Problem, Severity, problem
from .sheets import confirm_rows
from .split import load_splits, retired
from .stats import n_halfwidth, with_design_effect
from .status import in_force, load_status
from .workspace import Workspace, atomic_write, dumps_json

CHECK_FILE = "check.json"


@dataclass
class CheckResult:
    problems: list[Problem] = field(default_factory=list)
    coverage: list[dict] = field(default_factory=list)
    owed: list[str] = field(default_factory=list)
    largest_cluster: tuple[int, int] = (0, 0)
    agreement: dict = field(default_factory=dict)     # check.json's agreement: pairs, κ and its interval, shares
    by_split: dict = field(default_factory=dict)      # each split's live cases, clusters and cases by kind

    @property
    def errors(self) -> int:
        return sum(p.severity == "error" for p in self.problems)

    @property
    def warnings(self) -> int:
        return sum(p.severity == "warning" for p in self.problems)


def _texts(value: object, path: str = "", written: bool = False) -> Iterator[tuple[str, str]]:
    """Every string a case or a draft carries, with where it is: where privacy is checked. A typed check's arguments,
    an evidence reference and a conversation's turns are text a person wrote too. The engine's ids aren't
    (masking.is_identifier): its hashes and candidate ids, an export's trace and observation ids, the corpus map's ids,
    the case ids a draft names, which a plate or phone pattern can match by chance; an id in a tool call's arguments or
    result, or a rubric item's or check's id, is."""
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            if not is_identifier(key, item, written):
                yield from _texts(item, f"{path}.{key}" if path else str(key), written or key in WRITTEN)
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from _texts(item, f"{path}[{i}]", written)


def severity_in(split: str | None) -> Severity:
    """A rule held by split: an error where the gate counts cases (test, holdout), a warning elsewhere."""
    return "error" if split in ("test", "holdout") else "warning"


def _isolation(ws: Workspace, cases: list[dict], plan: Plan | None) -> list[Problem]:
    """What two splits share that they mustn't: a question or long history turn, a cluster, a near-duplicate; a split
    far off its share; a holdout case changed since it was frozen."""
    problems: list[Problem] = []
    live = [case for case in cases if case.get("split") and not retired(case)]
    by_key: dict[str, dict[str, str]] = {}
    for case in live:
        for key in set(isolation_keys(case, ws.pack)):
            by_key.setdefault(key, {}).setdefault(case["split"], case["case_id"])
    for by in by_key.values():
        if len(by) > 1:
            ids = sorted(by.values())
            problems.append(problem("ISO-key-across", ids[0], f"asks what {', '.join(ids[1:])} asks, in another split "
                                                              f"({', '.join(sorted(by))}): keep one, or run "
                                                              "`split --reconcile`"))
    by_cluster: dict[str, dict[str, str]] = {}
    for case in live:
        by_cluster.setdefault(case.get("cluster_id") or case["case_id"], {}).setdefault(case["split"], case["case_id"])
    for by in by_cluster.values():
        if len(by) > 1:
            ids = sorted(by.values())
            problems.append(problem("ISO-cluster-across", ids[0], f"its cluster holds {', '.join(ids[1:])} too, in "
                                                                  f"{', '.join(sorted(by))}: run `split --reconcile`"))
    split_of = {case["case_id"]: case["split"] for case in live}
    for a, b in near_pairs({case["case_id"]: case["question"] for case in live if case.get("question")}, ws.pack.fold):
        if split_of[a] != split_of[b]:
            problems.append(problem("ISO-near-duplicate", a, f"asks almost what {b} asks, in {split_of[b]}"))
    counts = Counter(split_of.values())
    if plan is not None and counts:
        for name in SPLITS:
            share = counts[name] / len(split_of)
            if abs(share - plan.splits[name]) * 100 > SPLIT_SHARE_TOLERANCE_PP:
                problems.append(problem("ISO-split-share", "splits.json", f"{name} holds {share:.0%} of the cases, the "
                                                                          f"plan {plan.splits[name]:.0%}: add cases "
                                                                          "or clusters"))
    assigned = load_splits(ws)["cases"]
    built = {case["case_id"] for case in cases}
    for case_id, entry in sorted(assigned.items()):
        if case_id not in built and (entry.get("split") == "holdout" or entry.get("exported")):
            where = f"exported in {entry['exported']}" if entry.get("exported") else "in holdout"
            problems.append(problem("ISO-case-missing", case_id, f"splits.json holds it {where}, but no draft builds "
                                                                 "it now: restore it, or retire it on a sheet"))
    for case in cases:
        if retired(case):
            continue                     # what a retired case holds no longer counts
        entry = assigned.get(case["case_id"]) or {}
        if entry.get("split") == "holdout" and entry.get("frozen_sha") and entry["frozen_sha"] != case["case_sha"]:
            problems.append(problem("ISO-holdout-changed", case["case_id"]))
    return problems


def _conversations(ws: Workspace, cases: list[dict], plan: Plan | None) -> list[Problem]:
    problems: list[Problem] = []
    tools = plan.all_tools if plan is not None else frozenset()
    for case in cases:
        for turn in (case.get("input") or {}).get("turns") or []:
            for call in (turn.get("assistant") or {}).get("tool_calls") or []:
                if tools and call["name"] not in tools:
                    problems.append(problem("CNV-tool-undeclared", case["case_id"],
                                            f"turn {turn['n']} calls {call['name']}, which plan.yaml's agent.tools "
                                            "doesn't name"))
    for name in SPLITS:
        talks = [case for case in cases if case["kind"] == "conversation" and case.get("split") == name]
        histories = Counter(key for case in talks if (key := lead_in_key(case, ws.pack)))
        for key, count in histories.items():
            if count > 1 and count > AUTHORED_HISTORY_SHARE * len(talks):
                problems.append(problem("CNV-history-reused", name, f"{count} of the {len(talks)} conversations in "
                                                                    f"{name} replay one history: vary the lead-ins"))
    return problems


def _documents_and_time(ws: Workspace, cases: list[dict], today: date) -> list[Problem]:
    problems: list[Problem] = []
    for case in cases:
        severity = severity_in(case.get("split"))
        documents = [("documents", document) for document in case.get("documents") or []]
        for n, turn in enumerate((case.get("input") or {}).get("turns") or []):
            documents += [(f"input.turns[{n}].user.documents", d) for d in turn["user"].get("documents") or []]
        for path, document in documents:
            if not document.get("corpus_id"):
                problems.append(problem("DOC-not-in-corpus", case["case_id"], f"{path} ({document.get('ref')}) isn't "
                                                                              "in inputs/corpus_map.csv: ask the data "
                                                                              "owner for it", severity=severity))
        if case.get("expires_on") and case["expires_on"] < today.isoformat():
            problems.append(problem("TIM-expired", case["case_id"], f"expired on {case['expires_on']}: issue a confirm "
                                                                    "sheet to reconfirm it", severity=severity))
    merged = {entry["id"] for entry in ws.data.get("sheets", []) if entry.get("merged")}
    for path in sorted((ws.root / "sheets" / "returned").glob("*.xlsx")):
        if path.stem not in merged:
            problems.append(problem("INT-sheet-unmerged", f"sheets/returned/{path.name}", "set.json doesn't record "
                                                                                         "it merged: merge it again"))
    return problems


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
        where, severity = case["case_id"], severity_in(case.get("split"))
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
                    problems.append(problem("VN-not-in-force", where, f"{ref_text} isn't in force on {as_of}", severity=severity))
                elif case.get("as_of_mode", "now") == "now" and in_force(status, ref, today) is False:
                    problems.append(problem("VN-stale", where, f"{ref_text} is no longer in force on {today}", severity=severity))
            if as_of > (as_date(entry["added"]) if entry else as_of):
                problems.append(problem("TIM-status-snapshot", where, f"as_of {as_of} is after the status table was "
                                                                     "added: add a fresher one"))
        negative = case.get("negative")
        behavior = expected.get("behavior")
        docs = [doc for doc, _ in _named_docs(case.get("question") or "")]
        if negative == "fake_doc" and status is not None and any(doc in held for doc in docs):
            problems.append(problem("VN-fake-doc-held", where, "a fake_doc case names a document the status table holds",
                                    severity=severity))
        if negative == "repealed_doc" and status is not None and as_of is not None:
            for doc in docs:
                ref = ws.pack.parse_ref(doc)
                if in_force(status, ref, as_of) is not False:
                    problems.append(problem("VN-repealed-not-ended", where, f"{doc} hasn't ended by {as_of}", severity=severity))
        if negative == "held_unheld" and behavior != "partial":
            problems.append(problem("VN-held-unheld-behavior", where, "a held_unheld case expects a partial answer",
                                    severity=severity))
        if negative == "held_ascii" and behavior != "answer":
            problems.append(problem("VN-held-ascii-behavior", where, "a held_ascii case expects an answer", severity=severity))
        if negative == "form_number" and behavior == "abstain":
            problems.append(problem("VN-form-number-abstain", where, "a form's number isn't a document: the agent "
                                                                    "should answer, not abstain"))
        problems += negative_problems(case, where, severity=severity)
        if negative == "not_yet_in_force" and status is not None and as_of is not None:
            for doc in docs:
                if in_force(status, ws.pack.parse_ref(doc), as_of):
                    problems.append(problem("VN-negative-expected", where, f"a not_yet_in_force case names {doc}, "
                                                                           f"in force on {as_of} already",
                                            severity=severity))
    fakes = [c for c in cases if c.get("negative") == "fake_doc"]
    if fakes and not any(surface != canonical for c in fakes for canonical, surface in
                         _named_docs(c.get("question") or "") if "Đ" in canonical):
        problems.append(problem("VN-fake-doc-ascii", "cases", "no fake_doc case types its number without Vietnamese "
                                                              "letters (ND-CP for NĐ-CP): add one"))
    return problems


def _counts_toward(case: Mapping, target: Target, value: str | None) -> bool:
    """Whether a case counts toward a target (for one value of its facet): its kind, facet and slice; a variant only
    toward a target of a slice it carries; a conversation only toward a target of its turn."""
    slices = case.get("slices") or []
    return (case.get("kind") == target.kind and (value is None or case.get(target.per) == value)
            and (target.slice is None or target.slice in slices)
            and (not case.get("variant_of") or target.slice is not None)
            and (target.kind != "conversation" or (case.get("input") or {}).get("target_turn") == (target.k or DEFAULT_K)))


def _coverage(plan: Plan | None, cases: list[dict], mean_cluster: float) -> tuple[list[dict], list[Problem], list[str]]:
    rows, problems, owed = [], [], []
    if plan is None:
        return rows, problems, ["plan.yaml: fill in every TODO and fix what check lists (the plan's owner)"]
    declared = {"persona": plan.personas, "domain": plan.domains, "job": plan.jobs}
    for target in plan.targets:
        needed = with_design_effect(required_n(plan, target), mean_cluster)    # clustered cases count less, as the
        for value in (declared[target.per] if target.per in FACETS else [None]):   # spec multiplies each n
            chosen = [c for c in cases if _counts_toward(c, target, value)]
            counted = [c for c in chosen if c.get("eligible") and c.get("split") == target.split]
            eligible = len(counted)
            name = target.id + (f"/{value}" if value else "")
            rows.append({"target": target.id, "facet": value, "kind": target.kind, "split": target.split,
                         "min": target.min, "target_n": target.target, "drafted": len(chosen),
                         "in_split": sum(1 for c in chosen if c.get("split") == target.split and not retired(c)),
                         "eligible": eligible,
                         "eligible_clusters": len({c.get("cluster_id") or c["case_id"] for c in counted}),
                         "required_n": needed})
            if eligible < target.min:
                problems.append(problem("COV-below-min", name, f"owed: {target.min - eligible} more eligible "
                                                               f"{target.kind} cases ({len(chosen)} drafted)"))
                owed.append(f"{name}: {eligible}/{target.min} eligible, {len(chosen)} drafted: short of its min "
                            "(the plan's owner)")
            elif eligible < target.target:
                problems.append(problem("COV-below-target", name, f"{eligible} eligible, {target.target} targeted"))
        if target.min < needed:
            problems.append(problem("COV-plan-n", target.id, f"min {target.min} is below the {needed} its "
                                                             f"stats need with clusters of {mean_cluster:.1f} cases"))
    stats = plan.stats
    needed = with_design_effect(n_halfwidth(stats.expected_pass, stats.max_halfwidth_pp / 100, stats.confidence),
                                mean_cluster)
    for name in plan.reported:
        eligible = sum(1 for c in cases if c.get("eligible") and name in (c.get("slices") or []))
        if eligible < needed:
            problems.append(problem("COV-slice-n", name, f"{eligible} eligible cases carry it; its pass rate needs "
                                                         f"{needed} for ±{stats.max_halfwidth_pp:g} points"))
    return rows, problems, owed


def _eligibility(cases: list[dict], plan: Plan | None, events: list[dict], today: date) -> list[Problem]:
    """Protected cases that don't count, and why; labels from ids the plan doesn't list or dated after today; dev
    results resting on drafts; a labeller who accepts every draft."""
    problems: list[Problem] = []
    for case in cases:
        if case.get("split") in ("test", "holdout") and not case.get("eligible") and not retired(case):
            problems.append(problem("ELG-not-eligible", case["case_id"], "; ".join(case.get("why_not") or [])))
        if case.get("reviewed_on") and case["reviewed_on"] > today.isoformat():
            problems.append(problem("ELG-future-review", case["case_id"], f"reviewed on {case['reviewed_on']}, after "
                                                                          f"today ({today}): check the day its sheet "
                                                                          "was saved"))
    if plan is not None:
        listed = {entry["id"] for entry in plan.labellers}
        events_by = Counter(event["labeller"] for event in events)
        for labeller in sorted(set(events_by) - listed):
            problems.append(problem("ELG-unknown-labeller", labeller, f"{events_by[labeller]} label events from "
                                                                      f"{labeller}, whom plan.yaml's "
                                                                      "labelling.labellers doesn't list: list the id"))
    dev = sum(1 for case in cases if case.get("split") == "dev" and not retired(case)    # a disputed item keeps its
              and any(_label(case, item).get("origin") not in SIGNED for item in gating_items(case)))      # draft too
    if dev:
        problems.append(problem("ELG-dev-unsigned", "dev", f"{dev} dev cases hold unsigned items: results on dev rest "
                                                           "on drafts"))
    actions: dict[str, list[str]] = {}
    for event in events:
        if event["kind"] == "label" and event["item"] not in ("case", "comment") and not event.get("blind"):
            actions.setdefault(event["labeller"], []).append(event["action"])
    for labeller, taken in sorted(actions.items()):
        if len(taken) >= ACCEPT_ALL_MIN_ITEMS and all(action == "accept" for action in taken):
            problems.append(problem("ELG-accept-all", labeller, f"accepted every draft, {len(taken)} items: ask them to "
                                                                "read each draft before accepting it"))
    return problems


def _agreement(ws: Workspace, cases: list[dict], plan: Plan | None, events: list[dict]
               ) -> tuple[Agreement | None, list[Problem]]:
    """The experts' agreement, as eligibility judges it (every labelled case), with κ's interval; nothing before the
    first label is merged."""
    if plan is None or not any(event["kind"] == "label" for event in events):
        return None, []
    agreed = agreement(events, cases, pack=ws.pack, seed=ws.data["seed"], jaccard_min=plan.jaccard_min,
                       with_interval=True)
    if plan.double_share == 0:
        return agreed, [problem("AGR-not-measured", "plan.yaml", "labelling.double_share is 0: set it to 0.2 to "
                                                                 "measure the experts' agreement")]
    problems: list[Problem] = []
    if (agreed.double_share or 0.0) + 1e-9 < plan.double_share:
        problems.append(problem("AGR-double-share", LABELS_FILE, f"{agreed.double_share or 0.0:.2f} of the labelled "
                                                                 "cases are labelled twice, blind; the plan asks "
                                                                 f"{plan.double_share:.2f}: issue label sheets with "
                                                                 "--double"))
    if agreed.pairs:
        low = agreed.interval.low if agreed.interval is not None else None
        if agreed.kappa is None:
            problems.append(problem("AGR-kappa", LABELS_FILE, "undefined: every double-labelled case has one behaviour: "
                                                              "label cases of other behaviours on the double share "
                                                              "(the negatives)"))
        elif agreed.kappa < plan.kappa_min:
            problems.append(problem("AGR-kappa", LABELS_FILE, f"κ {agreed.kappa:.2f} on {agreed.pairs} pairs, below "
                                                              f"{plan.kappa_min:.2f}: adjudicate the disputes, and go "
                                                              "through the labelling guide with the experts"))
        elif low is None:
            problems.append(problem("AGR-kappa-low-bound", LABELS_FILE, "κ's interval is withheld: too many resamples "
                                                                        "leave it undefined; double-label cases of "
                                                                        "other behaviours"))
        elif low < plan.kappa_min:
            problems.append(problem("AGR-kappa-low-bound", LABELS_FILE, f"κ {agreed.kappa:.2f}, but its interval "
                                                                        f"reaches down to {low:.2f}, below "
                                                                        f"{plan.kappa_min:.2f}: double-label more "
                                                                        "cases"))
        if agreed.pairs < MIN_PAIRS:
            problems.append(problem("AGR-few-pairs", LABELS_FILE, f"κ rests on {agreed.pairs} pairs: read it with "
                                                                  f"care until {MIN_PAIRS} or more"))
    return agreed, problems


def _label(case: Mapping, item: str) -> Mapping:
    return (case.get("labels") or {}).get(item) or {}


def _unsigned(case: Mapping, item: str) -> bool:
    """An item nobody has signed, and no dispute waits on (a dispute is the adjudicator's)."""
    return _label(case, item).get("origin") not in SIGNED and not _label(case, item).get("disputed")


def _owed_labels(ws: Workspace, cases: list[dict], plan: Plan | None, today: date) -> list[str]:
    """What the experts and the adjudicator owe, one line each, ending with who owes it."""
    owed: list[str] = []
    live = [case for case in cases if not retired(case)]
    unsplit = sum(1 for case in live if not case.get("split"))
    if unsplit:
        owed.append(f"{unsplit} cases have no split yet: run `split` (the plan's owner)")
    protected = [case for case in live if case.get("split") in ("test", "holdout")]
    unsigned = sum(1 for case in protected if any(_unsigned(case, item) for item in gating_items(case)))
    if unsigned:
        owed.append(f"{unsigned} test and holdout cases hold unsigned items: label them on label sheets (the experts)")
    disputed = sorted((case["case_id"], item) for case in protected            # each named: an item outside the
                      for item, label in (case.get("labels") or {}).items() if label.get("disputed"))  # gating ones
    if disputed:                                                               # (a premise) is named nowhere else
        named = f"{len(disputed)} disputed items ({', '.join(f'{case_id} {item}' for case_id, item in disputed)})"
        if plan is not None and any(entry.get("role") == "adjudicator" for entry in plan.labellers):
            owed.append(f"{named}: decide them on an adjudicate sheet (the adjudicator)")
        else:
            owed.append(f"{named} need an adjudicator: name one in the plan (the plan's owner)")
    compiled = {case["case_id"]: case for case in cases}
    asked = [item for case in protected for item, _, _ in confirm_rows(case, compiled, today)]
    if asked:
        owed.append(f"{len(asked)} confirmations owed ({', '.join(sorted(set(asked)))}): answer them on a confirm sheet "
                    "(the experts)")
    out = [entry for entry in ws.data.get("sheets", []) if not entry.get("merged")]
    for role, tasks in (("the experts", ("label", "confirm")), ("the adjudicator", ("adjudicate",))):
        theirs = [entry for entry in out if entry["task"] in tasks]
        if theirs:
            owed.append(f"sheets out since {min(entry['issued'] for entry in theirs)}: "
                        f"{', '.join(sorted(entry['id'] for entry in theirs))}: fill them in and return them ({role})")
    return owed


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
    breaks = chain_breaks(ws)
    if breaks:
        problems.append(problem("INT-label-chain", LABELS_FILE, f"{'; '.join(breaks[:3])}: run `merge <set> --rebuild`"))
    if ws.data["pack"]["version"] != ws.pack.version:
        problems.append(problem("INT-pack-version", "set.json", f"made with pack version {ws.data['pack']['version']}, "
                                                                f"not {ws.pack.version}: make a new set"))
    ws.today = today                         # eligibility and expiry are judged on the day check runs for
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
    problems += _isolation(ws, built.cases, plan) + _conversations(ws, built.cases, plan) + \
        _documents_and_time(ws, built.cases, today)
    events = read_events(ws)
    problems += _eligibility(built.cases, plan, events, today)
    agreed, more = _agreement(ws, built.cases, plan, events)
    problems += more
    sizes = Counter(clusters_of(built.cases, ws.pack, cluster_by=plan.cluster_by if plan is not None else "article")
                    .values())
    largest = max(sizes.values(), default=0)
    result.largest_cluster = (largest, len(built.cases))
    if built.cases and largest / len(built.cases) > LARGEST_CLUSTER_SHARE:
        problems.append(problem("ISO-cluster-large", "cases", f"one cluster holds {largest} of {len(built.cases)} "
                                                              "cases: add cases that rest on other articles, or, when "
                                                              "most cases cite one article besides their own, set "
                                                              "splits.cluster_by: primary_article in plan.yaml"))
    mean_cluster = len(built.cases) / len(sizes) if sizes else 1.0
    result.coverage, more, short = _coverage(plan, built.cases, mean_cluster)
    problems += more
    result.owed = _owed_labels(ws, built.cases, plan, today)
    if any(p.rule == "VN-status-missing" for p in problems):
        result.owed.append("inputs/status.csv: the status table of the law's versions (the data owner)")
    waiting = sum(1 for record in load_candidates(ws).values() if record["kind"] == "turn"
                  and {"context", "attachment"} & set(record.get("flags") or []))
    if waiting and load_corpus_map(ws) is None:
        result.owed.append(f"inputs/corpus_map.csv, and the documents {waiting} turns rest on (the data owner)")
    result.owed += short
    result.problems = sorted(problems)
    splits = Counter(case["split"] for case in built.cases if case.get("split") and not retired(case))
    result.by_split = {name: {"cases": splits[name],
                              "clusters": len({case.get("cluster_id") or case["case_id"] for case in built.cases
                                               if case.get("split") == name and not retired(case)}),
                              "kinds": dict(sorted(Counter(case["kind"] for case in built.cases
                                                           if case.get("split") == name and not retired(case)).items()))}
                       for name in SPLITS}
    interval = agreed.interval if agreed is not None else None
    result.agreement = {"pairs": agreed.pairs if agreed is not None else 0,
                        "kappa": _rounded(agreed.kappa if agreed is not None else None),
                        "low": _rounded(interval.low if interval is not None else None),
                        "high": _rounded(interval.high if interval is not None else None),
                        "premise_kappa": _rounded(agreed.premise_kappa if agreed is not None else None),
                        "jaccard_mean": _rounded(agreed.jaccard_mean if agreed is not None else None),
                        "double_share": _rounded(agreed.double_share if agreed is not None else None),
                        "plan_double_share": plan.double_share if plan is not None else None}
    atomic_write(ws.root / CHECK_FILE, dumps_json({
        "checked": today.isoformat(), "engine": __version__, "errors": result.errors, "warnings": result.warnings,
        "problems": [{"severity": p.severity, "rule": p.rule, "where": p.where, "message": p.message}
                     for p in result.problems],
        "coverage": result.coverage, "owed": result.owed, "largest_cluster": list(result.largest_cluster),
        "splits": {name: splits[name] for name in SPLITS}, "by_split": result.by_split,
        "eligible": sum(1 for case in built.cases if case.get("eligible")), "agreement": result.agreement}))
    return result


def _rounded(value: float | None) -> float | None:
    return round(value, 4) if value is not None else None
