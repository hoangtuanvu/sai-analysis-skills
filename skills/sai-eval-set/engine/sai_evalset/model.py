"""The case and plan model: what the agent writes in plan.yaml and cases/*.yaml, and the rules each must keep.

validate_plan reads a plan into a Plan, reporting every problem it finds rather than the first. A plan with an error reads
into None; a TODO left anywhere in it is one. validate_case checks one case draft against the plan and the pack. Both
report Problems by rule (rules.py), and neither reads anything but its input. load_yaml reads a file strictly: a key
given twice in one mapping is a problem, not a silent overwrite.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import yaml

from .packs import Pack, RefError, as_date
from .packs.vn_legal import NEGATIVES
from .rules import Problem, problem
from .stats import n_halfwidth, n_mcnemar

KINDS = ("qa", "conversation", "retrieval")
RESERVED_KINDS = ("classification",)
BEHAVIORS = ("answer", "partial", "abstain", "clarify", "refuse", "refer")
CLAIMLESS = ("abstain", "clarify", "refuse", "refer")
PREMISES = ("ok", "false", "outdated")
ORIGINS = ("log", "import", "composed", "authored", "variant", "derived")
WEIGHTS = ("essential", "important", "pitfall")
SPLITS = ("dev", "test", "holdout")
ROLES = ("expert", "adjudicator")
FACETS = ("persona", "domain", "job")
COMPUTED_SLICES = ("turn_5_plus", "unaccented", "has_tool_history")      # and negative:<kind>
FOLDS = ("exact", "case", "accents")
ATS = ("target", "any")
CHECK_FIELDS: dict[str, dict[str, bool]] = {     # check type -> {field: required}; every check also has id and veto
    "must_contain": {"any_of": True, "fold": False},
    "must_not_contain": {"any_of": False, "list": False, "fold": False},
    "tool_called": {"name": True, "args_contain": False, "at": False, "min": False},
    "tool_not_called": {"name": True, "at": False},
    "copies_value": {"value": True, "from_turn": True, "into": False},
    "max_prompt_tokens": {"value": True, "per": False},
    "vn.cites_in_force": {},
}
ENGINE_OWNED = ("split", "cluster_id", "labels", "label_origin", "reviewed_on", "expires_on", "corrections",
                "eligible", "why_not", "sources", "case_sha", "drafts", "rewritten")
DRAFT_KEYS = ("case_id", "kind", "origin", "from", "question", "input", "inherits", "variant_of", "derived_from",
              "cluster", "notes", "persona", "domain", "job", "slices", "as_of", "as_of_mode", "negative", "expected")
EXPECTED_KEYS = ("behavior", "premise", "evidence", "reference_answer", "rubric", "checks")
EVIDENCE_ROLES = ("required", "acceptable", "forbidden")
ORIGINS_BY_KIND = {"qa": ("log", "import", "authored", "variant"), "retrieval": ("log", "import", "authored", "variant"),
                   "conversation": ("composed", "log", "authored")}
FROM_ORIGINS = ("log", "import")
SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
LABELLER = re.compile(r"L\d{1,3}")
CANDIDATE_ID = re.compile(r"[qts]-[0-9a-f]{12}")
PLAN_KEYS = ("plan", "purpose", "as_of", "as_of_mode", "agent", "users", "kinds", "slices", "stats", "targets",
             "sources", "splits", "labelling", "evidence", "refresh", "privacy", "owners", "uses")


@dataclass(frozen=True)
class Stats:
    confidence: float = 0.95
    expected_pass: float = 0.8
    max_halfwidth_pp: float = 10.0
    paired_drop_pp: float = 10.0
    discordance: float = 0.15


@dataclass(frozen=True)
class Target:
    id: str
    kind: str
    split: str
    min: int
    target: int
    slice: str | None = None
    per: str | None = None
    sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class Plan:
    personas: tuple[str, ...]
    jobs: tuple[str, ...]
    domains: tuple[str, ...]
    kinds: tuple[str, ...]
    reported: tuple[str, ...]
    tracked: tuple[str, ...]
    stats: Stats
    targets: tuple[Target, ...]
    splits: Mapping[str, float]
    seed: int
    as_of: date | None
    as_of_mode: str
    max_verbatim_user_chars: int
    evidence_tools: tuple[str, ...]
    evidence_id_pattern: str | None
    web_tools: tuple[str, ...]
    drafting_tools: tuple[str, ...]
    labellers: tuple[Mapping[str, str], ...]
    double_share: float
    kappa_min: float
    jaccard_min: float
    tools: tuple[str, ...] = ()
    raw: Mapping[str, object] = field(default_factory=dict)    # the narrative fields the card quotes

    @property
    def all_tools(self) -> frozenset[str]:
        return frozenset(self.tools + self.web_tools + self.drafting_tools + self.evidence_tools)


# ---- reading YAML strictly ----------------------------------------------------------------------------------------

class _StrictLoader(yaml.SafeLoader):
    def __init__(self, stream: str) -> None:
        super().__init__(stream)
        self.repeated: list[tuple[str, int]] = []

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=True)
            if isinstance(key, Hashable):
                if key in seen:
                    self.repeated.append((str(key), key_node.start_mark.line + 1))
                seen.add(key)
        return super().construct_mapping(node, deep=deep)


def load_yaml(path: Path, where: str) -> tuple[object, list[Problem]]:
    """The YAML in `path`, and its problems: a key given twice in one mapping (SCH-duplicate-key), or text that isn't
    UTF-8 YAML (SCH-yaml, with the data None)."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None, [problem("SCH-yaml", where, "not UTF-8 text: save it as UTF-8")]
    loader = _StrictLoader(text)
    try:
        data = loader.get_single_data()
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        at = f"{where}:{mark.line + 1}" if mark is not None else where
        return None, [problem("SCH-yaml", at, f"not YAML ({getattr(exc, 'problem', None) or exc}): fix the syntax")]
    finally:
        loader.dispose()
    return data, [problem("SCH-duplicate-key", f"{where}:{line}", f"{key!r} is given twice in one mapping: keep one")
                  for key, line in loader.repeated]


def _strings(value: object, path: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _strings(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, list | tuple):
        for i, item in enumerate(value):
            yield from _strings(item, f"{path}[{i}]")


def _todo(value: object) -> bool:
    return any("TODO" in text for _, text in _strings(value))


def _str_list(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) and item.strip() for item in value)


def _number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


# ---- the plan -----------------------------------------------------------------------------------------------------

def validate_plan(data: object, *, pack: Pack, where: str = "plan.yaml") -> tuple[Plan | None, list[Problem]]:
    problems: list[Problem] = []

    def bad(path: str, message: str) -> None:
        problems.append(problem("PLN-bad-value", f"{where} {path}", message))

    def missing(path: str, message: str = "fill this in") -> None:
        problems.append(problem("PLN-missing", f"{where} {path}", message))

    if not isinstance(data, Mapping):
        missing("", "plan.yaml holds no plan: write one, as the skeleton `init` wrote shows")
        return None, problems
    for path, text in _strings(data):
        if "TODO" in text:
            missing(path)
    for key in data:
        if key not in PLAN_KEYS:
            bad(str(key), "unknown field: the plan's fields are in references/plan.md")
    if data.get("plan") != 1:
        bad("plan", "write plan: 1")

    def section(name: str, required: bool = False) -> Mapping:
        value = data.get(name)
        if value is None or (required and value == {}):           # an empty required section is a missing one
            if required:
                missing(name)
            return {}
        if not isinstance(value, Mapping):
            bad(name, "a mapping of fields")
            return {}
        return value

    def words(value: object, path: str, *, required: bool, default: Sequence[str] = ()) -> tuple[str, ...]:
        if value is None:
            if required:
                missing(path)
            return tuple(default)
        if _todo(value):
            return ()
        if not _str_list(value) or (required and not value):
            bad(path, "a list of names")
            return ()
        return tuple(value)

    def share(value: object, path: str, default: float, *, low_open: bool, high: float = 1.0) -> float:
        if value is None:
            return default
        if not _number(value) or not ((0 < value) if low_open else (0 <= value)) or value > high:
            bad(path, f"a number in {'(' if low_open else '['}0, {high}]")
            return default
        return float(value)

    if not _todo(data.get("purpose")) and not (isinstance(data.get("purpose"), str) and data["purpose"].strip()):
        missing("purpose", "the decisions this set must support")
    as_of = None
    if data.get("as_of") is None:
        if pack.needs_as_of:
            missing("as_of", "the date the law is judged at, YYYY-MM-DD")
    elif not _todo(data.get("as_of")):
        as_of = as_date(data.get("as_of"))
        if as_of is None:
            bad("as_of", "a date, YYYY-MM-DD")
    as_of_mode = data.get("as_of_mode", "now")
    if as_of_mode not in ("now", "fixed"):
        bad("as_of_mode", "now or fixed")
    agent = section("agent")
    tools = words(agent.get("tools"), "agent.tools", required=False)
    words(agent.get("skills"), "agent.skills", required=False)
    web_tools = words(agent.get("web_tools"), "agent.web_tools", required=False, default=("web_search",))
    drafting_tools = words(agent.get("drafting_tools"), "agent.drafting_tools", required=False)
    users = section("users", required=True)
    personas = words(users.get("personas"), "users.personas", required=bool(users))
    jobs = words(users.get("jobs"), "users.jobs", required=bool(users))
    domains = words(users.get("domains"), "users.domains", required=bool(users))
    kinds = words(data.get("kinds"), "kinds", required=True)
    for kind in kinds:
        if kind in RESERVED_KINDS:
            bad("kinds", f"{kind} is reserved for a later version")
        elif kind not in KINDS:
            bad("kinds", f"{kind}: the kinds are {', '.join(KINDS)}")
    slices = section("slices")
    reported = words(slices.get("reported"), "slices.reported", required=False)
    tracked = words(slices.get("tracked"), "slices.tracked", required=False)
    raw_stats = section("stats")
    stats = Stats(
        confidence=share(raw_stats.get("confidence"), "stats.confidence", 0.95, low_open=True, high=0.999),
        expected_pass=share(raw_stats.get("expected_pass"), "stats.expected_pass", 0.8, low_open=True, high=0.999),
        max_halfwidth_pp=share(raw_stats.get("max_halfwidth_pp"), "stats.max_halfwidth_pp", 10.0, low_open=True,
                               high=50.0),
        paired_drop_pp=share(raw_stats.get("paired_drop_pp"), "stats.paired_drop_pp", 10.0, low_open=True, high=50.0),
        discordance=share(raw_stats.get("discordance"), "stats.discordance", 0.15, low_open=True, high=0.999))
    if (stats.paired_drop_pp / 100) ** 2 >= stats.discordance:
        bad("stats.discordance", "the share of discordant pairs must be above the paired drop squared")
    declared_slices = set(reported) | set(tracked) | set(COMPUTED_SLICES)
    targets: list[Target] = []
    raw_targets = data.get("targets")
    if not raw_targets:
        missing("targets", "one target at least: a kind, a split and how many eligible cases it needs")
    elif not isinstance(raw_targets, list):
        bad("targets", "a list of targets")
    else:
        for i, item in enumerate(raw_targets):
            at = f"targets[{i}]"
            if not isinstance(item, Mapping):
                bad(at, "a mapping: id, kind, split, min, target")
                continue
            if _todo(item):
                continue
            unknown = set(item) - {"id", "kind", "split", "min", "target", "slice", "per", "sources"}
            if unknown:
                bad(at, f"unknown fields {', '.join(sorted(map(str, unknown)))}")
            tid, kind, split = item.get("id"), item.get("kind"), item.get("split")
            low, high = item.get("min"), item.get("target")
            ok = True
            if not isinstance(tid, str) or not SLUG.fullmatch(tid) or any(t.id == tid for t in targets):
                bad(f"{at}.id", "a unique id in lowercase letters, digits and dashes")
                ok = False
            if kind not in kinds:
                bad(f"{at}.kind", "one of the plan's kinds")
                ok = False
            if split not in SPLITS:
                bad(f"{at}.split", f"one of {', '.join(SPLITS)}")
                ok = False
            if not (isinstance(low, int) and not isinstance(low, bool) and low >= 1 and isinstance(high, int)
                    and not isinstance(high, bool) and high >= low):
                bad(at, "min and target are whole numbers, 1 ≤ min ≤ target: a target that needs no eligible case "
                        "gates nothing")
                ok = False
            if item.get("slice") is not None and not (item["slice"] in declared_slices
                                                      or str(item["slice"]).startswith("negative:")):
                bad(f"{at}.slice", "a slice the plan declares")
                ok = False
            if item.get("per") is not None and item["per"] not in FACETS:
                bad(f"{at}.per", f"one of {', '.join(FACETS)}")
                ok = False
            sources = item.get("sources") or []
            if not _str_list(sources) and sources != []:
                bad(f"{at}.sources", "a list of source ids")
                ok = False
            if ok:
                targets.append(Target(tid, kind, split, low, high, item.get("slice"), item.get("per"),
                                      tuple(sources)))
    splits = section("splits", required=True)
    shares = {name: splits.get(name) for name in SPLITS}
    if splits and not _todo(splits):
        if not all(_number(v) and 0 <= v <= 1 for v in shares.values()) or \
                abs(sum(v for v in shares.values() if _number(v)) - 1.0) > 1e-6:
            bad("splits", "dev, test and holdout are shares that sum to 1")
    seed = splits.get("seed", 7)
    if not isinstance(seed, int) or isinstance(seed, bool):
        bad("splits.seed", "a whole number")
        seed = 7
    labelling = section("labelling", required=True)
    labellers = labelling.get("labellers")
    if labelling and not _todo(labellers):
        if not labellers or not isinstance(labellers, list) or not all(
                isinstance(entry, Mapping) and isinstance(entry.get("id"), str) and LABELLER.fullmatch(entry["id"])
                and entry.get("role") in ROLES for entry in labellers):
            bad("labelling.labellers", "a list of {id: L1, role: expert or adjudicator}: ids, never names")
    agreement = labelling.get("agreement") if isinstance(labelling.get("agreement"), Mapping) else {}
    behavior = agreement.get("behavior") if isinstance(agreement.get("behavior"), Mapping) else {}
    evidence_bar = agreement.get("evidence") if isinstance(agreement.get("evidence"), Mapping) else {}
    double_share = share(labelling.get("double_share"), "labelling.double_share", 0.2, low_open=False)
    kappa_min = share(behavior.get("kappa_min"), "labelling.agreement.behavior.kappa_min", 0.70, low_open=True)
    jaccard_min = share(evidence_bar.get("jaccard_min"), "labelling.agreement.evidence.jaccard_min", 0.8,
                        low_open=True)
    evidence = section("evidence")
    evidence_tools = words(evidence.get("tools"), "evidence.tools", required=False)
    id_pattern = evidence.get("id_pattern")
    if id_pattern is not None and not _todo(id_pattern):
        try:
            re.compile(id_pattern)
        except (re.error, TypeError):
            bad("evidence.id_pattern", "a Python regular expression")
            id_pattern = None
    refresh = section("refresh")
    for key in ("max_age_days", "status_max_age_days"):
        value = refresh.get(key)
        if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value <= 0):
            bad(f"refresh.{key}", "a whole number of days")
    privacy = section("privacy")
    max_chars = privacy.get("max_verbatim_user_chars", 400)
    if not isinstance(max_chars, int) or isinstance(max_chars, bool) or max_chars < 0:
        bad("privacy.max_verbatim_user_chars", "a whole number of characters")
        max_chars = 400
    owners = data.get("owners")
    if not owners and not _todo(owners):
        missing("owners", "who owns the plan, the labels and the holdout, as roles")
    section("uses")
    if any(p.severity == "error" for p in problems):
        return None, problems
    plan = Plan(personas, jobs, domains, kinds, reported, tracked, stats, tuple(targets),
                {name: float(v) for name, v in shares.items()}, seed, as_of, as_of_mode, max_chars, evidence_tools,
                id_pattern, web_tools, drafting_tools,
                tuple(dict(entry) for entry in labellers), double_share, kappa_min, jaccard_min, tools, dict(data))
    for i, target in enumerate(plan.targets):
        needed = required_n(plan, target)
        if target.min < needed:
            how = ("a paired drop of {:g} points with {:g}% discordant pairs".format(
                       stats.paired_drop_pp, stats.discordance * 100) if target.kind == "conversation" else
                   "a ±{:g}-point interval at a {:g}% pass rate".format(stats.max_halfwidth_pp,
                                                                       stats.expected_pass * 100))
            problems.append(problem("PLN-target-below-n", f"{where} targets[{i}]",
                                    f"min {target.min} is below the {needed} eligible cases {how} needs"))
    return plan, problems


def required_n(plan: Plan, target: Target) -> int:
    """The eligible cases a target needs: a paired comparison for conversation cases (the same question at turn 1 and
    turn N), an interval on the pass rate for the rest."""
    stats = plan.stats
    if target.kind == "conversation":
        return n_mcnemar(stats.paired_drop_pp / 100, stats.discordance, stats.confidence)
    return n_halfwidth(stats.expected_pass, stats.max_halfwidth_pp / 100, stats.confidence)


# ---- a case draft -------------------------------------------------------------------------------------------------

def validate_case(draft: object, *, where: str, plan: Plan | None, pack: Pack,
                  lists: Mapping[str, list[str]]) -> list[Problem]:
    problems: list[Problem] = []
    if not isinstance(draft, Mapping):
        return [problem("SCH-yaml", where, "a case is a mapping of fields")]
    case_id = draft.get("case_id")
    at = f"{where} {case_id}" if isinstance(case_id, str) else where

    def add(rule: str, message: str) -> None:
        problems.append(problem(rule, at, message))

    for key in draft:
        if key in ENGINE_OWNED:
            add("SCH-engine-owned", f"{key}: the engine writes this field, not a draft")
        elif key not in DRAFT_KEYS:
            add("SCH-unknown-field", f"{key}: a case's fields are in references/cases.md")
    odd = next((path for path, text in _strings(draft) if not unicodedata.is_normalized("NFC", text)), None)
    if odd is not None:
        add("SCH-not-nfc", f"{odd}: write it in NFC (composed accents)")
    if case_id is None:
        add("SCH-missing-field", "case_id")
    elif not isinstance(case_id, str) or not SLUG.fullmatch(case_id):
        add("SCH-bad-value", "case_id: lowercase letters, digits and dashes")
    kind = draft.get("kind")
    if kind is None:
        add("SCH-missing-field", "kind")
    elif kind in RESERVED_KINDS:
        add("SCH-reserved-kind", f"kind: {kind} is reserved for a later version")
    elif kind not in KINDS:
        add("SCH-bad-value", f"kind: one of {', '.join(KINDS)}")
    elif plan is not None and kind not in plan.kinds:
        add("SCH-undeclared", f"kind: {kind} isn't among the plan's kinds")
    if kind not in KINDS:
        return problems + pack.case_problems(draft, at, plan)
    origin = draft.get("origin")
    if origin is None:
        add("SCH-missing-field", "origin")
    elif origin not in ORIGINS_BY_KIND[kind]:
        add("SCH-bad-value", f"origin: a {kind} draft's origin is one of {', '.join(ORIGINS_BY_KIND[kind])}")
    if origin in FROM_ORIGINS:
        source = draft.get("from")
        if source is None:
            add("SCH-missing-field", "from: the candidate it comes from (list and show name them)")
        elif not isinstance(source, str) or not CANDIDATE_ID.fullmatch(source):
            add("SCH-bad-value", "from: a candidate id such as q-0123456789ab")
    elif kind != "conversation" and not (isinstance(draft.get("question"), str) and draft["question"].strip()):
        add("SCH-missing-field", "question")
    needed_facets = {"qa": FACETS, "conversation": FACETS, "retrieval": ("domain",)}[kind]
    declared = {"persona": plan.personas, "domain": plan.domains, "job": plan.jobs} if plan else {}
    for facet in FACETS:
        value = draft.get(facet)
        if value is None:
            if facet in needed_facets:
                add("SCH-missing-field", facet)
        elif not isinstance(value, str):
            add("SCH-bad-value", f"{facet}: a name the plan declares")
        elif plan is not None and value not in declared[facet]:
            add("SCH-undeclared", f"{facet}: {value} isn't among the plan's {facet}s")
    slices = draft.get("slices", [])
    if not _str_list(slices) and slices != []:
        add("SCH-bad-value", "slices: a list of names")
    elif plan is not None:
        for name in slices:
            if not (name in plan.reported or name in plan.tracked or name in COMPUTED_SLICES
                    or name.startswith("negative:")):
                add("SCH-undeclared", f"slices: {name} isn't a slice the plan declares")
    if draft.get("as_of_mode") is not None and draft["as_of_mode"] not in ("now", "fixed"):
        add("SCH-bad-value", "as_of_mode: now or fixed")
    if kind == "conversation":
        given = draft.get("input")
        if not isinstance(given, Mapping) or given.get("mode") not in ("replay", "live") or \
                not isinstance(given.get("turns"), list) or not given["turns"]:
            add("SCH-bad-value", "input: a mode (replay or live) and a list of turns")
    expected = draft.get("expected")
    if expected is None:
        if kind != "conversation":
            add("SCH-missing-field", "expected")
    elif not isinstance(expected, Mapping):
        add("SCH-bad-value", "expected: a mapping of fields")
    else:
        _check_expected(expected, kind, add, plan, pack, lists)
    return problems + pack.case_problems(draft, at, plan)


def _check_expected(expected: Mapping, kind: str, add, plan: Plan | None, pack: Pack,
                    lists: Mapping[str, list[str]]) -> None:
    for key in expected:
        if key not in EXPECTED_KEYS:
            add("SCH-unknown-field", f"expected.{key}")
    behavior = expected.get("behavior")
    if behavior is None:
        if kind == "qa":
            add("SCH-missing-field", "expected.behavior")
    elif behavior not in BEHAVIORS:
        add("SCH-bad-value", f"expected.behavior: one of {', '.join(BEHAVIORS)}")
    if expected.get("premise") is not None and expected["premise"] not in PREMISES:
        add("SCH-bad-value", f"expected.premise: one of {', '.join(PREMISES)}")
    evidence = expected.get("evidence") or {}
    if not isinstance(evidence, Mapping):
        add("SCH-bad-value", "expected.evidence: required, acceptable and forbidden lists")
    else:
        for key in evidence:
            if key not in EVIDENCE_ROLES:
                add("SCH-unknown-field", f"expected.evidence.{key}")
        for role in EVIDENCE_ROLES:
            items = evidence.get(role) or []
            if not isinstance(items, list):
                add("SCH-bad-value", f"expected.evidence.{role}: a list of references")
                continue
            for i, ref in enumerate(items):
                try:
                    pack.parse_ref(ref)
                except RefError as err:
                    add(err.rule, f"expected.evidence.{role}[{i}]: {err}")
    # The rules below count the references written, read or not: one that can't be read is reported by its own rule.
    written = {role: (evidence.get(role) or []) if isinstance(evidence, Mapping) and
               isinstance(evidence.get(role) or [], list) else [] for role in EVIDENCE_ROLES}
    if kind == "qa" and behavior in ("answer", "partial") and not written["required"]:
        add("SCH-behavior-evidence", f"expected.evidence.required: an {behavior} needs the evidence it rests on")
    if behavior in CLAIMLESS and (written["required"] or written["acceptable"]):
        add("SCH-behavior-evidence", f"expected.evidence: a case expected to {behavior} rests on no evidence "
                                     "(forbidden evidence may stay)")
    if kind == "retrieval" and not written["required"]:
        add("SCH-missing-field", "expected.evidence.required: the evidence a search must find")
    rubric = expected.get("rubric") or []
    seen: set[str] = set()
    if not isinstance(rubric, list):
        add("SCH-bad-value", "expected.rubric: a list of items")
        rubric = []
    for i, item in enumerate(rubric):
        if not isinstance(item, Mapping) or not isinstance(item.get("id"), str) or \
                not (isinstance(item.get("text"), str) and item["text"].strip()) or item.get("weight") not in WEIGHTS \
                or not isinstance(item.get("veto", False), bool) or set(item) - {"id", "text", "weight", "veto", "tags"}:
            add("SCH-bad-value", f"expected.rubric[{i}]: id, text, weight ({', '.join(WEIGHTS)}), veto, tags")
            continue
        if item["id"] in seen:
            add("SCH-duplicate-id", f"expected.rubric[{i}]: {item['id']} is used twice")
        seen.add(item["id"])
    checks = expected.get("checks") or []
    if not isinstance(checks, list):
        add("SCH-bad-value", "expected.checks: a list of typed checks")
        checks = []
    for i, item in enumerate(checks):
        _check_check(item, f"expected.checks[{i}]", seen, add, plan, pack, lists)


def _check_check(item: object, path: str, seen: set[str], add, plan: Plan | None, pack: Pack,
                 lists: Mapping[str, list[str]]) -> None:
    if not isinstance(item, Mapping) or not isinstance(item.get("id"), str):
        add("SCH-check", f"{path}: a check has an id and a type")
        return
    kind = item.get("type")
    fields = CHECK_FIELDS.get(kind) if isinstance(kind, str) else None
    if fields is None or (kind.startswith("vn.") and pack.id != "vn-legal"):
        add("SCH-check", f"{path}: type is one of {', '.join(t for t in CHECK_FIELDS if pack.id == 'vn-legal' or not t.startswith('vn.'))}")
        return
    if item["id"] in seen:
        add("SCH-duplicate-id", f"{path}: {item['id']} is used twice")
    seen.add(item["id"])
    unknown = set(item) - set(fields) - {"id", "type", "veto"}
    absent = [name for name, required in fields.items() if required and item.get(name) is None]
    if unknown or absent:
        add("SCH-check", f"{path}: a {kind} check has {', '.join(fields) or 'no other fields'}")
        return
    if kind == "must_not_contain" and item.get("any_of") is None and item.get("list") is None:
        add("SCH-check", f"{path}: a must_not_contain check has any_of or list")
    if item.get("fold") is not None and item["fold"] not in FOLDS:
        add("SCH-check", f"{path}: fold is one of {', '.join(FOLDS)}")
    if item.get("at") is not None and item["at"] not in ATS:
        add("SCH-check", f"{path}: at is one of {', '.join(ATS)}")
    if not isinstance(item.get("veto", False), bool):
        add("SCH-check", f"{path}: veto is true or false")
    if item.get("list") is not None and item["list"] not in lists:
        add("SCH-undeclared", f"{path}: no list {item['list']} in inputs/lists.yaml")
    if kind in ("tool_called", "tool_not_called") and plan is not None and plan.all_tools and \
            item["name"] not in plan.all_tools:
        add("SCH-undeclared", f"{path}: {item['name']} isn't among the plan's tools")
