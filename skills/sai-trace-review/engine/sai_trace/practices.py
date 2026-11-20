"""The best-practice rulebook (practices.yaml) a trace review holds an agent's harness up to. Each rule says no more
than its sources' quotes, and each source says how the research read its page; the engine measures the mechanical
rules, the review run judges the rest. load_rulebook validates the file and refuses it naming the rule and the field
at fault. snapshot is the JSON form a digest keeps, so a review stays with the rulebook version it was made with:
snapshot_urls are the pages a review may link to, and merged_status the one status each rule ends with."""
from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import NoReturn
from urllib.parse import urlsplit

import yaml

PRACTICES_YAML = Path(__file__).with_name("practices.yaml")
SURFACES = {"TD": "Tool definitions", "TR": "Tool results", "SK": "Skills", "SP": "System prompt", "CX": "Context",
            "MC": "Model configuration", "SF": "Safety"}
KINDS = ("mechanical", "judgment", "both")
STATUSES = ("gap", "met", "not-seen")
READ_AS = ("page", "summary")       # raw page text, or a summarizing fetch to re-read before quoting
SCOPES = ("all", "Claude API", "OpenAI API", "MCP", "Agent Skills")
REVIEWER_SET = "reviewer-set"
NOT_VISIBLE = "not visible in traces"
MAX_QUOTE_WORDS = 25
RULE_ID = re.compile(r"([A-Z]{2})-\d{2}")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
THRESHOLD_NAME = re.compile(r"[a-z]+(?:_[a-z]+)*")
TOP_FIELDS = ("version", "publications", "rules")      # publications: each page once, for the sources to merge in
RULE_FIELDS = ("id", "surface", "title", "practice", "why", "scope", "observe", "kind", "test", "criterion",
               "threshold", "threshold_source", "sources", "nvidia")
CHECK_FIELDS = ("test", "criterion", "threshold", "threshold_source")
SOURCE_FIELDS = ("title", "publisher", "url", "date", "retrieved", "quote", "read")
POINTER_FIELDS = ("title", "url", "why")


@dataclass(frozen=True)
class Source:
    title: str
    publisher: str
    url: str
    date: str              # a publication date, a spec version, or "living doc"
    retrieved: str         # the day the research read it
    quote: str             # as the research recorded it: one passage, 25 words or fewer
    read: str              # page: read as raw page text; summary: through a summarizing fetch, to re-read first


@dataclass(frozen=True)
class Rule:
    id: str
    surface: str
    title: str
    practice: str
    why: str
    scope: str
    observe: str                                  # where a trace shows it, or "not visible in traces"
    kind: str                                     # mechanical | judgment | both
    test: str | None                              # the engine check, for mechanical and both
    criterion: str | None                         # what that check calls a gap
    threshold: dict[str, int | float] | None      # the criterion's numbers, by name
    threshold_source: str | None                  # the publisher who gives them, or "reviewer-set"
    sources: tuple[Source, ...]
    nvidia: tuple[dict, ...]                      # {title, url, why} on NVIDIA's documentation sites


@dataclass(frozen=True)
class Rulebook:
    version: str
    rules: tuple[Rule, ...]


def load_rulebook(path: Path | None = None) -> Rulebook:
    """The rulebook at `path` (the package's practices.yaml by default), validated: a ValueError names the rule and the
    field it refuses."""
    path = Path(path) if path is not None else PRACTICES_YAML
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path.name}: not valid YAML: {exc}") from None
    try:
        return _rulebook(data)
    except ValueError as exc:
        raise ValueError(f"{path.name}: {exc}") from None


def rule_urls(rulebook: Rulebook) -> frozenset[str]:
    """Every source URL in the rulebook: the public pages a review may link to besides NVIDIA's documentation."""
    return frozenset(source.url for rule in rulebook.rules for source in rule.sources)


def snapshot(rulebook: Rulebook) -> dict:
    """The rulebook as plain JSON data, {version, rules}, for a digest to keep."""
    rules = []
    for rule in rulebook.rules:
        plain = dataclasses.asdict(rule)
        plain["sources"] = [dict(source) for source in plain["sources"]]
        plain["nvidia"] = [dict(pointer) for pointer in plain["nvidia"]]
        rules.append(plain)
    return {"version": rulebook.version, "rules": rules}


def snapshot_urls(kept: object) -> frozenset[str]:
    """Every source URL in a rulebook as a digest keeps it (snapshot's form): the public pages a review made with that
    version may link to besides NVIDIA's documentation (ruling P1). Empty for a digest made before the snapshot."""
    rules = kept.get("rules") if isinstance(kept, dict) else None
    urls = set()
    for rule in rules if isinstance(rules, list) else []:
        sources = rule.get("sources") if isinstance(rule, dict) else None
        for source in sources if isinstance(sources, list) else []:
            if isinstance(source, dict) and isinstance(source.get("url"), str):
                urls.add(source["url"])
    return frozenset(urls)


def merged_status(kind: str, engine: str | None, judged: str | None) -> str:
    """A rule's one status in a review, the only one the report and the summary give it: from the engine's measure
    (`engine`, the aggregate status of a mechanical or both rule) and the run's judgment (`judged`, its status in the
    analysis's practices block). A mechanical rule takes the engine's status, and a judgment rule the run's. A both rule
    is a gap when either says gap, met when either says met, and not seen otherwise. With no status, a rule is not
    seen. A kind or a status the rulebook doesn't know raises a ValueError."""
    if kind not in KINDS:
        raise ValueError(f"{kind!r} isn't a rule's kind ({', '.join(KINDS)})")
    for status in (engine, judged):
        if status is not None and status not in STATUSES:
            raise ValueError(f"{status!r} isn't a status ({', '.join(STATUSES)})")
    if kind == "mechanical":
        return engine or "not-seen"
    if kind == "judgment":
        return judged or "not-seen"
    said = {engine, judged}
    return "gap" if "gap" in said else "met" if "met" in said else "not-seen"


def _rulebook(data: object) -> Rulebook:
    if not isinstance(data, dict):
        raise ValueError("expected a mapping with version and rules")
    unknown = [key for key in data if key not in TOP_FIELDS]
    if unknown:
        raise ValueError(f"{unknown[0]}: unknown field")
    version = data.get("version")
    if not isinstance(version, str) or not DATE.fullmatch(version):
        raise ValueError("version: the rulebook's date, YYYY-MM-DD in quotes")
    if not isinstance(data.get("publications", {}), dict):
        raise ValueError("publications: a mapping of pages, for the sources to merge in")
    items = data.get("rules")
    if not isinstance(items, list) or not items:
        raise ValueError("rules: a list of rules")
    rules: list[Rule] = []
    for index, item in enumerate(items):
        rule = _rule(item, f"rules[{index}]")
        if any(rule.id == other.id for other in rules):
            raise ValueError(f"{rule.id} id: given to two rules")
        if rule.test and any(rule.test == other.test for other in rules):
            raise ValueError(f"{rule.id} test: {rule.test} is another rule's check")
        rules.append(rule)
    return Rulebook(version, tuple(rules))


def _rule(item: object, at: str) -> Rule:
    if not isinstance(item, dict):
        raise ValueError(f"{at}: a rule is a mapping")
    rule_id = item.get("id")
    name = rule_id if isinstance(rule_id, str) and rule_id.strip() else at

    def refuse(field: str, message: str) -> NoReturn:
        raise ValueError(f"{name} {field}: {message}")

    unknown = [key for key in item if key not in RULE_FIELDS]
    if unknown:
        refuse(str(unknown[0]), "unknown field")
    matched = RULE_ID.fullmatch(rule_id) if isinstance(rule_id, str) else None
    if not matched or matched.group(1) not in SURFACES:
        refuse("id", f"a surface ({', '.join(SURFACES)}), a hyphen and two digits, like TD-01")
    surface = item.get("surface")
    if surface != matched.group(1):
        refuse("surface", f"{matched.group(1)}, as the id says")
    texts = {field: _text(item.get(field), name, field) for field in ("title", "practice", "why", "observe")}
    if item.get("scope") not in SCOPES:
        refuse("scope", f"one of: {', '.join(SCOPES)}")
    kind = item.get("kind")
    if kind not in KINDS:
        refuse("kind", f"one of: {', '.join(KINDS)}")
    sources = _sources(item.get("sources"), name)
    test = criterion = threshold = threshold_source = None
    if kind == "judgment":
        for field in CHECK_FIELDS:
            if item.get(field) is not None:
                refuse(field, "a judgment rule has no engine check")
    else:
        test = item.get("test")
        if not isinstance(test, str) or not re.fullmatch(rf"{surface.lower()}(?:_[a-z0-9]+)+", test):
            refuse("test", f"the engine check's name: {surface.lower()}_ and a short snake_case name")
        criterion = _text(item.get("criterion"), name, "criterion")
        if texts["observe"].strip() == NOT_VISIBLE:
            refuse("observe", "an engine check needs evidence the traces hold; make it a judgment rule")
        threshold = _threshold(item.get("threshold"), name)
        threshold_source = item.get("threshold_source")
        publishers = sorted({source.publisher for source in sources})
        if threshold is None and threshold_source is not None:
            refuse("threshold_source", "there is no threshold to credit")
        if threshold is not None and threshold_source != REVIEWER_SET and threshold_source not in publishers:
            refuse("threshold_source", f"{REVIEWER_SET}, or the publisher of a source that gives the number "
                                       f"({', '.join(publishers)})")
    return Rule(id=rule_id, surface=surface, scope=item["scope"], kind=kind, test=test, criterion=criterion,
                threshold=threshold, threshold_source=threshold_source, sources=sources,
                nvidia=_pointers(item.get("nvidia"), name), **texts)


def _text(value: object, name: str, field: str) -> str:
    if isinstance(value, date):
        raise ValueError(f"{name} {field}: put the date in quotes, or YAML reads it as a date")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} {field}: text is needed")
    return value


def _https(url: str) -> bool:
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.scheme == "https" and bool(parts.hostname) and not re.search(r"\s", url)


def _fields(item: object, fields: tuple[str, ...], name: str, at: str) -> dict[str, str]:
    if not isinstance(item, dict):
        raise ValueError(f"{name} {at}: a mapping of {', '.join(fields)}")
    unknown = [key for key in item if key not in fields]
    if unknown:
        raise ValueError(f"{name} {at}.{unknown[0]}: unknown field")
    return {field: _text(item.get(field), name, f"{at}.{field}") for field in fields}


def _sources(value: object, name: str) -> tuple[Source, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} sources: a rule needs at least one source")
    sources = []
    for index, item in enumerate(value):
        at = f"sources[{index}]"
        source = Source(**_fields(item, SOURCE_FIELDS, name, at))
        if not _https(source.url):
            raise ValueError(f"{name} {at}.url: an https link")
        if not DATE.fullmatch(source.retrieved):
            raise ValueError(f"{name} {at}.retrieved: the day the research read it, YYYY-MM-DD in quotes")
        if source.read not in READ_AS:
            raise ValueError(f"{name} {at}.read: page (read as raw page text) or summary (through a summarizing "
                             "fetch, to re-read on the page before quoting)")
        words = len(source.quote.split())
        if words > MAX_QUOTE_WORDS:
            raise ValueError(f"{name} {at}.quote: {words} words; a quote is {MAX_QUOTE_WORDS} words or fewer")
        sources.append(source)
    return tuple(sources)


def _threshold(value: object, name: str) -> dict[str, int | float] | None:
    if value is None:
        return None
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{name} threshold: the criterion's numbers by name, like {{tokens: 25000}}")
    for key, number in value.items():
        if not isinstance(key, str) or not THRESHOLD_NAME.fullmatch(key):
            raise ValueError(f"{name} threshold: {key!r} isn't a snake_case name")
        if isinstance(number, bool) or not isinstance(number, int | float) or number <= 0:
            raise ValueError(f"{name} threshold: {key} must be a positive number")
    return dict(value)


def _pointers(value: object, name: str) -> tuple[dict, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"{name} nvidia: a list of {{title, url, why}} pointers")
    from .check import doc_url    # imported here: check is to accept the rulebook's source links, so it imports us
    pointers = []
    for index, item in enumerate(value):
        at = f"nvidia[{index}]"
        pointer = _fields(item, POINTER_FIELDS, name, at)
        if not doc_url(pointer["url"]):
            raise ValueError(f"{name} {at}.url: {pointer['url']} isn't on NVIDIA's documentation sites")
        pointers.append(pointer)
    return tuple(pointers)
