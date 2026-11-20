"""The cited catalog of NVIDIA's application stack (stacks.yaml) a trace review weighs for every recommendation: what
each product is, the problems a trace can show that it fits, and what it doesn't fit. The problems a fit can name are the
file's own (`problems`, each with the label that `stacks` shows beside it and a search reads). An entry says no more
than its sources, its maturity is NVIDIA's own label or `unlabeled`, and a claim the research could not confirm stays
out. load_catalog validates the file and refuses it naming the entry and the field at fault. snapshot is the JSON form a
digest keeps, so a review stays with the catalog version it was made with."""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import NoReturn
from urllib.parse import unquote, urlsplit

import yaml

STACKS_YAML = Path(__file__).with_name("stacks.yaml")
MATURITIES = ("ga", "beta", "early-access", "preview", "deprecated", "unlabeled")   # NVIDIA's label; unlabeled if none
OWNERS = ("application", "data-model")          # data-model: model and data work, a handoff to the account's owners
# A source is one of NVIDIA's own public pages: nvidia.com and its subdomains, these GitHub organizations, and
# huggingface.co/nvidia. A `doc` is on check's documentation sites, and on these GitHub organizations besides.
SOURCE_ORGS = ("NVIDIA", "NVIDIA-NeMo", "ai-dynamo", "NVIDIA-AI-Blueprints", "rapidsai")
DOC_ORGS = ("NVIDIA-AI-Blueprints",)
ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
TOP_FIELDS = ("version", "reviewed", "problems", "stacks", "retired")
STACK_FIELDS = ("id", "name", "component_of", "what", "maturity", "owner", "doc", "fits", "not_for", "sources")
FIT_FIELDS = ("problem", "signal", "how")
SOURCE_FIELDS = ("title", "url", "publisher", "date")
RETIRED_FIELDS = ("id", "name", "replaced_by", "note")


@dataclass(frozen=True)
class Source:
    title: str
    url: str
    publisher: str
    date: str              # the page's own date where the research recorded one, else the day it was read


@dataclass(frozen=True)
class Fit:
    problem: str           # one of the catalog's problems, which has a label
    signal: str            # what in a trace points to it: our heuristic over the digest, not NVIDIA's words
    how: str               # what the product does for that problem, as its sources say


@dataclass(frozen=True)
class Stack:
    id: str
    name: str
    component_of: str | None                      # the entry this one is a part of, if any
    what: str
    maturity: str                                 # NVIDIA's own label, or unlabeled
    owner: str                                    # application | data-model
    doc: str                                      # its main documentation page: one of its sources
    fits: tuple[Fit, ...]
    not_for: tuple[str, ...]
    sources: tuple[Source, ...]


@dataclass(frozen=True)
class Retired:
    id: str
    name: str
    replaced_by: tuple[str, ...]                  # ids of entries; empty where NVIDIA names no replacement
    note: str                                     # what NVIDIA's pages say of it


@dataclass(frozen=True)
class Catalog:
    version: str
    reviewed: str                                 # the day its sources were last checked
    problems: Mapping[str, str]                   # the problems a fit can name, by id, in the file's order, each with its label
    entries: tuple[Stack, ...]
    retired: tuple[Retired, ...]


def load_catalog(path: Path | None = None) -> Catalog:
    """The catalog at `path` (the package's stacks.yaml by default), validated: a ValueError names the entry and the
    field it refuses."""
    path = Path(path) if path is not None else STACKS_YAML
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path.name}: not valid YAML: {exc}") from None
    try:
        return _catalog(data)
    except ValueError as exc:
        raise ValueError(f"{path.name}: {exc}") from None


def snapshot(catalog: Catalog) -> dict:
    """The catalog as plain JSON data a digest keeps: {version, reviewed, entries, retired}. An entry is its id, name,
    maturity, owner, documentation link and that page's title; a retired product is its id, name and replacements."""
    entries = [{"id": entry.id, "name": entry.name, "maturity": entry.maturity, "owner": entry.owner, "doc": entry.doc,
                "doc_title": next(source.title for source in entry.sources if source.url == entry.doc)}
               for entry in catalog.entries]
    retired = [{"id": item.id, "name": item.name, "replaced_by": list(item.replaced_by)} for item in catalog.retired]
    return {"version": catalog.version, "reviewed": catalog.reviewed, "entries": entries, "retired": retired}


def nvidia_url(url: object) -> bool:
    """An https link to one of NVIDIA's own public pages: nvidia.com or a subdomain, one of NVIDIA's organizations on
    GitHub, or huggingface.co/nvidia."""
    parts = _clean(url)
    if parts is None:
        return False
    host = (parts.hostname or "").lower()
    if host == "nvidia.com" or host.endswith(".nvidia.com"):
        return True
    return (host == "github.com" and _org(parts) in {org.lower() for org in SOURCE_ORGS}) or (
        host == "huggingface.co" and _org(parts) == "nvidia")


def doc_site(url: object) -> bool:
    """An https link on check's documentation sites, or on github.com/NVIDIA-AI-Blueprints besides."""
    from .check import doc_url    # imported here: check is to read the catalog's snapshot, so it imports us
    if doc_url(url):
        return True
    parts = _clean(url)
    return parts is not None and (parts.hostname or "").lower() == "github.com" and _org(parts) in {
        org.lower() for org in DOC_ORGS}


def _clean(url: object):
    """The parts of an https link a browser reads as written, or None: lower-case https and no whitespace, no user or
    password or odd port, and no backslash or . or .. segment (github.com/NVIDIA/../other-org is another organization's
    page). check.doc_url holds a documentation link to the same."""
    if not isinstance(url, str) or not url.startswith("https://") or re.search(r"\s", url):
        return None
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return None
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password or port not in (None, 443):
        return None
    if "\\" in parts.path or any(unquote(segment) in (".", "..") for segment in parts.path.split("/")):
        return None
    return parts


def _org(parts) -> str:
    return parts.path.split("/")[1].lower() if parts.path.startswith("/") else ""


def _catalog(data: object) -> Catalog:
    if not isinstance(data, dict):
        raise ValueError("expected a mapping with version, reviewed, problems, stacks and retired")
    unknown = [key for key in data if key not in TOP_FIELDS]
    if unknown:
        raise ValueError(f"{unknown[0]}: unknown field")
    version = _day(data.get("version"), "version", "the catalog's date")
    reviewed = _day(data.get("reviewed"), "reviewed", "the day its sources were last checked")
    if reviewed < version:
        raise ValueError(f"reviewed: {reviewed} is before the version {version}; a catalog is reviewed on or after "
                         "the day it is dated")
    problems = _problems(data.get("problems"))
    items = data.get("stacks")
    if not isinstance(items, list) or not items:
        raise ValueError("stacks: a list of entries")
    entries: list[Stack] = []
    for index, item in enumerate(items):
        entry = _stack(item, f"stacks[{index}]", problems)
        if any(entry.id == other.id for other in entries):
            raise ValueError(f"{entry.id} id: given to two entries")
        entries.append(entry)
    ids = {entry.id for entry in entries}
    for entry in entries:
        if entry.component_of is not None and entry.component_of not in ids:
            raise ValueError(f"{entry.id} component_of: {entry.component_of} isn't an entry in the catalog")
    gone = data.get("retired", [])
    if not isinstance(gone, list):
        raise ValueError("retired: a list of the products NVIDIA has retired or renamed")
    retired: list[Retired] = []
    for index, item in enumerate(gone):
        product = _retired(item, f"retired[{index}]", ids)
        if product.id in ids:
            raise ValueError(f"{product.id} id: also an entry's id; a product is an entry, or retired")
        if any(product.id == other.id for other in retired):
            raise ValueError(f"{product.id} id: given to two retired products")
        retired.append(product)
    return Catalog(version, reviewed, problems, tuple(entries), tuple(retired))


def _stack(item: object, at: str, problems: Mapping[str, str]) -> Stack:
    if not isinstance(item, dict):
        raise ValueError(f"{at}: an entry is a mapping")
    entry_id = item.get("id")
    name = entry_id if isinstance(entry_id, str) and entry_id.strip() else at

    def refuse(field: str, message: str) -> NoReturn:
        raise ValueError(f"{name} {field}: {message}")

    unknown = [key for key in item if key not in STACK_FIELDS]
    if unknown:
        refuse(str(unknown[0]), "unknown field")
    if not isinstance(entry_id, str) or not ID.fullmatch(entry_id):
        refuse("id", "kebab-case: lower-case words joined by hyphens, like nim-llm")
    texts = {field: _text(item.get(field), name, field) for field in ("name", "what")}
    maturity = item.get("maturity")
    if maturity not in MATURITIES:
        refuse("maturity", f"NVIDIA's own label, one of: {', '.join(MATURITIES)}")
    owner = item.get("owner")
    if owner not in OWNERS:
        refuse("owner", f"one of: {', '.join(OWNERS)}")
    component_of = item.get("component_of")
    if component_of is not None and (not isinstance(component_of, str) or not ID.fullmatch(component_of)):
        refuse("component_of", "the id of the entry this is a part of")
    if component_of == entry_id:
        refuse("component_of", "an entry can't be a component of itself")
    fits = _fits(item.get("fits"), name, problems)
    not_for = _lines(item.get("not_for"), name, "not_for", "what it doesn't fit: an entry that fits everything is "
                                                          "an advertisement")
    sources = _sources(item.get("sources"), name)
    doc = _text(item.get("doc"), name, "doc")
    if doc not in {source.url for source in sources}:
        refuse("doc", "one of its sources' URLs: its main documentation page")
    if not doc_site(doc):
        refuse("doc", f"{doc} isn't on NVIDIA's documentation sites")
    return Stack(id=entry_id, component_of=component_of, maturity=maturity, owner=owner, doc=doc, fits=fits,
                 not_for=not_for, sources=sources, **texts)


def _retired(item: object, at: str, ids: set[str]) -> Retired:
    if not isinstance(item, dict):
        raise ValueError(f"{at}: a retired product is a mapping")
    retired_id = item.get("id")
    name = retired_id if isinstance(retired_id, str) and retired_id.strip() else at

    def refuse(field: str, message: str) -> NoReturn:
        raise ValueError(f"{name} {field}: {message}")

    unknown = [key for key in item if key not in RETIRED_FIELDS]
    if unknown:
        refuse(str(unknown[0]), "unknown field")
    if not isinstance(retired_id, str) or not ID.fullmatch(retired_id):
        refuse("id", "kebab-case: lower-case words joined by hyphens, like nemo-agent-toolkit")
    texts = {field: _text(item.get(field), name, field) for field in ("name", "note")}
    replaced_by = item.get("replaced_by")
    if not isinstance(replaced_by, list):
        refuse("replaced_by", "what to use instead: a list of entries' ids, [] where NVIDIA names no replacement")
    for replacement in replaced_by:
        if not isinstance(replacement, str) or replacement not in ids:
            refuse("replaced_by", f"{replacement!r} isn't an entry in the catalog")
        if replaced_by.count(replacement) > 1:
            refuse("replaced_by", f"{replacement} is named twice")
    return Retired(id=retired_id, replaced_by=tuple(replaced_by), **texts)


def _day(value: object, field: str, what: str) -> str:
    if not _iso(value):
        raise ValueError(f"{field}: {what}, YYYY-MM-DD in quotes")
    return value


def _iso(value: object) -> bool:
    """A real calendar day as YYYY-MM-DD text. A YAML date, which an unquoted 2026-11-02 reads as, is not text."""
    if not isinstance(value, str) or not DATE.fullmatch(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _text(value: object, name: str, field: str) -> str:
    if isinstance(value, date):
        raise ValueError(f"{name} {field}: put the date in quotes, or YAML reads it as a date")
    if isinstance(value, dict):
        raise ValueError(f"{name} {field}: text was expected, found a mapping: YAML reads 'some words: more words' as "
                         "a key and a value; put the text in quotes")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} {field}: text is needed")
    return value


def _lines(value: object, name: str, field: str, need: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} {field}: {need}")
    return tuple(_text(line, name, f"{field}[{index}]") for index, line in enumerate(value))


def _fields(item: object, fields: tuple[str, ...], name: str, at: str) -> dict[str, str]:
    if not isinstance(item, dict):
        raise ValueError(f"{name} {at}: a mapping of {', '.join(fields)}")
    unknown = [key for key in item if key not in fields]
    if unknown:
        raise ValueError(f"{name} {at}.{unknown[0]}: unknown field")
    return {field: _text(item.get(field), name, f"{at}.{field}") for field in fields}


def _problems(value: object) -> Mapping[str, str]:
    """The catalog's `problems`: each problem id a fit can name, with the label `stacks` shows beside it, in the file's
    order. Read-only, as the catalog is."""
    if not isinstance(value, dict) or not value:
        raise ValueError("problems: a mapping from each problem id a fit can name to its label, such as "
                         "tool-calling: Tool-calling reliability")
    for key in value:
        if not isinstance(key, str) or not ID.fullmatch(key):
            raise ValueError(f"problems: {key!r} isn't a problem id: kebab-case, like tool-calling")
    return MappingProxyType({key: _text(label, "problems", key) for key, label in value.items()})


def _fits(value: object, name: str, problems: Mapping[str, str]) -> tuple[Fit, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} fits: an entry needs at least one fit, a problem a trace shows that it answers")
    fits = []
    for index, item in enumerate(value):
        at = f"fits[{index}]"
        fit = Fit(**_fields(item, FIT_FIELDS, name, at))
        if fit.problem not in problems:
            raise ValueError(f"{name} {at}.problem: one of: {', '.join(problems)}")
        fits.append(fit)
    return tuple(fits)


def _sources(value: object, name: str) -> tuple[Source, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} sources: an entry needs at least one source")
    sources = []
    for index, item in enumerate(value):
        at = f"sources[{index}]"
        source = Source(**_fields(item, SOURCE_FIELDS, name, at))
        if not nvidia_url(source.url):
            raise ValueError(f"{name} {at}.url: {source.url} isn't one of NVIDIA's public pages (an https link on "
                             "nvidia.com or a subdomain, one of NVIDIA's GitHub organizations, or "
                             "huggingface.co/nvidia)")
        if not _iso(source.date):
            raise ValueError(f"{name} {at}.date: the page's date, or the day the research saw it, YYYY-MM-DD in "
                             "quotes")
        sources.append(source)
    return tuple(sources)
