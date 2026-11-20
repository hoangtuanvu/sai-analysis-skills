"""Check an analysis (analysis.yaml) against its digest: every piece of evidence resolves, measured numbers in prose are
placeholders the report fills from the digest, NVIDIA pointers are links to NVIDIA's documentation (a `ref` only where a
resolver is given, which finds it at the report's level), every link goes to NVIDIA's documentation or to a source of
the rulebook the digest keeps, the run's judgment of that rulebook (its practices block) holds to it, each
recommendation's NVIDIA stack fit holds to the catalog the digest keeps, each suggested revision holds to the traces it
revises (revisions.py), and no personal data or secret is written down."""
from __future__ import annotations

import bisect
import html
import json
from datetime import date
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

import yaml

from .anatomy import KINDS, SOURCES, labels_of
from .calls import PARTS
from .flags import overhead_call
from .practice_checks import unseen_scope
from .practices import NOT_VISIBLE, STATUSES, snapshot_urls
from .privacy import LONE_SURROGATE, find
from .show import trail, walk

LEVELS = ("public", "nda", "internal")
RANK = {level: i for i, level in enumerate(LEVELS)}
AUDIENCES = ("customer", "internal")
SUGGESTION_KINDS = ("action", "workload-note")
SUGGESTION_ID = re.compile(r"S[1-9]\d*")
MAX_SUGGESTIONS = 20
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
DIMENSIONS = ("latency", "context", "tools", "reliability", "fidelity", "memory", "observability", "privacy",
              "settings")
SEVERITIES = ("high", "medium", "low")
CONFIDENCES = ("confirmed", "likely", "hypothesis")
PRIORITIES = ("now", "next", "later")
EFFORTS = ("S", "M", "L")
FORMATS = ("s", "ms", "int", "k", "pct", "bytes")
REQUIRED = ("title", "level", "summary", "harness", "findings", "recommendations")
MIN_PREFIX = 6
PLACEHOLDER = re.compile(r"\{\{\s*([^{}|]+?)\s*(?:\|\s*([^{}]*?)\s*)?\}\}")
UNIT_NUMBER = re.compile(r"(?<![\w.§])(\d[\d,.]*\d|\d)\s?(ms|seconds?|s|tokens?|tok|%|KB|MB|GB|chars|characters)"
                         r"(?![A-Za-z0-9])")
ESTIMATE = re.compile(r"(?:~|≈|\babout)$", re.IGNORECASE)
ESTIMATE_RANGE = re.compile(r"(?:~|≈|\babout)\s*[\d.,]+\s*(?:–|-|to)\s*$", re.IGNORECASE)   # "~1.2–2.1 s": one mark
GOAL = re.compile(r"\b(?:goal|target)s?\b", re.IGNORECASE)
SENTENCE = re.compile(r"(?<=[.!?;])\s+|\n+")
INDEXED = re.compile(r"^(?:findings|recommendations|practices|revisions)\[\d+\]")
# A revision's current and suggested: text as it stands (a trace's, or a rewrite of it), never filled. Personal data
# and people are looked for in them as in any field, revisions.py holds their links, and prose's rules (placeholders,
# measured numbers) don't apply.
VERBATIM = re.compile(r"revisions\[\d+\]\.(?:current|suggested)")
TEXT_LISTS = ("summary", "questions")                  # and harness.unknowns, recommendations[].steps
TEXT_FIELDS = {"title", "detail", "expected", "narrative", "note", "label", "name", "why"}
NOT_TEXT = ("expected text, found a mapping: YAML reads 'some words: more words' as a key and a value; "
            "put the text in quotes")
NOT_PROSE = {"id", "ref", "observation", "flag", "metric", "trace", "dimension", "severity", "confidence",
             "priority", "effort", "level", "audience", "finding", "addresses", "layer", "kind", "hide",
             "workload", "due", "owner", "status", "practices", "field", "path", "tool"}
# A markdown link as the report renders one (report.inline). check reads more than this grammar (addresses).
LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
# How markdown (summary.md, wherever it is rendered) decodes text, once and left to right as CommonMark does: a
# backslash escapes ASCII punctuation, and a character reference decodes only with its semicolon ("&region" stays as
# written).
DECODED = re.compile(r"\\([!-/:-@\[-`{-~])|(&(?:#[0-9]{1,7}|#[xX][0-9a-fA-F]{1,6}|[A-Za-z][A-Za-z0-9]{1,31});)")
# Where an address stands, held to what renders live (rulings P25 and P27). Each is read over the whole text at every
# place it starts, so that no reading hides another, and in time linear in the text:
# - a link's or an image's destination after "](": spaces and tabs and at most one line end, then <…> on one line, or a
#   run up to an ASCII space or control, or a ")"; a Unicode space stays inside, as CommonMark has it;
# - a reference definition's: a [label] (escapes allowed, across lines but not a blank one) at a line's start once
#   quote and list markers and indentation are set aside, then ":", and a destination on that line or the next;
# - an autolink: <scheme:…>, its body anything but ASCII controls, space, < and >; or <local@domain>, an email;
# - a web address in text: https?: after anything but an ASCII letter (GFM links no scheme glued to one: aiohttp:3.9),
#   or www. after anything but an ASCII letter or digit, and not as the host of an https?:// read right before it, up
#   to an ASCII space or the next "](", less the punctuation a renderer leaves at its end (remark reads HTTPS://…
#   past a Unicode space);
# - an email in text, as either of GFM's two readers links one (_emails): a local part, "@", and a domain that holds a
#   "." and ends in a letter in any of three readings: mdast's regex (the whole run of labels, which may start with _
#   or -), micromark's tokenizer (a "." goes on only before a letter or a digit), or the run cut at an emphasis closer
#   (_). mypkg@1.2.3-beta.4 is no email in any of them;
# - an HTML attribute that holds a destination (ATTRIBUTE: a link's, an image's or its source set's, a form's or a
#   button's action, a video's poster, an object's data, a background, a quote's cite), its value quoted or not, as a
#   browser takes it (_attribute_value): raw HTML renders as it is in summary.md (GitHub, GitLab), with a scheme or not.
# An address longer than LONGEST characters is refused without reading it on: no real one is.
LONGEST = 1000
BLANK = re.compile(r"[ \t]*(?:\n[ \t]*)?")
ANGLED = re.compile(r"<([^<>\n]*)>")
DESTINATION_END = re.compile(r"[\x00-\x20\x7f)]")
DEFINITION_END = re.compile(r"[\x00-\x20\x7f]")
CONTAINERS = re.compile(r"^(?:[ \t]*(?:>[ \t]?|(?:[-+*]|\d{1,9}[.)])[ \t]+))*[ \t]*", re.MULTILINE)
LABEL = re.compile(r"^\[(?:[^\[\]\\\n]|\\[^\n]|\\?\n(?![ \t]*\n)){1,999}\]:", re.MULTILINE)
AUTOLINK = re.compile(r"<([A-Za-z][A-Za-z0-9+.-]{1,31}:[^\x00-\x20\x7f<>]*)>")
EMAIL_AUTOLINK = re.compile(r"<([A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
                            r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*)>")
WEB_START = re.compile(r"(?i)https?:|www\.")
WHOLE_DOMAIN = re.compile(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)+")      # mdast's: labels of [-\w], a "." between each
LINK_START = re.compile(r"\]\(")
AFTER_SCHEME = re.compile(r"(?i)https?://$")
SPACE = re.compile(r"[ \t\n\r\f\v]")
TRAIL = frozenset("!\"&'),.:;<>?]}*_~`…’”»")
ATEXT = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._+-")
DOMAIN = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
BARE_SCHEME = re.compile(r"(?i)https?:/*")                    # a scheme with no host: "over https:// only" is prose
# What follows a link's destination when a web address in it runs on: its closing ), and letters. It can't move the
# address to another host or page.
RUN_ON = re.compile(r""">?\)[^\s/\\?#@:%.()<>\[\]]*""")
# An address is one a browser leaves the page for: a scheme react-markdown keeps live (https?, mailto, xmpp, ircs?; the
# report links https only), two leading / or \ in any mix (a browser reads \\host, /\host and \/host as //host), or
# www.; data:, file:, javascript: and the like are text.
LIVE = re.compile(r"(?i)(?:https?|mailto|xmpp|ircs?):|[/\\]{2}|www\.")
RELATIVE = re.compile(r"[/\\]{2}")
WEB = re.compile(r"(?i)(https?)://([^/?#]*)")
ATTRIBUTE = re.compile(r"(?i)(?<![\w-])(srcset|href|src|action|formaction|poster|data|background|cite)"
                       r"[ \t\n\r\f]*=[ \t\n\r\f]*")
QUOTES = {'"': re.compile('"'), "'": re.compile("'")}
UNQUOTED_END = re.compile(r"[ \t\n\r\f>]")             # where an attribute's unquoted value ends
URL_DROPS = re.compile(r"[\t\n\r]")                     # what a browser drops anywhere in an address
URL_TRIMS = "".join(map(chr, range(0x21)))              # and what it trims at its ends: controls and spaces
CANDIDATES = re.compile(r"[\s,]+")                      # what parts a srcset's candidates, and each from its descriptor
PRACTICE_FIELDS = ("id", "status", "evidence", "note")
PREDATES = ("this review's digest predates the best-practice checks: it has no rules to judge or cite, so leave "
            "practices out")
AGENT_NOTES = ("tools", "servers", "files", "flows", "turns", "skills", "settings")
MAX_SEQUENCES = 3
NO_STACK = "none"          # a recommendation's `stack` when no NVIDIA stack carries its fix, with a `stack_why`
MAX_STACKS = 2
MAX_HOW = 300
NO_REPLACEMENT = "NVIDIA names no replacement"      # what a retired product's refusal says where there is none to use

Resolver = Callable[[str, str], tuple[bool, str | None]]


@dataclass
class Problem:
    level: str        # error | warning
    where: str
    message: str


DOC_HOSTS = ("docs.nvidia.com", "developer.nvidia.com", "build.nvidia.com")
GITHUB_ORGS = ("NVIDIA", "NVIDIA-NeMo", "ai-dynamo", "NVIDIA-AI-Blueprints")
DOC_SITES = (*DOC_HOSTS, *(f"github.com/{org}" for org in GITHUB_ORGS))


def doc_url(url: object) -> bool:
    """An https link to NVIDIA's public documentation: its doc sites, or its organizations on GitHub. Public by nature,
    so a pointer for any report."""
    # Written plainly, as a reader of summary.json takes a link: lower-case https, and no whitespace anywhere.
    if not isinstance(url, str) or not url.startswith("https://") or re.search(r"\s", url):
        return False
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return False
    if parts.scheme != "https" or parts.username or parts.password or port not in (None, 443):
        return False
    # A browser resolves . and .. segments, plain or percent-encoded, and reads a backslash as a slash, before it goes
    # anywhere: github.com/NVIDIA/../other-org is another organization's page.
    if "\\" in parts.path or any(unquote(segment) in (".", "..") for segment in parts.path.split("/")):
        return False
    host = (parts.hostname or "").lower()
    if host in DOC_HOSTS:
        return True
    org = parts.path.split("/")[1] if parts.path.startswith("/") and parts.path.count("/") >= 1 else ""
    return host == "github.com" and org.lower() in {o.lower() for o in GITHUB_ORGS}


def _planned_audience(run_dir: Path):
    """The audience `digest` wrote in the review's review.json, None if it names none, False when there's no file."""
    path = Path(run_dir) / "review.json"
    if not path.is_file():
        return False
    try:
        review = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return review.get("audience") if isinstance(review, dict) else None


def _is_date(value) -> bool:
    if isinstance(value, date):
        return True
    if not isinstance(value, str) or not DATE.fullmatch(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _suggestions(analysis: dict, finding_ids: set, workloads: set[str] | None, err) -> None:
    """The follow-up the review suggests: actions, and notes on an account's workloads where `workloads` lists them,
    each tied to findings or recommendations. `report` writes them to suggestions.json for the user to decide on."""
    items = analysis.get("suggestions")
    if items is None:
        return
    if not isinstance(items, list):
        err("suggestions", "must be a list")
        return
    if len(items) > MAX_SUGGESTIONS:
        err("suggestions", f"at most {MAX_SUGGESTIONS} suggestions")
    rec_ids = {r.get("id") for r in analysis.get("recommendations") or [] if isinstance(r, dict)}
    seen: set[str] = set()
    for i, item in enumerate(items):
        where = f"suggestions[{i}]"
        if not isinstance(item, dict):
            err(where, "must be a mapping (id, kind, text, reason, addresses, …)")
            continue
        sid = item.get("id")
        if not isinstance(sid, str) or not SUGGESTION_ID.fullmatch(sid):
            err(where, "id must look like S1")
        elif sid in seen:
            err(where, f"{sid} is used twice")
        else:
            seen.add(sid)
            where = sid
        kind = item.get("kind")
        if kind not in SUGGESTION_KINDS:
            err(where, "kind must be action or workload-note")
        for key in ("text", "reason"):
            if not isinstance(item.get(key), str) or not item[key].strip():
                err(where, f"needs a {key}")
        targets = item.get("addresses")
        if not isinstance(targets, list) or not targets or not all(isinstance(x, str) for x in targets):
            err(where, "addresses must name at least one finding or recommendation, like [F1, R2]")
        else:
            for target in targets:
                if target not in finding_ids and target not in rec_ids:
                    err(where, f"addresses {target}, which isn't a finding or a recommendation")
        if "owner" in item and (not isinstance(item["owner"], str) or not item["owner"].strip()):
            err(where, "owner must be a name")
        if "due" in item and not _is_date(item["due"]):
            err(where, "due must be a date, YYYY-MM-DD")
        if kind == "workload-note":
            workload = item.get("workload")
            if not isinstance(workload, str) or not workload:
                err(where, "a workload note needs a workload id")
            elif workloads is None:
                err(where, "workload notes need an account's workload list, which this kit doesn't have: leave them "
                           "out (actions are fine)")
            elif workload not in workloads:
                err(where, f"{workload} isn't one of the workloads given")
        elif "workload" in item:
            err(where, "only a workload note names a workload")


def parse_analysis(text: str) -> dict:
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise TypeError("analysis.yaml must be a mapping")
    return data


def load_analysis(run_dir: Path) -> dict:
    return parse_analysis((Path(run_dir) / "analysis.yaml").read_text(encoding="utf-8"))


def resolve_metric(digest: dict, path: str):
    """A value in digest.json: `traces[0].timing.total`, `aggregate.latency_s.median` or `trace:<label>.<path>`."""
    return walk(*_metric_root(digest, path))


def _metric_root(digest: dict, path: str) -> tuple[dict, str]:
    """Where a metric's path starts, and the rest of it: the digest, or the trace a `trace:<label>` names."""
    path = path.strip()
    if path.startswith("trace:"):
        rest = path[len("trace:"):]
        for trace in sorted(digest["traces"], key=lambda t: -len(t["label"])):
            label = trace["label"]
            if rest == label or rest.startswith((label + ".", label + "[")):
                return trace, rest[len(label):].lstrip(".")
        raise KeyError(f"no trace labelled as in {path!r}")
    return digest, path


OVERHEAD = ("max_overhead_tokens", "max_overhead_share")       # what the escaped-tool-results flag takes from a call


def estimated(digest: dict, path: str) -> bool:
    """Whether the value a metric's path names is an estimate, not a measure: a part of a model call's prompt
    composition (calls.PARTS) where the composition isn't reliable (the call's recorded input doesn't explain its
    measured prompt, or it measured none: calls.composition), or the escape overhead the escaped-tool-results flag
    takes from such a call (flags.overhead_call). A digest made before compositions were marked has no estimate."""
    try:
        root, rest = _metric_root(digest, path)
        walked = [("", False, root), *trail(root, rest)]
        steps = [step for step, _, _ in walked]
        values = [value for _, _, value in walked]
        if len(walked) >= 3 and steps[-1] in PARTS and steps[-2] == "composition":
            return isinstance(values[-2], dict) and values[-2].get("reliable", True) is False
        if len(walked) >= 4 and steps[-1] in OVERHEAD and steps[-2] == "metrics" and isinstance(values[-3], dict) \
                and values[-3].get("code") == "escaped-tool-results":
            trace = next((value for value in reversed(values[:-3]) if isinstance(value, dict) and "llm_calls" in value),
                         None)
            worst = overhead_call(trace["llm_calls"]) if trace is not None else None
            return worst is not None and worst["composition"].get("reliable", True) is False
    except (KeyError, TypeError, AttributeError):
        pass
    return False


def _compact(value: float) -> str:
    for size, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(value) >= size:
            scaled = value / size
            return f"{scaled:.0f}{suffix}" if scaled >= 100 else f"{scaled:.1f}".rstrip("0").rstrip(".") + suffix
    return f"{value:.0f}"


def _bytes(value: float) -> str:
    if value >= 1e6:
        return f"{value / 1e6:.1f} MB"
    return f"{value / 1e3:.0f} KB" if value >= 1e3 else f"{value:.0f} B"


def format_value(value, fmt: str | None) -> str:
    if fmt and (isinstance(value, bool) or not isinstance(value, int | float)):
        raise TypeError(f"format {fmt!r} needs a number")
    if fmt == "s":
        return f"{value:.1f} s"
    if fmt == "ms":
        return f"{value * 1000:,.0f} ms"
    if fmt == "int":
        return f"{round(value):,}"
    if fmt == "k":
        return _compact(float(value))
    if fmt == "pct":
        return f"{value * 100:.1f}%"
    if fmt == "bytes":
        return _bytes(float(value))
    if fmt:
        raise ValueError(f"unknown format {fmt!r} (use {', '.join(FORMATS)})")
    if isinstance(value, dict | list):
        raise TypeError("the path names a group of values, not one value")
    if isinstance(value, bool) or not isinstance(value, int | float):
        return str(value)
    return f"{value:,}" if isinstance(value, int) else f"{value:,.2f}"


def fill(text: str, digest: dict) -> str:
    """Replace every {{path|fmt}} placeholder with its formatted value from the digest."""
    return PLACEHOLDER.sub(lambda m: format_value(resolve_metric(digest, m.group(1)), m.group(2) or None), text)


def _strings(value, where: str = "", key: str | None = None):
    if isinstance(value, str):
        yield where, key, value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _strings(v, f"{where}.{k}" if where else str(k), str(k))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from _strings(v, f"{where}[{i}]", key)


def _evidence(ev, where: str, digest: dict, err) -> None:
    if not isinstance(ev, dict):
        err(where, "evidence must be a mapping")
        return
    if not any(ev.get(k) for k in ("observation", "flag", "metric")):
        err(where, "needs an observation, a flag or a metric")
    for key in ("trace", "observation", "flag", "metric"):
        if ev.get(key) is not None and not isinstance(ev[key], str | int):
            err(where, f"{key} must be one value, not a list or mapping")
            return
    traces = digest["traces"]
    ref = ev.get("trace")
    if ref is not None:
        ref = str(ref)
        traces = [t for t in traces if t["label"] == ref or (len(ref) >= MIN_PREFIX and str(t["id"]).startswith(ref))]
        if not traces:
            err(where, f"no trace {ref!r} in the digest")
            return
    if ev.get("observation"):
        obs = str(ev["observation"])
        exact = {(t["label"], row["id"]) for t in traces for row in t["tree"] if row["id"] == obs}
        matches = exact or {(t["label"], row["id"]) for t in traces for row in t["tree"] if row["id"].startswith(obs)}
        if len(obs) < MIN_PREFIX and not exact:
            err(where, f"observation {obs!r}: use at least {MIN_PREFIX} characters of its id")
        elif not matches:
            err(where, f"no observation {obs!r}" + (f" in trace {ref}" if ref else ""))
        elif len(matches) > 1:
            err(where, f"observation {obs!r} is ambiguous: "
                + ", ".join(f"{label}:{oid}" for label, oid in sorted(matches)[:6]) + " (add `trace:`)")
    if ev.get("flag"):
        codes = {f["code"] for t in traces for f in t["flags"]}
        if ev["flag"] not in codes:
            err(where, f"flag {ev['flag']!r} wasn't raised" + (f" in trace {ref}" if ref else ""))
    if ev.get("metric"):
        try:
            value = resolve_metric(digest, str(ev["metric"]))
        except KeyError as exc:
            err(where, f"metric {ev['metric']!r} doesn't resolve ({exc.args[0] if exc.args else exc})")
            return
        kinds = sorted({kind for kind, _ in find(json.dumps(value, ensure_ascii=False, default=str))})
        if kinds:
            err(where, f"metric {ev['metric']!r} holds {' and '.join(map(_article, kinds))}: cite another value")


def _ids(items: list, prefix: str, where: str, err) -> dict[str, str]:
    """index path → id, for naming problems by id; reports bad and duplicate ids."""
    names, seen = {}, set()
    for i, item in enumerate(items):
        path = f"{where}[{i}]"
        ident = item.get("id") if isinstance(item, dict) else None
        if not isinstance(ident, str) or not re.fullmatch(rf"{prefix}\d+", ident):
            err(path, f"id must look like {prefix}1")
            continue
        if ident in seen:
            err(path, f"duplicate id {ident}")
        seen.add(ident)
        names[path] = ident
    return names


def _not_text(analysis: dict, err) -> None:
    """Text where text belongs: a list of strings, or a string field, that YAML turned into a mapping or list."""
    lists = [(key, analysis.get(key)) for key in TEXT_LISTS]
    lists.append(("harness.unknowns", (analysis.get("harness") or {}).get("unknowns")))
    for i, rec in enumerate(analysis.get("recommendations") or []):
        if isinstance(rec, dict):
            lists.append((f"{rec.get('id') or f'recommendations[{i}]'}.steps", rec.get("steps")))
    for where, items in lists:
        for j, item in enumerate(items if isinstance(items, list) else []):
            if not isinstance(item, str):
                err(f"{where}[{j}]", NOT_TEXT)

    def walk(value, where: str) -> None:
        if isinstance(value, dict):
            for key, inner in value.items():
                path = f"{where}.{key}" if where else str(key)
                if key in TEXT_FIELDS and inner is not None and not isinstance(inner, str | int | float):
                    err(path, NOT_TEXT)
                else:
                    walk(inner, path)
        elif isinstance(value, list):
            for j, inner in enumerate(value):
                walk(inner, f"{where}[{j}]")

    walk(analysis, "")


def _mapping(block: dict, key: str, shape: str, err) -> dict | None:
    value = block.get(key)
    if value is None:
        return None
    if not isinstance(value, dict):
        err(f"agent.{key}", f"{key} must be a mapping, like {shape}")
        return None
    return value


def _agent(analysis: dict, digest: dict, finding_ids: set, err, warn) -> None:
    """The optional agent block: every name it uses is in the digest's anatomy (the anatomy design's §4.6)."""
    block = analysis.get("agent")
    if block is None:
        return
    if not isinstance(block, dict):
        err("agent", "the agent block must be a mapping (summary, servers, sequences, …)")
        return
    traces = digest["traces"]
    anatomies = [t.get("agent") or {} for t in traces]
    agents = [a["key"] for a in (digest.get("aggregate") or {}).get("agents") or []]
    servers = {name for a in anatomies for name in a.get("servers") or {}}
    tools = {row["name"] for a in anatomies for row in a.get("tools") or []}
    places = {key for a in anatomies for key in a.get("places") or {}} | {f"mcp:{name}" for name in servers}
    overrides = block.get("sources") if isinstance(block.get("sources"), dict) else {}
    places |= {source for source in overrides.values() if source in SOURCES and source not in ("mcp", "files")}

    for key in ("summary",):
        if block.get(key) is not None and not isinstance(block[key], str):
            err(f"agent.{key}", NOT_TEXT)
    for key, name in (_mapping(block, "names", "{agent-1: Q&A bot}", err) or {}).items():
        if key not in agents:
            err(f"agent.names.{key}", f"no configuration {key} in the digest (it has {', '.join(agents) or 'none'})")
        elif not isinstance(name, str):
            err(f"agent.names.{key}", NOT_TEXT)
    listed = block.get("servers")
    labelled: set[str] = set()
    if listed is not None and not isinstance(listed, list):
        err("agent.servers", "servers must be a list of {name, kind, role}")
    for i, item in enumerate(listed if isinstance(listed, list) else []):
        where = f"agent.servers[{i}]"
        if not isinstance(item, dict):
            err(where, "a server must be a mapping (name, kind, role)")
            continue
        if item.get("name") not in servers:
            err(where, f"no MCP server {item.get('name')!r} in the digest ({', '.join(sorted(servers)) or 'none'})")
        else:
            labelled.add(item["name"])
        if item.get("kind") not in KINDS:
            err(where, f"kind must be one of {', '.join(KINDS)}")
        if item.get("role") is not None and not isinstance(item["role"], str):
            err(f"{where}.role", NOT_TEXT)
        if item.get("finding") is not None and not isinstance(item["finding"], str):
            err(where, "finding must be one finding id, like F1")
        elif item.get("finding") is not None and item["finding"] not in finding_ids:
            err(where, f"names {item['finding']}, which isn't a finding")
    for tool, source in (_mapping(block, "sources", "{make_link: platform}", err) or {}).items():
        where = f"agent.sources.{tool}"
        if tool not in tools:
            err(where, f"no tool {tool!r} in the digest")
        if source == "mcp":
            err(where, "can't move a tool to mcp: an MCP tool needs its server")
        elif source not in SOURCES:
            err(where, f"source must be one of {', '.join(s for s in SOURCES if s != 'mcp')}")
    sequences = block.get("sequences")
    if sequences is not None and not isinstance(sequences, list):
        err("agent.sequences", "sequences must be a list of {trace, turn, title}")
    elif sequences and len(sequences) > MAX_SEQUENCES:
        err("agent.sequences", f"at most {MAX_SEQUENCES} sequences: pick the turns that teach the most")
    for i, item in enumerate(sequences if isinstance(sequences, list) else []):
        where = f"agent.sequences[{i}]"
        if not isinstance(item, dict):
            err(where, "a sequence must be a mapping (trace, turn, title)")
            continue
        trace = next((t for t in traces if t["label"] == str(item.get("trace"))), None)
        if trace is None:
            err(where, f"no trace {item.get('trace')!r} in the digest")
            continue
        turns = sorted(t["index"] for t in (trace.get("agent") or {}).get("turns") or [])
        if item.get("turn") not in turns:
            err(where, f"no turn {item.get('turn')} in {trace['label']} (it has {', '.join(map(str, turns)) or 'none'})")
    for place, finding in (_mapping(block, "marks", "{shell: F2}", err) or {}).items():
        where = f"agent.marks.{place}"
        if place not in places:
            err(where, f"no place {place!r} in the digest")
        if not isinstance(finding, str):
            err(where, "finding must be one finding id, like F1")
        elif finding not in finding_ids:
            err(where, f"names {finding}, which isn't a finding")
    for key, value in (_mapping(block, "notes", "{flows: …, turns: …}", err) or {}).items():
        if key not in AGENT_NOTES:
            err(f"agent.notes.{key}", f"a notes key must be one of {', '.join(AGENT_NOTES)}")
        elif not isinstance(value, str):
            err(f"agent.notes.{key}", NOT_TEXT)
    unknowns = block.get("unknowns")
    if unknowns is not None and not isinstance(unknowns, list):
        err("agent.unknowns", "unknowns must be a list of sentences")
    for j, item in enumerate(unknowns if isinstance(unknowns, list) else []):
        if not isinstance(item, str):
            err(f"agent.unknowns[{j}]", NOT_TEXT)
    hide = block.get("hide")
    if hide is not None and not isinstance(hide, list):
        err("agent.hide", "hide must be a list of labels from the digest, like [report-writer]")
    elif hide:
        labels = labels_of(digest)
        for j, label in enumerate(hide):
            if not isinstance(label, str) or label not in labels:
                err(f"agent.hide[{j}]", f"{label!r} isn't a label in the digest's anatomy: copy it from digest.md")
    if isinstance(listed, list):
        for name in sorted(servers - labelled):
            warn("agent.servers", f"MCP server {name} has no kind or role: add an entry for it")


def _kept_rules(digest: dict) -> dict[str, dict] | None:
    """The rules of the rulebook the digest keeps (`practices.rules`), by id: the version this review is held to
    (ruling P1). None for a digest made before the best-practice checks."""
    kept = digest.get("practices")
    if not isinstance(kept, dict) or not isinstance(kept.get("rules"), list):
        return None
    return {rule["id"]: rule for rule in kept["rules"] if isinstance(rule, dict) and isinstance(rule.get("id"), str)}


def _cited(item: dict, name: str, rules: dict[str, dict] | None, err) -> None:
    """The rules a finding or a recommendation cites (`practices: [TD-01, SK-07]`): each in the digest's rulebook."""
    cited = item.get("practices")
    if cited is None:
        return
    if not isinstance(cited, list) or not all(isinstance(rule_id, str) for rule_id in cited):
        err(name, "practices must be a list of rule ids from the digest's rulebook, like [TD-01, SK-07]")
    elif cited and rules is None:
        err(name, PREDATES)
    else:
        for rule_id in dict.fromkeys(cited):
            if rule_id not in rules:
                err(name, f"no rule {rule_id} in the digest's rulebook")


def kept_stacks(digest: dict) -> tuple[dict[str, dict], dict[str, dict]] | None:
    """The entries and the retired products of the NVIDIA stack catalog the digest keeps (`stacks`), each by id: the
    version this review is held to, as with the rulebook. None for a digest made before the catalog."""
    kept = digest.get("stacks")
    if not isinstance(kept, dict) or not isinstance(kept.get("entries"), list):
        return None
    named = [item for item in kept["entries"] if isinstance(item, dict) and isinstance(item.get("id"), str)]
    gone = [item for item in kept.get("retired") or [] if isinstance(item, dict) and isinstance(item.get("id"), str)]
    return {item["id"]: item for item in named}, {item["id"]: item for item in gone}


def _either(ids: list) -> str:
    """Ids as a person lists alternatives: a, b or c."""
    names = [str(name) for name in ids]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1]


def _stack(rec: dict, name: str, kept: tuple[dict[str, dict], dict[str, dict]] | None, err) -> None:
    """A recommendation's NVIDIA stack fit (design §4): one or two ids of the catalog the digest keeps, each with how
    it carries this fix, or `none` with the reason no stack fits. Required where the digest keeps the catalog; a digest
    made before it asks for none and holds none (Review Focus 1). What the trace shows of the need is the run's to
    judge: nothing here can, so the report shows each `how` for the reader to."""
    if kept is None:
        return
    entries, retired = kept
    stack = rec.get("stack")
    if stack is None or stack == [] or (isinstance(stack, str) and not stack.strip()):
        err(name, "needs a stack (a catalog id, or none with stack_why)")
        return
    if stack == NO_STACK:
        why = rec.get("stack_why")
        if not isinstance(why, str) or not why.strip():
            err(name, "stack none needs a stack_why")
        return
    if not isinstance(stack, list):
        err(f"{name} stack", "must be a list of {id, how}, or none with a stack_why")
        return
    if len(stack) > MAX_STACKS:
        err(f"{name} stack", f"at most {MAX_STACKS} stacks")
    seen: set[str] = set()
    for i, item in enumerate(stack):
        where = f"{name} stack[{i}]"
        if not isinstance(item, dict):
            err(where, "a stack is {id, how}")
            continue
        ident, how = item.get("id"), item.get("how")
        if not isinstance(ident, str) or not ident.strip():
            err(where, "needs an id: an id from the NVIDIA stack catalog")
        elif ident in seen:
            err(f"{name} stack", f"{ident} is given twice")
        elif ident in entries:
            seen.add(ident)
        elif ident in retired:
            replaced = retired[ident].get("replaced_by")
            use = f"use {_either(replaced)}" if isinstance(replaced, list) and replaced else NO_REPLACEMENT
            err(f"{name} stack", f"{ident} is retired; {use}")
        else:
            err(f"{name} stack", f"{ident} isn't in the NVIDIA stack catalog")
        if not isinstance(how, str) or not how.strip() or len(how) > MAX_HOW:
            err(where, f"needs a how (at most {MAX_HOW} characters)")


def _unseen(rule: dict, traces: list[dict]) -> str | None:
    """Why the traces can't show a rule, or None when they can: its observe says no trace does, or none of them shows
    the platform it is scoped to."""
    if str(rule.get("observe") or "").strip() == NOT_VISIBLE:
        return NOT_VISIBLE
    return unseen_scope(rule.get("scope"), traces)


def to_judge(digest: dict) -> list[str]:
    """The judgment rules of the rulebook the digest keeps that its traces can show (_unseen): each needs an entry in
    a practices block, as its status comes from the run alone (ruling P33). Empty for a digest made before the checks."""
    rules = _kept_rules(digest) or {}
    return [rule_id for rule_id, rule in rules.items()
            if rule.get("kind") == "judgment" and not _unseen(rule, digest["traces"])]


def _practices(analysis: dict, digest: dict, rules: dict[str, dict] | None, err) -> dict[str, str]:
    """The run's practices block (spec §5): one entry per rule of the digest's rulebook. A rule the run judges (judgment
    or both) needs a status, and evidence for a gap, in the form a finding's takes. A rule the engine measures
    (mechanical) may carry a note, never another status than the engine's nor evidence of its own: the measure stands.
    A gap or a met is only what the traces can show (_unseen, I1): elsewhere a rule is not seen. Every judgment rule the
    traces can show needs an entry (to_judge), and a not-seen there a note on what the traces lack, its only reason in
    the report; a rule out of scope, never visible, or measured by the engine has a reason of its own (ruling P33).
    Where the digest keeps the rulebook, the block is required: an analysis with none reads as an empty one (P34); a
    digest made before the checks asks for none. Returns each entry's index path → its rule id, for naming problems by
    id."""
    block = analysis.get("practices")
    if rules is None:
        if block is not None:
            err("practices", PREDATES)
        return {}
    if block is None:
        block = []
    if not isinstance(block, list):
        err("practices", "practices must be a list of {id, status, evidence, note}")
        return {}
    measured = {result.get("id"): result.get("status") for result in digest["practices"].get("results") or []
                if isinstance(result, dict)}
    names: dict[str, str] = {}
    judged: set[str] = set()
    for i, item in enumerate(block):
        at = f"practices[{i}]"
        if not isinstance(item, dict):
            err(at, "an entry is a mapping: {id, status, evidence, note}")
            continue
        rule_id = item.get("id")
        if not isinstance(rule_id, str) or not rule_id.strip():
            err(at, "needs an id: a rule id from the digest's rulebook, like TD-04")
            continue
        if rule_id not in rules:
            err(at, f"no rule {rule_id} in the digest's rulebook")
            continue
        if rule_id in judged:
            err(at, f"{rule_id} is given twice: one entry per rule")
            continue
        names[at] = rule_id
        judged.add(rule_id)
        for key in item:
            if key not in PRACTICE_FIELDS:
                err(rule_id, f"{key}: an entry takes id, status, evidence and note")
        status, evidence = item.get("status"), item.get("evidence")
        if status is not None and (not isinstance(status, str) or status not in STATUSES):
            err(rule_id, f"status must be one of {', '.join(STATUSES)}")
            continue
        if rules[rule_id].get("kind") == "mechanical":
            engine = measured.get(rule_id) or "not-seen"
            if status is not None and status != engine:
                err(rule_id, f"{rule_id} is measured by the engine ({engine}): add a note, not a status")
            if evidence is not None:
                err(rule_id, f"{rule_id} is measured by the engine, which gives its evidence: add a note, not evidence")
            continue
        if status is None:
            err(rule_id, "needs a status: gap, met or not-seen")
        unseen = _unseen(rules[rule_id], digest["traces"])
        if unseen and status in ("gap", "met"):
            err(rule_id, f"the traces can't show {rule_id} ({unseen}), so its status is not-seen")
            continue
        note = item.get("note")
        if (status == "not-seen" and rules[rule_id].get("kind") == "judgment" and not unseen
                and not (isinstance(note, str) and note.strip())):
            err(rule_id, "a not-seen needs a note: what the traces lack that the rule needs")
        if evidence is not None and not isinstance(evidence, list):
            err(rule_id, "evidence must be a list of {trace, observation, flag, metric}")
            continue
        if status == "gap" and not evidence:
            err(rule_id, "a gap needs at least one piece of evidence")
        for j, ev in enumerate(evidence or []):
            _evidence(ev, f"{rule_id} evidence[{j}]", digest, err)
    left = [rule_id for rule_id in to_judge(digest) if rule_id not in judged]
    if left:
        err("practices", f"no entry for {', '.join(left)}: each judgment rule the traces can show needs one: gap, met, "
                         "or not-seen with a note on what the traces lack")
    return names


def _decoded(text: str) -> str:
    return DECODED.sub(lambda m: m.group(1) if m.group(1) is not None else html.unescape(m.group(2)), text)


def _trimmed(token: str) -> str:
    """A web address as a renderer ends it: the punctuation at its end left out, but a ) it opened kept."""
    end = len(token)
    while end and token[end - 1] in TRAIL:
        end -= 1
    url, rest, kept = token[:end], token[end:], 0
    for _ in range(url.count("(") - url.count(")")):
        found = rest.find(")", kept)
        if found == -1:
            break
        kept = found + 1
    return url + rest[:kept]


def _too_long(head: str) -> str:
    """An address over LONGEST characters, by its start: refused unread, as no real address is that long."""
    return f"{head[:60]}… (over {LONGEST:,} characters)"


def url_ish(address: str) -> bool:
    """Whether `address` is one a browser would leave the page for (LIVE): a live scheme, //, or www."""
    return bool(LIVE.match(address))


def addresses(text: str, *, markdown: bool = True) -> list[str]:
    """Every address in `text` that a renderer could link or a reader could follow (see LIVE and the readings above),
    in order, each once as a browser takes it (//x and www.x are one). Line ends are read as markdown reads them.
    Markdown is read as written, its destinations decoded, and once decoded (DECODED), as GFM reads a web address in
    the text it shows; text that is already decoded, such as a page's visible text, is read as it is
    (`markdown=False`). Nothing is unescaped twice."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    readings = [(text, markdown)]
    if markdown:
        decoded = _decoded(text)
        if decoded != text:
            readings.append((decoded, False))
    once: dict[str, str] = {}
    for reading, decode in readings:
        for address in _read(reading, decode):
            once.setdefault(_as_url(address) if url_ish(address) else address, address)
    return [address for address in once.values() if address]


def _read(text: str, decode: bool) -> list[str]:
    """The addresses in one reading of a text, in order; `decode` decodes each destination, as markdown does."""
    found: list[str] = []
    ends = {}                                       # each inline destination's start → its end
    for start, end in _destinations(text):
        ends[start] = end
        found += _destination(text, start, end, decode)
    stripped = CONTAINERS.sub("", text)
    for start, end in _definitions(stripped):
        found += _destination(stripped, start, end, decode)
    for match in AUTOLINK.finditer(text):
        body = match.group(1)
        if url_ish(body):
            found.append(body if len(body) <= LONGEST else _too_long(body))
    found += ["mailto:" + match.group(1) for match in EMAIL_AUTOLINK.finditer(text)]
    found += _web(text, ends)
    found += _emails(text)
    found += _attributes(text)
    return found


def _attributes(text: str) -> list[str]:
    """Each address an HTML attribute that holds a destination gives (ATTRIBUTE), its value quoted or not, read where
    the attribute's name stands, wherever that is; a srcset gives each of its candidates. A value longer than LONGEST
    characters is refused unread. In time linear in the text: each value's end is looked up, never scanned for."""
    found: list[str] = []
    if "=" not in text:
        return found
    quotes = {quote: _positions(pattern, text) for quote, pattern in QUOTES.items()}
    ends = _positions(UNQUOTED_END, text)
    for match in ATTRIBUTE.finditer(text):
        start = match.end()
        quote = text[start:start + 1]
        if quote in quotes:
            start += 1
            end = _next(quotes[quote], start, len(text))
        else:
            end = _next(ends, start, len(text))
        if end - start > LONGEST:
            found.append(_too_long(text[start:start + 60]))
            continue
        found += [address for address in _attribute_value(text[start:end], match.group(1).lower() == "srcset")
                  if url_ish(address)]
    return found


def _attribute_value(value: str, srcset: bool = False) -> list[str]:
    """An attribute's value as a browser takes it for an address, decoded once: its character references decoded, a
    srcset's candidates apart, tabs and line ends dropped wherever they are, and spaces and controls trimmed at its
    ends."""
    decoded = html.unescape(value)
    parts = CANDIDATES.split(decoded) if srcset else [decoded]
    return [address for address in (URL_DROPS.sub("", part).strip(URL_TRIMS) for part in parts) if address]


def _positions(pattern: re.Pattern, text: str) -> list[int]:
    return [match.start() for match in pattern.finditer(text)]


def _next(positions: list[int], at: int, end: int) -> int:
    """The first of `positions` at or after `at`, or `end`."""
    k = bisect.bisect_left(positions, at)
    return positions[k] if k < len(positions) else end


def _destinations(text: str):
    """(start, end) of each link's or image's destination: after "](", spaces and tabs and at most one line end, then
    <…> on one line, or a run up to an ASCII space or control, or a ")"."""
    stops = _positions(DESTINATION_END, text)
    at = text.find("](")
    while at != -1:
        start = BLANK.match(text, at + 2).end()
        angled = ANGLED.match(text, start)
        yield angled.span(1) if angled else (start, _next(stops, start, len(text)))
        at = text.find("](", at + 1)


def _definitions(stripped: str):
    """(start, end) of each reference definition's destination, in text whose lines are rid of their quote and list
    markers and indentation: after "[label]:", spaces and tabs and at most one line end, then <…> or a run up to an
    ASCII space or control."""
    stops = _positions(DEFINITION_END, stripped)
    for label in LABEL.finditer(stripped):
        start = BLANK.match(stripped, label.end()).end()
        angled = ANGLED.match(stripped, start)
        yield angled.span(1) if angled else (start, _next(stops, start, len(stripped)))


def _destination(text: str, start: int, end: int, decode: bool) -> list[str]:
    """The destination text[start:end] as an address, if it is one: decoded when `decode`, as markdown decodes it, or
    as written where only that is one (\\\\host, \\/host: a browser reads two leading / or \\ as //)."""
    raw_head = text[start:min(end, start + 120)]
    head = _decoded(raw_head) if decode and ("&" in raw_head or "\\" in raw_head) else raw_head
    if start == end or not (url_ish(head) or url_ish(raw_head)):
        return []
    as_written = not url_ish(head)
    if end - start > LONGEST:
        return [_too_long(raw_head if as_written else head)]
    raw = text[start:end]
    return [raw if as_written or not decode else _decoded(raw)]


def _web(text: str, ends: dict[int, int]) -> list[str]:
    """Each web address in text (https?: or www., read where it starts), up to a space or the next "](", less the
    punctuation after it. A scheme glued to a letter isn't one, as GFM has it; a www. right after an https?:// that is
    one is that address's host; a destination that runs on into a ")" and letters ([text](address)'s) is the
    destination's, read already."""
    found: list[str] = []
    spaces, links = _positions(SPACE, text), _positions(LINK_START, text)
    for match in WEB_START.finditer(text):
        start = match.start()
        before = text[start - 1] if start else ""
        if match.group(0)[0] in "wW":
            if before.isascii() and before.isalnum():
                continue
            scheme = AFTER_SCHEME.search(text, max(0, start - 8), start)
            if scheme and not _glued(text, scheme.start()):
                continue                # the host of the https?:// address read just before it
        elif _glued(text, start):
            continue                    # GFM links no scheme glued to a letter (aiohttp:3.9); the text after it is read
        end = min(_next(spaces, start, len(text)), _next(links, start + 1, len(text)))
        if end - start > LONGEST:
            found.append(_too_long(text[start:start + 60]))
            continue
        token = _trimmed(text[start:end])
        if BARE_SCHEME.fullmatch(token):
            continue
        destination_end = ends.get(start)
        if destination_end is not None and len(token) >= destination_end - start \
                and RUN_ON.fullmatch(token, destination_end - start):
            continue                    # the token is a prefix of the text here, as the destination is
        found.append(token)
    return found


def _glued(text: str, at: int) -> bool:
    """Whether text[at] follows an ASCII letter, where GFM starts no web address."""
    return at > 0 and text[at - 1].isascii() and text[at - 1].isalpha()


def _emails(text: str) -> list[str]:
    """Each email in text as either of GFM's readers links one (mailto:): a local part, "@", and each reading of the
    domain that holds a "." and ends in a letter (_domains). Every mailto: is off the list, so one reading is enough to
    refuse an email; each that qualifies is read."""
    found: list[str] = []
    at = text.find("@")
    while at != -1:
        local = at
        while local and text[local - 1] in ATEXT:
            local -= 1
        end = at + 1
        while end < len(text) and text[end] in DOMAIN:
            end += 1
        if local < at:
            for domain in _domains(text, at + 1, end):
                email = f"{text[local:at]}@{domain}"
                found.append("mailto:" + (email if len(email) <= LONGEST else _too_long(email)))
        at = text.find("@", end if end > at + 1 else at + 1)
    return found


def _domains(text: str, start: int, end: int) -> list[str]:
    r"""The domains GFM reads in the run text[start:end] of letters, digits, ".", "_" and "-", each read once in time
    linear in the run. Those that hold a "." and end in a letter are emails' domains:
    (a) mdast-util-gfm-autolink-literal's regex: the whole run of labels ([-\w]+, a "." between each), so a label may
        start with _ or - (jane@mail._corp.example.com);
    (b) micromark's tokenizer: a "." goes on only before a letter or a digit (a@x.example._1 is a@x.example);
    (c) the run cut at each "_", where an emphasis closer may end it (_a@x.example_-): what comes before the cut, less
        its trailing dots. A cut past LONGEST characters is read as too long, unbuilt."""
    def email_end(domain: str) -> bool:
        return "." in domain and domain[-1:].isascii() and domain[-1:].isalpha()

    found: list[str] = []
    whole = WHOLE_DOMAIN.match(text, start, end)
    if whole and email_end(whole.group(0)):
        found.append(whole.group(0))
    stop = start
    while stop < end and (text[stop] != "." or stop + 1 < end and text[stop + 1].isascii()
                          and text[stop + 1].isalnum()):
        stop += 1
    if email_end(text[start:stop]):
        found.append(text[start:stop])
    first_dot = text.find(".", start, end)
    cut = text.find("_", start, end)
    while cut != -1:
        last = cut - 1
        while last >= start and text[last] == ".":
            last -= 1
        if last > first_dot != -1 and text[last].isascii() and text[last].isalpha():
            found.append(text[start:last + 1] if last + 1 - start <= LONGEST else _too_long(text[start:start + 60]))
        cut = text.find("_", cut + 1, end)
    return list(dict.fromkeys(found))


def _as_url(address: str) -> str:
    """A web address as a browser takes it: two leading / or \\ are https://, www.… is https://www.…, and the scheme
    and host are in lower case."""
    if RELATIVE.match(address):
        address = "https://" + address[2:]
    elif address[:4].lower() == "www.":
        address = "https://" + address
    web = WEB.match(address)
    return f"{web.group(1).lower()}://{web.group(2).lower()}{address[web.end():]}" if web else address


def on_list(address: str, vetted: frozenset[str]) -> bool:
    """Whether `address`, as a browser takes it, is NVIDIA's documentation (doc_url) or exactly one of the sources of
    the rulebook the digest keeps (`vetted`)."""
    url = _as_url(address)
    return doc_url(url) or url in vetted


def off_list(address: str, vetted: frozenset[str]) -> str | None:
    """Why a review may not write `address` (one `addresses` found), or None when it may. An anchor or a relative
    page's address leads nowhere else (url_ish); any other address must be on_list, so any scheme but https is refused.
    An address that holds personal data isn't repeated."""
    if not url_ish(address):
        return None
    if on_list(address, vetted):
        return None
    shown = ("an address that holds personal data" if find(address)
             else address if len(address) <= 120 else address[:119] + "…")
    if _as_url(address).startswith("http://"):
        return f"{shown} is plain http: link to NVIDIA's documentation or one of the rulebook's sources, over https"
    return f"{shown} isn't NVIDIA documentation or one of the rulebook's sources"


def _filled(text: str, digest: dict) -> str:
    """`text` as the report and the summary show it, its placeholders filled; as written where one doesn't fill, which
    is an error of its own."""
    try:
        return fill(text, digest)
    except (KeyError, TypeError, ValueError):
        return text


def _unmarked_numbers(text: str) -> list[str]:
    found = []
    for sentence in SENTENCE.split(PLACEHOLDER.sub("§", text)):
        if GOAL.search(sentence):
            continue
        for match in UNIT_NUMBER.finditer(sentence):
            if not _marked(sentence[:match.start()]):
                found.append(match.group(0))
    return found


def _marked(before: str) -> bool:
    """Whether the text right before a number marks it as an estimate: ~, ≈ or about, or the start of a marked range."""
    return bool(ESTIMATE.search(before.rstrip()) or ESTIMATE_RANGE.search(before))


def _half(surrogate: str) -> str:
    """What a lone surrogate is, for a message: half of a character, which no page can be written with."""
    return (f"half of a character, a lone surrogate (\\u{ord(surrogate):04x}: YAML reads a \\u escape of half a pair "
            "as one), which no page can be written with: write the whole character, or leave it out")


def _printable(text: str) -> str:
    """`text` with each lone surrogate written as its escape, so that a message can be printed and written."""
    return LONE_SURROGATE.sub(lambda found: f"\\u{ord(found.group(0)):04x}", text)


def _keys(value, where: str = ""):
    """(where, key) for each mapping key in `value` that is text, where naming the mapping that holds it ("analysis" for
    the top), as _strings names a value."""
    if isinstance(value, dict):
        for key, inner in value.items():
            if isinstance(key, str):
                yield where or "analysis", key
            yield from _keys(inner, f"{where}.{key}" if where else str(key))
    elif isinstance(value, list):
        for i, inner in enumerate(value):
            yield from _keys(inner, f"{where}[{i}]")


def _article(kind: str) -> str:
    return ("an " if kind[0] in "aeiou" else "a ") + kind.replace("_", " ")


def _name_patterns(people: list[str] | None) -> list[re.Pattern]:
    """The account's people's names to look for in a customer report: names of two words or more, each word whole and in
    any case, the spaces between them any space. A one-word name is too common a word to look for."""
    words = [name.split() for name in people or [] if isinstance(name, str)]
    return [re.compile(r"(?<!\w)" + r"\s+".join(map(re.escape, parts)) + r"(?!\w)", re.IGNORECASE)
            for parts in words if len(parts) >= 2]


def check(run_dir: Path, resolve: Resolver | None = None, *, audience: str | None = None,
          workloads: set[str] | None = None, people: list[str] | None = None,
          analysis_bytes: bytes | None = None) -> list[Problem]:
    """Every problem in the review's analysis.yaml against its digest. `resolve` looks up a `ref` pointer (none: a ref is
    refused, and a documentation link asked for); `audience` is whom the review is for (the CLI's are for the
    customer); `workloads` are an account's workload ids, which a workload note must name; `people` are names a customer
    report leaves out of everything but its suggestions. The CLI gives neither of the last two: without `workloads`,
    workload notes are refused, and without `people`, no name is looked for. `analysis_bytes` is analysis.yaml as a
    caller read it, checked in place of the file, which is then not read: report.render checks exactly the bytes it
    renders."""
    from .revisions import REVISION_ID, check_revisions   # imported here: revisions reads check's link rules

    run_dir = Path(run_dir)
    problems: list[Problem] = []

    def err(where: str, message: str) -> None:
        problems.append(Problem("error", _printable(where), _printable(message)))

    def warn(where: str, message: str) -> None:
        problems.append(Problem("warning", _printable(where), _printable(message)))

    try:
        digest = json.loads((run_dir / "digest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [Problem("error", "digest.json", f"not readable ({exc}); run `digest` first")]
    try:
        analysis = (load_analysis(run_dir) if analysis_bytes is None
                    else parse_analysis(analysis_bytes.decode("utf-8")))
    except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        return [Problem("error", "analysis.yaml", f"not readable ({exc})")]

    for key in REQUIRED:
        if not analysis.get(key):
            err("analysis", f"missing {key}")
    _not_text(analysis, err)
    level, written = analysis.get("level"), analysis.get("audience")
    if level not in LEVELS:
        err("level", f"level must be one of {', '.join(LEVELS)}")
    if written not in AUDIENCES:
        err("audience", "audience must be customer or internal")
    elif written == "customer" and level != "public":
        err("audience", "a customer report cites public material only (NVIDIA's documentation and the rulebook's "
                        "public sources): set level to public")
    if audience is not None and written != audience:
        err("audience", f"this review is for {audience}, but the analysis says {written}")
    planned = _planned_audience(run_dir)
    if planned is not False and planned != written:
        err("audience", f"review.json says this review is for {planned}, but the analysis says {written}")
    for key in ("findings", "recommendations"):
        items = analysis.get(key) or []
        if not isinstance(items, list):
            err(key, "must be a list")
            continue
        for i, item in enumerate(items):
            if not isinstance(item, dict):
                err(f"{key}[{i}]", "must be a mapping (id, title, …), not a sentence")
    components = (analysis.get("harness") or {}).get("components") or []
    for i, item in enumerate(components if isinstance(components, list) else [components]):
        if not isinstance(item, dict):
            err(f"harness.components[{i}]", "a component must be a mapping (name, layer, evidence)")
    findings = [f for f in analysis.get("findings") or [] if isinstance(f, dict)] \
        if isinstance(analysis.get("findings"), list) else []
    recommendations = [r for r in analysis.get("recommendations") or [] if isinstance(r, dict)] \
        if isinstance(analysis.get("recommendations"), list) else []
    names = {**_ids(findings, "F", "findings", err), **_ids(recommendations, "R", "recommendations", err)}
    finding_ids = {f.get("id") for f in findings}
    rules = _kept_rules(digest)
    stacks = kept_stacks(digest)

    for i, finding in enumerate(findings):
        name = names.get(f"findings[{i}]", f"findings[{i}]")
        for key, allowed in (("dimension", DIMENSIONS), ("severity", SEVERITIES), ("confidence", CONFIDENCES)):
            if finding.get(key) not in allowed:
                err(name, f"{key} must be one of {', '.join(allowed)}")
        if not finding.get("title"):
            err(name, "missing title")
        evidence = finding.get("evidence") or []
        if not evidence:
            err(name, "needs at least one piece of evidence")
        for j, ev in enumerate(evidence):
            _evidence(ev, f"{name} evidence[{j}]", digest, err)
        _cited(finding, name, rules, err)

    addressed: set[str] = set()
    for i, rec in enumerate(recommendations):
        name = names.get(f"recommendations[{i}]", f"recommendations[{i}]")
        for key, allowed in (("priority", PRIORITIES), ("effort", EFFORTS)):
            if rec.get(key) not in allowed:
                err(name, f"{key} must be one of {', '.join(allowed)}")
        if not rec.get("title"):
            err(name, "missing title")
        targets = rec.get("addresses") or []
        if not isinstance(targets, list) or not all(isinstance(t, str) for t in targets):
            err(name, "addresses must be a list of finding ids, like [F1, F3]")
            targets = []
        elif not targets:
            err(name, "addresses no finding")
        for target in targets:
            if target not in finding_ids:
                err(name, f"addresses {target}, which isn't a finding")
        addressed.update(targets)
        _cited(rec, name, rules, err)
        _stack(rec, name, stacks, err)
        for k, pointer in enumerate(rec.get("nvidia") or []):
            where = f"{name} nvidia[{k}]"
            if not isinstance(pointer, dict):
                err(where, "a pointer is {ref, why} or {url, title, why}")
                continue
            url, ref = pointer.get("url"), pointer.get("ref")
            if url is not None:
                if ref is not None:
                    err(where, "give a ref or a url, not both")
                elif not doc_url(url):
                    err(where, f"{url} isn't on NVIDIA's documentation sites ({', '.join(DOC_SITES)})")
                elif not isinstance(pointer.get("title"), str) or not pointer["title"].strip():
                    err(where, "a url pointer needs a title")
                continue
            if not isinstance(ref, str) or not ref:
                err(where, "needs a ref or a url")
                continue
            if resolve is None:
                err(f"{name} nvidia[{k}]", f"a ref can't be looked up here: give {{url, title, why}} instead, the url "
                                           f"on NVIDIA's documentation sites ({', '.join(DOC_SITES)})")
                continue
            exists, distribution = resolve(ref, level if level in LEVELS else "public")
            if not exists:
                err(f"{name} nvidia[{k}]", f"{ref} doesn't exist")
            elif level in LEVELS and RANK.get(distribution or "internal", 2) > RANK[level]:
                err(f"{name} nvidia[{k}]", f"{ref} is {distribution}, stricter than the report's level {level}")

    lanes = (analysis.get("harness") or {}).get("lanes")
    if not isinstance(lanes, list) or not lanes:
        err("harness.lanes", "the reconstruction needs at least one lane")
    for i, lane in enumerate(lanes or []):
        if not isinstance(lane, dict) or not lane.get("name") or not isinstance(lane.get("steps"), list):
            err(f"harness.lanes[{i}]", "a lane needs a name and a list of steps")
            continue
        for j, step in enumerate(lane["steps"]):
            if not isinstance(step, dict) or not step.get("label"):
                err(f"harness.lanes[{i}].steps[{j}]", "a step needs a label")
            elif step.get("finding") is not None and not isinstance(step["finding"], str):
                err(f"harness.lanes[{i}].steps[{j}]", "finding must be one finding id, like F1")
            elif step.get("finding") and step["finding"] not in finding_ids:
                err(f"harness.lanes[{i}].steps[{j}]", f"names {step['finding']}, which isn't a finding")
    _suggestions(analysis, finding_ids, workloads, err)
    _agent(analysis, digest, finding_ids, err, warn)
    names.update(_practices(analysis, digest, rules, err))
    # The account's files tell the run who owns what; a customer report names none of those people. An owner goes in a
    # suggestion, which only summary.md and suggestions.json carry (report.html shows none), and a name to hide stays
    # in `hide`.
    named = _name_patterns(people) if "customer" in (written, audience) else []
    # An address renders in the report and the summary whatever its host. In any text and any form, for either
    # audience, it is NVIDIA's documentation or a source of the rulebook the digest keeps (none for a digest made
    # before it), read in the text as filled.
    vetted = snapshot_urls(digest.get("practices"))
    check_revisions(analysis, digest, run_dir, finding_ids, rules, vetted, err)
    revisions = analysis.get("revisions")
    for i, item in enumerate(revisions if isinstance(revisions, list) else []):
        ident = item.get("id") if isinstance(item, dict) else None
        if isinstance(ident, str) and REVISION_ID.fullmatch(ident) and ident not in names.values():
            names[f"revisions[{i}]"] = ident

    for where, key, text in _strings(analysis):
        verbatim = VERBATIM.fullmatch(where) is not None
        if named and key != "hide" and not where.startswith("suggestions") and any(p.search(text) for p in named):
            shown = INDEXED.match(where)
            err(names[shown.group(0)] + where[shown.end():] if shown and shown.group(0) in names else where,
                "names one of the people a customer report leaves out (not repeated here): an owner goes in a "
                "suggestion")
        indexed = INDEXED.match(where)
        if indexed and indexed.group(0) in names:
            where = names[indexed.group(0)] + where[indexed.end():]
        half = LONE_SURROGATE.search(text)
        if half:
            err(where, f"holds {_half(half.group(0))}")
        personal = find(text)
        kinds = sorted({kind for kind, _ in personal})
        if kinds:
            err(where, f"holds {' and '.join(map(_article, kinds))} (values aren't repeated here): remove it")
        if verbatim:
            continue
        for match in PLACEHOLDER.finditer(text):
            try:
                filled = format_value(resolve_metric(digest, match.group(1)), match.group(2) or None)
            except (KeyError, TypeError, ValueError) as exc:
                err(where, f"placeholder {match.group(0)} doesn't fill: {exc.args[0] if exc.args else exc}")
                continue
            values = find(filled)
            personal += values
            held = sorted({kind for kind, _ in values})
            if held:
                err(where, f"placeholder {match.group(0)} fills in {' and '.join(map(_article, held))}: use another "
                           "value")
            if estimated(digest, match.group(1)) and not _marked(text[:match.start()]):
                warn(where, f"placeholder {match.group(0)} fills in an estimate, not a measure (a prompt composition "
                            "its call's recorded input doesn't explain): mark it as one where it stands (~, about), "
                            "or cite a measured value")
        refused = {f"mailto:{value}" for kind, value in personal if kind == "email"}
        for address in addresses(_filled(text, digest)):
            if address in refused:
                continue                # an email refused above, as personal data
            problem = off_list(address, vetted)
            if problem:
                err(where, problem)
        if key not in NOT_PROSE:
            for number in _unmarked_numbers(text):
                warn(where, f"“{number}” looks measured: write it as a {{{{metric|format}}}} placeholder, or mark it "
                            "as an estimate (~, about) or a goal")

    for where, key in _keys(analysis):
        half = LONE_SURROGATE.search(key)
        if half:
            indexed = INDEXED.match(where)
            err(names[indexed.group(0)] + where[indexed.end():] if indexed and indexed.group(0) in names else where,
                f"a key here holds {_half(half.group(0))}")
    for finding in findings:
        if finding.get("id") and finding["id"] not in addressed:
            warn(finding["id"], "no recommendation addresses this finding")
    cited = {ev["flag"] for f in findings for ev in f.get("evidence") or []
             if isinstance(ev, dict) and isinstance(ev.get("flag"), str)}
    uncited: dict[str, list[str]] = {}
    for trace in digest["traces"]:
        for flag in trace["flags"]:
            if flag["severity"] == "high" and flag["code"] not in cited:
                uncited.setdefault(flag["code"], []).append(trace["label"])
    for code, labels in sorted(uncited.items()):
        warn("digest", f"high flag {code} (in {', '.join(labels)}) isn't cited by any finding: verify it, then cite "
                       "it or say why it doesn't matter")
    return problems
