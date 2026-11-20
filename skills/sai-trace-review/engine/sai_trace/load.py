"""Langfuse trace exports → a layered span tree.

A layer says what a span is in an agent harness: the partner's own code (`harness`), the agent framework (`graph`,
`graph-node`, `middleware`), the model (`model`, `llm`), or tools (`tools`, `tool`, `retrieval`)."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

LAYERS = ("harness", "graph", "graph-node", "middleware", "model", "llm", "tools", "tool", "retrieval")
MIDDLEWARE = re.compile(r"^\w+Middleware\.(before|after|wrap)_\w+$")
MODEL_NODES = {"model", "agent", "call_model"}      # LangGraph's model node, by the names its prebuilt agents use
TOOL_NODES = {"tools", "tool_node", "action"}
LANGCHAIN_KEYS = ("langgraph_node", "langgraph_step", "langgraph_path", "langgraph_checkpoint_ns", "is_langchain_root",
                  "ls_integration")
NUMBERED = re.compile(r"(.+)#([1-9][0-9]*)")    # `stem#n`, the label of a file's n-th trace of several


class TraceFormatError(ValueError):
    """The file isn't a Langfuse trace export this script can read."""


@dataclass
class Node:
    id: str
    parent: str | None
    type: str
    name: str
    start: float          # seconds from the trace's earliest startTime
    end: float
    level: str
    status: str | None
    layer: str
    meta: dict
    raw: dict
    depth: int = 0

    @property
    def dur(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class Trace:
    label: str
    file: str
    raw: dict
    nodes: list[Node]
    by_id: dict[str, Node]
    children: dict[str | None, list[Node]]   # None holds the roots
    total: float

    def roots(self) -> list[Node]:
        return list(self.children.get(None, []))


def trace_label(stem: str, n: int, count: int) -> str:
    """The label of a file's n-th trace (from 1), of `count`: the file's stem for its only trace, `stem#n` for each of
    several. digest.md writes it so, and `digest --trace` and `show --trace` take it."""
    return stem if count == 1 else f"{stem}#{n}"


def holds_label(stem: str, label: str) -> bool:
    """Whether a file of this stem may give one of its traces the label `label`, as trace_label gives them: its stem,
    for its only trace, or stem#n, for each of several. A file whose stem only starts the label (a.json for a#b, the
    only trace of a#b.json) holds none of it."""
    numbered = NUMBERED.fullmatch(label)
    return label == stem or (numbered is not None and numbered.group(1) == stem)


def load_file(path: Path) -> list[dict]:
    """The traces in one export: a trace with its observations, a list of them, or the API's {"data": [...]}."""
    path = Path(path)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise TraceFormatError(f"{path.name}: not readable JSON ({exc})") from exc
    return load_bytes(data, path.name)


def load_bytes(data: bytes, name: str) -> list[dict]:
    """The traces in an export's bytes, read as load_file reads a file's (for a reader that checks the bytes first):
    `name` names the file in a TraceFormatError."""
    try:
        # UTF-8, a byte-order mark allowed; NaN and Infinity aren't JSON.
        parsed = json.loads(data.decode("utf-8-sig"), parse_constant=_not_json)
    except ValueError as exc:
        raise TraceFormatError(f"{name}: not readable JSON ({exc})") from exc
    items = parsed["data"] if isinstance(parsed, dict) and isinstance(parsed.get("data"), list) else parsed
    items = items if isinstance(items, list) else [items]
    for item in items:
        observations = item.get("observations") if isinstance(item, dict) else None
        if not isinstance(observations, list) or not observations:
            raise TraceFormatError(f"{name}: a trace without observations; export each trace with its observations")
        if not all(isinstance(o, dict) for o in observations):
            raise TraceFormatError(f"{name}: the observations are ids, not objects; export them included")
    if not items:
        raise TraceFormatError(f"{name}: no traces with observations")
    return items


def layer_of(type_: str, name: str, meta: dict, in_graph: bool = False) -> str:
    """A CHAIN or AGENT is the framework's only inside a graph or when it carries LangChain metadata; a harness that
    types its own spans AGENT or CHAIN stays harness, and names like `model` mean nothing outside a graph."""
    node = str(meta.get("langgraph_node") or "")
    if type_ == "GENERATION":
        return "llm"
    if type_ == "TOOL":
        return "tool"
    if type_ in ("RETRIEVER", "EMBEDDING"):
        return "retrieval"
    if MIDDLEWARE.match(name) or "Middleware." in node:
        return "middleware"
    framework = type_ in ("CHAIN", "AGENT") and (in_graph or any(k in meta for k in LANGCHAIN_KEYS))
    if node in MODEL_NODES or (framework and name in MODEL_NODES):
        return "model"
    if node in TOOL_NODES or (framework and name in TOOL_NODES):
        return "tools"
    if name == "LangGraph" or (meta.get("is_langchain_root") and not node):
        return "graph"
    return "graph-node" if framework else "harness"


def as_dict(value) -> dict:
    """A metadata or input value as a dict: JSON strings are parsed; anything else that isn't a dict is {}."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _not_json(name: str):
    raise ValueError(f"{name} isn't JSON")


# The timestamps a Langfuse export writes: a date, or a date and a time to the minute or finer, with a zone or none.
# fromisoformat alone reads many more (week dates, compact forms, an hour alone, 24:00), which an export never writes.
TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ](?:[01]\d|2[0-3]):[0-5]\d(?::[0-5]\d(?:\.\d+)?)?"
                       r"(?:Z|[+-](?:[01]\d|2[0-3]):?[0-5]\d)?)?", re.ASCII)


def parse_time(value) -> datetime | None:
    if not isinstance(value, str) or not TIMESTAMP.fullmatch(value):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)     # a time without a zone is UTC


def normalize(raw: dict, label: str, file: str) -> Trace:
    observations = raw.get("observations") or []
    starts = [t for o in observations if (t := parse_time(o.get("startTime")))]
    if not starts:
        raise TraceFormatError(f"{label}: no observation has a startTime")
    t0 = min(starts)
    nodes = []
    for o in observations:
        parent = o.get("parentObservationId")
        if parent is not None and not isinstance(parent, str):
            raise TraceFormatError(f"{label}: an observation's parentObservationId is a {type(parent).__name__}, not an "
                                   "observation's id: export the trace as Langfuse writes it")
        started = parse_time(o.get("startTime")) or t0
        ended = parse_time(o.get("endTime"))
        start = (started - t0).total_seconds()
        end = max(start, (ended - t0).total_seconds()) if ended else start
        meta = as_dict(o.get("metadata"))
        type_ = str(o.get("type") or "SPAN").upper()
        name = str(o.get("name") or "")
        nodes.append(Node(id=str(o.get("id")), parent=parent, type=type_, name=name,
                          start=start, end=end, level=str(o.get("level") or "DEFAULT"), status=o.get("statusMessage"),
                          layer="", meta=meta, raw=o))
    by_id = {n.id: n for n in nodes}
    children: dict[str | None, list[Node]] = defaultdict(list)
    for n in nodes:
        children[n.parent if n.parent in by_id and n.parent != n.id else None].append(n)
    for kids in children.values():
        kids.sort(key=lambda n: (n.start, n.end))
    _set_depths(children)
    _set_layers(nodes, children)
    return Trace(label=label, file=file, raw=raw, nodes=nodes, by_id=by_id, children=dict(children),
                 total=max(n.end for n in nodes))


def _set_layers(nodes: list[Node], children: dict) -> None:
    """Layers from the roots down, so a node knows whether it sits inside a graph."""
    stack = [(root, False) for root in children.get(None, [])]
    while stack:
        node, in_graph = stack.pop()
        if node.layer:
            continue
        node.layer = layer_of(node.type, node.name, node.meta, in_graph)
        stack.extend((child, in_graph or node.layer == "graph") for child in children.get(node.id, []))
    for node in nodes:                     # members of a parent cycle
        node.layer = node.layer or layer_of(node.type, node.name, node.meta)


def _set_depths(children: dict) -> None:
    """Depth from the roots; a node in a parent cycle (unreachable from a root) keeps depth 0."""
    seen: set[str] = set()
    stack = [(root, 0) for root in children.get(None, [])]
    while stack:
        node, depth = stack.pop()
        if node.id in seen:
            continue
        seen.add(node.id)
        node.depth = depth
        stack.extend((child, depth + 1) for child in children.get(node.id, []))
