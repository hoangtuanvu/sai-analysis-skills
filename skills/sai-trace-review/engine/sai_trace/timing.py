"""Where a turn's time goes: self-times, untraced gaps, and a breakdown into buckets that sum to the wall time.

The breakdown sweeps the timeline: each slice of wall time belongs to the deepest span covering it, so parallel
children are counted once and nothing is counted twice."""
from __future__ import annotations

from itertools import pairwise

from .load import Trace

GAP_MIN_S = 0.1
BUCKETS = ("model", "tools", "framework", "harness", "untraced")
BUCKET_OF = {"llm": "model", "model": "model", "tools": "tools", "tool": "tools", "retrieval": "tools",
             "middleware": "framework", "graph": "framework", "graph-node": "framework", "harness": "harness"}
PRIORITY = {"model": 0, "tools": 1, "framework": 2, "harness": 3}   # a tie between parallel spans goes to the first
EPS = 1e-6


def effective(trace: Trace) -> dict[str, tuple[float, float]]:
    """Each node's interval clipped to its parent's (clock skew), from the roots down."""
    eff: dict[str, tuple[float, float]] = {}
    stack = [(n, n.start, n.end) for n in trace.roots()]
    while stack:
        node, lo, hi = stack.pop()
        if node.id in eff:
            continue
        start = min(max(node.start, lo), hi)
        end = max(start, min(node.end, hi))
        eff[node.id] = (start, end)
        stack.extend((child, start, end) for child in trace.children.get(node.id, []))
    for node in trace.nodes:             # members of a parent cycle are unreachable from a root
        eff.setdefault(node.id, (node.start, node.end))
    return eff


def _merge(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[list[float]] = []
    for start, end in sorted(i for i in intervals if i[1] > i[0]):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(a, b) for a, b in merged]


def _uncovered(span: tuple[float, float], covers: list[tuple[float, float]]) -> list[tuple[float, float]]:
    found, cursor = [], span[0]
    for start, end in _merge(covers):
        if start > cursor:
            found.append((cursor, min(start, span[1])))
        cursor = max(cursor, end)
    if cursor < span[1]:
        found.append((cursor, span[1]))
    return [(a, b) for a, b in found if b > a]


def self_times(trace: Trace) -> dict[str, float]:
    eff = effective(trace)
    out = {}
    for node in trace.nodes:
        start, end = eff[node.id]
        covered = sum(b - a for a, b in _merge([eff[c.id] for c in trace.children.get(node.id, [])]))
        out[node.id] = max(0.0, (end - start) - covered)
    return out


def _gap_spans(trace: Trace, eff: dict, min_s: float) -> list[tuple[str, float, float]]:
    found = []
    for node in trace.nodes:
        kids = trace.children.get(node.id, [])
        if node.layer != "harness" or not kids:      # a leaf span is known work, not a gap
            continue
        for a, b in _uncovered(eff[node.id], [eff[c.id] for c in kids]):
            if b - a >= min_s - EPS:
                found.append((node.id, a, b))
    return found


def gaps(trace: Trace, min_s: float = GAP_MIN_S) -> list[dict]:
    """Stretches of a harness span that none of its children covers, longest first: time nobody traced."""
    eff = effective(trace)
    rows = [{"node": nid, "name": trace.by_id[nid].name, "start": round(a, 6), "end": round(b, 6),
             "dur": round(b - a, 6)} for nid, a, b in _gap_spans(trace, eff, min_s)]
    return sorted(rows, key=lambda g: -g["dur"])


def breakdown(trace: Trace) -> dict[str, float]:
    eff = effective(trace)
    gap_of: dict[str, list[tuple[float, float]]] = {}
    for nid, a, b in _gap_spans(trace, eff, GAP_MIN_S):
        gap_of.setdefault(nid, []).append((a, b))
    nodes = sorted((n for n in trace.nodes if eff[n.id][1] > eff[n.id][0]), key=lambda n: eff[n.id][0])
    points = sorted({0.0, trace.total, *(x for span in eff.values() for x in span)})
    parts = {bucket: 0.0 for bucket in BUCKETS}
    active: list = []
    upcoming = 0
    for a, b in pairwise(points):
        if b - a <= EPS:
            continue
        while upcoming < len(nodes) and eff[nodes[upcoming].id][0] <= a + EPS:
            active.append(nodes[upcoming])
            upcoming += 1
        active = [n for n in active if eff[n.id][1] >= b - EPS]
        if not active:
            parts["untraced"] += b - a
            continue
        best = max(active, key=lambda n: (n.depth, -PRIORITY[BUCKET_OF[n.layer]], -eff[n.id][0]))
        bucket = BUCKET_OF[best.layer]
        if bucket == "harness" and any(gs - EPS <= a and b <= ge + EPS for gs, ge in gap_of.get(best.id, [])):
            bucket = "untraced"
        parts[bucket] += b - a
    return {"total": round(trace.total, 6), **{k: round(v, 6) for k, v in parts.items()}}
