"""What a call's history shows (turns, steps, tools, results that were cut or evicted, errors), the anatomy of its
prompt, and where a trace's bytes go."""
from __future__ import annotations

import json
import re
from collections import Counter

from .calls import ESCAPED_KINDS, Msg, at_input
from .load import Trace
from .privacy import mask
from .tokens import Tokenizer

PREVIEW = 160
STAMP = re.compile(r"\[((?:[A-Z][a-z]{2} )?\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}[^\]]{0,24})\]\s*")
TRUNCATED = re.compile(r"\[\.\.\.\s*truncated:\s*(\d+)\s+more characters\]|\(truncated\)|\btruncated:\s*(\d+)", re.IGNORECASE)
EVICTED = re.compile(r"tool result too large|/large_tool_results/", re.IGNORECASE)
EVICTED_PATH = re.compile(r"/large_tool_results/[\w.\-/]+")
ERROR_TEXT = re.compile(r"\b[A-Z][A-Za-z]*(?:Error|Exception)\b|Traceback")
TOOL_ERROR = re.compile(r"^\s*error\b|status_code:\s*[45]\d\d|Traceback \(most recent call last\)|\"isError\":\s*true",
                        re.IGNORECASE)
ERROR_MESSAGE_MAX = 400          # a longer assistant message that mentions an error is an answer, not a failure
MARKER_WINDOW = 400              # truncation and eviction markers sit at an end of the text
READERS = {"read_file", "read", "cat", "view", "open_file"}
HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$", re.MULTILINE)
MEMORY_TAG = re.compile(r"<([\w-]*memor[\w-]*)\b[^>]*>(.*?)</\1>", re.DOTALL | re.IGNORECASE)
PROFILE = re.compile(r"^#{1,6}\s*(User Profile|Personal Information)\s*$", re.MULTILINE | re.IGNORECASE)
STATE_LAYERS = {"middleware", "graph", "graph-node"}
STATE_MIN_BYTES = 50000


def preview(text: str) -> str:
    """One line, masked, at most PREVIEW characters."""
    flat = mask(" ".join((text or "").split()))
    return flat if len(flat) <= PREVIEW else flat[: PREVIEW - 1] + "…"


def text_of(value) -> str:
    """The readable text in an input or output: the first `content` string, else the value as JSON. The digest reads
    an observation's text through this (its previews and a TOOL span's `chars_out`), and so do the checks."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("content", "text", "user_query", "input", "output"):
            inner = value.get(key)
            if isinstance(inner, str):
                return inner
            if isinstance(inner, dict):
                found = text_of(inner)
                if found:
                    return found
    return "" if value is None else json.dumps(value, ensure_ascii=False, default=str)


def _truncated(text: str) -> int | None:
    """Characters a tool said it cut (0 when it didn't say how many), or None."""
    found = TRUNCATED.search(text[-MARKER_WINDOW:])
    if not found:
        return None
    number = found.group(1) or found.group(2)
    return int(number) if number else 0


def _turn(index: int, text: str) -> dict:
    stamp = STAMP.search(text)
    said = text[stamp.end():] if stamp else text
    return {"index": index, "at": stamp.group(1) if stamp else None, "user_preview": preview(said),
            "user_chars": len(text), "steps": 0, "tool_calls": Counter(), "tool_result_chars": 0,
            "escaped_results": 0, "truncated": 0, "evicted": 0, "errors": 0}


def conversation(msgs: list[Msg]) -> dict:
    turns: list[dict] = []
    results: list[dict] = []
    errors: list[dict] = []
    calls: dict[str, tuple[str, str]] = {}
    current = None
    for m in msgs:
        if m.role == "system":
            continue
        if m.role == "user":
            current = _turn(len(turns) + 1, m.text)
            turns.append(current)
            continue
        if current is None:                       # history that starts before any user message
            current = _turn(0, "")
            turns.append(current)
        if m.role == "assistant":
            current["steps"] += 1
            for (name, args), call_id in zip(m.tool_calls, m.tool_call_ids, strict=False):
                current["tool_calls"][name] += 1
                if call_id:
                    calls[call_id] = (name, args)
            if len(m.text) < ERROR_MESSAGE_MAX and ERROR_TEXT.search(m.text):
                errors.append({"turn": current["index"], "preview": preview(m.text), **at_input(m)})
                current["errors"] += 1
            continue
        name, args = calls.get(m.call_id or "", (m.name or "?", ""))
        text = m.text
        path = EVICTED_PATH.search(text[:MARKER_WINDOW])
        result = {"turn": current["index"], "name": name, "call_id": m.call_id, "chars": len(text),
                  "decoded_chars": len(m.decoded) if m.decoded is not None else None,
                  "escaped": m.kind in ESCAPED_KINDS, "truncated_more": _truncated(text),
                  "evicted": bool(EVICTED.search(text[:MARKER_WINDOW])), "evicted_path": path.group(0) if path else None,
                  "read_back_chars": None, "error": bool(TOOL_ERROR.search(text[:MARKER_WINDOW])),
                  "args_preview": preview(args), "preview": preview(text), **at_input(m)}
        if name in READERS:
            for earlier in results:
                if earlier["evicted_path"] and earlier["evicted_path"] in args:
                    earlier["read_back_chars"] = len(text)
        results.append(result)
        current["tool_result_chars"] += len(text)
        current["escaped_results"] += result["escaped"]
        current["truncated"] += result["truncated_more"] is not None
        current["evicted"] += result["evicted"]
        current["errors"] += result["error"]
    for turn in turns:
        turn["tool_calls"] = dict(turn["tool_calls"])
    return {"turns": turns, "tool_results": results, "error_messages": errors}


def _tool_name(schema) -> str:
    if not isinstance(schema, dict):
        return "?"
    function = schema.get("function") if isinstance(schema.get("function"), dict) else {}
    return str(function.get("name") or schema.get("name") or "?")


def _long_lines(text: str) -> Counter:
    """The lines of a prompt that are long enough to be repeated on purpose, stripped and counted."""
    return Counter(line.strip() for line in text.splitlines() if len(line.strip()) >= 20)


def _in_one(holders: list[Msg]) -> dict:
    """Where a row's text sits in the input, when exactly one message holds it: over several, it has no one place."""
    return at_input(holders[0]) if len(holders) == 1 else {}


def prompt_anatomy(msgs: list[Msg], tools: list, tok: Tokenizer) -> dict:
    systems = [m for m in msgs if m.role == "system"]
    system = "\n".join(m.text for m in systems)
    heads = list(HEADING.finditer(system))
    sections = [{"title": preview(h.group(2))[:120],
                 "chars": (heads[i + 1].start() if i + 1 < len(heads) else len(system)) - h.start()}
                for i, h in enumerate(heads)]
    counts = _long_lines(system)
    by_message = [(m, _long_lines(m.text)) for m in systems]       # each system message's lines, to place a repeat
    repeated = [{"text": preview(text)[:120], "count": n, **_in_one([m for m, lines in by_message if text in lines])}
                for text, n in counts.most_common() if n >= 2]
    blocks = [{"tag": b.group(1), "chars": len(b.group(2)), **_in_one([m for m in systems if b.group(0) in m.text])}
              for b in MEMORY_TAG.finditer(system)]
    if not blocks:
        blocks = [{"tag": b.group(1), "chars": len(system) - b.start(),
                   **_in_one([m for m in systems if system[b.start():] in m.text])}
                  for b in PROFILE.finditer(system)][:1]
    rows = []
    for schema in tools:
        name = _tool_name(schema)
        parts = name.split("__")
        rows.append({"name": name, "chars": len(json.dumps(schema, ensure_ascii=False)),
                     "server": parts[1] if len(parts) >= 3 and parts[0] == "mcp" else None})
    return {"system_chars": len(system), "system_tokens": tok.count(system), "sections": sections,
            "repeated_lines": repeated, "memory_blocks": blocks, "tool_count": len(rows),
            "tool_schema_chars": len(json.dumps(tools, ensure_ascii=False)) if tools else 0,
            "tools": sorted(rows, key=lambda r: -r["chars"]),
            "servers": dict(Counter(r["server"] for r in rows if r["server"]))}


def _bytes(value) -> int:
    if value is None:
        return 0
    if isinstance(value, str):
        return len(value.encode("utf-8"))
    return len(json.dumps(value, ensure_ascii=False, default=str).encode("utf-8"))


def payload(trace: Trace) -> dict:
    """Bytes per observation (input, output, metadata), the largest ones, and graph state copied into many spans."""
    sizes = {n.id: (_bytes(n.raw.get("input")), _bytes(n.raw.get("output")), _bytes(n.raw.get("metadata")))
             for n in trace.nodes}
    by_type: Counter = Counter()
    for n in trace.nodes:
        by_type[n.type] += sum(sizes[n.id])
    total = sum(by_type.values()) + sum(_bytes(trace.raw.get(k)) for k in ("input", "output", "metadata"))
    largest = sorted(({"id": n.id, "name": n.name, "bytes": sum(sizes[n.id])} for n in trace.nodes),
                     key=lambda r: -r["bytes"])[:10]
    heavy = [n for n in trace.nodes if n.layer in STATE_LAYERS and sizes[n.id][0] >= STATE_MIN_BYTES]
    state = sum(sizes[n.id][0] for n in heavy)
    return {"total_bytes": total, "by_type": dict(by_type), "largest": largest,
            "repeated_state": {"count": len(heavy), "bytes": state, "share": round(state / total, 4) if total else 0,
                               "nodes": [n.id for n in heavy]},
            "sizes": sizes}
