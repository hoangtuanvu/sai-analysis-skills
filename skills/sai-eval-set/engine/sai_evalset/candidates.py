"""The candidates mine and import wrote, as the agent pages and reads them.

`list` prints one masked line per candidate, filtered, seeded when sampled, a page at a time. `show` prints one
candidate's stored record whole, a session's turns, or a built case. With `--part`, it re-reads one part of a turn (its
whole answer, or one tool result) from the pinned source, masked and cut. `--max` cuts each text, marking the cut, so
a record printed as JSON still parses. A source that changed since it was mined gives
the stored record instead, and says so. Both mask what they print again with the set's masker, so a name added to
privacy.yaml is hidden before the candidates are mined again.
"""
from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterable
from pathlib import Path

from .limits import PAGE_SIZE, SHOW_MAX
from .load import TraceFormatError, normalize
from .masking import Masker, cut, mask_fields
from .read import ReadStats, iter_traces
from .refusals import Refusal
from .turns import parts_of, stored_id
from .workspace import Workspace

FILES = ("candidates/mined.jsonl", "candidates/imported.jsonl")
BUILT = "build/set.jsonl"


def _jsonl(path: Path) -> list[dict]:
    """The records of an engine-written file; a line someone broke is skipped (check reports the file as changed)."""
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and "id" in record or isinstance(record, dict) and "case_id" in record:
            records.append(record)
    return records


def load_candidates(ws: Workspace) -> dict[str, dict]:
    return {record["id"]: record for name in FILES for record in _jsonl(ws.root / name)}


def _words(record: dict) -> str:
    if record["kind"] == "turn":
        return " ".join([record["user"]["text"], (record.get("answer") or {}).get("text") or ""])
    if record["kind"] == "question":
        return " ".join([record["question"]["text"], (record.get("answer") or {}).get("text") or "",
                         record.get("topic") or ""])
    return ""


def select(records: Iterable[dict], *, kind: str | None = None, grep: str | None = None, tool: str | None = None,
           min_turns: int | None = None, clean: bool = False, fold: Callable[[str], str] = str.casefold) -> list[dict]:
    wanted = fold(grep) if grep else None
    chosen = []
    for record in records:
        if kind and record["kind"] != kind:
            continue
        if clean and "clean" not in record.get("flags", []):
            continue
        if tool and not any(t["name"] == tool for t in record.get("tools", [])):
            continue
        if min_turns and (record["kind"] != "session" or len(record["turns"]) < min_turns):
            continue
        if wanted and wanted not in fold(_words(record)):
            continue
        chosen.append(record)
    return sorted(chosen, key=lambda r: r["id"])


def sampled(records: list[dict], n: int, seed: int) -> list[dict]:
    return sorted(random.Random(seed).sample(records, min(n, len(records))), key=lambda r: r["id"])


def page_of(records: list, page: int, size: int = PAGE_SIZE) -> list:
    return records[(page - 1) * size: page * size]


def one_line(record: dict, masker: Masker | None = None) -> str:
    """One candidate on a line: its id and the engine's words as they are, its text masked (masking applies to text)."""
    said = masker.mask if masker is not None else str
    flags = f"[{','.join(record.get('flags', []))}]"
    if record["kind"] == "session":
        ks = record["ks"]
        head, text = (f"{record['id']} session {len(record['turns'])} turns k={ks[0]}..{ks[-1]} "
                      f"{'complete' if record['complete'] else 'incomplete'}"), ""
    elif record["kind"] == "turn":
        head, text = f"{record['id']} turn k={record['k']} {flags}", record["user"]["text"]
    else:
        dup = f" dup_of={record['dup_of']}" if record.get("dup_of") else ""
        head, text = f"{record['id']} question row={record['row']}{dup} {flags}", record["question"]["text"]
    line = " ".join([head, said(" ".join(text.split()))]).strip()
    return line if len(line) <= 120 else line[:119] + "…"


def printed(record: dict, masker: Masker, most: int) -> str:
    """A record as show prints it: JSON, every text masked and cut at `most` (the cut marked), the ids whole."""
    return json.dumps(mask_fields(record, masker, most), ensure_ascii=False, indent=1)


def show(ws: Workspace, ident: str, *, part: str | None = None, most: int = SHOW_MAX) -> str:
    records = load_candidates(ws)
    masker = ws.masker()
    if ident in records:
        record = records[ident]
        if record["kind"] == "session":
            return "\n".join(one_line(records[tid], masker) for tid in record["turns"] if tid in records)
        if part:
            return _part(ws, record, part, most)
        return printed(record, masker, most)
    built = {case["case_id"]: case for case in _jsonl(ws.root / BUILT)}
    if ident in built:
        return printed(built[ident], masker, most)
    raise Refusal("unknown-id", ident=ident)


def _part(ws: Workspace, record: dict, part: str, most: int) -> str:
    kind, _, number = part.partition(":")
    if record["kind"] != "turn" or kind not in ("answer", "tool-result") or (kind == "tool-result") != number.isdigit():
        raise Refusal("bad-input", name=record["id"], problem="--part names a part of a turn: answer, or tool-result:N "
                                                              "(N counts the turn's tool calls from 1)")
    masker = ws.masker()
    source = ws.source(record["source"])
    text = None
    try:
        with ws.stream_source(record["source"]) as reader:
            for n, raw in enumerate(iter_traces(source["name"], reader, ReadStats()), 1):
                label = str(raw.get("id") or f"{Path(source['name']).stem}#{n}")
                if stored_id(label, masker) != record["trace"]:
                    continue
                try:
                    parts = parts_of(normalize(raw, label, source["name"]))
                except TraceFormatError:
                    break
                if isinstance(parts, str):
                    break
                if kind == "answer":
                    text = parts.answer or ""
                elif 1 <= int(number) <= len(parts.calls):
                    text = parts.calls[int(number) - 1][2] or ""
                break
    except Refusal as refusal:
        if refusal.key != "source-changed" and ws.pin_holds(source):
            raise
        return (printed(record, ws.masker(), most) +
                "\nthe source changed since it was mined: this is the record kept then")
    if text is None:
        raise Refusal("bad-input", name=record["id"], problem=f"the turn has no {part}: `show` it to see its parts")
    return cut(ws.masker().mask(text), most)
