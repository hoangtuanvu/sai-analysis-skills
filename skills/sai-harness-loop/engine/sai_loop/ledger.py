"""ledger.jsonl: what the engine vouches for, append-only and chained.

A summary counts only if `sai-loop summarize` wrote it for this run, from a job folder it read, and it has not changed since: the
ledger holds its sha256, the fingerprint of the job it was made from, the agent folder as the job ran it, the runner's model and
endpoint, the task content Harbor hashed, and the coverage of every task by every attempt the rules registered. compare and final
accept no other summary. A compare record is recorded here too, with its hash, so that accept can tell one that was edited.

One JSON object a line, oldest first. Each line names the hash of the line before it (`prev`), so an entry that was changed, taken
out or put in is found by `verify-frozen`, which also holds each decision's recorded head to the chain, so a ledger cut short is
found as well. Entry 0 is `init`'s. It holds hashes, names and numbers, never a task's text.
"""
from __future__ import annotations

import hashlib
import json

from .workspace import Run, atomic_write, now_iso

LEDGER_FILE = "ledger.jsonl"


def _text(entry: dict) -> str:
    return json.dumps(entry, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def genesis(created: str, **fields: object) -> str:
    """Entry 0, which `init` writes: the line that starts the chain."""
    return _text({"n": 0, "at": created, "kind": "init", "prev": None, **fields}) + "\n"


def line_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _lines(run: Run) -> list[str]:
    path = run.root / LEDGER_FILE
    return path.read_text(encoding="utf-8").splitlines() if path.is_file() else []


def entries(run: Run) -> list[dict]:
    """Every entry; ValueError where a line isn't a JSON object."""
    found = [json.loads(line) for line in _lines(run)]
    if not all(isinstance(entry, dict) for entry in found):
        raise ValueError("an entry isn't an object")
    return found


def head(run: Run) -> str | None:
    """The hash of the last line: what a decision records, to show the ledger it saw."""
    lines = _lines(run)
    return line_sha256(lines[-1]) if lines else None


def hashes(run: Run) -> set[str]:
    return {line_sha256(line) for line in _lines(run)}


def append(run: Run, kind: str, **fields: object) -> dict:
    """Add an entry, chained to the last. The file is replaced whole, so an interrupted write leaves the ledger as it was."""
    lines = _lines(run)
    entry = {"n": len(lines), "at": now_iso(), "kind": kind, "prev": line_sha256(lines[-1]) if lines else None, **fields}
    atomic_write(run.root / LEDGER_FILE, "".join(f"{line}\n" for line in [*lines, _text(entry)]))
    return entry


def problem(run: Run) -> str | None:
    """What is wrong with the ledger, or None: it is there, every line is an entry numbered in order, and each names the line
    before it."""
    path = run.root / LEDGER_FILE
    if not path.is_file():
        return "missing"
    lines = _lines(run)
    if not lines:
        return "empty"
    previous = None
    for number, line in enumerate(lines):
        try:
            entry = json.loads(line)
        except ValueError:
            return f"broken at entry {number}: not JSON"
        if not isinstance(entry, dict) or entry.get("n") != number or entry.get("prev") != previous:
            return f"broken at entry {number}"
        previous = line_sha256(line)
    return None


def summary_entry(run: Run, sha256: str) -> dict | None:
    """The `summary` entry for a summary file of this hash, or None: no entry, no summary."""
    found = [entry for entry in entries(run) if entry.get("kind") == "summary" and entry.get("summary_sha256") == sha256]
    return found[-1] if found else None


def latest(run: Run, kind: str, **where: object) -> dict | None:
    """The newest entry of a kind whose fields are those in `where`."""
    for entry in reversed(entries(run)):
        if entry.get("kind") == kind and all(entry.get(key) == value for key, value in where.items()):
            return entry
    return None


def count(run: Run, kind: str, **where: object) -> int:
    """How many entries of a kind have the fields in `where`: how many times a candidate was compared, for one."""
    return sum(1 for entry in entries(run) if entry.get("kind") == kind and all(entry.get(key) == value for key, value in where.items()))
