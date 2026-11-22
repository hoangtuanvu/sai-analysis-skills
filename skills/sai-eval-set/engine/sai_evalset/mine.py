"""mine: Langfuse trace exports into masked turn and session candidates, and a summary of counts only.

Each export is hashed in one streamed pass, then read in a second that checks the hash again. An export mined before
with the same bytes and the same settings is skipped. With other settings (the plan's evidence tools and id pattern, say)
its turns are mined again, and with other bytes it is refused: the set never mixes two versions of one file.
candidates/mined.jsonl is written whole each time, with the sessions rebuilt across every export, so the same exports
mined in any order give the same file.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .corpus import corpus_digest, load_corpus_map
from .limits import MAX_TRACES_DEFAULT, SOURCES_LISTED
from .load import TraceFormatError, normalize
from .model import Plan
from .read import HashingReader, ReadStats, iter_traces
from .refusals import Refusal
from .turns import TurnContext, sessions_of, turn_of
from .workspace import Workspace, dumps_jsonl

MINED = "candidates/mined.jsonl"
SUMMARY = "mine.md"
FLAGS = ("clean", "unaccented", "web_search", "drafting", "failed", "context", "attachment")
CANDIDATE_FORMAT = 2              # 2: tool results kept, ids hashed, evidence read from arguments too


@dataclass
class MineReport:
    added: list[str] = field(default_factory=list)
    already: list[str] = field(default_factory=list)
    traces: int = 0
    skipped: Counter = field(default_factory=Counter)
    turns: int = 0
    sessions: int = 0
    stopped_at: int | None = None


def settings_of(plan: Plan | None) -> dict:
    """What mining reads from the plan, or the defaults while plan.yaml isn't valid."""
    if plan is None:
        return {"defaults": True, "evidence_tools": [], "id_pattern": None, "web_tools": ["web_search"],
                "drafting_tools": [], "max_verbatim_user_chars": 400}
    return {"defaults": False, "evidence_tools": list(plan.evidence_tools), "id_pattern": plan.evidence_id_pattern,
            "web_tools": list(plan.web_tools), "drafting_tools": list(plan.drafting_tools),
            "max_verbatim_user_chars": plan.max_verbatim_user_chars}


def _sha256(path: Path) -> tuple[str, int]:
    sha, size = hashlib.sha256(), 0
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            sha.update(chunk)
            size += len(chunk)
    return sha.hexdigest(), size


def load_mined(ws: Workspace) -> list[dict]:
    path = ws.root / MINED
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mine(ws: Workspace, files: list[Path], *, max_traces: int = MAX_TRACES_DEFAULT) -> MineReport:
    plan, _ = ws.plan()
    settings = {**settings_of(plan), "hide": ws.hide_digest(),      # a name added to privacy.yaml, a new corpus map,
                "corpus": corpus_digest(ws), "format": CANDIDATE_FORMAT}   # or a new candidate shape reads the file again
    masker = ws.masker()
    ctx = TurnContext(source="", masker=masker, pack=ws.pack, evidence_tools=tuple(settings["evidence_tools"]),
                      id_pattern=re.compile(settings["id_pattern"]) if settings["id_pattern"] else None,
                      web_tools=tuple(settings["web_tools"]), drafting_tools=tuple(settings["drafting_tools"]),
                      max_verbatim_user_chars=settings["max_verbatim_user_chars"], corpus=load_corpus_map(ws))
    turns = {r["id"]: r for r in load_mined(ws) if r["kind"] == "turn"}
    report = MineReport()
    read_so_far = 0
    for given in files:
        path = Path(os.path.abspath(given))
        found = masker.find(path.stem.replace("_", " "))
        if found:
            raise Refusal("name-personal", what="a file's name", kinds=", ".join(sorted({k for k, _ in found})))
        sha, size = _sha256(path)
        pinned = next((s for s in ws.data["sources"] if s["path"] == str(path)), None)
        if pinned is not None:
            if pinned["sha256"] != sha:
                raise Refusal("source-changed", name=pinned["name"], sid=pinned["id"])
            if pinned.get("settings") == settings and pinned.get("complete", True):
                report.already.append(path.name)
                continue
        if report.stopped_at is not None:
            break
        entry, _ = ws.add_source(path, kind="traces", sha256=sha, size=size, extra={"settings": settings})
        source_ctx = TurnContext(**{**ctx.__dict__, "source": entry["id"]})
        stats = ReadStats()
        new: dict[str, dict] = {}
        with open(path, "rb") as handle:
            reader = HashingReader(handle)
            for n, raw in enumerate(iter_traces(path.name, reader, stats), 1):
                if read_so_far >= max_traces:
                    report.stopped_at = max_traces
                    break
                read_so_far += 1
                try:
                    trace = normalize(raw, str(raw.get("id") or f"{path.stem}#{n}"), path.name)
                except TraceFormatError:
                    stats.skipped["bad-trace"] += 1
                    continue
                turn = turn_of(trace, source_ctx)
                if isinstance(turn, str):
                    stats.skipped[turn] += 1
                elif turn["id"] not in new:
                    new[turn["id"]] = turn
            reader.drain()
        if reader.hexdigest() != sha:
            raise Refusal("source-changed", name=path.name, sid=entry["id"])
        turns = {tid: t for tid, t in turns.items() if t["source"] != entry["id"]}
        for tid, turn in new.items():
            turns.setdefault(tid, turn)
        entry.update(traces=stats.traces, turns=len(new), skipped=dict(sorted(stats.skipped.items())),
                     complete=report.stopped_at is None)       # a file cut short is mined again next time
        report.added.append(path.name)
        report.traces += stats.traces
        report.skipped.update(stats.skipped)
    ordered = sorted(turns.values(), key=lambda t: (t["source"], t.get("asked_on") or "", t["id"]))
    sessions = sessions_of(ordered)
    ws.write_derived(MINED, dumps_jsonl(ordered + sessions))
    report.turns, report.sessions = len(ordered), len(sessions)
    ws.write_derived(SUMMARY, _summary(ws, ordered, sessions, settings, report).encode("utf-8"))   # pinned, as the
    ws.save()                                                                                     # candidates are
    return report


def _summary(ws: Workspace, turns: list[dict], sessions: list[dict], settings: dict, report: MineReport) -> str:
    masker = ws.masker()
    sources = [s for s in ws.data["sources"] if s["kind"] == "traces"]
    lines = ["# Mined turns", "",
             f"Settings: evidence tools {', '.join(settings['evidence_tools']) or 'none'}; id pattern "
             f"{'set' if settings['id_pattern'] else 'none (the pack finds citations)'}; web tools "
             f"{', '.join(settings['web_tools']) or 'none'}; drafting tools {', '.join(settings['drafting_tools']) or 'none'}"
             f"; a user's words are used as they are up to {settings['max_verbatim_user_chars']} characters.", ""]
    if settings["defaults"]:
        lines += ["These are the defaults: plan.yaml isn't valid yet. Mine again once it is.", ""]
    lines += ["| source | file | sha256 | traces | turns | skipped |", "|---|---|---|---|---|---|"]
    for s in sources[:SOURCES_LISTED]:
        skipped = ", ".join(f"{reason} {n}" for reason, n in (s.get("skipped") or {}).items()) or "none"
        lines.append(f"| {s['id']} | {masker.mask(s['name'])} | {s['sha256'][:12]} | {s.get('traces', 0)} | "
                     f"{s.get('turns', 0)} | {skipped} |")
    if len(sources) > SOURCES_LISTED:
        lines.append(f"and {len(sources) - SOURCES_LISTED} more sources: set.json lists every one.")
    by_k = Counter(min(t["k"], 5) for t in turns)
    flags = Counter(flag for t in turns for flag in t["flags"])
    masks = Counter()
    for t in turns:
        masks.update(t["masks"])
    tools = Counter(tool["name"] for t in turns for tool in t["tools"])
    documents = [d for t in turns for d in t["user"].get("documents") or []]
    lines += ["",
              f"Turns: {len(turns)} in {len(sessions)} sessions ({sum(s['complete'] for s in sessions)} complete). "
              "By turn: " + ", ".join(f"k={k}{'+' if k == 5 else ''} {by_k[k]}" for k in range(1, 6)) + ".",
              "Flags: " + ", ".join(f"{flag} {flags[flag]}" for flag in FLAGS) + ".",
              *(["Context and attachment: the user's words came after documents the user selected or attached (the "
                 "turn's user.context holds that block, masked); sample draws these turns once inputs/corpus_map.csv "
                 "names each of their documents.",
                 f"Documents: {sum(bool(t['user'].get('documents')) for t in turns)} turns rest on documents the user "
                 f"selected or attached; {sum(bool(d['ref']) for d in documents)} of {len(documents)} documents named "
                 "in the corpus map."] if flags["context"] or flags["attachment"] else []),
              "Masked: " + (", ".join(f"{kind} {n}" for kind, n in sorted(masks.items())) or "nothing") + ".",
              "Tools seen: " + (", ".join(f"{masker.mask(name)} {n}" for name, n in sorted(tools.items())) or "none") + ".",
              f"Evidence: {sum(bool(t['retrieved']) for t in turns)} turns with retrieved ids, "
              f"{sum(bool(t['cited']) for t in turns)} with cited ids.",
              *[f"Evidence tools: {name} {len(calls)} calls, {sum(c['evidence']['kept'] > 0 for c in calls)} with ids "
                f"kept, {sum(c['evidence']['dropped'] for c in calls)} ids dropped (neither a reference nor in the corpus "
                "map)." for name in settings["evidence_tools"]
                if (calls := [tool for t in turns for tool in t["tools"] if tool["name"] == name and "evidence" in tool])]]
    if report.skipped:
        lines.append("Skipped this run: " + ", ".join(f"{reason} {n}" for reason, n in sorted(report.skipped.items()))
                     + ".")
    if report.stopped_at is not None:
        lines.append(f"Mining stopped at {report.stopped_at} traces (--max-traces): the rest of the files weren't read.")
    lines += ["", "Next: `sai-evalset list <set> --kind turn` pages the turns, and `show <set> <id>` shows one.", ""]
    return "\n".join(lines)
