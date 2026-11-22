"""One trace, one turn: what `mine` keeps of each trace, masked.

A Langfuse trace of a chat agent holds one turn: the user's message and everything the agent did to answer it.
- **k:** Deep Agents and similar harnesses send the whole conversation in every model call, so the turn's place in its
  session is read from the call holding the most messages: the number of user messages in it.
- **The user's text** is the last of them, with the timestamp a harness puts before it removed.
- **The answer** is the text of the last model call that made no tool call.
- **The tool calls** are those after the user's message, each marked failed when its result reads as an error.
- **Evidence ids** come from the results of the plan's evidence tools (by the plan's id pattern, else the pack's
  citation finder); **cited ids** come from the answer.

Raw user and session ids are never kept: the session is a hash.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from zoneinfo import ZoneInfo

from .calls import _descendants, call_messages, messages_of, messages_source, outer_generations, output_text, usage_of
from .corpus import CorpusMap, name_key
from .limits import ANSWER_MAX_CHARS, TOOL_ARGS_MAX_CHARS, TOOL_RESULT_MAX_CHARS, USER_MAX_CHARS
from .load import Node, Trace, parse_time
from .masking import Masker, _letters
from .packs import Pack, RefError
from .text import STAMP, TOOL_ERROR, text_of

SKIPPED = ("no-user-message", "no-generation")


@dataclass(frozen=True)
class TurnContext:
    source: str
    masker: Masker
    pack: Pack
    evidence_tools: tuple[str, ...]
    id_pattern: re.Pattern[str] | None
    web_tools: tuple[str, ...]
    drafting_tools: tuple[str, ...]
    max_verbatim_user_chars: int
    corpus: CorpusMap | None = None          # names the documents a turn rests on, when the team gave one


def short_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _unstamp(text: str) -> str:
    text = (text or "").strip()
    return STAMP.sub("", text, count=1).strip() if STAMP.match(text) else text


# What a harness writes before the user's stamped words: the documents the user selected in a project, and the files the
# user attached. The words are the question; the block is kept apart, as a case would need those documents.
HARNESS_BLOCKS = (
    ("context", re.compile(r"\s*<context>.*?</context>", re.DOTALL)),
    ("attachment", re.compile(r"\s*\[media attached: \d+ files?\][^\n]*\n?"
                              r"(?:\s*\[media attached \d+/\d+\][^\n]*\n?(?:[A-Za-z_]+: [^\n]*\n?)*)*")),
)


_DOCUMENT_LINES = (("selected", re.compile(r"\s*-\s*name:\s*(.+?)\s*")),       # a context block's selected_documents
                   ("attached", re.compile(r"\s*file_name:\s*(.+?)\s*")))     # an attachment block's files


def documents_in(block: str) -> list[tuple[str, str]]:
    """(role, name as written) of each document a harness block names, in order, each once."""
    found: list[tuple[str, str]] = []
    for line in block.splitlines():
        for role, pattern in _DOCUMENT_LINES:
            if match := pattern.fullmatch(line):
                name = match.group(1).strip().strip("\"'").strip()
                if name and (role, name) not in found:
                    found.append((role, name))
    return found


def _document(role: str, name: str, ctx: TurnContext) -> dict:
    row = ctx.corpus.by_name(name_key(name, ctx.pack)) if ctx.corpus is not None else None
    return {"role": role, "name": unicodedata.normalize("NFC", ctx.masker.mask(name)), "ref": row.ref if row else None}


def _unwrapped(text: str) -> tuple[str, str, tuple[str, ...]]:
    """(the user's words, the harness blocks before them, their kinds): blocks come off the front, then the stamp."""
    text, blocks, kinds = (text or "").strip(), [], []
    while True:
        for kind, pattern in HARNESS_BLOCKS:
            if match := pattern.match(text):
                blocks.append(match.group(0).strip())
                kinds.append(kind)
                text = text[match.end():].lstrip()
                break
        else:
            break
    return _unstamp(text), "\n".join(blocks), tuple(dict.fromkeys(kinds))


def _chain(trace: Trace, generation: Node) -> list[Node]:
    nested = sorted((d for d in _descendants(trace, generation) if d.type == "GENERATION"),
                    key=lambda n: (n.depth, n.start))
    return [generation, *nested]


def _output(trace: Trace, generation: Node):
    for node in reversed(_chain(trace, generation)):
        if node.raw.get("output") is not None:
            return node.raw["output"]
    return None


def _prompt_tokens(trace: Trace, generation: Node) -> int | None:
    counted = [n for n in _chain(trace, generation) if any(usage_of(n))]
    return usage_of(counted[-1])[0] if counted else None


def _text(value) -> str:
    text = text_of(value) if value not in (None, "", {}) else ""
    return "" if text in ("{}", "null", "[]") else text


def _asked(value) -> str:
    """The user's words in a trace's input, when no model call holds them: the last user message the input holds, or
    the text it carries (`{"input": "..."}`); never the input dumped, as a background call's input is its own prompt."""
    msgs, _ = messages_of(value) if isinstance(value, (dict, list)) else ([], [])
    if msgs:
        users = [m for m in msgs if m.role == "user"]
        return users[-1].text if users else ""
    text = _text(value)
    return "" if text.lstrip().startswith(("{", "[")) else text


def _calls(msgs: list, last_calls: list[tuple[str, str]], trace: Trace) -> list[tuple[str, str, str | None]]:
    """(name, arguments, result) of each tool call the turn made: in the messages after the user's, then any the last
    model call made that no message answers; from the TOOL spans when the messages hold none."""
    users = [i for i, m in enumerate(msgs) if m.role == "user"]
    after = msgs[users[-1] + 1:] if users else msgs
    results = {m.call_id: (m.decoded or m.text) for m in after if m.role == "tool" and m.call_id}
    calls: list[tuple[str, str, str | None]] = []
    for m in after:
        if m.role == "assistant":
            ids = list(m.tool_call_ids) + [None] * (len(m.tool_calls) - len(m.tool_call_ids))
            calls += [(name, args, results.get(cid) if cid else None) for (name, args), cid in zip(m.tool_calls, ids)]
    calls += [(name, args, None) for name, args in last_calls]
    if not calls:
        calls = [(n.name, json.dumps(n.raw.get("input"), ensure_ascii=False, default=str), _text(n.raw.get("output")))
                 for n in trace.nodes if n.type == "TOOL"]
    return calls


def _stored(text: str, masker: Masker, most: int) -> str:
    """A text as a candidate stores it: masked, NFC in every pack (M1), cut."""
    return unicodedata.normalize("NFC", masker.mask(text))[:most]


def stored_id(value: str, masker: Masker) -> str:
    """A trace's or observation's id as stored: as exported, or a hash when the masker finds personal data in it (M5)."""
    return f"h-{short_hash(value)}" if masker.find(value) else value


def _as_ref(found: str, ctx: TurnContext) -> str | None:
    """An id found in an evidence tool's call as a reference: one the pack reads as written, or the ref of the corpus
    map's row holding it as a corpus id or as a file name (a path's last part); else None."""
    if ctx.masker.find(found):
        return None
    try:
        ctx.pack.parse_ref(found)
        return found
    except RefError:
        pass
    if ctx.corpus is None:
        return None
    row = (ctx.corpus.by_corpus_id(found)
           or ctx.corpus.by_name(name_key(found.rstrip("/").rsplit("/", 1)[-1], ctx.pack)))
    return row.ref if row else None


def evidence_ids(args: str, result: str | None, ctx: TurnContext) -> tuple[list[str], int]:
    """(refs kept, ids dropped) of an evidence tool's call that returned: its arguments and its result are read, each
    id the whole match of the plan's id_pattern (capture groups aside; a match running on into a letter or digit is
    dropped, cut short), or with none the pack's citations."""
    kept: list[str] = []
    dropped = 0
    for text in (args, result or ""):
        text = _letters(text)
        if ctx.id_pattern:                       # a match that stops inside an id ("31/2099/QH" of "31/2099/QH99")
            found = []
            for match in ctx.id_pattern.finditer(text):
                if text[match.end():match.end() + 1].isalnum():
                    dropped += 1
                else:
                    found.append(match.group(0))
        else:
            found = ctx.pack.refs_in_text(text)
        for each in found:
            ref = _as_ref(each, ctx)
            if ref is None:
                dropped += 1
            elif ref not in kept:
                kept.append(ref)
    return kept, dropped


def _unique(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(items))


@dataclass
class Parts:
    """A turn's raw parts, unmasked: never stored or printed as they are."""
    generations: list[Node]
    fullest: Node
    users: list
    user: str
    answer: str | None
    answer_at: str | None
    calls: list[tuple[str, str, str | None]]
    harness: str = ""                        # the blocks a harness wrote before the user's words
    harness_kinds: tuple[str, ...] = ()      # "context" (documents selected), "attachment" (files attached)


def parts_of(trace: Trace) -> Parts | str:
    """The raw parts of a trace's turn, or why it has none: what turn_of masks, and `show --part` reads again."""
    generations = outer_generations(trace)
    if not generations:
        return "no-generation"
    fullest, fullest_msgs = generations[0], []
    for generation in generations:
        msgs, _ = call_messages(trace, generation.id)
        if len(msgs) >= len(fullest_msgs):
            fullest, fullest_msgs = generation, msgs
    users = [m for m in fullest_msgs if m.role == "user"]
    user_raw, harness, harness_kinds = _unwrapped(users[-1].text if users else _asked(trace.raw.get("input")))
    if not user_raw:
        return "no-user-message"
    answer_raw, answer_at = None, None
    for generation in reversed(generations):
        made, text = output_text(_output(trace, generation))
        if text.strip() and not made:
            answer_raw, answer_at = text, generation.id
            break
    if answer_raw is None:
        answer_raw = _text(trace.raw.get("output")) or None
    last_made, _ = output_text(_output(trace, generations[-1]))
    return Parts(generations, fullest, users, user_raw, answer_raw, answer_at, _calls(fullest_msgs, last_made, trace),
                 harness, harness_kinds)


def turn_of(trace: Trace, ctx: TurnContext) -> dict | str:
    """The turn candidate of a trace, masked; or why it has none ("no-user-message", "no-generation")."""
    parts = parts_of(trace)
    if isinstance(parts, str):
        return parts
    generations, fullest, users = parts.generations, parts.fullest, parts.users
    user_raw, answer_raw, answer_at, calls = parts.user, parts.answer, parts.answer_at, parts.calls
    oks = [result is not None and not TOOL_ERROR.search(result) for _, _, result in calls]
    names = [name for name, _, _ in calls]
    masker = ctx.masker
    flags = set(parts.harness_kinds)                 # the words rest on documents the user selected or attached
    if any(name in ctx.web_tools for name in names):
        flags.add("web_search")
    if any(name in ctx.drafting_tools for name in names):
        flags.add("drafting")
    if not all(oks) or any(node.level == "ERROR" for node in trace.nodes):
        flags.add("failed")
    if ctx.pack.unaccented(user_raw):
        flags.add("unaccented")
    if masker.clean(user_raw) and len(user_raw) <= ctx.max_verbatim_user_chars:
        flags.add("clean")
    observation = messages_source(trace, fullest.id) or fullest.id
    trace_id = str(trace.raw.get("id") or trace.label)
    stamp = parse_time(trace.raw.get("timestamp"))
    session = trace.raw.get("sessionId")
    prompts = [p for g in generations if (p := _prompt_tokens(trace, g)) is not None]
    user = {"text": _stored(user_raw, masker, USER_MAX_CHARS), "chars": len(user_raw)}
    if parts.harness:
        user["context"] = _stored(parts.harness, masker, USER_MAX_CHARS)
        if found := documents_in(parts.harness):
            user["documents"] = [_document(role, name, ctx) for role, name in found]
    tools, retrieved = [], []
    for (name, args, result), ok in zip(calls, oks):
        tool = {"name": name, "args": _stored(args, masker, TOOL_ARGS_MAX_CHARS), "ok": ok,
                "result": None if result is None else _stored(result, masker, TOOL_RESULT_MAX_CHARS),
                "result_chars": len(result or ""), "args_chars": len(args)}
        if name in ctx.evidence_tools and ok:      # a failed call's ids were asked for, never retrieved
            kept, dropped = evidence_ids(args, result, ctx)
            tool["evidence"] = {"kept": len(kept), "dropped": dropped}
            retrieved += kept
        tools.append(tool)
    return {
        "id": "t-" + short_hash(f"{trace_id}\n{observation}"),
        "kind": "turn",
        "source": ctx.source,
        "trace": stored_id(trace_id, masker),
        "observation": stored_id(observation, masker),
        "path": users[-1].text_path if users else None,
        "session": short_hash(str(session)) if session else None,
        "k": max(1, len(users)),
        "asked_on": stamp.astimezone(ZoneInfo(ctx.pack.timezone)).date().isoformat() if stamp else None,
        "user": user,
        "answer": None if answer_raw is None else {"text": _stored(answer_raw, masker, ANSWER_MAX_CHARS),
                                                   "chars": len(answer_raw), "observation": answer_at},
        "tools": tools,
        "retrieved": _unique(retrieved),
        "cited": _unique(ctx.pack.refs_in_text(answer_raw or "")),
        "prompt_tokens_max": max(prompts) if prompts else None,
        "flags": sorted(flags),
        "masks": masker.scan({"user": user_raw, "context": parts.harness, "answer": answer_raw or "",
                              "args": [args for _, args, _ in calls], "results": [r or "" for _, _, r in calls]}),
    }


def sessions_of(turns: Iterable[dict]) -> list[dict]:
    """The sessions the turns make, each turn once (the same k and text, exported twice, is one), in the order of k."""
    by_session: dict[str, list[dict]] = {}
    for turn in turns:
        if turn.get("session"):
            by_session.setdefault(turn["session"], []).append(turn)
    sessions = []
    for key, members in sorted(by_session.items()):
        members.sort(key=lambda t: (t["k"], t.get("asked_on") or "", t["id"]))
        seen: set[tuple[int, str]] = set()
        kept = []
        for turn in members:
            mark = (turn["k"], turn["user"]["text"])
            if mark not in seen:
                seen.add(mark)
                kept.append(turn)
        ks = [turn["k"] for turn in kept]
        sessions.append({"id": f"s-{key}", "kind": "session", "session": key, "turns": [t["id"] for t in kept],
                         "ks": ks, "complete": ks == list(range(1, max(ks) + 1))})
    return sessions
