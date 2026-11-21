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
from collections.abc import Iterable
from dataclasses import dataclass
from zoneinfo import ZoneInfo

from .calls import _descendants, call_messages, messages_of, messages_source, outer_generations, output_text, usage_of
from .limits import ANSWER_MAX_CHARS, TOOL_ARGS_MAX_CHARS, USER_MAX_CHARS
from .load import Node, Trace, parse_time
from .masking import Masker
from .packs import Pack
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


def _found(text: str, ctx: TurnContext) -> list[str]:
    refs = [m.group(0) for m in ctx.id_pattern.finditer(text)] if ctx.id_pattern else ctx.pack.refs_in_text(text)
    return [ref for ref in refs if not ctx.masker.find(ref)]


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
    user = {"text": masker.mask(user_raw)[:USER_MAX_CHARS], "chars": len(user_raw)}
    if parts.harness:
        user["context"] = masker.mask(parts.harness)[:USER_MAX_CHARS]
    return {
        "id": "t-" + short_hash(f"{trace_id}\n{observation}"),
        "kind": "turn",
        "source": ctx.source,
        "trace": trace_id,
        "observation": observation,
        "path": users[-1].text_path if users else None,
        "session": short_hash(str(session)) if session else None,
        "k": max(1, len(users)),
        "asked_on": stamp.astimezone(ZoneInfo(ctx.pack.timezone)).date().isoformat() if stamp else None,
        "user": user,
        "answer": None if answer_raw is None else {"text": masker.mask(answer_raw)[:ANSWER_MAX_CHARS],
                                                   "chars": len(answer_raw), "observation": answer_at},
        "tools": [{"name": name, "args": masker.mask(args)[:TOOL_ARGS_MAX_CHARS], "ok": ok}
                  for (name, args, _), ok in zip(calls, oks)],
        "retrieved": _unique(ref for name, _, result in calls if name in ctx.evidence_tools and result
                             for ref in _found(result, ctx)),
        "cited": _unique(ctx.pack.refs_in_text(answer_raw or "")),
        "prompt_tokens_max": max(prompts) if prompts else None,
        "flags": sorted(flags),
        "masks": masker.scan({"user": user_raw, "context": parts.harness, "answer": answer_raw or "",
                              "args": [args for _, args, _ in calls]}),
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
