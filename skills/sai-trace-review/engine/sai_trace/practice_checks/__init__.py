"""The engine's half of holding an agent's harness up to the rulebook (practices.yaml): each mechanical or both rule's
check, run on one trace when it is digested, gives the rule a status, what it measured, and where it saw it.

- A status is `gap`, `met` or `not-seen`. A gap is only ever what the trace shows. When a check can't be sure (the
  trace doesn't hold what the rule needs, a value is in a shape it can't read, a size is too close to its line to
  tell, a tool's traceback is its own output), the rule is not-seen or met, never a gap.
- A rule scoped to a platform applies only where the trace shows that platform (`applies`, ruling P8); elsewhere it is
  not-seen, "not applicable: …". A check of tool definitions also judges only the tools offered on that platform.
- A threshold is the rule's own (`rule.threshold`, by name), never a number written here.
- Where a flag already measures what a rule needs, the check starts from the flag: `large-tool-result` (TR-01),
  `truncated-tool-output` (TR-02, SK-07) and `tool-errors` (TR-06); CX-02 measures as `low-cache` does, with the rule's
  numbers, on the same cache ratios.
- `measured` holds a plain `summary` line and the numbers behind it; `evidence` points at the span: {observation,
  field, path, detail}, with `field` and `path` None where `show` can't step in. Neither holds text from a description,
  a system prompt or a tool result: a name is masked and cut as the digest's previews are (`preview`).
- Nothing here reads the network.

The package holds the framework and the helpers every surface's checks share (here), and a module per surface: `tools`
(TD), `results` (TR), `skills` (SK), `prompt` (SP), `context` (CX), `config` (MC) and `safety` (SF). A surface's checks
register in CHECKS as its module is imported (`@check`). CHECKS is the registry, by the rulebook's `test` names.
`run_checks` runs it on one trace, `settle_across` settles a rule whose criterion spans the review's traces, and
`aggregate` gives each rule's status across them. A check is `Check`: it takes the normalized trace (for what the
digest doesn't keep, such as a tool result's text or a call's arguments), the trace's digest dict `t` (its
`definitions` are the facts about tool schemas and each call) and its own rule (for the threshold and the scope).
Checks that compare model calls compare only calls of one agent (`_lineage`, ruling P11)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import traceback
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from ..anatomy import MCP_NAME, _args
from ..calls import Msg, _descendants, messages_of, signature, usage_of
from ..conversation import preview, text_of
from ..flags import EVIDENCE_MAX
from ..load import Node, Trace
from ..practices import STATUSES, Rule, Rulebook, snapshot
from ..toolfacts import CAMEL, WORDS, _calls, _input_dict, _top_level_system, system_text

Check = Callable[[Trace, dict, Rule], dict]

# A check that raises on a trace's odd shape costs the user that rule, never the digest and with it the review (M7):
# the rule is not seen, "the engine couldn't measure this rule", and stderr says which check raised where. The test
# suite sets this variable to "1" (tests/conftest.py), so there a check's bug raises instead.
STRICT_ENV = "SAI_TRACE_STRICT"

# ---- where a rule applies (ruling P8) --------------------------------------------------------------------------------

CLAUDE_MODEL = re.compile(r"claude|anthropic", re.IGNORECASE)
OPENAI_MODEL = re.compile(r"openai|^ft:|(?:^|[/:._\s-])(?:chatgpt|gpt|davinci|babbage|o[1-9](?![0-9a-z]))",
                          re.IGNORECASE)
# Open-weight models named for GPT (gpt-oss, and EleutherAI's GPT-J and GPT-Neo) run on many providers' servers, NVIDIA
# NIM among them: a trace of one doesn't show OpenAI's API.
OPEN_WEIGHTS = re.compile(r"gpt-oss|gpt-j\b|gpt-neo", re.IGNORECASE)
PLATFORMS = {"Claude API": (CLAUDE_MODEL, "anthropic"), "OpenAI API": (OPENAI_MODEL, "openai")}   # model, tool shape
PLATFORM_MODEL = {"Claude API": "a Claude model", "OpenAI API": "an OpenAI model"}
NOT_SHOWN = {"Claude API": "no Claude model, nor Anthropic-shaped tools on a call that names no model",
             "OpenAI API": "no OpenAI model, nor OpenAI-shaped tools on a call that names no model",
             "MCP": "no MCP tool or server", "Agent Skills": "no skill offered or loaded"}
UNNAMED = "unnamed"                    # the platform of a call that names no model: its tools' shape may tell it
READS = "OpenAI's, Anthropic's, MCP's, or a name and parameters"      # the tool shapes the engine reads

# ---- tool results ----------------------------------------------------------------------------------------------------

# How few tokens a text can be, for a check that must be sure a text is over a token threshold (see least_tokens).
# English prose averages about 4 characters a token under OpenAI's o200k, fewer under Claude's tokenizer, and code and
# JSON fewer still; without its whitespace that is under 3.5. So 4.5 characters other than whitespace, a run of one
# character counted once, is at least a token on any text a tool returns.
MOST_CHARS_PER_TOKEN = 4.5
SQUEEZED = re.compile(r"\s+|(\S)\1{3,}")                 # whitespace, and a run of one character: what packs
# TR-06: a result that says it failed, at its start: an error label, an HTTP error status, or MCP's isError. A result
# the tool-errors flag counts only because it starts with the word "error", or quotes a traceback, may be data (a
# document about errors): its traceback isn't claimed unless it, or its span, says the call failed.
FAILED = re.compile(r'^\s*(?:error|exception)\b\s*[:(\[\u2013-]|status_code:\s*[45]\d\d|"isError":\s*true',
                    re.IGNORECASE)
FAILED_WINDOW = 400                                      # where a result says it failed: its start (as the flag reads)


# ---- results and evidence --------------------------------------------------------------------------------------------

def _result(status: str, summary: str, evidence: Iterable[dict] = (), **numbers) -> dict:
    return {"status": status, "measured": {"summary": summary, **numbers}, "evidence": list(evidence)[:EVIDENCE_MAX]}


def _not_seen(summary: str, **numbers) -> dict:
    return _result("not-seen", summary, **numbers)


def _ev(observation: str, detail: str, field: str | None = None, path: str | None = None) -> dict:
    """One piece of evidence: the observation, the part of it (`field`, and `path` in `show --path`'s syntax inside
    it, each None where unknown), and what was measured there."""
    return {"observation": observation, "field": field, "path": path if field else None, "detail": detail}


def _name(text: object) -> str:
    """A name from the trace, as the digest shows one: masked, on one line, cut."""
    return preview(str(text))


def _all(count: int, noun: str) -> str:
    return f"the {noun}" if count == 1 else f"all {count:,} {noun}s"


def _none_of(count: int, noun: str) -> str:
    return f"the {noun} isn't" if count == 1 else f"none of the {count:,} {noun}s is"


def _verb(count: int, one: str, many: str) -> str:
    return one if count == 1 else many


def _flagged(t: dict, code: str) -> bool:
    return any(flag.get("code") == code for flag in t.get("flags") or [])


def _words(name: str) -> list[str]:
    """The words of a name, in snake_case, camelCase, kebab-case or mcp__server__tool form."""
    return WORDS.findall(CAMEL.sub("_", name).lower())


# ---- where a rule applies --------------------------------------------------------------------------------------------

def _definitions(t: dict) -> dict:
    return t.get("definitions") or {}


def _readable(t: dict) -> Iterator[tuple[int, int, dict]]:
    """(tool set, place in its list, facts) for every tool offered in a shape the engine reads."""
    for s, tool_set in enumerate(_definitions(t).get("tool_sets") or []):
        for i, facts in enumerate(tool_set.get("tools") or []):
            if facts:
                yield s, i, facts


def platform_of(model: object) -> str | None:
    """The platform a model id is on, Claude API or OpenAI API (Bedrock's and Vertex's Claude ids included), or None,
    as for an open-weight model whatever its name (OPEN_WEIGHTS)."""
    if not isinstance(model, str) or OPEN_WEIGHTS.search(model):
        return None
    return next((scope for scope, (pattern, _) in PLATFORMS.items() if pattern.search(model)), None)


def _named(model: object) -> bool:
    """Whether a call names its model: a model id, of any platform or none the engine knows."""
    return isinstance(model, str) and bool(model.strip())


def scope_reason(scope: str, t: dict) -> str | None:
    """None when a rule of this scope applies to the trace whose digest is `t`, else the reason it doesn't. A platform
    is told by the model first: Claude API applies where the trace shows a Claude model, OpenAI API an OpenAI model. A
    call that names a model on another platform, or on none the engine knows (gpt-oss, a model served by NIM), is not
    on it whatever the shape of its tools; only a call that names no model is told by its tools' shape (Anthropic's or
    OpenAI's). MCP applies where the trace shows an mcp__ tool, or a tool or server the harness's spans say is MCP's;
    Agent Skills, a skill offered or loaded. Read from the digest alone, so digest.md can say it too."""
    if scope == "all":
        return None
    agent = t.get("agent") or {}
    if scope in PLATFORMS:
        models = [call.get("model") for call in [*(t.get("llm_calls") or []), *(_definitions(t).get("calls") or [])]]
        shown = any(platform_of(model) == scope for model in models) or bool(_sets_in_scope(scope, t))
    elif scope == "MCP":
        shown = (any(MCP_NAME.match(facts["name"]) for _, _, facts in _readable(t))
                 or any(row.get("source") == "mcp" for row in agent.get("tools") or [])
                 or bool(agent.get("servers")) or bool((agent.get("config") or {}).get("mcp")))
    elif scope == "Agent Skills":
        skills = agent.get("skills") or {}
        shown = bool(skills.get("offered") or skills.get("seen"))
    else:
        return f"the engine can't tell where {scope} applies"
    return None if shown else f"{NOT_SHOWN[scope]} in this trace"


def unseen_scope(scope: str, traces: list[dict]) -> str | None:
    """Why none of the traces (their digests) shows the platform a rule of this scope applies to, in NOT_SHOWN's words
    where it has them; None when one of them does, or when there is no trace to tell."""
    reasons = [scope_reason(scope, t) for t in traces]
    return NOT_SHOWN.get(scope, reasons[0]) if reasons and all(reasons) else None


def applies(rule: Rule, trace: Trace, t: dict) -> str | None:
    """None when the rule applies to this trace, else the reason it doesn't (ruling P8; see scope_reason). `trace` is
    the normalized trace, for a scope whose sign the digest doesn't keep."""
    return scope_reason(rule.scope, t)


def _sets_in_scope(scope: str, t: dict) -> set[int]:
    """The tool sets a rule of this scope judges: every one; for a platform's scope, those offered to a model on it,
    and those in its shape offered to a call that names no model (a model is told first: see scope_reason)."""
    sets = _definitions(t).get("tool_sets") or []
    if scope not in PLATFORMS:
        return set(range(len(sets)))
    platforms: dict[int, set] = {}
    for call in _definitions(t).get("calls") or []:
        if call.get("tool_set") is not None:
            model = call.get("model")
            platforms.setdefault(call["tool_set"], set()).add(platform_of(model) if _named(model) else UNNAMED)
    shape = PLATFORMS[scope][1]
    keep = set()
    for index, tool_set in enumerate(sets):
        offered = platforms.get(index, set())
        if scope in offered or (UNNAMED in offered and any(f and f["shape"] == shape for f in tool_set["tools"])):
            keep.add(index)
    return keep


# ---- tool definitions ------------------------------------------------------------------------------------------------

def _offered(rule: Rule, t: dict) -> list[tuple[int, int, dict]]:
    keep = _sets_in_scope(rule.scope, t)
    return [(s, i, facts) for s, i, facts in _readable(t) if s in keep]


def _each(tools: list[tuple[int, int, dict]], worse: Callable[[dict], int] = lambda facts: 0) -> list[tuple]:
    """Each tool once, by name, in the order first offered: its definition that `worse` ranks highest (the first
    such), so a tool offered with two definitions is judged by its weaker one."""
    found: dict[str, tuple[int, int, dict]] = {}
    for s, i, facts in tools:
        kept = found.get(facts["name"])
        if kept is None or worse(facts) > worse(kept[2]):
            found[facts["name"]] = (s, i, facts)
    return list(found.values())


def _no_tools(rule: Rule, t: dict) -> dict:
    """Not seen, for a rule about tool definitions that has none to judge, saying why."""
    if not _definitions(t).get("tool_sets"):
        return _not_seen("no model call in this trace offers tools")
    if not _sets_in_scope(rule.scope, t):
        return _not_seen(f"no tools offered to {PLATFORM_MODEL[rule.scope]} in this trace")
    return _not_seen(f"no tool offered in a shape the engine reads ({READS})")


def _no_parameters(tools: list) -> dict:
    return _not_seen("the tool offered takes no parameters" if len(tools) == 1
                     else f"the {len(tools):,} tools offered take no parameters")


def _at_tools(trace: Trace, t: dict, s: int, detail: str, i: int | None = None) -> dict:
    """Evidence in the first request that offered tool set `s`: its tool `i` (`tools[i]`), or the whole list, where
    `show` can step into the input (a dict, not a JSON string)."""
    observation = _definitions(t)["tool_sets"][s]["observations"][0]
    node = trace.by_id.get(observation)
    value = node.raw.get("input") if node else None
    tools = value.get("tools") if isinstance(value, dict) else None
    if not isinstance(tools, list) or (i is not None and i >= len(tools)):
        return _ev(observation, detail)
    return _ev(observation, detail, "input", "tools" if i is None else f"tools[{i}]")


# ---- model calls' outputs --------------------------------------------------------------------------------------------

def _usage_node(trace: Trace, outer: Node) -> Node:
    """The GENERATION of a model call that `model_calls` reads its usage and output from: the last in the call that
    reports usage, else its innermost."""
    chain = [outer, *sorted((d for d in _descendants(trace, outer) if d.type == "GENERATION"),
                            key=lambda n: (n.depth, n.start))]
    counted = [n for n in chain if any(usage_of(n))]
    return counted[-1] if counted else chain[-1]


def _outputs(trace: Trace) -> list[tuple[str, object]]:
    """Each model call's (observation, output), outer GENERATIONs in the order they start, as `model_calls` reads
    them: the output of the last GENERATION in the call that reports usage (else its innermost), or the call's own
    when that one has none. In the order of `definitions["calls"]`, which reads the same calls."""
    found = []
    for outer in _calls(trace):
        used = _usage_node(trace, outer)
        found.append((used.id, used.raw["output"]) if used.raw.get("output") is not None
                     else (outer.id, outer.raw.get("output")))
    return found


def _step(base: str | None, step: object) -> str | None:
    return None if base is None else f"{base}.{step}" if base else str(step)


def _made_calls(out: object) -> tuple[str | None, list[tuple[int, str, object, str | None]]]:
    """The tool calls a model call's output makes, read as `output_calls` reads them, each (its index in the list
    that holds it, the tool's name, its arguments as written, its call id or None), and where that list sits in the
    output (None where `show` can't step in: a JSON string)."""
    base: str | None = ""
    if isinstance(out, str):
        try:
            out = json.loads(out)
        except (ValueError, RecursionError):
            return None, []
        base = None
    if isinstance(out, list):
        out, base = (out[0] if out else {}), _step(base, 0)
    if isinstance(out, dict) and isinstance(out.get("choices"), list) and out["choices"]:
        first = out["choices"][0]
        out, base = (first.get("message") or {}) if isinstance(first, dict) else {}, _step(base, "choices.0.message")
    if not isinstance(out, dict):
        return None, []
    raw, key = out.get("tool_calls"), "tool_calls"
    if not raw:
        extra = out.get("additional_kwargs")
        raw, key = (extra.get("tool_calls") if isinstance(extra, dict) else None), "additional_kwargs.tool_calls"
    if not isinstance(raw, list):
        return None, []
    found = []
    for k, item in enumerate(raw):
        if isinstance(item, dict):
            function = item.get("function") if isinstance(item.get("function"), dict) else {}
            name = function.get("name") or item.get("name") or "?"
            call_id = item.get("id") if isinstance(item.get("id"), str) and item.get("id") else None
            found.append((k, str(name), function.get("arguments", item.get("args", item.get("arguments", ""))),
                          call_id))
    return _step(base, key), found


# ---- one agent's consecutive model calls (ruling P11) ----------------------------------------------------------------

def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def _message_key(msg: Msg) -> str:
    """A message as a later call's history repeats it: its role, its text and its tool calls."""
    return _hash("\0".join([msg.role, msg.text, *(signature(name, args) for name, args in msg.tool_calls)]))


def _output_marks(out: object) -> tuple[frozenset[str], frozenset[str], str]:
    """What of a model call's output a later call's history carries, to know it again there: its tool calls' ids, their
    signatures (name and arguments), and its text. Read from an OpenAI or LangChain message, a choices list, or
    Anthropic's content blocks (tool_use and text)."""
    if isinstance(out, str):
        try:
            out = json.loads(out)
        except (ValueError, RecursionError):
            return frozenset(), frozenset(), out
    if isinstance(out, list):
        out = {"content": out} if out and all(isinstance(b, dict) and "type" in b for b in out) else (
            out[0] if out else {})
    if isinstance(out, dict) and isinstance(out.get("choices"), list) and out["choices"]:
        first = out["choices"][0]
        out = (first.get("message") or {}) if isinstance(first, dict) else {}
    if not isinstance(out, dict):
        return frozenset(), frozenset(), ""
    ids, sigs = set(), set()
    for _, name, args, call_id in _made_calls(out)[1]:
        sigs.add(signature(name, args))
        ids.update([call_id] if call_id else [])
    content, texts = out.get("content"), []
    for block in content if isinstance(content, list) else []:
        if isinstance(block, dict) and block.get("type") == "tool_use":
            sigs.add(signature(str(block.get("name") or "?"), block.get("input") or {}))
            ids.update([block["id"]] if isinstance(block.get("id"), str) and block["id"] else [])
        elif isinstance(block, dict) and isinstance(block.get("text"), str):
            texts.append(block["text"])
    text = content if isinstance(content, str) else "\n".join(texts)
    return frozenset(ids), frozenset(sigs), text


def _requests(trace: Trace, t: dict) -> list[dict] | None:
    """Each model call as the checks that compare calls read it, in the order of definitions["calls"] (the order the
    calls start): {index, observation (the GENERATION that holds its request), outer (the call's own), usage (the
    GENERATION its usage is read from), name, model, tool_set, start (seconds), system (a hash of its leading system
    prompt: the top-level system and the system messages before any other message; None for none), first (a hash of its
    first message after those; None for none), msgs (its messages after those), marks (its output's; see
    _output_marks)}. None when the digest's calls and the trace's no longer line up."""
    rows = _definitions(t).get("calls") or []
    outers = _calls(trace)
    if len(rows) != len(outers):
        return None
    found = []
    for index, (row, outer) in enumerate(zip(rows, outers, strict=True)):
        node = trace.by_id.get(row["observation"])
        value = node.raw.get("input") if node is not None else None
        msgs = messages_of(value)[0] if node is not None else []
        lead = next((k for k, msg in enumerate(msgs) if msg.role != "system"), len(msgs))
        top = _top_level_system(_input_dict(value).get("system")) if node is not None else None
        system = "\n".join(text for text in [top, *(msg.text for msg in msgs[:lead])] if text)
        used = _usage_node(trace, outer)
        out = used.raw["output"] if used.raw.get("output") is not None else outer.raw.get("output")
        found.append({"index": index, "observation": row["observation"], "outer": outer.id, "usage": used.id,
                      "name": row.get("name"), "model": row.get("model"), "tool_set": row.get("tool_set"),
                      "start": (node or outer).start, "system": _hash(system) if system else None,
                      "first": _message_key(msgs[lead]) if lead < len(msgs) else None, "msgs": msgs[lead:],
                      "marks": _output_marks(out)})
    return found


def _said(msgs: list[Msg]) -> tuple[set[str], set[str], set[str], str]:
    """What a call's history says its agent did: its assistant messages' tool call ids, the calls' signatures, their
    texts, and the text of those written as content blocks (where an Anthropic tool_use block's id is)."""
    ids, sigs, texts, blocks = set(), set(), set(), []
    for msg in msgs:
        if msg.role != "assistant":
            continue
        ids.update(call_id for call_id in msg.tool_call_ids if call_id)
        sigs.update(signature(name, args) for name, args in msg.tool_calls)
        texts.update([msg.text] if msg.text else [])
        blocks.extend([msg.text] if msg.kind == "blocks" else [])
    return ids, sigs, texts, "\n".join(blocks)


def _carries(said: tuple[set[str], set[str], set[str], str], marks: tuple) -> bool:
    """Whether a history (`_said`) carries an earlier call's output (`_output_marks`): one of its tool calls, by id
    (an id of 8 characters or more inside an Anthropic content block's text), or by name and arguments; or, for an
    output that calls no tool, its text."""
    ids, sigs, text = marks
    said_ids, said_sigs, said_texts, blocks = said
    if ids & said_ids or (blocks and any(len(i) >= 8 and i in blocks for i in ids)) or sigs & said_sigs:
        return True
    return not ids and not sigs and bool(text) and text in said_texts


def _names(t: dict, tool_set: int | None) -> Counter | None:
    """The names of the tools a call offers, counted (None for an entry the engine can't read); None for no tools."""
    if tool_set is None:
        return None
    return Counter(facts["name"] if facts else None for facts in _definitions(t)["tool_sets"][tool_set]["tools"])


def _handed_over(t: dict, before: dict, after: dict) -> bool:
    """Whether a call is another agent's, though it continues the conversation: its system prompt and the names of the
    tools it offers both differ from the earlier call's (a handoff), so neither is that agent's change."""
    names = _names(t, before["tool_set"]), _names(t, after["tool_set"])
    return (before["system"] is not None and after["system"] is not None and before["system"] != after["system"]
            and None not in names and names[0] != names[1])


def _pairs(t: dict, requests: list[dict]) -> dict[int, int]:
    """For each model call, the earlier call of the same agent it follows (ruling P11), by index: the latest earlier
    call with the same generation name and model, whose history it continues (the same first message after the
    system prompt) and whose output it carries (see _carries), unless the conversation was handed to another agent
    between them (see _handed_over). A sub-agent's calls between the main agent's, agents given the same input side by
    side, and a call after a compaction that changed the history's first message pair with none."""
    lines: dict[tuple, list[int]] = {}
    pairs: dict[int, int] = {}
    for request in requests:
        request["said"] = said = _said(request["msgs"])
        if request["first"] is None:
            continue
        line = lines.setdefault((request["name"], request["model"], request["first"]), [])
        before = next((k for k in reversed(line) if _carries(said, requests[k]["marks"])), None)
        if before is not None and not _handed_over(t, requests[before], request):
            pairs[request["index"]] = before
        line.append(request["index"])
    return pairs


LINEAGE = "_lineage"            # where run_checks keeps a trace's one reading of its calls while it runs, then drops it


def _lineage(trace: Trace, t: dict) -> tuple[list[dict], dict[int, int]] | None:
    """The trace's model calls (`_requests`) and, for each that follows an earlier call of its agent, that call's index
    (`_pairs`); None when the calls can't be read again. Read once per trace: the checks that compare calls share it,
    kept in `t` under LINEAGE (for this trace only) until run_checks drops it, so the digest never holds it."""
    kept = t.get(LINEAGE)
    if kept is not None and kept[0] is trace:
        return kept[1]
    requests = _requests(trace, t)
    found = None if requests is None else (requests, _pairs(t, requests))
    t[LINEAGE] = (trace, found)
    return found


def _at_request(trace: Trace, request: dict, detail: str, path: str | None) -> dict:
    """Evidence at a call's request: `path` in its input, where `show` can step in (a dict, holding that path)."""
    node = trace.by_id.get(request["observation"])
    value = node.raw.get("input") if node is not None else None
    if path is None or not isinstance(value, dict):
        return _ev(request["observation"], detail)
    return _ev(request["observation"], detail, "input", path)


def _system_path(trace: Trace, observation: str) -> str | None:
    """Where a request's system prompt starts, in `show --path` syntax: its top-level `system`, else its first system
    message's text; None for none, or for an input `show` can't step into."""
    node = trace.by_id.get(observation)
    value = node.raw.get("input") if node is not None else None
    if not isinstance(value, dict):
        return None
    if _top_level_system(value.get("system")):
        return "system"
    return next((msg.text_path for msg in messages_of(value)[0] if msg.role == "system" and msg.text), None)


def _prompts(trace: Trace, t: dict) -> list[dict]:
    """Each distinct system prompt the trace's model calls send, read as toolfacts.system_text reads it (Anthropic's
    top-level system included), in the order first sent: {text, observation (the first request that sent it), field,
    path (where it starts, where `show` can step in), calls (how many calls sent it), parts (how many system messages
    and top-level system blocks it is written in)}."""
    found: dict[str, dict] = {}
    for row in _definitions(t).get("calls") or []:
        digest = row.get("system")
        if digest is None:
            continue
        if digest in found:
            found[digest]["calls"] += 1
            continue
        node = trace.by_id.get(row["observation"])
        text = system_text(node.raw.get("input")) if node is not None else ""
        path = _system_path(trace, row["observation"]) if text else None
        value = node.raw.get("input") if node is not None else None
        top = _input_dict(value).get("system")
        parts = (sum(1 for block in top if isinstance(block, str) or (isinstance(block, dict) and block.get("text")))
                 if isinstance(top, list) else int(bool(_top_level_system(top))))
        parts += sum(msg.role == "system" and bool(msg.text) for msg in messages_of(value)[0])
        found[digest] = {"text": text, "observation": row["observation"], "field": "input" if path else None,
                         "path": path, "calls": 1, "parts": parts}
    return [prompt for prompt in found.values() if prompt["text"]]


def _at_prompt(prompt: dict, detail: str) -> dict:
    return _ev(prompt["observation"], detail, prompt["field"], prompt["path"])


# ---- tool results ----------------------------------------------------------------------------------------------------

def _history(trace: Trace, t: dict) -> list[tuple[dict, object]]:
    """The tool results of the history the digest read (its conversation's), each row with the message it was read
    from, in order. Empty when the two can't be paired."""
    talk = t.get("conversation") or {}
    rows = talk.get("tool_results") or []
    node = trace.by_id.get(talk.get("source_call") or "")
    if not rows or node is None:
        return []
    results = [msg for msg in messages_of(node.raw.get("input"))[0] if msg.role == "tool"]
    return list(zip(rows, results, strict=True)) if len(results) == len(rows) else []


UNREADABLE = "the tool results in the history the digest read can't be read again"


def _span_result(trace: Trace, span: dict) -> dict:
    """A TOOL span's output as a result the model may not have got (`sure` False): read as the digest read its
    chars_out, and pointed at in the span's output."""
    out = trace.by_id[span["id"]].raw.get("output")
    text = text_of(out)
    return {"name": span["name"], "text": text, "readable": text, "chars": span["chars_out"],
            "error": bool(span["error"]), "failed": bool(span["error"]), "cut": None, "sure": False, "where": None,
            "observation": span["id"], "field": "output",
            "path": "content" if isinstance(out, dict) and isinstance(out.get("content"), str) else None}


def _tool_results(trace: Trace, t: dict) -> list[dict] | None:
    """Every tool result the trace shows, once; None when the history the digest read can't be read again.

    The history's results come first: what the model got (`sure`). A TOOL span is one of them when it has its call
    id, or, without one, when it pairs with one of its tool's results that no span claims by call id: by equal text
    first, then in order. A paired span isn't counted again, and its error status says whether that result failed
    (an order pair, which may be the wrong call, says nothing). A span that pairs with none (its call id isn't in the
    history, or no result of its tool is left) may not be what the model got: it is kept with `sure` False, and a
    check counts it only toward not-seen, never toward a gap.

    Each result: its tool's name, its text as the model got it, that text decoded where it was escaped (`readable`),
    its size, whether it reported an error (`error`, as the flags read it) and whether it surely failed (`failed`: its
    span says so, or its start does; see FAILED), the characters it said were cut (None where it wasn't), `sure`, and
    where it sits."""
    talk = t.get("conversation") or {}
    rows = talk.get("tool_results") or []
    pairs = _history(trace, t)
    if rows and not pairs:
        return None
    spans = [span for span in t.get("tool_spans") or [] if span["id"] in trace.by_id]
    by_call = {span["call_id"]: span for span in spans if span.get("call_id")}
    found = []
    for row, msg in pairs:
        path = row.get("input_path")
        readable = msg.decoded if msg.decoded is not None else msg.text
        span = by_call.get(row["call_id"] or "")
        found.append({"name": row["name"], "text": msg.text, "readable": readable, "chars": row["chars"],
                      "error": bool(row["error"]),
                      "failed": bool(span and span["error"]) or bool(FAILED.search(readable[:FAILED_WINDOW])),
                      "cut": row["truncated_more"], "sure": True, "where": f"turn {row['turn']}",
                      "observation": talk["source_call"], "field": "input" if path else None, "path": path})
    in_history = {row["call_id"] for row in rows if row.get("call_id")}
    free: dict[str, list[int]] = {}            # per tool, the history's results no span claims by call id, in order
    for index, (row, _) in enumerate(pairs):
        if not (row["call_id"] and row["call_id"] in by_call):
            free.setdefault(row["name"], []).append(index)
    unpaired = [span for span in spans if span.get("call_id") and span["call_id"] not in in_history]
    loose = [_span_result(trace, span) | {"span": span} for span in spans if not span.get("call_id")]
    for name in dict.fromkeys(result["name"] for result in loose):
        left = free.get(name, [])
        by_text: dict[str, list[int]] = {}
        for i in left:
            for text in dict.fromkeys((found[i]["text"], found[i]["readable"])):
                by_text.setdefault(text, []).append(i)
        later = []
        for result in (result for result in loose if result["name"] == name):        # equal text first
            match = next((i for i in by_text.get(result["text"], []) if i in left), None)
            if match is None:
                later.append(result)
                continue
            left.remove(match)
            found[match]["failed"] = found[match]["failed"] or result["failed"]
        for result in later:                                                          # then in order
            if left:
                left.pop(0)
            else:
                unpaired.append(result["span"])
    order = {span["id"]: k for k, span in enumerate(spans)}
    found += [_span_result(trace, span) for span in sorted(unpaired, key=lambda span: order[span["id"]])]
    return found


def _history_calls(trace: Trace, t: dict) -> list[tuple[str, dict | None, str | None]] | None:
    """For each tool result in the history the digest read, in order, the tool call it answers: (the tool's name, its
    arguments as a dict or None where they don't parse to one, its call id), paired as the anatomy pairs them: by call
    id, else the first call of the step still waiting with the result's name, else the step's first still waiting.
    [] for no history; None when the history can't be read again."""
    talk = t.get("conversation") or {}
    if not talk.get("tool_results"):
        return []
    node = trace.by_id.get(talk.get("source_call") or "")
    if node is None:
        return None
    found: list[tuple[str, dict | None, str | None]] = []
    waiting: list[tuple[str, object, str | None]] = []
    for msg in messages_of(node.raw.get("input"))[0]:
        if msg.role == "user":
            waiting = []
        elif msg.role == "assistant":
            ids = [*msg.tool_call_ids, *[None] * (len(msg.tool_calls) - len(msg.tool_call_ids))]
            waiting = [(name, args, call_id) for (name, args), call_id in zip(msg.tool_calls, ids, strict=False)]
        elif msg.role == "tool":
            match = (next((c for c in waiting if msg.call_id and c[2] == msg.call_id), None)
                     or next((c for c in waiting if msg.name and c[0] == msg.name), None)
                     or (waiting[0] if waiting else None))
            if match is None:
                found.append((msg.name or "?", None, msg.call_id))
                continue
            waiting.remove(match)
            found.append((match[0], _args(match[1]), match[2]))
    return found


def _answered(trace: Trace, t: dict) -> list[tuple[dict, str, dict | None, str | None]] | None:
    """The tool results the model got (the history's, `sure`), each with the call it answers (`_history_calls`): (the
    result, the call's tool name, its arguments, its call id). None when the history can't be read again."""
    results, calls = _tool_results(trace, t), _history_calls(trace, t)
    if results is None or calls is None:
        return None
    sure = [result for result in results if result["sure"]]
    if len(sure) != len(calls):
        return None
    return [(result, name, args, call_id) for result, (name, args, call_id) in zip(sure, calls, strict=True)]


def _at_result(result: dict, detail: str) -> dict:
    where = f"{result['where']}: " if result["where"] else ""
    return _ev(result["observation"], f"{where}{_name(result['name'])}: {detail}", result["field"], result["path"])


def least_tokens(text: str) -> int:
    """The fewest tokens `text` can be: every MOST_CHARS_PER_TOKEN characters at least a token, after its whitespace
    and each run of one character are squeezed out, as a tokenizer packs them. A check calls a text over a token
    threshold only on this; the digest's estimate (tokens.estimate), calibrated on agent prompts, runs about a third
    high on prose, so it can only say a text is under one."""
    kept = len(text)
    for found in SQUEEZED.finditer(text):
        kept -= len(found.group(0)) - (found.group(1) is not None)
    return int(kept / MOST_CHARS_PER_TOKEN)


# ---- the registry ----------------------------------------------------------------------------------------------------

CHECKS: dict[str, Check] = {}


def check(fn: Check) -> Check:
    """Register a check in CHECKS under its name, which is the `test` its rule names in the rulebook."""
    CHECKS[fn.__name__] = fn
    return fn


# For a rule the run judges, what in the traces it should look at first: by rule id, a function of the rule's scope and
# the digest's traces that gives display lines, masked, from the traces where the scope applies. digest.md lists them
# under the rule. They are candidates, never results: the engine gives a judged rule no status.
CANDIDATES: dict[str, Callable[[str, list[dict]], list[str]]] = {}


def candidates(rule_id: str) -> Callable:
    """Register a function in CANDIDATES for the judged rule `rule_id`."""
    def register(fn: Callable[[str, list[dict]], list[str]]) -> Callable[[str, list[dict]], list[str]]:
        CANDIDATES[rule_id] = fn
        return fn
    return register


def listed_candidates(rule_id: str, scope: str, traces: list[dict]) -> list[str] | None:
    """The candidates CANDIDATES lists for the judged rule `rule_id` in the digests of the review's traces; None where
    it lists none for this rule, or where its function raises outside the test suite (M7, as for a check: said on
    stderr, never the exception's message), so that digest.md is still written."""
    lister = CANDIDATES.get(rule_id)
    if lister is None:
        return None
    try:
        return lister(scope, traces)
    except Exception as exc:
        if _strict():
            raise
        frames = traceback.extract_tb(exc.__traceback__)
        at = f" at {Path(frames[-1].filename).name}:{frames[-1].lineno}" if frames else ""
        print(f"sai-trace: couldn't list {rule_id}'s candidates: {type(exc).__name__}{at}", file=sys.stderr)
        return None


# For a rule whose criterion spans the review's traces (SP-05: a tool "that no model call in the review's traces
# calls"), what settles each trace's result once every trace is digested: by test name, a function of the rule and the
# digests of the review's traces, which rewrites their results for that rule in place. `build` runs them before it
# aggregates; a trace digested on its own is the whole review, and needs none.
ACROSS: dict[str, Callable[[Rule, list[dict]], None]] = {}


def across_traces(test: str) -> Callable:
    """Register a function in ACROSS for the check named `test`."""
    def register(fn: Callable[[Rule, list[dict]], None]) -> Callable[[Rule, list[dict]], None]:
        ACROSS[test] = fn
        return fn
    return register


def _strict() -> bool:
    return os.environ.get(STRICT_ENV) == "1"


def _unmeasured(rule: Rule, where: str, exc: Exception) -> dict:
    """A rule whose check raised, outside the test suite (STRICT_ENV): not seen, and said on stderr by the check, the
    rule and the line it raised at, never the exception's message, which may quote the trace."""
    frames = traceback.extract_tb(exc.__traceback__)
    at = f" at {Path(frames[-1].filename).name}:{frames[-1].lineno}" if frames else ""
    print(f"sai-trace: {rule.test} couldn't measure {rule.id} {where}: {type(exc).__name__}{at}; {rule.id} is not seen",
          file=sys.stderr)
    return _not_seen(f"the engine couldn't measure this rule ({type(exc).__name__})")


def _keeps_the_contract(rule: Rule, found: dict) -> None:
    """A result with a status the rulebook doesn't know, or a gap that points nowhere, is a check's bug: it raises."""
    if found["status"] not in STATUSES or (found["status"] == "gap" and not found["evidence"]):
        raise ValueError(f"{rule.test} gave {rule.id} a {found['status']} it can't give")


def run_checks(trace: Trace, t: dict, rulebook: Rulebook) -> list[dict]:
    """Each mechanical or both rule's result on one trace, in the rulebook's order: {id, status, measured, evidence}.
    A rule whose scope the trace doesn't show is not seen, "not applicable: …"; a rule whose check isn't written is not
    seen, "not measured: …". `t` is the trace's digest so far, flags included. A check that raises, or gives an
    unknown status or a gap without evidence, is a bug: in the test suite it raises; elsewhere its rule is not seen,
    "the engine couldn't measure this rule", and the rest are measured (M7)."""
    results = []
    try:
        for rule in rulebook.rules:
            if rule.kind == "judgment":
                continue
            check = CHECKS.get(rule.test or "")
            try:
                reason = applies(rule, trace, t) if check else None
                if check is None:
                    found = _not_seen(f"not measured: the engine has no check {rule.test} yet")
                elif reason is not None:
                    found = _not_seen(f"not applicable: {reason}")
                else:
                    found = check(trace, t, rule)
                _keeps_the_contract(rule, found)
            except Exception as exc:
                if _strict():
                    raise
                found = _unmeasured(rule, f"on trace {trace.label}", exc)
            results.append({"id": rule.id, **found})
    finally:
        t.pop(LINEAGE, None)
    return results


def settle_across(traces: list[dict], rulebook: Rulebook) -> None:
    """Each rule whose criterion spans the review's traces (ACROSS), settled across the digests of the review's traces,
    in place; the results keep the contract run_checks holds them to. A settle that raises is a bug, as a check that
    does is (run_checks): outside the test suite, its rule is not seen in every trace, none of whose results can be
    trusted half settled."""
    for rule in rulebook.rules:
        settle = ACROSS.get(rule.test or "") if rule.kind != "judgment" else None
        if settle is None or len(traces) < 2:
            continue
        try:
            settle(rule, traces)
            for t in traces:
                for found in t.get("practices") or []:
                    if found.get("id") == rule.id:
                        _keeps_the_contract(rule, found)
        except Exception as exc:
            if _strict():
                raise
            unmeasured = _unmeasured(rule, "across the review's traces", exc)
            for t in traces:
                for found in t.get("practices") or []:
                    if found.get("id") == rule.id:
                        found.clear()
                        found.update({"id": rule.id, **unmeasured, "evidence": []})


def aggregate(traces: list[dict], rulebook: Rulebook) -> dict:
    """The results across a review's traces, with the rulebook they were measured by: {version, rules (its snapshot),
    results: [{id, status, traces: {label: status}}]}, a result for each mechanical or both rule. A rule is a gap if any
    trace has it as a gap, met if every trace that saw it has it met, and not seen if no trace saw it."""
    results = []
    for rule in rulebook.rules:
        if rule.kind == "judgment":
            continue
        seen = {t["label"]: r["status"] for t in traces for r in t.get("practices") or [] if r.get("id") == rule.id}
        statuses = set(seen.values())
        status = "gap" if "gap" in statuses else "met" if "met" in statuses else "not-seen"
        results.append({"id": rule.id, "status": status, "traces": seen})
    return {"version": rulebook.version, "rules": snapshot(rulebook)["rules"], "results": results}


# Each surface's module registers its checks in CHECKS (and a judged rule's candidates in CANDIDATES) as it is
# imported, and imports the helpers above from here.
from . import (config as _config, context as _context, prompt as _prompt, results as _results,  # noqa: E402, F401
               safety as _safety, skills as _skills, tools as _tools)
