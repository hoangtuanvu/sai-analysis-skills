"""Model calls: one per framework call (a GENERATION nested in another is the same call), its usage counted once,
and what its prompt is made of."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

from .load import Node, Trace, parse_time
from .tokens import ESCAPE, Tokenizer

PARTS = ("system", "tool_schemas", "conversation", "tool_results", "escape_overhead")
RELIABLE_SCALE = (0.5, 2.0)     # outside it, the captured messages don't explain the measured prompt
DECODE_MIN_TOKENS, DECODE_MIN_WINDOW_S = 50, 0.25   # below either, a decode rate measures streaming jitter
ROLE_OF = {"system": "system", "developer": "system", "human": "user", "user": "user", "ai": "assistant",
           "assistant": "assistant", "tool": "tool", "function": "tool"}
CLASS_ROLE = {"SystemMessage": "system", "HumanMessage": "user", "AIMessage": "assistant", "ToolMessage": "tool",
              "FunctionMessage": "tool"}       # serialised LangChain messages name their class instead of a role
IMAGE_BLOCKS = {"image", "image_url", "input_image"}
ESCAPED_KINDS = ("stringified-blocks", "escaped-json")
ESCAPED_JSON_MIN = 10          # \uXXXX escapes in a JSON-looking tool result before it counts as escaped JSON
HEX_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")
SURROGATES = re.compile(r"\\u(d[89ab][0-9a-f]{2})\\u(d[c-f][0-9a-f]{2})", re.IGNORECASE)


@dataclass
class Msg:
    role: str                    # system | user | assistant | tool
    text: str                    # as sent
    kind: str = "plain"          # plain | blocks | stringified-blocks (content blocks sent as a JSON string) |
    #                              escaped-json (JSON with its non-ASCII written as \uXXXX)
    decoded: str | None = None   # the text of stringified blocks
    tool_calls: list[tuple[str, str]] = field(default_factory=list)   # (name, arguments)
    name: str | None = None
    escapes: int = 0             # literal \uXXXX escapes in the text as sent
    call_id: str | None = None   # a tool result's tool_call_id
    tool_call_ids: list[str | None] = field(default_factory=list)   # an assistant message's call ids, as tool_calls
    path: str | None = None        # where the message itself sits in the GENERATION's input, in `show --path` syntax
    text_path: str | None = None   # where its text sits there (see content_path); both None if show can't reach it


def at_input(msg: Msg, *, whole: bool = False) -> dict:
    """The key (`input_path`) a digest row built from a message carries to say where in the GENERATION's input the row's
    subject sits: the message's text or, with `whole`, the message itself, for a row about what the message does (its
    tool calls are not in its text). Nothing when that isn't known, so a row's shape is as it was for a string input."""
    path = msg.path if whole else msg.text_path
    return {"input_path": path} if path else {}


def _block_text(blocks: list) -> str:
    parts = []
    for block in blocks:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and isinstance(block.get("text"), str):
            parts.append(block["text"])
        elif isinstance(block, dict) and block.get("type") not in IMAGE_BLOCKS and block.get("type") not in TOOL_BLOCKS:
            parts.append(json.dumps(block, ensure_ascii=False))
    return "\n".join(parts)


TOOL_BLOCKS = ("tool_use", "tool_result")    # Anthropic's: read as tool calls and tool messages (sai-evalset)


def _tool_uses(content) -> tuple[list[tuple[str, str]], list[str | None]]:
    """The (name, arguments) and ids of the tool_use blocks in an Anthropic content list. (sai-evalset)"""
    uses = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"] if isinstance(content, list) else []
    return ([(str(b.get("name") or "?"), json.dumps(b.get("input", {}), ensure_ascii=False)) for b in uses],
            [b.get("id") for b in uses])


def _messages(raw) -> list[Msg]:
    """A raw message as messages: a user message holding only tool_result blocks (Anthropic's shape) is one tool message
    per block, answering its tool_use_id. (sai-evalset)"""
    content = raw.get("content") if isinstance(raw, dict) else None
    if (isinstance(raw, dict) and str(raw.get("role") or "").lower() == "user" and isinstance(content, list) and content
            and all(isinstance(b, dict) and b.get("type") == "tool_result" for b in content)):
        found = []
        for block in content:
            inner = block.get("content")
            text = inner if isinstance(inner, str) else _block_text(inner) if isinstance(inner, list) else ""
            found.append(Msg("tool", text, "blocks", call_id=block.get("tool_use_id"), escapes=len(ESCAPE.findall(text))))
        return found
    msg = _message(raw)
    return [msg] if msg is not None else []


def _stringified_blocks(text: str) -> str | None:
    if not text.lstrip().startswith("[") or '"type"' not in text[:200]:
        return None
    try:
        value = json.loads(text)
    except ValueError:
        return None
    if isinstance(value, list) and value and all(isinstance(b, dict) and b.get("type") == "text" for b in value):
        return "\n".join(str(b.get("text", "")) for b in value)
    return None


def _call_items(raw) -> list[dict]:
    return [item for item in raw if isinstance(item, dict)] if isinstance(raw, list) else []


def unescape(text: str) -> str:
    r"""Write \uXXXX escapes (surrogate pairs included) as the characters they stand for."""
    text = SURROGATES.sub(lambda m: chr(0x10000 + ((int(m.group(1), 16) - 0xD800) << 10) + int(m.group(2), 16) - 0xDC00),
                          text)
    return HEX_ESCAPE.sub(lambda m: m.group(0) if 0xD800 <= int(m.group(1), 16) <= 0xDFFF else chr(int(m.group(1), 16)),
                          text)


def tool_calls_in(raw) -> list[tuple[str, str]]:
    calls = []
    for item in _call_items(raw):
        function = item.get("function") if isinstance(item.get("function"), dict) else {}
        name = function.get("name") or item.get("name") or "?"
        args = function.get("arguments", item.get("args", item.get("arguments", "")))
        calls.append((str(name), args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)))
    return calls


def signature(name: str, args) -> str:
    """A tool call's fingerprint, the same wherever the call is replayed: its name and its arguments (as JSON with
    sorted keys when they parse)."""
    text = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False, default=str)
    try:
        text = json.dumps(json.loads(text), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except ValueError:
        pass
    return hashlib.sha256(f"{name}\0{text}".encode("utf-8", errors="replace")).hexdigest()[:10]


def _serialised(raw: dict) -> bool:
    """A LangChain message as its serialiser writes it: the fields in `kwargs`, the class in `id`."""
    return isinstance(raw.get("kwargs"), dict) and isinstance(raw.get("id"), list)


def _message(raw) -> Msg | None:
    if isinstance(raw, str):
        return Msg("user", raw, escapes=len(ESCAPE.findall(raw)))
    if not isinstance(raw, dict):
        return None
    if _serialised(raw):
        raw = {**raw["kwargs"], "role": CLASS_ROLE.get(str(raw["id"][-1]), "user")}
    role = ROLE_OF.get(str(raw.get("role") or raw.get("type") or "").lower(), "user")
    content = raw.get("content")
    if isinstance(content, list):
        msg = Msg(role, _block_text(content), "blocks")
    elif isinstance(content, str):
        decoded = _stringified_blocks(content) if role == "tool" else None
        msg = Msg(role, content, "plain" if decoded is None else "stringified-blocks", decoded)
        if (role == "tool" and decoded is None and content.lstrip()[:1] in ("{", "[")
                and len(ESCAPE.findall(content)) >= ESCAPED_JSON_MIN):
            msg.kind, msg.decoded = "escaped-json", unescape(content)
    else:
        msg = Msg(role, "" if content is None else json.dumps(content, ensure_ascii=False))
    calls = raw.get("tool_calls") or (raw.get("additional_kwargs") or {}).get("tool_calls")
    msg.tool_calls = tool_calls_in(calls)
    msg.tool_call_ids = [item.get("id") for item in _call_items(calls)]
    if not msg.tool_calls:
        msg.tool_calls, msg.tool_call_ids = _tool_uses(content)
    msg.call_id = raw.get("tool_call_id")
    msg.name = raw.get("name")
    msg.escapes = len(ESCAPE.findall(msg.text))
    return msg


def _step(base: str | None, step) -> str | None:
    """A path one step further down, in `show --path`'s dotted syntax; a path that is None (unreachable) stays None."""
    return None if base is None else f"{base}.{step}" if base else str(step)


def _located(gen_input) -> tuple[list[tuple[str | None, object, Msg]], list]:
    """What a GENERATION's input holds, with where each message was found: (the path of its raw form in the input, the
    raw form, the message), and the tool schemas. The path is None for every message of a string input, JSON or not:
    `show` can't step into a string. messages_of and message_paths both read this, so they can't disagree."""
    value, base = gen_input, ""
    if isinstance(value, str):
        base = None
        try:
            value = json.loads(value)
        except ValueError:
            return ([(None, value, Msg("user", value))] if value else []), []
    tools = []
    if isinstance(value, dict):
        tools = value.get("tools") if isinstance(value.get("tools"), list) else []
        value, base = value.get("messages", []), _step(base, "messages")
    if isinstance(value, list) and value and all(isinstance(v, list) for v in value):
        value, base = value[0], _step(base, "0")
    if not isinstance(value, list):
        return [], tools
    return [(_step(base, i), raw, msg) for i, raw in enumerate(value) for msg in _messages(raw)], tools


def content_path(raw, path: str | None) -> str | None:
    """Where a message's text sits, given the message's own `path` in its input: in `content` for a message dict, in
    `kwargs.content` for a serialised LangChain message, and the message itself for a string. A dict with no content
    gives its own path, which `show` reads whole. A path that is None stays None."""
    if path is None or not isinstance(raw, dict):
        return path
    where, holder = (f"{path}.kwargs", raw["kwargs"]) if _serialised(raw) else (path, raw)
    return f"{where}.content" if "content" in holder else where


def messages_of(gen_input) -> tuple[list[Msg], list]:
    """The messages and tool schemas a GENERATION's input holds: the OpenAI form {messages, tools}, a message list
    (OpenAI roles, LangChain types or serialised LangChain messages), a batch of such lists, or a JSON string of any.
    Each message knows where it sits in that input (`path`) and where its text does (`text_path`)."""
    found, tools = _located(gen_input)
    for path, raw, msg in found:
        msg.path, msg.text_path = path, content_path(raw, path)
    return [msg for _, _, msg in found], tools


def message_paths(gen_input) -> list[str | None]:
    """Where each message `messages_of` keeps sits in the input, in `show --path` syntax: messages.3 in the OpenAI form
    {messages, tools}, 3 in a message list, 0.3 in a batch of lists. It runs parallel to those messages; an item that
    isn't a message leaves a gap in the raw indices, which aren't renumbered. None for every message of a string
    input."""
    return [path for path, _, _ in _located(gen_input)[0]]


def _apportion(raw: dict[str, int], total: int) -> dict[str, int]:
    """Scale the parts to `total`, rounding so they still add up to it exactly (largest remainder)."""
    proxy = sum(raw.values())
    exact = {k: v * total / proxy for k, v in raw.items()}
    parts = {k: int(v) for k, v in exact.items()}
    for k in sorted(exact, key=lambda k: exact[k] - parts[k], reverse=True)[: total - sum(parts.values())]:
        parts[k] += 1
    return parts


def composition(msgs: list[Msg], tools: list, prompt_tokens: int, tok: Tokenizer) -> dict:
    raw = dict.fromkeys(PARTS, 0)
    for m in msgs:
        if m.role == "system":
            raw["system"] += tok.count(m.text)
        elif m.role == "tool" and m.kind in ESCAPED_KINDS:
            sent, plain = tok.count(m.text), tok.count(m.decoded or "")
            raw["tool_results"] += plain
            raw["escape_overhead"] += max(0, sent - plain)
        elif m.role == "tool":
            raw["tool_results"] += tok.count(m.text)
        else:
            raw["conversation"] += tok.count(m.text) + sum(tok.count(n) + tok.count(a) for n, a in m.tool_calls)
    if tools:
        raw["tool_schemas"] = tok.count(json.dumps(tools, ensure_ascii=False))
    proxy = sum(raw.values())
    if prompt_tokens and proxy:
        scale = prompt_tokens / proxy
        return {**_apportion(raw, prompt_tokens), "scale": round(scale, 3),
                "reliable": RELIABLE_SCALE[0] <= scale <= RELIABLE_SCALE[1],
                "method": f"{tok.name} estimate, scaled to the measured prompt tokens"}
    return {**raw, "scale": None, "reliable": False, "method": f"{tok.name} estimate (no measured prompt tokens)"}


def scaled_by(parts: dict) -> str:
    """The factor a call's composition was scaled by to add up to its measured prompt tokens, as ×1.02, or `not
    scaled` where it measured none. Outside RELIABLE_SCALE (or not scaled), the composition is an estimate:
    `reliable` is false."""
    return "not scaled" if parts.get("scale") is None else f"×{parts['scale']:,.2f}"


def _ancestors(trace: Trace, node: Node):
    seen: set[str] = set()
    while node.parent in trace.by_id and node.parent not in seen:
        seen.add(node.parent)
        node = trace.by_id[node.parent]
        yield node


def _descendants(trace: Trace, node: Node) -> list[Node]:
    found, stack = [], list(trace.children.get(node.id, []))
    while stack:
        child = stack.pop()
        found.append(child)
        stack.extend(trace.children.get(child.id, []))
    return found


NOT_A_READ = ("uncached", "not_cached", "notcached", "non_cached", "noncached")


def reads_cache(key: str) -> bool:
    """Whether a usage key counts prompt tokens read from the cache, as usage_of adds them: one holding cache_read or
    cached (input_cache_read, cache_read_input_tokens, input_cached_tokens), the keys the digest has always read, but
    not one that says the tokens weren't cached (input_uncached_tokens). Other names a vendor gives its cache reads
    (cacheReadInputTokens, prompt_cache_hit_tokens) aren't read: an export may carry them beside Langfuse's own key
    for the same reads, which would count them twice (ruling P22)."""
    return ("cache_read" in key or "cached" in key) and not any(mark in key.lower() for mark in NOT_A_READ)


def usage_of(node: Node) -> tuple[int, int, int]:
    """(prompt, completion, cached) tokens. Cached reads are counted in the prompt even where an instrumentation's
    promptTokens leaves them out."""
    details = node.raw.get("usageDetails") or node.raw.get("usage") or {}
    numbers = {k: v for k, v in details.items() if isinstance(v, int | float)} if isinstance(details, dict) else {}
    cached = int(sum(v for k, v in numbers.items() if reads_cache(k)))
    prompt = int(max(node.raw.get("promptTokens") or 0, numbers.get("input", 0) + cached))
    completion = int(node.raw.get("completionTokens") or numbers.get("output", 0))
    return prompt, completion, cached


def _ttft(node: Node) -> float | None:
    value = node.raw.get("timeToFirstToken")
    if isinstance(value, int | float):
        return float(value)
    first, started = parse_time(node.raw.get("completionStartTime")), parse_time(node.raw.get("startTime"))
    return (first - started).total_seconds() if first and started else None


def output_of(out) -> tuple[list[str], int]:
    """Tool-call names and text length of a GENERATION's output: an OpenAI or LangChain message, a choices list,
    or plain text."""
    calls, text_len = output_calls(out)
    return [name for name, _ in calls], text_len


def output_calls(out) -> tuple[list[tuple[str, str]], int]:
    """The (name, arguments) tool calls and the text length of a GENERATION's output (see output_of)."""
    calls, text = output_text(out)
    return calls, len(text)


def output_text(out) -> tuple[list[tuple[str, str]], str]:
    """The (name, arguments) tool calls and the text of a GENERATION's output: an OpenAI or LangChain message, a choices
    list, or plain text. (sai-evalset: output_calls's reading, returning the text itself.)"""
    if isinstance(out, str):
        try:
            parsed = json.loads(out)
        except ValueError:
            return [], out
        if not isinstance(parsed, dict | list):
            return [], out
        out = parsed
    if isinstance(out, list):
        out = out[0] if out else {}
    if isinstance(out, dict) and isinstance(out.get("choices"), list) and out["choices"]:
        out = out["choices"][0].get("message") or {}
    if not isinstance(out, dict):
        return [], ""
    calls = tool_calls_in(out.get("tool_calls") or (out.get("additional_kwargs") or {}).get("tool_calls"))
    content = out.get("content")
    if not calls:
        calls = _tool_uses(content)[0]
    text = content if isinstance(content, str) else _block_text(content) if isinstance(content, list) else ""
    return calls, text


def _sent(trace: Trace, call_id: str) -> tuple[list[Msg], list, str | None]:
    outer = trace.by_id[call_id]
    chain = [outer, *sorted((d for d in _descendants(trace, outer) if d.type == "GENERATION"),
                            key=lambda n: (n.depth, n.start))]
    for node in reversed(chain):
        msgs, tools = messages_of(node.raw.get("input"))
        if msgs:
            return msgs, tools, node.id
    return [], [], None


def call_messages(trace: Trace, call_id: str) -> tuple[list[Msg], list]:
    """The messages and tools a call sent: from its innermost GENERATION whose input holds messages."""
    msgs, tools, _ = _sent(trace, call_id)
    return msgs, tools


def messages_source(trace: Trace, call_id: str) -> str | None:
    """The id of the GENERATION whose input holds the call's messages: the observation to `show` for its history."""
    return _sent(trace, call_id)[2]


def outer_generations(trace: Trace) -> list[Node]:
    """The GENERATIONs no other GENERATION holds, by start: one for each model call, as model_calls counts them (a
    GENERATION nested in another is the same call)."""
    generations = [n for n in trace.nodes if n.type == "GENERATION"]
    return sorted((g for g in generations if not any(a.type == "GENERATION" for a in _ancestors(trace, g))),
                  key=lambda n: n.start)


def model_calls(trace: Trace, tok: Tokenizer) -> list[dict]:
    calls = []
    for g in outer_generations(trace):
        nested = sorted((d for d in _descendants(trace, g) if d.type == "GENERATION"), key=lambda n: (n.depth, n.start))
        chain = [g, *nested]
        counted = [n for n in chain if any(usage_of(n))]
        u = counted[-1] if counted else chain[-1]
        prompt, completion, cached = usage_of(u)
        msgs, tools = call_messages(trace, g.id)
        ttft = _ttft(u)
        window = u.dur - ttft if ttft is not None else 0.0
        decode = (round(completion / window, 1)
                  if completion >= DECODE_MIN_TOKENS and window >= DECODE_MIN_WINDOW_S else None)
        out = u.raw.get("output") if u.raw.get("output") is not None else g.raw.get("output")
        made, text_len = output_calls(out)
        names = [name for name, _ in made]
        params = u.raw.get("modelParameters") or g.raw.get("modelParameters") or {}
        escaped = [m for m in msgs if m.role == "tool" and m.kind in ESCAPED_KINDS]
        finish = u.meta.get("finish_reason") or g.meta.get("finish_reason") or (
            out.get("finish_reason") if isinstance(out, dict) else None)
        calls.append({
            "id": g.id, "inner_id": nested[-1].id if nested else None, "name": g.name,
            "inner_name": nested[-1].name if nested else None, "model": u.raw.get("model") or g.raw.get("model"),
            "start_s": round(g.start, 3), "dur_s": round(g.dur, 3), "api_dur_s": round(u.dur, 3),
            "ttft_s": None if ttft is None else round(ttft, 3), "decode_tps": decode,
            "prompt_tokens": prompt, "completion_tokens": completion, "cached_tokens": cached,
            "cache_ratio": round(cached / prompt, 4) if prompt else None,
            "cost": u.raw.get("calculatedTotalCost"), "params": params if isinstance(params, dict) else {},
            "finish_reason": finish, "messages_in": len(msgs), "tool_calls_out": names, "text_out_chars": text_len,
            "tool_calls_sig": [signature(name, args) for name, args in made],
            "composition": composition(msgs, tools, prompt, tok),
            "escaped_results": len(escaped), "escapes": sum(m.escapes for m in escaped),
        })
    return calls
