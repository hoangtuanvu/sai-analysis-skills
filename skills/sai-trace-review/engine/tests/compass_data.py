"""Synthetic Langfuse traces for the compass-input tests, built in code: never a real trace. Every person, address and
number here is made up (example.com addresses, 09xx-style numbers). The traces are shaped like the exports the engine
reads (a trimmed export: no environment, tags, scores or usage on what Langfuse's own `traces get` would write), with the
values that whole-body masking breaks planted in them: floats with many fractional digits, session ids that differ by a
phone-shaped number, an input stored as a JSON string that holds a credential, and tool arguments with personal data."""

import json
import re
from pathlib import Path

from tests.traces import build_trace

REPO = Path(__file__).resolve().parents[4]          # tests → engine → sai-trace-review → skills → the repository

# NeMo Compass 0.2.2's placeholder rule (src/compass/compass_signals/tool_issues/signal.py, PLACEHOLDER): a tool argument
# that is wholly one of these reads as an unresolved placeholder, a finding when its call failed. Copied, so the tests
# can say what a masked argument must not look like.
PLACEHOLDER = re.compile(
    r"(?ix)^(?:<[a-z][a-z0-9 _-]{1,40}>|\{\{[^{}]{1,60}\}\}|"
    r"(?:todo|tbd|placeholder|replace[_-]?me|your[_-][a-z0-9_-]+)|"
    r"[a-z]+\d+[_-](?:ref[_-]?)?id)$"
)

EMAIL = "jane.roe@example.com"
OTHER_EMAIL = "john.doe@example.com"
PHONE = "0912 345 678"
OTHER_PHONE = "+84 987 654 321"
ORDER = "135792468"
OTHER_ORDER = "975318642"
SECRET = "sk-" + "a1b2c3d4e5f6g7h8i9j0k1l2"
PASSWORD = "hunter2hunter2"
TOKEN = "tok_live_abcdefgh12345678"

TOOLS = [
    {"type": "function", "function": {
        "name": "lookup_order",
        "description": f"Find an order; escalate to {OTHER_EMAIL} when it is missing.",
        "parameters": {"type": "object", "required": ["order_id"], "properties": {
            "order_id": {"type": "string", "description": "Order number, as the customer gave it"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 1234567890},
            "mode": {"type": "string", "enum": ["fast", "full"], "default": "fast"},
            "filters": {"type": "object", "properties": {"status": {"type": "string", "enum": ["open", "shipped"]}},
                        "required": ["status"]},
            "api_key": {"type": "string", "default": TOKEN, "enum": [TOKEN]},
        }}}},
    {"name": "send_note", "description": "Send a note.", "input_schema": {"type": "object", "properties": {
        "text": {"type": "string"}}, "required": ["text"]}},
]


def strip_descriptions(value):
    """A tool schema without its `description` strings, the one prose in it: what masking must leave as it was."""
    if isinstance(value, dict):
        return {k: strip_descriptions(v) for k, v in value.items() if k != "description"}
    if isinstance(value, list):
        return [strip_descriptions(v) for v in value]
    return value


def call(call_id: str, name: str, arguments) -> dict:
    """An assistant tool call as OpenAI-style clients write it: the arguments are a JSON string."""
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments)}}


def edge_trace(trace_id: str = "edge-0001", session: str | None = "session-0912345678",
               user_text: str = f"Call me on {PHONE} or mail {EMAIL}", *, user_id: str | None = EMAIL,
               order: str = ORDER, **extra) -> dict:
    """A trace of four observations in the trimmed shape of the engine's examples, with what masking may break:

    root AGENT → gen1 (tools + messages in, an assistant tool call out), tool1 (TOOL: arguments in, an error out),
    gen2 (its input stored as a JSON string holding a credential). Floats have 9 to 12 fractional digits."""
    end = trace_id[-4:]
    root, gen1, tool1, gen2 = f"root-{end}", f"gen1-{end}", f"tool1-{end}", f"gen2-{end}"
    args = {"order_id": order, "contact": EMAIL}
    messages = [{"role": "system", "content": "You help customers."}, {"role": "user", "content": user_text}]
    rows = [
        (root, None, "AGENT", "agent", 0.0, 2.123, {"input": {"messages": messages[1:]}, "output": {"content": "Done."}}),
        (gen1, root, "GENERATION", "chat", 0.1, 1.0, {
            "model": "synthetic-model", "modelParameters": {"temperature": 0.2, "max_tokens": 512, "seed": 1234567890},
            "input": {"messages": messages, "tools": json.loads(json.dumps(TOOLS))},
            "output": {"role": "assistant", "content": None, "created": 1767603600,
                       "tool_calls": [call("call_1", "lookup_order", args)]},
            "promptTokens": 120, "completionTokens": 30, "totalTokens": 150, "timeToFirstToken": 0.123456789012,
            "usageDetails": {"input": 120, "input_cache_read": 4000, "output": 30, "total": 4150},
            "costDetails": {"input": 0.000012345678, "output": 0.00003, "total": 0.000042345678},
            "calculatedTotalCost": 0.000042345678}),
        (tool1, root, "TOOL", "lookup_order", 1.01, 1.2, {
            "input": args, "output": {"error": f"not found; customer phone {OTHER_PHONE}"}, "level": "ERROR",
            "statusMessage": f"Order {order} not found"}),
        (gen2, root, "GENERATION", "chat", 1.3, 2.1, {
            "model": "synthetic-model",
            "input": json.dumps({"messages": [{"role": "user", "content": user_text}], "password": PASSWORD,
                                 "tools": TOOLS}),                                  # a JSON string, not an object
            "output": {"role": "assistant", "content": "Done."}, "promptTokens": 200, "completionTokens": 5,
            "totalTokens": 205}),
    ]
    trace = build_trace(rows, trace_id=trace_id, name="edge", latency=2.123456789, totalCost=0.000123456789,
                        user_input=user_text)
    trace["latency"] = 2.123456789
    trace["input"] = {"messages": [{"role": "user", "content": user_text}]}
    trace["output"] = {"content": "Done."}
    trace["sessionId"], trace["userId"] = session, user_id
    if session is None:
        del trace["sessionId"]
    if user_id is None:
        del trace["userId"]
    trace.update(extra)
    return trace


def complete_trace(trace: dict) -> dict:
    """The same trace as Langfuse's `traces get` writes it, every field Compass reads present (so nothing is completed)."""
    full = json.loads(json.dumps(trace))
    full.update({"tags": [], "public": False, "environment": "default", "htmlPath": "", "scores": []})
    for o in full["observations"]:
        o.update({"traceId": full["id"], "environment": "default", "modelParameters": o.get("modelParameters"),
                  "usage": {"input": 0, "output": 0, "total": 0}, "usageDetails": o.get("usageDetails") or {},
                  "costDetails": o.get("costDetails") or {}})
    return full


def tiny(trace_id: str, session: str | None = None, text: str = "hello there") -> dict:
    """A one-call trace whose ids end as `trace_id` does: for the tests that need many traces or sessions."""
    end = trace_id[-4:]
    rows = [(f"root-{end}", None, "SPAN", "root", 0.0, 2.0, {}),
            (f"gen-{end}", f"root-{end}", "GENERATION", "call", 0.1, 1.0,
             {"model": "vendor/model-x", "input": {"messages": [{"role": "user", "content": text}]},
              "output": {"role": "assistant", "content": "hi"}})]
    trace = build_trace(rows, trace_id=trace_id)
    if session is None:
        trace.pop("sessionId")
    else:
        trace["sessionId"] = session
    return trace


def write_json(folder: Path, name: str, raw) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    return path


def write_jsonl(folder: Path, name: str, rows) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def walk_strings(value):
    """Every string in a JSON value, keys included, JSON-encoded strings left as they are."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield k
            yield from walk_strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from walk_strings(v)


def leaves(value):
    """Every string leaf of a JSON value, a string that is JSON decoded first (as the masker reads it), so that what is
    scanned is what a person or a model would read, not the JSON text that wraps a masked token beside its key."""
    if isinstance(value, str):
        text = value.lstrip()
        if text[:1] in ("{", "["):
            try:
                parsed = json.loads(value)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict | list):
                yield from leaves(parsed)
                return
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from leaves(k)
            yield from leaves(v)
    elif isinstance(value, list):
        for v in value:
            yield from leaves(v)
