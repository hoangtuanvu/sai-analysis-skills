"""Synthetic traces and helpers for the best-practice checks' tests (test_practice_*.py): model calls with their
tools and history, TOOL spans, the digest of a trace, a rule's result in it, and the check called on its own. Built in
code: never a real trace."""

import dataclasses
import json

from sai_trace.digest import digest_trace
from sai_trace.load import normalize
from sai_trace.practice_checks import CHECKS
from sai_trace.practices import load_rulebook
from sai_trace.show import walk
from sai_trace.tokens import get_tokenizer

from tests.traces import build_trace, call, tool

RULEBOOK = load_rulebook()


RULES = {rule.id: rule for rule in RULEBOOK.rules}


MEASURED = [rule.id for rule in RULEBOOK.rules if rule.kind != "judgment"]


STATUS_WORDS = {"gap": "gap", "met": "met", "not-seen": "not seen"}


CLAUDE = "claude-sonnet-4-5"


THREE = "Search the café guide for a topic. Returns the five best passages. Use it before answering."


SEARCH = tool("search", {"q": {"type": "string", "description": "What to look for."}}, ("q",), description=THREE)


ANTHROPIC_SEARCH = {"name": "search", "description": THREE,
                    "input_schema": {"type": "object", "properties": {"q": {"type": "string", "description": "What."}}}}


# Plain prose with no run of one character, 57 characters of which 49 aren't spaces: about 18 tokens by the digest's
# estimate, and at least 10.9 by the checks' floor (see practice_checks.least_tokens).
PROSE = "Lorem ipsum dolor sit amet, consectetur adipiscing elit. "


ROOT = ("root-span-0001", None, "SPAN", "turn", 0.0, 60.0, {})


def gen(n: int, *, tools=None, messages=None, output=None, model="vendor/model-x", system=None, name="ChatModel",
        at: float | None = None, usage: dict | None = None, params: dict | None = None, request: dict | None = None,
        top_system=None, parent: str = "root-span-0001") -> tuple:
    """The n-th model call of a trace: a GENERATION named `name` whose request offers `tools` (none when None) and sends
    `messages` (one user message by default), after a `system` message when one is given, or with the system prompt
    beside them as Anthropic's API takes it (`top_system`). It starts at `at` (2n seconds by default), and may carry its
    usage (see `tokens`), its modelParameters (`params`) and more keys of its request (`request`)."""
    sent = [{"role": "system", "content": system}] if system else []
    sent += messages or [{"role": "user", "content": "hi"}]
    body = ({} if top_system is None else {"system": top_system}) | {"messages": sent}
    body |= ({} if tools is None else {"tools": tools}) | (request or {})
    start = 2.0 * n if at is None else at
    fields = {"model": model, "input": body, "output": {"content": "ok"} if output is None else output}
    fields |= (usage or {}) | ({"modelParameters": params} if params is not None else {})
    return (f"gen-{n:04d}", parent, "GENERATION", name, start, start + 1.0, fields)


def tokens(prompt: int, cached: int | None, output: int = 50) -> dict:
    """A GENERATION's usage, as Langfuse records it: `cached` prompt tokens read from the cache, or no cache field at
    all when it is None (a provider that doesn't report one)."""
    details = {"input": prompt - (cached or 0), "output": output, "total": prompt + output}
    if cached is not None:
        details["input_cache_read"] = cached
    return {"promptTokens": prompt, "completionTokens": output, "usageDetails": details}


def answer(text: str = "Three cafés are near the station.") -> dict:
    return {"role": "assistant", "content": text}


def asking(name: str, args: dict, call_id: str) -> dict:
    """A model's output that calls one tool."""
    return {"role": "assistant", "content": "", "tool_calls": [call(name, args, call_id)]}


def agent_loop(*steps: dict, first: int = 1, user: str = "Find cafés near the station.", **every) -> list[tuple]:
    """Consecutive model calls of one agent, in one conversation: each call's history is the one before it, then that
    call's output and its tool result. A step is a dict of what differs at that call: `call` (a tool's name and
    arguments; None for the answer), `result` (the tool's), and any of `gen`'s keywords; `every` holds what every step
    shares (by default the search tool and a short system prompt)."""
    shared = {"tools": [SEARCH], "system": "You find cafés."} | every
    rows, sent = [], [{"role": "user", "content": user}]
    for k, step in enumerate(steps, first):
        made = step.get("call", ("search", {"q": "café"}))
        output = asking(made[0], made[1], f"c{k}") if made else answer()
        keywords = shared | {key: value for key, value in step.items() if key not in ("call", "result")}
        rows.append(gen(k, messages=list(sent), output=output, **keywords))
        if made:
            sent = [*sent, output, {"role": "tool", "tool_call_id": f"c{k}", "content": step.get("result", "Lune.")}]
    return rows


def tool_span(n: int, name: str, content: str, *, error: bool = False, call_id: str | None = None) -> tuple:
    """A TOOL observation and its output: in no model call's history, or the result of the call `call_id`."""
    fields = {"output": {"content": content, "status": "error" if error else "success"}}
    if call_id:
        fields["output"]["tool_call_id"] = call_id
    if error:
        fields["level"] = "ERROR"
    return (f"tool-{n:04d}", "root-span-0001", "TOOL", name, 2.0 * n + 1.2, 2.0 * n + 1.5, fields)


def history(*steps) -> list[dict]:
    """A user turn, then one tool call per step and its result: each step is (tool name, arguments, result)."""
    sent = [{"role": "user", "content": "go"}]
    for k, (name, args, result) in enumerate(steps, 1):
        sent += [{"role": "assistant", "content": "", "tool_calls": [call(name, args, f"c{k}")]},
                 {"role": "tool", "tool_call_id": f"c{k}", "content": result}]
    return sent


def calling(arguments, *, name: str = "search", tools=(SEARCH,)) -> tuple:
    """A model call whose output calls `name` with `arguments` as written (a JSON string, or a dict)."""
    made = {"id": "c1", "type": "function", "function": {"name": name, "arguments": arguments}}
    return gen(1, tools=None if tools is None else list(tools),
               output={"role": "assistant", "content": "", "tool_calls": [made]})


def digested(*rows, label: str = "t"):
    """A trace of `rows` under one root span, normalized, and its digest."""
    trace = normalize(build_trace([ROOT, *rows]), label, f"{label}.json")
    return trace, digest_trace(trace, get_tokenizer("chars"))


def practice(t: dict, rule_id: str) -> dict:
    return next(r for r in t["practices"] if r["id"] == rule_id)


def checked(pair: tuple, rule_id: str, **threshold) -> dict:
    """A check called on its own, with its rule, or with the rule's threshold changed."""
    trace, t = pair
    rule = RULES[rule_id]
    if threshold:
        rule = dataclasses.replace(rule, threshold=threshold)
    return CHECKS[rule.test](trace, t, rule)


def assert_points_at_the_trace(trace, result: dict) -> None:
    """Every piece of evidence names an observation of the trace, and a path `show` can follow in its field."""
    assert result["evidence"], result
    for item in result["evidence"]:
        assert set(item) == {"observation", "field", "path", "detail"}, item
        node = trace.by_id[item["observation"]]
        assert item["detail"]
        if item["path"] is not None:
            assert item["field"] in ("input", "output")
            walk(node.raw[item["field"]], item["path"])          # raises KeyError where show couldn't follow it


def write_traces(tmp_path, **raws) -> list:
    """Each raw trace written to `<stem>.json` in `tmp_path` (made if need be), for `build`."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    paths = []
    for stem, raw in raws.items():
        path = tmp_path / f"{stem}.json"
        path.write_text(json.dumps(raw))
        paths.append(path)
    return paths
