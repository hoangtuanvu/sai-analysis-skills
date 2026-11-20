"""Candidate problems in a digested trace. A flag is a hypothesis with evidence (observation ids); the skill verifies
it with `show` before it becomes a finding. Thresholds live here, in one place."""
from __future__ import annotations

import math
import re
from collections import Counter

from .calls import scaled_by
from .conversation import STATE_MIN_BYTES, preview
from .load import Trace
from .privacy import find, strings

FLAG_CODES = (
    "escaped-tool-results", "truncated-tool-output", "large-tool-result", "evicted-then-read", "prompt-heavy",
    "low-cache", "untraced-gap", "many-llm-calls", "nested-generations", "no-cost", "unknown-service-name",
    "empty-root-output", "state-logged-repeatedly", "error-in-history", "tool-errors", "level-errors", "pii-in-trace",
    "public-links", "sampling", "tool-sprawl", "duplicate-prompt-lines", "memory-in-prompt", "idle-tools",
    "repeated-tool-calls",
)
LARGE_TOOL_RESULT_CHARS = 20000
PROMPT_HEAVY_TOKENS = 100000
PROMPT_TO_OUTPUT_RATIO = 500
LOW_CACHE_RATIO = 0.5
LOW_CACHE_MIN_PROMPT = 10000
UNTRACED_GAP_FLAG_S = 0.3
MANY_LLM_CALLS = 4
TOOL_SPRAWL = 25
SAMPLING_TEMPERATURE = 1.0
ESCAPED_MIN_ESCAPES = 50
REPEATED_STATE_MIN_COUNT = 3
REPEATED_STATE_MIN_BYTES = STATE_MIN_BYTES
IDLE_TOOLS_MIN = 5
IDLE_SCHEMA_MIN_CHARS = 5000
REPEATED_CALLS_MIN = 5
EVIDENCE_MAX = 8
HIGH = {"escaped-tool-results", "truncated-tool-output", "error-in-history", "pii-in-trace"}
LOW = {"nested-generations", "no-cost", "unknown-service-name", "empty-root-output", "duplicate-prompt-lines",
       "idle-tools"}
CAP_KEYS = ("max_tokens", "max_completion_tokens", "max_output_tokens", "maxTokens")
URL = re.compile(r"https?://[^\s\"'<>\\)\]]+")
PUBLIC_URL = re.compile(r"/public/|[?&](?:X-Amz-Signature|X-Goog-Signature|Signature|sig|se|token)=", re.IGNORECASE)


def _flag(code: str, summary: str, evidence: list[dict], **metrics) -> dict:
    severity = "high" if code in HIGH else "low" if code in LOW else "medium"
    return {"code": code, "severity": severity, "summary": summary, "metrics": metrics,
            "evidence": evidence[:EVIDENCE_MAX]}


def plural(count: int, one: str, many: str | None = None) -> str:
    return f"{count:,} {one if count == 1 else many or one + 's'}"


def _ev(observation: str, detail: str = "", field: str | None = None, path: str | None = None) -> dict:
    """One piece of a flag's evidence. `field` (input or output) and `path` (`show --path`'s syntax) say which part of
    the observation it was found in; each is left out when the flag can't tell."""
    item = {"observation": observation, "detail": detail}
    if field is not None:
        item["field"] = field
    if path is not None:
        item["path"] = path
    return item


def _in_message(observation: str, detail: str, row: dict) -> dict:
    """Evidence found in one message of the source GENERATION's input: the digest row built from that message says
    where in it to look (its text, or for a step the whole message). A row with no place, as for a string input, gives
    plain evidence."""
    path = row.get("input_path")
    return _ev(observation, detail, "input", path) if path else _ev(observation, detail)


def _in_tools(trace: Trace, observation: str, detail: str) -> dict:
    """Evidence found in the tool schemas of the source GENERATION's input: `show` reaches them at `tools` in the OpenAI
    form {messages, tools}, and not in a string, which it can't step into."""
    node = trace.by_id.get(observation)
    value = node.raw.get("input") if node else None
    shown = isinstance(value, dict) and isinstance(value.get("tools"), list)
    return _ev(observation, detail, "input", "tools") if shown else _ev(observation, detail)


def _first_step(agent: dict, turn: int, tool: str) -> dict:
    """The first step of a turn in which the agent called a tool, where it started ({} when there is none)."""
    for t in agent.get("turns", []):
        if t["index"] == turn:
            return next((s for s in t["steps"] if any(c["tool"] == tool for c in s["calls"])), {})
    return {}


def _empty(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, dict):
        return all(_empty(v) for v in value.values())
    if isinstance(value, list):
        return all(_empty(v) for v in value)
    return False


def _uncapped(params: dict) -> bool:
    caps = [params[k] for k in CAP_KEYS if k in params]
    return not caps or any(v is None or (isinstance(v, str) and v.lower() in ("infinity", "inf", "none"))
                           or (isinstance(v, float) and math.isinf(v)) for v in caps)


def _call_ref(call: dict) -> str:
    return call["inner_id"] or call["id"]


def _estimated(parts: dict) -> str:
    """What a summary adds to a number taken from a call's composition (calls.composition) where that is an estimate:
    nothing where the call's recorded input explains its measured prompt."""
    if parts.get("reliable", True):
        return ""
    if parts.get("scale") is None:
        return ", an estimate: the call measured no prompt tokens to scale its parts to"
    return (", an estimate: the call's recorded input doesn't explain its measured prompt, so its parts are scaled "
            + scaled_by(parts))


def _estimate_mark(parts: dict) -> str:
    """What a piece of evidence adds to a number from a call's composition where that is an estimate."""
    if parts.get("reliable", True):
        return ""
    return " (an estimate, " + ("not scaled)" if parts.get("scale") is None else f"scaled {scaled_by(parts)})")


def overhead_call(calls: list[dict]) -> dict | None:
    """The call the escaped-tool-results flag measures its escape overhead on (max_overhead_tokens and _share): of the
    calls whose recorded input carries ESCAPED_MIN_ESCAPES escapes or more, the one with the most overhead (the first
    of several alike), or None where no call does. Its composition says whether that overhead is an estimate."""
    escaped = [c for c in calls if c["escapes"] >= ESCAPED_MIN_ESCAPES]
    return max(escaped, key=lambda c: c["composition"]["escape_overhead"]) if escaped else None


def compute_flags(trace: Trace, d: dict) -> list[dict]:
    flags: list[dict] = []
    calls = d["llm_calls"]
    roots = trace.roots()
    root = roots[0].id if roots else trace.nodes[0].id
    talk = d.get("conversation") or {}
    source = talk.get("source_call") or root
    results = talk.get("tool_results", [])
    anatomy = d.get("prompt") or {}
    in_history = {r["call_id"] for r in results if r.get("call_id")}
    spans = [s for s in d["tool_spans"] if not s.get("call_id") or s["call_id"] not in in_history]   # counted once

    escaped = [c for c in calls if c["escapes"] >= ESCAPED_MIN_ESCAPES]
    if escaped:
        # Raised on the escapes counted in what a call recorded, a measure, so its severity stands; what they cost in
        # prompt tokens is the call's composition, which says where it is an estimate.
        worst = overhead_call(calls)
        over, prompt = worst["composition"]["escape_overhead"], worst["prompt_tokens"]
        flags.append(_flag(
            "escaped-tool-results",
            f"{plural(worst['escaped_results'], 'tool result')} reached the model as JSON strings full of \\uXXXX escapes: "
            f"about {over:,} of {prompt:,} prompt tokens are escape overhead{_estimated(worst['composition'])}",
            [_ev(_call_ref(c), f"{c['escaped_results']} results, {c['escapes']:,} escapes, "
                               f"~{c['composition']['escape_overhead']:,} tokens{_estimate_mark(c['composition'])}")
             for c in escaped],
            calls=len(escaped), max_overhead_tokens=over, max_overhead_share=round(over / prompt, 4) if prompt else None))

    cut = [r for r in results if r["truncated_more"] is not None]
    if cut:
        flags.append(_flag(
            "truncated-tool-output",
            f"{plural(len(cut), 'tool result')} cut before the model saw {'it' if len(cut) == 1 else 'them'} "
            f"(largest cut: {max(r['truncated_more'] for r in cut):,} characters)",
            [_in_message(source, f"turn {r['turn']}: {r['name']} lost {r['truncated_more']:,} characters", r)
             for r in cut],
            results=len(cut), tools=sorted({r["name"] for r in cut}), max_cut_chars=max(r["truncated_more"] for r in cut)))

    big = [r for r in results if r["chars"] >= LARGE_TOOL_RESULT_CHARS]
    big_spans = [s for s in spans if s["chars_out"] >= LARGE_TOOL_RESULT_CHARS]
    if big or big_spans:
        largest = max([r["chars"] for r in big] + [s["chars_out"] for s in big_spans])
        flags.append(_flag(
            "large-tool-result",
            f"{plural(len(big) + len(big_spans), 'tool result')} of {LARGE_TOOL_RESULT_CHARS:,}+ characters went into the "
            f"context (largest {largest:,})",
            [_ev(s["id"], f"{s['name']}: {s['chars_out']:,} characters") for s in big_spans]
            + [_in_message(source, f"turn {r['turn']}: {r['name']}, {r['chars']:,} characters", r) for r in big],
            results=len(big) + len(big_spans), largest_chars=largest))

    back = [r for r in results if r["evicted"] and r["read_back_chars"]]
    if back:
        flags.append(_flag(
            "evicted-then-read",
            f"{plural(len(back), 'large tool result')} moved to a file, then read back into the context "
            f"({max(r['read_back_chars'] for r in back):,} characters)",
            [_in_message(source, f"turn {r['turn']}: {r['name']} read back {r['read_back_chars']:,} characters", r)
             for r in back],
            results=len(back)))

    heavy = [c for c in calls if c["prompt_tokens"] >= PROMPT_HEAVY_TOKENS
             or (c["completion_tokens"] and c["prompt_tokens"] / c["completion_tokens"] >= PROMPT_TO_OUTPUT_RATIO)]
    if heavy:
        flags.append(_flag(
            "prompt-heavy",
            f"{plural(len(heavy), 'model call')} read {max(c['prompt_tokens'] for c in heavy):,} prompt tokens at most, "
            f"for as few as {min(c['completion_tokens'] for c in heavy):,} output tokens",
            [_ev(_call_ref(c), f"{c['prompt_tokens']:,} in, {c['completion_tokens']:,} out") for c in heavy],
            calls=len(heavy), max_prompt_tokens=max(c["prompt_tokens"] for c in heavy)))

    cold = [c for c in calls if c["prompt_tokens"] >= LOW_CACHE_MIN_PROMPT and c["cache_ratio"] is not None
            and c["cache_ratio"] < LOW_CACHE_RATIO]
    if cold:
        flags.append(_flag(
            "low-cache", f"{plural(len(cold), 'large prompt')} mostly uncached (cache ratio below {LOW_CACHE_RATIO:.0%})",
            [_ev(_call_ref(c), f"{c['prompt_tokens']:,} prompt tokens, {c['cache_ratio']:.0%} cached") for c in cold],
            calls=len(cold)))

    gaps = [g for g in d["timing"]["gaps"] if g["dur"] >= UNTRACED_GAP_FLAG_S]
    if gaps:
        flags.append(_flag(
            "untraced-gap",
            f"{sum(g['dur'] for g in gaps):.2f} s of this turn ran inside spans with no child span to say what "
            f"happened (largest: {gaps[0]['name']}, {gaps[0]['dur']:.2f} s)",
            [_ev(g["node"], f"{g['name']}: {g['dur']:.2f} s from {g['start']:.2f} s") for g in gaps],
            seconds=round(sum(g["dur"] for g in gaps), 3)))

    long_turns = [t for t in talk.get("turns", []) if t["steps"] >= MANY_LLM_CALLS]
    if len(calls) >= MANY_LLM_CALLS or long_turns:
        parts = [f"{plural(len(calls), 'model call')} in this trace"]
        if long_turns:
            parts.append(f"earlier turns in its history took up to {max(t['steps'] for t in long_turns)} model steps")
        flags.append(_flag(
            "many-llm-calls", "; ".join(parts),
            [_ev(_call_ref(c), f"call at {c['start_s']:.2f} s, {c['dur_s']:.2f} s") for c in calls[:MANY_LLM_CALLS]]
            * (len(calls) >= MANY_LLM_CALLS)
            + [_ev(source, f"turn {t['index']}: {t['steps']} model steps") for t in long_turns],
            calls=len(calls), max_steps_per_turn=max([t["steps"] for t in long_turns] or [0])))

    nested = [c for c in calls if c["inner_id"]]
    if nested:
        flags.append(_flag(
            "nested-generations",
            f"{plural(len(nested), 'model call')} recorded twice (a framework GENERATION around a client GENERATION), so "
            "totals that add up generations count their tokens twice",
            [_ev(c["id"], f"{c['name']} wraps {c['inner_name']}") for c in nested], calls=len(nested)))

    tokens = sum(c["prompt_tokens"] + c["completion_tokens"] for c in calls)
    if tokens and not any(isinstance(c["cost"], int | float) and c["cost"] for c in calls) \
            and not trace.raw.get("totalCost"):
        models = sorted({str(c["model"]) for c in calls if c["model"]})
        flags.append(_flag(
            "no-cost", f"{tokens:,} tokens were used and the trace records no cost (no price for "
                       f"{', '.join(models) or 'its model'})",
            [_ev(_call_ref(calls[0]), "calculatedTotalCost is 0 or missing")], tokens=tokens, models=models))

    service = d["fingerprint"]["service_name"]
    if isinstance(service, str) and service.startswith("unknown_service"):
        node = next((n.id for n in trace.nodes
                     if (n.meta.get("resourceAttributes") or {}).get("service.name") == service), root)
        flags.append(_flag("unknown-service-name",
                           "The OpenTelemetry service name is not set, so traces can't be told apart by service",
                           [_ev(node, f"service.name = {service}")]))

    if _empty(trace.raw.get("output")):
        flags.append(_flag("empty-root-output", "The trace's output is empty: the reply isn't attached to the trace",
                           [_ev(root, "trace output is empty")]))

    state = d["bytes"]["repeated_state"]
    if state["count"] >= REPEATED_STATE_MIN_COUNT:
        flags.append(_flag(
            "state-logged-repeatedly",
            f"The agent's state is logged in full by {state['count']} framework spans: {state['bytes']:,} bytes, "
            f"{state['share']:.0%} of the trace",
            [_ev(n, "input holds the whole graph state") for n in state["nodes"]],
            spans=state["count"], bytes=state["bytes"], share=state["share"]))

    errors = talk.get("error_messages", [])
    if errors:
        flags.append(_flag(
            "error-in-history",
            f"{plural(len(errors), 'assistant message')} in the history reporting an error, kept in the context the "
            "model reads",
            [_in_message(source, f"turn {e['turn']}: {e['preview']}", e) for e in errors], messages=len(errors)))

    failed = [r for r in results if r["error"]]
    failed_spans = [s for s in spans if s["error"]]
    if failed or failed_spans:
        flags.append(_flag(
            "tool-errors", f"{plural(len(failed) + len(failed_spans), 'tool call')} returned an error",
            [_ev(s["id"], f"{s['name']}: {s['output_preview']}") for s in failed_spans]
            + [_in_message(source, f"turn {r['turn']}: {r['name']}: {r['preview']}", r) for r in failed],
            errors=len(failed) + len(failed_spans)))

    bad = [n for n in trace.nodes if n.level in ("ERROR", "WARNING")]
    if bad:
        flags.append(_flag("level-errors", f"{plural(len(bad), 'observation')} marked ERROR or WARNING",
                           [_ev(n.id, f"{n.level}: {preview(n.status or '')}") for n in bad], observations=len(bad)))

    found = d["privacy"]
    if found["email"] or found["phone"] or found["secret"]:
        node = next((n.id for n in trace.nodes if any(kind in ("email", "phone", "secret") for text in strings(n.raw)
                                                      for kind, _ in find(text))), root)
        kinds = [plural(found["email"], "e-mail address", "e-mail addresses"), plural(found["phone"], "phone number"),
                 plural(found["secret"], "credential")]
        extra = f", and {plural(found['long_number'], 'long number')} that may be IDs" if found["long_number"] else ""
        flags.append(_flag(
            "pii-in-trace",
            "Personal data or credentials are logged in the trace: "
            + ", ".join(k for k in kinds if not k.startswith("0 ")) + f"{extra} (values not shown)",
            [_ev(node, "first observation that holds one")], **found))

    links = d["public_links"]
    if links["count"]:
        flags.append(_flag(
            "public-links",
            f"The agent handed out {plural(links['count'], 'link')} that look{'s' if links['count'] == 1 else ''} "
            "reachable without signing in",
            [_ev(n, "a link with a /public/ path or presigned parameters") for n in links["nodes"]], links=links["count"],
            hosts=sorted(links["hosts"])))

    hot = [c for c in calls if c["tool_calls_out"] and isinstance(c["params"].get("temperature"), int | float)
           and c["params"]["temperature"] >= SAMPLING_TEMPERATURE]
    uncapped = [c for c in calls if c["params"] and _uncapped(c["params"])]
    if hot or uncapped:
        parts = []
        if hot:
            parts.append(f"{plural(len(hot), 'tool-calling model call')} sampling at temperature "
                         f"{max(c['params']['temperature'] for c in hot)}")
        if uncapped:
            parts.append(f"{plural(len(uncapped), 'call')} with no output-token cap")
        flags.append(_flag(
            "sampling", "; ".join(parts),
            [_ev(_call_ref(c), ", ".join(f"{k}={c['params'][k]}" for k in ("temperature", *CAP_KEYS)
                                         if k in c["params"])) for c in hot or uncapped],
            hot=len(hot), uncapped=len(uncapped)))

    if anatomy.get("tool_count", 0) >= TOOL_SPRAWL:
        top = ", ".join(f"{t['name']} ({t['chars']:,})" for t in anatomy["tools"][:5])
        flags.append(_flag(
            "tool-sprawl",
            f"Every call carries {anatomy['tool_count']} tool schemas ({anatomy['tool_schema_chars']:,} characters)",
            [_in_tools(trace, source, f"largest: {top}")], tools=anatomy["tool_count"],
            schema_chars=anatomy["tool_schema_chars"]))

    if anatomy.get("repeated_lines"):
        first = anatomy["repeated_lines"][0]
        flags.append(_flag(
            "duplicate-prompt-lines",
            f"{plural(len(anatomy['repeated_lines']), 'line')} repeated in the system prompt (one {first['count']} times)",
            [_in_message(source, f"×{r['count']}: {r['text']}", r) for r in anatomy["repeated_lines"]],
            lines=len(anatomy["repeated_lines"])))

    if anatomy.get("memory_blocks"):
        flags.append(_flag(
            "memory-in-prompt",
            "The system prompt carries stored memory ("
            + ", ".join(f"{b['tag']}: {b['chars']:,} characters" for b in anatomy["memory_blocks"])
            + "), sent with every call",
            [_in_message(source, f"<{b['tag']}> block", b) for b in anatomy["memory_blocks"]],
            blocks=len(anatomy["memory_blocks"])))

    agent = d.get("agent") or {}
    idle = [t for t in agent.get("tools", []) if t["offered"] and not t["calls"]]
    idle_chars = sum(t["schema_chars"] for t in idle)
    if len(idle) >= IDLE_TOOLS_MIN and idle_chars >= IDLE_SCHEMA_MIN_CHARS:
        shown = sum(1 for t in agent.get("turns", []) if t["steps"])
        flags.append(_flag(
            "idle-tools",
            f"{plural(len(idle), 'tool')} offered to the model ({idle_chars:,} characters of schemas) "
            f"{'was' if len(idle) == 1 else 'were'} never called in the {plural(shown, 'turn')} this trace shows",
            [_in_tools(trace, source, ", ".join(t["name"] for t in idle[:12]))], tools=len(idle),
            schema_chars=idle_chars, names=[t["name"] for t in idle]))

    repeats = sorted(((turn["index"], name, n) for turn in agent.get("turns", [])
                      for name, n in Counter(c["tool"] for s in turn["steps"] for c in s["calls"]).items()
                      if n >= REPEATED_CALLS_MIN), key=lambda r: -r[2])
    if repeats:
        flags.append(_flag(
            "repeated-tool-calls", "; ".join(f"{name} called {n} times in turn {i}" for i, name, n in repeats[:4]),
            [_in_message(source, f"turn {i}: {name} ×{n}", _first_step(agent, i, name)) for i, name, n in repeats],
            calls=repeats[0][2], tool=repeats[0][1], turn=repeats[0][0]))
    return flags
