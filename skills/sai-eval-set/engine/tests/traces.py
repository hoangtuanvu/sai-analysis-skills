"""Synthetic Langfuse trace exports, built in code: never a real trace. The builders are excerpted from
sai-trace-review's tests/traces.py; the engine is the installed `sai_evalset` package."""

import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta

# The engine's command line, run as a user runs it.
CLI = [sys.executable, "-m", "sai_evalset.cli"]

T0 = datetime(2026, 1, 5, 9, 0, 0, tzinfo=UTC)


def iso(seconds: float | None) -> str | None:
    if seconds is None:
        return None
    return (T0 + timedelta(seconds=seconds)).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def build_trace(rows, *, trace_id="trace-synthetic-0001", name="synthetic-plan", output=None, user_input=None,
                service="unknown_service", **extra) -> dict:
    """rows: (id, parent, type, name, start_s, end_s, fields) with Langfuse observation fields in `fields`."""
    observations = []
    for obs_id, parent, type_, obs_name, start, end, fields in rows:
        fields = dict(fields or {})
        observation = {
            "id": obs_id, "parentObservationId": parent, "type": type_, "name": obs_name,
            "startTime": iso(start), "endTime": iso(end), "level": fields.pop("level", "DEFAULT"),
            "statusMessage": fields.pop("statusMessage", None), "input": fields.pop("input", None),
            "output": fields.pop("output", None), "model": fields.pop("model", None),
            "latency": None if end is None else round(end - start, 3),
        }
        observation["metadata"] = fields.pop("metadata", {
            "resourceAttributes": {"service.name": service, "telemetry.sdk.version": "1.0.0"},
            "scope": {"name": "langfuse-sdk", "version": "4.0.0"},
        })
        observation.update(fields)
        observations.append(observation)
    ends = [r[5] for r in rows if r[5] is not None] or [0.0]
    trace = {
        "id": trace_id, "name": name, "timestamp": iso(0.0), "latency": round(max(ends), 3),
        "sessionId": "session-synthetic", "userId": "user-synthetic", "public": False,
        "input": {"user_query": {"role": "user", "content": user_input or "What changed last week?"}},
        "output": {"output": {}} if output is None else output,
        "metadata": {"ls_integration": "deepagents", "versions": "{'deepagents': '0.0.1'}"},
        "totalCost": 0, "observations": observations,
    }
    trace.update(extra)
    return trace


SEARCH_TOOL = {"type": "function", "function": {"name": "search", "description": "Search the café guide.",
                                                 "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}


FETCH_TOOL = {"type": "function", "function": {"name": "fetch", "description": "Fetch one guide page.",
                                                "parameters": {"type": "object", "properties": {"url": {"type": "string"}}}}}


SYSTEM = [{"type": "text", "text": "# Role\nYou help travellers find cafés.\n# Tools\nUse search before answering.\n"}]


USER = "[Mon 2026-01-05 09:00] Find cafés near the station"


SEARCH_CALL = {"id": "call_search_1", "type": "function", "function": {"name": "search", "arguments": '{"q": "café"}'}}


# An MCP tool result as some clients send it: the content-block list JSON-encoded with ASCII escapes.
ESCAPED_RESULT = json.dumps([{"type": "text", "text": "Café ñandú near the station. " * 40}])


def usage(prompt: int, cached: int, output: int, cache_key: str = "input_cache_read") -> dict:
    return {"promptTokens": prompt, "completionTokens": output, "totalTokens": prompt + output,
            "usageDetails": {"input": prompt - cached, cache_key: cached, "output": output, "total": prompt + output}}


def client_call(messages: list, output, prompt: int, cached: int, completion: int, ttft: float, **extra) -> dict:
    """A client GENERATION (an OpenAI-style request) with its usage."""
    fields = {"model": "vendor/model-x", "input": {"tools": [SEARCH_TOOL, FETCH_TOOL], "messages": messages},
              "output": output, "timeToFirstToken": ttft,
              "modelParameters": {"temperature": 1, "max_tokens": "Infinity", "top_p": 1},
              "metadata": {"finish_reason": "tool_calls" if isinstance(output, dict) and output.get("tool_calls")
                           else "stop"}}
    fields.update(usage(prompt, cached, completion))
    fields.update(extra)
    return fields


def wrapper_call(prompt: int, cached: int, completion: int) -> dict:
    """The framework's GENERATION around a client call: LangChain-style messages, its own copy of the usage."""
    fields = {"model": "Org/model-x", "input": [{"type": "system", "content": "You help travellers find cafés."},
                                                {"type": "human", "content": USER}]}
    fields.update(usage(prompt, cached, completion, cache_key="input_cached_tokens"))
    return fields


def harness_rows():
    """A plan engine around a LangGraph agent: two model calls (each a wrapper GENERATION around a client one),
    one tool, middleware hooks, a send step, and 0.85 s of agent set-up nobody traced."""
    graph = {"metadata": {"is_langchain_root": True, "langgraph_step": 1}}
    first = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}]
    second = first + [{"role": "assistant", "content": "", "tool_calls": [SEARCH_CALL]},
                      {"role": "tool", "tool_call_id": "call_search_1", "content": ESCAPED_RESULT}]
    call_out = {"role": "assistant", "content": "", "tool_calls": [SEARCH_CALL]}
    answer = {"role": "assistant", "content": "Three cafés are a short walk from the station."}
    return [
        ("root-span-0001", None, "SPAN", "plan-abc", 0.0, 5.0, {}),
        ("plan-span-0001", "root-span-0001", "SPAN", "execute_plan", 0.01, 4.99, {}),
        ("code-span-0001", "plan-span-0001", "SPAN", "execute_code_task", 0.05, 0.15, {}),
        ("agent-span-0001", "plan-span-0001", "SPAN", "execute_agent_task", 0.15, 4.8, {}),
        ("graph-chain-001", "agent-span-0001", "CHAIN", "LangGraph", 1.0, 4.5, graph),
        ("mw-before-0001", "graph-chain-001", "AGENT", "PatchToolCallsMiddleware.before_agent", 1.0, 1.01,
         {"metadata": {"langgraph_node": "PatchToolCallsMiddleware.before_agent"}}),
        ("model-chain-001", "graph-chain-001", "CHAIN", "model", 1.01, 2.5, {"metadata": {"langgraph_node": "model"}}),
        ("gen-wrap-00001", "model-chain-001", "GENERATION", "ChatWrapper", 1.02, 2.5, wrapper_call(10000, 9900, 50)),
        ("gen-client-0001", "gen-wrap-00001", "GENERATION", "OpenAI-generation", 1.03, 2.5,
         client_call(first, call_out, 10000, 9900, 50, 0.47)),
        ("mw-after-00001", "graph-chain-001", "CHAIN", "LastMiddleware.after_model", 2.5, 2.52,
         {"metadata": {"langgraph_node": "LastMiddleware.after_model"}}),
        ("tools-chain-001", "graph-chain-001", "CHAIN", "tools", 2.52, 3.0, {"metadata": {"langgraph_node": "tools"}}),
        ("tool-search-001", "tools-chain-001", "TOOL", "search", 2.52, 3.0,
         {"input": {"q": "café"}, "output": {"content": ESCAPED_RESULT, "status": "success"}}),
        ("model-chain-002", "graph-chain-001", "CHAIN", "model", 3.0, 4.4, {"metadata": {"langgraph_node": "model"}}),
        ("gen-wrap-00002", "model-chain-002", "GENERATION", "ChatWrapper", 3.01, 4.4, wrapper_call(10400, 9900, 80)),
        ("gen-client-0002", "gen-wrap-00002", "GENERATION", "OpenAI-generation", 3.02, 4.4,
         client_call(second, answer, 10400, 9900, 80, 0.5)),
        ("mw-agent-00001", "graph-chain-001", "AGENT", "LastMiddleware.after_agent", 4.4, 4.41,
         {"metadata": {"langgraph_node": "LastMiddleware.after_agent"}}),
        ("send-span-0001", "agent-span-0001", "SPAN", "execute_send_message", 4.5, 4.7, {}),
    ]


def call(name: str, args: dict, call_id: str) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def steps(*plan: list[tuple[str, dict, str]], prefix: str = "a") -> list[dict]:
    """Assistant steps and their tool results: each item of `plan` is one step's (name, args, result) calls."""
    out, n = [], 0
    for calls_and_results in plan:
        ids = [f"{prefix}{n + k + 1}" for k in range(len(calls_and_results))]
        n += len(calls_and_results)
        out.append({"role": "assistant", "content": "",
                    "tool_calls": [call(name, args, cid) for (name, args, _), cid in zip(calls_and_results, ids,
                                                                                          strict=True)]})
        out += [{"role": "tool", "tool_call_id": cid, "content": result}
                for (_, _, result), cid in zip(calls_and_results, ids, strict=True)]
    return out


def cli(*args, env=None, cwd=None) -> subprocess.CompletedProcess:
    """The command line, run as a user runs it: sai-evalset <args>."""
    return subprocess.run([*CLI, *map(str, args)], capture_output=True, text=True, timeout=120, check=False, env=env,
                          cwd=cwd)
