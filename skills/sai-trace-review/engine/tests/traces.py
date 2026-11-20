"""Synthetic Langfuse trace exports for the agent-trace-review skill's script, built in code: never a real trace.
The engine is the installed `sai_trace` package."""

import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

# The engine's command line, run as a user runs it, and the skill's reference docs (the skill folder is two up).
CLI = [sys.executable, "-m", "sai_trace.cli"]
REFERENCES = Path(__file__).resolve().parents[2] / "references"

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


REPEATED_LINE = "NOTE: ANSWER IN ONE LANGUAGE ONLY, ALWAYS."
FLAGGED_SYSTEM = (f"# Role\nYou help travellers find cafés.\n{REPEATED_LINE}\n{REPEATED_LINE}\n{REPEATED_LINE}\n"
                  "<agent_memory>\n# User Profile\n- Email: person@example.com\n- Phone: 0912345678\n</agent_memory>\n")
MANY_TOOLS = [SEARCH_TOOL, FETCH_TOOL] + [
    {"type": "function", "function": {"name": f"mcp__docs_store__tool_{i:02d}", "description": "A guide tool.",
                                      "parameters": {"type": "object", "properties": {}}}} for i in range(24)]
PUBLIC_LINK = "https://files.example.com/public/u1/report.docx"


def call(name: str, args: dict, call_id: str) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def flagged_rows():
    """harness_rows with every problem a flag looks for, except many calls, heavy prompts and a cold cache."""
    history = [
        {"role": "system", "content": FLAGGED_SYSTEM},
        {"role": "user", "content": "[Mon 2026-01-05 09:00] Find cafés"},
        {"role": "assistant", "content": "", "tool_calls": [call("load_skill", {"name": "guide"}, "c1"),
                                                             call("lookup", {"q": "cafés"}, "c2")]},
        {"role": "tool", "tool_call_id": "c1", "content": "x" * 600 + "\n\n[... truncated: 1234 more characters]"},
        {"role": "tool", "tool_call_id": "c2",
         "content": "Tool result too large, saved in the filesystem at /large_tool_results/c2"},
        {"role": "assistant", "content": "", "tool_calls": [call("read_file", {"file_path": "/large_tool_results/c2"},
                                                                 "c3")]},
        {"role": "tool", "tool_call_id": "c3", "content": "y" * 25000},
        {"role": "assistant", "content": "An unexpected error occurred (AttributeError). Please retry."},
        {"role": "user", "content": "[Mon 2026-01-05 09:02] again"},
        {"role": "assistant", "content": "", "tool_calls": [call("search", {"q": "café"}, "c4")]},
        {"role": "tool", "tool_call_id": "c4", "content": ESCAPED_RESULT},
        {"role": "assistant", "content": "", "tool_calls": [call("edit_file", {"path": "/tmp/plan.json"}, "c5")]},
        {"role": "tool", "tool_call_id": "c5", "content": "Error editing file: status_code: 400, body: no match"},
    ]
    state = {"messages": ["m" * 60000]}
    rows = []
    for row in harness_rows():
        obs_id, parent, type_, name, start, end, fields = row
        fields = dict(fields)
        if obs_id in ("gen-client-0001", "gen-client-0002"):
            messages = history[:2] if obs_id == "gen-client-0001" else history
            fields["input"] = {"tools": MANY_TOOLS, "messages": messages}
        if obs_id.startswith("mw-"):
            fields["input"] = state
        if obs_id == "tool-search-001":
            fields["output"] = {"content": f"Saved the plan: {PUBLIC_LINK}", "status": "success"}
        if obs_id == "code-span-0001":
            fields.update(level="WARNING", statusMessage="slow start")
        rows.append((obs_id, parent, type_, name, start, end, fields))
    return rows


def busy_rows():
    """Four model calls in one turn, one of them a 120,000-token prompt with nothing cached."""
    rows = [("root-span-0001", None, "SPAN", "turn", 0.0, 8.0, {})]
    for i, (prompt, cached) in enumerate([(120000, 0), (12000, 11000), (12500, 12000), (13000, 12500)]):
        fields = {"model": "vendor/model-x", "timeToFirstToken": 0.4, "output": {"content": "ok"},
                  "input": {"messages": [{"role": "user", "content": "go"}]},
                  "modelParameters": {"temperature": 0.2, "max_tokens": 512}, "calculatedTotalCost": 0.01}
        fields.update(usage(prompt, cached, 100))
        rows.append((f"busy-gen-{i:05d}", "root-span-0001", "GENERATION", "ChatModel", 2.0 * i, 2.0 * i + 1.5, fields))
    return rows


def clean_rows():
    """One quick call, priced, capped, named service: nothing to flag."""
    meta = {"resourceAttributes": {"service.name": "cafe-agent"}, "scope": {"name": "langfuse-sdk", "version": "4.0"}}
    fields = {"model": "vendor/model-x", "timeToFirstToken": 0.3, "output": {"content": "Three cafés nearby."},
              "input": {"messages": [{"role": "system", "content": "You help travellers."},
                                     {"role": "user", "content": "cafés?"}]},
              "modelParameters": {"temperature": 0.2, "max_tokens": 512}, "calculatedTotalCost": 0.002,
              "metadata": meta}
    fields.update(usage(400, 300, 20))
    return [("root-span-0001", None, "SPAN", "turn", 0.0, 1.0, {"metadata": meta}),
            ("clean-gen-0001", "root-span-0001", "GENERATION", "ChatModel", 0.05, 0.95, fields)]


# ---- an agent with MCP servers, a sandbox, skills and a client: for the anatomy ---------------------------------

def tool(name: str, params: dict | None = None, required: tuple = (), description: str = "A tool.") -> dict:
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": {"type": "object", "properties": params or {},
                                                            "required": list(required)}}}


IDLE_TOOLS = [tool(name, {"spec": {"type": "string"}}, description="An interface tool. " * 60)
              for name in ("render_chart", "show_weather", "show_widget", "run_workflow", "current_agent_state")]
AGENT_TOOLS = [
    tool("mcp__kb__search", {"q": {"type": "string"}}), tool("mcp__kb__get_content", {"doc_id": {}}, ("doc_id",)),
    tool("lookup", {"term": {}}), tool("mcp__web__search", {"query": {}}),
    tool("read_file", {"file_path": {}}), tool("write_file", {"file_path": {}, "content": {}}),
    tool("edit_file", {"file_path": {}}), tool("ls", {"path": {}}), tool("grep", {"pattern": {}, "path": {}}),
    tool("execute", {"command": {}}), tool("load_skill", {"name": {}}), tool("import_skill", {"name": {}}),
    tool("show_artifact", {"identifier": {}}), tool("write_todos", {"todos": {}}),
    tool("make_link", {"absolute_file_path": {}}), *IDLE_TOOLS,
]
AGENT_CONFIG = {"args": [{"session_state": {}}, {
    "kind": "DeepAgent",
    "advances": {"main_agent": {"client_tools": ["show_artifact"], "sandbox": True},
                 "sandbox": {"engine": "box", "pool": {"prewarm": True, "size": 4},
                             "host": "sandbox.internal.example.com", "timeout": 30},
                 "subagents": []},
    "payload": {"skills": {"skillName": ["report-writer", "notes", "Bad Name With Spaces"]},
                "selected_tools": [{"kind": "mcp", "server": "kb", "tool": "lookup"}]}}]}
SKILL_RESULT = "s" * 1960 + "\n\n[... truncated: 500 more characters]"
EVICTED_NOTE = "Tool result too large, saved in the filesystem at /large_tool_results/call_abc123"
BUILD = "cd /skills/global/report-writer && python3 tools/build.py --name 'Jane Roe' /tmp/payload.json"
UPLOAD = "/projects/6adb82532147f736e294b4ef/uploads/jane.doe@example.com.md"
OUTPUT = "/sessions/1f3e333d-3d47-4704-b1fa-e5cae20819b2/outputs/memo.docx"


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


def memo_turn() -> list[dict]:
    """Turn 1 of the synthetic agent: skills, two MCP calls in one step (one moved to a file), the sandbox at work,
    a link and a client tool, then the answer."""
    return [
        {"role": "user", "content": "[Mon 2026-01-05 09:00] Draft the memo"},
        *steps([("load_skill", {"name": "report-writer"}, SKILL_RESULT)],
               [("import_skill", {"name": "notes"}, "Imported notes")],
               [("mcp__kb__search", {"q": "memo"}, ESCAPED_RESULT),
                ("mcp__kb__get_content", {"doc_id": "d1"}, EVICTED_NOTE)],
               [("read_file", {"file_path": "/large_tool_results/call_abc123"}, "r" * 30000)],
               [("ls", {"path": "/skills/global/report-writer"}, "tools/\nSKILL.md")],
               [("write_file", {"file_path": "/tmp/payload.json", "content": '{"signer": "Jane Roe"}'}, "Updated")],
               *[[("execute", {"command": BUILD}, "Built the memo")]] * 5,
               [("execute", {"command": "python3 /tmp/fix_jane.py"}, "fixed")],
               [("edit_file", {"file_path": "/tmp/payload.json", "old_string": "a", "new_string": "b"},
                 "Error: status_code: 400, body: no match")],
               [("read_file", {"file_path": UPLOAD}, "upload text")],
               [("make_link", {"absolute_file_path": OUTPUT}, "https://files.example.com/s/abc")],
               [("show_artifact", {"identifier": "memo"}, "shown")]),
        {"role": "assistant", "content": "The memo is ready."},
    ]


def agent_rows(history: list[dict], user: str, current: list, *, tools: list | None = None,
               config: dict | None = None, timed: bool = True) -> list[tuple]:
    """A plan engine around a deep agent: the agent span holds its configuration, and each step of the current turn
    is a model call (with the tool schemas and the history so far), then its tool's TOOL span when `timed`.
    `current` holds (name, args, result) tool steps and ends with the answer text."""
    graph = {"metadata": {"is_langchain_root": True, "langgraph_step": 1}}
    rows = [("root-span-0001", None, "SPAN", "plan-abc", 0.0, 40.0, {}),
            ("plan-span-0001", "root-span-0001", "SPAN", "execute_plan", 0.01, 39.9, {}),
            ("agent-span-0001", "plan-span-0001", "SPAN", "execute_agent_task", 0.1, 39.5,
             {"input": config or AGENT_CONFIG}),
            ("graph-chain-001", "agent-span-0001", "CHAIN", "LangGraph", 1.0, 39.0, graph),
            ("mw-before-0001", "graph-chain-001", "AGENT", "PatchToolCallsMiddleware.before_agent", 1.0, 1.01,
             {"metadata": {"langgraph_node": "PatchToolCallsMiddleware.before_agent"}})]
    messages = [{"role": "system", "content": "# Role\nYou draft memos."}, *history, {"role": "user", "content": user}]
    t = 1.1
    for i, step in enumerate(current, 1):
        out = ({"role": "assistant", "content": step} if isinstance(step, str) else
               {"role": "assistant", "content": "", "tool_calls": [call(step[0], step[1], f"cur{i}")]})
        fields = client_call(list(messages), out, 20000 + 100 * i, 19000, 40, 0.4)
        fields["input"] = {"tools": tools or AGENT_TOOLS, "messages": list(messages)}
        rows.append((f"model-chain-{i:03d}", "graph-chain-001", "CHAIN", "model", t, t + 1.0,
                     {"metadata": {"langgraph_node": "model"}}))
        rows.append((f"gen-client-{i:04d}", f"model-chain-{i:03d}", "GENERATION", "OpenAI-generation", t + 0.01,
                     t + 1.0, fields))
        for k, name in enumerate(("LastMiddleware", "TodoListMiddleware")):
            rows.append((f"mw-after-{i:02d}{k}", "graph-chain-001", "CHAIN", f"{name}.after_model",
                         t + 1.0 + 0.01 * k, t + 1.005 + 0.01 * k, {"metadata": {"langgraph_node": f"{name}.after_model"}}))
        t += 1.1
        if isinstance(step, str):
            break
        name, args, result = step
        if timed:
            rows.append((f"tool-span-{i:04d}", "graph-chain-001", "TOOL", name, t, t + 0.25,
                         {"input": args, "output": {"content": result, "status": "success", "tool_call_id": f"cur{i}"}}))
        t += 0.3
        messages += [out, {"role": "tool", "tool_call_id": f"cur{i}", "content": result}]
    rows.append(("mw-agent-00001", "graph-chain-001", "AGENT", "LastMiddleware.after_agent", t, t + 0.01,
                 {"metadata": {"langgraph_node": "LastMiddleware.after_agent"}}))
    return rows


TODO_STEP = ("write_todos", {"todos": [{"content": "send", "status": "done"}]}, "Updated todos")


def agent_trace() -> dict:
    """The synthetic agent: turn 1 in its history, turn 2 (a timed to-do update, then thanks) current."""
    return build_trace(agent_rows(memo_turn(), "[Mon 2026-01-05 09:05] thanks", [TODO_STEP, "You're welcome."]),
                       trace_id="trace-agent-0001")


def agent_session_trace() -> dict:
    """The same session one turn later: turns 1 and 2 replayed (untimed) in its history, turn 3 current."""
    turn_two = [{"role": "user", "content": "[Mon 2026-01-05 09:05] thanks"},
                *steps([TODO_STEP], prefix="t"), {"role": "assistant", "content": "You're welcome."}]
    return build_trace(agent_rows(memo_turn() + turn_two, "[Mon 2026-01-05 09:10] send it",
                                  [("mcp__kb__search", {"q": "memo"}, "two results"), "Sent."]),
                       trace_id="trace-agent-0002")


def other_agent_trace() -> dict:
    """A differently set-up agent of the same platform: an OCR server instead of the web one, another session."""
    tools = [t for t in AGENT_TOOLS if t["function"]["name"] != "mcp__web__search"] + [tool("mcp__ocr__read", {"file": {}})]
    return build_trace(agent_rows([], "[Mon 2026-01-05 10:00] read the scan",
                                  [("mcp__ocr__read", {"file": "/tmp/scan.png"}, "the scanned text"), "Done."],
                                  tools=tools),
                       trace_id="trace-other-0001", sessionId="session-other")


# ---- analyses for check and report tests -----------------------------------------------------------------------

# A recommendation whose fix no NVIDIA product carries says so (`stack: none`, and why): where the digest keeps the
# catalog, every recommendation names its stack or says this.
NO_STACK_WHY = "The fix is in the agent's own client code: no NVIDIA product changes how it serializes tool results."

# A synthetic NVIDIA stack catalog as a digest keeps it (stacks.snapshot): one entry of each maturity, a data-model
# entry, an entry whose documentation is on the Blueprints organization, and retired products with none, one, two and
# three replacements. Its date differs from the shipped catalog's, so that a test sees which one a page names.
STACKS = {
    "version": "2026-10-01", "reviewed": "2026-10-15",
    "entries": [
        {"id": "synthetic-serving", "name": "Synthetic Serving", "maturity": "ga", "owner": "application",
         "doc": "https://docs.nvidia.com/synthetic/serving", "doc_title": "Synthetic Serving documentation"},
        {"id": "synthetic-router", "name": "Synthetic Router", "maturity": "preview", "owner": "application",
         "doc": "https://github.com/ai-dynamo/synthetic-router", "doc_title": "Synthetic Router README"},
        {"id": "synthetic-cache", "name": "Synthetic Cache", "maturity": "beta", "owner": "application",
         "doc": "https://developer.nvidia.com/synthetic-cache", "doc_title": "Synthetic Cache overview"},
        {"id": "synthetic-voice", "name": "Synthetic Voice", "maturity": "early-access", "owner": "application",
         "doc": "https://build.nvidia.com/synthetic/voice", "doc_title": "Synthetic Voice early access"},
        {"id": "synthetic-legacy", "name": "Synthetic Legacy", "maturity": "deprecated", "owner": "application",
         "doc": "https://docs.nvidia.com/synthetic/legacy", "doc_title": "Synthetic Legacy documentation"},
        {"id": "synthetic-guard", "name": "Synthetic Guard", "maturity": "unlabeled", "owner": "application",
         "doc": "https://github.com/NVIDIA-AI-Blueprints/synthetic-guard", "doc_title": "Synthetic Guard blueprint"},
        {"id": "synthetic-tuner", "name": "Synthetic Tuner", "maturity": "unlabeled", "owner": "data-model",
         "doc": "https://docs.nvidia.com/synthetic/tuner", "doc_title": "Synthetic Tuner documentation"},
    ],
    "retired": [
        {"id": "synthetic-old", "name": "Synthetic Old", "replaced_by": ["synthetic-serving", "synthetic-router"]},
        {"id": "synthetic-older", "name": "Synthetic Older", "replaced_by": ["synthetic-serving"]},
        {"id": "synthetic-oldest", "name": "Synthetic Oldest",
         "replaced_by": ["synthetic-serving", "synthetic-router", "synthetic-cache"]},
        {"id": "synthetic-orphan", "name": "Synthetic Orphan", "replaced_by": []},      # NVIDIA names no replacement
    ],
}


# A second finding for analyses with several recommendations: it cites a flag the flagged trace raises.
FINDING_F2 = {"id": "F2", "title": "A turn waits on untraced time", "dimension": "latency", "severity": "low",
              "confidence": "likely", "detail": "A turn takes {{traces[0].timing.total|s}}.",
              "evidence": [{"trace": "flagged", "flag": "untraced-gap"}]}


def stack_rec(number: int, *stacks: str, addresses: tuple = ("F1",), why: str | None = None) -> dict:
    """Recommendation R<number>, addressing `addresses`, whose stack fit is the catalog ids `stacks`, each with a how of
    its own, or none, with `why`, when there are no ids."""
    fit = ({"stack": [{"id": name, "how": f"{name} carries the fix of R{number}."} for name in stacks]} if stacks
           else {"stack": "none", "stack_why": why or "No NVIDIA product changes the agent's own wording."})
    return {"id": f"R{number}", "title": f"Fix number {number}", "priority": "now", "effort": "S",
            "addresses": list(addresses), "steps": [f"Do step {number}."],
            "expected": f"The effect of R{number} shows in the next review.", **fit}


def rewrite_stacks(run: Path, stacks: dict | None = STACKS) -> None:
    """The run's digest as if it were made with another catalog: its `stacks` snapshot replaced by `stacks`, or left out
    with None, as in a digest made before the catalog existed."""
    path = Path(run) / "digest.json"
    digest = json.loads(path.read_text())
    if stacks is None:
        digest.pop("stacks", None)
    else:
        digest["stacks"] = stacks
    path.write_text(json.dumps(digest))


KNOWN = {"stack:demo/concept:public-one": "public", "stack:demo/concept:secret-one": "internal"}
HIGH_FLAGS = ("escaped-tool-results", "truncated-tool-output", "error-in-history", "pii-in-trace")
VALID = {
    "title": "Synthetic harness review",
    "level": "public",
    "audience": "customer",
    "summary": ["Escaped tool results add about 30% to one prompt.",
                "A turn takes {{traces[0].timing.total|s}}; their goal: p95 under 5 s."],
    "harness": {"narrative": "A plan engine runs an agent loop.",
                "lanes": [{"name": "Plan engine", "steps": [{"label": "Code node", "note": "rewrites paths"}]},
                          {"name": "Agent loop", "loop": True,
                           "steps": [{"label": "Model", "finding": "F1"}, {"label": "Tools"}]}],
                "components": [], "unknowns": ["what happens before the graph starts"]},
    "findings": [{
        "id": "F1", "title": "Tool results are sent escaped", "dimension": "context", "severity": "high",
        "confidence": "confirmed",
        "detail": "The second call carries {{traces[0].llm_calls[1].composition.escape_overhead|int}} escape tokens.",
        "evidence": [{"trace": "flagged", "observation": "gen-client-0002", "metric": "traces[0].llm_calls[1].escapes"}]
                    + [{"trace": "flagged", "flag": code} for code in HIGH_FLAGS]}],
    "recommendations": [{"id": "R1", "title": "Send tool results as UTF-8 text", "priority": "now", "effort": "S",
                         "addresses": ["F1"], "steps": ["Decode the content blocks before the model call."],
                         "expected": "About a third fewer prompt tokens on tool-heavy turns.",
                         "stack": "none", "stack_why": NO_STACK_WHY,
                         "nvidia": [{"ref": "stack:demo/concept:public-one", "why": "an example"}]}],
    "questions": ["Which client serialises tool results?"],
}


def fake_resolve(ref: str, level: str):
    return (ref in KNOWN), KNOWN.get(ref)


def make_run(tmp_path: Path, raws: dict[str, dict]) -> Path:
    from sai_trace.digest import build, write

    files = []
    for name, raw in raws.items():
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(raw))
        files.append(path)
    run = tmp_path / "run"
    write(build(files, tokenizer="chars"), run)
    return run


UNJUDGED_NOTE = "The traces don't hold what this rule needs."


def judged_rest(run: Path, block: list) -> list:
    """`block`, then a not-seen entry with a short synthetic note (UNJUDGED_NOTE) for each judgment rule of the run's
    digest that its traces can show (neither "not visible in traces" nor scoped to a platform no trace shows) and
    `block` leaves out, in the rulebook's order: check refuses an analysis without an entry for each (rulings P33 and
    P34). Read with the engine's own scope reading. `block` as it is where the digest keeps no rulebook (one made before
    the checks) or isn't written yet."""
    from sai_trace.practice_checks import unseen_scope
    from sai_trace.practices import NOT_VISIBLE

    path = Path(run) / "digest.json"
    digest = json.loads(path.read_text()) if path.is_file() else {}
    kept = digest.get("practices")
    rules = kept.get("rules") if isinstance(kept, dict) else None
    if not isinstance(rules, list):
        return list(block)
    given = {entry.get("id") for entry in block if isinstance(entry, dict)}
    return [*block, *({"id": rule["id"], "status": "not-seen", "note": UNJUDGED_NOTE} for rule in rules
                      if rule["kind"] == "judgment" and rule["id"] not in given
                      and rule["observe"].strip() != NOT_VISIBLE and not unseen_scope(rule["scope"], digest["traces"]))]


def write_analysis(run: Path, data: dict, *, judge_rest: bool = True) -> None:
    """Writes `data` as the run's analysis.yaml. The one place the test suite meets check's rule that an analysis
    judges every judgment rule its digest's traces can show (P34): by default its practices block (an empty one when it
    has none) first gets the judged rest (judged_rest), so every fixture written without it stays valid. A practices
    block that isn't a list is written as it is, and so is everything with `judge_rest=False`, for a test of what check
    says of a missing entry."""
    import yaml

    block = data.get("practices") if isinstance(data, dict) else None
    if judge_rest and isinstance(data, dict) and (block is None or isinstance(block, list)):
        filled = judged_rest(run, block or [])
        if filled != (block or []):
            data = {**data, "practices": filled}
    (run / "analysis.yaml").write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False))


AGENT_BLOCK = {
    "summary": "The agent loads a skill, searches its store, then drafts in its sandbox: "
               "{{trace:agent.agent.shell.calls|int}} shell calls in one turn.",
    "names": {"agent-1": "Memo bot", "agent-2": "Scan bot"},
    "servers": [{"name": "kb", "kind": "knowledge", "role": "Searches the document store.", "finding": "F1"},
                {"name": "web", "kind": "web", "role": "Searches the web."},
                {"name": "ocr", "kind": "documents", "role": "Reads scans."}],
    "sources": {"make_link": "platform"},
    "sequences": [{"trace": "agent", "turn": 1, "title": "Drafting the memo"}],
    "marks": {"shell": "F2", "files:/large_tool_results": "F1"},
    "notes": {"flows": "Results move through the sandbox before the model reads them.",
              "turns": "The first turn does most of the work."},
    "unknowns": ["how the MCP servers are connected"],
}
AGENT_VALID = {
    "title": "Synthetic agent review",
    "level": "public",
    "audience": "customer",
    "summary": ["The agent repairs its own payloads in the sandbox."],
    "harness": {"lanes": [{"name": "Agent loop", "loop": True,
                           "steps": [{"label": "Model", "finding": "F1"}, {"label": "Tools"}]}]},
    "findings": [
        {"id": "F1", "title": "Tool results are escaped", "dimension": "context", "severity": "high",
         "confidence": "confirmed", "detail": "MCP results arrive as escaped JSON.",
         "evidence": [{"trace": "agent", "flag": "escaped-tool-results"}]},
        {"id": "F2", "title": "The shell repairs its own payloads", "dimension": "tools", "severity": "medium",
         "confidence": "confirmed", "detail": "The generator runs again and again.",
         "evidence": [{"trace": "agent", "flag": "repeated-tool-calls"}]}],
    "recommendations": [{"id": "R1", "title": "Send tool results as text", "priority": "now", "effort": "S",
                         "addresses": ["F1", "F2"], "steps": ["Decode the content blocks."],
                         "expected": "Smaller prompts.", "stack": "none", "stack_why": NO_STACK_WHY}],
    "questions": ["Which client serialises tool results?"],
    "agent": AGENT_BLOCK,
}


def make_agent_run(tmp_path: Path, analysis: dict | None = None) -> Path:
    """A run of the synthetic agent, the same session a turn later and a second configuration, with an analysis."""
    run = make_run(tmp_path, {"agent": agent_trace(), "session": agent_session_trace(), "other": other_agent_trace()})
    write_analysis(run, analysis or AGENT_VALID)
    return run


# ---- A review folder, as `sai-trace digest` makes one from trace files ---------------------------------------------

REVIEW = "review"                    # the review folder's name, which names the review in its summary files
LABEL = "Synthetic review"           # the label its review.json gives it


def cli(*args, env=None, cwd=None) -> subprocess.CompletedProcess:
    """The command line, run as a user runs it: sai-trace <args>."""
    return subprocess.run([*CLI, *map(str, args)], capture_output=True, text=True, timeout=120, check=False, env=env,
                          cwd=cwd)


@dataclass
class Review:
    """The trace files (in a folder of their own) and the review folder that covers them."""
    traces: Path
    files: list[Path]
    review_dir: Path


def make_review(tmp_path: Path, raws: dict, *, select: list[tuple[str, int]] | None = None,
                label: str = LABEL) -> Review:
    """Trace files (stem → content) in <tmp_path>/traces, and the review folder <tmp_path>/review, whose review.json
    covers them as `digest` writes it: every trace, or the (stem, n) pairs of `select`. No digest yet."""
    from sai_trace.review import write_review

    traces = tmp_path / "traces"
    traces.mkdir(parents=True)
    files = []
    for stem, content in raws.items():
        path = traces / f"{stem}.json"
        path.write_text(json.dumps(content))
        files.append(path)
    review = Review(traces, files, tmp_path / REVIEW)
    write_review(review.review_dir, files, select, label)
    return review


def make_review_run(tmp_path: Path, raws: dict, **kwargs) -> Review:
    """make_review, then the review's digest written through the library, as the engine's digest command would."""
    from sai_trace.digest import build, write

    review = make_review(tmp_path, raws, **kwargs)
    write(build(review.files, tokenizer="chars", select=kwargs.get("select")), review.review_dir)
    return review
