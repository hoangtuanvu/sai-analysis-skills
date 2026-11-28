"""Tools in the harness: Harbor's MCP servers mapped to connections, descriptions overridden, tools gated."""

from __future__ import annotations

from datetime import timedelta

import pytest
from langchain_core.tools import StructuredTool

import http_mcp
from legal_harness import tools as harness_tools
from legal_harness.agent_folder import ToolOverride
from legal_harness.errors import HarnessError
from legal_harness.tools import BUILTIN_TOOLS, ToolGate, ToolSetError, apply_overrides, load_mcp_tools, mcp_connections
from tool_fakes import mcp_like


# What every connection carries: the longest the harness waits for an answer to any one MCP request (a tool call included).
WAIT = {"read_timeout_seconds": timedelta(seconds=harness_tools.MCP_CALL_TIMEOUT)}


# --- Harbor's mcp_servers -> langchain-mcp-adapters connections -----------------------------------------------------


def test_a_stdio_server_becomes_a_stdio_connection():
    servers = [{"name": "w", "transport": "stdio", "url": None, "command": "/opt/venv/bin/python", "args": ["-m", "x"]}]
    assert mcp_connections(servers) == {
        "w": {"transport": "stdio", "command": "/opt/venv/bin/python", "args": ["-m", "x"], "session_kwargs": WAIT}
    }


def test_an_http_server_becomes_a_streamable_http_connection_and_keeps_its_headers():
    servers = [
        {"name": "a", "transport": "streamable-http", "url": "http://h/mcp", "command": None, "args": [], "headers": {"X-Team": "to4"}},
        {"name": "b", "transport": "sse", "url": "http://h/sse", "command": None, "args": []},
    ]
    assert mcp_connections(servers, env={}) == {
        "a": {"transport": "streamable_http", "url": "http://h/mcp", "headers": {"X-Team": "to4"}, "session_kwargs": WAIT},
        "b": {"transport": "sse", "url": "http://h/sse", "session_kwargs": WAIT},
    }


# --- header templates: Harbor hands the graph the headers as the task wrote them, `${VAR}` and all ----------------------


def http_server(headers: dict[str, str]) -> list[dict]:
    return [{"name": "remote", "transport": "streamable-http", "url": "http://h/mcp", "command": None, "args": [], "headers": headers}]


def headers_of(headers: dict[str, str], env: dict[str, str]) -> dict[str, str]:
    return mcp_connections(http_server(headers), env=env)["remote"]["headers"]


def test_a_header_template_is_expanded_from_the_environment_the_way_harbors_resolver_does():
    assert headers_of({"Authorization": "Bearer ${TOKEN}"}, {"TOKEN": "t-1"}) == {"Authorization": "Bearer t-1"}
    assert headers_of({"X-Scope": "${ORG}/${TEAM}"}, {"ORG": "nv", "TEAM": "to4"}) == {"X-Scope": "nv/to4"}
    assert headers_of({"X-Team": "to4"}, {}) == {"X-Team": "to4"}, "a header with no template is left as it is"


def test_a_default_is_used_only_when_the_variable_is_not_set_and_a_set_but_empty_variable_counts_as_set():
    assert headers_of({"X-Region": "${REGION:-global}"}, {}) == {"X-Region": "global"}
    assert headers_of({"X-Region": "${REGION:-global}"}, {"REGION": "vn"}) == {"X-Region": "vn"}
    assert headers_of({"X-Region": "${REGION:-global}"}, {"REGION": ""}) == {"X-Region": ""}


def test_the_default_process_environment_is_what_a_template_reads(monkeypatch):
    monkeypatch.setenv("LEGAL_TEST_TOKEN", "from-the-process")
    [server] = http_server({"Authorization": "Bearer ${LEGAL_TEST_TOKEN}"})
    assert mcp_connections([server])["remote"]["headers"] == {"Authorization": "Bearer from-the-process"}


def test_a_template_whose_variable_is_not_set_is_an_error_that_names_the_variable_and_the_header_only():
    with pytest.raises(ToolSetError) as refused:
        headers_of({"X-Api-Key": "literal-part-1234${LEGAL_MISSING_TOKEN}"}, {"OTHER": "secret-value-9999"})
    message = str(refused.value)
    assert "LEGAL_MISSING_TOKEN" in message and "remote" in message and "X-Api-Key" in message
    assert "literal-part-1234" not in message and "secret-value-9999" not in message


@pytest.mark.parametrize("value", ["Bearer ${TOKEN", "${1BAD}", "${A:-${B}}", "${}", "$${TOKEN}x${"])
def test_a_template_that_is_not_one_is_refused_without_printing_the_value(value):
    with pytest.raises(ToolSetError, match="not a valid") as refused:
        headers_of({"X-Key": value}, {"TOKEN": "t", "A": "a", "B": "b"})
    assert value not in str(refused.value)


@pytest.mark.parametrize("value", ["abc\ndef-SECRET", "abc\rdef-SECRET"])
def test_a_value_with_a_line_break_is_refused_as_a_header_injection_and_is_not_printed(value):
    with pytest.raises(ToolSetError, match="line break") as refused:
        headers_of({"Authorization": "Bearer ${TOKEN}"}, {"TOKEN": value})
    message = str(refused.value)
    assert "Authorization" in message and "remote" in message and "SECRET" not in message


def test_a_real_http_server_gets_the_expanded_header_and_not_the_template(monkeypatch):
    """The whole path: a streamable-HTTP MCP server on a local port reports the header it received."""
    import asyncio
    from contextlib import AsyncExitStack

    monkeypatch.setenv("LEGAL_TEST_TOKEN", "abc-123")

    async def go(url: str) -> str:
        servers = [{"name": "remote", "transport": "streamable-http", "url": url, "headers": {"Authorization": "Bearer ${LEGAL_TEST_TOKEN}"}}]
        async with AsyncExitStack() as stack:
            tools = {t.name: t for t in await load_mcp_tools(stack, servers)}
            return await tools["header"].ainvoke({"name": "authorization"})

    with http_mcp.serve() as url:
        answer = asyncio.run(asyncio.wait_for(go(url), 60))
    assert "Bearer abc-123" in str(answer) and "${" not in str(answer)


# --- timeouts: a server or a tool that never answers must not hold the run until the trial's own timeout ----------------------


def test_the_waits_are_bounded_by_default_and_a_connection_carries_the_one_for_requests():
    assert 0 < harness_tools.MCP_START_TIMEOUT <= 120 and 0 < harness_tools.MCP_CALL_TIMEOUT <= 600
    servers = [{"name": "w", "transport": "stdio", "command": "x"}, {"name": "h", "transport": "streamable-http", "url": "http://h/mcp"}]
    for connection in mcp_connections(servers).values():
        assert connection["session_kwargs"] == {"read_timeout_seconds": timedelta(seconds=harness_tools.MCP_CALL_TIMEOUT)}


def started(url: str, *, start: float, call: float, monkeypatch):
    """load_mcp_tools against `url`, with the two waits set, under a test deadline of its own."""
    import asyncio
    from contextlib import AsyncExitStack

    monkeypatch.setattr(harness_tools, "MCP_START_TIMEOUT", start)
    monkeypatch.setattr(harness_tools, "MCP_CALL_TIMEOUT", call)

    async def go():
        async with AsyncExitStack() as stack:
            return [t.name for t in await load_mcp_tools(stack, [{"name": "remote", "transport": "streamable-http", "url": url}])]

    return asyncio.run(asyncio.wait_for(go(), 30))


def test_a_server_that_takes_the_connection_and_never_answers_stops_the_run_at_the_start_timeout_and_names_it(monkeypatch):
    import time

    begun = time.monotonic()
    with http_mcp.serve(hang=True) as url, pytest.raises(HarnessError, match=r"'remote' did not start within 0\.5 s") as refused:
        started(url, start=0.5, call=25, monkeypatch=monkeypatch)
    assert time.monotonic() - begun < 10
    assert "127.0.0.1" not in str(refused.value), "no URL in the message"


def test_a_server_that_starts_and_then_never_answers_a_request_stops_the_run_at_the_request_timeout(monkeypatch):
    import time

    begun = time.monotonic()
    with http_mcp.serve(hang=True) as url, pytest.raises(HarnessError, match="'remote' could not be started or read: McpError"):
        started(url, start=25, call=0.5, monkeypatch=monkeypatch)
    assert time.monotonic() - begun < 10


def test_a_tool_call_that_outlasts_the_request_timeout_comes_back_in_its_time_as_a_tool_error_and_the_session_goes_on(monkeypatch):
    import asyncio
    import time
    from contextlib import AsyncExitStack

    monkeypatch.setattr(harness_tools, "MCP_CALL_TIMEOUT", 0.7)

    async def go(url: str):
        servers = [{"name": "remote", "transport": "streamable-http", "url": url}]
        async with AsyncExitStack() as stack:
            tools = {t.name: t for t in await load_mcp_tools(stack, servers)}
            begun = time.monotonic()
            late = await tools["slow"].ainvoke({"seconds": 4})
            return time.monotonic() - begun, late, await tools["header"].ainvoke({"name": "x-nothing"})

    with http_mcp.serve() as url:
        waited, late, after = asyncio.run(asyncio.wait_for(go(url), 60))
    assert 0.5 < waited < 3.5, waited
    assert "Timed out" in str(late) and "'slow'" in str(late) and "0.7 s" in str(late) and "127.0.0.1" not in str(late)
    assert after is not None, "the session is still usable after a request timed out"


def test_only_a_request_timeout_is_turned_into_a_tool_error_any_other_session_failure_still_ends_the_run():
    import asyncio

    from mcp.shared.exceptions import McpError
    from mcp.types import ErrorData

    from legal_harness.tools import late_is_an_error

    async def broken(request):
        raise McpError(ErrorData(code=-32603, message="internal error"))

    with pytest.raises(McpError, match="internal error"):
        asyncio.run(late_is_an_error(harness_tools.MCPToolCallRequest(name="t", args={}, server_name="s"), broken))


def test_headers_are_not_expanded_in_a_stdio_servers_arguments_or_in_a_url():
    servers = [
        {"name": "w", "transport": "stdio", "command": "python", "args": ["-m", "x", "${TOKEN}"]},
        {"name": "h", "transport": "sse", "url": "http://h/sse?x=${TOKEN}"},
    ]
    connections = mcp_connections(servers, env={"TOKEN": "t"})
    assert connections["w"]["args"] == ["-m", "x", "${TOKEN}"] and connections["h"]["url"] == "http://h/sse?x=${TOKEN}"


@pytest.mark.parametrize(
    ("server", "message"),
    [
        ({"transport": "stdio", "command": "x"}, "name"),
        ({"name": "w", "transport": "carrier-pigeon", "url": "u"}, "carrier-pigeon"),
        ({"name": "w", "transport": "stdio"}, "command"),
        ({"name": "w", "transport": "sse"}, "url"),
        ({"name": "w", "transport": "streamable-http", "url": ""}, "url"),
    ],
)
def test_a_server_entry_that_cannot_be_started_is_refused(server, message):
    with pytest.raises(ToolSetError, match=message):
        mcp_connections([server])


def test_a_server_entry_with_no_name_is_described_by_its_keys_never_its_values():
    entry = {"transport": "streamable-http", "url": "https://h/mcp?token=SECRET-1", "headers": {"Authorization": "Bearer SECRET-2"}}
    with pytest.raises(ToolSetError) as refused:
        mcp_connections([entry])
    message = str(refused.value)
    assert "headers" in message and "transport" in message and "url" in message
    assert "SECRET-1" not in message and "SECRET-2" not in message and "Bearer" not in message


def test_two_servers_cannot_share_a_name():
    server = {"name": "w", "transport": "stdio", "command": "x"}
    with pytest.raises(ToolSetError, match="twice|duplicate"):
        mcp_connections([server, server])


# --- description and parameter overrides -----------------------------------------------------------------------------


def test_an_override_changes_the_description_and_the_parameters_of_a_copy():
    original = mcp_like("get_provision", "Get a provision.", "provision_id")
    [changed] = apply_overrides(
        [original],
        {"get_provision": ToolOverride("Read one provision by id.", {"provision_id": "<act>#d<article>.k<clause>"})},
    )
    assert changed.description == "Read one provision by id."
    assert changed.args_schema["properties"]["provision_id"]["description"] == "<act>#d<article>.k<clause>"
    assert changed.name == "get_provision"
    assert original.description == "Get a provision."
    assert "description" not in original.args_schema["properties"]["provision_id"], "the original is not edited"


def test_a_tool_without_an_override_is_returned_as_it_is():
    tool = mcp_like("search_law", "Search the law.", "query")
    assert apply_overrides([tool], {}) == [tool]


def test_a_parameters_only_override_keeps_the_description():
    [changed] = apply_overrides(
        [mcp_like("check_validity", "Check whether a law is in force.", "ref", "as_of")],
        {"check_validity": ToolOverride(None, {"as_of": "A day, YYYY-MM-DD."})},
    )
    assert changed.description == "Check whether a law is in force."
    assert changed.args_schema["properties"]["as_of"]["description"] == "A day, YYYY-MM-DD."
    assert "description" not in changed.args_schema["properties"]["ref"]


def test_an_override_for_a_tool_the_servers_do_not_offer_is_refused():
    with pytest.raises(ToolSetError, match="get_provison"):
        apply_overrides([mcp_like("get_provision", "Get.", "provision_id")], {"get_provison": ToolOverride("x", {})})


def test_an_override_for_a_parameter_the_tool_does_not_have_is_refused():
    with pytest.raises(ToolSetError, match="provision"):
        apply_overrides(
            [mcp_like("get_provision", "Get.", "provision_id")],
            {"get_provision": ToolOverride(None, {"provision": "typo"})},
        )


# --- enabled and blocked ----------------------------------------------------------------------------------------------


def test_with_no_lists_every_tool_is_allowed():
    gate = ToolGate(None, [], mcp_names=["search_law"])
    assert gate.allowed("search_law") and gate.allowed("read_file") and gate.allowed("task")


def test_blocked_names_are_not_allowed():
    gate = ToolGate(None, ["get_document", "write_file"], mcp_names=["search_law", "get_document"])
    assert not gate.allowed("get_document") and not gate.allowed("write_file")
    assert gate.allowed("search_law") and gate.allowed("read_file")


def test_when_enabled_is_given_only_its_names_are_allowed_built_in_tools_too():
    gate = ToolGate(["search_law"], [], mcp_names=["search_law", "get_provision"])
    assert gate.allowed("search_law")
    assert not gate.allowed("get_provision") and not gate.allowed("task") and not gate.allowed("read_file")


def test_a_name_no_tool_has_is_refused():
    with pytest.raises(ToolSetError, match="serch_law"):
        ToolGate(["serch_law"], [], mcp_names=["search_law"])
    with pytest.raises(ToolSetError, match="get_docment"):
        ToolGate(None, ["get_docment"], mcp_names=["get_document"])


def test_the_built_in_tools_can_be_named_even_when_this_run_does_not_offer_them():
    ToolGate(None, ["execute", "write_todos"], mcp_names=[])
    assert {"ls", "read_file", "write_file", "edit_file", "delete", "glob", "grep", "execute", "write_todos", "task"} <= BUILTIN_TOOLS


def test_the_gate_filters_a_list_of_mcp_tools():
    tools = [mcp_like("search_law", "s", "query"), mcp_like("get_document", "d", "doc_id")]
    gate = ToolGate(None, ["get_document"], mcp_names=[t.name for t in tools])
    assert [t.name for t in gate.keep(tools)] == ["search_law"]


# --- the gate as middleware, sync and async ------------------------------------------------------------------------------


class Request:
    """Just enough of a model request, and of a tool-call request, for the gate's hooks."""

    def __init__(self, tools=(), name="x", args=None, call_id="call_1"):
        self.tools = list(tools)
        self.tool_call = {"name": name, "id": call_id, "args": args or {}}

    def override(self, **changes):
        return Request(changes["tools"])


def named(name: str) -> StructuredTool:
    return mcp_like(name, name, "query")


def test_the_gate_offers_the_model_only_the_tools_it_allows_whether_the_agent_runs_sync_or_async():
    import asyncio

    gate = ToolGate(None, ["get_document"], mcp_names=["search_law", "get_document"])
    request = Request([named("search_law"), named("get_document"), {"type": "web_search"}, named("read_file")])
    assert [t.name for t in gate.wrap_model_call(request, lambda r: r.tools) if hasattr(t, "name")] == ["search_law", "read_file"]

    async def handler(r):
        return r.tools

    offered = asyncio.run(gate.awrap_model_call(request, handler))
    assert [t.name for t in offered if hasattr(t, "name")] == ["search_law", "read_file"]


def test_the_gate_refuses_a_blocked_call_and_tells_the_model_what_is_available_and_the_recorder_what_happened():
    import asyncio

    refused = []
    gate = ToolGate(None, ["get_document"], mcp_names=["search_law", "get_document"], on_refusal=lambda *a: refused.append(a))
    request = Request(name="get_document", args={"doc_id": "d"})

    message = gate.wrap_tool_call(request, lambda r: pytest.fail("a blocked tool must not run"))
    assert message.status == "error" and message.tool_call_id == "call_1" and message.name == "get_document"
    assert "not available" in message.content and "search_law" in message.content and "get_document," not in message.content
    assert refused == [("get_document", {"doc_id": "d"}, message.content, "call_1")]

    async def must_not_run(r):
        pytest.fail("a blocked tool must not run")

    again = asyncio.run(gate.awrap_tool_call(request, must_not_run))
    assert again.status == "error"


def asking_for(name: str, call_id: str):
    """What a model's reply looks like to the gate: a ModelResponse whose AI message asks for one call."""
    from langchain.agents.middleware import ModelResponse
    from langchain_core.messages import AIMessage

    return ModelResponse(result=[AIMessage("", tool_calls=[{"type": "tool_call", "name": name, "args": {}, "id": call_id}])])


def test_a_refusal_lists_the_tools_the_model_was_offered_when_it_asked_and_no_others():
    """Not every built-in tool is offered in every run (no sandbox, so no `execute`): the list is what the model had."""
    gate = ToolGate(None, ["get_document"], mcp_names=["search_law", "get_document"])
    offered = Request([named("search_law"), named("get_document"), named("read_file"), named("task")])
    gate.wrap_model_call(offered, lambda r: asking_for("get_document", "call_1"))
    message = gate.wrap_tool_call(Request(name="get_document"), lambda r: pytest.fail("a blocked tool must not run"))
    assert message.content == "Tool 'get_document' is not available. Available tools: read_file, search_law, task."


def test_each_agent_is_told_its_own_tools_a_subagent_has_no_task_tool_and_may_have_fewer_of_the_worlds():
    gate = ToolGate(None, ["get_document"], mcp_names=["search_law", "get_provision", "get_document"])
    main = Request([named("search_law"), named("get_provision"), named("get_document"), named("task"), named("read_file")])
    sub = Request([named("search_law"), named("get_document"), named("read_file")])
    gate.wrap_model_call(main, lambda r: asking_for("get_document", "call_main"))
    gate.wrap_model_call(sub, lambda r: asking_for("get_document", "call_sub"))
    told_main = gate.wrap_tool_call(Request(name="get_document", call_id="call_main"), lambda r: pytest.fail("ran")).content
    told_sub = gate.wrap_tool_call(Request(name="get_document", call_id="call_sub"), lambda r: pytest.fail("ran")).content
    assert told_main.endswith("Available tools: get_provision, read_file, search_law, task.")
    assert told_sub.endswith("Available tools: read_file, search_law.")


def test_the_async_agent_is_told_the_same():
    import asyncio

    gate = ToolGate(None, ["get_document"], mcp_names=["search_law", "get_document"])

    async def handler(r):
        return asking_for("get_document", "call_1")

    asyncio.run(gate.awrap_model_call(Request([named("search_law"), named("get_document"), named("grep")]), handler))

    async def must_not_run(r):
        pytest.fail("ran")

    message = asyncio.run(gate.awrap_tool_call(Request(name="get_document"), must_not_run))
    assert message.content.endswith("Available tools: grep, search_law.")


def test_a_refusal_for_a_call_the_gate_never_saw_asked_for_lists_the_allowed_tools_of_the_worlds_and_no_built_in_it_cannot_vouch_for():
    gate = ToolGate(None, ["get_document"], mcp_names=["search_law", "get_document"])
    message = gate.wrap_tool_call(Request(name="get_document", call_id="unseen"), lambda r: pytest.fail("ran"))
    assert message.content == "Tool 'get_document' is not available. Available tools: search_law."


def test_a_handler_that_returns_something_else_than_a_model_response_is_left_alone():
    """The gate only reads the reply; whatever the handler gives back is handed on as it is."""
    gate = ToolGate(None, ["get_document"], mcp_names=["search_law", "get_document"])
    sentinel = object()
    assert gate.wrap_model_call(Request([named("search_law")]), lambda r: sentinel) is sentinel


def test_the_gate_lets_an_allowed_call_through_untouched():
    import asyncio

    gate = ToolGate(None, ["get_document"], mcp_names=["search_law", "get_document"])
    request = Request(name="search_law")
    assert gate.wrap_tool_call(request, lambda r: "ran") == "ran"

    async def handler(r):
        return "ran async"

    assert asyncio.run(gate.awrap_tool_call(request, handler)) == "ran async"
