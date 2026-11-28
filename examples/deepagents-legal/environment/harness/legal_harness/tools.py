"""Tools in the harness: Harbor's MCP servers, tools.yaml's overrides, and the gate that hides what is blocked.

The servers come from the task's `[[environment.mcp_servers]]`, which Harbor's langgraph agent hands the graph as
`configurable["mcp_servers"]`; their tools are loaded with langchain-mcp-adapters over one session each, kept open
for the whole run.
"""

from __future__ import annotations

import asyncio
import copy
import os
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AsyncExitStack
from datetime import timedelta
from typing import Any, cast

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.interceptors import MCPToolCallRequest
from langchain_mcp_adapters.sessions import Connection
from langchain_mcp_adapters.tools import load_mcp_tools as load_session_tools
from mcp.shared.exceptions import McpError
from mcp.types import CallToolResult, TextContent

from legal_harness.agent_folder import ToolOverride
from legal_harness.errors import HarnessError, describe_error

# How long the harness waits, in seconds, so that a server or a tool that never answers does not hold the run until the
# trial's own timeout. Starting a server is spawning or connecting to it, the handshake and listing its tools. Every MCP
# request is bounded too, a tool call among them: one that is late fails as an error the agent is told, and the run goes on.
MCP_START_TIMEOUT = 60.0
MCP_CALL_TIMEOUT = 120.0

REQUEST_TIMEOUT = 408  # the code MCP's client gives the error of a request that got no answer in time (httpx's 408)

# Harbor's transport names, and the names langchain-mcp-adapters uses for them.
TRANSPORTS = {"stdio": "stdio", "sse": "sse", "streamable-http": "streamable_http", "streamable_http": "streamable_http"}

# The tools Deep Agents adds to every agent (deepagents 0.7.x): tools.yaml may name them in enabled or blocked, even
# when a run does not offer one (`execute` needs a sandbox backend, `write_todos` its middleware).
BUILTIN_TOOLS = frozenset(
    {"ls", "read_file", "write_file", "edit_file", "delete", "glob", "grep", "execute", "write_todos", "task"}
)


class ToolSetError(HarnessError):
    """The tools a run asks for are not the tools it has."""


# Harbor's own pattern (harbor.utils.env): `${VAR}` and `${VAR:-default}`.
_TEMPLATE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand_header(server: str, header: str, value: str, env: Mapping[str, str]) -> str:
    """The value of an MCP header with its `${VAR}` and `${VAR:-default}` filled in from `env`, as Harbor's resolver does.

    Harbor hands the graph the headers as the task wrote them, and a header that holds a credential holds only the name
    of the variable (Harbor refuses a literal one), so the harness fills it in when it connects. A variable that is not
    set has no value to fall back to, and an expanded value with a line break would be a header injection. Errors name
    the server, the header and the variable, and never a value: a literal beside a template may be a secret too."""
    where = f"MCP server {server!r} header {header!r}"
    invalid = f"{where}: not a valid ${{VAR}} or ${{VAR:-default}} template"
    if "${" in _TEMPLATE.sub(" ", value):
        raise ToolSetError(invalid)

    def substitute(match: re.Match[str]) -> str:
        name, default = match.groups()
        if default is not None and "${" in default:
            raise ToolSetError(invalid)
        if name in env:  # set but empty counts as set, as in Harbor
            return env[name]
        if default is not None:
            return default
        raise ToolSetError(f"{where}: the environment variable {name} is not set")

    expanded = _TEMPLATE.sub(substitute, value)
    if "\r" in expanded or "\n" in expanded:
        raise ToolSetError(f"{where}: the expanded value has a line break")
    return expanded


def mcp_connections(servers: Sequence[Mapping[str, Any]], env: Mapping[str, str] | None = None) -> dict[str, dict[str, Any]]:
    """Harbor's server entries ({name, transport, url, command, args, headers}) as MultiServerMCPClient connections.
    The headers' `${VAR}` templates are expanded from `env` (the process environment by default)."""
    env = os.environ if env is None else env
    connections: dict[str, dict[str, Any]] = {}
    for entry in servers:
        name = entry.get("name")
        if not name:
            raise ToolSetError(f"an MCP server entry has no name (it has the keys {', '.join(sorted(map(str, entry)))})")
        if name in connections:
            raise ToolSetError(f"MCP server {name!r} is listed twice")
        transport = TRANSPORTS.get(entry.get("transport") or "sse")
        if transport is None:
            raise ToolSetError(f"MCP server {name!r}: unknown transport {entry.get('transport')!r}")
        if transport == "stdio":
            if not entry.get("command"):
                raise ToolSetError(f"MCP server {name!r}: a stdio server needs a command")
            connections[name] = {"transport": "stdio", "command": entry["command"], "args": list(entry.get("args") or [])}
        else:
            if not entry.get("url"):
                raise ToolSetError(f"MCP server {name!r}: a {transport} server needs a url")
            connections[name] = {"transport": transport, "url": entry["url"]}
            if entry.get("headers"):
                connections[name]["headers"] = {
                    str(header): expand_header(name, str(header), str(value), env) for header, value in entry["headers"].items()
                }
        connections[name]["session_kwargs"] = {"read_timeout_seconds": timedelta(seconds=MCP_CALL_TIMEOUT)}
    return connections


async def late_is_an_error(request: MCPToolCallRequest, handler: Callable[[MCPToolCallRequest], Any]) -> CallToolResult:
    """A tool call that got no answer in time is a tool that failed, not a run that broke. The adapters let a session's
    failure end the run, but tell the model about a tool's own error: so a timeout is handed back as the second kind,
    and the agent can try something else (or answer with what it has)."""
    try:
        return await handler(request)
    except McpError as error:
        if error.error.code != REQUEST_TIMEOUT:
            raise
        text = f"Timed out: the tool {request.name!r} gave no answer within {MCP_CALL_TIMEOUT:g} s."
        return CallToolResult(content=[TextContent(type="text", text=text)], isError=True)


async def load_mcp_tools(stack: AsyncExitStack, servers: Sequence[Mapping[str, Any]]) -> list[BaseTool]:
    """Start each server and load its tools; the sessions close with `stack`. A server that fails stops the run."""
    connections = mcp_connections(servers)
    client = MultiServerMCPClient(cast("dict[str, Connection]", connections))
    tools: list[BaseTool] = []
    for name in connections:
        deadline = asyncio.timeout(MCP_START_TIMEOUT)
        try:
            async with deadline:
                session = await stack.enter_async_context(client.session(name))
                loaded = await load_session_tools(session, tool_interceptors=[late_is_an_error])
        except Exception as error:  # a server that is down must not leave a run that has no tools and says nothing
            if deadline.expired():
                raise HarnessError(f"MCP server {name!r} did not start within {MCP_START_TIMEOUT:g} s") from None
            raise HarnessError(f"MCP server {name!r} could not be started or read: {describe_error(error)}") from None
        clash = {t.name for t in tools} & {t.name for t in loaded}
        if clash:
            raise ToolSetError(f"MCP server {name!r} offers {sorted(clash)}, which another server already does")
        tools.extend(loaded)
    return tools


def apply_overrides(tools: Sequence[BaseTool], overrides: Mapping[str, ToolOverride]) -> list[BaseTool]:
    """Copies of the tools with the descriptions tools.yaml gives; a name or a parameter that does not exist is refused."""
    offered = {tool.name for tool in tools}
    missing = sorted(set(overrides) - offered)
    if missing:
        raise ToolSetError(f"tools.yaml overrides {missing}, which no MCP server offers (they offer {sorted(offered)})")
    result = []
    for tool in tools:
        override = overrides.get(tool.name)
        if override is None:
            result.append(tool)
            continue
        update: dict[str, Any] = {}
        if override.description is not None:
            update["description"] = override.description
        if override.parameters:
            schema = tool.args_schema
            if not isinstance(schema, dict):
                raise ToolSetError(f"tools.yaml: {tool.name} has no JSON schema, so its parameters cannot be described")
            schema = copy.deepcopy(schema)
            properties = schema.setdefault("properties", {})
            for parameter, text in override.parameters.items():
                if parameter not in properties:
                    raise ToolSetError(
                        f"tools.yaml: {tool.name} has no parameter {parameter!r} (it has {sorted(properties)})"
                    )
                properties[parameter]["description"] = text
            update["args_schema"] = schema
        result.append(tool.model_copy(update=update))
    return result


def _name_of(tool: Any) -> str | None:
    return getattr(tool, "name", None) or (tool.get("name") if isinstance(tool, dict) else None)


class ToolGate(AgentMiddleware):
    """tools.yaml's `enabled` and `blocked`: which tool names the model is offered, and may call.

    `enabled`, when given, is an allowlist of every tool, the built-in ones too; `blocked` always wins. Names that no
    tool has are refused, so that a typo is an error and not a tool that stays on.
    """

    def __init__(
        self,
        enabled: Sequence[str] | None,
        blocked: Sequence[str],
        *,
        mcp_names: Sequence[str],
        on_refusal: Callable[[str, dict, str, str], None] | None = None,
    ) -> None:
        known = set(mcp_names) | BUILTIN_TOOLS
        for kind, names in (("enabled", enabled or []), ("blocked", blocked)):
            for name in names:
                if name not in known:
                    raise ToolSetError(f"tools.yaml: {kind} names {name!r}, which is not a tool (known: {sorted(known)})")
        self.enabled = None if enabled is None else set(enabled)
        self.blocked = set(blocked)
        self.mcp_names = list(mcp_names)
        self.on_refusal = on_refusal  # told of every call the gate refuses: a refusal never reaches the tool's callbacks
        self._offered_when_asked: dict[str, list[str]] = {}  # tool call id -> the tools its model was offered

    def allowed(self, name: str | None) -> bool:
        return name not in self.blocked and (self.enabled is None or name in self.enabled)

    def keep(self, tools: Sequence[BaseTool]) -> list[BaseTool]:
        return [tool for tool in tools if self.allowed(tool.name)]

    # What the model is offered, and which calls it asked for from it: a refusal then tells the model the tools *it* had.
    # Deep Agents offers different tools to different agents (a subagent has no `task`, and may have fewer of the world's),
    # and not every built-in is offered in every run (`execute` needs a sandbox).
    def _kept(self, request: Any) -> list[Any]:
        return [t for t in request.tools if self.allowed(_name_of(t))]

    def _remember(self, kept: Sequence[Any], response: Any) -> None:
        names = sorted({n for n in map(_name_of, kept) if n})
        for message in getattr(response, "result", None) or []:
            for call in getattr(message, "tool_calls", None) or []:
                if call.get("id"):
                    self._offered_when_asked[call["id"]] = names

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        kept = self._kept(request)
        response = handler(request.override(tools=kept))
        self._remember(kept, response)
        return response

    async def awrap_model_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        kept = self._kept(request)
        response = await handler(request.override(tools=kept))
        self._remember(kept, response)
        return response

    # What it may call anyway: a refusal in the tool's place, not the tool run.
    def _refusal(self, request: Any) -> ToolMessage | None:
        name = request.tool_call["name"]
        if self.allowed(name):
            return None
        # A call the gate did not see asked for: the world's tools that are allowed, and no built-in it cannot vouch for.
        offered = self._offered_when_asked.get(request.tool_call["id"]) or sorted(n for n in self.mcp_names if self.allowed(n))
        message = f"Tool {name!r} is not available. Available tools: {', '.join(offered)}."
        if self.on_refusal is not None:
            self.on_refusal(name, dict(request.tool_call.get("args") or {}), message, request.tool_call["id"])
        return ToolMessage(content=message, name=name, tool_call_id=request.tool_call["id"], status="error")

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return self._refusal(request) or handler(request)

    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        return self._refusal(request) or await handler(request)
