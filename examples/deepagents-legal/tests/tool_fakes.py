"""Tools as the harness gets them from langchain-mcp-adapters."""

from __future__ import annotations

from langchain_core.tools import StructuredTool


def mcp_like(name: str, description: str, *parameters: str) -> StructuredTool:
    """A tool as langchain-mcp-adapters builds it: the schema is the server's JSON schema, as a dict."""

    async def run(**kwargs):
        return "ok", None

    schema = {
        "type": "object",
        "title": f"{name}Arguments",
        "properties": {p: {"type": "string", "title": p.title()} for p in parameters},
        "required": list(parameters),
    }
    return StructuredTool(
        name=name, description=description, args_schema=schema, coroutine=run, response_format="content_and_artifact"
    )
