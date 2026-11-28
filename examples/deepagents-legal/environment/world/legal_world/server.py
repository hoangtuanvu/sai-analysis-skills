"""The world as an MCP server: four tools over the corpus, on stdio.

The descriptions are short on purpose: what they leave out (what the id looks like, which form the date takes,
that a document is a whole act) is among the problems planted in the world (README.md).
"""

from __future__ import annotations

import json

from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent

from legal_world import tools
from legal_world.corpus import Corpus


def _text(text: str, *, error: bool = False) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], isError=error)


def _json(value) -> CallToolResult:
    # Compact, and the Vietnamese as text: an escaped ạ costs the model several tokens.
    return _text(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def _call(function, *args) -> CallToolResult:
    try:
        return _json(function(*args))
    except tools.WorldError as refusal:
        return _text(str(refusal), error=True)


def build_server(corpus: Corpus) -> FastMCP:
    server = FastMCP("legal-world", log_level="WARNING")

    @server.tool(description="Search the law.")
    def search_law(query: str, k: int = 10) -> CallToolResult:
        return _call(tools.search_law, corpus, query, k)

    @server.tool(description="Get a provision.")
    def get_provision(provision_id: str) -> CallToolResult:
        return _call(tools.get_provision, corpus, provision_id)

    @server.tool(description="Get a document.")
    def get_document(doc_id: str) -> CallToolResult:
        return _call(tools.get_document, corpus, doc_id)

    @server.tool(description="Check whether a law is in force.")
    def check_validity(ref: str, as_of: str) -> CallToolResult:
        return _call(tools.check_validity, corpus, ref, as_of)

    return server
