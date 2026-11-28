"""The world as a harness meets it: an MCP server on stdio, started the way mcp.toml starts it."""

from __future__ import annotations

import asyncio
import json
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import legal_agent_data as data

TOOLS = {"search_law", "get_provision", "get_document", "check_validity"}


def run_against_the_world(scenario):
    """Start `python -m legal_world --corpus …` on stdio, initialise a client session and run scenario(session)."""
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "legal_world", "--corpus", str(data.CORPUS_DIR)]
    )

    async def main():
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await scenario(session)

    return asyncio.run(asyncio.wait_for(main(), 60))


def text_of(result) -> str:
    assert len(result.content) == 1 and result.content[0].type == "text"
    return result.content[0].text


def test_one_round_trip_over_stdio_lists_calls_and_refuses():
    async def scenario(session):
        listed = await session.list_tools()
        search = await session.call_tool("search_law", {"query": "thời hạn cấp đổi sổ đỏ", "k": 3})
        provision = await session.call_tool("get_provision", {"provision_id": "31/2099/QH99#d7.k1"})
        missing = await session.call_tool("get_provision", {"provision_id": "Điều 7 Luật 31/2099/QH99"})
        validity = await session.call_tool("check_validity", {"ref": "05/2090/QH90", "as_of": data.AS_OF})
        bad_date = await session.call_tool("check_validity", {"ref": "05/2090/QH90", "as_of": "1/6/2099"})
        document = await session.call_tool("get_document", {"doc_id": "doc-luat-05-2090-qh90"})
        return listed, search, provision, missing, validity, bad_date, document

    listed, search, provision, missing, validity, bad_date, document = run_against_the_world(scenario)

    assert {tool.name for tool in listed.tools} == TOOLS
    hits = json.loads(text_of(search))
    assert len(hits) == 3 and all(set(hit) == {"id", "doc_id", "score", "snippet"} for hit in hits)

    assert not provision.isError
    assert json.loads(text_of(provision))["id"] == "31/2099/QH99#d7.k1"
    assert "15 ngày làm việc" in text_of(provision), "Vietnamese text goes out as text, not as \\u escapes"

    assert missing.isError
    assert text_of(missing) == "not found", "no prefix, no hint: the tool's whole answer"

    assert json.loads(text_of(validity))["status"] == "repealed"
    assert bad_date.isError and text_of(bad_date) == "invalid as_of"

    assert json.loads(text_of(document))["ref"] == "05/2090/QH90"


def test_the_server_reads_its_corpus_from_the_env_when_no_flag_is_given():
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "legal_world"], env={"LEGAL_WORLD_CORPUS": str(data.CORPUS_DIR)}
    )

    async def main():
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await session.call_tool("get_provision", {"provision_id": "31/2099/QH99#d11"})

    result = asyncio.run(asyncio.wait_for(main(), 60))
    assert not result.isError
    assert "quốc phòng" in text_of(result)
