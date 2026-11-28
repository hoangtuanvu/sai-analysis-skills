"""A real MCP server over streamable HTTP on a local port, for the tests that need an HTTP transport.

Its one tool, `header`, returns the value of a request header, so a test can see which headers the harness sent. A
server made with `hang=True` takes the connection and never answers, for the tests of a timeout. Nothing leaves the
machine: it binds 127.0.0.1, on a port the operating system picks.
"""

from __future__ import annotations

import asyncio
import contextlib
import socket
import threading
import time
from collections.abc import Iterator

import uvicorn
from mcp.server.fastmcp import Context, FastMCP


def header_app():
    mcp = FastMCP("headers", stateless_http=True, json_response=True)

    @mcp.tool()
    def header(name: str, ctx: Context) -> str:
        """The value of one request header (an empty string when it was not sent)."""
        return ctx.request_context.request.headers.get(name, "")

    @mcp.tool()
    async def slow(seconds: float) -> str:
        """Answer after this many seconds."""
        await asyncio.sleep(seconds)
        return "late"

    return mcp.streamable_http_app()


@contextlib.contextmanager
def serve(*, hang: bool = False) -> Iterator[str]:
    """The URL of a server that is running for the length of the block. Its log level is critical: a test that makes a
    tool outlast its timeout leaves that tool running when the block ends, and the server cancels it with an error line."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    url = f"http://127.0.0.1:{listener.getsockname()[1]}/mcp"
    if hang:
        stop = threading.Event()
        held: list[socket.socket] = []

        def accept() -> None:
            listener.settimeout(0.1)
            while not stop.is_set():
                try:
                    held.append(listener.accept()[0])  # taken, never read from, never answered
                except OSError:
                    continue

        thread = threading.Thread(target=accept, daemon=True)
        thread.start()
        try:
            yield url
        finally:
            stop.set()
            thread.join(5)
            for connection in held:
                connection.close()
            listener.close()
        return

    server = uvicorn.Server(uvicorn.Config(header_app(), log_level="critical", timeout_graceful_shutdown=1))
    thread = threading.Thread(target=lambda: asyncio.run(server.serve(sockets=[listener])), daemon=True)
    thread.start()
    deadline = time.monotonic() + 15
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.02)
    try:
        yield url
    finally:
        server.should_exit = True
        thread.join(10)
        listener.close()
