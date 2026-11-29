"""A scripted OpenAI-compatible endpoint on the host that the task containers can reach, for the live runner's end-to-end test.

fake_openai.FakeOpenAI answers with the next message of a queue, which is right for one conversation and wrong for fourteen
trials that interleave. This one answers from the request: with no tool result in the conversation yet it calls `search_law`,
with one it calls `get_provision`, and with two it gives its answer. Whatever order the trials run in, each gets its own three
replies. It records the path, the Authorization header and the model of every request, so that a test can say what reached the
model: the key (a made-up one) and the model name the settings gave.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ANSWER = "Theo khoản 1 Điều 7 Luật 31/2099/QH99, không quá 15 ngày làm việc."


@dataclass(frozen=True)
class Seen:
    path: str
    authorization: str | None
    model: str | None


def _call(name: str, arguments: dict, call_id: str) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def reply_to(body: dict) -> dict:
    tool_results = sum(1 for message in body.get("messages", []) if message.get("role") == "tool")
    if tool_results == 0:
        return {"content": None, "tool_calls": [_call("search_law", {"query": "thời hạn cấp đổi sổ đỏ", "k": 3}, "call_1")]}
    if tool_results == 1:
        return {"content": None, "tool_calls": [_call("get_provision", {"provision_id": "31/2099/QH99#d7.k1"}, "call_2")]}
    return {"content": ANSWER}


class ScriptedEndpoint:
    def __init__(self, *, delay: float = 0.0) -> None:
        """`delay`: seconds each reply waits, so that a trial lasts long enough for a test to look at its process and its container."""
        self.requests: list[Seen] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 - the http.server hook's name
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                outer.requests.append(Seen(self.path, self.headers.get("Authorization"), body.get("model")))
                if delay:
                    time.sleep(delay)
                message = reply_to(body)
                payload = json.dumps({
                    "id": f"chatcmpl-{len(outer.requests)}", "object": "chat.completion", "created": 0, "model": body.get("model", "x"),
                    "choices": [{"index": 0, "message": {"role": "assistant", **message},
                                 "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
                }).encode()  # fmt: skip
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args: object) -> None:  # silence the per-request log line
                pass

        self.server = ThreadingHTTPServer(("0.0.0.0", 0), Handler)  # noqa: S104 - the containers reach the host through Docker
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def port(self) -> int:
        return int(self.server.server_address[1])

    @property
    def container_url(self) -> str:
        """The endpoint as a Docker Desktop container reaches the host."""
        return f"http://host.docker.internal:{self.port}/v1"

    def __enter__(self) -> ScriptedEndpoint:
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()
