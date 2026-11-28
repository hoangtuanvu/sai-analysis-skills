"""Run the harness the way Harbor's langgraph runner does: make_graph(config), then ainvoke inside it."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import legal_agent_data as data
from legal_harness import make_graph

WORLD = {
    "name": "legal-world",
    "transport": "stdio",
    "url": None,
    "command": sys.executable,
    "args": ["-m", "legal_world", "--corpus", str(data.CORPUS_DIR)],
}
QUESTION = "Thời hạn cấp đổi sổ đỏ là bao lâu?"


def config_for(servers=(WORLD,), **configurable) -> dict:
    """The config Harbor's runner hands make_graph (spike S2): model, model_kwargs, mcp_servers, thread_id."""
    return {
        "configurable": {
            "model": "openai:fake-model",
            "model_kwargs": {"base_url": "http://model.invalid/v1"},
            "mcp_servers": [dict(s) for s in servers],
            "thread_id": "trial-1",
            **configurable,
        },
        "metadata": {"ls_runner": "harbor", "harbor_agent": "langgraph", "langgraph_graph": "agent"},
    }


def run(agent_dir: Path, model, *, question: str = QUESTION, factory=None, config: dict | None = None, real_client=False):
    """The graph's result for one question; the model is `model` unless `factory(name, **kwargs)` makes them.

    real_client=True lets the harness make its model as it does under Harbor (init_chat_model), for an endpoint to answer.
    """
    config = config or config_for()
    make_model = None if real_client else (factory or (lambda name, **kwargs: model))

    async def go():
        async with make_graph(config, agent_dir, model_factory=make_model) as graph:
            return await graph.ainvoke({"messages": [{"role": "user", "content": question}]}, config=config)

    return asyncio.run(asyncio.wait_for(go(), 120))


def read_calls(artifacts: Path) -> list[dict]:
    lines = (artifacts / "tool-calls.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]
