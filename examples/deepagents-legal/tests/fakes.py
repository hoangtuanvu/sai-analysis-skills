"""A chat model with no key and no network, for running the harness offline.

It replays scripted replies (the pattern of the Relay spike's probe) and keeps what it was shown and what it was
offered, so a test can read the system prompt a run built and the tool schemas the model got.
"""

from __future__ import annotations

import itertools
from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field

_ids = itertools.count(1)


class ScriptedModel(GenericFakeChatModel):
    """Replays its messages in order; an unexpected extra call raises instead of cycling.

    offered: for each call, the OpenAI-format schema of every tool bound to the model.
    seen: for each call, the messages it was given.
    fail_after: raise RuntimeError("model down") on the call after this many replies.
    """

    model_name: str = "fake-tool-model"
    offered: list[list[dict]] = Field(default_factory=list)
    seen: list[list[Any]] = Field(default_factory=list)
    fail_after: int | None = None
    replies_given: int = 0

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedModel:
        self.offered.append([convert_to_openai_tool(tool) for tool in tools])
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(list(messages))
        if self.fail_after is not None and self.replies_given >= self.fail_after:
            raise RuntimeError("model down")
        self.replies_given += 1
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    def system_prompt(self, call: int = 0) -> str:
        """The system prompt of one call, its text blocks joined."""
        system = next(m for m in self.seen[call] if m.type == "system")
        if isinstance(system.content, str):
            return system.content
        return "".join(block["text"] if isinstance(block, dict) else str(block) for block in system.content)

    def offered_names(self, call: int = -1) -> list[str]:
        return [schema["function"]["name"] for schema in self.offered[call]]

    def offered_schema(self, name: str, call: int = -1) -> dict:
        return next(schema["function"] for schema in self.offered[call] if schema["function"]["name"] == name)


def reply(content: str = "", *calls: dict, tokens: tuple[int, int] = (100, 10)) -> AIMessage:
    prompt, completion = tokens
    return AIMessage(
        content=content,
        tool_calls=[{"type": "tool_call", **c} for c in calls],
        usage_metadata={"input_tokens": prompt, "output_tokens": completion, "total_tokens": prompt + completion},
        response_metadata={"model_name": "fake-tool-model", "finish_reason": "tool_calls" if calls else "stop"},
    )


def call(name: str, **args: Any) -> dict:
    return {"name": name, "args": args, "id": f"call_{next(_ids)}"}


def scripted(*replies: AIMessage, **fields: Any) -> ScriptedModel:
    return ScriptedModel(messages=iter(replies), **fields)
