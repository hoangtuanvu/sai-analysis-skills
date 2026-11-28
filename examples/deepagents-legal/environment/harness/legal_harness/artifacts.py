"""Artifact contract v1: what a run leaves for a verifier that sees only /logs/artifacts.

    final-answer.txt   the agent's final reply, as written
    tool-calls.jsonl   one JSON object per tool call, in the order the calls began:
                       {index, name, arguments, result} or {index, name, arguments, error}

A callback handler records the calls, so the subagents' calls are in it, and the built-in tools' too. A call that no
tool ran (a name the agent does not have, a call refused before it ran) never reaches a tool callback: it is read from
the conversation when the agent's next model call begins, and recorded as an error with the text the agent was told.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import ToolMessage
from langgraph.types import Command

log = logging.getLogger(__name__)

NOT_ENDED = "no result: the run ended first"
MAX_RESULT_BYTES = 64 * 1024  # one recorded result or error (or one call's arguments): a whole document is not what a verifier needs


def capped(text: str, limit: int = MAX_RESULT_BYTES, what: str = "result") -> str:
    """The text, or its first `limit` bytes (cut between characters) and a line saying how long it was."""
    raw = text.encode("utf-8")
    if len(raw) <= limit:
        return text
    return f"{raw[:limit].decode('utf-8', errors='ignore')}\n[truncated: the {what} was {len(text)} characters]"


def capped_arguments(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """A call's arguments as they are recorded: whole when their JSON text is at most MAX_RESULT_BYTES. Over that, each
    argument whose own JSON text is over its share (MAX_RESULT_BYTES divided by the number of arguments) is replaced by a
    string, the start of that text and a line saying how long it was; the others are left as they are, so that the ids a
    verifier reads stay."""
    arguments = dict(arguments)
    if len(json.dumps(arguments, ensure_ascii=False, default=str).encode("utf-8")) <= MAX_RESULT_BYTES:
        return arguments
    share = MAX_RESULT_BYTES // len(arguments)
    out: dict[str, Any] = {}
    for key, value in arguments.items():
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
        out[key] = capped(text, share, "argument") if len(text.encode("utf-8")) > share else value
    return out


def artifacts_dir() -> Path:
    return Path(os.environ.get("SAI_ARTIFACTS_DIR") or "/logs/artifacts")


def _blocks_text(content: Any) -> str:
    """The text of a message's content: a string, or the text blocks of a list (other blocks have none)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block if isinstance(block, str) else block.get("text", "")
            for block in content
            if isinstance(block, str) or (isinstance(block, dict) and block.get("type", "text") == "text")
        )
    return "" if content is None else json.dumps(content, ensure_ascii=False, default=str)


def text_of(output: Any) -> str:
    """What a tool returned, as text: a string, a tool message, or the tool message of a Command's update."""
    if isinstance(output, str):
        return output
    if isinstance(output, Command):
        update = output.update if isinstance(output.update, dict) else {}
        carried = [m for m in update.get("messages", []) if isinstance(m, ToolMessage)]
        if carried:
            return _blocks_text(carried[-1].content)
        return json.dumps(update, ensure_ascii=False, default=str)
    return _blocks_text(getattr(output, "content", output))


def _call_ids_of(output: Any) -> list[str]:
    """The ids of the tool calls an output answers: a tool message's own, or those of a Command's tool messages."""
    if isinstance(output, ToolMessage):
        return [output.tool_call_id] if output.tool_call_id else []
    if isinstance(output, Command) and isinstance(output.update, dict):
        return [m.tool_call_id for m in output.update.get("messages", []) if isinstance(m, ToolMessage) and m.tool_call_id]
    return []


class ToolCallRecorder(BaseCallbackHandler):
    """Records every tool call of a run, whichever agent or subagent made it.

    `on_change` is called with the calls so far each time one begins, ends or is refused: the harness uses it to rewrite
    tool-calls.jsonl, so that a run that is stopped (a timeout, a SIGTERM, a kill) leaves what it had done.

    A call that no tool ran reaches no tool callback, so it would be missing. Each time a model is about to be called,
    the conversation it is given is read: a call in an AI message that has no record, and has an answer, was answered
    without a tool, and is recorded as an error with that answer's text. That covers a subagent's calls too, and a run
    that fails afterwards."""

    run_inline = True  # callbacks run on the event loop's thread, in order, not on an executor's
    raise_error = False

    def __init__(self, on_change: Callable[[list[dict]], None] | None = None) -> None:
        self._records: list[dict] = []
        self._open: dict[UUID, dict] = {}
        self._known: set[str] = set()  # ids of the tool calls that have a record
        self._on_change = on_change
        self._lock = threading.RLock()  # the records
        self._write_lock = threading.Lock()  # the writes: one at a time, each of a later snapshot than the one before

    def _changed(self) -> None:
        """Tell on_change the calls so far. A sync tool's callbacks come from a worker thread, so the snapshot is taken
        inside the write lock: a write never lands after one of a later snapshot. (The lock order is always this one,
        then the records'.)"""
        if self._on_change is None:
            return
        with self._write_lock:
            try:
                self._on_change(self.calls)
            except Exception as error:  # a full disk must not stop the run: the end of the run writes the files again
                log.warning("could not write tool-calls.jsonl: %s", type(error).__name__)

    def on_tool_start(
        self,
        serialized: Mapping[str, Any] | None,
        input_str: str,
        *,
        run_id: UUID,
        inputs: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = kwargs.get("name") or (serialized or {}).get("name") or "unknown"
        arguments = capped_arguments(inputs if isinstance(inputs, dict) else {"input": input_str})
        call_id = kwargs.get("tool_call_id")
        with self._lock:
            record = {"index": len(self._records), "name": name, "arguments": arguments}
            self._records.append(record)
            self._open[run_id] = record
            if call_id:
                self._known.add(call_id)
        self._changed()

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        with self._lock:
            record = self._open.pop(run_id, None)
            if record is None:
                return
            failed = isinstance(output, ToolMessage) and output.status == "error"
            record["error" if failed else "result"] = capped(text_of(output))
            self._known.update(_call_ids_of(output))  # a start that carried no id is known by its answer
        self._changed()

    def refuse(self, name: str, arguments: dict, message: str, call_id: str | None = None) -> None:
        """A call the harness refused to run (a blocked tool): recorded as a call that failed."""
        with self._lock:
            record = {"index": len(self._records), "name": name, "arguments": capped_arguments(arguments), "error": message}
            self._records.append(record)
            if call_id:
                self._known.add(call_id)
        self._changed()

    def on_chat_model_start(
        self, serialized: Mapping[str, Any] | None, messages: Sequence[Sequence[Any]], *, run_id: UUID, **kwargs: Any
    ) -> None:
        added = False
        with self._lock:
            for conversation in messages:
                added = self._record_unrun_calls(conversation) or added
        if added:
            self._changed()

    def _record_unrun_calls(self, conversation: Sequence[Any]) -> bool:
        """The calls in the AI messages of a conversation that have an answer and no record, as errors; whether any."""
        answers = {m.tool_call_id: m for m in conversation if isinstance(m, ToolMessage) and m.tool_call_id}
        added = False
        for message in conversation:
            if getattr(message, "type", None) != "ai":
                continue
            for call in getattr(message, "tool_calls", None) or []:
                call_id = call.get("id")
                answer = answers.get(call_id) if call_id else None
                if answer is None or call_id in self._known:  # unanswered: it may still be running
                    continue
                self._known.add(call_id)
                arguments = capped_arguments(call["args"] if isinstance(call.get("args"), dict) else {})
                record = {"index": len(self._records), "name": call.get("name") or "unknown", "arguments": arguments}
                record["error"] = capped(text_of(answer))
                self._records.append(record)
                added = True
        return added

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        with self._lock:
            record = self._open.pop(run_id, None)
            if record is None:
                return
            record["error"] = capped(str(error))
        self._changed()

    @property
    def calls(self) -> list[dict]:
        """The calls so far, in the order they began; one that never ended is an error."""
        with self._lock:
            return [r if ("result" in r or "error" in r) else {**r, "error": NOT_ENDED} for r in self._records]


def final_answer_of(result: Any) -> str | None:
    """The text of the run's last message when it is the agent's reply; None when the run did not end on one."""
    messages = result.get("messages") if isinstance(result, dict) else None
    if not messages:
        return None
    last = messages[-1]
    return _blocks_text(last.content) if getattr(last, "type", None) == "ai" else None


def write_calls(directory: Path | str, calls: list[dict]) -> None:
    """tool-calls.jsonl, replaced atomically: a reader (or a kill) never finds half a file. The temporary file is this
    thread's own, so two writers never share one."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    lines = "".join(json.dumps(call, ensure_ascii=False, default=str) + "\n" for call in calls)
    temporary = folder / f".tool-calls.{os.getpid()}.{threading.get_ident()}.tmp"
    temporary.write_text(lines, encoding="utf-8")
    os.replace(temporary, folder / "tool-calls.jsonl")


def write_artifacts(directory: Path | str, calls: list[dict], answer: str | None) -> None:
    folder = Path(directory)
    write_calls(folder, calls)
    if answer is not None:
        (folder / "final-answer.txt").write_text(answer, encoding="utf-8")
