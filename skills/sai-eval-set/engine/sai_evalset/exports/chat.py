"""chat: each qa case and replayed conversation as a list of messages any chat runner replays, the target the last user
message; each live conversation as a script of user turns a runner plays against the agent.

A replayed history turn is the user's message; then, when it called tools, the assistant's tool calls (ids
call_<turn>_<i>, the arguments as mined or written, as a JSON string of what was kept when mining cut them) and one tool message per call, in order, its result or "" when it
never returned; then the assistant's text. A user message with documents carries them as attachments: the corpus id
names the file the team's runner supplies.
"""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence

from ..workspace import dumps_jsonl


def _attachments(documents: Sequence[Mapping]) -> list[dict]:
    return [{"type": "document", "corpus_id": document.get("corpus_id"), "name": document.get("name"),
             "role": document.get("role")} for document in documents]


def _user(text: str, documents: Sequence[Mapping] | None) -> dict:
    message = {"role": "user", "content": text}
    if documents:
        message["attachments"] = _attachments(documents)
    return message


def _arguments(args: object) -> str:
    """A call's arguments as a JSON text: as mined when they read as JSON, else (cut when mined, CNV-replay-cut) as a
    JSON string of what was kept."""
    if isinstance(args, str):
        try:
            json.loads(args)
            return args
        except ValueError:
            return json.dumps(args, ensure_ascii=False)
    return json.dumps(args if args is not None else {}, ensure_ascii=False, sort_keys=True)


def messages(case: Mapping) -> list[dict]:
    """The case's messages, the target last."""
    if case["kind"] != "conversation":
        return [_user(case["question"], case.get("documents"))]
    found: list[dict] = []
    for turn in case["input"]["turns"]:
        found.append(_user(turn["user"]["text"], turn["user"].get("documents")))
        reply = turn.get("assistant")
        if reply is None:
            continue
        calls = reply.get("tool_calls") or []
        ids = [f"call_{turn['n']}_{i}" for i in range(1, len(calls) + 1)]
        if calls:
            found.append({"role": "assistant", "content": None, "tool_calls": [
                {"id": call_id, "type": "function", "function": {"name": call["name"],
                                                                 "arguments": _arguments(call.get("args"))}}
                for call_id, call in zip(ids, calls, strict=True)]})
            found += [{"role": "tool", "tool_call_id": call_id, "content": call.get("result") or ""}
                      for call_id, call in zip(ids, calls, strict=True)]
        found.append({"role": "assistant", "content": reply.get("text")})
    return found


def metadata(case: Mapping, release: str) -> dict:
    return {"case_id": case["case_id"], "kind": case["kind"], "split": case.get("split"), "release": release,
            "target_turn": (case.get("input") or {}).get("target_turn", 1), "persona": case.get("persona"),
            "domain": case.get("domain"), "job": case.get("job"), "slices": case.get("slices") or [],
            "as_of": case.get("as_of"), "as_of_mode": case.get("as_of_mode"), "expected": case.get("expected") or {},
            "label_origin": case.get("label_origin")}


def write(cases: Sequence[Mapping], *, release: str, split: str) -> tuple[dict[str, bytes], Counter]:
    """chat/<split>.jsonl, and chat/<split>.script.jsonl when the split holds live conversations."""
    records, script = [], []
    for case in cases:
        if case["kind"] == "conversation" and case["input"]["mode"] == "live":
            script.append({"user_turns": [{"n": turn["n"], "content": turn["user"]["text"],
                                           **({"attachments": _attachments(turn["user"]["documents"])}
                                              if turn["user"].get("documents") else {})}
                                          for turn in case["input"]["turns"]],
                           "metadata": metadata(case, release)})
        elif case["kind"] in ("qa", "conversation"):
            records.append({"messages": messages(case), "metadata": metadata(case, release)})
    files = {f"chat/{split}.jsonl": dumps_jsonl(records)}
    if script:
        files[f"chat/{split}.script.jsonl"] = dumps_jsonl(script)
    return files, Counter()
