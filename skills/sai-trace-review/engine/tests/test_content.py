"""The conversation a call carried, the prompt's anatomy, payload sizes and the privacy scan."""

import json

from sai_trace.calls import messages_of
from sai_trace.conversation import conversation, payload, prompt_anatomy
from sai_trace.load import normalize
from sai_trace.privacy import find, mask, scan
from sai_trace.tokens import get_tokenizer

from tests.traces import build_trace


def tool_call(name: str, args: dict, call_id: str) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def msgs(*raw):
    return messages_of({"messages": list(raw)})[0]


SYSTEM = {"role": "system", "content": "# Role\nYou help travellers.\n# Rules\nAlways cite the guide.\n"}


def test_turns_steps_and_tools():
    history = msgs(
        SYSTEM,
        {"role": "user", "content": "[Mon 2026-01-05 09:00 GMT+1] Find cafés"},
        {"role": "assistant", "content": "", "tool_calls": [tool_call("search", {"q": "café"}, "c1")]},
        {"role": "tool", "tool_call_id": "c1", "content": "result one"},
        {"role": "assistant", "content": "", "tool_calls": [tool_call("search", {"q": "bakery"}, "c2")]},
        {"role": "tool", "tool_call_id": "c2", "content": "result two"},
        {"role": "assistant", "content": "Here are three cafés."},
        {"role": "user", "content": "[Mon 2026-01-05 09:05 GMT+1] thanks"},
        {"role": "assistant", "content": "You're welcome."},
    )
    talk = conversation(history)
    assert [t["steps"] for t in talk["turns"]] == [3, 1]
    assert talk["turns"][0]["tool_calls"] == {"search": 2}
    assert talk["turns"][0]["at"] == "Mon 2026-01-05 09:00 GMT+1"
    assert talk["turns"][1]["user_preview"] == "thanks"
    assert [r["name"] for r in talk["tool_results"]] == ["search", "search"]


def test_truncation_eviction_and_read_back():
    history = msgs(
        {"role": "user", "content": "Read the rules"},
        {"role": "assistant", "content": "", "tool_calls": [tool_call("load_skill", {"name": "rules"}, "c1"),
                                                             tool_call("lookup", {"q": "rules"}, "c2")]},
        {"role": "tool", "tool_call_id": "c1", "content": "x" * 600 + "\n\n[... truncated: 1234 more characters]"},
        {"role": "tool", "tool_call_id": "c2",
         "content": "Tool result too large, the result was saved in the filesystem at /large_tool_results/c2"},
        {"role": "assistant", "content": "",
         "tool_calls": [tool_call("read_file", {"file_path": "/large_tool_results/c2"}, "c3")]},
        {"role": "tool", "tool_call_id": "c3", "content": "y" * 25000},
    )
    results = {r["name"]: r for r in conversation(history)["tool_results"]}
    assert results["load_skill"]["truncated_more"] == 1234
    assert results["lookup"]["evicted"] is True
    assert results["lookup"]["read_back_chars"] == 25000
    assert results["read_file"]["truncated_more"] is None


def test_errors_in_history():
    history = msgs(
        {"role": "user", "content": "how much is the fine?"},
        {"role": "assistant", "content": "An unexpected error occurred (AttributeError). Please retry."},
        {"role": "user", "content": "again"},
        {"role": "assistant", "content": "Error handling in the guide: " + "a long, fine answer. " * 40},
        {"role": "assistant", "content": "", "tool_calls": [tool_call("edit_file", {"path": "/tmp/a"}, "c9")]},
        {"role": "tool", "tool_call_id": "c9", "content": "Error editing file: status_code: 400, body: no match"},
    )
    talk = conversation(history)
    assert len(talk["error_messages"]) == 1 and talk["error_messages"][0]["turn"] == 1
    assert [r["error"] for r in talk["tool_results"]] == [True]


def test_prompt_anatomy():
    repeated = "NOTE: ANSWER IN ONE LANGUAGE ONLY, ALWAYS."
    system = (f"# Role\nYou help.\n# Tools\nUse search.\n{repeated}\n{repeated}\n{repeated}\n"
              "## Memory\n<agent_memory>\n# User Profile\n- likes tea\n</agent_memory>\n")
    tools = [{"type": "function", "function": {"name": "mcp__docs_store__search", "parameters": {}}},
             {"type": "function", "function": {"name": "read_file", "parameters": {}}}]
    anatomy = prompt_anatomy(msgs({"role": "system", "content": system}), tools, get_tokenizer("chars"))
    assert [s["title"] for s in anatomy["sections"]][:3] == ["Role", "Tools", "Memory"]
    assert anatomy["repeated_lines"] == [{"text": repeated, "count": 3, "input_path": "messages.0.content"}]
    assert anatomy["memory_blocks"][0]["tag"] == "agent_memory"
    assert anatomy["tool_count"] == 2
    assert anatomy["servers"] == {"docs_store": 1}
    assert {t["name"]: t["server"] for t in anatomy["tools"]}["read_file"] is None


def test_mask_and_scan():
    text = ("Write to person@example.com or call +84 912 345 678 / 0912345678. Key sk-" "abcdefghijklmnopqrstuvwx. "
            "Request 50338312-131f-44fa-9b5a-123456789012 done.")
    masked = mask(text)
    for secret in ("person@example.com", "+84 912 345 678", "0912345678", "sk-" "abcdefghijklmnopqrstuvwx"):
        assert secret not in masked
    assert "<email>" in masked and "<phone>" in masked and "<secret>" in masked
    assert "50338312-131f-44fa-9b5a-123456789012" in masked
    assert scan({"a": [text, {"b": text}]}) == {"email": 1, "phone": 2, "long_number": 0, "secret": 1}
    assert ("email", "person@example.com") in find(text)


def test_payload_repeated_state():
    state = {"messages": ["m" * 60000]}
    rows = [("root-span-0001", None, "SPAN", "root", 0.0, 1.0, {}),
            *[(f"mw-after-{i:05d}", "root-span-0001", "CHAIN", "TodoListMiddleware.after_model", 0.1 * i, 0.1 * i + 0.05,
               {"input": state, "metadata": {"langgraph_node": "TodoListMiddleware.after_model"}}) for i in range(1, 4)]]
    data = payload(normalize(build_trace(rows), "t", "t.json"))
    assert data["repeated_state"]["count"] == 3
    assert data["repeated_state"]["bytes"] >= 180000
    assert 0 < data["repeated_state"]["share"] <= 1
    assert data["largest"][0]["bytes"] >= 60000
    assert data["sizes"]["mw-after-00001"][0] >= 60000
