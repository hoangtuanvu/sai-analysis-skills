"""Flag evidence that points at the message it found: `field` and `path`, in the syntax `show --path` reads."""

import json

import pytest
from sai_trace.calls import content_path, message_paths, messages_of
from sai_trace.digest import build
from sai_trace.flags import _ev
from sai_trace.show import show, walk

from tests.traces import (
    MANY_TOOLS,
    agent_rows,
    agent_session_trace,
    agent_trace,
    build_trace,
    memo_turn,
    other_agent_trace,
    usage,
)

HELLO = {"role": "user", "content": "hello"}
REPLY = {"role": "assistant", "content": "hi"}
FAILED = "An unexpected error occurred (AttributeError). Please retry."     # as the flagged trace's history holds it


def lc(kind: str, text: str) -> dict:
    """A serialised LangChain message, as a chain's export writes it."""
    return {"lc": 1, "type": "constructor", "id": ["langchain", "schema", "messages", kind],
            "kwargs": {"content": text, "type": kind}}


def digest_of(tmp_path, raw: dict, stem: str = "t"):
    """The trace written as an export file, and its digest as the digest command builds it."""
    file = tmp_path / f"{stem}.json"
    file.write_text(json.dumps(raw))
    return file, build([file], tokenizer="chars")["traces"][0]


def flags_of(trace: dict) -> dict:
    return {f["code"]: f for f in trace["flags"]}


def input_of(raw: dict, observation: str):
    return next(o for o in raw["observations"] if o["id"] == observation)["input"]


def one_call(gen_input) -> dict:
    """A trace of one model call whose input is `gen_input`, in whatever form."""
    fields = {"model": "vendor/model-x", "input": gen_input, "output": {"role": "assistant", "content": "ok"}}
    fields.update(usage(500, 0, 5))
    return build_trace([("root-span-0001", None, "SPAN", "turn", 0.0, 2.0, {}),
                        ("only-gen-00001", "root-span-0001", "GENERATION", "ChatModel", 0.1, 1.9, fields)])


# ---- where a message sits in the input ---------------------------------------------------------------------------

def test_message_paths_are_where_show_finds_each_message():
    assert message_paths({"messages": [HELLO, REPLY]}) == ["messages.0", "messages.1"]
    assert message_paths([HELLO]) == ["0"]
    assert message_paths('[{"role": "user", "content": "x"}]') == [None]


# An item messages_of drops (here 7) leaves a gap in the raw list's indices; the kept messages aren't renumbered.
FORMS = {
    "openai": ({"messages": [HELLO, 7, REPLY], "tools": []}, ["messages.0", "messages.2"]),
    "list": ([HELLO, 7, REPLY], ["0", "2"]),
    "batch": ([[HELLO, 7, REPLY]], ["0.0", "0.2"]),
    "openai batch": ({"messages": [[HELLO, 7, REPLY]]}, ["messages.0.0", "messages.0.2"]),
}


@pytest.mark.parametrize("name", FORMS)
def test_a_message_path_steps_to_its_message(name):
    form, expected = FORMS[name]
    paths = message_paths(form)
    assert paths == expected and len(paths) == len(messages_of(form)[0])
    assert [m.path for m in messages_of(form)[0]] == paths               # each message knows its own place too
    assert [walk(form, path) for path in paths] == [HELLO, REPLY]


def test_a_string_input_has_no_paths():
    """show can't step into a string, so no message of one has a path, whether it holds JSON or not."""
    assert message_paths(json.dumps({"messages": [HELLO, REPLY]})) == [None, None]
    assert message_paths("just a prompt") == [None]
    assert message_paths("") == []


def test_the_content_path_is_where_the_message_stores_its_text():
    assert content_path(HELLO, "messages.0") == "messages.0.content"
    assert content_path(lc("AIMessage", "hi"), "3") == "3.kwargs.content"
    assert content_path("hello", "0.2") == "0.2"                                 # a string message is its own text
    assert content_path({"role": "assistant", "tool_calls": []}, "1") == "1"      # no content: show reads it whole
    assert content_path({"lc": 1, "id": ["langchain", "AIMessage"], "kwargs": {"type": "ai"}}, "1") == "1.kwargs"
    assert content_path(HELLO, None) is None


def test_evidence_carries_field_and_path_only_when_given():
    assert _ev("obs-1") == {"observation": "obs-1", "detail": ""}
    assert _ev("obs-1", "a detail") == {"observation": "obs-1", "detail": "a detail"}
    assert _ev("obs-1", "d", "input", "messages.2.content") == {
        "observation": "obs-1", "detail": "d", "field": "input", "path": "messages.2.content"}


# ---- what the flags cite -------------------------------------------------------------------------------------------

def test_message_flags_point_at_their_message(tmp_path, flagged_trace):
    file, trace = digest_of(tmp_path, flagged_trace, "flagged")
    flags = flags_of(trace)
    history = input_of(flagged_trace, "gen-client-0002")["messages"]
    asked = {       # flag → the text of the one message its evidence points at
        "truncated-tool-output": "[... truncated: 1234 more characters]",
        "evicted-then-read": "Tool result too large",
        "large-tool-result": "y" * 25000,
        "error-in-history": FAILED,
        "tool-errors": "Error editing file",
        "duplicate-prompt-lines": "<agent_memory>",       # the system prompt holds the repeated line and the memory
        "memory-in-prompt": "<agent_memory>",
    }
    for code, text in asked.items():
        [item] = flags[code]["evidence"]
        index = next(i for i, m in enumerate(history) if text in str(m["content"]))
        assert (item["observation"], item["field"], item["path"]) == ("gen-client-0002", "input",
                                                                     f"messages.{index}.content"), code
        assert text in show(file, item["observation"], item["field"], item["path"], 10**6), code


def test_a_repeated_call_points_at_the_whole_message_that_started_it(tmp_path):
    """The calls aren't in the message's text (that is empty), so the evidence cites the message, not its content."""
    raw = agent_trace()
    file, trace = digest_of(tmp_path, raw)
    [item] = flags_of(trace)["repeated-tool-calls"]["evidence"]
    history = input_of(raw, item["observation"])["messages"]
    first = next(i for i, m in enumerate(history) if any(c["function"]["name"] == "execute"
                                                         for c in m.get("tool_calls", [])))
    shown = show(file, item["observation"], item["field"], item["path"], 10**6)
    assert "execute" in shown                                   # what it reads back names the repeated tool
    assert json.loads(shown) == history[first]                  # and is the whole message, calls included
    assert "execute" in item["detail"]
    assert (item["field"], item["path"]) == ("input", f"messages.{first}")


def test_tool_flags_point_at_the_tools_of_the_input(tmp_path, flagged_trace):
    file, trace = digest_of(tmp_path, flagged_trace, "flagged")
    [sprawl] = flags_of(trace)["tool-sprawl"]["evidence"]
    assert (sprawl["field"], sprawl["path"]) == ("input", "tools")
    assert len(json.loads(show(file, sprawl["observation"], "input", "tools", 10**6))) == len(MANY_TOOLS)
    file, trace = digest_of(tmp_path, agent_trace(), "agent")
    [idle] = flags_of(trace)["idle-tools"]["evidence"]
    assert (idle["field"], idle["path"]) == ("input", "tools")
    assert "render_chart" in show(file, idle["observation"], idle["field"], idle["path"], 10**6)


def test_a_prompt_flag_has_a_place_only_when_one_system_message_holds_it(tmp_path):
    line = "NOTE: ANSWER IN ONE LANGUAGE ONLY, ALWAYS."
    memory = "<agent_memory>\n# User Profile\n- likes tea\n</agent_memory>"

    def system(text: str) -> dict:
        return {"role": "system", "content": text}

    held = [system(f"# Role\nYou help.\n{memory}"), system(f"{line}\n{line}\n"), HELLO]
    _, trace = digest_of(tmp_path, one_call({"messages": held}), "held")
    flags = flags_of(trace)
    [repeat] = flags["duplicate-prompt-lines"]["evidence"]
    [block] = flags["memory-in-prompt"]["evidence"]
    assert (repeat["path"], block["path"]) == ("messages.1.content", "messages.0.content")
    spread = [system(f"{line}\n"), system(f"{line}\n"), HELLO]       # repeated across messages, not within one
    _, trace = digest_of(tmp_path, one_call({"messages": spread}), "spread")
    [repeat] = flags_of(trace)["duplicate-prompt-lines"]["evidence"]
    assert set(repeat) == {"observation", "detail"}
    profile = [system("# Role\nYou help.\n# User Profile\n- likes tea\n"), HELLO]       # memory with no tag around it
    _, trace = digest_of(tmp_path, one_call({"messages": profile}), "profile")
    [block] = flags_of(trace)["memory-in-prompt"]["evidence"]
    assert block["path"] == "messages.0.content"


@pytest.mark.parametrize("gen_input, path", [
    ({"messages": [HELLO, {"role": "assistant", "content": FAILED}]}, "messages.1.content"),
    ([HELLO, {"role": "assistant", "content": FAILED}], "1.content"),
    ([[HELLO, {"role": "assistant", "content": FAILED}]], "0.1.content"),
    ([lc("HumanMessage", "hello"), lc("AIMessage", FAILED)], "1.kwargs.content"),
], ids=["openai", "list", "batch", "serialised langchain"])
def test_the_path_is_the_content_as_the_input_stores_it(tmp_path, gen_input, path):
    file, trace = digest_of(tmp_path, one_call(gen_input))
    [item] = flags_of(trace)["error-in-history"]["evidence"]
    assert (item["field"], item["path"]) == ("input", path)
    assert show(file, item["observation"], item["field"], item["path"], 10**6) == FAILED


def test_a_message_without_content_is_cited_whole(tmp_path):
    history = [{k: v for k, v in m.items() if k != "content"} if m.get("tool_calls") else m for m in memo_turn()]
    raw = build_trace(agent_rows(history, "[Mon 2026-01-05 09:05] thanks", ["Done."]))
    file, trace = digest_of(tmp_path, raw)
    [item] = flags_of(trace)["repeated-tool-calls"]["evidence"]
    messages = input_of(raw, item["observation"])["messages"]
    first = next(i for i, m in enumerate(messages)
                 if "tool_calls" in m and m["tool_calls"][0]["function"]["name"] == "execute")
    assert (item["field"], item["path"]) == ("input", f"messages.{first}")          # there is no .content to point at
    assert "execute" in show(file, item["observation"], item["field"], item["path"], 10**6)


def test_a_string_input_gives_evidence_without_a_path(tmp_path, flagged_trace):
    for observation in flagged_trace["observations"]:
        if observation["id"] == "gen-client-0002":
            observation["input"] = json.dumps(observation["input"])         # the same input, as a JSON string
    file, trace = digest_of(tmp_path, flagged_trace, "flagged")
    flags = flags_of(trace)
    assert {"truncated-tool-output", "error-in-history", "tool-sprawl", "duplicate-prompt-lines"} <= set(flags)
    for flag in trace["flags"]:
        for item in flag["evidence"]:
            assert set(item) == {"observation", "detail"}, (flag["code"], item)     # no field or path, not even None


def test_every_path_is_one_show_can_read(tmp_path, flagged_trace, busy_trace, clean_trace, harness_trace):
    raws = [flagged_trace, busy_trace, clean_trace, harness_trace, agent_trace(), agent_session_trace(),
            other_agent_trace()]
    pointed = set()
    for n, raw in enumerate(raws):
        file, trace = digest_of(tmp_path, raw, f"t{n}")
        for flag in trace["flags"]:
            for item in flag["evidence"]:
                assert set(item) in ({"observation", "detail"}, {"observation", "detail", "field", "path"}), item
                if "path" in item:
                    pointed.add(flag["code"])
                    assert item["field"] == "input" and isinstance(item["path"], str)
                    show(file, item["observation"], item["field"], item["path"], 10**6)       # doesn't raise
    assert {"truncated-tool-output", "error-in-history", "tool-sprawl", "idle-tools", "repeated-tool-calls"} <= pointed
