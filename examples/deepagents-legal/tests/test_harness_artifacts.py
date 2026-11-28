"""Artifact contract v1: what a run leaves in /logs/artifacts for a verifier that sees nothing else.

final-answer.txt is the agent's final reply; tool-calls.jsonl holds one JSON object per tool call, in the order the
calls began: index, name, arguments, and result or error.
"""

from __future__ import annotations

import json
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from legal_harness.artifacts import ToolCallRecorder, artifacts_dir, final_answer_of, write_artifacts, write_calls


def start(recorder: ToolCallRecorder, name: str, args: dict, call_id: str | None = None) -> object:
    """What LangChain's tool run tells a handler when a tool starts (its `tool_call_id` is a keyword)."""
    run_id = uuid4()
    extra = {"tool_call_id": call_id} if call_id else {}
    recorder.on_tool_start({"name": name}, str(args), run_id=run_id, inputs=args, name=name, **extra)
    return run_id


def model_starts(recorder: ToolCallRecorder, *conversation) -> None:
    """What LangChain's chat model run tells a handler before each model call: the conversation it is about to be given."""
    recorder.on_chat_model_start({}, [list(conversation)], run_id=uuid4())


def asks(*calls: tuple[str, dict, str]) -> AIMessage:
    """An AI message that asks for these calls, (name, args, id) each."""
    return AIMessage("", tool_calls=[{"type": "tool_call", "name": n, "args": a, "id": i} for n, a, i in calls])


def test_a_call_is_recorded_with_its_arguments_and_its_result():
    recorder = ToolCallRecorder()
    run_id = start(recorder, "get_provision", {"provision_id": "31/2099/QH99#d7.k1"})
    recorder.on_tool_end(ToolMessage(content='{"id":"31/2099/QH99#d7.k1"}', tool_call_id="c1"), run_id=run_id)
    assert recorder.calls == [
        {"index": 0, "name": "get_provision", "arguments": {"provision_id": "31/2099/QH99#d7.k1"}, "result": '{"id":"31/2099/QH99#d7.k1"}'}
    ]


def test_a_result_in_content_blocks_is_its_text():
    recorder = ToolCallRecorder()
    run_id = start(recorder, "search_law", {"query": "q"})
    blocks = [{"type": "text", "text": "[1]", "id": "lc_1"}, {"type": "text", "text": "[2]", "id": "lc_2"}]
    recorder.on_tool_end(ToolMessage(content=blocks, tool_call_id="c1"), run_id=run_id)
    assert recorder.calls[0]["result"] == "[1][2]"


def test_a_tool_message_with_status_error_is_an_error_not_a_result():
    recorder = ToolCallRecorder()
    run_id = start(recorder, "get_provision", {"provision_id": "bad"})
    recorder.on_tool_end(ToolMessage(content="not found", tool_call_id="c1", status="error"), run_id=run_id)
    assert recorder.calls == [{"index": 0, "name": "get_provision", "arguments": {"provision_id": "bad"}, "error": "not found"}]


def test_a_raised_error_is_recorded_as_an_error():
    recorder = ToolCallRecorder()
    run_id = start(recorder, "execute", {"command": "ls"})
    recorder.on_tool_error(RuntimeError("no sandbox"), run_id=run_id)
    assert recorder.calls[0]["error"] == "no sandbox" and "result" not in recorder.calls[0]


def test_a_command_result_is_the_text_of_the_tool_message_it_carries():
    recorder = ToolCallRecorder()
    run_id = start(recorder, "task", {"description": "d", "subagent_type": "general-purpose"})
    recorder.on_tool_end(Command(update={"messages": [ToolMessage(content="sub answer", tool_call_id="c1")]}), run_id=run_id)
    assert recorder.calls[0]["result"] == "sub answer"


def test_a_refused_call_is_recorded_as_an_error_in_its_place():
    recorder = ToolCallRecorder()
    run_id = start(recorder, "search_law", {"query": "q"})
    recorder.on_tool_end("hits", run_id=run_id)
    recorder.refuse("get_document", {"doc_id": "d"}, "Tool 'get_document' is not available.")
    assert recorder.calls[1] == {
        "index": 1, "name": "get_document", "arguments": {"doc_id": "d"}, "error": "Tool 'get_document' is not available.",
    }


def test_calls_keep_the_order_they_began_in_when_they_end_in_another():
    recorder = ToolCallRecorder()
    first, second = start(recorder, "a", {}), start(recorder, "b", {})
    recorder.on_tool_end("second answer", run_id=second)
    recorder.on_tool_end("first answer", run_id=first)
    assert [(c["index"], c["name"], c["result"]) for c in recorder.calls] == [(0, "a", "first answer"), (1, "b", "second answer")]


def test_a_call_that_never_ended_is_listed_as_an_error():
    recorder = ToolCallRecorder()
    start(recorder, "search_law", {"query": "q"})
    assert recorder.calls == [{"index": 0, "name": "search_law", "arguments": {"query": "q"}, "error": "no result: the run ended first"}]


def test_a_tool_end_nobody_started_is_ignored():
    recorder = ToolCallRecorder()
    recorder.on_tool_end("x", run_id=uuid4())
    recorder.on_tool_error(RuntimeError("x"), run_id=uuid4())
    assert recorder.calls == []


def test_the_files_are_written_with_the_vietnamese_as_text(tmp_path):
    calls = [{"index": 0, "name": "search_law", "arguments": {"query": "cấp đổi"}, "result": "15 ngày làm việc"}]
    write_artifacts(tmp_path / "logs" / "artifacts", calls, "Theo khoản 1 Điều 7: 15 ngày làm việc.")
    folder = tmp_path / "logs" / "artifacts"
    assert (folder / "final-answer.txt").read_text(encoding="utf-8") == "Theo khoản 1 Điều 7: 15 ngày làm việc."
    text = (folder / "tool-calls.jsonl").read_text(encoding="utf-8")
    assert "cấp đổi" in text and "\\u" not in text
    assert text.endswith("\n") and len(text.splitlines()) == 1
    assert json.loads(text) == calls[0]


def test_no_final_answer_means_no_final_answer_file(tmp_path):
    write_artifacts(tmp_path, [], None)
    assert not (tmp_path / "final-answer.txt").exists()
    assert (tmp_path / "tool-calls.jsonl").read_text() == ""


def test_the_final_answer_is_the_text_of_the_last_ai_message():
    assert final_answer_of({"messages": [HumanMessage("q"), AIMessage("the answer")]}) == "the answer"
    blocks = [{"type": "text", "text": "part one, "}, {"type": "text", "text": "part two"}, {"type": "reasoning", "text": "x"}]
    assert final_answer_of({"messages": [AIMessage(content=blocks)]}) == "part one, part two"


def test_a_run_that_ended_on_something_else_has_no_final_answer():
    assert final_answer_of({"messages": [AIMessage("a"), ToolMessage(content="t", tool_call_id="c")]}) is None
    assert final_answer_of({"messages": []}) is None
    assert final_answer_of({}) is None
    assert final_answer_of(None) is None


def test_the_artifacts_dir_is_the_env_or_the_harbor_default(monkeypatch):
    monkeypatch.delenv("SAI_ARTIFACTS_DIR", raising=False)
    assert str(artifacts_dir()) == "/logs/artifacts"
    monkeypatch.setenv("SAI_ARTIFACTS_DIR", "/somewhere")
    assert str(artifacts_dir()) == "/somewhere"


def test_an_empty_reply_is_an_empty_final_answer_not_a_missing_one(tmp_path):
    assert final_answer_of({"messages": [AIMessage("")]}) == ""
    write_artifacts(tmp_path, [], "")
    assert (tmp_path / "final-answer.txt").read_text() == ""


def test_a_result_over_the_cap_is_cut_at_the_cap_and_says_so():
    from legal_harness.artifacts import MAX_RESULT_BYTES

    recorder = ToolCallRecorder()
    run_id = start(recorder, "get_document", {"doc_id": "d"})
    recorder.on_tool_end(ToolMessage(content="ạ" * 200_000, tool_call_id="c1"), run_id=run_id)
    result = recorder.calls[0]["result"]
    body, _, marker = result.partition("\n[truncated")
    assert len(body.encode("utf-8")) <= MAX_RESULT_BYTES and MAX_RESULT_BYTES == 64 * 1024
    assert body.encode("utf-8").decode("utf-8") == body, "cut between characters, not inside one"
    assert marker and "200000" in marker, "the marker says how long the result was"
    assert len(json.dumps(recorder.calls[0], ensure_ascii=False).encode("utf-8")) < MAX_RESULT_BYTES + 1024


def test_an_error_over_the_cap_is_cut_too_and_a_result_at_the_cap_is_left_whole():
    from legal_harness.artifacts import MAX_RESULT_BYTES

    recorder = ToolCallRecorder()
    first, second = start(recorder, "a", {}), start(recorder, "b", {})
    recorder.on_tool_error(RuntimeError("x" * (MAX_RESULT_BYTES + 5)), run_id=first)
    recorder.on_tool_end("y" * MAX_RESULT_BYTES, run_id=second)
    assert "[truncated" in recorder.calls[0]["error"]
    assert recorder.calls[1]["result"] == "y" * MAX_RESULT_BYTES


# --- calls no tool ran: a name the agent does not have, a call refused before it ran ----------------------------------------

NOT_A_TOOL = "Error: get_the_law is not a valid tool, try one of [search_law, get_provision]."


def test_a_call_no_tool_ran_is_recorded_when_the_next_model_call_begins_with_the_error_the_agent_was_told():
    recorder = ToolCallRecorder()
    ran = start(recorder, "search_law", {"query": "q"}, call_id="c1")
    recorder.on_tool_end(ToolMessage(content="hits", tool_call_id="c1"), run_id=ran)
    model_starts(
        recorder,
        HumanMessage("q"),
        asks(("search_law", {"query": "q"}, "c1"), ("get_the_law", {"x": 1}, "c2")),
        ToolMessage(content="hits", tool_call_id="c1"),
        ToolMessage(content=NOT_A_TOOL, tool_call_id="c2", status="error"),
    )
    assert recorder.calls == [
        {"index": 0, "name": "search_law", "arguments": {"query": "q"}, "result": "hits"},
        {"index": 1, "name": "get_the_law", "arguments": {"x": 1}, "error": NOT_A_TOOL},
    ]


def test_a_call_a_tool_ran_is_not_recorded_a_second_time():
    recorder = ToolCallRecorder()
    ran = start(recorder, "search_law", {"query": "q"}, call_id="c1")
    recorder.on_tool_end(ToolMessage(content="hits", tool_call_id="c1"), run_id=ran)
    model_starts(recorder, HumanMessage("q"), asks(("search_law", {"query": "q"}, "c1")), ToolMessage(content="hits", tool_call_id="c1"))
    assert [c["name"] for c in recorder.calls] == ["search_law"]


def test_a_call_that_began_without_its_id_is_still_not_recorded_a_second_time():
    """The id is learned from the tool's own message when it ends, so a start that did not carry one cannot double a call."""
    recorder = ToolCallRecorder()
    ran = start(recorder, "search_law", {"query": "q"})
    recorder.on_tool_end(ToolMessage(content="hits", tool_call_id="c1"), run_id=ran)
    model_starts(recorder, HumanMessage("q"), asks(("search_law", {"query": "q"}, "c1")), ToolMessage(content="hits", tool_call_id="c1"))
    assert len(recorder.calls) == 1


def test_a_call_a_command_answered_is_not_recorded_a_second_time():
    recorder = ToolCallRecorder()
    ran = start(recorder, "task", {"description": "d"})
    recorder.on_tool_end(Command(update={"messages": [ToolMessage(content="sub answer", tool_call_id="c1")]}), run_id=ran)
    model_starts(recorder, HumanMessage("q"), asks(("task", {"description": "d"}, "c1")), ToolMessage(content="sub answer", tool_call_id="c1"))
    assert len(recorder.calls) == 1


def test_a_call_no_tool_ran_is_recorded_once_however_many_model_calls_see_it():
    recorder = ToolCallRecorder()
    conversation = (HumanMessage("q"), asks(("get_the_law", {}, "c2")), ToolMessage(content=NOT_A_TOOL, tool_call_id="c2", status="error"))
    model_starts(recorder, *conversation)
    model_starts(recorder, *conversation, AIMessage("again"), HumanMessage("more"))
    assert [(c["index"], c["name"]) for c in recorder.calls] == [(0, "get_the_law")]


def test_a_call_that_has_no_message_yet_is_not_recorded_it_may_still_be_running():
    recorder = ToolCallRecorder()
    model_starts(recorder, HumanMessage("q"), asks(("search_law", {"query": "q"}, "c1")))
    assert recorder.calls == []


def test_a_call_the_gate_refused_is_not_recorded_a_second_time():
    recorder = ToolCallRecorder()
    recorder.refuse("get_document", {"doc_id": "d"}, "Tool 'get_document' is not available.", "c3")
    model_starts(
        recorder,
        HumanMessage("q"),
        asks(("get_document", {"doc_id": "d"}, "c3")),
        ToolMessage(content="Tool 'get_document' is not available.", tool_call_id="c3", status="error"),
    )
    assert [c["name"] for c in recorder.calls] == ["get_document"]


def test_a_call_no_tool_ran_is_an_error_whatever_status_its_message_has_and_is_cut_at_the_cap():
    from legal_harness.artifacts import MAX_RESULT_BYTES

    recorder = ToolCallRecorder()
    model_starts(
        recorder,
        HumanMessage("q"),
        asks(("a", {}, "c1"), ("b", {}, "c2")),
        ToolMessage(content="Tool call a with id c1 was cancelled.", tool_call_id="c1"),
        ToolMessage(content="x" * (MAX_RESULT_BYTES + 5), tool_call_id="c2", status="error"),
    )
    first, second = recorder.calls
    assert first["error"] == "Tool call a with id c1 was cancelled." and "result" not in first
    assert "[truncated" in second["error"]


def test_the_files_are_told_when_a_call_no_tool_ran_is_added():
    changes: list[list[dict]] = []
    recorder = ToolCallRecorder(on_change=changes.append)
    model_starts(recorder, HumanMessage("q"), asks(("get_the_law", {}, "c2")), ToolMessage(content=NOT_A_TOOL, tool_call_id="c2", status="error"))
    assert [c["name"] for c in changes[-1]] == ["get_the_law"]


def test_a_conversation_with_no_calls_changes_nothing_and_tells_nobody():
    changes: list[list[dict]] = []
    recorder = ToolCallRecorder(on_change=changes.append)
    model_starts(recorder, HumanMessage("q"), AIMessage("a"), HumanMessage("more"))
    assert recorder.calls == [] and changes == []


def test_a_call_whose_tool_raised_is_not_recorded_a_second_time():
    """on_tool_error carries no answer, so the id the start carried is what keeps the model's next call from doubling it."""
    recorder = ToolCallRecorder()
    ran = start(recorder, "get_provision", {"provision_id": "x"}, call_id="c1")
    recorder.on_tool_error(RuntimeError("not found"), run_id=ran)
    model_starts(
        recorder,
        HumanMessage("q"),
        asks(("get_provision", {"provision_id": "x"}, "c1")),
        ToolMessage(content="Error: not found", tool_call_id="c1", status="error"),
    )
    assert [(c["name"], c["error"]) for c in recorder.calls] == [("get_provision", "not found")]


def test_every_conversation_of_a_batch_is_read():
    recorder = ToolCallRecorder()
    one = [HumanMessage("q"), asks(("a", {}, "c1")), ToolMessage(content="no a", tool_call_id="c1", status="error")]
    two = [HumanMessage("q"), asks(("b", {}, "c2")), ToolMessage(content="no b", tool_call_id="c2", status="error")]
    recorder.on_chat_model_start({}, [one, two], run_id=uuid4())
    assert [c["name"] for c in recorder.calls] == ["a", "b"]


# --- threads: a sync tool's callbacks come from a worker thread ---------------------------------------------------------


def test_calls_recorded_from_many_threads_get_distinct_consecutive_indexes_and_are_written_in_order():
    import sys
    import threading

    written: list[int] = []
    recorder = ToolCallRecorder(on_change=lambda calls: written.append(len(calls)))
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # switch threads as often as Python lets, so that an unguarded race shows itself

    def work(thread: int) -> None:
        for number in range(150):
            run_id = start(recorder, f"t{thread}", {"n": number}, call_id=f"c{thread}-{number}")
            recorder.on_tool_end("ok", run_id=run_id)

    try:
        threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(60)
    finally:
        sys.setswitchinterval(interval)
    calls = recorder.calls
    assert [c["index"] for c in calls] == list(range(1200)) and all("result" in c for c in calls)
    assert written == sorted(written), "each write is a later snapshot than the one before it"
    assert written[-1] == 1200


def test_write_calls_two_writers_never_share_a_temporary_file(tmp_path):
    """The file is replaced through a temporary file: two writers at once must not be writing the same one."""
    import threading

    folder = tmp_path / "out"
    errors: list[BaseException] = []

    def write(n: int) -> None:
        try:
            for i in range(60):
                write_calls(folder, [{"index": 0, "name": f"w{n}", "arguments": {"i": i}, "result": "x" * 2000}])
        except BaseException as error:
            errors.append(error)

    threads = [threading.Thread(target=write, args=(n,)) for n in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert errors == []
    [line] = (folder / "tool-calls.jsonl").read_text().splitlines()
    assert json.loads(line)["name"].startswith("w")
    assert [p.name for p in folder.iterdir()] == ["tool-calls.jsonl"]


# --- the arguments of a call are capped like its result ------------------------------------------------------------------------


def size(call: dict) -> int:
    return len(json.dumps(call, ensure_ascii=False).encode("utf-8"))


def test_arguments_within_the_cap_are_recorded_as_they_are():
    from legal_harness.artifacts import MAX_RESULT_BYTES, capped_arguments

    small = {"provision_id": "31/2099/QH99#d7.k1", "k": 3, "nested": {"a": [1, 2, 3]}}
    assert capped_arguments(small) == small
    edge = {"content": "x" * (MAX_RESULT_BYTES - 40)}
    assert capped_arguments(edge) == edge, "a call whose arguments fit is left whole"


def test_an_argument_over_its_share_is_cut_with_a_line_saying_so_and_the_others_are_left_whole():
    from legal_harness.artifacts import MAX_RESULT_BYTES, capped_arguments

    huge = {"file_path": "/notes.md", "content": "ạ" * 200_000, "mode": "w", "k": 3, "flags": ["a", "b"]}
    out = capped_arguments(huge)
    assert list(out) == ["file_path", "content", "mode", "k", "flags"]
    assert (out["file_path"], out["mode"], out["k"], out["flags"]) == ("/notes.md", "w", 3, ["a", "b"]), "left as they were, types too"
    body, _, marker = out["content"].partition("\n[truncated")
    assert marker and "200000" in marker and "argument" in marker, "the marker says how long the argument was"
    assert body.encode("utf-8").decode("utf-8") == body and len(body.encode("utf-8")) <= MAX_RESULT_BYTES // 5
    assert size(out) <= MAX_RESULT_BYTES + 1024, size(out)


def test_many_big_arguments_share_the_cap_and_a_big_structure_is_cut_as_its_json_text():
    from legal_harness.artifacts import MAX_RESULT_BYTES, capped_arguments

    out = capped_arguments({"a": "x" * 100_000, "b": "y" * 100_000, "rows": [{"n": i, "t": "z" * 50} for i in range(5000)], "id": "kept"})
    assert out["id"] == "kept"
    assert all("[truncated" in out[k] for k in ("a", "b", "rows"))
    assert out["rows"].startswith('[{"n": 0')
    assert size(out) <= MAX_RESULT_BYTES + 1024, size(out)


def test_a_call_with_no_arguments_and_one_with_values_that_are_not_json_are_recorded_without_trouble():
    from legal_harness.artifacts import capped_arguments

    assert capped_arguments({}) == {}
    odd = {"when": object}  # not JSON: recorded as the file writer records it, by str()
    assert capped_arguments(odd) == odd


def test_a_recorded_call_has_capped_arguments_on_every_path_that_records_one():
    from legal_harness.artifacts import MAX_RESULT_BYTES

    big = {"content": "x" * 300_000}
    recorder = ToolCallRecorder()
    start(recorder, "write_file", big, call_id="c1")
    recorder.refuse("write_file", big, "Tool 'write_file' is not available.", "c2")
    model_starts(
        recorder,
        HumanMessage("q"),
        asks(("write_file", big, "c3")),
        ToolMessage(content="Error: not a valid tool", tool_call_id="c3", status="error"),
    )
    first, second, third = recorder.calls
    for recorded in (first, second, third):
        assert recorded["name"] == "write_file" and "[truncated" in recorded["arguments"]["content"]
        assert size(recorded) < MAX_RESULT_BYTES + 2048, size(recorded)


def test_a_tool_start_that_carries_only_a_string_is_capped_too():
    from legal_harness.artifacts import MAX_RESULT_BYTES

    recorder = ToolCallRecorder()
    recorder.on_tool_start({"name": "raw"}, "z" * 300_000, run_id=uuid4(), inputs=None, name="raw")
    [recorded] = recorder.calls
    assert "[truncated" in recorded["arguments"]["input"] and size(recorded) < MAX_RESULT_BYTES + 2048
