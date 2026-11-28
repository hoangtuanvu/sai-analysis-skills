"""What a run leaves when it is stopped, and when what runs beside it fails: the artifacts do not depend on a clean end.

A Harbor agent timeout terminates the process, and a looping agent runs to it: the verifier must still find what was
done (tool-calls.jsonl, rewritten atomically each time a call ends), the run is bounded by a recursion limit, a SIGTERM
is a cancellation that writes the files, and a Relay failure after the answer cannot take the answer with it.
"""

from __future__ import annotations

import asyncio
import itertools
import os
import signal
import threading
import time

import nemo_relay
import pytest
from langgraph.errors import GraphRecursionError

import harness_run as hr
from agent_folders import write_agent
from fakes import ScriptedModel, call, reply, scripted
from legal_harness import HarnessError, make_graph
from legal_harness.graph import DEFAULT_RECURSION_LIMIT, run_config

pytestmark = pytest.mark.usefixtures("warm_imports")

ANSWER = "Theo khoản 1 Điều 7: 15 ngày làm việc."


def looping_model():
    """A model that calls a tool every time it is asked, for ever."""
    return ScriptedModel(messages=(reply("", call("search_law", query="cấp đổi")) for _ in itertools.count()))


def blocking_after(first_replies, seconds):
    """Replies as given, then a model call that takes `seconds` (a model that hangs: its thread cannot be cancelled)."""
    model = scripted(*first_replies)
    generate = model._generate

    def slow(*args, **kwargs):
        if model.replies_given >= len(first_replies):
            time.sleep(seconds)
        return generate(*args, **kwargs)

    object.__setattr__(model, "_generate", slow)
    return model


# --- on disk as it happens --------------------------------------------------------------------------------------------


def test_tool_calls_are_on_disk_as_soon_as_each_one_ends(tmp_path, artifacts):
    seen = []
    model = scripted(reply("", call("search_law", query="cấp đổi")), reply("", call("get_provision", provision_id="31/2099/QH99#d7.k1")), reply(ANSWER))
    generate = model._generate

    def watching(*args, **kwargs):
        path = artifacts / "tool-calls.jsonl"
        seen.append(path.read_text(encoding="utf-8").count("\n") if path.exists() else 0)
        return generate(*args, **kwargs)

    object.__setattr__(model, "_generate", watching)
    hr.run(write_agent(tmp_path), model)
    assert seen == [0, 1, 2], "before each model call, the calls that had ended were already in the file"
    assert not list(artifacts.glob("*.tmp")), "written atomically: no temp file is left"


def test_a_call_that_has_begun_is_in_the_file_marked_as_not_ended(tmp_path, artifacts):
    """The process may be killed in the middle of a call: the file says which."""
    seen = []
    model = scripted(reply("", call("get_document", doc_id="doc-luat-31-2099-qh99")), reply(ANSWER))

    async def go():
        async with make_graph(hr.config_for(), write_agent(tmp_path), model_factory=lambda name, **kw: model) as graph:
            recorder = graph.recorder
            start = recorder.on_tool_start

            def spying(serialized, input_str, *, run_id, inputs=None, **kwargs):
                start(serialized, input_str, run_id=run_id, inputs=inputs, **kwargs)
                seen.append((artifacts / "tool-calls.jsonl").read_text(encoding="utf-8"))

            recorder.on_tool_start = spying
            await graph.ainvoke({"messages": [{"role": "user", "content": "q"}]}, hr.config_for())

    asyncio.run(go())
    assert "get_document" in seen[0] and "no result: the run ended first" in seen[0]


# --- stopped ----------------------------------------------------------------------------------------------------------


def test_a_timeout_leaves_the_calls_that_ended_and_no_final_answer(tmp_path, artifacts):
    model = blocking_after([reply("", call("search_law", query="cấp đổi"))], seconds=1.5)

    async def go():
        async with make_graph(hr.config_for(), write_agent(tmp_path), model_factory=lambda name, **kw: model) as graph:
            await asyncio.wait_for(graph.ainvoke({"messages": [{"role": "user", "content": "q"}]}, hr.config_for()), 0.6)

    with pytest.raises(TimeoutError):
        asyncio.run(go())
    [only] = hr.read_calls(artifacts)
    assert only["name"] == "search_law" and "result" in only
    assert not (artifacts / "final-answer.txt").exists()


def test_a_sigterm_is_a_cancellation_that_writes_the_files(tmp_path, artifacts):
    model = blocking_after([reply("", call("search_law", query="cấp đổi"))], seconds=1.5)
    generate = model._generate

    def terminating(*args, **kwargs):
        if model.replies_given >= 1:
            installed = signal.getsignal(signal.SIGTERM) not in (signal.SIG_DFL, signal.SIG_IGN, None)
            if not installed:  # the harness did not take the signal: do not kill the test run with it
                raise AssertionError("SIGTERM is not handled by the harness")
            threading.Timer(0.1, os.kill, (os.getpid(), signal.SIGTERM)).start()
        return generate(*args, **kwargs)

    object.__setattr__(model, "_generate", terminating)

    async def go():
        async with make_graph(hr.config_for(), write_agent(tmp_path), model_factory=lambda name, **kw: model) as graph:
            await graph.ainvoke({"messages": [{"role": "user", "content": "q"}]}, hr.config_for())

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(go())
    assert hr.read_calls(artifacts)[0]["name"] == "search_law"
    assert signal.getsignal(signal.SIGTERM) in (signal.SIG_DFL, None), "the handler is taken off again"


# --- bounded ----------------------------------------------------------------------------------------------------------


def test_the_default_recursion_limit_is_documented_and_bounds_a_loop(tmp_path, artifacts):
    assert DEFAULT_RECURSION_LIMIT == 100
    with pytest.raises(GraphRecursionError):
        hr.run(write_agent(tmp_path), looping_model())
    calls = hr.read_calls(artifacts)
    assert 30 <= len(calls) <= DEFAULT_RECURSION_LIMIT, "it stopped on the limit, after the calls that fit"
    assert not (artifacts / "final-answer.txt").exists()


def looping_subagent_model(subagent_type="case-researcher", rounds=60):
    """The agent delegates once (`task`), and the subagent then calls a tool every time it is asked, for `rounds` asks."""
    delegate = reply("", call("task", description="Find the cấp đổi deadline.", subagent_type=subagent_type))
    return ScriptedModel(messages=iter([delegate, *(reply("", call("search_law", query="cấp đổi")) for _ in range(rounds))]))


SUBAGENT = {"name": "case-researcher", "description": "Finds provisions.", "system_prompt": "Search, then read."}


@pytest.mark.parametrize("subagent_type", ["case-researcher", "general-purpose"])
def test_a_looping_subagent_is_stopped_by_its_model_call_limit_and_the_run_ends_with_an_error(subagent_type, tmp_path, artifacts):
    """The recursion limit does not reach a subagent (it has its own graph, bound to 9,999 by LangChain): the model-call
    limit does. At recursion_limit 8 a subagent may call its model 4 times."""
    from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError

    model = looping_subagent_model(subagent_type)
    with pytest.raises(ModelCallLimitExceededError):
        hr.run(write_agent(tmp_path, agent={"recursion_limit": 8, "subagents": [SUBAGENT]}), model)
    assert model.replies_given == 1 + 4, "the agent asked once, the subagent four times, and a fifth was not allowed"
    task, *searches = hr.read_calls(artifacts)
    assert task["name"] == "task" and "error" in task
    assert [c["name"] for c in searches] == ["search_law"] * 4
    assert not (artifacts / "final-answer.txt").exists()


def test_the_default_limit_for_a_subagent_is_half_the_default_recursion_limit(tmp_path, artifacts):
    from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError

    model = looping_subagent_model(rounds=80)
    with pytest.raises(ModelCallLimitExceededError):
        hr.run(write_agent(tmp_path, agent={"subagents": [SUBAGENT]}), model)
    assert model.replies_given == 1 + 50


def test_agent_yaml_may_set_the_recursion_limit(tmp_path, artifacts):
    with pytest.raises(GraphRecursionError):
        hr.run(write_agent(tmp_path, agent={"recursion_limit": 8}), looping_model())
    assert len(hr.read_calls(artifacts)) <= 4


@pytest.mark.parametrize("bad", [0, 4, -1, "many", 1.5, True])
def test_a_recursion_limit_that_is_not_a_sensible_integer_is_an_error(bad, tmp_path):
    from legal_harness.agent_folder import AgentFolderError, load_agent_folder

    with pytest.raises(AgentFolderError, match="recursion_limit"):
        load_agent_folder(write_agent(tmp_path, agent={"recursion_limit": bad}))


def test_the_run_config_carries_the_limit():
    assert run_config({"configurable": {}}, [], 17)["recursion_limit"] == 17
    assert run_config({"configurable": {}}, [])["recursion_limit"] == DEFAULT_RECURSION_LIMIT


# --- Relay after the answer ---------------------------------------------------------------------------------------------


def test_a_relay_flush_that_fails_after_the_answer_leaves_the_answer_and_says_relay_failed(tmp_path, artifacts, monkeypatch):
    monkeypatch.setenv("LEGAL_RELAY", "1")

    async def broken(*args, **kwargs):
        raise RuntimeError("flush failed: https://collector/?token=SECRET-1")

    monkeypatch.setattr(nemo_relay.subscribers, "flush_async", broken)
    model = scripted(reply("", call("search_law", query="cấp đổi")), reply(ANSWER))
    with pytest.raises(HarnessError, match="Relay failed after the agent had answered") as raised:
        hr.run(write_agent(tmp_path), model)
    assert "RuntimeError" in str(raised.value) and "SECRET-1" not in str(raised.value)
    assert (artifacts / "final-answer.txt").read_text(encoding="utf-8") == ANSWER
    assert [c["name"] for c in hr.read_calls(artifacts)] == ["search_law"]


def test_a_failure_in_the_run_itself_is_still_the_runs_own_error(tmp_path, artifacts, monkeypatch):
    monkeypatch.setenv("LEGAL_RELAY", "1")
    with pytest.raises(RuntimeError, match="model down"):
        hr.run(write_agent(tmp_path), scripted(reply("", call("search_law", query="x")), reply(ANSWER), fail_after=1))
