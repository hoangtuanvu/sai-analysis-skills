"""The harness end to end, offline: a scripted tool-calling model, the real world server on stdio, the two artifacts.

The model is a script (no key, no network); everything else is real: the agent folder, the MCP server started the way
mcp.toml starts it, Deep Agents, the tools, the callbacks that record each call.
"""

from __future__ import annotations

import pytest

import harness_run as hr
import http_mcp
from agent_folders import write_agent
from fakes import call, reply, scripted
from legal_harness import HarnessError, make_graph
from legal_harness import tools as harness_tools
from legal_harness.graph import run_config
from legal_harness.tools import BUILTIN_TOOLS

ANSWER = "Theo khoản 1 Điều 7 Luật 31/2099/QH99, không quá 15 ngày làm việc."
RESEARCHER = {
    "name": "case-researcher",
    "description": "Finds the provisions that answer a legal question.",
    "system_prompt": "Search, then read each provision you cite, and report the ids.",
}


def test_a_run_leaves_the_final_answer_and_every_tool_call(tmp_path, artifacts):
    model = scripted(
        reply("", call("search_law", query="thời hạn cấp đổi sổ đỏ", k=3)),
        reply("", call("get_provision", provision_id="31/2099/QH99#d7.k1")),
        reply("", call("check_validity", ref="31/2099/QH99", as_of="2099-06-01")),
        reply(ANSWER),
    )
    result = hr.run(write_agent(tmp_path), model)

    assert result["messages"][-1].content == ANSWER, "the graph's result is what Harbor's runner expects"
    assert (artifacts / "final-answer.txt").read_text(encoding="utf-8") == ANSWER
    calls = hr.read_calls(artifacts)
    assert [(c["index"], c["name"]) for c in calls] == [(0, "search_law"), (1, "get_provision"), (2, "check_validity")]
    assert calls[0]["arguments"] == {"query": "thời hạn cấp đổi sổ đỏ", "k": 3}
    assert calls[1]["arguments"] == {"provision_id": "31/2099/QH99#d7.k1"}
    assert "15 ngày làm việc" in calls[1]["result"], "the result is the world's text, in Vietnamese"
    assert '"status":"in_force"' in calls[2]["result"]
    assert all(set(c) == {"index", "name", "arguments", "result"} for c in calls)


def test_a_call_the_world_refuses_is_recorded_as_an_error(tmp_path, artifacts):
    model = scripted(
        reply("", call("get_provision", provision_id="Điều 7 Luật 31/2099/QH99")),
        reply("", call("check_validity", ref="31/2099/QH99", as_of="01/06/2099")),
        reply("Tôi không đọc được điều luật."),
    )
    hr.run(write_agent(tmp_path), model)
    first, second = hr.read_calls(artifacts)
    assert first == {"index": 0, "name": "get_provision", "arguments": {"provision_id": "Điều 7 Luật 31/2099/QH99"}, "error": "not found"}
    assert second["error"] == "invalid as_of" and "result" not in second


def test_calls_a_subagent_makes_are_recorded_after_the_task_call_that_started_it(tmp_path, artifacts):
    model = scripted(
        reply("", call("task", description="Find the cấp đổi deadline.", subagent_type="case-researcher")),
        reply("", call("get_provision", provision_id="31/2099/QH99#d7.k1")),
        reply("31/2099/QH99#d7.k1: 15 ngày làm việc."),
        reply(ANSWER),
    )
    hr.run(write_agent(tmp_path, agent={"subagents": [RESEARCHER]}), model)
    calls = hr.read_calls(artifacts)
    assert [c["name"] for c in calls] == ["task", "get_provision"]
    assert calls[0]["arguments"]["subagent_type"] == "case-researcher"
    assert calls[0]["result"] == "31/2099/QH99#d7.k1: 15 ngày làm việc."
    assert "15 ngày làm việc" in calls[1]["result"]
    assert (artifacts / "final-answer.txt").read_text(encoding="utf-8") == ANSWER


def test_the_general_purpose_subagent_the_harness_declares_runs_too(tmp_path, artifacts):
    model = scripted(
        reply("", call("task", description="Check validity.", subagent_type="general-purpose")),
        reply("", call("check_validity", ref="05/2090/QH90", as_of="2099-06-01")),
        reply("It is repealed."),
        reply("Luật 05/2090/QH90 đã hết hiệu lực."),
    )
    hr.run(write_agent(tmp_path), model)
    assert [c["name"] for c in hr.read_calls(artifacts)] == ["task", "check_validity"]


def test_tools_yaml_overrides_reach_the_tools_the_model_is_offered(tmp_path, artifacts):
    path = write_agent(
        tmp_path,
        tools={
            "tools": {
                "get_provision": {
                    "description": "Read one provision by id: <act>#d<article>.k<clause>[.<point>].",
                    "parameters": {"provision_id": "For example 31/2099/QH99#d7.k1."},
                },
                "check_validity": {"parameters": {"as_of": "A day: YYYY-MM-DD."}},
            }
        },
    )
    model = scripted(reply(ANSWER))
    hr.run(path, model)
    provision = model.offered_schema("get_provision")
    assert provision["description"].startswith("Read one provision by id")
    assert provision["parameters"]["properties"]["provision_id"]["description"] == "For example 31/2099/QH99#d7.k1."
    validity = model.offered_schema("check_validity")
    assert validity["description"] == "Check whether a law is in force.", "an untouched description stays"
    assert validity["parameters"]["properties"]["as_of"]["description"] == "A day: YYYY-MM-DD."
    assert model.offered_schema("search_law")["description"] == "Search the law."


def test_blocked_tools_are_not_offered_to_the_agent_or_to_its_subagents(tmp_path, artifacts):
    path = write_agent(
        tmp_path,
        agent={"subagents": [RESEARCHER]},
        tools={"blocked": ["get_document", "write_file", "edit_file"]},
    )
    model = scripted(
        reply("", call("task", description="d", subagent_type="case-researcher")),
        reply("sub"),
        reply(ANSWER),
    )
    hr.run(path, model)
    assert len(model.offered) == 3, "the agent, its subagent, the agent again"
    assert {"search_law", "get_provision", "check_validity", "read_file", "task"} <= set(model.offered_names(0))
    for index in range(3):
        names = model.offered_names(index)
        assert "get_document" not in names and "write_file" not in names and "edit_file" not in names, names


def test_a_tool_outside_enabled_is_not_offered_either(tmp_path, artifacts):
    path = write_agent(tmp_path, tools={"enabled": ["search_law", "get_provision"]})
    model = scripted(reply(ANSWER))
    hr.run(path, model)
    assert sorted(model.offered_names(0)) == ["get_provision", "search_law"]


def test_a_blocked_tool_the_model_calls_anyway_is_refused_not_run(tmp_path, artifacts):
    path = write_agent(tmp_path, tools={"blocked": ["get_document"]})
    model = scripted(
        reply("", call("get_document", doc_id="doc-luat-31-2099-qh99")),
        reply("I will use get_provision instead."),
    )
    hr.run(path, model)
    [only] = hr.read_calls(artifacts)
    assert only["name"] == "get_document" and only["arguments"] == {"doc_id": "doc-luat-31-2099-qh99"}
    assert "not available" in only["error"] and "get_provision" in only["error"], "it says what is available"
    assert "result" not in only
    told = only["error"].split("Available tools: ")[1].rstrip(".").split(", ")
    assert told == sorted(model.offered_names(0)), "exactly the tools the model was offered, no built-in it never had"
    assert "execute" not in told and "write_todos" not in told


def test_a_skill_in_the_folder_is_in_the_system_prompt_and_cannot_be_written_to(tmp_path, artifacts):
    path = write_agent(tmp_path, skills={"legal-research": "Read the provision before you cite it."})
    model = scripted(
        reply("", call("read_file", file_path="/skills/agent/legal-research/SKILL.md", limit=100),
              call("write_file", file_path="/skills/agent/legal-research/SKILL.md", content="changed")),
        reply(ANSWER),
    )
    hr.run(path, model)
    prompt = model.system_prompt(0)
    assert "legal-research" in prompt and "Read the provision before you cite it." in prompt
    read, write = hr.read_calls(artifacts)
    assert "Read the provision before you cite it." in read["result"]
    assert "error" in write or "denied" in write.get("result", ""), write
    assert "changed" not in (path / "skills" / "legal-research" / "SKILL.md").read_text(encoding="utf-8")


def test_the_tasks_skills_dir_is_a_second_source_and_the_agent_folders_skill_wins_a_clash(tmp_path, artifacts):
    """Harbor hands the graph `skills_dir` when the task has skills: they join the agent's, which come last and win."""
    task_skills = write_agent(tmp_path / "task", skills={"legal-research": "FROM THE TASK", "task-only": "ONLY IN THE TASK"})
    path = write_agent(tmp_path, skills={"legal-research": "FROM THE AGENT FOLDER"})
    model = scripted(reply(ANSWER))
    config = hr.config_for(skills_dir=str(task_skills / "skills"))
    hr.run(path, model, config=config)
    prompt = model.system_prompt(0)
    assert "ONLY IN THE TASK" in prompt and "FROM THE AGENT FOLDER" in prompt
    assert "FROM THE TASK" not in prompt, "the agent folder's skill of the same name wins"


def test_a_tasks_skills_dir_that_is_not_there_is_an_error_not_no_skills(tmp_path, artifacts):
    with pytest.raises(HarnessError, match="skills_dir.*not a folder"):
        hr.run(write_agent(tmp_path), scripted(reply(ANSWER)), config=hr.config_for(skills_dir="/nonexistent/skills"))


def test_a_tasks_skills_dir_is_checked_like_the_agent_folders(tmp_path, artifacts):
    broken = tmp_path / "task-skills"
    (broken / "half-a-skill").mkdir(parents=True)
    with pytest.raises(HarnessError, match=r"skills_dir.*half-a-skill.*no SKILL.md"):
        hr.run(write_agent(tmp_path), scripted(reply(ANSWER)), config=hr.config_for(skills_dir=str(broken)))


def test_an_empty_task_skills_dir_is_fine(tmp_path, artifacts):
    (tmp_path / "none").mkdir()
    model = scripted(reply(ANSWER))
    hr.run(write_agent(tmp_path), model, config=hr.config_for(skills_dir=str(tmp_path / "none")))
    assert "Skills System" not in model.system_prompt(0)


@pytest.mark.parametrize("servers", [(), None])
def test_no_mcp_servers_is_an_error_the_agent_would_have_no_law_tools_and_say_nothing(servers, tmp_path, artifacts):
    config = hr.config_for(servers=servers or ())
    if servers is None:
        del config["configurable"]["mcp_servers"]
    with pytest.raises(HarnessError, match=r"no MCP servers.*--mcp"):
        hr.run(write_agent(tmp_path), scripted(reply(ANSWER)), config=config)


def test_the_skill_is_given_to_the_subagents_the_agent_declares(tmp_path, artifacts):
    path = write_agent(tmp_path, agent={"subagents": [RESEARCHER]}, skills={"legal-research": "Read before you cite."})
    model = scripted(
        reply("", call("task", description="d", subagent_type="case-researcher")),
        reply("sub"),
        reply(ANSWER),
    )
    hr.run(path, model)
    prompts = [model.system_prompt(i) for i in range(len(model.seen))]
    assert len(prompts) == 3
    assert all("legal-research" in p for p in prompts), "the main agent and its subagent both see the skill"


def test_middleware_py_in_the_folder_is_part_of_the_agent(tmp_path, artifacts):
    path = write_agent(
        tmp_path,
        middleware=(
            "from pathlib import Path\n"
            "from langchain.agents.middleware import AgentMiddleware\n\n\n"
            "class Marker(AgentMiddleware):\n"
            "    def before_model(self, state, runtime):\n"
            "        (Path(__file__).parent / 'ran.txt').write_text('before_model ran')\n"
            "        return None\n\n\n"
            "MIDDLEWARE = [Marker()]\n"
        ),
    )
    hr.run(path, scripted(reply(ANSWER)))
    assert (path / "ran.txt").read_text() == "before_model ran"


def test_a_middleware_py_that_exports_no_list_is_refused(tmp_path, artifacts):
    path = write_agent(tmp_path, middleware="MIDDLEWARE = 'not a list'\n")
    with pytest.raises(HarnessError, match="MIDDLEWARE"):
        hr.run(path, scripted(reply(ANSWER)))


def test_the_model_comes_from_the_runs_config_and_agent_yaml_is_only_the_default(tmp_path, artifacts):
    seen = []

    def factory(name, **kwargs):
        seen.append((name, kwargs))
        return scripted(reply(ANSWER))

    path = write_agent(tmp_path, agent={"model": "openai:from-agent-yaml"})
    hr.run(path, None, factory=factory)
    assert seen == [("openai:fake-model", {"base_url": "http://model.invalid/v1"})]

    seen.clear()
    config = hr.config_for()
    del config["configurable"]["model"]
    hr.run(path, None, factory=factory, config=config)
    assert seen[0][0] == "openai:from-agent-yaml"


def test_a_subagent_may_name_its_own_model(tmp_path, artifacts):
    seen = []

    def factory(name, **kwargs):
        seen.append(name)
        if name == "openai:fake-model":
            return scripted(reply("", call("task", description="d", subagent_type="case-researcher")), reply(ANSWER))
        return scripted(reply("sub"))

    path = write_agent(tmp_path, agent={"subagents": [{**RESEARCHER, "model": "openai:cheaper"}]})
    hr.run(path, None, factory=factory)
    assert seen == ["openai:fake-model", "openai:cheaper"]
    assert (artifacts / "final-answer.txt").read_text(encoding="utf-8") == ANSWER


def test_no_model_anywhere_is_an_error(tmp_path, artifacts):
    config = hr.config_for()
    del config["configurable"]["model"]
    with pytest.raises(HarnessError, match="model"):
        hr.run(write_agent(tmp_path), scripted(reply(ANSWER)), config=config)


def test_a_server_that_cannot_start_stops_the_run_and_names_the_server(tmp_path, artifacts):
    broken = {**hr.WORLD, "name": "legal-world", "command": "/nonexistent/python"}
    with pytest.raises(HarnessError, match="legal-world"):
        hr.run(write_agent(tmp_path), scripted(reply(ANSWER)), config=hr.config_for(servers=(broken,)))


def test_a_run_whose_model_fails_still_leaves_the_calls_it_made_and_no_final_answer(tmp_path, artifacts):
    model = scripted(
        reply("", call("search_law", query="cấp đổi")),
        reply(ANSWER),
        fail_after=1,
    )
    with pytest.raises(RuntimeError, match="model down"):
        hr.run(write_agent(tmp_path), model)
    [only] = hr.read_calls(artifacts)
    assert only["name"] == "search_law" and "result" in only
    assert not (artifacts / "final-answer.txt").exists()


def test_the_graph_exposes_the_tools_it_built(tmp_path, artifacts):
    import asyncio

    async def go():
        async with make_graph(hr.config_for(), write_agent(tmp_path, tools={"blocked": ["get_document"]}),
                              model_factory=lambda name, **kw: scripted(reply(ANSWER))) as graph:
            return sorted(graph.tool_names)

    assert asyncio.run(go()) == ["check_validity", "get_provision", "search_law"]


def test_the_config_the_agent_runs_with_holds_no_model_endpoint_key_or_server_command():
    config = hr.config_for()
    config["configurable"]["model_kwargs"]["api_key"] = "sk-never-in-a-trace"
    marker = object()
    runs_with = run_config(config, [marker])
    assert set(runs_with["configurable"]) == {"thread_id"}
    assert runs_with["callbacks"] == [marker]
    assert runs_with["metadata"] == config["metadata"]
    assert "sk-never-in-a-trace" not in repr(runs_with)
    assert "mcp_servers" in config["configurable"], "the run's own config is not edited"


def test_every_tool_deep_agents_offers_beside_the_worlds_is_one_tools_yaml_can_name(tmp_path, artifacts):
    """A drift guard: a Deep Agents release that adds a built-in tool must be added to BUILTIN_TOOLS, or `blocked` could not name it."""
    model = scripted(reply(ANSWER))
    hr.run(write_agent(tmp_path, agent={"subagents": [RESEARCHER]}), model)
    world = {"search_law", "get_provision", "get_document", "check_validity"}
    assert set(model.offered_names(0)) - world <= BUILTIN_TOOLS
    assert world <= set(model.offered_names(0))


def test_an_error_making_the_model_names_the_fields_and_never_prints_the_values_pydantic_reports(tmp_path, artifacts):
    """A pydantic ValidationError carries `input_value=…`: for a bad api_key-like value that is the secret itself."""
    import traceback

    from pydantic import BaseModel, ValidationError

    class Settings(BaseModel):
        timeout: int

    def factory(name, **kwargs):
        try:
            Settings(timeout="sk-" "live-0123456789abcdef")
        except ValidationError as error:
            raise error  # what a client library does with a value it cannot take

    with pytest.raises(HarnessError) as raised:
        hr.run(write_agent(tmp_path), None, factory=factory)
    message = str(raised.value)
    assert "openai:fake-model" in message and "ValidationError" in message and "timeout" in message
    assert "sk-" "live-0123456789abcdef" not in message
    assert raised.value.__cause__ is None
    assert "sk-" "live-0123456789abcdef" not in "".join(traceback.format_exception(raised.value))


def test_any_other_error_making_the_model_is_named_by_its_type_alone(tmp_path, artifacts):
    def factory(name, **kwargs):
        raise ValueError("bad value: sk-" "live-0123456789abcdef")

    with pytest.raises(HarnessError) as raised:
        hr.run(write_agent(tmp_path), None, factory=factory)
    assert "ValueError" in str(raised.value) and "sk-live" not in str(raised.value)


def test_a_server_that_fails_is_described_by_the_types_of_its_errors_not_by_what_they_print(tmp_path, artifacts):
    """An HTTP client's error can print the whole URL, with its userinfo or its token."""
    down = {"name": "tools", "transport": "streamable-http", "url": "http://127.0.0.1:9/mcp?token=SECRET-1", "command": None, "args": []}
    with pytest.raises(HarnessError) as refused:
        hr.run(write_agent(tmp_path), scripted(reply(ANSWER)), config=hr.config_for(servers=(down,)))
    message = str(refused.value)
    assert "tools" in message and "SECRET-1" not in message and "127.0.0.1:9" not in message
    assert refused.value.__cause__ is None


# --- calls no tool ran ------------------------------------------------------------------------------------------------


def test_a_call_to_a_tool_the_agent_does_not_have_is_recorded_as_an_error_with_what_the_agent_was_told(tmp_path, artifacts):
    model = scripted(
        reply("", call("search_statutes", query="cấp đổi")),
        reply("", call("search_law", query="cấp đổi")),
        reply(ANSWER),
    )
    hr.run(write_agent(tmp_path), model)
    first, second = hr.read_calls(artifacts)
    assert (first["index"], first["name"], first["arguments"]) == (0, "search_statutes", {"query": "cấp đổi"})
    assert "not a valid tool" in first["error"] and "search_law" in first["error"] and "result" not in first
    assert (second["index"], second["name"]) == (1, "search_law") and "result" in second


def test_a_call_no_tool_ran_comes_after_the_calls_of_its_reply_that_did_run_and_nothing_is_doubled(tmp_path, artifacts):
    model = scripted(
        reply("", call("search_statutes", query="x"), call("search_law", query="cấp đổi"), call("get_provision", provision_id="31/2099/QH99#d7.k1")),
        reply(ANSWER),
    )
    hr.run(write_agent(tmp_path), model)
    calls = hr.read_calls(artifacts)
    assert [(c["index"], c["name"]) for c in calls] == [(0, "search_law"), (1, "get_provision"), (2, "search_statutes")]
    assert "error" in calls[2] and "result" in calls[0] and "result" in calls[1]


def test_two_writes_to_one_path_in_one_reply_leave_the_second_as_an_error(tmp_path, artifacts):
    """Deep Agents rejects the later of two same-path file mutations in one reply before it runs: no tool callback."""
    model = scripted(
        reply("", call("write_file", file_path="/notes.md", content="a"), call("write_file", file_path="/notes.md", content="b")),
        reply(ANSWER),
    )
    hr.run(write_agent(tmp_path), model)
    first, second = hr.read_calls(artifacts)
    assert first["name"] == second["name"] == "write_file" and "result" in first
    assert second["arguments"]["content"] == "b" and "parallel file mutations" in second["error"]


def test_a_subagents_call_to_a_tool_it_does_not_have_is_recorded_too(tmp_path, artifacts):
    model = scripted(
        reply("", call("task", description="d", subagent_type="case-researcher")),
        reply("", call("search_statutes", query="x")),
        reply("sub"),
        reply(ANSWER),
    )
    hr.run(write_agent(tmp_path, agent={"subagents": [RESEARCHER]}), model)
    task, unrun = hr.read_calls(artifacts)
    assert task["name"] == "task" and (unrun["name"], unrun["index"]) == ("search_statutes", 1)
    assert "not a valid tool" in unrun["error"]


def test_a_run_that_fails_after_such_a_call_still_leaves_it(tmp_path, artifacts):
    model = scripted(reply("", call("search_statutes", query="x")), reply(ANSWER), fail_after=1)
    with pytest.raises(RuntimeError, match="model down"):
        hr.run(write_agent(tmp_path), model)
    [only] = hr.read_calls(artifacts)
    assert only["name"] == "search_statutes" and "error" in only


def test_every_call_of_a_run_that_used_the_world_the_subagents_and_the_built_ins_is_in_the_file_once(tmp_path, artifacts):
    """The guard against a doubled call: each id the model asked for is in the file exactly once."""
    model = scripted(
        reply("", call("search_law", query="cấp đổi"), call("read_file", file_path="/nothing.md", limit=5)),
        reply("", call("task", description="d", subagent_type="case-researcher")),
        reply("", call("get_provision", provision_id="31/2099/QH99#d7.k1")),
        reply("sub"),
        reply("", call("check_validity", ref="31/2099/QH99", as_of="2099-06-01"), call("no_such_tool")),
        reply(ANSWER),
    )
    hr.run(write_agent(tmp_path, agent={"subagents": [RESEARCHER]}), model)
    asked = [c["id"] for m in model.seen[-1] if m.type == "ai" for c in m.tool_calls]
    calls = hr.read_calls(artifacts)
    assert len(asked) == 5, asked
    assert [c["name"] for c in calls] == ["search_law", "read_file", "task", "get_provision", "check_validity", "no_such_tool"]
    assert [c["index"] for c in calls] == list(range(6))


def test_an_mcp_header_that_needs_a_variable_the_container_does_not_have_stops_the_run_and_names_the_variable(tmp_path, artifacts, monkeypatch):
    monkeypatch.delenv("LEGAL_TEST_TOKEN", raising=False)
    remote = {"name": "remote", "transport": "streamable-http", "url": "http://127.0.0.1:9/mcp", "command": None, "args": [],
              "headers": {"Authorization": "Bearer ${LEGAL_TEST_TOKEN}"}}
    model = scripted(reply(ANSWER))
    with pytest.raises(HarnessError, match="LEGAL_TEST_TOKEN") as refused:
        hr.run(write_agent(tmp_path), model, config=hr.config_for(servers=(remote,)))
    assert "Bearer" not in str(refused.value) and model.seen == [], "the run stopped before the model was asked anything"


def test_the_error_a_run_raises_keeps_its_own_cause_and_context(tmp_path, artifacts):
    """The MCP sessions' task group wraps the run's error in a group of one; the harness hands the error itself back."""
    model = scripted(reply(ANSWER))

    def failing(*args, **kwargs):
        try:
            raise KeyError("what the model's client was reading")
        except KeyError:
            try:
                raise ValueError("the root cause")  # noqa: B904 - the context is what is under test
            except ValueError as cause:
                raise RuntimeError("model down") from cause

    object.__setattr__(model, "_generate", failing)
    with pytest.raises(RuntimeError, match="model down") as raised:
        hr.run(write_agent(tmp_path), model)
    assert isinstance(raised.value.__cause__, ValueError) and str(raised.value.__cause__) == "the root cause"
    assert isinstance(raised.value.__context__, ValueError), "the context the error had is the context it keeps"
    assert not isinstance(raised.value.__context__, BaseExceptionGroup)


def test_a_tool_call_that_takes_too_long_is_an_error_the_agent_is_told_and_the_run_goes_on(tmp_path, artifacts, monkeypatch):
    import time

    monkeypatch.setattr(harness_tools, "MCP_CALL_TIMEOUT", 0.7)
    model = scripted(reply("", call("slow", seconds=4)), reply(ANSWER))
    with http_mcp.serve() as url:
        remote = {"name": "remote", "transport": "streamable-http", "url": url, "command": None, "args": []}
        begun = time.monotonic()
        hr.run(write_agent(tmp_path), model, config=hr.config_for(servers=(remote,)))
        waited = time.monotonic() - begun
    [only] = hr.read_calls(artifacts)
    assert only["name"] == "slow" and "Timed out" in only["error"] and "result" not in only
    assert waited < 15, waited
    assert (artifacts / "final-answer.txt").read_text(encoding="utf-8") == ANSWER
    told = next(m for m in model.seen[-1] if m.type == "tool")
    assert told.status == "error" and "Timed out" in str(told.content), "the agent was told, so it can try something else"
