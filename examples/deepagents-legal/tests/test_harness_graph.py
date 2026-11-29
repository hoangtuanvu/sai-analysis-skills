"""The parts graph.py puts an agent together from, one by one: subagent specs, skill sources, middleware."""

from __future__ import annotations

import traceback

import pytest
from deepagents.middleware.subagents import DEFAULT_GENERAL_PURPOSE_DESCRIPTION, GENERAL_PURPOSE_SUBAGENT
from langchain.agents.middleware import AgentMiddleware, ModelCallLimitMiddleware

from agent_folders import write_agent
from legal_harness import HarnessError
from legal_harness.agent_folder import load_agent_folder
from legal_harness.graph import AGENT_SKILLS, TASK_SKILLS, load_middleware, skills_setup, subagent_specs
from legal_harness.tools import ToolSetError
from tool_fakes import mcp_like

SUB = {"name": "case-researcher", "description": "Finds provisions.", "system_prompt": "Search, then read."}


def specs_for(tmp_path, agent=None, *, tools=(), skills=("/skills/agent/",), middleware=(), made=None, limit=50):
    folder = load_agent_folder(write_agent(tmp_path, agent=agent))

    def make_model(name):
        if made is not None:
            made.append(name)
        return f"model:{name}"

    return subagent_specs(
        folder,
        tools=list(tools),
        skill_sources=list(skills),
        make_model=make_model,
        middleware=list(middleware),
        model_call_limit=limit,
    )


def test_the_harness_declares_the_general_purpose_subagent_itself_first_and_with_the_agents_skills(tmp_path):
    specs = specs_for(tmp_path)
    assert [s["name"] for s in specs] == ["general-purpose"]
    [general] = specs
    assert general["description"] == DEFAULT_GENERAL_PURPOSE_DESCRIPTION
    assert general["system_prompt"] == GENERAL_PURPOSE_SUBAGENT["system_prompt"]
    assert general["skills"] == ["/skills/agent/"]
    assert specs_for(tmp_path, {"subagents": [SUB]})[0]["name"] == "general-purpose", "first, where Deep Agents puts its own"


def test_the_general_purpose_subagent_has_no_skills_when_the_agent_has_none(tmp_path):
    [general] = specs_for(tmp_path, skills=())
    assert "skills" not in general


def test_an_agent_that_declares_general_purpose_keeps_its_own(tmp_path):
    own = {"name": "general-purpose", "description": "mine", "system_prompt": "my prompt"}
    [spec] = specs_for(tmp_path, {"subagents": [own]})
    assert (spec["description"], spec["system_prompt"]) == ("mine", "my prompt")


def test_a_declared_subagent_gets_its_tools_model_skills_and_middleware(tmp_path):
    search, provision = mcp_like("search_law", "s", "query"), mcp_like("get_provision", "g", "provision_id")
    gate = object()
    made = []
    declared = {**SUB, "tools": ["get_provision"], "model": "openai:cheaper"}
    specs = specs_for(tmp_path, {"subagents": [declared]}, tools=[search, provision], middleware=[gate], made=made)
    spec = next(s for s in specs if s["name"] == "case-researcher")
    assert spec["tools"] == [provision]
    assert spec["model"] == "model:openai:cheaper" and made == ["openai:cheaper"]
    assert spec["skills"] == ["/skills/agent/"]
    assert spec["middleware"][0] is gate, "the gate first"
    assert [type(m) for m in spec["middleware"][1:]] == [ModelCallLimitMiddleware]


def test_a_declared_subagent_that_names_no_tools_inherits_the_agents_and_its_model(tmp_path):
    spec = next(s for s in specs_for(tmp_path, {"subagents": [SUB]}) if s["name"] == "case-researcher")
    assert "tools" not in spec and "model" not in spec


@pytest.mark.parametrize("name", ["general-purpose", "case-researcher"])
def test_every_subagent_has_a_model_call_limit_that_ends_the_run_with_an_error(tmp_path, name):
    """LangChain binds 9,999 steps to each agent graph and Deep Agents lets that win over the run's recursion_limit, so a
    looping subagent would run to the trial's timeout: its model calls are bounded by a middleware instead."""
    specs = specs_for(tmp_path, {"subagents": [SUB]}, limit=7)
    spec = next(s for s in specs if s["name"] == name)
    [limit] = [m for m in spec["middleware"] if isinstance(m, ModelCallLimitMiddleware)]
    assert (limit.run_limit, limit.thread_limit, limit.exit_behavior) == (7, None, "error")


def test_the_limit_is_the_model_calls_that_fit_in_the_recursion_limit_a_call_and_its_tool_round_being_two_steps():
    from legal_harness.graph import DEFAULT_RECURSION_LIMIT, model_call_limit

    assert [model_call_limit(n) for n in (5, 8, 9, 100, 1000)] == [3, 4, 5, 50, 500]
    assert model_call_limit(DEFAULT_RECURSION_LIMIT) == 50


def test_a_subagent_may_opt_out_of_the_skills(tmp_path):
    spec = next(s for s in specs_for(tmp_path, {"subagents": [{**SUB, "skills": False}]}) if s["name"] == "case-researcher")
    assert "skills" not in spec


def test_a_subagent_naming_a_tool_the_agent_was_not_given_is_refused(tmp_path):
    with pytest.raises(ToolSetError, match="get_document"):
        specs_for(tmp_path, {"subagents": [{**SUB, "tools": ["get_document"]}]}, tools=[mcp_like("search_law", "s", "query")])


# --- skill sources --------------------------------------------------------------------------------------------------


def test_the_agent_folders_skills_are_a_read_only_source(tmp_path):
    folder = load_agent_folder(write_agent(tmp_path, skills={"legal-research": "How."}))
    sources, backend, permissions = skills_setup(folder, {})
    assert sources == [AGENT_SKILLS]
    assert [(p.operations, p.paths, p.mode) for p in permissions] == [(["write"], ["/skills/**"], "deny")]


def test_no_skills_anywhere_is_no_source_and_no_permission(tmp_path):
    sources, backend, permissions = skills_setup(load_agent_folder(write_agent(tmp_path)), {})
    assert (sources, permissions) == ([], [])


def test_the_tasks_skills_come_first_so_that_the_agents_win(tmp_path):
    folder = load_agent_folder(write_agent(tmp_path, skills={"a": "A"}))
    task = write_agent(tmp_path / "task", skills={"b": "B"}) / "skills"
    sources, _, _ = skills_setup(folder, {"skills_dir": str(task)})
    assert sources == [TASK_SKILLS, AGENT_SKILLS]


# --- middleware.py ------------------------------------------------------------------------------------------------------


def test_middleware_py_is_loaded_and_must_export_a_list_of_middleware(tmp_path):
    good = load_agent_folder(write_agent(tmp_path, middleware="from langchain.agents.middleware import AgentMiddleware\nMIDDLEWARE = [AgentMiddleware()]\n"))
    [loaded] = load_middleware(good)
    assert isinstance(loaded, AgentMiddleware)
    assert load_middleware(load_agent_folder(write_agent(tmp_path / "none"))) == []


@pytest.mark.parametrize(
    "source",
    ["MIDDLEWARE = 'x'\n", "MIDDLEWARE = [object()]\n", "OTHER = []\n", "raise RuntimeError('boom')\n", "this is not python\n"],
)
def test_a_middleware_py_that_is_wrong_stops_the_run_with_its_name(tmp_path, source):
    folder = load_agent_folder(write_agent(tmp_path, middleware=source))
    with pytest.raises(HarnessError, match="middleware.py"):
        load_middleware(folder)


SECRET = "sk-" "live-0123456789abcdef"


@pytest.mark.parametrize(
    ("source", "kind", "line"),
    [
        (f"x = 1\nraise RuntimeError('boom {SECRET}')\n", "RuntimeError", 2),
        (f"key = {{'k': '{SECRET}'}}\nraise ValueError(key)\n", "ValueError", 2),
        (f"key = '{SECRET}'\nfoo = = 3\n", "SyntaxError", 2),
        (f"a = 1\nb = 2\nraise KeyError('{SECRET}')\n", "KeyError", 3),
    ],
)
def test_a_middleware_py_that_fails_to_load_is_named_by_its_error_type_and_line_and_never_by_its_text(tmp_path, source, kind, line):
    """A middleware.py is where a team keeps what it should not publish: its error may carry a key into the traceback."""
    folder = load_agent_folder(write_agent(tmp_path, middleware=source))
    with pytest.raises(HarnessError) as refused:
        load_middleware(folder)
    message = str(refused.value)
    assert "middleware.py" in message and kind in message and f"line {line}" in message
    assert SECRET not in message
    assert refused.value.__cause__ is None, "no cause: the error that was raised would print itself in the traceback"
    assert SECRET not in "".join(traceback.format_exception(refused.value))


def test_the_wrong_kind_of_export_is_still_a_plain_message(tmp_path):
    with pytest.raises(HarnessError, match="must export MIDDLEWARE"):
        load_middleware(load_agent_folder(write_agent(tmp_path, middleware="MIDDLEWARE = 'x'\n")))
