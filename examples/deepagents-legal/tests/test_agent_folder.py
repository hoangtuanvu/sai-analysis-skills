"""The shipped agent/ folder: the baseline the loop starts from, and the Harbor langgraph project it is copied as."""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import json
import re
import sys
import tomllib
import uuid
from pathlib import Path

import pytest
import yaml
from deepagents.middleware.subagents import DEFAULT_GENERAL_PURPOSE_DESCRIPTION

import harness_run as hr
import legal_agent_data as data
from legal_harness.agent_folder import load_agent_folder

AGENT = data.EXAMPLE / "agent"
LEVERS = {"agent.yaml", "tools.yaml", "skills", "middleware.py"}
PLUMBING = {"langgraph.json", "graph.py"}


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 5}


def test_the_folder_holds_the_levers_and_the_plumbing_and_nothing_else():
    names = {p.name for p in AGENT.iterdir() if p.name not in {"__pycache__"}}
    assert names == {"agent.yaml", "tools.yaml", "skills", "langgraph.json", "graph.py"}
    assert names <= (LEVERS | PLUMBING)


def test_langgraph_json_names_the_graph_as_harbors_runner_reads_it():
    assert json.loads((AGENT / "langgraph.json").read_text()) == {
        "dependencies": [],
        "graphs": {"agent": "./graph.py:make_graph"},
    }


def test_the_baseline_prompt_is_two_sentences():
    folder = load_agent_folder(AGENT)
    assert folder.name == "legal-assistant"
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", folder.system_prompt.strip()) if s]
    assert len(sentences) == 2, sentences


def test_the_baseline_has_a_research_subagent_whose_description_overlaps_general_purpose():
    folder = load_agent_folder(AGENT)
    [researcher] = folder.subagents
    shared = words(researcher.description) & words(DEFAULT_GENERAL_PURPOSE_DESCRIPTION)
    assert len(shared) >= 6, f"a routing flaw: the model cannot tell the two apart (shared: {sorted(shared)})"
    assert "general-purpose" not in {s.name for s in folder.subagents}


def test_the_baseline_has_no_tool_overrides_no_skills_and_no_middleware():
    folder = load_agent_folder(AGENT)
    assert (folder.enabled, folder.blocked, folder.overrides) == (None, [], {})
    assert folder.skills_dir is None and folder.middleware_path is None
    assert yaml.safe_load((AGENT / "tools.yaml").read_text()) in (None, {})


def test_graph_py_is_a_thin_shim_with_no_behaviour_of_its_own():
    """An import, and a make_graph(config) that returns legal_harness's make_graph for this folder: nothing else."""
    tree = ast.parse((AGENT / "graph.py").read_text())
    body = [node for node in tree.body if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))]
    assert [type(node).__name__ for node in body] == ["ImportFrom", "ImportFrom", "FunctionDef"]
    assert {node.module for node in body[:2]} == {"pathlib", "legal_harness"}
    function = body[2]
    assert function.name == "make_graph" and [a.arg for a in function.args.args] == ["config"]
    assert len(function.body) == 1 and isinstance(function.body[0], ast.Return)


def load_like_harbors_runner(project: Path):
    """Harbor's langgraph_runner._load_graph: put the project on sys.path, import graph.py by path, read the attribute."""
    sys.path.insert(0, str(project))
    try:
        path = project / "graph.py"
        name = f"_harbor_langgraph_graph_{uuid.uuid4().hex}"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module.make_graph
    finally:
        sys.path.remove(str(project))


def test_graph_py_loads_the_way_harbors_runner_loads_it_and_builds_the_agent(artifacts, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-key")  # the OpenAI client wants one to exist; nothing is sent
    factory = load_like_harbors_runner(AGENT)
    config = hr.config_for(model="openai:some-model")

    async def go():
        async with factory(config) as graph:
            assert hasattr(graph, "ainvoke")
            return sorted(graph.tool_names)

    assert asyncio.run(asyncio.wait_for(go(), 90)) == ["check_validity", "get_document", "get_provision", "search_law"]


def test_mcp_toml_is_the_task_environments_mcp_server_entry():
    config = tomllib.loads((data.EXAMPLE / "mcp.toml").read_text())
    [server] = config["environment"]["mcp_servers"]
    assert server["name"] == "legal-world"
    assert server["transport"] == "stdio"
    assert server["command"] == "/opt/harbor-langgraph-venv/bin/python"
    assert server["args"][:2] == ["-m", "legal_world"]
    assert "--corpus" in server["args"] and "/opt/legal-world/corpus" in server["args"]


@pytest.mark.parametrize("script", ["harbor_runner_check.py", "harbor_trial_check.py"])
def test_the_check_scripts_start_their_processes_with_a_short_environment_not_the_callers(script):
    source = (data.EXAMPLE / "tests" / script).read_text()
    assert "**os.environ" not in source and "env=os.environ" not in source
