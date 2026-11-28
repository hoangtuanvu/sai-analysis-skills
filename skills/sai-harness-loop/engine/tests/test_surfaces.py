"""Which lever a file, or a key of agent.yaml, belongs to: the default surfaces of a Deep Agents agent folder, and the
surfaces a run's rules.yaml sets in their place."""
from __future__ import annotations

import pytest
from sai_loop.rules import DEFAULT_SURFACES
from sai_loop.surfaces import IDENTITY_KEYS, Surfaces, glob_match

DEFAULT = Surfaces(DEFAULT_SURFACES)


@pytest.mark.parametrize("path,lever", [
    ("prompts/greeting.md", "prompt"), ("prompts/deep/er/x.md", "prompt"),
    ("tools.yaml", "tool"), ("tools/search.py", "tool"),
    ("routing.yaml", "routing"),
    ("skills/clause-quote/SKILL.md", "skill"), ("skills/a/b/c.txt", "skill"),
    ("middleware.py", "middleware"), ("middleware/trim.py", "middleware"),
    ("context.yaml", "context"),
])
def test_default_files_belong_to_their_lever(path, lever):
    assert DEFAULT.file_levers(path) == {lever}


@pytest.mark.parametrize("path", ["README.md", "notes.txt", "src/prompts/x.md", "deep/skills/x.md", "prompts", "skills",
                                  "toolsx.yaml", "agent.py", "pyproject.toml"])
def test_other_files_belong_to_no_lever(path):
    assert DEFAULT.file_levers(path) == set()


def test_agent_yaml_is_read_key_by_key():
    assert DEFAULT.keyed("agent.yaml") and not DEFAULT.keyed("tools.yaml") and not DEFAULT.keyed("skills/a.md")
    assert DEFAULT.file_levers("agent.yaml") == set()


@pytest.mark.parametrize("key,lever", [("system_prompt", "prompt"), ("subagents", "routing"), ("model", "model"),
                                       ("context", "context")])
def test_agent_yaml_keys_belong_to_their_lever(key, lever):
    assert DEFAULT.key_levers("agent.yaml", key) == {lever}


@pytest.mark.parametrize("key", ["temperature", "recursion_limit", "anything_else"])
def test_an_agent_yaml_key_no_lever_names_is_unclassified_not_context(key):
    assert DEFAULT.key_levers("agent.yaml", key) == set()


def test_the_name_of_an_agent_is_a_label_and_belongs_to_every_candidate():
    assert {"agent.yaml": frozenset({"name"})} == IDENTITY_KEYS


def test_an_explicit_key_beats_the_wildcard():
    surfaces = Surfaces({"model": ["agent.yaml#model"], "context": ["agent.yaml#*"]})
    assert surfaces.key_levers("agent.yaml", "model") == {"model"}
    assert surfaces.key_levers("agent.yaml", "other") == {"context"}


def test_a_key_no_lever_lists_belongs_to_none():
    surfaces = Surfaces({"prompt": ["agent.yaml#system_prompt"]})
    assert surfaces.key_levers("agent.yaml", "temperature") == set()


def test_a_run_sets_its_own_surfaces():
    surfaces = Surfaces({"prompt": ["src/prompts/**", "graph.yaml#instructions"], "tool": ["src/tools/*.py"]})
    assert surfaces.file_levers("src/prompts/a/b.md") == {"prompt"}
    assert surfaces.file_levers("src/tools/search.py") == {"tool"}
    assert surfaces.file_levers("src/tools/deep/search.py") == set()
    assert surfaces.file_levers("prompts/greeting.md") == set()
    assert surfaces.keyed("graph.yaml") and surfaces.key_levers("graph.yaml", "instructions") == {"prompt"}


def test_a_file_two_levers_list_belongs_to_both():
    surfaces = Surfaces({"prompt": ["shared/**"], "skill": ["shared/skills/**"]})
    assert surfaces.file_levers("shared/skills/a.md") == {"prompt", "skill"}


@pytest.mark.parametrize("pattern,path,expected", [
    ("a/*.py", "a/b.py", True), ("a/*.py", "a/b/c.py", False), ("a/**", "a/b/c.py", True), ("a/**", "a", False),
    ("**/x.md", "x.md", True), ("**/x.md", "a/b/x.md", True), ("a/?.md", "a/b.md", True), ("a/?.md", "a/bc.md", False),
    ("tools.yaml", "tools.yaml", True), ("tools.yaml", "sub/tools.yaml", False), ("a.b", "aXb", False),
])
def test_glob_match(pattern, path, expected):
    assert glob_match(pattern, path) is expected
