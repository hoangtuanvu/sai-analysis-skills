"""The agent folder the loop edits: agent.yaml, tools.yaml, skills/ and middleware.py, read and checked.

A typo in a lever must stop the run with the file and the key named: a lever that silently does nothing would look,
to the loop, like a change that did not help.
"""

from __future__ import annotations

import pytest
import yaml

from agent_folders import write_agent
from legal_harness.agent_folder import AgentFolderError, load_agent_folder

SUBAGENT = {
    "name": "case-researcher",
    "description": "Finds the provisions that answer a question.",
    "system_prompt": "Search, then read each provision you cite.",
}


def test_a_folder_with_only_agent_yaml_loads(tmp_path):
    folder = load_agent_folder(write_agent(tmp_path))
    assert folder.name == "legal-assistant"
    assert folder.system_prompt.startswith("You answer legal questions")
    assert folder.model is None
    assert folder.subagents == []
    assert (folder.enabled, folder.blocked, folder.overrides) == (None, [], {})
    assert folder.skills_dir is None and folder.middleware_path is None


def test_the_subagents_the_tools_file_the_skills_and_the_middleware_are_read(tmp_path):
    path = write_agent(
        tmp_path,
        agent={"model": "openai:some-model", "subagents": [SUBAGENT, {**SUBAGENT, "name": "b", "tools": ["search_law"], "model": "openai:other", "skills": False}]},
        tools={
            "enabled": ["search_law", "get_provision", "task"],
            "blocked": ["get_document"],
            "tools": {"get_provision": {"description": "Read one provision.", "parameters": {"provision_id": "The id."}}},
        },
        skills={"legal-research": "How to research."},
        middleware="MIDDLEWARE = []\n",
    )
    folder = load_agent_folder(path)
    assert folder.model == "openai:some-model"
    first, second = folder.subagents
    assert (first.name, first.description, first.tools, first.model, first.skills) == (
        "case-researcher", SUBAGENT["description"], None, None, True,
    )
    assert (second.tools, second.model, second.skills) == (["search_law"], "openai:other", False)
    assert folder.enabled == ["search_law", "get_provision", "task"]
    assert folder.blocked == ["get_document"]
    override = folder.overrides["get_provision"]
    assert (override.description, override.parameters) == ("Read one provision.", {"provision_id": "The id."})
    assert folder.skills_dir == path / "skills"
    assert folder.middleware_path == path / "middleware.py"


def test_an_empty_skills_folder_is_no_skills(tmp_path):
    path = write_agent(tmp_path)
    (path / "skills").mkdir()
    (path / "skills" / ".gitkeep").write_text("")
    assert load_agent_folder(path).skills_dir is None


def test_agent_yaml_must_exist(tmp_path):
    (tmp_path / "agent").mkdir()
    with pytest.raises(AgentFolderError, match="agent.yaml"):
        load_agent_folder(tmp_path / "agent")


def test_a_folder_that_does_not_exist_is_refused(tmp_path):
    with pytest.raises(AgentFolderError, match="not a folder"):
        load_agent_folder(tmp_path / "nowhere")


@pytest.mark.parametrize(
    ("agent", "tools", "message"),
    [
        ({"sytem_prompt": "typo"}, None, "agent.yaml.*sytem_prompt"),
        ({"subagents": [{**SUBAGENT, "descripton": "typo"}]}, None, "agent.yaml.*descripton"),
        ({}, {"blocked": ["x"], "unknown": 1}, "tools.yaml.*unknown"),
        ({}, {"tools": {"search_law": {"descripton": "typo"}}}, "tools.yaml.*descripton"),
    ],
)
def test_an_unknown_key_is_refused_with_the_file_and_the_key(tmp_path, agent, tools, message):
    with pytest.raises(AgentFolderError, match=message):
        load_agent_folder(write_agent(tmp_path, agent=agent, tools=tools))


@pytest.mark.parametrize(
    ("agent", "message"),
    [
        ({"name": ""}, "name"),
        ({"system_prompt": ""}, "system_prompt"),
        ({"system_prompt": 5}, "system_prompt"),
        ({"model": 3}, "model"),
        ({"subagents": "case-researcher"}, "subagents"),
        ({"subagents": [{"name": "a", "system_prompt": "x"}]}, "description"),
        ({"subagents": [{"name": "a", "description": "d"}]}, "system_prompt"),
        ({"subagents": [{**SUBAGENT, "tools": "search_law"}]}, "tools"),
        ({"subagents": [SUBAGENT, SUBAGENT]}, "twice|duplicate"),
    ],
)
def test_a_wrong_value_is_refused(tmp_path, agent, message):
    with pytest.raises(AgentFolderError, match=message):
        load_agent_folder(write_agent(tmp_path, agent=agent))


def test_name_and_system_prompt_are_required(tmp_path):
    path = tmp_path / "agent"
    path.mkdir()
    (path / "agent.yaml").write_text("model: openai:x\n")
    with pytest.raises(AgentFolderError, match="name"):
        load_agent_folder(path)


@pytest.mark.parametrize(
    ("tools", "message"),
    [
        ({"enabled": "search_law"}, "enabled"),
        ({"blocked": [1]}, "blocked"),
        ({"tools": ["search_law"]}, "tools"),
        ({"tools": {"search_law": {"description": 5}}}, "description"),
        ({"tools": {"search_law": {"parameters": {"query": 5}}}}, "parameters"),
        ({"tools": {"search_law": {}}}, "description or parameters"),
        ({"enabled": ["search_law"], "blocked": ["search_law"]}, "both enabled and blocked"),
    ],
)
def test_tools_yaml_is_checked(tmp_path, tools, message):
    with pytest.raises(AgentFolderError, match=message):
        load_agent_folder(write_agent(tmp_path, tools=tools))


def test_a_file_that_is_not_a_mapping_or_not_yaml_names_the_file(tmp_path):
    path = write_agent(tmp_path)
    (path / "agent.yaml").write_text("- just\n- a list\n")
    with pytest.raises(AgentFolderError, match="agent.yaml.*mapping"):
        load_agent_folder(path)
    (path / "agent.yaml").write_text("name: [unclosed\n")
    with pytest.raises(AgentFolderError, match="agent.yaml"):
        load_agent_folder(path)


def test_a_yaml_error_names_the_file_and_the_line_and_never_the_text_on_it(tmp_path):
    """PyYAML's message quotes the line it could not read: in agent.yaml that is a line of the system prompt, where a team may
    keep what it must not publish."""
    import traceback

    path = write_agent(tmp_path)
    (path / "agent.yaml").write_text("name: x\nsystem_prompt: 'sk-" "live-0123456789abcdef\n  : [unclosed\n", encoding="utf-8")
    with pytest.raises(AgentFolderError) as refused:
        load_agent_folder(path)
    message = str(refused.value)
    assert "agent.yaml" in message and "not valid YAML" in message and "YAMLError" not in message and "line " in message
    assert "sk-live" not in message
    assert refused.value.__cause__ is None
    assert "sk-live" not in "".join(traceback.format_exception(refused.value))


def test_an_empty_tools_yaml_is_no_overrides(tmp_path):
    path = write_agent(tmp_path)
    (path / "tools.yaml").write_text("# nothing yet\n")
    folder = load_agent_folder(path)
    assert (folder.enabled, folder.blocked, folder.overrides) == (None, [], {})


def test_the_yaml_is_read_with_its_unicode(tmp_path):
    path = write_agent(tmp_path, agent={"system_prompt": "Trả lời ngắn gọn, dẫn điều luật."})
    assert load_agent_folder(path).system_prompt == "Trả lời ngắn gọn, dẫn điều luật."
    assert yaml.safe_load((path / "agent.yaml").read_text(encoding="utf-8"))["name"] == "legal-assistant"


# --- a lever that does nothing is an error: skills and an empty allowlist --------------------------------------------------


def skill_folder(tmp_path, name="legal-research", *, skill_md: str | None, directory: str | None = None):
    path = write_agent(tmp_path)
    skill = path / "skills" / (directory or name)
    skill.mkdir(parents=True)
    if skill_md is not None:
        (skill / "SKILL.md").write_text(skill_md, encoding="utf-8")
    return path


GOOD = "---\nname: legal-research\ndescription: Read before you cite.\n---\n# Legal research\n"


def test_a_skill_folder_with_no_skill_md_is_an_error_not_a_skill_dropped_in_silence(tmp_path):
    with pytest.raises(AgentFolderError, match=r"skills/legal-research.*no SKILL.md"):
        load_agent_folder(skill_folder(tmp_path, skill_md=None))


def test_a_skill_whose_name_is_not_its_folders_is_an_error(tmp_path):
    path = skill_folder(tmp_path, skill_md=GOOD.replace("name: legal-research", "name: research"), directory="legal-research")
    with pytest.raises(AgentFolderError, match=r"skills/legal-research.*name.*'research'"):
        load_agent_folder(path)


def test_a_skill_with_no_description_is_an_error(tmp_path):
    for front in ("---\nname: legal-research\n---\nbody\n", "---\nname: legal-research\ndescription: ''\n---\nbody\n"):
        with pytest.raises(AgentFolderError, match=r"skills/legal-research.*description"):
            load_agent_folder(skill_folder(tmp_path / str(hash(front)), skill_md=front))


def test_a_skill_with_no_frontmatter_or_unreadable_frontmatter_is_an_error(tmp_path):
    for bad in ("# Just markdown\n", "---\nname: [unclosed\n---\nbody\n", "---\n- a list\n---\nbody\n"):
        with pytest.raises(AgentFolderError, match=r"skills/legal-research.*(frontmatter|YAML)"):
            load_agent_folder(skill_folder(tmp_path / str(abs(hash(bad))), skill_md=bad))


def test_a_skill_name_must_be_a_slug_of_at_most_64_characters(tmp_path):
    for name in ("Legal_Research", "a" * 65, "-lead", "trail-"):
        front = f"---\nname: {name}\ndescription: d\n---\n"
        with pytest.raises(AgentFolderError, match="name"):
            load_agent_folder(skill_folder(tmp_path / f"s{len(name)}{abs(hash(name))}", name=name, skill_md=front, directory=name))


def test_a_valid_skill_and_a_hidden_file_beside_it_are_fine(tmp_path):
    path = skill_folder(tmp_path, skill_md=GOOD)
    (path / "skills" / ".gitkeep").write_text("")
    (path / "skills" / "README.md").write_text("not a skill")
    assert load_agent_folder(path).skills_dir == path / "skills"


def test_an_empty_enabled_list_is_an_error_it_would_offer_the_model_nothing(tmp_path):
    with pytest.raises(AgentFolderError, match="enabled is empty"):
        load_agent_folder(write_agent(tmp_path, tools={"enabled": []}))
