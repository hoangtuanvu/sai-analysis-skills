"""The agent folder: the levers a harness-optimization loop edits, read and checked.

    agent.yaml    name, system_prompt, optional model, optional subagents (name, description, system_prompt,
                  optional tools, model, skills)
    tools.yaml    optional: `tools:` description and parameter overrides, `enabled:` an allowlist, `blocked:` a blocklist
    skills/       optional: one folder per skill, each with a SKILL.md
    middleware.py optional: exports MIDDLEWARE, a list of Deep Agents middleware

Only those four are levers. A key the harness does not read is an error, never ignored: a lever that silently does
nothing would look, to a loop, like a change that did not help.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from legal_harness.errors import HarnessError

AGENT_KEYS = {"name", "system_prompt", "model", "subagents", "recursion_limit"}
SUBAGENT_KEYS = {"name", "description", "system_prompt", "tools", "model", "skills"}
TOOLS_KEYS = {"enabled", "blocked", "tools"}
OVERRIDE_KEYS = {"description", "parameters"}


class AgentFolderError(HarnessError, ValueError):
    """The folder is not a valid agent: the message names the file and the key."""


@dataclass(frozen=True)
class ToolOverride:
    """What tools.yaml says of one tool: a new description, new descriptions of some parameters, or both."""

    description: str | None
    parameters: dict[str, str]


@dataclass(frozen=True)
class Subagent:
    name: str
    description: str
    system_prompt: str
    tools: list[str] | None = None  # None: the subagent has the agent's tools
    model: str | None = None  # None: the agent's model
    skills: bool = True  # whether it is given the agent's skills


@dataclass(frozen=True)
class AgentFolder:
    path: Path
    name: str
    system_prompt: str
    model: str | None
    subagents: list[Subagent]
    enabled: list[str] | None
    blocked: list[str]
    overrides: dict[str, ToolOverride] = field(default_factory=dict)
    skills_dir: Path | None = None
    middleware_path: Path | None = None
    recursion_limit: int | None = None  # None: the harness's default


SKILL_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
FRONTMATTER = re.compile(r"\A---[ \t]*\n(.*?)\n---[ \t]*(?:\n|\Z)", re.DOTALL)


def check_skills(root: Path, where: str) -> bool:
    """Whether a folder holds skills, after checking each one: Deep Agents drops a skill it cannot read with a log line
    nobody sees, and a skill that does nothing must be an error here. A skill is a folder with a SKILL.md whose
    frontmatter gives a `name` equal to the folder's (lower-case letters, digits and hyphens, at most 64) and a
    non-empty `description` (at most 1024 characters). Files and hidden folders beside the skills are not skills."""
    found = False
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        found = True
        label = f"{where}/{child.name}"
        skill = child / "SKILL.md"
        if not skill.is_file():
            raise AgentFolderError(f"{label}: no SKILL.md, so Deep Agents would drop this skill")
        match = FRONTMATTER.match(skill.read_text(encoding="utf-8"))
        if match is None:
            raise AgentFolderError(f"{label}/SKILL.md: starts with no YAML frontmatter (--- name, description ---)")
        try:
            front = yaml.safe_load(match.group(1))
        except yaml.YAMLError as error:
            raise AgentFolderError(f"{label}/SKILL.md: the frontmatter is not valid YAML ({type(error).__name__})") from None
        if not isinstance(front, dict):
            raise AgentFolderError(f"{label}/SKILL.md: the frontmatter is not a mapping")
        name, description = front.get("name"), front.get("description")
        if name != child.name:
            raise AgentFolderError(f"{label}/SKILL.md: name is {name!r}, and must be the folder's name {child.name!r}")
        if len(child.name) > 64 or not SKILL_NAME.fullmatch(child.name):
            raise AgentFolderError(f"{label}/SKILL.md: name must be lower-case letters, digits and hyphens, at most 64")
        if not isinstance(description, str) or not description.strip():
            raise AgentFolderError(f"{label}/SKILL.md: description is required, a non-empty string")
        if len(description) > 1024:
            raise AgentFolderError(f"{label}/SKILL.md: description is {len(description)} characters, at most 1024")
    return found


def _mapping(path: Path, what: str, empty_ok: bool) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        # The line it could not read, never the text of it: PyYAML's message quotes that line, and in agent.yaml it may be a
        # line of the system prompt.
        mark = getattr(error, "problem_mark", None)
        where = f" (line {mark.line + 1})" if mark is not None else ""
        raise AgentFolderError(f"{what}: not valid YAML{where}") from None
    if value is None and empty_ok:
        return {}
    if not isinstance(value, dict):
        raise AgentFolderError(f"{what}: expected a mapping at the top, got {type(value).__name__}")
    return value


def _unknown(where: str, data: dict[str, Any], allowed: set[str]) -> None:
    for key in data:
        if key not in allowed:
            raise AgentFolderError(f"{where}: unknown key {key!r} (allowed: {', '.join(sorted(allowed))})")


def _optional_text(where: str, data: dict[str, Any], key: str) -> str | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise AgentFolderError(f"{where}: {key} must be a non-empty string")
    return value


def _required_text(where: str, data: dict[str, Any], key: str) -> str:
    value = _optional_text(where, data, key)
    if value is None:
        raise AgentFolderError(f"{where}: {key} is required")
    return value


def _names(where: str, value: Any, key: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(n, str) and n for n in value):
        raise AgentFolderError(f"{where}: {key} must be a list of tool names")
    return list(value)


def _recursion_limit(raw: Any) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or not 5 <= raw <= 1000:
        raise AgentFolderError("agent.yaml: recursion_limit must be an integer from 5 to 1000 (steps a run may take)")
    return raw


def _subagents(raw: Any) -> list[Subagent]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise AgentFolderError("agent.yaml: subagents must be a list")
    result: list[Subagent] = []
    seen: set[str] = set()
    for position, entry in enumerate(raw):
        where = f"agent.yaml: subagents[{position}]"
        if not isinstance(entry, dict):
            raise AgentFolderError(f"{where}: expected a mapping")
        _unknown(where, entry, SUBAGENT_KEYS)
        name = _required_text(where, entry, "name")
        if name in seen:
            raise AgentFolderError(f"agent.yaml: subagent {name!r} is declared twice")
        seen.add(name)
        tools = _names(where, entry["tools"], "tools") if entry.get("tools") is not None else None
        skills = entry.get("skills", True)
        if not isinstance(skills, bool):
            raise AgentFolderError(f"{where}: skills must be true or false")
        result.append(
            Subagent(
                name=name,
                description=_required_text(where, entry, "description"),
                system_prompt=_required_text(where, entry, "system_prompt"),
                tools=tools,
                model=_optional_text(where, entry, "model"),
                skills=skills,
            )
        )
    return result


def _overrides(raw: Any) -> dict[str, ToolOverride]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise AgentFolderError("tools.yaml: tools must be a mapping of tool name to override")
    result: dict[str, ToolOverride] = {}
    for name, entry in raw.items():
        where = f"tools.yaml: tools.{name}"
        if not isinstance(entry, dict):
            raise AgentFolderError(f"{where}: expected a mapping")
        _unknown(where, entry, OVERRIDE_KEYS)
        description = entry.get("description")
        if description is not None and not isinstance(description, str):
            raise AgentFolderError(f"{where}.description must be a string")
        parameters = entry.get("parameters") or {}
        if not isinstance(parameters, dict):
            raise AgentFolderError(f"{where}.parameters must be a mapping of parameter name to description")
        for parameter, text in parameters.items():
            if not isinstance(text, str):
                raise AgentFolderError(f"{where}.parameters.{parameter} must be a string")
        if description is None and not parameters:
            raise AgentFolderError(f"{where}: set description or parameters")
        result[name] = ToolOverride(description, dict(parameters))
    return result


def load_agent_folder(path: Path | str) -> AgentFolder:
    folder = Path(path)
    if not folder.is_dir():
        raise AgentFolderError(f"{folder} is not a folder")
    agent_file = folder / "agent.yaml"
    if not agent_file.is_file():
        raise AgentFolderError(f"agent.yaml not found in {folder}")
    agent = _mapping(agent_file, "agent.yaml", empty_ok=False)
    _unknown("agent.yaml", agent, AGENT_KEYS)

    tools: dict[str, Any] = {}
    if (folder / "tools.yaml").is_file():
        tools = _mapping(folder / "tools.yaml", "tools.yaml", empty_ok=True)
        _unknown("tools.yaml", tools, TOOLS_KEYS)
    enabled = _names("tools.yaml", tools["enabled"], "enabled") if tools.get("enabled") is not None else None
    if enabled == []:
        raise AgentFolderError("tools.yaml: enabled is empty, so no tool would be offered: list the tools, or leave it out")
    blocked = _names("tools.yaml", tools["blocked"], "blocked") if tools.get("blocked") is not None else []
    for name in blocked:
        if enabled is not None and name in enabled:
            raise AgentFolderError(f"tools.yaml: {name!r} is both enabled and blocked")

    skills = folder / "skills"
    has_skills = skills.is_dir() and check_skills(skills, "skills")
    return AgentFolder(
        path=folder,
        name=_required_text("agent.yaml", agent, "name"),
        system_prompt=_required_text("agent.yaml", agent, "system_prompt"),
        model=_optional_text("agent.yaml", agent, "model"),
        subagents=_subagents(agent.get("subagents")),
        enabled=enabled,
        blocked=blocked,
        overrides=_overrides(tools.get("tools")),
        skills_dir=skills if has_skills else None,
        middleware_path=folder / "middleware.py" if (folder / "middleware.py").is_file() else None,
        recursion_limit=_recursion_limit(agent.get("recursion_limit")),
    )
