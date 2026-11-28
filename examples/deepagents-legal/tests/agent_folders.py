"""Agent folders for the tests: agent.yaml, tools.yaml, skills/ and middleware.py written into a temp dir."""

from __future__ import annotations

from pathlib import Path

import yaml

BASELINE = {
    "name": "legal-assistant",
    "system_prompt": "You answer legal questions from the law corpus. Cite the provisions you read.",
}


def write_agent(
    root: Path,
    agent: dict | None = None,
    tools: dict | None = None,
    skills: dict[str, str] | None = None,
    middleware: str | None = None,
) -> Path:
    """An agent folder. `skills` maps a skill's name to its description; `middleware` is the text of middleware.py."""
    folder = root / "agent"
    folder.mkdir(parents=True, exist_ok=True)
    spec = {**BASELINE, **(agent or {})}
    (folder / "agent.yaml").write_text(yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8")
    if tools is not None:
        (folder / "tools.yaml").write_text(yaml.safe_dump(tools, allow_unicode=True, sort_keys=False), encoding="utf-8")
    for name, description in (skills or {}).items():
        skill = folder / "skills" / name
        skill.mkdir(parents=True)
        front = yaml.safe_dump({"name": name, "description": description}, allow_unicode=True)
        (skill / "SKILL.md").write_text(f"---\n{front}---\n# {name}\nRead the provision before you cite it.\n", encoding="utf-8")
    if middleware is not None:
        (folder / "middleware.py").write_text(middleware, encoding="utf-8")
    return folder
