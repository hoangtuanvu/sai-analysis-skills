"""The live runner as a package: standard library only, typed, and found by `python -m live` and by the `live` command."""

from __future__ import annotations

import ast
import subprocess
import sys
import tomllib
from pathlib import Path

import legal_agent_data as data

PACKAGE = data.EXAMPLE / "src" / "live"
PYPROJECT = data.EXAMPLE / "pyproject.toml"


def imports(module: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(module.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
    return found


def test_the_runner_imports_nothing_but_the_standard_library():
    """It runs where the engines and Harbor are started from, with nothing installed for it: no PyYAML, no dotenv, no requests."""
    for module in sorted(PACKAGE.glob("*.py")):
        outside = {name for name in imports(module) if name not in sys.stdlib_module_names}
        assert outside == set(), f"{module.name} imports {sorted(outside)}"


def test_the_project_is_a_package_of_the_live_runner_alone_with_its_command_installed():
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    assert project["tool"]["uv"]["package"] is True
    assert project["tool"]["uv"]["build-backend"]["module-name"] == "live"
    assert project["project"]["scripts"] == {"live": "live.cli:main"}
    assert project["build-system"]["build-backend"] == "uv_build"
    assert not (data.EXAMPLE / "src" / "agent").exists() and sorted(p.name for p in (data.EXAMPLE / "src").iterdir() if p.is_dir()) == ["live"]


def test_the_runner_type_checks(tmp_path):
    done = subprocess.run(
        [sys.executable, "-m", "mypy", "--config-file", str(PYPROJECT), "--cache-dir", str(tmp_path / "mypy-cache"), str(PACKAGE)],
        capture_output=True, text=True, cwd=data.EXAMPLE, timeout=600,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]
