"""The two local packages are typed and declare what they import.

The harness is the part of this example a team copies, so it type-checks (mypy, with the configuration in its own
pyproject), and each package lists every third-party package it imports: a package that is only there because something
else happened to install it is a build that breaks the day that something else changes.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import legal_agent_data as data

ENVIRONMENT = data.EXAMPLE / "environment"
PACKAGES = {"legal_harness": ENVIRONMENT / "harness", "legal_world": ENVIRONMENT / "world"}
# Import names that are not their distribution's name with the underscores turned into dashes.
DISTRIBUTIONS = {"yaml": "pyyaml"}


def imported(package_dir: Path, package: str) -> set[str]:
    """The distributions a package's modules import (everything but the standard library and the package itself)."""
    found: set[str] = set()
    for module in (package_dir / package).glob("*.py"):
        for node in ast.walk(ast.parse(module.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module.split(".")[0]]
            else:
                continue
            found |= {n for n in names if n not in sys.stdlib_module_names and n != package}
    return {DISTRIBUTIONS.get(n, n.replace("_", "-")) for n in found}


def declared(package_dir: Path) -> set[str]:
    dependencies = tomllib.loads((package_dir / "pyproject.toml").read_text())["project"]["dependencies"]
    names = set()
    for requirement in dependencies:
        name = requirement
        for separator in "=<>!~[; ":
            name = name.split(separator)[0]
        names.add(name.lower().replace("_", "-"))
    return names


@pytest.mark.parametrize("package", sorted(PACKAGES))
def test_a_package_declares_every_distribution_it_imports(package):
    missing = imported(PACKAGES[package], package) - declared(PACKAGES[package])
    assert missing == set(), f"{package} imports {sorted(missing)} without listing them in its pyproject.toml"


def test_the_harness_declares_the_chat_model_provider_it_loads_by_name():
    """`init_chat_model("openai:<id>")` imports langchain-openai itself, so nothing here imports it: it is declared for that."""
    assert "langchain-openai" in declared(PACKAGES["legal_harness"])


def test_the_declared_ranges_hold_the_versions_the_example_is_locked_to():
    """A range that excludes the locked version would be a pyproject that disagrees with the image."""
    lock = tomllib.loads((data.EXAMPLE / "uv.lock").read_text())
    locked = {p["name"]: p["version"] for p in lock["package"]}
    for requirement in tomllib.loads((PACKAGES["legal_harness"] / "pyproject.toml").read_text())["project"]["dependencies"]:
        from packaging.requirements import Requirement

        parsed = Requirement(requirement)
        assert parsed.specifier.contains(locked[parsed.name]), f"{requirement} excludes the locked {locked[parsed.name]}"


def test_the_harness_type_checks(tmp_path):
    done = subprocess.run(
        [
            sys.executable, "-m", "mypy",
            "--config-file", str(PACKAGES["legal_harness"] / "pyproject.toml"),
            "--cache-dir", str(tmp_path / "mypy-cache"),
            str(PACKAGES["legal_harness"] / "legal_harness"),
        ],
        capture_output=True,
        text=True,
        cwd=PACKAGES["legal_harness"],
        timeout=600,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]
