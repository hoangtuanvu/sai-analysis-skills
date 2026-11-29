"""The live runner as a user meets it: `python -m live <step>`, its usage, and the refusals that come before any work.

Every test starts the real command in a separate process from a folder that is not the example's, with a settings file of its
own in LIVE_ENV_FILE: the runner is found by the installed package and not by the working directory, and no test reads the
developer's own .env.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

import legal_agent_data as data

KEY = "nvapi-" "TEST-not-a-real-key-0123456789abcdef"
STEPS = ("prepare", "controls", "run", "compare", "status")


def live(*args: str, tmp_path: Path, settings: str | None = None) -> subprocess.CompletedProcess[str]:
    env = {name: os.environ[name] for name in ("PATH", "HOME", "LANG", "LC_ALL") if name in os.environ}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    path = tmp_path / "live.env"
    if settings is not None:
        path.write_text(settings, encoding="utf-8")
        path.chmod(0o600)
    env["LIVE_ENV_FILE"] = str(path)
    work = tmp_path / "elsewhere"
    work.mkdir(exist_ok=True)
    return subprocess.run([sys.executable, "-m", "live", *args], capture_output=True, text=True, env=env, cwd=work, timeout=120)


def test_help_lists_every_step_and_exits_0(tmp_path):
    done = live("--help", tmp_path=tmp_path)
    assert done.returncode == 0
    assert all(step in done.stdout for step in STEPS)


def test_each_step_has_its_own_help(tmp_path):
    for step in STEPS:
        done = live(step, "--help", tmp_path=tmp_path)
        assert done.returncode == 0 and "usage" in done.stdout.lower(), step


def test_no_step_prints_the_usage_and_exits_2(tmp_path):
    done = live(tmp_path=tmp_path)
    assert done.returncode == 2 and "usage" in done.stderr.lower()


def test_an_unknown_step_exits_2(tmp_path):
    assert live("explode", tmp_path=tmp_path).returncode == 2


def test_the_holdout_is_not_a_split_the_runner_measures(tmp_path):
    """The holdout is read once, by a person's step (`sai-loop holdout`): the runner's run takes dev or test."""
    done = live("run", "--arm", "baseline", "--split", "holdout", tmp_path=tmp_path, settings=f"NVIDIA_API_KEY={KEY}\n")
    assert done.returncode == 2 and "holdout" in done.stderr and "Traceback" not in done.stderr


def test_a_run_without_a_settings_file_is_refused_naming_the_file_and_the_line_to_write(tmp_path):
    done = live("run", "--arm", "baseline", "--split", "dev", tmp_path=tmp_path)
    assert done.returncode == 2
    assert str(tmp_path / "live.env") in done.stderr and "NVIDIA_API_KEY=" in done.stderr
    assert "Traceback" not in done.stderr and done.stdout == ""


def test_a_bare_key_pasted_into_the_file_is_refused_and_never_echoed(tmp_path):
    done = live("run", "--arm", "baseline", "--split", "dev", tmp_path=tmp_path, settings=f"{KEY}\n")
    assert done.returncode == 2 and KEY not in done.stdout + done.stderr and "line 1" in done.stderr


def test_a_run_before_prepare_is_refused_saying_what_to_run_first(tmp_path):
    settings = f"NVIDIA_API_KEY={KEY}\nRUN_DIR={tmp_path / 'never-prepared'}\n"
    done = live("run", "--arm", "baseline", "--split", "dev", tmp_path=tmp_path, settings=settings)
    assert done.returncode == 2 and "python -m live prepare" in done.stderr and KEY not in done.stdout + done.stderr
    assert not (tmp_path / "never-prepared").exists(), "a refusal makes nothing"


@pytest.mark.parametrize("arm", ["../escape", "a b", "-x", "", "x" * 80, "a/b"])
def test_an_arm_name_that_is_not_a_plain_label_is_refused(arm, tmp_path):
    done = live("run", "--arm", arm, "--split", "dev", tmp_path=tmp_path, settings=f"NVIDIA_API_KEY={KEY}\n")
    assert done.returncode == 2 and "--arm" in done.stderr and "Traceback" not in done.stderr


def test_status_before_prepare_is_refused_saying_what_to_run_first(tmp_path):
    settings = f"RUN_DIR={tmp_path / 'never-prepared'}\n"
    done = live("status", tmp_path=tmp_path, settings=settings)
    assert done.returncode == 2 and "python -m live prepare" in done.stderr


def test_run_can_continue_an_interrupted_job(tmp_path):
    done = live("run", "--help", tmp_path=tmp_path)
    assert "--resume" in done.stdout


def test_the_runner_is_found_from_the_repository_root_through_project(tmp_path):
    """`uv run --frozen --project examples/deepagents-legal python -m live <step>` from the repository root."""
    env = {name: os.environ[name] for name in ("PATH", "HOME", "LANG") if name in os.environ}
    env["LIVE_ENV_FILE"] = str(tmp_path / "absent.env")
    done = subprocess.run(
        ["uv", "run", "--frozen", "--project", str(data.EXAMPLE), "python", "-m", "live", "--help"],
        capture_output=True, text=True, env=env, cwd=data.EXAMPLE.parents[1], timeout=300,
    )  # fmt: skip
    assert done.returncode == 0 and "prepare" in done.stdout, done.stderr[-800:]


def test_the_console_script_is_the_same_command(tmp_path):
    script = Path(sys.executable).with_name("live")
    assert script.exists(), "pyproject's [project.scripts] installs `live`"
    done = subprocess.run([str(script), "--help"], capture_output=True, text=True, cwd=tmp_path, timeout=60)
    assert done.returncode == 0 and "prepare" in done.stdout
