"""The command line as a whole: its commands, its exit codes, and what it does with a bug."""
from __future__ import annotations

import argparse
from pathlib import Path

import pytest
from sai_loop import __version__
from sai_loop import cli as cli_module

from tests.helpers import cli

COMMANDS = {"init", "verify-frozen", "card", "scan-diff", "compare", "log", "status", "accept", "holdout", "rescope", "summarize", "final", "traces", "brief",
            "controls", "controls-env"}


def test_the_parser_has_every_command_and_only_those():
    sub = next(a for a in cli_module._parser()._actions if isinstance(a, argparse._SubParsersAction))
    assert set(sub.choices) == COMMANDS and set(cli_module.COMMANDS) == COMMANDS


def test_version_in_process(loop):
    done = loop("--version")
    assert done.code == 0 and done.out.strip() == f"sai-loop {__version__}"


def test_a_usage_error_exits_2(loop):
    assert loop("frobnicate").code == 2
    assert loop("status").code == 2                       # the run folder is missing


def test_no_command_prints_the_usage_and_exits_2(loop):
    done = loop()
    assert done.code == 2 and "usage: sai-loop" in done.err


def test_help_exits_0(loop):
    assert loop("--help").code == 0


def test_the_module_runs_as_a_program():
    done = cli("--version")
    assert done.returncode == 0 and done.stdout.strip() == f"sai-loop {__version__}"


def test_a_whole_run_through_the_program(tmp_path, world):
    folder = tmp_path / "runs" / "program"
    made = cli(*world.init_argv(folder))
    assert made.returncode == 0, made.stderr
    status = cli("status", folder)
    assert status.returncode == 0 and "state: GO" in status.stdout
    assert cli("verify-frozen", folder).returncode == 0
    refused = cli("status", tmp_path)
    assert refused.returncode == 2 and refused.stderr.startswith("error: ") and "sai-loop init" in refused.stderr


def test_an_unexpected_error_exits_2_without_its_message(monkeypatch, capsys):
    """A bug is never exit 1 (a finding), and its message, which may quote a task, stays out."""
    def broken(args):
        raise RuntimeError("holds test-001 and its expected answer")
    monkeypatch.setitem(cli_module.COMMANDS, "status", broken)
    assert cli_module.main(["status", "anywhere"]) == 2
    err = capsys.readouterr().err
    assert "RuntimeError" in err and "SAI_DEBUG" in err and "test-001" not in err


def test_the_debug_variable_shows_the_bug(monkeypatch):
    def broken(args):
        raise RuntimeError("seen")
    monkeypatch.setitem(cli_module.COMMANDS, "status", broken)
    monkeypatch.setenv("SAI_DEBUG", "1")
    with pytest.raises(RuntimeError):
        cli_module.main(["status", "anywhere"])


def test_a_file_error_exits_2_with_its_message(monkeypatch, capsys):
    def broken(args):
        raise PermissionError("no access to the run")
    monkeypatch.setitem(cli_module.COMMANDS, "status", broken)
    assert cli_module.main(["status", "anywhere"]) == 2
    assert "no access to the run" in capsys.readouterr().err


def test_the_engine_never_opens_a_connection():
    source = "\n".join(path.read_text(encoding="utf-8") for path in Path(cli_module.__file__).parent.glob("*.py"))
    assert not [word for word in ("import socket", "urllib", "requests", "http.client", "httpx") if word in source]
