"""init and inputs, run as a user runs them: the set they make, and what they refuse (each refusal says what to do)."""

import json
import os
import subprocess

from sai_evalset import cli as cli_module
from sai_evalset.packs import get_pack

from tests.legal import PLANTED, leaked
from tests.traces import cli

ENV = {**os.environ, "SAI_TODAY": "2099-06-01"}
STATUS = ("id,version_from,effective_from,effective_to,status,replaced_by\n"
          "31/2099/QH99,2099-01-01,2099-01-01,,in_force,\n")


def init(folder, *extra, label="Synthetic set", pack="vn-legal"):
    return cli("init", folder, "--pack", pack, "--label", label, *extra, env=ENV)


def test_init_writes_the_set(tmp_path):
    folder = tmp_path / "eval-sets" / "2099-06-01-synthetic"
    run = init(folder)
    assert run.returncode == 0, run.stderr
    data = json.loads((folder / "set.json").read_text(encoding="utf-8"))
    assert data == {"created": "2099-06-01", "derived": {}, "engine": "0.2.0", "label": "Synthetic set",
                    "pack": {"id": "vn-legal", "version": "1"}, "schema": 1, "seed": 7,
                    "set": "2099-06-01-synthetic", "sources": []}
    assert (folder / "plan.yaml").read_text(encoding="utf-8") == get_pack("vn-legal").plan_skeleton()
    assert "hide: []" in (folder / "privacy.yaml").read_text(encoding="utf-8")
    assert (folder / "cases").is_dir() and (folder / "inputs").is_dir()


def test_version():
    run = cli("--version", env=ENV)
    assert run.returncode == 0 and run.stdout.strip() == "sai-evalset 0.2.0"


def test_init_refuses_non_empty_folder(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "a.txt").write_text("a")
    run = init(tmp_path / "x")
    assert run.returncode == 2 and "choose a new folder" in run.stderr


def test_init_refuses_unknown_pack(tmp_path):
    run = init(tmp_path / "s", pack="medical")
    assert run.returncode == 2 and "generic, vn-legal" in run.stderr


def test_init_refuses_tracked_folder(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    run = init(tmp_path / "eval-sets" / "a")
    assert run.returncode == 2 and "add it to .gitignore" in run.stderr
    (tmp_path / ".gitignore").write_text("eval-sets/\n")
    assert init(tmp_path / "eval-sets" / "a").returncode == 0


def test_init_refuses_when_git_cannot_say_whether_it_would_track_the_folder(tmp_path):
    """Exit 2, saying why and what to do: a set holds masked user text, and a git that fails must not read as a no."""
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "git").write_text("#!/bin/sh\nexit 128\n", encoding="utf-8")
    (tmp_path / "bin" / "git").chmod(0o755)
    env = {**ENV, "PATH": f"{tmp_path / 'bin'}{os.pathsep}{ENV['PATH']}"}
    run = cli("init", tmp_path / "repo" / "set", "--pack", "vn-legal", "--label", "Synthetic set", env=env)
    assert run.returncode == 2 and "git can't say" in run.stderr and "outside any repository" in run.stderr
    assert not (tmp_path / "repo" / "set").exists()


def test_init_refuses_personal_folder_name(tmp_path):
    run = init(tmp_path / "session_0912345678")
    assert run.returncode == 2 and "rename" in run.stderr and "0912345678" not in run.stderr


def test_init_refuses_a_label_that_is_not_one_line(tmp_path):
    run = init(tmp_path / "s", label="two\nlines")
    assert run.returncode == 2 and "label" in run.stderr


def test_an_unexpected_error_exits_2_without_its_message(monkeypatch, capsys):
    """An engine bug is never exit 1 (check found errors), and its message, which may quote the data, stays out."""
    def broken(args):
        raise RuntimeError(f"cell holds {PLANTED['phone']}")
    monkeypatch.setitem(cli_module.COMMANDS, "check", broken)
    assert cli_module.main(["check", "anywhere"]) == 2
    err = capsys.readouterr().err
    assert "RuntimeError" in err and "SAI_DEBUG" in err and not leaked(err)


def test_init_refuses_a_label_with_a_name_the_pack_finds(tmp_path):
    run = init(tmp_path / "s", label=f"Bộ câu hỏi của ông {PLANTED['name']}")
    assert run.returncode == 2 and "personal data" in run.stderr and not leaked(run.stderr)
    assert not (tmp_path / "s" / "set.json").exists()


def test_inputs_pins_status_and_refuses_bad_columns(tmp_path):
    folder = tmp_path / "s"
    assert init(folder).returncode == 0
    status = tmp_path / "status.csv"
    status.write_text(STATUS, encoding="utf-8")
    run = cli("inputs", folder, status, "--kind", "status", env=ENV)
    assert run.returncode == 0, run.stderr
    data = json.loads((folder / "set.json").read_text(encoding="utf-8"))
    assert [(s["id"], s["kind"], s["name"]) for s in data["sources"]] == [("S1", "status", "status.csv")]
    assert (folder / "inputs" / "status.csv").read_bytes() == status.read_bytes()
    bad = tmp_path / "bad.csv"
    bad.write_text("id,status\n31/2099/QH99,in_force\n", encoding="utf-8")
    run = cli("inputs", folder, bad, "--kind", "status", env=ENV)
    assert run.returncode == 2 and "version_from" in run.stderr


def test_inputs_refuses_a_folder_that_is_not_a_set(tmp_path):
    lists = tmp_path / "lists.yaml"
    lists.write_text("internal_names: [agent-core]\n", encoding="utf-8")
    run = cli("inputs", tmp_path / "nothing", lists, "--kind", "lists", env=ENV)
    assert run.returncode == 2 and "sai-evalset init" in run.stderr
