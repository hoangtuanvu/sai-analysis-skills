"""A run folder inside a git work tree must be known to be ignored: where git can't answer (it times out, isn't there, or
exits 128 as it does for "dubious ownership"), the check fails closed. A guess that "it is probably fine" would put an agent's
prompts and the notes on its failures where a `git add .` takes them."""
from __future__ import annotations

import os
import subprocess

import pytest
from sai_loop import workspace
from sai_loop.refusals import Refusal
from sai_loop.workspace import git_tracked

from tests.helpers import write


def stub_git(tmp_path, monkeypatch, body):
    """A `git` first on PATH that runs `body` (a shell script) instead of git."""
    folder = tmp_path / "stub-bin"
    folder.mkdir(exist_ok=True)
    script = folder / "git"
    script.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")


def repo(tmp_path):
    """A folder with a .git in it: a work tree, as far as a walk up from its folders can tell."""
    (tmp_path / "work" / ".git").mkdir(parents=True)
    return tmp_path / "work"


def refused(path):
    with pytest.raises(Refusal) as caught:
        git_tracked(path)
    assert caught.value.key == "git-unknown"
    return str(caught.value)


def test_dubious_ownership_is_a_refusal_not_a_pass(tmp_path, monkeypatch):
    stub_git(tmp_path, monkeypatch, 'echo "fatal: detected dubious ownership in repository at /x" >&2\nexit 128')
    message = refused(repo(tmp_path) / "runs" / "a")
    assert "dubious ownership" in message and "safe.directory" in message and "outside the repository" in message


def test_a_git_that_times_out_is_a_refusal(tmp_path, monkeypatch):
    stub_git(tmp_path, monkeypatch, "sleep 5")
    monkeypatch.setattr(workspace, "GIT_TIMEOUT", 0.3)
    assert "timed out" in refused(repo(tmp_path) / "runs" / "a")


def test_a_git_that_is_not_there_is_a_refusal(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert "can't be run" in refused(repo(tmp_path) / "runs" / "a")


def test_a_check_ignore_that_errors_is_a_refusal(tmp_path, monkeypatch):
    stub_git(tmp_path, monkeypatch, 'case "$1 $2" in\n  *rev-parse*) echo true; exit 0;;\n  *) echo "fatal: bad" >&2; exit 128;;\nesac')
    assert "exited 128" in refused(repo(tmp_path) / "runs" / "a")


def test_an_answer_that_is_not_true_or_false_is_a_refusal(tmp_path, monkeypatch):
    stub_git(tmp_path, monkeypatch, "echo maybe")
    refused(repo(tmp_path) / "runs" / "a")


def test_a_git_file_marks_a_worktree_too(tmp_path, monkeypatch):
    write(tmp_path / "work" / ".git", "gitdir: /elsewhere/.git/worktrees/w\n")
    stub_git(tmp_path, monkeypatch, "exit 128")
    refused(tmp_path / "work" / "runs" / "a")


def test_the_walk_goes_up_from_a_folder_that_is_not_there_yet(tmp_path, monkeypatch):
    stub_git(tmp_path, monkeypatch, "exit 128")
    refused(repo(tmp_path) / "deep" / "er" / "runs" / "a")


def test_where_there_is_no_repository_a_failing_git_is_no_matter(tmp_path, monkeypatch):
    stub_git(tmp_path, monkeypatch, "exit 128")
    assert git_tracked(tmp_path / "nowhere" / "run") is False


def test_where_there_is_no_repository_a_missing_git_is_no_matter(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert git_tracked(tmp_path / "nowhere" / "run") is False


def test_a_git_that_answers_is_believed(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path / "real")], check=True)
    write(tmp_path / "real" / ".gitignore", "kept-out/\n")
    assert git_tracked(tmp_path / "real" / "runs" / "a") is True
    assert git_tracked(tmp_path / "real" / "kept-out" / "a") is False


def test_init_refuses_with_exit_2_where_git_cannot_answer(loop, tmp_path, world, monkeypatch):
    stub_git(tmp_path, monkeypatch, 'echo "fatal: detected dubious ownership" >&2\nexit 128')
    folder = repo(tmp_path) / "runs" / "r"
    done = loop(*world.init_argv(folder))
    assert done.code == 2 and done.key == "git-unknown" and "git can't say" in done.err
    assert not folder.exists()
