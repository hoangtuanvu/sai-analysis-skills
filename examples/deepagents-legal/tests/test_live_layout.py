"""A run's folder: new, and out of git, before anything is made in it; and the "prepared" check every later step makes."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from live.errors import Refusal
from live.layout import MARKER, RunLayout, delete_advice, ensure_new_run, ensure_untracked
from live_support import fake_prepared_run


def git(*args: str, cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, env={**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null"})


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    folder = tmp_path / "work"
    folder.mkdir()
    git("init", "-q", cwd=folder)
    return folder


# --- out of git --------------------------------------------------------------------------------------------------------------


def test_a_folder_git_would_track_is_refused_by_name(repo):
    with pytest.raises(Refusal) as refused:
        ensure_untracked(repo / "runs" / "one")
    assert str(repo / "runs" / "one") in str(refused.value) and "git" in str(refused.value)


def test_a_folder_in_a_repository_that_git_ignores_is_accepted(repo):
    (repo / ".gitignore").write_text("runs/\n")
    ensure_untracked(repo / "runs" / "one")


def test_a_folder_outside_any_repository_is_accepted(tmp_path):
    ensure_untracked(tmp_path / "plain" / "run")


def test_an_existing_folder_is_judged_the_same_way(repo):
    (repo / "runs").mkdir()
    with pytest.raises(Refusal):
        ensure_untracked(repo / "runs")


def test_where_git_cannot_answer_inside_a_repository_the_answer_is_a_refusal_never_a_yes(repo, tmp_path, monkeypatch):
    """The check fails closed, as the engines' own does: no git, or a git that errors, is no leave to write a run in a repo."""
    fake = tmp_path / "fakebin"
    fake.mkdir()
    (fake / "git").write_text("#!/bin/sh\nexit 128\n")
    (fake / "git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake}{os.pathsep}{os.environ['PATH']}")
    with pytest.raises(Refusal) as refused:
        ensure_untracked(repo / "runs")
    assert "git" in str(refused.value) and "cannot" in str(refused.value).lower()


def test_a_link_into_a_work_tree_does_not_hide_it_from_git(repo, tmp_path):
    """RUN_DIR may be a path through a link: the check is of where the folder really is."""
    link = tmp_path / "link"
    link.symlink_to(repo)
    with pytest.raises(Refusal) as refused:
        ensure_untracked(link / "runs" / "one")
    assert "git would track" in str(refused.value)
    (repo / ".gitignore").write_text("runs/\n")
    ensure_untracked(link / "runs" / "one")


def test_a_run_folder_that_is_a_link_out_of_a_work_tree_into_a_plain_folder_is_judged_where_it_leads(repo, tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    (repo / "runs").symlink_to(plain)  # inside the work tree by name, outside it by place
    ensure_untracked(repo / "runs" / "one")


# --- new or empty -----------------------------------------------------------------------------------------------------------


def test_a_folder_that_is_not_there_or_is_empty_is_a_new_run(tmp_path):
    ensure_new_run(RunLayout(tmp_path / "absent"))
    (tmp_path / "empty").mkdir()
    ensure_new_run(RunLayout(tmp_path / "empty"))


def test_a_run_folder_with_a_run_in_it_is_refused_saying_how_to_start_again(tmp_path):
    (tmp_path / "used").mkdir()
    (tmp_path / "used" / MARKER).write_text("made by prepare\n")
    (tmp_path / "used" / "note.txt").write_text("x")
    with pytest.raises(Refusal) as refused:
        ensure_new_run(RunLayout(tmp_path / "used"))
    message = str(refused.value)
    assert str(tmp_path / "used") in message and "RUN_DIR" in message and "delete" in message


def test_a_folder_that_is_not_a_run_of_this_runner_is_never_offered_for_deletion(tmp_path):
    """RUN_DIR=~ is a setting someone makes by mistake: the refusal must not hand them `rm -rf` for it."""
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / "Documents").mkdir()
    (tmp_path / "home" / "notes.txt").write_text("x")
    with pytest.raises(Refusal) as refused:
        ensure_new_run(RunLayout(tmp_path / "home"))
    message = str(refused.value)
    assert "rm -rf" not in message and "RUN_DIR" in message and "not a run" in message


@pytest.mark.parametrize("marker", ["marker", "rules"])
def test_a_folder_that_is_a_run_of_this_runner_is_offered_for_deletion_and_nothing_else_is(tmp_path, marker):
    root = tmp_path / "run"
    (root / "loop" / "frozen").mkdir(parents=True)
    if marker == "marker":
        (root / MARKER).write_text("made by prepare\n")
    else:
        (root / "loop" / "frozen" / "rules.json").write_text("{}")
    with pytest.raises(Refusal) as refused:
        ensure_new_run(RunLayout(root))
    assert f"rm -rf '{root}'" in str(refused.value)


def test_the_advice_to_delete_names_a_path_only_inside_a_run_of_this_runner(tmp_path):
    layout = RunLayout(tmp_path / "run")
    layout.root.mkdir()
    job = layout.jobs / "baseline-dev"
    assert "rm -rf" not in delete_advice(layout, job), "no marker and no rules: it is not known to be a run"
    (layout.root / MARKER).write_text("made by prepare\n")
    assert f"rm -rf '{job}'" in delete_advice(layout, job)
    assert "rm -rf" not in delete_advice(layout, tmp_path / "elsewhere"), "a path outside the run is never offered"
    assert "rm -rf" not in delete_advice(layout, layout.root.parent), "nor the folder above it"


def test_a_file_where_the_folder_should_be_is_refused(tmp_path):
    (tmp_path / "file").write_text("x")
    with pytest.raises(Refusal):
        ensure_new_run(RunLayout(tmp_path / "file"))


# --- prepared ---------------------------------------------------------------------------------------------------------------


def test_a_run_is_prepared_once_the_loop_has_its_sealed_rules(tmp_path):
    layout = RunLayout(tmp_path / "run")
    with pytest.raises(Refusal) as refused:
        layout.require_prepared()
    assert "python -m live prepare" in str(refused.value)
    fake_prepared_run(layout)
    layout.require_prepared()


def test_the_folders_of_a_run_are_the_ones_the_readme_names(tmp_path):
    layout = RunLayout(tmp_path / "run")
    assert [p.name for p in (layout.eval_set, layout.returned, layout.adjudicated, layout.loop, layout.jobs, layout.summaries)] == [
        "eval-set", "returned", "adjudicated", "loop", "jobs", "summaries",
    ]  # fmt: skip
    assert layout.prepare_log.name == "prepare.log"
