"""The workspace: what init makes and refuses, how sources are pinned and engine-written files recorded, and the status
table that says which versions of a law are in force when."""

import hashlib
import json
import os
import subprocess
from datetime import date

import pytest
from sai_evalset import workspace
from sai_evalset.packs import Ref
from sai_evalset.refusals import Refusal
from sai_evalset.status import in_force, load_status
from sai_evalset.workspace import Workspace, dumps_json

TODAY = date(2099, 6, 1)
STATUS = ("id,version_from,effective_from,effective_to,status,replaced_by\n"
          "31/2099/QH99,2099-01-01,2099-01-01,,in_force,\n"
          "05/2090/QH90,2090-01-01,2090-07-01,2095-01-01,repealed,31/2099/QH99\n"
          "31/2099/QH99#d7,2099-03-01,2099-03-01,,amended,\n")


def make(tmp_path, name="set"):
    return Workspace.create(tmp_path / name, pack="vn-legal", label="Synthetic", seed=7, today=TODAY)


def refused(key, call):
    with pytest.raises(Refusal) as caught:
        call()
    assert caught.value.key == key
    return str(caught.value)


def test_create_refuses(tmp_path):
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "a").write_text("a")
    refused("folder-not-empty", lambda: make(tmp_path, "full"))
    refused("unknown-pack", lambda: Workspace.create(tmp_path / "p", pack="medical", label="x", seed=7, today=TODAY))
    refused("name-personal", lambda: make(tmp_path, "s_0912345678"))
    refused("label", lambda: Workspace.create(tmp_path / "l", pack="vn-legal", label="", seed=7, today=TODAY))
    subprocess.run(["git", "init", "-q", str(tmp_path / "repo")], check=True)
    refused("folder-tracked", lambda: make(tmp_path / "repo", "set"))
    refused("not-a-set", lambda: Workspace.open(tmp_path / "nothing"))


# ---- a git that cannot answer is not a no: a set holds masked user text, and this repository is public -------------------------

def stub_git(tmp_path, monkeypatch, script):
    """A `git` first on the PATH that runs `script`: $1 is -C, $2 the folder and $3 the subcommand."""
    folder = tmp_path / "stub-bin"
    folder.mkdir(exist_ok=True)
    (folder / "git").write_text("#!/bin/sh\n" + script + "\n", encoding="utf-8")
    (folder / "git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")


def a_repository(tmp_path):
    """A folder with a .git in it, which is all the check looks for when git cannot say."""
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    return tmp_path / "repo"


def test_git_answers_with_one_type_whether_it_ran_or_not(tmp_path, monkeypatch):
    """A git that ran, one that timed out and one that is not installed: the same type, with why or an exit code."""
    ran = workspace._git(tmp_path, "rev-parse", "--is-inside-work-tree")
    stub_git(tmp_path, monkeypatch, "sleep 5")
    monkeypatch.setattr(workspace, "GIT_TIMEOUT", 0.3)
    slow = workspace._git(tmp_path, "rev-parse")
    (tmp_path / "empty-bin").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
    missing = workspace._git(tmp_path, "rev-parse")
    assert type(ran) is type(slow) is type(missing) is workspace.GitAnswer
    assert isinstance(ran.code, int) and ran.why is None
    assert slow.code is None and "timed out" in slow.why and missing.code is None and "isn't installed" in missing.why


def test_a_folder_reached_through_a_link_into_a_repository_counts(tmp_path, monkeypatch):
    """A set made through a symlink lives where the link leads: a repository's work tree, whatever the path says."""
    repo = a_repository(tmp_path)
    (repo / "deep").mkdir()
    (tmp_path / "link").symlink_to(repo / "deep")
    stub_git(tmp_path, monkeypatch, "exit 128")
    refused("git-unknown", lambda: make(tmp_path / "link", "set"))
    assert not (repo / "deep" / "set").exists()


def test_a_link_from_a_repository_to_a_folder_outside_it_is_not_a_repository(tmp_path, monkeypatch):
    repo = a_repository(tmp_path)
    (tmp_path / "outside").mkdir()
    (repo / "link").symlink_to(tmp_path / "outside")
    stub_git(tmp_path, monkeypatch, "echo 'fatal: not a git repository' >&2; exit 128")
    assert make(repo / "link", "set").root.is_dir()


def test_a_git_that_times_out_where_a_repository_is_a_refusal(tmp_path, monkeypatch):
    repo = a_repository(tmp_path)
    stub_git(tmp_path, monkeypatch, "sleep 5")
    monkeypatch.setattr(workspace, "GIT_TIMEOUT", 0.3)
    message = refused("git-unknown", lambda: make(repo, "set"))
    assert "timed out" in message and "outside any repository" in message and str(repo / "set") in message
    assert not (repo / "set").exists()


def test_a_git_that_exits_128_where_a_repository_is_a_refusal(tmp_path, monkeypatch):
    """Exit 128 is what git says of a repository it will not read (dubious ownership) as well as of no repository."""
    repo = a_repository(tmp_path)
    stub_git(tmp_path, monkeypatch, "echo 'fatal: detected dubious ownership in repository' >&2; exit 128")
    message = refused("git-unknown", lambda: make(repo, "set"))
    assert "128" in message and "safe.directory" in message and "dubious" not in message      # git's own words stay out
    assert not (repo / "set").exists()


def test_a_missing_git_where_a_repository_is_a_refusal(tmp_path, monkeypatch):
    repo = a_repository(tmp_path)
    (tmp_path / "empty-bin").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
    assert "isn't installed" in refused("git-unknown", lambda: make(repo, "set"))


def test_a_dot_git_file_is_a_repository_too(tmp_path, monkeypatch):
    """A worktree or a submodule has a .git file, not a folder."""
    (tmp_path / "wt").mkdir()
    (tmp_path / "wt" / ".git").write_text("gitdir: /elsewhere/.git/worktrees/wt\n", encoding="utf-8")
    stub_git(tmp_path, monkeypatch, "exit 128")
    refused("git-unknown", lambda: make(tmp_path / "wt", "set"))


def test_a_repository_above_the_folder_counts(tmp_path, monkeypatch):
    repo = a_repository(tmp_path)
    stub_git(tmp_path, monkeypatch, "exit 128")
    refused("git-unknown", lambda: make(repo / "deep" / "er", "set"))


def test_a_git_that_cannot_say_where_there_is_no_repository_is_not_a_refusal(tmp_path, monkeypatch):
    """git exits 128 outside a repository too, and a folder with no .git at or above it is not in one."""
    stub_git(tmp_path, monkeypatch, "echo 'fatal: not a git repository' >&2; exit 128")
    assert make(tmp_path, "set").root.is_dir()


def test_a_git_that_cannot_say_whether_a_path_is_ignored_is_a_refusal_not_advice_to_ignore_it(tmp_path, monkeypatch):
    """rev-parse says it is in a work tree, and check-ignore fails: the folder is not known to be ignored, and the advice
    to add it to .gitignore would be wrong while git is broken."""
    repo = a_repository(tmp_path)
    stub_git(tmp_path, monkeypatch, 'if [ "$3" = rev-parse ]; then echo true; exit 0; fi; exit 128')
    message = refused("git-unknown", lambda: make(repo, "set"))
    assert "128" in message and ".gitignore" not in message


def test_a_git_that_answers_in_words_it_does_not_know_is_a_refusal(tmp_path, monkeypatch):
    repo = a_repository(tmp_path)
    stub_git(tmp_path, monkeypatch, 'if [ "$3" = rev-parse ]; then echo maybe; exit 0; fi; exit 0')
    message = refused("git-unknown", lambda: make(repo, "set"))
    assert "something unexpected" in message and not (repo / "set").exists()


def test_a_git_that_times_out_on_the_ignore_check_is_a_refusal_not_a_tracked_folder(tmp_path, monkeypatch):
    repo = a_repository(tmp_path)
    stub_git(tmp_path, monkeypatch, 'if [ "$3" = rev-parse ]; then echo true; exit 0; fi; sleep 5')
    monkeypatch.setattr(workspace, "GIT_TIMEOUT", 0.3)
    message = refused("git-unknown", lambda: make(repo, "set"))
    assert "timed out" in message and ".gitignore" not in message


def test_git_that_answers_is_believed(tmp_path, monkeypatch):
    repo = a_repository(tmp_path)
    stub_git(tmp_path, monkeypatch, 'if [ "$3" = rev-parse ]; then echo true; exit 0; fi; exit 0')    # ignored: exit 0
    assert make(repo, "set").root.is_dir()
    stub_git(tmp_path, monkeypatch, 'if [ "$3" = rev-parse ]; then echo true; exit 0; fi; exit 1')    # not ignored
    refused("folder-tracked", lambda: make(repo, "set2"))
    stub_git(tmp_path, monkeypatch, 'echo false; exit 0')                                              # not a work tree
    assert make(repo, "set3").root.is_dir()


def test_add_source_same_bytes_is_not_new(tmp_path):
    ws = make(tmp_path)
    path = tmp_path / "a.json"
    entry, new = ws.add_source(path, kind="traces", sha256="ab" * 32, size=2)
    assert new and entry["id"] == "S1" and entry["added"] == "2099-06-01" and entry["name"] == "a.json"
    again, new_again = ws.add_source(path, kind="traces", sha256="ab" * 32, size=2)
    assert not new_again and again["id"] == "S1" and len(ws.data["sources"]) == 1


def test_add_source_changed_bytes_refused(tmp_path):
    ws = make(tmp_path)
    path = tmp_path / "a.json"
    ws.add_source(path, kind="traces", sha256="ab" * 32, size=2)
    message = refused("source-changed", lambda: ws.add_source(path, kind="traces", sha256="cd" * 32, size=2))
    assert "export it to a new file" in message


def test_read_source_refuses_changed_bytes(tmp_path):
    ws = make(tmp_path)
    path = tmp_path / "a.txt"
    path.write_bytes(b"one")
    ws.add_source(path, kind="lists", sha256=hashlib.sha256(b"one").hexdigest(), size=3)
    assert ws.read_source("S1") == b"one"
    path.write_bytes(b"two")
    refused("source-changed", lambda: ws.read_source("S1"))


def test_write_derived_and_changed_derived(tmp_path):
    ws = make(tmp_path)
    ws.write_derived("candidates/mined.jsonl", b'{"a": 1}\n')
    assert ws.changed_derived() == []
    (ws.root / "candidates" / "mined.jsonl").write_bytes(b"edited\n")
    assert ws.changed_derived() == ["candidates/mined.jsonl"]


def test_write_derived_many_keeps_the_exec_bit_of_the_files_it_is_told(tmp_path):
    ws = make(tmp_path)
    ws.write_derived_many({"out/run.sh": b"#!/bin/sh\n", "out/data.txt": b"x"}, executable={"out/run.sh"})
    assert (ws.root / "out" / "run.sh").stat().st_mode & 0o111 == 0o111
    assert (ws.root / "out" / "data.txt").stat().st_mode & 0o111 == 0
    assert ws.changed_derived() == [] and not list(ws.root.rglob("*.tmp"))
    ws.write_derived_many({"out/run.sh": b"#!/bin/sh\n"})                    # written again, told nothing: a plain file
    assert (ws.root / "out" / "run.sh").stat().st_mode & 0o111 == 0


def test_save_is_atomic_and_deterministic(tmp_path):
    ws = make(tmp_path)
    first = (ws.root / "set.json").read_bytes()
    ws.save()
    assert (ws.root / "set.json").read_bytes() == first and not list(ws.root.glob("*.tmp"))
    assert Workspace.open(ws.root).data == ws.data


def test_open_refuses_another_schema(tmp_path):
    ws = make(tmp_path)
    data = json.loads((ws.root / "set.json").read_text(encoding="utf-8"))
    data["schema"] = 2
    (ws.root / "set.json").write_bytes(dumps_json(data))
    refused("set-schema", lambda: Workspace.open(ws.root))


def test_masker_hides_the_names_privacy_yaml_lists(tmp_path):
    ws = make(tmp_path)
    (ws.root / "privacy.yaml").write_text("hide: [Lan Anh]\n", encoding="utf-8")
    assert ws.masker().mask("chị Lan Anh hỏi") == "chị <name> hỏi"


def test_unreadable_privacy_yaml_is_refused_not_skipped(tmp_path):
    ws = make(tmp_path)
    (ws.root / "privacy.yaml").write_text("hide: Lan Anh\n", encoding="utf-8")
    message = refused("bad-input", lambda: ws.masker())
    assert "hide is a list of names" in message


def test_in_force(tmp_path):
    ws = make(tmp_path)
    (ws.root / "inputs" / "status.csv").write_text(STATUS, encoding="utf-8")
    status = load_status(ws)
    assert in_force(status, Ref("31/2099/QH99", "d5"), date(2099, 6, 1)) is True       # the document's row
    assert in_force(status, Ref("05/2090/QH90", "d7"), date(2099, 6, 1)) is False      # repealed in 2095
    assert in_force(status, Ref("05/2090/QH90"), date(2094, 6, 1)) is True
    assert in_force(status, Ref("31/2099/QH99", "d7.k1"), date(2099, 2, 1)) is False   # its article's row: from March
    assert in_force(status, Ref("77/2099/QH99"), date(2099, 6, 1)) is None             # not in the table
    assert load_status(make(tmp_path, "empty")) is None
