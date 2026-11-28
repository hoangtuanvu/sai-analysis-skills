"""What the engine does when a file it wrote is edited or damaged, a copy fails, or git isn't there: a refusal or an error that
says what happened, never a half-made run and never a silent pass."""
from __future__ import annotations

import subprocess

import pytest
import yaml
from sai_loop import start as start_module
from sai_loop import workspace
from sai_loop.protect import build_protected
from sai_loop.refusals import Refusal
from sai_loop.rounds import accept_round
from sai_loop.tasks import task_ids
from sai_loop.workspace import Run, atomic_write, check_text, git_tracked, now_iso

from tests.helpers import candidate_agent, drive, make_card, read_yaml, write


def test_a_card_that_was_edited_is_refused_not_read(loop, run):
    make_card(loop, run)
    card = run / "round-0" / "candidates" / "A" / "card.yaml"
    for damage in ("lever: [unclosed\n", "schema: sai-loop/card/2\n", "{}\n", "- a list\n"):
        card.write_text(damage, encoding="utf-8")
        done = loop("scan-diff", run, "--round=0", "--candidate=A")
        assert done.code == 2 and done.key == "bad-input" and "card.yaml" in done.err and "write a new candidate" in done.err
    card.write_bytes(b"\xff\xfe\x00")
    assert loop("scan-diff", run, "--round=0", "--candidate=A").code == 2


def test_a_damaged_record_of_the_rules_is_said(loop, run):
    (run / "frozen" / "rules.json").write_text("{oops", encoding="utf-8")
    done = loop("verify-frozen", run)
    assert done.code == 1 and "changed rules (its record in frozen/rules.json can't be read" in done.out


def test_a_decision_that_was_damaged_is_an_error_not_a_pass(loop, run, tmp_path):
    drive(loop, run, tmp_path)
    assert loop("accept", run, "--round=0", "--candidate=A").code == 0
    (run / "round-0" / "decision.json").write_text("{oops", encoding="utf-8")
    assert loop("verify-frozen", run).code == 2
    assert loop("status", run).code == 2


def test_accept_takes_a_candidate_or_none_where_it_is_called_too(run):
    for kwargs in ({"candidate": None, "none": False}, {"candidate": "A", "none": True}):
        with pytest.raises(Refusal) as caught:
            accept_round(Run.open(run), 0, judgement=None, by="agent owner", **kwargs)
        assert caught.value.key == "bad-input" and "not both and not neither" in str(caught.value)


def test_a_next_round_agent_that_exists_already_is_not_overwritten(loop, run, tmp_path):
    drive(loop, run, tmp_path)
    write(run / "round-1" / "agent" / "agent.yaml", "name: someone-elses\n")
    done = loop("accept", run, "--round=0", "--candidate=A")
    assert done.code == 2 and done.key == "bad-input" and "round-1/agent" in done.err and "exists already" in done.err
    assert (run / "round-1" / "agent" / "agent.yaml").read_text(encoding="utf-8") == "name: someone-elses\n"
    assert not (run / "round-0" / "decision.json").exists()


def test_a_copy_that_fails_while_accepting_closes_nothing(loop, run, tmp_path, monkeypatch):
    from sai_loop import rounds

    drive(loop, run, tmp_path)

    def broken(source, target):
        target.mkdir(parents=True)
        raise OSError("disk full")
    monkeypatch.setattr(rounds, "copy_agent", broken)
    done = loop("accept", run, "--round=0", "--candidate=A")
    assert done.code == 2 and "disk full" in done.err
    assert not (run / "round-1").exists() and not (run / "round-0" / "decision.json").exists()
    monkeypatch.undo()
    assert loop("accept", run, "--round=0", "--candidate=A").code == 0


def test_an_init_that_fails_leaves_no_run_behind(loop, tmp_path, world, monkeypatch):
    def broken(source, target):
        target.mkdir(parents=True)
        raise OSError("disk full")
    monkeypatch.setattr(start_module, "copy_agent", broken)
    done = loop(*world.init_argv(tmp_path / "runs" / "broken"))
    assert done.code == 2 and "disk full" in done.err
    assert not (tmp_path / "runs" / "broken").exists()
    monkeypatch.undo()
    assert loop(*world.init_argv(tmp_path / "runs" / "broken")).code == 0


def test_an_init_into_an_existing_empty_folder_keeps_the_folder_when_it_fails(loop, tmp_path, world, monkeypatch):
    (tmp_path / "given").mkdir()
    monkeypatch.setattr(start_module, "copy_agent", lambda source, target: (_ for _ in ()).throw(OSError("disk full")))
    assert loop(*world.init_argv(tmp_path / "given")).code == 2
    assert (tmp_path / "given").is_dir()


def test_a_suite_that_stopped_being_json_is_refused_not_skipped(run, world):
    rules = Run.open(run).rules
    world.suite.write_text("{oops", encoding="utf-8")
    with pytest.raises(Refusal) as caught:
        build_protected(rules)
    assert caught.value.key == "frozen-changed" and "no longer JSON" in str(caught.value)


def test_more_changed_files_than_are_listed_are_counted(loop, run):
    make_card(loop, run)
    for number in range(13):
        write(candidate_agent(run) / "prompts" / f"p{number:02}.md", f"Note number {number}, kept short.\n")
    done = loop("scan-diff", run, "--round=0", "--candidate=A")
    assert done.code == 0 and "and 3 more" in done.out


def test_a_tasks_folder_that_is_a_file_has_no_tasks(tmp_path):
    (tmp_path / "f").write_text("x", encoding="utf-8")
    assert task_ids(tmp_path / "f") == [] and task_ids(tmp_path / "missing") == []


# git, the clock and text

def test_without_git_nothing_is_tracked(tmp_path, monkeypatch):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")
    monkeypatch.setattr(workspace.subprocess, "run", no_git)
    assert git_tracked(tmp_path / "anything") is False


def test_git_decides_what_it_would_track(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text("ignored/\n", encoding="utf-8")
    assert git_tracked(tmp_path / "a" / "b") is True and git_tracked(tmp_path / "ignored" / "run") is False
    (tmp_path / "afile").write_text("x", encoding="utf-8")
    assert git_tracked(tmp_path / "afile" / "run") is True


def test_the_clock_is_utc_iso_when_not_frozen(monkeypatch):
    monkeypatch.delenv("SAI_LOOP_NOW")
    assert len(now_iso()) == 20 and now_iso().endswith("Z") and now_iso()[10] == "T"


def test_atomic_write_leaves_no_temp_file(tmp_path):
    atomic_write(tmp_path / "a" / "b.txt", "one")
    atomic_write(tmp_path / "a" / "b.txt", "two")
    assert (tmp_path / "a" / "b.txt").read_text(encoding="utf-8") == "two" and [p.name for p in (tmp_path / "a").iterdir()] == ["b.txt"]


@pytest.mark.parametrize("value", [None, 5, "", "  ", "a\nb", "a\x00b", "x" * 11])
def test_check_text_refuses_what_is_not_one_short_line(value):
    with pytest.raises(Refusal) as caught:
        check_text(value, "thing", 10)
    assert caught.value.key == "text" and "thing" in str(caught.value)


def test_check_text_trims():
    assert check_text("  fine  ", "thing", 10) == "fine"


def test_rules_are_what_yaml_reads_back_after_an_owner_edit(run):
    data = read_yaml(run / "rules.yaml")
    data["surfaces"]["skill"] = ["skills/**", "extra/**"]
    (run / "rules.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    assert Run.open(run).rules.surfaces["skill"] == ["skills/**", "extra/**"]
