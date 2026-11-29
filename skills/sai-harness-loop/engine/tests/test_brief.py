"""brief: a standalone folder of COPIES for the experimenter, and nothing else.

The experimenter works in it (its working folder, with settings that deny the run's folder, the tasks' folders and the suite that
rules.yaml names, and the engine), so it cannot read what the run holds: the test and holdout tasks, rules.yaml, frozen/, the scans, the compare files, the ledger, the decisions. What it gets:
the round's agent, the dev tasks' instructions (no tests/, no solution/, no verifier, even for dev), the ETHOS, a log of decisions,
levers and hypotheses with no count or score, the Compass insights on dev trajectories and the review the team chose. The run's own
LOG.md no longer carries scores either. The probes of the review are tests: a file of the run given as insights, a score in a note,
a held-back task's sentence in a file the team supplied, a folder inside the run.
"""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

import pytest
from sai_loop.protect import HIDDEN_SPLITS, build_protected
from sai_loop.workspace import Run

from tests.helpers import candidate_agent, drive, make_card, read_json, read_yaml, sha256_of, summary_files, write

FORBIDDEN_NAMES = ("rules.yaml", "frozen", "compare-", "scan.json", "decision.json", "holdout.json", "ledger.jsonl", "final.",
                   "card.yaml", "round-1", "candidates", "controls")


def brief(loop, run, out, *extra, number=0):
    return loop("brief", run, f"--round={number}", f"--out={out}", *extra)


def files(root: Path) -> dict[str, bytes]:
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


# what is in it

def test_the_brief_is_a_standalone_folder_of_copies(loop, run, world, tmp_path):
    out = tmp_path / "brief"
    done = brief(loop, run, out)
    assert done.code == 0, done.err
    held = files(out)
    assert (out / "agent" / "agent.yaml").read_bytes() == (run / "round-0" / "agent" / "agent.yaml").read_bytes()
    assert held["ETHOS.md"] == (world.ethos / "ETHOS.md").read_bytes() if (world.ethos / "ETHOS.md").is_file() else "ETHOS.md" in held
    assert {name for name in held if name.startswith("dev-tasks/")} == {"dev-tasks/dev-001/instruction.md",
                                                                      "dev-tasks/dev-002/instruction.md"}
    assert held["dev-tasks/dev-001/instruction.md"] == (world.dev / "dev-001" / "instruction.md").read_bytes()
    assert "LOG.md" in held and "BRIEF.md" in held and ".claude/settings.json" in held
    assert not any(part in ("tests", "solution", "environment") for name in held for part in Path(name).parts)
    assert not any(name.endswith(("task.toml", "expected.json", "test.sh")) for name in held)
    assert all(not path.is_symlink() for path in out.rglob("*"))


def test_nothing_of_the_run_or_the_held_back_tasks_is_in_it(loop, run, world, tmp_path):
    out = tmp_path / "brief"
    assert brief(loop, run, out).code == 0
    protected = build_protected(Run.open(run).rules)
    for name, content in files(out).items():
        assert not [needle for needle in FORBIDDEN_NAMES if needle in name], name
        text = content.decode("utf-8", errors="ignore")
        assert protected.scan_text(text, splits=HIDDEN_SPLITS) == [], name
        assert str(run) not in text or name == ".claude/settings.json", name          # only the deny rules name the run's folder


def test_the_log_in_it_has_decisions_levers_and_hypotheses_and_no_numbers(loop, run, tmp_path):
    hypothesis = "Answers skip the policy id because the prompt never asks for it."
    assert make_card(loop, run, "A", hypothesis=hypothesis, change="Name the policy id in the prompt.").code == 0
    write(candidate_agent(run) / "prompts" / "n.md", "Name the policy id.\n")
    assert loop("scan-diff", run, "--round=0", "--candidate=A").code == 0
    files_ = summary_files(tmp_path)
    assert loop("compare", run, "--round=0", "--candidate=A", f"--baseline={files_['baseline']}", f"--against={files_['keep']}").code == 0
    assert loop("accept", run, "--round=0", "--candidate=A").code == 0
    assert loop("log", run, "--round=1", "--note=Dev answers still skip the id in long questions.").code == 0
    assert loop("log", run, "--round=1", "--note=Test pass rate rose to 67 percent.").code == 0
    out = tmp_path / "brief"
    done = brief(loop, run, out, number=1)
    assert done.code == 0, done.err
    log = (out / "LOG.md").read_text(encoding="utf-8")
    assert hypothesis in log and "candidate A" in log and "lever prompt" in log and "KEEP" in log and "kept" in log
    assert "Dev answers still skip the id in long questions." in log
    assert "67" not in log and "percent" not in log and "passes" not in log and " vs " not in log
    assert not re.search(r"\d", re.sub(r"[Rr]ound \d+", "", log)), log
    assert "1 note" in done.out and "number" in done.out                        # the note with a number was left out, and said


def test_the_runs_own_log_carries_no_scores(loop, run, tmp_path):
    drive(loop, run, tmp_path)
    assert loop("accept", run, "--round=0", "--candidate=A").code == 0
    log = (run / "LOG.md").read_text(encoding="utf-8")
    assert "compare A: KEEP\n" in log and "accepted A (compare KEEP)\n" in log
    assert "passes" not in log and " vs " not in log


def test_a_brief_for_a_candidate_has_its_card_and_its_copy_to_edit(loop, run, tmp_path):
    assert make_card(loop, run, "A", hypothesis="Naming the id helps.", change="One sentence in the prompt.").code == 0
    write(candidate_agent(run) / "prompts" / "seeded.md", "A change that was already made.\n")
    out = tmp_path / "brief-A"
    done = brief(loop, run, out, "--candidate=A")
    assert done.code == 0, done.err
    assert (out / "agent" / "prompts" / "seeded.md").is_file()
    card = (out / "CARD.md").read_text(encoding="utf-8")
    assert "lever: prompt" in card and "Naming the id helps." in card and "One sentence in the prompt." in card
    assert "agent.yaml#system_prompt" in card and "prompts/**" in card                      # where it may edit
    assert "compare" not in card and "scan" not in card.lower()


# what is refused

def test_a_file_that_lies_in_the_run_is_refused_and_nothing_is_made(loop, run, tmp_path):
    drive(loop, run, tmp_path)
    for given in ("--insights", "--review"):
        for inside in (run / "round-0" / "compare-A.md", run / "rules.yaml", run / "LOG.md", run / "frozen" / "rules.json"):
            out = tmp_path / "b"
            done = brief(loop, run, out, f"{given}={inside}")
            assert done.code == 2 and done.key == "brief-source" and not out.exists(), (given, inside)


@pytest.mark.parametrize("name", ["rules.yaml", "compare-A.md", "compare-A.json", "scan.json", "decision.json", "holdout.json", "final.md",
                                  "ledger.jsonl", "LOG.md", "card.yaml", "controls.json", "controls-1.json"])
def test_a_copy_of_a_file_of_the_run_is_refused_by_its_name(loop, run, tmp_path, name):
    copy = write(tmp_path / "elsewhere" / name, "a copy made outside the run\n")
    out = tmp_path / "b"
    done = brief(loop, run, out, f"--review={copy}")
    assert done.code == 2 and done.key == "brief-source" and not out.exists()


def test_a_file_with_the_content_of_a_held_back_task_is_refused_and_nothing_is_made(loop, run, world, tmp_path):
    sentence = (world.test / "test-001" / "instruction.md").read_text(encoding="utf-8").splitlines()[0]
    insights = write(tmp_path / "insights.yml", f"- id: i1\n  evidence: {sentence}\n")
    out = tmp_path / "b"
    done = brief(loop, run, out, f"--insights={insights}")
    assert done.code == 2 and done.key == "leak" and "insights.yml" in done.err and not out.exists()
    expected = json.loads((world.holdout / "hold-001" / "tests" / "expected.json").read_text(encoding="utf-8"))
    first = next(value for value in expected.values() if isinstance(value, str) and len(value) >= 8)
    review = write(tmp_path / "review.md", f"The agent should say: {first}\n")
    done = brief(loop, run, out, f"--review={review}")
    assert done.code == 2 and done.key == "leak" and not out.exists()


def test_a_held_back_task_id_in_a_file_name_is_refused(loop, run, tmp_path):
    insights = write(tmp_path / "test-001.yml", "- id: i1\n")
    done = brief(loop, run, tmp_path / "b", f"--insights={insights}")
    assert done.code == 2 and done.key == "leak" and not (tmp_path / "b").exists()


def test_the_folder_must_be_outside_the_run_new_and_out_of_git(loop, run, tmp_path):
    inside = brief(loop, run, run / "brief")
    assert inside.code == 2 and inside.key == "brief-source" and not (run / "brief").exists()
    held = tmp_path / "held"
    write(held / "something.txt", "here already\n")
    assert brief(loop, run, held).key == "folder-not-empty"
    (tmp_path / "repo").mkdir()
    import subprocess
    subprocess.run(["git", "init", "-q", str(tmp_path / "repo")], check=True)
    assert brief(loop, run, tmp_path / "repo" / "brief").key == "folder-tracked"


def test_a_round_that_is_closed_or_a_frozen_item_that_changed_gets_no_brief(loop, run, world, tmp_path):
    assert loop("accept", run, "--round=0", "--none").code == 0
    done = brief(loop, run, tmp_path / "b0", number=0)
    assert done.code == 2 and done.key == "round-closed" and not (tmp_path / "b0").exists()
    write(world.dev / "dev-001" / "instruction.md", "Changed after the run was made.\n")
    done = brief(loop, run, tmp_path / "b1", number=1)
    assert done.code == 2 and done.key == "frozen-changed" and not (tmp_path / "b1").exists()


def test_a_candidate_without_a_card_gets_no_brief(loop, run, tmp_path):
    done = brief(loop, run, tmp_path / "b", "--candidate=Z")
    assert done.code == 2 and done.key == "no-card" and not (tmp_path / "b").exists()


# the settings the experimenter runs with

def denied(settings, path, *, folder=True):
    """Whether the deny rules name `path` for reading, writing and naming in a command."""
    deny = settings["permissions"]["deny"]
    pattern = f"/{path}/**" if folder else f"/{path}"
    return f"Read({pattern})" in deny and f"Edit({pattern})" in deny and f"Bash(*{path}*)" in deny


def test_the_settings_in_the_brief_deny_the_run_and_the_engine(loop, run, tmp_path):
    out = tmp_path / "brief"
    assert brief(loop, run, out).code == 0
    settings = json.loads((out / ".claude" / "settings.json").read_text(encoding="utf-8"))
    deny = settings["permissions"]["deny"]
    root = str(Path(run).resolve())
    assert f"Read(/{root}/**)" in deny and f"Edit(/{root}/**)" in deny and f"Bash(*{root}*)" in deny and "Bash(*sai-loop*)" in deny
    assert "ask" not in settings["permissions"]


def test_the_settings_in_the_brief_deny_the_tasks_folders_and_the_suite_as_well_as_the_run(loop, run, world, tmp_path):
    """The test and holdout tasks (and the dev tasks' tests and solutions) live outside the run, at the paths rules.yaml holds: a rule
    that names only the run's folder leaves them one `cat` away."""
    out = tmp_path / "brief"
    assert brief(loop, run, out).code == 0
    settings = json.loads((out / ".claude" / "settings.json").read_text(encoding="utf-8"))
    rules = read_yaml(run / "rules.yaml")
    for split, folder in (("dev", world.dev), ("test", world.test), ("holdout", world.holdout)):
        assert denied(settings, rules["tasks"][split]["path"]), split
        assert denied(settings, os.path.realpath(folder)), split
    assert denied(settings, rules["suite"]["path"], folder=False) and denied(settings, os.path.realpath(world.suite), folder=False)
    assert denied(settings, str(Path(run).resolve()))


def test_a_run_without_a_holdout_denies_no_holdout_folder(loop, world, tmp_path):
    made = tmp_path / "runs" / "no-holdout"
    assert loop(*world.init_argv(made, holdout=False)).code == 0
    out = tmp_path / "brief"
    assert brief(loop, made, out).code == 0
    deny = json.loads((out / ".claude" / "settings.json").read_text(encoding="utf-8"))["permissions"]["deny"]
    assert not any(str(world.holdout) in rule for rule in deny)
    assert any(str(world.test) in rule for rule in deny) and any(str(world.dev) in rule for rule in deny)


def test_a_folder_given_by_a_link_is_denied_under_both_names(loop, run, tmp_path):
    from dataclasses import replace

    from sai_loop.brief import withheld
    from sai_loop.rules import Item, TasksItem
    real = tmp_path / "real-tasks"
    real.mkdir()
    link = tmp_path / "linked-tasks"
    link.symlink_to(real)
    rules = Run.open(run).rules
    changed = replace(rules, tasks={**rules.tasks, "test": TasksItem(str(link), "0" * 64, 1)},
                      suites=(Item(str(tmp_path / "linked-suite.json"), "0" * 64),))
    folders, files = withheld(changed)
    assert str(link) in folders and os.path.realpath(real) in folders
    assert str(tmp_path / "linked-suite.json") in files
    assert [folders.count(folder) for folder in folders] == [1] * len(folders)


def test_the_shipped_settings_are_what_the_engine_writes_and_ask_for_a_person():
    from sai_loop.brief import experimenter_settings, orchestrator_settings
    references = Path(__file__).resolve().parents[2] / "references"
    expected = experimenter_settings("/RUN_FOLDER", ["/DEV_TASKS_FOLDER", "/TEST_TASKS_FOLDER", "/HOLDOUT_TASKS_FOLDER"], ["/SUITE_FILE"])
    assert json.loads((references / "settings-experimenter.json").read_text(encoding="utf-8")) == expected
    shipped = json.loads((references / "settings-orchestrator.json").read_text(encoding="utf-8"))
    assert shipped == orchestrator_settings()
    ask = shipped["permissions"]["ask"]
    for word in ("sai-loop accept", "sai-loop holdout", "sai-loop rescope", "--approved", "--by-judgement", "--endpoint-cleared",
                 "--attempts-override", "--without-controls", "--controls-floor", "--early"):
        assert any(word in rule for rule in ask), word
    for command in ("compare", "controls", "final"):
        assert f"Bash(*sai-loop {command}*--again*)" in ask, command


# who decided

@pytest.mark.strict_roles
@pytest.mark.parametrize("command", ["accept", "holdout", "rescope"])
def test_the_person_s_steps_take_a_role_and_refuse_one_that_is_not_a_line(loop, run, command):
    base = {"accept": ["accept", run, "--round=0", "--none"], "holdout": ["holdout", run, "--early=the test"],
            "rescope": ["rescope", run, "--lever", "tool=no", "--reason=the test"]}[command]
    done = loop(*base, "--by=")
    assert done.code == 2 and done.key == "text"
    done = loop(*base, "--by=two\nlines")
    assert done.code == 2 and done.key == "text"


@pytest.mark.strict_roles
def test_a_role_is_recorded_in_the_decision_the_holdout_and_the_rules_history(loop, run, tmp_path):
    assert loop("rescope", run, "--lever", "tool=no", "--reason=the test", "--by=agent owner").code == 0
    history = [json.loads(line) for line in (run / "frozen" / "rules-history.jsonl").read_text(encoding="utf-8").splitlines()]
    assert history[-1]["by"] == "agent owner" and history[0].get("by") is None
    assert loop("accept", run, "--round=0", "--none", "--by=agent owner").code == 0
    assert read_json(run / "round-0" / "decision.json")["by"] == "agent owner"
    assert loop("accept", run, "--round=1", "--none", "--by=second owner").code == 0
    assert read_json(run / "round-1" / "decision.json")["by"] == "second owner"
    assert loop("holdout", run, "--early=the test", "--by=holdout owner").code == 0
    assert read_json(run / "holdout.json")["reads"][0]["by"] == "holdout owner"
    from sai_loop import ledger
    decisions = [e for e in ledger.entries(Run.open(run)) if e["kind"] == "decision"]
    assert [e["by"] for e in decisions] == ["agent owner", "second owner"]
    assert sha256_of(run / "round-0" / "decision.json")
    assert shutil.which("git") is not None
