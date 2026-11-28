"""init: the run's folder, rules.yaml (what is frozen, the budget, the scope, the keep rule), LOG.md, the frozen records and
the baseline agent's copy; and what init refuses, each refusal saying what to do instead."""
from __future__ import annotations

import subprocess

import pytest
import yaml
from sai_loop import __version__
from sai_loop.hashing import tree_sha256
from sai_loop.refusals import Refusal
from sai_loop.rules import DEFAULT_SURFACES, KEEP_RULE_TEXT, LEVERS, load_rules
from sai_loop.start import init_run

from tests.helpers import NOW, SUITE_SHA, read_yaml, sha256_of, write


def refused(key, call):
    with pytest.raises(Refusal) as caught:
        call()
    assert caught.value.key == key
    return str(caught.value)


def init(world, run, **over):
    args = {"suite": world.suite, "tasks": {"dev": world.dev, "test": world.test, "holdout": world.holdout},
            "agent": world.agent, "ethos": world.ethos}
    args.update(over)
    return init_run(run, **args)


def test_init_writes_rules_yaml(run, world):
    rules = read_yaml(run / "rules.yaml")
    assert rules["schema"] == "sai-loop/rules/1" and rules["created"] == NOW and rules["engine"] == __version__
    assert rules["suite"] == {"path": str(world.suite), "sha256": SUITE_SHA}
    assert rules["ethos"] == {"path": str(world.ethos), "sha256": sha256_of(world.ethos)}
    assert rules["agent"] == {"path": str(world.agent), "sha256": tree_sha256(world.agent)}
    assert rules["tasks"] == {"dev": {"path": str(world.dev), "sha256": tree_sha256(world.dev), "tasks": 2},
                              "test": {"path": str(world.test), "sha256": tree_sha256(world.test), "tasks": 3},
                              "holdout": {"path": str(world.holdout), "sha256": tree_sha256(world.holdout),
                                          "tasks": 2}}
    assert rules["budget"] == {"rounds": 6, "candidates": 2, "stop_after_no_keep": 2}
    assert rules["attempts"] == {"dev": 1, "test": 2, "holdout": 3}
    assert rules["keep_split"] == "test"
    assert rules["change_scope"] == {"prompt": "yes", "tool": "yes", "routing": "yes", "skill": "yes",
                                     "middleware": "yes", "context": "yes", "model": "with-approval"}
    assert rules["surfaces"] == DEFAULT_SURFACES
    assert " ".join(rules["keep_rule"].split()) == " ".join(KEEP_RULE_TEXT.split())


def test_the_levers_and_their_default_surfaces():
    assert LEVERS == ("prompt", "tool", "routing", "skill", "middleware", "model", "context")
    assert DEFAULT_SURFACES == {
        "prompt": ["agent.yaml#system_prompt", "prompts/**"],
        "tool": ["tools.yaml", "tools/**"],
        "routing": ["agent.yaml#subagents", "routing.yaml"],
        "skill": ["skills/**"],
        "middleware": ["middleware.py", "middleware/**"],
        "model": ["agent.yaml#model"],
        "context": ["agent.yaml#context", "context.yaml"],
    }


def test_rules_yaml_loads_back_as_what_init_wrote(run, world):
    rules = load_rules(run)
    assert rules.rounds == 6 and rules.candidates == 2 and rules.stop_after_no_keep == 2
    assert rules.suite_sha256 == SUITE_SHA and rules.tasks["test"].count == 3 and rules.keep_split == "test"
    assert rules.change_scope["model"] == "with-approval" and rules.change_scope["prompt"] == "yes"
    assert list(rules.tasks) == ["dev", "test", "holdout"]


def test_rules_yaml_read_by_a_person_who_writes_yes_unquoted(run):
    text = (run / "rules.yaml").read_text(encoding="utf-8").replace("prompt: 'yes'", "prompt: yes")
    text = text.replace("tool: 'yes'", "tool: no")
    (run / "rules.yaml").write_text(text, encoding="utf-8")
    scope = load_rules(run).change_scope
    assert scope["prompt"] == "yes" and scope["tool"] == "no"


def test_the_frozen_records_are_the_preimages_of_the_hashes(run):
    rules = read_yaml(run / "rules.yaml")
    for split in ("dev", "test", "holdout"):
        assert sha256_of(run / "frozen" / f"tasks-{split}.tsv") == rules["tasks"][split]["sha256"]
    assert sha256_of(run / "frozen" / "agent.tsv") == rules["agent"]["sha256"]
    assert "test-001/tests/expected.json\t" in (run / "frozen" / "tasks-test.tsv").read_text(encoding="utf-8")


def test_the_log_opens_without_a_held_back_task(run):
    log = (run / "LOG.md").read_text(encoding="utf-8")
    assert log.startswith("# Run log") and f"{NOW} [round 0] init" in log
    assert "6 rounds" in log and "2 candidates" in log
    assert not [word for word in ("test-001", "test-002", "hold-001", "case-test", "POL-114") if word in log]


def test_the_baseline_agent_is_copied_whole_but_for_what_a_file_manager_leaves(tmp_path, world):
    write(world.agent / "__pycache__" / "m.cpython-312.pyc", "x")
    write(world.agent / ".DS_Store", "x")
    init(world, tmp_path / "runs" / "a")
    copy = tmp_path / "runs" / "a" / "round-0" / "agent"
    assert (copy / "agent.yaml").is_file() and (copy / "skills" / "clause-quote" / "SKILL.md").is_file()
    assert (copy / "__pycache__" / "m.cpython-312.pyc").is_file() and not (copy / ".DS_Store").exists()
    assert tree_sha256(copy) == tree_sha256(world.agent)


def test_the_options_set_the_budget_and_the_attempts(tmp_path, world):
    rules = init(world, tmp_path / "runs" / "b", rounds=4, candidates=1, stop_after_no_keep=3,
                 attempts={"test": 3, "holdout": 5})
    assert (rules.rounds, rules.candidates, rules.stop_after_no_keep) == (4, 1, 3)
    assert rules.attempts == {"dev": 1, "test": 3, "holdout": 5}


def test_a_run_without_a_holdout(tmp_path, world):
    rules = init(world, tmp_path / "runs" / "c", tasks={"dev": world.dev, "test": world.test})
    assert list(rules.tasks) == ["dev", "test"] and rules.ethos is not None and rules.attempts == {"dev": 1, "test": 4}
    assert "ethos" in read_yaml(tmp_path / "runs" / "c" / "rules.yaml")


@pytest.mark.parametrize("problem", [{"rounds": 0}, {"rounds": 51}, {"candidates": 0}, {"candidates": 5},
                                     {"stop_after_no_keep": 0}, {"attempts": {"test": 0}},
                                     {"attempts": {"other": 1}}])
def test_the_budget_is_refused_when_it_cannot_work(tmp_path, world, problem):
    message = refused("bad-input", lambda: init(world, tmp_path / "runs" / "d", **problem))
    assert ": " in message
    assert not (tmp_path / "runs" / "d").exists()


def test_attempts_for_a_split_the_run_does_not_have_are_refused(tmp_path, world):
    message = refused("bad-input", lambda: init(world, tmp_path / "runs" / "d", attempts={"holdout": 1},
                                                tasks={"dev": world.dev, "test": world.test}))
    assert "holdout" in message


def test_a_folder_that_is_not_empty_is_refused(tmp_path, world):
    (tmp_path / "full").mkdir()
    write(tmp_path / "full" / "a.txt", "a")
    message = refused("folder-not-empty", lambda: init(world, tmp_path / "full"))
    assert "choose a new folder" in message
    file = write(tmp_path / "afile", "x")
    refused("folder-not-empty", lambda: init(world, file))


def test_an_empty_existing_folder_is_fine(tmp_path, world):
    (tmp_path / "empty").mkdir()
    init(world, tmp_path / "empty")
    assert (tmp_path / "empty" / "rules.yaml").is_file()


def test_a_folder_git_would_track_is_refused_unless_ignored(tmp_path, world):
    subprocess.run(["git", "init", "-q", str(tmp_path / "repo")], check=True)
    message = refused("folder-tracked", lambda: init(world, tmp_path / "repo" / "runs" / "a"))
    assert "add it to .gitignore" in message
    write(tmp_path / "repo" / ".gitignore", "runs/\n")
    init(world, tmp_path / "repo" / "runs" / "a")
    assert (tmp_path / "repo" / "runs" / "a" / "rules.yaml").is_file()


@pytest.mark.parametrize("inside", ["agent", "dev", "test", "holdout"])
def test_a_run_inside_a_frozen_folder_is_refused(tmp_path, world, inside):
    base = getattr(world, inside)
    message = refused("run-inside", lambda: init(world, base / "run"))
    assert "outside it" in message


def test_overlapping_task_folders_are_refused(tmp_path, world):
    refused("split-overlap", lambda: init(world, tmp_path / "r", tasks={"dev": world.dev, "test": world.dev}))
    write(world.test / "nested" / "n-001" / "instruction.md", "A task inside another split's folder, with words enough.")
    message = refused("split-overlap", lambda: init(world, tmp_path / "r", tasks={"dev": world.test,
                                                                                  "test": world.test / "nested"}))
    assert "one is inside the other" in message


def test_a_task_in_two_splits_is_refused(tmp_path, world):
    twin = world.root / "other" / "test"
    write(twin / "dev-001" / "instruction.md", "A twin of a dev task, with words enough to be a task of its own.")
    message = refused("split-overlap", lambda: init(world, tmp_path / "r", tasks={"dev": world.dev, "test": twin}))
    assert "dev-001" in message and "one split" in message


def test_a_folder_without_tasks_is_refused(tmp_path, world):
    (world.root / "none").mkdir()
    message = refused("no-tasks", lambda: init(world, tmp_path / "r", tasks={"dev": world.dev, "test": world.root / "none"}))
    assert "instruction.md" in message
    refused("no-tasks", lambda: init(world, tmp_path / "r", tasks={"dev": world.dev, "test": world.root / "missing"}))


def test_the_tasks_of_a_run_need_a_dev_and_a_test_split(tmp_path, world):
    refused("bad-tasks", lambda: init(world, tmp_path / "r", tasks={"test": world.test}))
    refused("bad-tasks", lambda: init(world, tmp_path / "r", tasks={"dev": world.dev}))
    refused("bad-tasks", lambda: init(world, tmp_path / "r", tasks={"dev": world.dev, "test": world.test,
                                                                    "val": world.holdout}))


def test_a_symlink_in_the_agent_folder_is_refused(tmp_path, world):
    (world.agent / "skills" / "linked").symlink_to(world.test)
    message = refused("symlink", lambda: init(world, tmp_path / "r"))
    assert "skills/linked" in message and "real" in message


def test_an_unreadable_suite_is_refused(tmp_path, world):
    world.suite.write_text("{not json", encoding="utf-8")
    refused("bad-input", lambda: init(world, tmp_path / "r"))
    world.suite.write_text("[1, 2]", encoding="utf-8")
    refused("bad-input", lambda: init(world, tmp_path / "r"))
    refused("bad-input", lambda: init(world, tmp_path / "r", suite=world.root / "missing.json"))


def test_a_missing_ethos_or_agent_is_refused(tmp_path, world):
    refused("bad-input", lambda: init(world, tmp_path / "r", ethos=world.root / "missing.md"))
    refused("bad-input", lambda: init(world, tmp_path / "r", agent=world.root / "missing"))
    refused("bad-input", lambda: init(world, tmp_path / "r", agent=world.suite))


def test_an_expected_json_that_is_not_json_is_refused(tmp_path, world):
    write(world.test / "test-001" / "tests" / "expected.json", "{oops")
    message = refused("bad-input", lambda: init(world, tmp_path / "r"))
    assert "test-001/tests/expected.json" in message and ": " in message


def test_a_refused_init_writes_nothing(tmp_path, world):
    refused("no-tasks", lambda: init(world, tmp_path / "r", tasks={"dev": world.dev, "test": world.root / "missing"}))
    assert not (tmp_path / "r").exists()


# the command line

def test_init_on_the_command_line(loop, tmp_path, world):
    done = loop(*world.init_argv(tmp_path / "runs" / "cli"))
    assert done.code == 0 and done.err == ""
    assert "made" in done.out and "rules.yaml" in done.out and "round-0/agent" in done.out
    assert "sai-loop status" in done.out


def test_init_options_on_the_command_line(loop, tmp_path, world):
    done = loop(*world.init_argv(tmp_path / "runs" / "cli", extra=("--rounds", "3", "--candidates", "1",
                                                                  "--stop-after-no-keep", "1", "--attempts",
                                                                  "dev=2,test=4,holdout=6")))
    assert done.code == 0, done.err
    rules = read_yaml(tmp_path / "runs" / "cli" / "rules.yaml")
    assert rules["budget"] == {"rounds": 3, "candidates": 1, "stop_after_no_keep": 1}
    assert rules["attempts"] == {"dev": 2, "test": 4, "holdout": 6}


@pytest.mark.parametrize("tasks", [["--tasks", "dev"], ["--tasks", "=x"], ["--tasks", "dev="],
                                   ["--tasks", "dev=a", "--tasks", "dev=b"]])
def test_a_malformed_tasks_option_is_refused_with_the_way_to_write_it(loop, tmp_path, world, tasks):
    argv = ["init", str(tmp_path / "r"), "--suite", str(world.suite), *tasks, "--tasks", f"test={world.test}",
            "--agent", str(world.agent)]
    done = loop(*argv)
    assert done.code == 2 and "split=folder" in done.err and not (tmp_path / "r").exists()


@pytest.mark.parametrize("attempts", ["dev", "dev=x", "dev=1,dev=2", "test=0", "=1", "dev=1;test=2"])
def test_a_malformed_attempts_option_is_refused(loop, tmp_path, world, attempts):
    done = loop(*world.init_argv(tmp_path / "r", extra=("--attempts", attempts)))
    assert done.code == 2 and "attempts" in done.err


def test_a_refusal_exits_2_and_says_what_to_do(loop, tmp_path, world):
    write(tmp_path / "x" / "a.txt", "a")
    done = loop(*world.init_argv(tmp_path / "x"))
    assert done.code == 2 and done.err.startswith("error: ") and "choose a new folder" in done.err and done.out == ""


def test_init_leaves_the_frozen_inputs_untouched(loop, tmp_path, world):
    before = (tree_sha256(world.dev), tree_sha256(world.test), tree_sha256(world.holdout), tree_sha256(world.agent),
              sha256_of(world.suite), sha256_of(world.ethos))
    assert loop(*world.init_argv(tmp_path / "runs" / "keep")).code == 0
    after = (tree_sha256(world.dev), tree_sha256(world.test), tree_sha256(world.holdout), tree_sha256(world.agent),
             sha256_of(world.suite), sha256_of(world.ethos))
    assert before == after


def test_rules_yaml_is_plain_yaml_a_person_can_read(run):
    text = (run / "rules.yaml").read_text(encoding="utf-8")
    assert yaml.safe_load(text)["schema"] == "sai-loop/rules/1"
    assert "keep_rule: |" in text and "\n  KEEP" in text
