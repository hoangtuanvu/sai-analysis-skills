"""verify-frozen: the anti-Goodhart boundary. The tasks, their verifiers, the suite, the ethos and the baseline agent never
change during a run; a change is named, by the item and the files, and never by its content."""
from __future__ import annotations

import shutil

import pytest
from sai_loop.refusals import Refusal
from sai_loop.workspace import Run

from tests.helpers import write


def test_a_clean_run_is_frozen(loop, run):
    done = loop("verify-frozen", run)
    assert done.code == 0 and done.err == ""
    lines = done.out.splitlines()
    assert [line.split()[1] for line in lines[:-1]] == ["rules", "suite", "ethos", "tasks.dev", "tasks.test",
                                                        "tasks.holdout", "agent", "ledger"]
    assert all(line.startswith("ok") for line in lines[:-1]) and lines[-1] == "verify-frozen: ok"


def test_a_changed_expected_value_in_the_test_tasks_is_named(loop, run, world):
    path = world.test / "test-001" / "tests" / "expected.json"
    path.write_text(path.read_text(encoding="utf-8").replace("14 days", "30 days"), encoding="utf-8")
    done = loop("verify-frozen", run)
    assert done.code == 1
    assert "changed tasks.test: modified test-001/tests/expected.json" in done.out
    assert "30 days" not in done.out and "14 days" not in done.out
    assert done.out.splitlines()[-1] == "verify-frozen: 1 changed"


def test_an_added_and_a_removed_task_file_are_named(loop, run, world):
    write(world.dev / "dev-003" / "instruction.md", "A new dev task slipped in after the run began, with enough words.")
    (world.dev / "dev-001" / "task.toml").unlink()
    done = loop("verify-frozen", run)
    assert done.code == 1
    assert "added dev-003/instruction.md" in done.out and "removed dev-001/task.toml" in done.out


def test_a_changed_suite_ethos_or_holdout_is_named(loop, run, world):
    world.suite.write_text(world.suite.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    world.ethos.write_text("a looser ethos\n", encoding="utf-8")
    write(world.holdout / "hold-001" / "tests" / "expected.json", "{}")
    done = loop("verify-frozen", run)
    assert done.code == 1
    assert "changed suite" in done.out and "changed ethos" in done.out and "changed tasks.holdout" in done.out
    assert done.out.splitlines()[-1] == "verify-frozen: 3 changed"


def test_a_moved_folder_is_missing_not_changed(loop, run, world, tmp_path):
    shutil.move(str(world.test), str(tmp_path / "moved"))
    world.suite.unlink()
    done = loop("verify-frozen", run)
    assert done.code == 1
    assert "missing tasks.test" in done.out and "missing suite" in done.out


def test_the_baseline_copy_in_the_run_is_frozen_but_the_source_agent_may_move_on(loop, run, world):
    write(world.agent / "skills" / "later" / "SKILL.md", "Work the team did after the run began.")
    assert loop("verify-frozen", run).code == 0
    write(run / "round-0" / "agent" / "prompts" / "extra.md", "an edit of the baseline")
    done = loop("verify-frozen", run)
    assert done.code == 1 and "changed agent: added prompts/extra.md" in done.out


def test_a_tampered_record_is_reported_as_such(loop, run, world):
    record = run / "frozen" / "tasks-test.tsv"
    record.write_text(record.read_text(encoding="utf-8").replace("test-001", "test-009"), encoding="utf-8")
    write(world.test / "test-002" / "task.toml", "changed")
    done = loop("verify-frozen", run)
    assert done.code == 1 and "changed tasks.test" in done.out and "record" in done.out


def test_a_list_of_many_files_is_cut_with_a_count(loop, run, world):
    for number in range(30):
        write(world.dev / "dev-001" / "extra" / f"f{number:02}.txt", str(number))
    done = loop("verify-frozen", run)
    assert done.code == 1 and "and 10 more" in done.out


def test_changes_are_never_shown_as_content(loop, run, world):
    write(world.test / "test-003" / "tests" / "expected.json", '{"required": ["a brand new secret answer"]}')
    done = loop("verify-frozen", run)
    assert "secret answer" not in done.out and "secret answer" not in done.err


def test_a_folder_that_is_not_a_run_is_refused(loop, tmp_path):
    done = loop("verify-frozen", tmp_path)
    assert done.code == 2 and done.key == "not-a-run" and "sai-loop init" in done.err


def test_other_commands_refuse_a_changed_frozen_item_before_they_work(run, world):
    from sai_loop.frozen import require_frozen
    require_frozen(Run.open(run))
    write(world.test / "test-001" / "tests" / "expected.json", "{}")
    with pytest.raises(Refusal) as caught:
        require_frozen(Run.open(run))
    assert caught.value.key == "frozen-changed" and "tasks.test" in str(caught.value)
    assert "restore" in str(caught.value)


def edit_rules(run, change):
    import yaml
    data = yaml.safe_load((run / "rules.yaml").read_text(encoding="utf-8"))
    change(data)
    (run / "rules.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def test_nothing_in_rules_yaml_may_be_edited_by_hand_the_scope_and_the_surfaces_included(loop, run):
    edit_rules(run, lambda d: (d["change_scope"].update(skill="no"), d["surfaces"].update(prompt=["prompts/**"])))
    done = loop("verify-frozen", run)
    assert done.code == 1 and "changed rules: change_scope.skill; surfaces.prompt" in done.out
    edit_rules(run, lambda d: (d["change_scope"].update(skill="yes"), d["surfaces"].update(
        prompt=["agent.yaml#system_prompt", "prompts/**"]), d["attempts"].update(test=1)))
    done = loop("verify-frozen", run)
    assert done.code == 1 and "changed rules: attempts.test" in done.out
    edit_rules(run, lambda d: (d["attempts"].update(test=2), d["budget"].update(rounds=9, stop_after_no_keep=5)))
    done = loop("verify-frozen", run)
    assert "changed rules: budget.rounds; budget.stop_after_no_keep" in done.out


def test_each_other_part_of_the_rules_is_frozen(loop, run):
    original = (run / "rules.yaml").read_text(encoding="utf-8")
    for change, named in ((lambda d: d.update(keep_split="dev"), "keep_split"),
                          (lambda d: d.update(keep_rule="KEEP anything"), "keep_rule"),
                          (lambda d: d["tasks"]["test"].update(sha256="0" * 64), "tasks.test.sha256"),
                          (lambda d: d["suite"].update(sha256="0" * 64), "suite.sha256"),
                          (lambda d: d.update(ethos=None), "ethos"),
                          (lambda d: d["change_scope"].update(model="yes"), "change_scope.model"),
                          (lambda d: d["surfaces"].update(skill=["**"]), "surfaces.skill")):
        edit_rules(run, change)
        done = loop("verify-frozen", run)
        assert done.code == 1 and f"changed rules: {named}" in done.out, named
        (run / "rules.yaml").write_text(original, encoding="utf-8")
    assert loop("verify-frozen", run).code == 0


def test_a_rules_file_written_again_in_another_style_is_the_same_rules(loop, run):
    edit_rules(run, lambda d: None)
    assert loop("verify-frozen", run).code == 0


def test_a_missing_record_of_the_rules_is_said(loop, run):
    (run / "frozen" / "rules.json").unlink()
    done = loop("verify-frozen", run)
    assert done.code == 1 and "changed rules (its record in frozen/rules.json is not there" in done.out


def test_the_other_commands_refuse_changed_rules(loop, run):
    from tests.helpers import make_card
    assert make_card(loop, run).code == 0
    edit_rules(run, lambda d: d["attempts"].update(test=1))
    done = loop("status", run)
    assert done.code == 0                                    # status only reads
    done = make_card(loop, run, "B", lever="skill")          # a card is held to the scope that was sealed
    assert done.code == 2 and done.key == "frozen-changed" and "rules" in done.err
    for command in (("scan-diff", "--round=0", "--candidate=A"), ("accept", "--round=0", "--none"),
                    ("holdout", "--early", "a reason"), ("rescope", "--lever", "tool=no", "--reason", "a reason")):
        done = loop(command[0], run, *command[1:])
        assert done.code == 2 and done.key == "frozen-changed" and "rules" in done.err, command


def test_rules_json_and_rules_yaml_edited_together_are_caught_by_the_history(loop, run):
    import json
    import yaml
    sealed = json.loads((run / "frozen" / "rules.json").read_text(encoding="utf-8"))
    sealed["attempts"]["test"] = 1
    (run / "frozen" / "rules.json").write_text(json.dumps(sealed, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    data = yaml.safe_load((run / "rules.yaml").read_text(encoding="utf-8"))
    data["attempts"]["test"] = 1
    (run / "rules.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    done = loop("verify-frozen", run)
    assert done.code == 1 and "changed rules (" in done.out and "is not the one its history ends with" in done.out


def test_a_missing_or_broken_history_is_said(loop, run):
    history = run / "frozen" / "rules-history.jsonl"
    entry = history.read_text(encoding="utf-8")
    history.unlink()
    done = loop("verify-frozen", run)
    assert done.code == 1 and "its history in frozen/rules-history.jsonl is not there" in done.out
    history.write_text("{oops\n", encoding="utf-8")
    assert "can't be read" in loop("verify-frozen", run).out
    history.write_text(entry.replace('"n": 0', '"n": 5'), encoding="utf-8")
    assert "is broken at entry 0" in loop("verify-frozen", run).out
