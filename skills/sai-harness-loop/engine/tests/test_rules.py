"""rules.yaml: what a run reads back, and what it refuses to read."""
from __future__ import annotations

import pytest
import yaml
from sai_loop.refusals import Refusal
from sai_loop.rules import load_rules, parse_attempts, parse_tasks
from sai_loop.workspace import Run


def broken(run, change):
    data = yaml.safe_load((run / "rules.yaml").read_text(encoding="utf-8"))
    change(data)
    (run / "rules.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")


def refused(call):
    with pytest.raises(Refusal) as caught:
        call()
    return caught.value


def test_a_folder_that_is_not_a_run_is_refused(tmp_path):
    error = refused(lambda: Run.open(tmp_path))
    assert error.key == "not-a-run" and "sai-loop init" in str(error)


@pytest.mark.parametrize("name,change", [
    ("schema", lambda d: d.update(schema="sai-loop/rules/2")),
    ("created", lambda d: d.pop("created")),
    ("suite", lambda d: d.update(suite="x")),
    ("suite sha", lambda d: d["suite"].pop("sha256")),
    ("suite list of one", lambda d: d.update(suite=[d["suite"]])),
    ("suite list entry", lambda d: d.update(suite=[d["suite"], "x"])),
    ("no dev", lambda d: d["tasks"].pop("dev")),
    ("tasks not a mapping", lambda d: d.update(tasks=[])),
    ("task count", lambda d: d["tasks"]["test"].update(tasks=-1)),
    ("rounds", lambda d: d["budget"].update(rounds=0)),
    ("rounds bool", lambda d: d["budget"].update(rounds=True)),
    ("budget", lambda d: d.pop("budget")),
    ("attempts", lambda d: d["attempts"].pop("test")),
    ("scope value", lambda d: d["change_scope"].update(skill="maybe")),
    ("scope not a mapping", lambda d: d.update(change_scope=[])),
    ("surfaces lever", lambda d: d.update(surfaces={"memory": ["x"]})),
    ("surfaces pattern", lambda d: d.update(surfaces={"prompt": [1]})),
    ("surfaces not a mapping", lambda d: d.update(surfaces=[])),
    ("keep rule", lambda d: d.update(keep_rule="")),
    ("alpha zero", lambda d: d.update(alpha=0)),
    ("alpha too high", lambda d: d.update(alpha=0.9)),
    ("alpha text", lambda d: d.update(alpha="0.05")),
    ("alpha bool", lambda d: d.update(alpha=True)),
    ("alpha missing", lambda d: d.pop("alpha")),
    ("min judged zero", lambda d: d.update(min_judged_tasks=0)),
    ("min judged missing", lambda d: d.pop("min_judged_tasks")),
])
def test_rules_that_cannot_be_read_are_refused_with_what_to_do(run, name, change):
    broken(run, change)
    error = refused(lambda: Run.open(run))
    assert error.key == "rules-unreadable" and "restore it from your copy" in str(error), name


def test_rules_that_are_not_yaml_are_refused(run):
    (run / "rules.yaml").write_text("schema: [unclosed\n", encoding="utf-8")
    assert refused(lambda: load_rules(run)).key == "rules-unreadable"
    (run / "rules.yaml").write_bytes(b"\xff\xfe\x00")
    assert refused(lambda: load_rules(run)).key == "rules-unreadable"
    (run / "rules.yaml").write_text("- a list\n", encoding="utf-8")
    assert refused(lambda: load_rules(run)).key == "rules-unreadable"


def test_a_run_may_set_its_own_surfaces_and_scope(run):
    broken(run, lambda d: (d["surfaces"].update(prompt=["src/prompts/**"]), d["change_scope"].update(tool="no")))
    rules = load_rules(run)
    assert rules.surfaces["prompt"] == ["src/prompts/**"] and rules.surfaces["skill"] == ["skills/**"]
    assert rules.change_scope["tool"] == "no"


def test_a_rules_file_without_surfaces_uses_the_defaults(run):
    broken(run, lambda d: d.pop("surfaces"))
    assert load_rules(run).surfaces["prompt"] == ["agent.yaml#system_prompt", "prompts/**"]


def test_parse_tasks():
    assert parse_tasks(["dev=a", "test=b"]) == {"dev": __import__("pathlib").Path("a"),
                                                 "test": __import__("pathlib").Path("b")}
    for bad in (["dev"], ["=a"], ["dev="], ["val=a"], ["dev=a", "dev=b"]):
        assert refused(lambda bad=bad: parse_tasks(bad)).key == "bad-tasks"


def test_parse_attempts():
    assert parse_attempts("dev=1,test=2, holdout=3") == {"dev": 1, "test": 2, "holdout": 3}
    assert parse_attempts("test=4") == {"test": 4}
    for bad in ("", "dev", "dev=x", "dev=0", "dev=1,dev=2", "val=1", "=1"):
        assert refused(lambda bad=bad: parse_attempts(bad)).key == "bad-input"
