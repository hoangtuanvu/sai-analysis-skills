"""The person's steps record who took them: `--by ROLE` is required on accept, holdout and rescope, and on a compare that is given
--again (a second measurement of a candidate is the person's call: a candidate measured again until it is kept is likelier kept by
chance). A role is one line, such as "agent owner", never a name. These tests see the requirement as a person does: the loop
fixture gives them no role of its own (strict_roles)."""
from __future__ import annotations

import json

import pytest
from sai_loop import ledger
from sai_loop.refusals import Refusal
from sai_loop.rescope import rescope_run
from sai_loop.rounds import accept_round, record_holdout
from sai_loop.workspace import Run

from tests.helpers import drive, read_json, read_yaml, summary_files

pytestmark = pytest.mark.strict_roles


def again(run, tmp_path, *extra):
    files = summary_files(tmp_path)
    return ["compare", run, "--round=0", "--candidate=A", f"--baseline={files['baseline']}", f"--against={files['keep']}",
            "--again=the first run lost a trial", *extra]


STEPS = {"accept": lambda run: ["accept", run, "--round=0", "--none"],
         "holdout": lambda run: ["holdout", run, "--early=the test"],
         "rescope": lambda run: ["rescope", run, "--lever", "tool=no", "--reason=the test"]}


@pytest.mark.parametrize("command", sorted(STEPS))
def test_a_step_of_the_person_is_refused_without_a_role_and_changes_nothing(loop, run, command):
    done = loop(*STEPS[command](run))
    assert done.code == 2 and "--by" in done.err and "required" in done.err
    assert not (run / "round-0" / "decision.json").exists() and not (run / "holdout.json").exists()
    assert read_yaml(run / "rules.yaml")["change_scope"]["tool"] == "yes"
    assert [entry["kind"] for entry in ledger.entries(Run.open(run))] == ["init"]


@pytest.mark.parametrize("command", sorted(STEPS))
def test_with_a_role_the_step_is_taken_and_the_role_is_kept(loop, run, command):
    assert loop(*STEPS[command](run), "--by=agent owner").code == 0
    kept = {"accept": lambda: read_json(run / "round-0" / "decision.json")["by"],
            "holdout": lambda: read_json(run / "holdout.json")["reads"][0]["by"],
            "rescope": lambda: json.loads((run / "frozen" / "rules-history.jsonl").read_text(encoding="utf-8").splitlines()[-1])["by"]}
    assert kept[command]() == "agent owner"


@pytest.mark.parametrize("command", sorted(STEPS))
def test_the_functions_refuse_a_missing_role_too(run, command):
    opened = Run.open(run)
    calls = {"accept": lambda: accept_round(opened, 0, candidate=None, none=True, judgement=None),
             "holdout": lambda: record_holdout(opened, again=None, early="the test"),
             "rescope": lambda: rescope_run(opened, levers={"tool": "no"}, surfaces={}, reason="the test")}
    with pytest.raises(Refusal) as caught:
        calls[command]()
    assert caught.value.key == "bad-input" and "--by" in str(caught.value) and "a role, never a name" in str(caught.value)


def test_a_first_compare_needs_no_role(loop, run, tmp_path):
    drive(loop, run, tmp_path)
    record = read_json(run / "round-0" / "compare-A.json")
    assert record["decision"] == "KEEP" and record["again"] is None and record["by"] is None


def test_a_second_compare_needs_a_role_and_changes_nothing_without_one(loop, run, tmp_path):
    drive(loop, run, tmp_path)
    before = (run / "round-0" / "compare-A.json").read_bytes()
    done = loop(*again(run, tmp_path))
    assert done.code == 2 and done.key == "bad-input" and "--by" in done.err and "--again" in done.err
    assert (run / "round-0" / "compare-A.json").read_bytes() == before and not (run / "round-0" / "compare-A-1.json").exists()
    assert len([entry for entry in ledger.entries(Run.open(run)) if entry["kind"] == "compare"]) == 1


def test_a_second_compare_with_a_role_keeps_the_first_and_records_the_role_everywhere(loop, run, tmp_path):
    drive(loop, run, tmp_path)
    done = loop(*again(run, tmp_path, "--by=agent owner"))
    assert done.code == 0, done.err
    record = read_json(run / "round-0" / "compare-A.json")
    assert record["again"] == "the first run lost a trial" and record["by"] == "agent owner"
    assert read_json(run / "round-0" / "compare-A-1.json")["by"] is None
    entry = ledger.latest(Run.open(run), "compare", round=0, candidate="A")
    assert entry["by"] == "agent owner" and entry["again"] == "the first run lost a trial"
    assert "compare A: KEEP; again: the first run lost a trial; by agent owner" in (run / "LOG.md").read_text(encoding="utf-8")


def test_a_role_may_be_given_to_a_first_compare_and_is_kept(loop, run, tmp_path):
    drive(loop, run, tmp_path, outcome=None)
    files = summary_files(tmp_path)
    done = loop("compare", run, "--round=0", "--candidate=A", f"--baseline={files['baseline']}", f"--against={files['keep']}",
                "--by=agent owner")
    assert done.code == 0, done.err
    assert read_json(run / "round-0" / "compare-A.json")["by"] == "agent owner"


@pytest.mark.parametrize("role", ["", "two\nlines", "x" * 121])
def test_a_role_is_one_short_line(loop, run, tmp_path, role):
    drive(loop, run, tmp_path)
    done = loop(*again(run, tmp_path, f"--by={role}"))
    assert done.code == 2 and done.key == "text" and "--by" in done.err
