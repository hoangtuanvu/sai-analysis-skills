"""card: a candidate's pre-registration, written before it is measured: one lever, one hypothesis, the evidence it rests on."""
from __future__ import annotations

import pytest
import yaml
from sai_loop.hashing import tree_sha256
from sai_loop.rules import LEVERS

from tests.helpers import CHANGE, HYPOTHESIS, NOW, make_card, read_yaml, write

card = make_card


def test_a_card_is_written_and_the_candidate_agent_seeded(loop, run):
    done = card(loop, run)
    assert done.code == 0, done.err
    folder = run / "round-0" / "candidates" / "A"
    assert read_yaml(folder / "card.yaml") == {
        "schema": "sai-loop/card/1", "round": 0, "candidate": "A", "lever": "prompt", "hypothesis": HYPOTHESIS,
        "change": CHANGE, "evidence": [{"kind": "compass", "ref": "insight-3"}], "approved": False, "created": NOW}
    assert tree_sha256(folder / "agent") == tree_sha256(run / "round-0" / "agent")
    assert "round-0/candidates/A/card.yaml" in done.out and "scan-diff" in done.out


def test_a_seeded_agent_that_exists_is_left_as_it_is(loop, run):
    write(run / "round-0" / "candidates" / "A" / "agent" / "agent.yaml", "name: built-before-the-card\n")
    assert card(loop, run).code == 0
    assert (run / "round-0" / "candidates" / "A" / "agent" / "agent.yaml").read_text(encoding="utf-8") == \
        "name: built-before-the-card\n"


def test_the_card_is_logged(loop, run):
    card(loop, run)
    assert f"- {NOW} [round 0] card A (lever prompt): {HYPOTHESIS}\n" in (run / "LOG.md").read_text(encoding="utf-8")


def test_evidence_of_each_kind_and_refs_that_hold_colons(loop, run):
    done = card(loop, run, evidence=("compass:insight-3", "review:r-2#finding-1", "trace:abc123", "eval:round-0/dev:t1"))
    assert done.code == 0, done.err
    got = read_yaml(run / "round-0" / "candidates" / "A" / "card.yaml")["evidence"]
    assert got == [{"kind": "compass", "ref": "insight-3"}, {"kind": "review", "ref": "r-2#finding-1"},
                   {"kind": "trace", "ref": "abc123"}, {"kind": "eval", "ref": "round-0/dev:t1"}]


@pytest.mark.parametrize("bad", ["foo", "bogus:x", "trace:", ":x", "trace:has space", "trace:" + "x" * 201])
def test_evidence_is_kind_and_ref(loop, run, bad):
    done = card(loop, run, evidence=("compass:ok", bad))
    assert done.code == 2 and done.key == "evidence" and "KIND:REF" in done.err
    assert not (run / "round-0" / "candidates" / "A").exists()


@pytest.mark.parametrize("lever", LEVERS)
def test_every_lever_may_be_named(loop, run, lever):
    done = card(loop, run, lever=lever, approved=lever == "model")
    assert done.code == 0, done.err
    assert read_yaml(run / "round-0" / "candidates" / "A" / "card.yaml")["lever"] == lever


@pytest.mark.parametrize("levers", [["prompt", "skill"], ["prompt,skill"], ["prompt+skill"], ["prompt skill"]])
def test_a_card_names_exactly_one_lever(loop, run, levers):
    done = card(loop, run, levers=levers)
    assert done.code == 2 and done.key == "one-lever" and "one lever" in done.err
    assert not (run / "round-0" / "candidates" / "A").exists()


def test_an_unknown_lever_is_refused_with_the_list(loop, run):
    done = card(loop, run, lever="memory")
    assert done.code == 2 and done.key == "unknown-lever" and "prompt, tool, routing" in done.err


def test_a_lever_outside_the_change_scope_is_refused(loop, run):
    assert loop("rescope", run, "--lever", "skill=no", "--reason", "Skills are out of scope here.").code == 0
    done = card(loop, run, lever="skill")
    assert done.code == 2 and done.key == "lever-off" and "off in rules.yaml" in done.err and "skill" in done.err
    assert card(loop, run, lever="prompt").code == 0


def test_the_model_lever_needs_a_human_approval(loop, run):
    done = card(loop, run, lever="model")
    assert done.code == 2 and done.key == "lever-approval" and "--approved" in done.err
    assert card(loop, run, lever="model", approved=True).code == 0
    assert read_yaml(run / "round-0" / "candidates" / "A" / "card.yaml")["approved"] is True


@pytest.mark.parametrize("hypothesis", ["", "  ", "two\nlines", "x" * 601])
def test_the_hypothesis_is_one_short_line(loop, run, hypothesis):
    done = card(loop, run, hypothesis=hypothesis)
    assert done.code == 2 and done.key == "text" and "hypothesis" in done.err and "600" in done.err


def test_a_hypothesis_of_600_characters_is_accepted(loop, run):
    assert card(loop, run, hypothesis="x" * 600).code == 0


@pytest.mark.parametrize("change", ["", "two\nlines", "x" * 1201])
def test_the_change_is_one_short_line(loop, run, change):
    done = card(loop, run, change=change)
    assert done.code == 2 and done.key == "text" and "change" in done.err


@pytest.mark.parametrize("name", ["../x", "a/b", "", ".hidden", "-lead", "x" * 41, "white space", "a\\b"])
def test_a_candidate_name_is_a_plain_word(loop, run, name):
    done = card(loop, run, name=name)
    assert done.code == 2 and done.key == "candidate-name" and "candidate name" in done.err


@pytest.mark.parametrize("name", ["A", "short-prompt", "b2.v1", "x" * 40, "7"])
def test_good_candidate_names(loop, run, name):
    assert card(loop, run, name=name).code == 0


def test_a_round_holds_at_most_the_candidates_the_budget_allows(loop, run):
    assert card(loop, run, "A").code == 0 and card(loop, run, "B", lever="skill").code == 0
    done = card(loop, run, "C", lever="tool")
    assert done.code == 2 and done.key == "candidates-full" and "2 candidates" in done.err and not (run / "round-0" / "candidates" / "C").exists()


def test_a_name_is_used_once_in_a_round(loop, run):
    assert card(loop, run).code == 0
    done = card(loop, run, lever="skill")
    assert done.code == 2 and done.key == "card-exists" and "already has a card" in done.err
    assert read_yaml(run / "round-0" / "candidates" / "A" / "card.yaml")["lever"] == "prompt"


@pytest.mark.parametrize("round_", [-1, 6, 7])
def test_a_round_outside_the_budget_is_refused(loop, run, round_):
    done = card(loop, run, round_=round_)
    assert done.code == 2 and done.key == "bad-input" and "rounds 0 to 5" in done.err


def test_a_round_whose_agent_does_not_exist_yet_is_refused(loop, run):
    done = card(loop, run, round_=1)
    assert done.code == 2 and done.key == "no-round-agent" and "round-1/agent" in done.err and "accept" in done.err


def test_a_hypothesis_that_holds_a_held_back_task_is_refused_without_repeating_it(loop, run):
    done = card(loop, run, hypothesis="Fixes the refund window seen in test-001.")
    assert done.code == 2 and done.key == "leak" and "held-back" in done.err and "test-001" not in done.err
    done = card(loop, run, hypothesis="Say a refund within 14 days of delivery applies.")
    assert done.code == 2 and "expected-value" in done.err and "14 days" not in done.err
    done = card(loop, run, change="Mention hold-002 in the prompt.")
    assert done.code == 2 and "change" in done.err and "hold-002" not in done.err
    assert not (run / "round-0" / "candidates" / "A").exists()


def test_a_dev_task_may_be_named_in_a_card(loop, run):
    assert card(loop, run, hypothesis="The agent fails dev-001 because it never asks about the lid.").code == 0


def test_the_card_file_is_plain_yaml(loop, run):
    card(loop, run, hypothesis="A: colon, and 'quotes' and # hash")
    text = (run / "round-0" / "candidates" / "A" / "card.yaml").read_text(encoding="utf-8")
    assert yaml.safe_load(text)["hypothesis"] == "A: colon, and 'quotes' and # hash"


def test_a_candidate_named_like_a_held_back_task_is_refused(loop, run):
    done = card(loop, run, name="test-001")
    assert done.code == 2 and done.key == "leak" and "candidate name" in done.err
    assert not (run / "round-0" / "candidates" / "test-001").exists()


def test_evidence_that_names_a_held_back_task_is_refused(loop, run):
    done = card(loop, run, evidence=("compass:insight-3", "eval:round-0/test/test-001"))
    assert done.code == 2 and done.key == "leak" and "evidence" in done.err and "test-001" not in done.err
    assert card(loop, run, evidence=("eval:round-0/dev/dev-001",)).code == 0


def test_a_seed_that_fails_leaves_no_card_behind(loop, run, monkeypatch):
    from sai_loop import card as card_module

    def broken(source, target):
        (target).mkdir(parents=True)
        raise OSError("disk full")
    monkeypatch.setattr(card_module, "copy_agent", broken)
    done = card(loop, run)
    assert done.code == 2 and "disk full" in done.err
    assert not (run / "round-0" / "candidates" / "A").exists()
    monkeypatch.undo()
    assert card(loop, run).code == 0


def test_a_card_refuses_rules_that_were_edited_by_hand(loop, run):
    rules = (run / "rules.yaml").read_text(encoding="utf-8").replace("skill: 'yes'", "skill: 'no'")
    (run / "rules.yaml").write_text(rules, encoding="utf-8")
    done = card(loop, run, lever="prompt")
    assert done.code == 2 and done.key == "frozen-changed" and "rules" in done.err
    assert not (run / "round-0" / "candidates" / "A").exists()
