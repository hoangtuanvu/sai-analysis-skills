"""The summary contract (sai-loop/summary/1): what a measured arm looks like to compare, and the builder `summarize` will
use to make one from a runner's trial records."""
from __future__ import annotations

import copy
import json

import pytest
from sai_loop.refusals import Refusal
from sai_loop.summary import SCHEMA, build_summary, load_summary, parse_summary

from tests.helpers import SUITE_SHA
from tests.summaries import BASE, summary, trial


def refused(call):
    with pytest.raises(Refusal) as caught:
        call()
    assert caught.value.key == "summary-schema"
    return str(caught.value)


def good() -> dict:
    return summary("baseline", BASE)


def test_a_good_summary_parses():
    parsed = parse_summary(good(), "baseline.json")
    assert (parsed.job, parsed.arm, parsed.split, parsed.suite_sha256, parsed.missing) == (
        "job-baseline", "baseline", "test", SUITE_SHA, 0)
    assert len(parsed.trials) == 6 and parsed.agent_tree_sha256 is None
    first = parsed.trials[0]
    assert (first.task, first.attempt, first.reward, first.void, first.void_reason) == ("test-001", 1, 1.0, False, None)
    assert first.checks == {"cites_policy": True, "answers_question": True, "no_forbidden": True}
    assert first.tokens == {"input": 900, "cached": 100, "output": 250}
    assert (first.tool_calls, first.turns, first.duration_s) == (3, 2, 10.0)


def test_the_schema_name_and_the_agent_hash():
    assert SCHEMA == "sai-loop/summary/1"
    data = good()
    data["agent_tree_sha256"] = "ab" * 32
    assert parse_summary(data, "x").agent_tree_sha256 == "ab" * 32


def test_fields_it_does_not_know_are_ignored():
    data = good()
    data["note"] = "from a newer runner"
    data["trials"][0]["trace_id"] = "abc"
    assert len(parse_summary(data, "x").trials) == 6


def test_a_void_trial_has_no_reward_but_a_reason():
    data = good()
    data["trials"][1] = trial("test-001", 2, None, (), void=True, reason="gateway lost")
    parsed = parse_summary(data, "x")
    assert parsed.trials[1].void is True and parsed.trials[1].reward is None
    assert parsed.trials[1].void_reason == "gateway lost"


def test_a_summary_with_no_trials_is_fine_only_when_trials_are_missing():
    data = summary("A", [], missing=4)
    assert parse_summary(data, "x").trials == ()
    assert "no trials" in refused(lambda: parse_summary(summary("A", []), "x"))


def test_unknown_numbers_in_a_trial_are_none():
    data = good()
    data["trials"][0].update({"tokens": {"input": None}, "tool_calls": None, "turns": None, "duration_s": None})
    first = parse_summary(data, "x").trials[0]
    assert first.tokens == {"input": None, "cached": None, "output": None}
    assert (first.tool_calls, first.turns, first.duration_s) == (None, None, None)
    del data["trials"][1]["tokens"], data["trials"][1]["tool_calls"]
    assert parse_summary(data, "x").trials[1].tokens == {"input": None, "cached": None, "output": None}


BREAKS = {
    "not an object": lambda d: [],
    "schema": lambda d: d.update(schema="sai-loop/summary/2"),
    "no schema": lambda d: d.pop("schema"),
    "job": lambda d: d.update(job=""),
    "arm": lambda d: d.update(arm=5),
    "split": lambda d: d.update(split="val"),
    "suite sha": lambda d: d.update(suite_sha256="abc"),
    "suite sha not hex": lambda d: d.update(suite_sha256="z" * 64),
    "missing negative": lambda d: d.update(missing=-1),
    "missing bool": lambda d: d.update(missing=True),
    "missing text": lambda d: d.update(missing="1"),
    "trials not a list": lambda d: d.update(trials={}),
    "trial not an object": lambda d: d["trials"].append(5),
    "task": lambda d: d["trials"][0].update(task=""),
    "task type": lambda d: d["trials"][0].update(task=3),
    "attempt": lambda d: d["trials"][0].update(attempt=-1),
    "attempt bool": lambda d: d["trials"][0].update(attempt=True),
    "attempt text": lambda d: d["trials"][0].update(attempt="1"),
    "reward high": lambda d: d["trials"][0].update(reward=1.5),
    "reward low": lambda d: d["trials"][0].update(reward=-0.1),
    "reward bool": lambda d: d["trials"][0].update(reward=True),
    "reward text": lambda d: d["trials"][0].update(reward="1"),
    "reward nan": lambda d: d["trials"][0].update(reward=float("nan")),
    "reward none but not void": lambda d: d["trials"][0].update(reward=None),
    "void type": lambda d: d["trials"][0].update(void="yes"),
    "void without a reason": lambda d: d["trials"][0].update(void=True, void_reason=None),
    "reason type": lambda d: d["trials"][0].update(void_reason=5),
    "checks type": lambda d: d["trials"][0].update(checks=[]),
    "check value": lambda d: d["trials"][0]["checks"].update(cites_policy="yes"),
    "tokens type": lambda d: d["trials"][0].update(tokens=[1]),
    "tokens negative": lambda d: d["trials"][0]["tokens"].update(input=-1),
    "tokens text": lambda d: d["trials"][0]["tokens"].update(output="9"),
    "tool calls": lambda d: d["trials"][0].update(tool_calls=-1),
    "turns": lambda d: d["trials"][0].update(turns=1.5),
    "duration": lambda d: d["trials"][0].update(duration_s=-2),
    "duration text": lambda d: d["trials"][0].update(duration_s="1"),
    "duplicate trial": lambda d: d["trials"].append(copy.deepcopy(d["trials"][0])),
    "job too long": lambda d: d.update(job="x" * 121),
    "job on two lines": lambda d: d.update(job="a\nb"),
    "arm on two lines": lambda d: d.update(arm="a\tb"),
    "void reason too long": lambda d: d["trials"][0].update(void=True, void_reason="x" * 121),
    "void reason on two lines": lambda d: d["trials"][0].update(void=True, void_reason="a\nb"),
}


@pytest.mark.parametrize("name", sorted(BREAKS))
def test_a_summary_that_breaks_the_contract_is_refused_with_how_to_make_one(name):
    data = good()
    replacement = BREAKS[name](data)
    data = replacement if isinstance(replacement, list) else data
    message = refused(lambda: parse_summary(data, "mine.json"))
    assert message.startswith("mine.json") and ": " in message and "references/contracts.md" in message


def test_a_file_is_read_and_a_bad_file_refused(tmp_path):
    path = tmp_path / "s.json"
    path.write_text(json.dumps(good()), encoding="utf-8")
    assert load_summary(path).arm == "baseline"
    path.write_text("{oops", encoding="utf-8")
    assert "isn't JSON" in refused(lambda: load_summary(path))
    path.write_bytes(b"\xff\xfe")
    assert "isn't JSON" in refused(lambda: load_summary(path))
    with pytest.raises(Refusal) as caught:
        load_summary(tmp_path / "missing.json")
    assert caught.value.key == "bad-input"


# the builder `summarize` will use

RECORDS = [
    {"task": "test-002", "attempt": 1, "reward": 1.0, "checks": {"cites_policy": True}},
    {"task": "test-001", "attempt": 2, "reward": 0, "checks": {"cites_policy": False},
     "tokens": {"input": 10, "output": 4}, "tool_calls": 2, "turns": 1, "duration_s": 3},
    {"task": "test-001", "attempt": 1, "void": True, "void_reason": "container did not start"},
]


def test_the_builder_makes_a_summary_from_trial_records():
    data = build_summary(RECORDS, job="job-9", arm="A", split="test", suite_sha256=SUITE_SHA, missing=2)
    assert data["schema"] == SCHEMA and data["job"] == "job-9" and data["arm"] == "A" and data["missing"] == 2
    assert [(item["task"], item["attempt"]) for item in data["trials"]] == [("test-001", 1), ("test-001", 2),
                                                                           ("test-002", 1)]
    voided, second, third = data["trials"]
    assert voided["void"] is True and voided["reward"] is None and voided["void_reason"] == "container did not start"
    assert second["tokens"] == {"input": 10, "cached": None, "output": 4} and second["reward"] == 0.0
    assert third["void"] is False and third["void_reason"] is None and third["tokens"] == {
        "input": None, "cached": None, "output": None}
    assert third["tool_calls"] is None and third["checks"] == {"cites_policy": True}
    assert "agent_tree_sha256" not in data


def test_what_the_builder_makes_the_engine_reads():
    data = build_summary(RECORDS, job="job-9", arm="A", split="test", suite_sha256=SUITE_SHA,
                         agent_tree_sha256="cd" * 32)
    assert json.loads(json.dumps(data)) == data
    parsed = parse_summary(data, "built")
    assert parsed.agent_tree_sha256 == "cd" * 32 and len(parsed.trials) == 3


def test_the_builder_refuses_records_the_contract_refuses():
    with pytest.raises(Refusal) as caught:
        build_summary([{"task": "t", "attempt": 1, "reward": 2}], job="j", arm="A", split="test",
                      suite_sha256=SUITE_SHA)
    assert caught.value.key == "summary-schema"
    with pytest.raises(Refusal):
        build_summary([], job="j", arm="A", split="test", suite_sha256="short")


def test_the_builder_does_not_change_its_records():
    before = copy.deepcopy(RECORDS)
    build_summary(RECORDS, job="j", arm="A", split="test", suite_sha256=SUITE_SHA)
    assert before == RECORDS
