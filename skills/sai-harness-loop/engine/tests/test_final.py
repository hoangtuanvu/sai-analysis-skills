"""final: the final agent against the baseline on the holdout, once. It describes and decides nothing: no KEEP or DROP, the same
statistics as compare, written to final.json and final.md, and refused before the holdout's read was recorded and a second time
without a reason."""
from __future__ import annotations

import json

import pytest
from sai_loop.hashing import tree_sha256

from tests.helpers import NOW, read_json
from tests.summaries import ALL, summary, trial

REASON = "The first report was made from a job that lost half its trials."


def holdout_trials(passes_first, passes_second=None):
    """Two holdout tasks, two attempts each: task one passes `passes_first` of its attempts, task two `passes_second`."""
    second = passes_first if passes_second is None else passes_second
    rows = []
    for task, passes in (("hold-001", passes_first), ("hold-002", second)):
        for attempt in (1, 2):
            ok = attempt <= passes
            rows.append(trial(task, attempt, 1.0 if ok else 0.0, ALL if ok else (), tokens=(900, 100, 250),
                              tool_calls=4, turns=3, duration_s=10.0))
    return rows


def put(tmp_path, name, data):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def final(loop, run, baseline, final_summary, *extra):
    return loop("final", run, f"--baseline={baseline}", f"--final={final_summary}", *extra)


def stop_and_read(loop, run):
    for number in (0, 1):
        assert loop("accept", run, f"--round={number}", "--none").code == 0
    assert loop("holdout", run).code == 0


@pytest.fixture
def stopped(loop, run, tmp_path):
    stop_and_read(loop, run)
    base = put(tmp_path, "base", summary("baseline", holdout_trials(1), split="holdout"))
    best = put(tmp_path, "best", summary("final", holdout_trials(2, 1), split="holdout"))
    return run, base, best


def test_the_report_is_written_and_decides_nothing(loop, stopped):
    run, base, best = stopped
    done = final(loop, run, base, best)
    assert done.code == 0, done.err
    assert "wrote final.json and final.md" in done.out and "no verdict" in done.out
    record = read_json(run / "final.json")
    assert record["schema"] == "sai-loop/final/1" and record["n"] == 1 and record["at"] == NOW and record["reason"] is None
    assert record["split"] == "holdout" and record["holdout_read"] == 1 and record["final_round"] == 2
    assert record["baseline_tree_sha256"] == tree_sha256(run / "round-0" / "agent")
    assert record["final_agent_tree_sha256"] == tree_sha256(run / "round-2" / "agent")
    assert "decision" not in record and "KEEP" not in json.dumps(record) and "DROP" not in json.dumps(record)
    text = (run / "final.md").read_text(encoding="utf-8")
    assert "KEEP" not in text and "DROP" not in text and "no verdict" in text and "never show it to the experimenter" in text


def test_it_holds_the_same_statistics_as_compare(loop, stopped):
    run, base, best = stopped
    final(loop, run, base, best)
    arms = read_json(run / "final.json")["arms"]
    assert arms["baseline"]["arm"] == "baseline" and arms["final"]["arm"] == "final"
    assert arms["baseline"]["stats"]["passes"] == 2 and arms["final"]["stats"]["passes"] == 3
    assert set(arms["final"]["stats"]) == {"trials", "void", "passes", "pass_rate", "wilson95", "checks", "per_check", "per_task",
                                           "k", "pass_at_k", "pass_pow_k", "medians"}
    text = (run / "final.md").read_text(encoding="utf-8")
    for row in ("| passes | 2 | 3 | +1 |", "Wilson 95 % interval", "pass@k", "pass^k", "median tool calls"):
        assert row in text


def test_the_differences_and_the_tasks(loop, stopped):
    run, base, best = stopped
    final(loop, run, base, best)
    record = read_json(run / "final.json")
    assert record["differences"]["passes"] == 1 and record["differences"]["pass_rate"] == 0.25
    assert record["differences"]["medians"]["input"] == 0
    assert record["tasks"] == {"hold-001": {"baseline": 1, "final": 2, "of": 2}, "hold-002": {"baseline": 1, "final": 1, "of": 2}}
    assert record["task_changes"] == {"better": 1, "worse": 0, "same": 1}


def test_a_worse_final_agent_is_reported_not_judged(loop, run, tmp_path):
    stop_and_read(loop, run)
    base = put(tmp_path, "base", summary("baseline", holdout_trials(2), split="holdout"))
    worse = put(tmp_path, "worse", summary("final", holdout_trials(0), split="holdout"))
    done = final(loop, run, base, worse)
    assert done.code == 0 and read_json(run / "final.json")["task_changes"] == {"better": 0, "worse": 2, "same": 0}
    assert "KEEP" not in done.out and "DROP" not in done.out


def test_it_is_logged_without_a_number(loop, stopped):
    run, base, best = stopped
    final(loop, run, base, best)
    log = (run / "LOG.md").read_text(encoding="utf-8")
    assert f"- {NOW} [round 2] final report 1 written (final.md): descriptive, no verdict\n" in log
    assert "hold-001" not in log


# once

def test_the_holdout_must_have_been_read_first(loop, run, tmp_path):
    base = put(tmp_path, "base", summary("baseline", holdout_trials(1), split="holdout"))
    done = final(loop, run, base, base)
    assert done.code == 2 and done.key == "final-before-holdout" and "sai-loop holdout" in done.err
    assert not (run / "final.json").exists()


def test_a_run_without_a_holdout_refuses(loop, tmp_path, world):
    folder = tmp_path / "runs" / "none"
    assert loop(*world.init_argv(folder, holdout=False)).code == 0
    base = put(tmp_path, "base", summary("baseline", holdout_trials(1), split="holdout"))
    done = final(loop, folder, base, base)
    assert done.code == 2 and done.key == "holdout-none"


def test_a_second_report_needs_a_reason_and_keeps_the_first(loop, stopped, tmp_path):
    run, base, best = stopped
    assert final(loop, run, base, best).code == 0
    first = (run / "final.json").read_text(encoding="utf-8")
    done = final(loop, run, base, best)
    assert done.code == 2 and done.key == "final-done" and NOW in done.err and "--again" in done.err
    assert (run / "final.json").read_text(encoding="utf-8") == first
    done = final(loop, run, base, best, "--again", REASON)
    assert done.code == 0, done.err
    assert (run / "final-1.json").read_text(encoding="utf-8") == first and (run / "final-1.md").is_file()
    second = read_json(run / "final.json")
    assert second["n"] == 2 and second["reason"] == REASON
    assert not (run / "final-2.json").exists()


def test_a_third_report_keeps_both_earlier_ones(loop, stopped):
    run, base, best = stopped
    final(loop, run, base, best)
    final(loop, run, base, best, "--again", REASON)
    final(loop, run, base, best, "--again", "A third look, after the summaries were corrected.")
    assert [path.name for path in sorted(run.glob("final*.json"))] == ["final-1.json", "final-2.json", "final.json"]
    assert read_json(run / "final.json")["n"] == 3 and read_json(run / "final-2.json")["n"] == 2


@pytest.mark.parametrize("reason", ["", "two\nlines", "x" * 601])
def test_the_reason_is_one_short_line(loop, stopped, reason):
    run, base, best = stopped
    final(loop, run, base, best)
    done = final(loop, run, base, best, f"--again={reason}")
    assert done.code == 2 and done.key == "text"


def test_the_reason_may_not_hold_a_held_back_task(loop, stopped):
    run, base, best = stopped
    final(loop, run, base, best)
    done = final(loop, run, base, best, "--again", "test-001 was misread the first time.")
    assert done.code == 2 and done.key == "leak"


# what it reads

@pytest.mark.parametrize("split", ["dev", "test"])
def test_a_summary_of_another_split_is_refused(loop, stopped, tmp_path, split):
    run, base, _ = stopped
    other = put(tmp_path, "other", summary("final", holdout_trials(2), split=split))
    done = final(loop, run, base, other)
    assert done.code == 2 and done.key == "final-split" and split in done.err and "holdout" in done.err


def test_a_summary_of_another_suite_is_refused(loop, stopped, tmp_path):
    run, base, _ = stopped
    other = put(tmp_path, "other", summary("final", holdout_trials(2), split="holdout", suite_sha256="0" * 64))
    done = final(loop, run, base, other)
    assert done.code == 2 and done.key == "suite-mismatch" and "other.json" in done.err


def test_a_bad_summary_is_refused(loop, stopped, tmp_path):
    run, base, _ = stopped
    done = final(loop, run, base, put(tmp_path, "bad", {"schema": "other"}))
    assert done.code == 2 and done.key == "summary-schema"


def test_the_agents_measured_are_those_the_holdout_read_recorded(loop, stopped, tmp_path):
    run, _, _ = stopped
    base = put(tmp_path, "b", summary("baseline", holdout_trials(1), split="holdout",
                                      agent_tree_sha256=tree_sha256(run / "round-0" / "agent")))
    best = put(tmp_path, "f", summary("final", holdout_trials(2), split="holdout",
                                      agent_tree_sha256=tree_sha256(run / "round-2" / "agent")))
    done = final(loop, run, base, best)
    assert done.code == 0 and "unchecked" not in done.out
    wrong = put(tmp_path, "w", summary("final", holdout_trials(2), split="holdout", agent_tree_sha256="0" * 64))
    done = final(loop, run, base, wrong, "--again", REASON)
    assert done.code == 2 and done.key == "summary-agent" and "w.json" in done.err and "final agent" in done.err
    done = final(loop, run, wrong, best, "--again", REASON)
    assert done.code == 2 and done.key == "summary-agent" and "baseline agent" in done.err


def test_a_changed_frozen_item_stops_it(loop, stopped, world):
    from tests.helpers import write
    run, base, best = stopped
    write(world.holdout / "hold-001" / "tests" / "expected.json", "{}")
    done = final(loop, run, base, best)
    assert done.code == 2 and done.key == "frozen-changed" and not (run / "final.json").exists()


# an incomplete measurement does not spend the report

def test_void_trials_refuse_the_report_and_spend_nothing(loop, stopped, tmp_path):
    run, base, best = stopped
    rows = holdout_trials(2)
    rows[0] = trial("hold-001", 1, None, (), void=True, reason="gateway lost")
    done = final(loop, run, base, put(tmp_path, "void", summary("final", rows, split="holdout")))
    assert done.code == 2 and done.key == "final-incomplete" and "1 void" in done.err and "not spent" in done.err
    assert not (run / "final.json").exists()
    assert final(loop, run, base, best).code == 0                  # no --again was needed


def test_missing_trials_and_unequal_attempts_refuse_it_too(loop, stopped, tmp_path):
    run, base, _ = stopped
    short = put(tmp_path, "short", summary("final", holdout_trials(2)[:3], split="holdout", missing=1))
    assert final(loop, run, base, short).key == "final-incomplete"
    more = put(tmp_path, "more", summary("final", [*holdout_trials(2), trial("hold-001", 3, 1.0, ALL)], split="holdout"))
    done = final(loop, run, base, more)
    assert done.code == 2 and done.key == "final-incomplete" and "attempts" in done.err
    assert not (run / "final.json").exists()


# unjudged

def test_unjudged_tasks_are_left_out_and_said(loop, tmp_path, world):
    from tests.test_unjudged import harbor_suite
    sha = harbor_suite(world, flagged=("hold-002",))
    folder = tmp_path / "runs" / "flagged"
    assert loop(*world.init_argv(folder)).code == 0
    stop_and_read(loop, folder)
    base = put(tmp_path, "b", summary("baseline", holdout_trials(1), split="holdout", suite_sha256=sha))
    best = put(tmp_path, "f", summary("final", holdout_trials(2, 0), split="holdout", suite_sha256=sha))
    done = final(loop, folder, base, best)
    assert done.code == 0, done.err
    assert "unjudged: 1 task; read their replies" in done.out
    record = read_json(folder / "final.json")
    assert record["unjudged"] == {"tasks": ["hold-002"], "trials": {"baseline": 2, "final": 2}}
    assert record["arms"]["final"]["stats"]["passes"] == 2 and list(record["tasks"]) == ["hold-001"]
    assert "## Unjudged" in (folder / "final.md").read_text(encoding="utf-8")


def test_where_every_task_is_unjudged_there_is_nothing_to_report(loop, tmp_path, world):
    from tests.test_unjudged import harbor_suite
    sha = harbor_suite(world, flagged=("hold-001", "hold-002"))
    folder = tmp_path / "runs" / "all"
    assert loop(*world.init_argv(folder)).code == 0
    stop_and_read(loop, folder)
    base = put(tmp_path, "b", summary("baseline", holdout_trials(1), split="holdout", suite_sha256=sha))
    done = final(loop, folder, base, base)
    assert done.code == 2 and done.key == "final-incomplete" and "unjudged" in done.err


# the rest of the run

def test_status_points_to_it_and_then_to_the_report(loop, run, tmp_path):
    stop_and_read(loop, run)
    text = loop("status", run).out
    assert "sai-loop final" in text.split("owed:")[1] and "-a <agent>" in text.split("owed:")[1]
    base = put(tmp_path, "b", summary("baseline", holdout_trials(1), split="holdout"))
    best = put(tmp_path, "f", summary("final", holdout_trials(2), split="holdout"))
    assert final(loop, run, base, best).code == 0
    text = loop("status", run).out
    assert "sai-loop final" not in text.split("owed:")[1] and "final.md" in text.split("owed:")[1]
    assert "final report: written (1)" in text


def test_a_folder_that_is_not_a_run_is_refused(loop, tmp_path):
    base = put(tmp_path, "b", summary("baseline", holdout_trials(1), split="holdout"))
    done = final(loop, tmp_path, base, base)
    assert done.code == 2 and done.key == "not-a-run"
