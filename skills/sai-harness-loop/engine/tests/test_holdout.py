"""holdout: the single read. It is recorded once, after the loop ends; a second read, or one before the end, needs a reason."""
from __future__ import annotations

import pytest
from sai_loop.hashing import tree_sha256

from tests.helpers import NOW, TEST_ROLE, drive, read_json, write


def close(loop, run, number):
    assert loop("accept", run, f"--round={number}", "--none").code == 0


def stopped(loop, run):
    close(loop, run, 0)
    close(loop, run, 1)


def test_the_holdout_is_read_once_after_the_loop_ends(loop, run):
    stopped(loop, run)
    done = loop("holdout", run)
    assert done.code == 0, done.err
    assert "holdout read #1 recorded" in done.out
    assert "round-2/agent (the final agent)" in done.out and "round-0/agent (the baseline)" in done.out
    assert "3 attempts per task" in done.out and str(run.parent.parent) in done.out
    record = read_json(run / "holdout.json")
    assert record == {"schema": "sai-loop/holdout/1", "reads": [{
        "n": 1, "at": NOW, "reason": None, "early": None, "by": TEST_ROLE, "final_round": 2,
        "final_agent_tree_sha256": tree_sha256(run / "round-2" / "agent"),
        "baseline_tree_sha256": tree_sha256(run / "round-0" / "agent"), "attempts": 3}]}
    assert f"- {NOW} [round 2] holdout read #1: the final agent is round-2/agent\n" in (run / "LOG.md").read_text(
        encoding="utf-8")


def test_a_second_read_is_refused_unless_it_gives_a_reason(loop, run):
    stopped(loop, run)
    assert loop("holdout", run).code == 0
    done = loop("holdout", run)
    assert done.code == 2 and done.key == "holdout-read" and NOW in done.err and "--again" in done.err
    assert len(read_json(run / "holdout.json")["reads"]) == 1
    done = loop("holdout", run, "--again", "The first run lost half its trials to a gateway outage.")
    assert done.code == 0 and "holdout read #2 recorded" in done.out
    reads = read_json(run / "holdout.json")["reads"]
    assert [read["n"] for read in reads] == [1, 2]
    assert reads[1]["reason"] == "The first run lost half its trials to a gateway outage."
    log = (run / "LOG.md").read_text(encoding="utf-8")
    assert "holdout read #2: the final agent is round-2/agent; read again: The first run lost half" in log


def test_a_read_before_the_loop_ends_is_refused_unless_it_gives_a_reason(loop, run):
    done = loop("holdout", run)
    assert done.code == 2 and done.key == "holdout-open" and "--early" in done.err
    assert not (run / "holdout.json").exists()
    done = loop("holdout", run, "--early", "The owner ended the run by hand after round 0.")
    assert done.code == 0, done.err
    read = read_json(run / "holdout.json")["reads"][0]
    assert read["early"] == "The owner ended the run by hand after round 0." and read["final_round"] == 0
    assert "read before the loop ended: The owner ended the run" in (run / "LOG.md").read_text(encoding="utf-8")


def test_the_final_agent_is_the_latest_the_run_carried(loop, run, tmp_path):
    drive(loop, run, tmp_path, 0)
    assert loop("accept", run, "--round=0", "--candidate=A").code == 0
    close(loop, run, 1)
    close(loop, run, 2)
    assert loop("holdout", run).code == 0
    read = read_json(run / "holdout.json")["reads"][0]
    assert read["final_round"] == 3
    assert read["final_agent_tree_sha256"] == tree_sha256(run / "round-3" / "agent") == tree_sha256(
        run / "round-1" / "agent")


def test_a_run_without_a_holdout_refuses(loop, tmp_path, world):
    folder = tmp_path / "runs" / "none"
    assert loop(*world.init_argv(folder, holdout=False)).code == 0
    close(loop, folder, 0)
    close(loop, folder, 1)
    done = loop("holdout", folder)
    assert done.code == 2 and done.key == "holdout-none" and "--tasks holdout=" in done.err


def test_a_changed_frozen_item_stops_the_read(loop, run, world):
    stopped(loop, run)
    write(world.holdout / "hold-001" / "tests" / "expected.json", "{}")
    done = loop("holdout", run)
    assert done.code == 2 and done.key == "frozen-changed" and "tasks.holdout" in done.err
    assert not (run / "holdout.json").exists()


@pytest.mark.parametrize("option", ["--again", "--early"])
@pytest.mark.parametrize("reason", ["", "two\nlines", "x" * 601])
def test_a_reason_is_one_short_line(loop, run, option, reason):
    stopped(loop, run)
    loop("holdout", run)
    done = loop("holdout", run, f"{option}={reason}")
    assert done.code == 2 and done.key == "text"


def test_a_reason_that_holds_a_held_back_task_is_refused(loop, run):
    stopped(loop, run)
    done = loop("holdout", run, "--early", "Reading it early because test-001 looked wrong.")
    assert done.code == 2 and done.key == "leak"
