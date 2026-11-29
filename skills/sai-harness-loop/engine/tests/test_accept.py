"""accept: the human's step. It carries a candidate's agent (or the round's own, with --none) into the next round, only where
compare said KEEP and the scan is clean, or the human gives a reason, which is logged; and what it carried is frozen."""
from __future__ import annotations

import pytest
from sai_loop import ledger
from sai_loop.hashing import tree_sha256
from sai_loop.workspace import Run

from tests.helpers import NOW, TEST_ROLE, candidate_agent, drive, make_card, read_json, sha256_of, summary_files, write


def ledger_head(run):
    return ledger.head(Run.open(run))


def accept(loop, run, number=0, name="A", *extra):
    return loop("accept", run, f"--round={number}", f"--candidate={name}", *extra)


def test_a_keep_is_carried_into_the_next_round(loop, run, tmp_path):
    drive(loop, run, tmp_path)
    done = accept(loop, run)
    assert done.code == 0, done.err
    assert tree_sha256(run / "round-1" / "agent") == tree_sha256(candidate_agent(run))
    assert tree_sha256(run / "round-1" / "agent") != tree_sha256(run / "round-0" / "agent")
    assert "accepted A" in done.out and "round-1/agent" in done.out
    record = read_json(run / "round-0" / "decision.json")
    assert record == {"schema": "sai-loop/decision/1", "round": 0, "outcome": "kept", "candidate": "A",
                      "lever": "prompt", "compare": "KEEP", "by_judgement": None, "controls_waived": None, "scan": "clean",
                      "next_agent_tree_sha256": tree_sha256(run / "round-1" / "agent"), "by": TEST_ROLE, "at": NOW,
                      "compare_sha256": sha256_of(run / "round-0" / "compare-A.json"),
                      "ledger_head_sha256": ledger_head(run)}
    assert f"- {NOW} [round 0] accepted A (compare KEEP)\n" in (run / "LOG.md").read_text(encoding="utf-8")


def test_what_was_carried_is_frozen_with_its_manifest(loop, run, tmp_path):
    drive(loop, run, tmp_path)
    accept(loop, run)
    assert (run / "frozen" / "round-1-agent.tsv").is_file()
    assert "ok      round-1.agent" in loop("verify-frozen", run).out
    write(run / "round-1" / "agent" / "prompts" / "sneaked.md", "an edit of the agent under study")
    done = loop("verify-frozen", run)
    assert done.code == 1 and "changed round-1.agent: added prompts/sneaked.md" in done.out


def test_the_carried_agent_is_a_copy(loop, run, tmp_path):
    drive(loop, run, tmp_path)
    accept(loop, run)
    write(candidate_agent(run) / "prompts" / "later.md", "an edit of the candidate's folder after it was accepted")
    assert not (run / "round-1" / "agent" / "prompts" / "later.md").exists()


def test_a_drop_is_refused_without_a_reason(loop, run, tmp_path):
    drive(loop, run, tmp_path, outcome="drop")
    done = accept(loop, run)
    assert done.code == 2 and done.key == "not-kept" and "DROP" in done.err and "--by-judgement" in done.err
    assert not (run / "round-1").exists() and not (run / "round-0" / "decision.json").exists()


def test_a_drop_may_be_accepted_by_judgement_and_the_reason_is_kept(loop, run, tmp_path):
    drive(loop, run, tmp_path, outcome="drop")
    done = accept(loop, run, 0, "A", "--by-judgement", "The one task it lost is noise on two attempts.")
    assert done.code == 0, done.err
    record = read_json(run / "round-0" / "decision.json")
    assert record["by_judgement"] == "The one task it lost is noise on two attempts." and record["compare"] == "DROP"
    log = (run / "LOG.md").read_text(encoding="utf-8")
    assert f"- {NOW} [round 0] accepted A by judgement (compare DROP): The one task it lost is noise on two attempts.\n" in log


def test_an_incomplete_compare_is_refused_without_a_reason(loop, run, tmp_path):
    drive(loop, run, tmp_path, outcome="void")
    done = accept(loop, run)
    assert done.code == 2 and done.key == "not-kept" and "INCOMPLETE" in done.err


def test_a_candidate_never_compared_is_refused_without_a_reason(loop, run):
    make_card(loop, run)
    write(candidate_agent(run) / "prompts" / "n.md", "Keep answers short.\n")
    loop("scan-diff", run, "--round=0", "--candidate=A")
    done = accept(loop, run)
    assert done.code == 2 and done.key == "no-compare" and "--by-judgement" in done.err
    done = accept(loop, run, 0, "A", "--by-judgement", "A change the owner wrote by hand, not measured.")
    assert done.code == 0, done.err
    assert read_json(run / "round-0" / "decision.json")["compare"] is None


def test_a_candidate_that_changed_after_it_was_measured_is_never_accepted(loop, run, tmp_path):
    drive(loop, run, tmp_path)
    write(candidate_agent(run) / "prompts" / "later.md", "Added after the measurement.\n")
    done = accept(loop, run)
    assert done.code == 2 and done.key == "candidate-changed" and "measured" in done.err
    done = accept(loop, run, 0, "A", "--by-judgement", "I accept it anyway.")
    assert done.code == 2 and done.key == "candidate-changed"
    assert not (run / "round-1").exists()


@pytest.mark.parametrize("state", ["never", "dirty", "stale"])
def test_a_scan_that_is_not_clean_and_current_is_refused_without_a_reason(loop, run, tmp_path, state):
    drive(loop, run, tmp_path)
    scan = run / "round-0" / "candidates" / "A" / "scan.json"
    if state == "never":
        scan.unlink()
    elif state == "dirty":
        scan.write_text(scan.read_text(encoding="utf-8").replace('"clean": true', '"clean": false'), encoding="utf-8")
    else:
        scan.write_text(scan.read_text(encoding="utf-8").replace(tree_sha256(candidate_agent(run)), "0" * 64),
                        encoding="utf-8")
    done = accept(loop, run)
    assert done.code == 2 and done.key == "scan-needed" and "scan-diff" in done.err
    assert accept(loop, run, 0, "A", "--by-judgement", "The scan finding is a false alarm.").code == 0
    assert read_json(run / "round-0" / "decision.json")["scan"] == ("missing" if state == "never" else state)


def test_a_round_can_be_closed_without_a_keep(loop, run, tmp_path):
    drive(loop, run, tmp_path, outcome="drop")
    done = loop("accept", run, "--round=0", "--none")
    assert done.code == 0, done.err
    assert tree_sha256(run / "round-1" / "agent") == tree_sha256(run / "round-0" / "agent")
    record = read_json(run / "round-0" / "decision.json")
    assert record["outcome"] == "none" and record["candidate"] is None and record["compare"] is None
    assert record["next_agent_tree_sha256"] == tree_sha256(run / "round-0" / "agent")
    assert f"- {NOW} [round 0] closed without a keep\n" in (run / "LOG.md").read_text(encoding="utf-8")


def test_a_round_can_be_closed_without_a_keep_even_where_one_was_possible(loop, run, tmp_path):
    drive(loop, run, tmp_path)
    done = loop("accept", run, "--round=0", "--none", "--by-judgement", "The gain is too small to carry on.")
    assert done.code == 0, done.err
    assert read_json(run / "round-0" / "decision.json")["by_judgement"] == "The gain is too small to carry on."
    assert "closed without a keep: The gain is too small" in (run / "LOG.md").read_text(encoding="utf-8")


def test_a_candidate_or_none_not_both_and_not_neither(loop, run, tmp_path):
    drive(loop, run, tmp_path)
    assert loop("accept", run, "--round=0", "--candidate=A", "--none").code == 2
    assert loop("accept", run, "--round=0").code == 2
    assert not (run / "round-0" / "decision.json").exists()


def test_a_closed_round_takes_no_more_work(loop, run, tmp_path):
    drive(loop, run, tmp_path)
    assert accept(loop, run).code == 0
    done = accept(loop, run)
    assert done.code == 2 and done.key == "round-closed" and "work in round 1" in done.err
    files = summary_files(tmp_path)
    assert make_card(loop, run, "B").key == "round-closed"
    assert loop("scan-diff", run, "--round=0", "--candidate=A").key == "round-closed"
    done = loop("compare", run, "--round=0", "--candidate=A", f"--baseline={files['baseline']}",
                f"--against={files['keep']}")
    assert done.key == "round-closed"
    assert loop("accept", run, "--round=0", "--none").key == "round-closed"


def test_a_later_round_waits_for_the_earlier_one(loop, run):
    done = loop("accept", run, "--round=1", "--none")
    assert done.code == 2 and done.key == "no-round-agent" and "round-1/agent" in done.err
    assert make_card(loop, run, round_=1).key == "no-round-agent"


def test_the_candidate_must_have_a_card(loop, run):
    done = accept(loop, run, 0, "ghost")
    assert done.code == 2 and done.key == "no-card"


def test_a_card_without_its_agent_is_refused(loop, run, tmp_path):
    import shutil

    drive(loop, run, tmp_path)
    shutil.rmtree(candidate_agent(run))
    done = accept(loop, run)
    assert done.code == 2 and done.key == "no-candidate-agent"


def test_a_changed_frozen_item_stops_accept(loop, run, tmp_path, world):
    drive(loop, run, tmp_path)
    write(world.test / "test-001" / "tests" / "expected.json", "{}")
    done = accept(loop, run)
    assert done.code == 2 and done.key == "frozen-changed"
    assert not (run / "round-1").exists()


@pytest.mark.parametrize("reason", ["", "two\nlines", "x" * 601])
def test_a_reason_is_one_short_line(loop, run, tmp_path, reason):
    drive(loop, run, tmp_path, outcome="drop")
    done = accept(loop, run, 0, "A", f"--by-judgement={reason}")
    assert done.code == 2 and done.key == "text" and "judgement" in done.err
    assert not (run / "round-1").exists()


def test_a_reason_that_holds_a_held_back_task_is_refused(loop, run, tmp_path):
    drive(loop, run, tmp_path, outcome="drop")
    done = accept(loop, run, 0, "A", "--by-judgement", "It lost test-002 but the lid case matters more.")
    assert done.code == 2 and done.key == "leak" and "test-002" not in done.err


def test_the_last_round_leaves_the_final_agent(loop, tmp_path, world):
    folder = tmp_path / "runs" / "two"
    assert loop(*world.init_argv(folder, extra=("--rounds", "1"))).code == 0
    drive(loop, folder, tmp_path, 0)
    assert accept(loop, folder).code == 0
    assert (folder / "round-1" / "agent" / "agent.yaml").is_file()
    assert loop("accept", folder, "--round=1", "--none").code == 2


def test_another_lever_carries_on_the_same_way(loop, run, tmp_path):
    drive(loop, run, tmp_path, lever="skill")
    assert accept(loop, run).code == 0
    assert (run / "round-1" / "agent" / "skills" / "extra" / "note-0-A.md").is_file()


def test_accepting_one_of_two_candidates(loop, run, tmp_path):
    drive(loop, run, tmp_path, name="A", outcome="drop")
    drive(loop, run, tmp_path, name="B", outcome="keep", lever="skill")
    done = accept(loop, run, 0, "B")
    assert done.code == 0 and (run / "round-1" / "agent" / "skills" / "extra" / "note-0-B.md").is_file()
    assert not (run / "round-1" / "agent" / "prompts" / "note-0-A.md").exists()
    assert read_json(run / "round-0" / "decision.json")["candidate"] == "B"


def test_a_symlink_is_never_carried_into_the_next_round_whatever_the_reason(loop, run, tmp_path, world):
    drive(loop, run, tmp_path)
    (candidate_agent(run) / "skills" / "linked").symlink_to(world.test)
    done = accept(loop, run, 0, "A", "--by-judgement", "I know what I am doing.")
    assert done.code == 2 and done.key in ("symlink", "candidate-changed")
    assert not (run / "round-1").exists() and not (run / "round-0" / "decision.json").exists()


def test_a_symlink_in_a_candidate_measured_with_it_is_refused_even_by_judgement(loop, run, tmp_path, world):
    make_card(loop, run)
    write(candidate_agent(run) / "prompts" / "n.md", "Keep answers short.\n")
    (candidate_agent(run) / "skills").mkdir(exist_ok=True)
    (candidate_agent(run) / "skills" / "linked").symlink_to(world.test)
    done = accept(loop, run, 0, "A", "--by-judgement", "An unmeasured change by hand.")
    assert done.code == 2 and done.key == "symlink" and "skills/linked" in done.err
    assert not (run / "round-1").exists()


# how many times it was compared

def test_accept_says_how_many_times_the_candidate_was_compared(loop, run, tmp_path):
    drive(loop, run, tmp_path)
    done = accept(loop, run)
    assert done.code == 0, done.err
    assert "compared 1 time" in done.out and "compared 1 times" not in done.out and "earlier records" not in done.out


def test_a_candidate_compared_again_says_so_and_names_the_earlier_records(loop, run, tmp_path):
    drive(loop, run, tmp_path)
    files = summary_files(tmp_path)
    for reason in ("the first run lost a trial", "the gateway was slow"):
        done = loop("compare", run, "--round=0", "--candidate=A", f"--baseline={files['baseline']}",
                    f"--against={files['keep']}", f"--again={reason}")
        assert done.code == 0, done.err
    done = accept(loop, run)
    assert done.code == 0, done.err
    assert "compared 3 times" in done.out
    assert "the earlier records are round-0/compare-A-1.json, round-0/compare-A-2.json" in done.out
    assert "a candidate measured again is likelier kept by chance" in done.out


def test_a_candidate_accepted_by_judgement_without_a_compare_says_it_was_compared_no_times(loop, run, tmp_path):
    drive(loop, run, tmp_path, outcome=None)
    done = accept(loop, run, 0, "A", "--by-judgement=The owner accepts it unmeasured, for a reason of their own.")
    assert done.code == 0, done.err
    assert "compared 0 times" in done.out


def test_closing_a_round_without_a_keep_says_nothing_of_compares(loop, run):
    done = loop("accept", run, "--round=0", "--none")
    assert done.code == 0, done.err
    assert "compared" not in done.out


def test_the_count_is_of_this_candidate_in_this_round_and_not_of_every_compare(loop, run, tmp_path):
    drive(loop, run, tmp_path, name="A")
    drive(loop, run, tmp_path, name="B")
    files = summary_files(tmp_path)
    for _ in range(2):
        assert loop("compare", run, "--round=0", "--candidate=B", f"--baseline={files['baseline']}",
                    f"--against={files['keep']}", "--again=the test").code == 0
    done = accept(loop, run, 0, "A")
    assert done.code == 0, done.err
    assert "compared 1 time" in done.out and "compared 1 times" not in done.out and "compare-B" not in done.out


def test_a_candidate_compared_twice_names_its_one_earlier_record(loop, run, tmp_path):
    drive(loop, run, tmp_path)
    files = summary_files(tmp_path)
    assert loop("compare", run, "--round=0", "--candidate=A", f"--baseline={files['baseline']}", f"--against={files['keep']}",
                "--again=the first run lost a trial").code == 0
    done = accept(loop, run)
    assert "compared 2 times" in done.out and "the earlier records are round-0/compare-A-1.json" in done.out
    assert "compare-A-2" not in done.out
