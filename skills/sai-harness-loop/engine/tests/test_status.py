"""status: where the run is, what it has spent, what was decided, what is owed next, and whether the stop rule says STOP."""
from __future__ import annotations

import json

from sai_loop.rounds import compute_status
from sai_loop.workspace import Run

from tests.helpers import candidate_agent, drive, make_card, write


def status(loop, run):
    done = loop("status", run)
    assert done.code == 0, done.err
    return done.out


def owed(text: str) -> str:
    return text.split("owed:")[1]


def accept(loop, run, number=0, name="A", extra=()):
    done = loop("accept", run, f"--round={number}", f"--candidate={name}", *extra)
    assert done.code == 0, done.err
    return done


def close(loop, run, number=0):
    done = loop("accept", run, f"--round={number}", "--none")
    assert done.code == 0, done.err
    return done


def test_a_new_run(loop, run):
    text = status(loop, run)
    lines = text.splitlines()
    assert lines[0] == f"run: {run}" and lines[1] == "state: GO"
    assert "round: 0 of 6 (open)" in text
    assert "budget: 0 of 6 rounds closed, 0 candidates carded; rounds without a keep in a row 0 of 2" in text
    assert "sai-loop card" in owed(text) and "round-0/agent" in owed(text) and "at most 2 candidates" in owed(text)
    assert "harbor run -p <the test tasks folder> -a <agent> -k 2" in owed(text)      # Harbor's default agent is the oracle


def test_a_card_is_owed_a_scan(loop, run):
    make_card(loop, run)
    text = status(loop, run)
    assert "- round 0 (open): A (prompt) scan none, compare none" in text
    assert f"sai-loop scan-diff {run} --round 0 --candidate A" in owed(text)


def test_a_scan_with_findings_is_owed_a_fix(loop, run):
    make_card(loop, run)
    assert loop("scan-diff", run, "--round=0", "--candidate=A").code == 1
    text = status(loop, run)
    assert "scan dirty" in text and "fix what scan-diff found" in owed(text)


def test_a_clean_scan_is_owed_a_measurement_and_a_compare(loop, run):
    make_card(loop, run)
    write(candidate_agent(run) / "prompts" / "n.md", "Keep answers short.\n")
    assert loop("scan-diff", run, "--round=0", "--candidate=A").code == 0
    text = status(loop, run)
    assert "scan clean, compare none" in text
    assert "measure A on test, 2 attempts per task" in owed(text) and "sai-loop compare" in owed(text)
    assert "harbor run -p <the test tasks folder> -a <agent> -k 2" in owed(text) and "sai-loop summarize" in owed(text)


def test_a_candidate_edited_after_its_scan_is_owed_a_new_scan(loop, run):
    make_card(loop, run)
    write(candidate_agent(run) / "prompts" / "n.md", "Keep answers short.\n")
    loop("scan-diff", run, "--round=0", "--candidate=A")
    write(candidate_agent(run) / "prompts" / "n.md", "Keep answers very short.\n")
    text = status(loop, run)
    assert "scan stale" in text and "changed since it was scanned" in owed(text)


def test_a_keep_is_owed_the_humans_accept(loop, run, tmp_path):
    drive(loop, run, tmp_path)
    text = status(loop, run)
    assert "scan clean, compare KEEP" in text
    assert f"sai-loop accept {run} --round 0 --candidate A --by <role>" in owed(text)
    assert f"sai-loop accept {run} --round 0 --none --by <role>" in owed(text)
    assert "the person who owns the run decides" in owed(text)


def test_a_drop_is_owed_a_close_or_another_candidate(loop, run, tmp_path):
    drive(loop, run, tmp_path, outcome="drop")
    text = status(loop, run)
    assert "compare DROP" in text and "another candidate" in owed(text) and "--none" in owed(text)
    drive(loop, run, tmp_path, name="B", outcome="drop")
    text = status(loop, run)
    assert "another candidate" not in owed(text) and f"accept {run} --round 0 --none" in owed(text)


def test_an_incomplete_compare_is_owed_a_rerun(loop, run, tmp_path):
    drive(loop, run, tmp_path, outcome="void")
    text = status(loop, run)
    assert "compare INCOMPLETE" in text and "re-run A's void or missing trials" in owed(text)


def test_a_compare_of_a_candidate_that_changed_since_is_owed_a_new_one(loop, run, tmp_path):
    drive(loop, run, tmp_path)
    write(candidate_agent(run) / "prompts" / "later.md", "Added after the measurement.\n")
    text = status(loop, run)
    assert "compare stale" in text and "changed since it was measured" in owed(text)


def test_a_kept_round_is_a_decision_and_the_next_round_opens(loop, run, tmp_path):
    drive(loop, run, tmp_path)
    accept(loop, run)
    text = status(loop, run)
    assert "- round 0: kept A (compare KEEP)" in text and "round: 1 of 6 (open)" in text
    assert "budget: 1 of 6 rounds closed, 1 candidates carded; rounds without a keep in a row 0 of 2" in text
    assert "round-1/agent" in owed(text)


def test_a_round_closed_without_a_keep(loop, run, tmp_path):
    drive(loop, run, tmp_path, outcome="drop")
    close(loop, run)
    text = status(loop, run)
    assert "- round 0: closed without a keep" in text
    assert "rounds without a keep in a row 1 of 2" in text and "state: GO" in text


def test_a_judgement_is_shown_with_the_decision(loop, run, tmp_path):
    drive(loop, run, tmp_path, outcome="drop")
    accept(loop, run, extra=("--by-judgement", "The drop is noise on two attempts."))
    assert "- round 0: kept A by judgement (compare DROP): The drop is noise on two attempts." in status(loop, run)


def test_two_rounds_in_a_row_without_a_keep_say_stop(loop, run, tmp_path):
    close(loop, run, 0)
    close(loop, run, 1)
    text = status(loop, run)
    assert text.splitlines()[1] == "state: STOP (2 rounds in a row without a keep)"
    assert "round: 2 of 6 (stopped)" in text


def test_a_keep_between_resets_the_stop_rule(loop, run, tmp_path):
    close(loop, run, 0)
    drive(loop, run, tmp_path, number=1)
    accept(loop, run, 1)
    close(loop, run, 2)
    text = status(loop, run)
    assert text.splitlines()[1] == "state: GO" and "rounds without a keep in a row 1 of 2" in text


def test_the_round_budget_says_stop(loop, tmp_path, world):
    folder = tmp_path / "runs" / "short"
    assert loop(*world.init_argv(folder, extra=("--rounds", "2"))).code == 0
    drive(loop, folder, tmp_path, 0)
    accept(loop, folder, 0)
    drive(loop, folder, tmp_path, 1)
    accept(loop, folder, 1)
    text = status(loop, folder)
    assert text.splitlines()[1] == "state: STOP (the round budget is used: 2 of 2 rounds)"
    assert "round: 2 of 2 (stopped)" in text and "final agent: round-2/agent" in text


def test_after_stop_the_holdout_is_owed_once_and_then_the_report(loop, run):
    close(loop, run, 0)
    close(loop, run, 1)
    text = status(loop, run)
    assert f"sai-loop holdout {run} --by <role>" in owed(text) and "round-2/agent" in owed(text) and "round-0/agent" in owed(text)
    assert "3 attempts per task" in owed(text)
    assert loop("holdout", run).code == 0
    text = status(loop, run)
    assert "holdout: read once" in text and "sai-loop holdout" not in owed(text) and "write the report" in owed(text)


def test_without_a_holdout_the_report_is_owed(loop, tmp_path, world):
    folder = tmp_path / "runs" / "nohold"
    assert loop(*world.init_argv(folder, holdout=False)).code == 0
    close(loop, folder, 0)
    close(loop, folder, 1)
    text = status(loop, folder)
    assert "holdout: none" in text and "write the report" in owed(text)


def test_the_stop_rule_follows_the_budget_of_the_run(loop, tmp_path, world):
    folder = tmp_path / "runs" / "patient"
    assert loop(*world.init_argv(folder, extra=("--stop-after-no-keep", "3"))).code == 0
    for number in range(2):
        close(loop, folder, number)
    assert status(loop, folder).splitlines()[1] == "state: GO"
    close(loop, folder, 2)
    assert status(loop, folder).splitlines()[1] == "state: STOP (3 rounds in a row without a keep)"


def test_status_never_names_a_task(loop, run, tmp_path):
    drive(loop, run, tmp_path, outcome="drop")
    text = status(loop, run)
    assert not [word for word in ("test-001", "test-002", "hold-001", "dev-001", "POL-") if word in text]


def test_a_folder_that_is_not_a_run_is_refused(loop, tmp_path):
    done = loop("status", tmp_path)
    assert done.code == 2 and done.key == "not-a-run"


def test_status_is_computed_from_the_files_alone(loop, run, tmp_path):
    drive(loop, run, tmp_path)
    first = compute_status(Run.open(run))
    second = compute_status(Run.open(run))
    assert first == second and first.current == 0 and first.stop is None and first.closed == 0
    assert [(c.name, c.lever, c.scan, c.compare) for c in first.rounds[0].candidates] == [("A", "prompt", "clean", "KEEP")]
    json.dumps(first.owed)


def test_a_compare_record_that_was_edited_is_owed_a_compare_again_with_a_reason_and_a_role(loop, run, tmp_path):
    drive(loop, run, tmp_path)
    path = run / "round-0" / "compare-A.json"
    path.write_text(path.read_text(encoding="utf-8").replace('"decision": "KEEP"', '"decision": "DROP"'), encoding="utf-8")
    assert "again with --again REASON --by ROLE" in owed(status(loop, run))
