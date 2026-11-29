"""A keep made without the controls says so wherever it is read.

The person may compare without the controls (`compare --without-controls REASON --by ROLE`), and the compare record, its ledger
entry and LOG.md say so. But the compare is one file among many: what a reader of the run meets next is the decision that carried
the candidate on, the status line that lists the decisions and, at the end, the final report of the agent that change reached.
A keep that rests on a waived compare must read differently from any other in each of them, with the reason and the role of the
person who gave it, so that a run kept on a suite nobody checked can't pass for one that was.
"""
from __future__ import annotations

import pytest
from sai_loop import ledger
from sai_loop.workspace import Run

from tests.helpers import read_json
from tests.summaries import summary
from tests.test_controls import REASON, candidate, compare, log_of, record, status_of
from tests.test_final import final, holdout_trials, put

pytestmark = pytest.mark.strict_controls

ROLE = "agent owner"


def kept_without_the_controls(loop, run, tmp_path):
    """Candidate A compared without the controls (they are owed) and accepted."""
    candidate(loop, run, tmp_path)
    done = compare(loop, run, tmp_path, f"--without-controls={REASON}", f"--by={ROLE}")
    assert done.code == 0 and "compare: KEEP" in done.out, done.out + done.err
    done = loop("accept", run, "--round=0", "--candidate=A")
    assert done.code == 0, done.err


# ---- the decision -----------------------------------------------------------------------------------------------------------------

def test_a_keep_made_without_the_controls_says_so_in_its_decision_its_ledger_entry_and_the_log(loop, run, tmp_path):
    kept_without_the_controls(loop, run, tmp_path)
    decision = read_json(run / "round-0" / "decision.json")
    assert decision["outcome"] == "kept" and decision["controls_waived"] == {"reason": REASON, "by": ROLE}
    entry = ledger.latest(Run.open(run), "decision", round=0)
    assert entry["controls_waived"] == REASON
    assert f"accepted A (compare KEEP); compared without the controls by {ROLE}: {REASON}" in log_of(run)


def test_a_keep_made_with_the_controls_says_nothing_of_them(loop, run, tmp_path):
    candidate(loop, run, tmp_path)
    assert record(loop, run, tmp_path).code == 0
    assert compare(loop, run, tmp_path).code == 0
    assert loop("accept", run, "--round=0", "--candidate=A").code == 0
    assert read_json(run / "round-0" / "decision.json")["controls_waived"] is None
    assert ledger.latest(Run.open(run), "decision", round=0)["controls_waived"] is None
    assert "without the controls" not in log_of(run).split("accepted A")[1]
    assert "without the controls" not in status_of(loop, run)


def test_closing_a_round_without_a_keep_carries_no_waiver(loop, run, tmp_path):
    """The waived candidate was not carried on: the decision that closes the round has nothing to say of the controls."""
    candidate(loop, run, tmp_path)
    assert compare(loop, run, tmp_path, f"--without-controls={REASON}", f"--by={ROLE}").code == 0
    assert loop("accept", run, "--round=0", "--none").code == 0
    assert read_json(run / "round-0" / "decision.json")["controls_waived"] is None
    assert "without the controls" not in status_of(loop, run).split("decisions:")[1]


def test_a_keep_by_judgement_of_a_waived_compare_says_both(loop, run, tmp_path):
    candidate(loop, run, tmp_path)
    assert compare(loop, run, tmp_path, f"--without-controls={REASON}", f"--by={ROLE}").code == 0
    assert loop("accept", run, "--round=0", "--candidate=A", "--by-judgement=the person read the replies").code == 0
    decision = read_json(run / "round-0" / "decision.json")
    assert decision["by_judgement"] == "the person read the replies" and decision["controls_waived"] == {"reason": REASON, "by": ROLE}
    line = next(line for line in status_of(loop, run).splitlines() if line.startswith("- round 0:"))
    assert "by judgement" in line and "the person read the replies" in line and f"compared without the controls by {ROLE}: {REASON}" in line
    assert (f"accepted A by judgement (compare KEEP): the person read the replies; compared without the controls by {ROLE}: {REASON}"
            in log_of(run))


# ---- status -----------------------------------------------------------------------------------------------------------------------

def test_status_says_a_kept_candidate_was_compared_without_the_controls(loop, run, tmp_path):
    kept_without_the_controls(loop, run, tmp_path)
    line = next(line for line in status_of(loop, run).splitlines() if line.startswith("- round 0:"))
    assert line == f"- round 0: kept A (compare KEEP); compared without the controls by {ROLE}: {REASON}"


# ---- the final report -----------------------------------------------------------------------------------------------------------------

def finished(loop, run, tmp_path, *, waived: bool):
    """Round 0 keeps A (without the controls or with them), rounds 1 and 2 close without a keep, the holdout is read, and the
    final report is made: the final agent is round 3's, which carries A's change."""
    if waived:
        kept_without_the_controls(loop, run, tmp_path)
    else:
        candidate(loop, run, tmp_path)
        assert record(loop, run, tmp_path).code == 0
        assert compare(loop, run, tmp_path).code == 0
        assert loop("accept", run, "--round=0", "--candidate=A").code == 0
    for number in (1, 2):
        assert loop("accept", run, f"--round={number}", "--none").code == 0
    assert loop("holdout", run).code == 0
    base = put(tmp_path, "hbase", summary("baseline", holdout_trials(1), split="holdout"))
    best = put(tmp_path, "hbest", summary("final", holdout_trials(2, 1), split="holdout"))
    done = final(loop, run, base, best)
    assert done.code == 0, done.err
    return read_json(run / "final.json"), (run / "final.md").read_text(encoding="utf-8")


def test_the_final_report_lists_the_waived_keeps_its_agent_carries(loop, run, tmp_path):
    record_, text = finished(loop, run, tmp_path, waived=True)
    assert record_["final_round"] == 3
    assert record_["controls_waived"] == [{"round": 0, "candidate": "A", "reason": REASON, "by": ROLE}]
    note = f"the final agent carries the change of round 0 (A), kept on a compare made without the controls by {ROLE}: {REASON}"
    assert note in record_["advisory"] and note in text
    assert "KEEP" not in text and "DROP" not in text and "decision" not in record_            # the report still decides nothing


def test_the_final_report_of_a_run_kept_on_its_controls_lists_none(loop, run, tmp_path):
    record_, text = finished(loop, run, tmp_path, waived=False)
    assert record_["controls_waived"] == [] and "without the controls" not in text
