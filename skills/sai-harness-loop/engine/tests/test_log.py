"""log: a line in LOG.md, the run's memory that the next experimenter reads, so it never holds a held-back task."""
from __future__ import annotations

import pytest

from tests.helpers import NOW


def test_a_note_is_appended_as_one_line(loop, run):
    before = (run / "LOG.md").read_text(encoding="utf-8")
    done = loop("log", run, "--round", 1, "--note", "The prompt change helped only short questions.")
    assert done.code == 0 and done.err == ""
    after = (run / "LOG.md").read_text(encoding="utf-8")
    assert after.startswith(before)
    assert after[len(before):] == f"- {NOW} [round 1] note: The prompt change helped only short questions.\n"


def test_notes_keep_their_order(loop, run):
    loop("log", run, "--round", 1, "--note", "first")
    loop("log", run, "--round", 2, "--note", "second")
    lines = (run / "LOG.md").read_text(encoding="utf-8").splitlines()
    assert lines[-2].endswith("first") and lines[-1].endswith("second")


@pytest.mark.parametrize("note", ["", "   ", "two\nlines", "tab\tinside", "x" * 1001])
def test_a_note_is_one_line_of_plain_text(loop, run, note):
    before = (run / "LOG.md").read_text(encoding="utf-8")
    done = loop("log", run, "--round", 1, "--note", note)
    assert done.code == 2 and done.key == "text" and "one line" in done.err
    assert (run / "LOG.md").read_text(encoding="utf-8") == before


@pytest.mark.parametrize("round_", ["-1", "7", "x"])
def test_the_round_must_be_one_the_run_has(loop, run, round_):
    done = loop("log", run, "--round", round_, "--note", "text")
    assert done.code == 2 and done.key in ("bad-input", None)


def test_round_zero_and_the_last_round_take_notes(loop, run):
    assert loop("log", run, "--round", 0, "--note", "before the first round").code == 0
    assert loop("log", run, "--round", 6, "--note", "after the last round").code == 0


def test_a_folder_that_is_not_a_run_is_refused(loop, tmp_path):
    done = loop("log", tmp_path, "--round", 1, "--note", "text")
    assert done.code == 2 and done.key == "not-a-run" and "sai-loop init" in done.err


def test_a_note_that_holds_a_held_back_task_is_refused_without_repeating_it(loop, run):
    before = (run / "LOG.md").read_text(encoding="utf-8")
    done = loop("log", run, "--round", 0, "--note", "test-001 regressed after the prompt change")
    assert done.code == 2 and done.key == "leak" and "task-id" in done.err and "test-001" not in done.err
    done = loop("log", run, "--round", 0, "--note", "The agent now says a refund within 14 days of delivery applies.")
    assert done.code == 2 and "expected-value" in done.err and "14 days" not in done.err
    assert (run / "LOG.md").read_text(encoding="utf-8") == before


def test_a_dev_task_may_be_named_in_a_note(loop, run):
    assert loop("log", run, "--round", 0, "--note", "dev-001 still fails: the lid question is never asked").code == 0


def test_the_guard_needs_the_tasks_where_the_run_froze_them(loop, run, world):
    import shutil

    shutil.rmtree(world.holdout)
    done = loop("log", run, "--round", 0, "--note", "a harmless note")
    assert done.code == 2 and "tasks.holdout" in done.err
