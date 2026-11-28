"""The strings a candidate must not copy: task and case ids, the strings of expected.json's values, and 8-word shingles of
instruction.md texts. A hit names its kind, task and line, and never the text it matched."""
from __future__ import annotations

import dataclasses
import time
import unicodedata

import pytest
from sai_loop.protect import Hit, build_protected, suite_ids
from sai_loop.refusals import Refusal
from sai_loop.workspace import Run

from tests.helpers import write

TEST_001 = "A shopper wants to return an unopened toaster that was delivered nine days ago and asks about the refund window."


@pytest.fixture
def protected(run):
    return build_protected(Run.open(run).rules)


def kinds(hits):
    return {(hit.kind, hit.task) for hit in hits}


def test_the_ids_of_tasks_and_cases_are_protected(protected):
    hits = protected.scan_text("The fix was tuned on test-001 and on case-test-002.")
    assert ("task-id", "test-001") in kinds(hits) and ("task-id", "case-test-002") in kinds(hits)
    assert {hit.split for hit in hits} == {"test"}


def test_an_id_is_matched_as_whole_words_in_any_case(protected):
    assert protected.scan_text("TEST-001") and protected.scan_text("see Test-001.")
    assert not protected.scan_text("contest-0012 and test-0011 and attest-001")


def test_an_id_of_fewer_than_four_characters_is_not_protected(tmp_path, world, loop):
    write(world.dev / "q1" / "instruction.md", "A short named task that says enough words to be a task of its own.")
    made = loop(*world.init_argv(tmp_path / "short"))
    assert made.code == 0
    found = build_protected(Run.open(tmp_path / "short").rules)
    assert not found.scan_text("q1") and found.scan_text("dev-001")


def test_expected_values_are_protected_but_not_their_keys_or_short_ones(protected):
    hits = protected.scan_text("Say that a refund within 14 days of delivery applies, and never store credit only.")
    assert ("expected-value", "test-001") in kinds(hits)
    assert not protected.scan_text("The required and forbidden keys, and a polite tone, over POL-114 and 6 turns.")


def test_expected_values_match_in_any_case(protected):
    assert protected.scan_text("REFUND WITHIN 14 DAYS OF DELIVERY")


def test_the_number_of_skipped_short_values_is_counted(protected):
    assert protected.stats["expected_skipped"] > 0 and protected.stats["expected"] > 0
    assert protected.stats["ids"] >= 14 and protected.stats["shingles"] > 0


def test_eight_words_of_an_instruction_are_protected_but_seven_are_not(protected):
    words = TEST_001.split()
    assert ("instruction-text", "test-001") in kinds(protected.scan_text(" ".join(words[:8])))
    assert not protected.scan_text(" ".join(words[:7]))
    assert protected.scan_text("In other words: " + " ".join(words[2:10]) + ", and so on.")


def test_a_wrapped_instruction_is_found_across_lines(protected):
    words = TEST_001.split()
    wrapped = " ".join(words[:4]) + "\n" + " ".join(words[4:9])
    hits = protected.scan_text(wrapped)
    assert ("instruction-text", "test-001") in kinds(hits)
    assert {hit.line for hit in hits if hit.kind == "instruction-text"} == {1}


def test_words_the_tasks_share_are_not_protected(protected):
    shared = "Answer only from the shop policy documents, and cite the policy id you used."
    assert not protected.scan_text(shared)
    assert protected.stats["shingles_common"] > 0


def test_accents_and_composition_do_not_hide_a_copy(tmp_path, world, loop):
    text = "Khách hàng hỏi về chính sách hoàn tiền cho đơn hàng bị hỏng trong lúc vận chuyển ngày hôm qua."
    write(world.dev / "dev-009" / "instruction.md", text + "\n")
    assert loop(*world.init_argv(tmp_path / "vi")).code == 0
    found = build_protected(Run.open(tmp_path / "vi").rules)
    assert found.scan_text(unicodedata.normalize("NFD", text)) and found.scan_text(text.upper())


def test_a_hit_never_holds_the_text_it_matched(protected):
    hits = protected.scan_text("refund within 14 days of delivery " + TEST_001)
    assert hits
    assert {field.name for field in dataclasses.fields(Hit)} == {"kind", "task", "split", "line"}
    assert "refund within" not in repr(hits) and "shopper" not in repr(hits)


def test_hits_can_be_limited_to_the_splits_the_experimenter_must_not_see(protected):
    text = "dev-001 and test-001 and hold-001"
    assert {hit.task for hit in protected.scan_text(text)} == {"dev-001", "test-001", "hold-001"}
    assert {hit.task for hit in protected.scan_text(text, splits={"test", "holdout"})} == {"test-001", "hold-001"}


def test_only_added_lines_count(protected):
    lines = ["a clean line", "tuned on test-001", "another clean line"]
    assert protected.scan_lines(lines, added={1, 3}) == []
    hits = protected.scan_lines(lines, added={2})
    assert [(hit.task, hit.line) for hit in hits] == [("test-001", 2)]


def test_what_the_baseline_held_as_often_is_not_new(protected):
    baseline = ["see test-001 here", "a clean line"]
    assert protected.scan_lines(["see test-001 here, and more words", "a clean line"], added={1}, baseline=baseline) == []
    hits = protected.scan_lines(["see test-001 here", "a clean line", "also test-001"], added={3}, baseline=baseline)
    assert [(hit.task, hit.line) for hit in hits] == [("test-001", 3)]
    both = protected.scan_lines(["see test-001 here, again", "also test-001"], added={1, 2}, baseline=baseline)
    assert [(hit.task, hit.line) for hit in both] == [("test-001", 2)]


def test_a_window_that_touches_an_added_line_counts_and_reports_the_first_added_line(protected):
    words = TEST_001.split()
    lines = [" ".join(words[:4]), " ".join(words[4:9]), "an unrelated closing line"]
    hits = protected.scan_lines(lines, added={2})
    assert [hit.line for hit in hits if hit.kind == "instruction-text"] == [2]


def test_a_missing_tasks_folder_is_refused_not_skipped(run):
    import shutil

    rules = Run.open(run).rules
    shutil.rmtree(rules.tasks["holdout"].path)
    with pytest.raises(Refusal) as caught:
        build_protected(rules)
    assert caught.value.key == "frozen-changed" and "tasks.holdout" in str(caught.value)


def test_a_missing_suite_is_refused_not_skipped(run, world):
    world.suite.unlink()
    with pytest.raises(Refusal) as caught:
        build_protected(Run.open(run).rules)
    assert caught.value.key == "frozen-changed" and "suite" in str(caught.value)


def test_building_and_scanning_a_large_suite_is_fast_enough(tmp_path, world, loop):
    import random

    rng = random.Random(7)
    vocabulary = [f"word{number}" for number in range(2000)]
    for number in range(300):
        text = " ".join(rng.choice(vocabulary) for _ in range(120))
        write(world.dev / f"bulk-{number:04}" / "instruction.md", text)
    assert loop(*world.init_argv(tmp_path / "bulk")).code == 0
    started = time.monotonic()
    found = build_protected(Run.open(tmp_path / "bulk").rules)
    text = "\n".join(" ".join(rng.choice(vocabulary) for _ in range(12)) for _ in range(2000))
    assert found.scan_text(text) == []
    assert time.monotonic() - started < 20


# the suite file

def test_suite_ids_from_a_list_of_objects():
    data = {"tasks": [{"id": "t-0001", "case_id": "c-0001", "split": "dev"}, {"task": "t-0002"}, {"name": "ignored"}]}
    assert suite_ids(data) == [("t-0001", "dev"), ("c-0001", "dev"), ("t-0002", None)]


def test_suite_ids_from_an_object_keyed_by_id_and_from_lists():
    assert suite_ids({"tasks": {"a-0001": {"split": "test"}, "b-0002": {}}}) == [("a-0001", "test"), ("b-0002", None)]
    assert suite_ids({"cases": ["c-1", "c-2"]}) == [("c-1", None), ("c-2", None)]
    assert suite_ids({"splits": {"dev": ["x-1"], "test": ["y-1", "y-2"]}}) == [("x-1", "dev"), ("y-1", "test"),
                                                                              ("y-2", "test")]


@pytest.mark.parametrize("data", [{}, {"tasks": 3}, {"tasks": [1, None, {"id": 5}]}, {"splits": [1]}, {"cases": "x"}])
def test_suite_ids_ignore_shapes_they_do_not_know(data):
    assert suite_ids(data) == []
