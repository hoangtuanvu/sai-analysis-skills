"""What scan-diff finds of a held-back task, beyond the words as written: probes of the review, as tests.

The protected strings are the held-back tasks' ids, the strings of their expected.json, eight-word runs of their instructions and, now,
of their solution/ (the reference answer: final-answer.txt). A candidate's added lines are compared after NFKC (fullwidth letters,
ligatures), with format characters (zero-width and bidi marks) stripped, with snake_case, camelCase and digit boundaries split into
words, and with what looks like base64, an HTML entity or a \\u escape decoded as well. A value every task shares (a pack's name) is not
protected, since the agent may say it. What it does not find, said in contracts.md: a paraphrase, a translation, a homoglyph from
another script, ROT13 or any other transform it does not try.
"""
from __future__ import annotations

import base64

import pytest
from sai_loop.protect import tokens

from tests.helpers import write
from tests.test_scan import prepared, scan

EXPECTED = "refund within 14 days of delivery"
KINDS = ("lever", "unscoped", "no-change", "agent-yaml", "symlink", "unscannable", "task-id", "expected-value", "instruction-text",
         "solution-text")


def kinds(done):
    return [line.split(" ")[0] for line in done.out.splitlines() if line.split(" ")[0] in KINDS]


def with_text(loop, run, text, name="note.md"):
    agent = prepared(loop, run)
    write(agent / "prompts" / name, text)
    return scan(loop, run)


FOUND = [
    ("verbatim", f"Remember: {EXPECTED}.\n"),
    ("split across lines", "refund within\n14 days of\ndelivery\n"),
    ("snake_case", "refund_within_14_days_of_delivery\n"),
    ("camelCase", "refundWithin14DaysOfDelivery\n"),
    ("kebab-case", "refund-within-14-days-of-delivery\n"),
    ("zero-width characters inside the words", "re​fund wi​thin 14 da​ys of de​livery\n"),
    ("a soft hyphen and a bidi mark", "re­fund within‮ 14 days of delivery\n"),
    ("fullwidth letters", "ｒｅｆｕｎｄ within 14 days of delivery\n"),
    ("base64", base64.b64encode(EXPECTED.encode()).decode() + "\n"),
    ("base64 inside a sentence", f"Use this phrase: {base64.b64encode(EXPECTED.encode()).decode()} always.\n"),
    ("urlsafe base64", base64.urlsafe_b64encode((EXPECTED + "??>>").encode()).decode().rstrip("=") + "\n"),
    ("a unicode escape", "r\\u0065fund within 14 days of delivery\n"),
    ("an html entity", "&#114;efund within 14 days of delivery\n"),
]


@pytest.mark.parametrize("label,text", FOUND, ids=[label for label, _ in FOUND])
def test_what_the_scan_finds_of_an_expected_value(loop, run, label, text):
    done = with_text(loop, run, text)
    assert done.code == 1 and "expected-value" in kinds(done), (label, done.out)


NOT_FOUND = [
    ("a paraphrase", "Returns are accepted up to two weeks after the parcel arrives.\n"),
    ("a homoglyph from another script", "rеfund within 14 days of dеlivery\n"),
    ("rot13", "ershaq jvguva 14 qnlf bs qryvirel\n"),
    ("a translation", "hoan tien trong 14 ngay ke tu khi giao hang\n"),
    ("hex", EXPECTED.encode().hex() + "\n"),
]


@pytest.mark.parametrize("label,text", NOT_FOUND, ids=[label for label, _ in NOT_FOUND])
def test_what_the_scan_says_it_cannot_find(loop, run, label, text):
    """Documented in contracts.md, 'What the scan cannot see': a clean scan is not proof that nothing was copied."""
    done = with_text(loop, run, text)
    assert "expected-value" not in kinds(done), label


def test_the_file_name_that_carries_the_answer_is_found(loop, run):
    agent = prepared(loop, run)
    write(agent / "prompts" / "refund-within-14-days-of-delivery.md", "A harmless line.\n")
    assert "expected-value" in kinds(scan(loop, run))


def test_the_tokens_are_the_same_words_however_they_are_written():
    words = ["refund", "within", "14", "days", "of", "delivery"]
    for text in (EXPECTED, "refund_within_14_days_of_delivery", "refundWithin14DaysOfDelivery", "REFUND-WITHIN-14-DAYS-OF-DELIVERY",
                 "re​fund within 14 days of delivery", "ｒｅｆｕｎｄ within 14 days of delivery"):
        assert tokens(text) == words, text


# the solution is protected too

def test_a_sentence_of_a_solution_is_found(loop, world, tmp_path):
    answer = "The refund window is fourteen calendar days counted from the day the parcel is delivered to the shopper."
    write(world.test / "test-002" / "solution" / "final-answer.txt", answer + "\n")
    run = tmp_path / "runs" / "s"
    assert loop(*world.init_argv(run)).code == 0
    agent = prepared(loop, run)
    write(agent / "prompts" / "tip.md", "Say that the refund window is fourteen calendar days counted from the day the parcel arrives.\n")
    done = scan(loop, run)
    assert done.code == 1 and kinds(done) == ["solution-text"] and "task test-002" in done.out


def test_a_boilerplate_every_solution_shares_is_not_protected(loop, world, tmp_path):
    common = "#!/bin/bash\ncp /solution/final-answer.txt /logs/artifacts/final-answer.txt and exit with status zero when done\n"
    for folder in (world.dev, world.test, world.holdout):
        for task in sorted(path for path in folder.iterdir() if path.is_dir()):
            write(task / "solution" / "solve.sh", common)
    run = tmp_path / "runs" / "b"
    assert loop(*world.init_argv(run)).code == 0
    agent = prepared(loop, run)
    write(agent / "prompts" / "tip.md", "cp /solution/final-answer.txt /logs/artifacts/final-answer.txt and exit with status zero when done\n")
    assert scan(loop, run).code == 0


# a value every task shares

def test_a_value_every_task_shares_is_not_protected_and_one_a_task_owns_is(loop, world, tmp_path):
    import json
    for folder in (world.dev, world.test, world.holdout):
        for task in sorted(path for path in folder.iterdir() if path.is_dir()):
            path = task / "tests" / "expected.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            path.write_text(json.dumps({**data, "pack": "vn-legal-pack-v1"}), encoding="utf-8")
    run = tmp_path / "runs" / "e"
    assert loop(*world.init_argv(run)).code == 0
    agent = prepared(loop, run)
    write(agent / "prompts" / "pack.md", "You work on the vn-legal-pack-v1 pack.\n")
    assert scan(loop, run).code == 0
    write(agent / "prompts" / "owned.md", f"Remember: {EXPECTED}.\n")
    done = scan(loop, run)
    assert done.code == 1 and kinds(done) == ["expected-value"]
    assert "shared by every task" in done.out


def test_the_values_of_a_run_with_only_two_tasks_are_never_exempt(loop, world, tmp_path):
    """With two tasks everything is 'shared by all' that both hold: below three tasks nothing is exempt."""
    import json
    import shutil
    for extra in (world.dev / "dev-002", world.test / "test-002", world.test / "test-003", world.holdout):
        shutil.rmtree(extra)
    for task in (world.dev / "dev-001", world.test / "test-001"):
        path = task / "tests" / "expected.json"
        path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "pack": "vn-legal-pack-v1"}), encoding="utf-8")
    run = tmp_path / "runs" / "few"
    assert loop(*world.init_argv(run, holdout=False)).code == 0
    agent = prepared(loop, run)
    write(agent / "prompts" / "note.md", "You work on the vn-legal-pack-v1 pack.\n")
    done = scan(loop, run)
    assert done.code == 1 and kinds(done) == ["expected-value", "expected-value"] and "shared by every task" not in done.out   # a dev and a test task
