"""init and status say when a run's test attempts are too few for a real gain to be kept.

With the gain test on, a change that truly adds 15 points is kept about two times in three at two attempts per task, and seven times
in eight at four (the table of references/keep-rule.md: 30 judged tasks, a base pass rate of 51.5 %, the same gain on every task).
A run is underpowered where that chance is under 80 %: its measurements would send most real gains away. The attempts are sealed
for the run, so the note says what a new `init` should give, and states the table's assumptions beside the chance. Where the gain
test is off (gain_alpha 1) the note says that instead: a KEEP then says no more than that nothing was lost.
"""
from __future__ import annotations

import re
from dataclasses import replace

import pytest
from sai_loop import power
from sai_loop.rules import load_rules

from tests.helpers import write


def made(loop, world, tmp_path, *extra, name="r"):
    """`init` as a person runs it, with none of the test world's pins: the Result and the run."""
    run = tmp_path / "runs" / name
    done = loop(*world.init_argv(run, pinned=False, extra=extra))
    assert done.code == 0, done.err
    return done, run


def notes_of(text):
    return [line.removeprefix("note: ") for line in text.splitlines() if line.startswith("note: ")]


# the table the engine reads

def test_the_table_the_engine_reads_rises_with_the_attempts_and_reaches_the_bar_at_four():
    assert sorted(power.GAIN_KEPT) == [1, 2, 3, 4, 5, 6, 7, 8]
    shares = [power.GAIN_KEPT[k] for k in sorted(power.GAIN_KEPT)]
    assert shares == sorted(shares) and all(0 < share < 1 for share in shares)
    assert power.POWERED == 0.8 and power.least_attempts() == 4
    assert [k for k, share in power.GAIN_KEPT.items() if share < power.POWERED] == [1, 2, 3]


def test_the_assumptions_of_the_table_are_those_of_the_simulation_it_comes_from():
    from tests.power import BASE_RATES, GAIN_TRUE
    assert power.TABLE_TASKS == len(BASE_RATES) == 30
    assert power.TABLE_BASE_RATE == pytest.approx(sum(BASE_RATES) / len(BASE_RATES), abs=5e-4)
    assert power.TABLE_GAIN == GAIN_TRUE == 0.15


@pytest.mark.parametrize("attempts,expected", [(2, power.GAIN_KEPT[2]), (4, power.GAIN_KEPT[4]), (8, power.GAIN_KEPT[8]),
                                               (9, None), (40, None)])
def test_the_chance_of_keeping_a_gain_is_the_tables_and_none_above_it(attempts, expected):
    assert power.chance_of_keeping_a_gain(attempts) == expected


# init and status

def test_the_default_attempts_are_enough_and_init_and_status_say_nothing_of_the_matter(loop, world, tmp_path):
    done, run = made(loop, world, tmp_path)
    assert notes_of(done.out) == [] and "underpowered" not in done.out
    assert notes_of(loop("status", run).out) == []


@pytest.mark.parametrize("attempts", [1, 2, 3])
def test_too_few_test_attempts_are_called_underpowered_by_init_and_by_status(loop, world, tmp_path, attempts):
    done, run = made(loop, world, tmp_path, "--attempts", f"test={attempts}")
    share = f"{power.GAIN_KEPT[attempts] * 100:.0f} %"
    first, second = notes_of(done.out)
    word = "attempt" if attempts == 1 else "attempts"
    assert first.startswith(f"underpowered: at {attempts} {word} per task on the test split, a change that really adds 15 points "
                            f"is kept about {share} of the time, under the 80 % a run needs")
    assert "test=4" in first and "new `init`" in first and "sealed" in first
    assert second.startswith("that is the table of references/keep-rule.md")
    assert notes_of(loop("status", run).out) == [first, second]


@pytest.mark.parametrize("attempts", [4, 5, 6, 7, 8, 9, 20])
def test_four_attempts_and_more_are_not_called_underpowered(loop, world, tmp_path, attempts):
    done, run = made(loop, world, tmp_path, "--attempts", f"test={attempts}")
    assert notes_of(done.out) == [] and notes_of(loop("status", run).out) == []


def test_the_note_states_what_the_table_assumes_and_what_this_run_has(loop, world, tmp_path):
    done, _ = made(loop, world, tmp_path, "--attempts", "test=2")
    _, second = notes_of(done.out)
    for part in ("30 judged tasks", "a base pass rate of 51.5 %", "12 tasks pass 80 % of the time", "9 half the time",
                 "9 15 %", "a gain of 15 points on every task", "alpha 0.05", "gain_alpha 0.1",
                 "this run has 3 test tasks, fewer than that, which lowers the chance further"):
        assert part in second, part


def test_a_run_with_as_many_test_tasks_as_the_table_does_not_say_it_has_fewer(loop, world, tmp_path):
    run = tmp_path / "runs" / "many"
    for number in range(4, 31):                                    # 30 test tasks: the three fixtures and 27 more
        write(world.test / f"test-{number:03d}" / "instruction.md", f"Task {number}.\n")
    done = loop(*world.init_argv(run, pinned=False, extra=("--attempts", "test=2")))
    assert done.code == 0, done.err
    _, second = notes_of(done.out)
    assert "30 judged tasks" in second and "this run has" not in second


def test_a_level_other_than_the_tables_is_said_to_differ(loop, world, tmp_path):
    done, _ = made(loop, world, tmp_path, "--attempts", "test=2", "--gain-alpha", "0.2")
    _, second = notes_of(done.out)
    assert "this run's gain_alpha is 0.2, the table's is 0.1, so the chance differs" in second
    done, _ = made(loop, world, tmp_path, "--attempts", "test=2", "--alpha", "0.1", name="other")
    assert "this run's alpha is 0.1, the table's is 0.05, so the chance differs" in notes_of(done.out)[1]


def test_where_the_gain_test_is_off_the_note_says_so_and_does_not_call_it_underpowered(loop, world, tmp_path):
    done, run = made(loop, world, tmp_path, "--attempts", "test=2", "--gain-alpha", "1")
    (note,) = notes_of(done.out)
    assert note.startswith("the gain test is off (gain_alpha 1)") and "underpowered" not in note
    assert "a KEEP says only that nothing was lost" in note and "about 40 to 50 % of the time" in note
    assert "references/keep-rule.md" in note and notes_of(loop("status", run).out) == [note]


def test_the_notes_come_before_the_next_line_and_each_is_one_line(loop, world, tmp_path):
    done, _ = made(loop, world, tmp_path, "--attempts", "test=1")
    lines = done.out.splitlines()
    assert lines[-1].startswith("next:") and all(line.startswith("note: ") for line in lines[-3:-1])
    assert all(len(line) < 700 for line in lines)


def test_status_puts_the_notes_under_the_run_header_and_not_among_what_is_owed(loop, world, tmp_path):
    _, run = made(loop, world, tmp_path, "--attempts", "test=2")
    lines = loop("status", run).out.splitlines()
    budget = next(index for index, line in enumerate(lines) if line.startswith("budget:"))
    assert [line.startswith("note: ") for line in lines[budget + 1:budget + 3]] == [True, True]
    assert lines[budget + 3].startswith("holdout:") and not any(line.startswith("- note") for line in lines)


def test_a_rescope_that_turns_the_test_off_changes_what_status_says(loop, world, tmp_path):
    _, run = made(loop, world, tmp_path, "--attempts", "test=2")
    assert any("underpowered" in note for note in notes_of(loop("status", run).out))
    assert loop("rescope", run, "--gain-alpha=1", "--reason=The agent's owner accepts the screen alone for this run.").code == 0
    (note,) = notes_of(loop("status", run).out)
    assert note.startswith("the gain test is off")


# the unit

def test_notes_follow_the_rules_it_is_given(loop, world, tmp_path):
    _, run = made(loop, world, tmp_path)
    rules = load_rules(run)
    assert power.notes(rules) == []
    two = replace(rules, attempts={**rules.attempts, "test": 2})
    assert len(power.notes(two)) == 2 and re.search(r"about 63 %", power.notes(two)[0])
    off = replace(two, gain_alpha=1.0)
    assert len(power.notes(off)) == 1 and power.notes(off)[0].startswith("the gain test is off")
