"""init and status say when a run's judged test tasks and attempts are too few for a real gain to be kept.

With the gain test on, how often a change that truly adds 15 points is kept depends on the number of judged test tasks as much as on
the attempts: 30 tasks at four attempts keep it 88 % of the time, 10 tasks at four 44 %, and 100 at six 85 %. The rule's own numbers are
the engine's seeded simulation (sai_loop/power.py), which the tests hold to compare_summaries on the same draws, and a grid of it is
cached for the common sizes (the table of references/keep-rule.md, held to the simulation). A run is underpowered where the chance, for
its own judged tasks (the test tasks no check leaves unjudged), attempts, alpha and gain_alpha, is under 80 %: the note says both
numbers, and what a new `init` should give, since the tasks and the attempts are sealed for the run. Where the gain test is off
(gain_alpha 1) the note says that instead: a KEEP then says no more than that nothing was lost.
"""
from __future__ import annotations

import json
import re
from dataclasses import replace

import pytest
from sai_loop import power
from sai_loop.rules import load_rules

from tests.helpers import write


def add_test_tasks(world, count):
    """The test split of `count` tasks: the world's three, and more."""
    for number in range(4, count + 1):
        write(world.test / f"test-{number:03d}" / "instruction.md", f"Task {number}.\n")


def made(loop, world, tmp_path, *extra, tasks=None, name="r"):
    """`init` as a person runs it, with none of the test world's pins: the Result and the run."""
    if tasks:
        add_test_tasks(world, tasks)
    run = tmp_path / "runs" / name
    done = loop(*world.init_argv(run, pinned=False, extra=extra))
    assert done.code == 0, done.err
    return done, run


def notes_of(text):
    return [line.removeprefix("note: ") for line in text.splitlines() if line.startswith("note: ")]


def percent(share):
    return f"{share * 100:.0f} %"


# the simulation and its grid

def test_the_mix_of_the_table_is_kept_in_proportion_at_any_number_of_tasks():
    from tests.power import BASE_RATES
    assert power.base_rates(30) == BASE_RATES
    assert power.base_rates(10) == [0.80] * 4 + [0.50] * 3 + [0.15] * 3
    assert power.base_rates(3) == [0.80, 0.50, 0.15]
    assert power.base_rates(7) == [0.80] * 3 + [0.50] * 2 + [0.15] * 2           # the largest remainder goes to the first
    assert power.base_rates(1) == [0.80]
    for tasks in (1, 2, 9, 29, 31, 64, 100):
        assert len(power.base_rates(tasks)) == tasks


def test_the_simulation_is_the_rule_on_the_same_draws():
    """The rule's decision, worked out from the counts alone, is the one compare_summaries gives the same simulated pair: the
    share kept is equal, not near, for the tasks, attempts, deltas and levels below."""
    from tests.power import reference_rate
    for tasks in (3, 10, 17):
        for attempts in (1, 2, 4):
            for delta in (0.15, 0.0, -0.10):
                for gain_alpha in (0.10, 0.30, 1.0):
                    assert power.simulate(tasks, attempts, 40, delta=delta, gain_alpha=gain_alpha) == \
                        reference_rate(tasks, attempts, 40, delta=delta, gain_alpha=gain_alpha), (tasks, attempts, delta, gain_alpha)


def test_the_simulation_follows_the_levels_it_is_given():
    from tests.power import reference_rate
    assert power.simulate(20, 3, 60, alpha=0.2) == reference_rate(20, 3, 60, alpha=0.2)
    assert power.simulate(20, 3, 60, gain_alpha=0.3) > power.simulate(20, 3, 60, gain_alpha=0.05)


def test_the_simulation_is_seeded_and_the_seed_changes_it():
    assert power.simulate(10, 2, 500) == power.simulate(10, 2, 500)
    assert power.simulate(10, 2, 500, seed=1) != power.simulate(10, 2, 500)


def test_fewer_judged_tasks_than_the_minimum_can_never_be_kept():
    assert power.simulate(5, 4, 100, min_judged=6) == 0.0
    assert power.simulate(6, 4, 100, min_judged=6) > 0.0


def test_the_grid_is_the_seeded_simulation_it_says_it_is():
    assert power.GRID_TASKS == (10, 20, 30, 50, 100)
    assert power.RUNS == {1: 2000, 2: 2000, 3: 2000, 4: 2000, 5: 1000, 6: 1000, 7: 1000, 8: 1000}
    assert set(power.GRID) == {(tasks, attempts) for tasks in power.GRID_TASKS for attempts in range(1, 9)}
    for (tasks, attempts), share in power.GRID.items():
        assert share == round(power.simulate(tasks, attempts, power.RUNS[attempts]), 3), (tasks, attempts)


def test_the_thirty_task_row_of_the_grid_is_the_table_of_the_documents():
    assert power.GAIN_KEPT == {attempts: power.GRID[(30, attempts)] for attempts in range(1, 9)}
    assert (power.TABLE_TASKS, power.TABLE_GAIN, power.POWERED) == (30, 0.15, 0.8)


@pytest.mark.parametrize("tasks,attempts", [(30, 4), (10, 4), (100, 6)])
def test_the_chance_on_the_grid_is_the_grids(tasks, attempts):
    assert power.chance_of_keeping_a_gain(tasks, attempts) == power.GRID[(tasks, attempts)]


def test_the_chance_off_the_grid_is_the_simulation_and_asks_for_nothing_twice(monkeypatch):
    assert power.chance_of_keeping_a_gain(18, 4) == round(power.simulate(18, 4, power.RUNS[4]), 3)
    calls = []
    real = power.simulate
    monkeypatch.setattr(power, "simulate", lambda *args, **kwargs: calls.append(args) or real(*args, **kwargs))
    power.chance_of_keeping_a_gain(23, 3)
    power.chance_of_keeping_a_gain(23, 3)
    assert len(calls) <= 1                                     # the second answer is the first, kept


def test_the_chance_is_the_runs_own_where_its_levels_are_not_the_defaults():
    assert power.chance_of_keeping_a_gain(30, 2, gain_alpha=0.3) > power.chance_of_keeping_a_gain(30, 2)
    assert power.chance_of_keeping_a_gain(30, 2, gain_alpha=0.3) == round(power.simulate(30, 2, power.RUNS[2], gain_alpha=0.3), 3)
    assert power.chance_of_keeping_a_gain(30, 4, min_judged=31) == 0.0


def test_more_attempts_than_the_table_has_are_simulated_and_bounded():
    share = power.chance_of_keeping_a_gain(30, 12)
    assert 0.5 < share <= 1.0


def test_the_fewest_attempts_that_do_are_found_on_the_run_own_tasks():
    assert power.least_attempts(30) == 4
    assert power.least_attempts(20) == 5
    assert power.least_attempts(100) == 1
    assert power.least_attempts(10) is None and power.least_attempts(3) is None              # no number of attempts up to eight is enough


def test_every_number_of_attempts_that_does_is_listed_and_more_is_not_always_among_them():
    """At 300 tasks the chance falls with the attempts (each task is tested for a drop on its own, with no correction for how many
    there are: 300 tasks at 8 attempts keep a real gain about 72 % of the time, 1000 about 32 %), so the attempts that do are the
    first few, and no longer the later ones."""
    assert power.attempts_reaching(30) == [4, 5, 6, 7, 8] and power.attempts_reaching(20) == [5, 6, 7, 8]
    assert power.attempts_reaching(100) == [1, 2, 3, 4, 5, 6, 7, 8] and power.attempts_reaching(10) == []
    assert power.attempts_reaching(300) == [1, 2, 3, 4]
    assert 0.65 < power.chance_of_keeping_a_gain(300, 8) < 0.8


def test_a_smaller_alpha_is_what_gives_many_tasks_their_power_back():
    """What the note says where neither more tasks nor more attempts help: the drop screen blocks chance drops by the task and the
    check, at alpha, so a smaller alpha blocks fewer of them (and fewer real ones)."""
    assert power.chance_of_keeping_a_gain(300, 8, alpha=0.01) >= power.POWERED > power.chance_of_keeping_a_gain(300, 8)


def test_the_keep_rule_says_what_the_note_says_and_its_numbers_for_many_tasks_are_the_simulations():
    from tests.test_docs import KEEP_RULE
    text = " ".join(KEEP_RULE.split())
    for part in ("as the simulation gives it and not as a rule of thumb", "`--attempts test=4 (any of 1 to 4 would do)`",
                 "more judged tasks only where a larger size of the table raises the chance", "so 300 tasks at eight attempts keep a real gain about 72 % "
                 "of the time and 1000 tasks about 32 %", "the note then says to use fewer attempts, never more tasks",
                 "a smaller `--alpha` (fewer chance drops blocked, and fewer real ones) or a larger `--gain-alpha`",
                 "**2026-11-29, the note's advice.** The note had said to use more attempts, or more judged tasks, whatever the run's own numbers",
                 "The missing correction is a known limit of this rule, left open below",
                 "a correction for how many tasks and checks are tested for a drop on their own"):
        assert part in text, part
    assert round(power.chance_of_keeping_a_gain(300, 8) * 100) == 72 and round(power.chance_of_keeping_a_gain(1000, 8) * 100) == 32


# init and status

def test_the_default_test_world_has_too_few_tasks_for_its_attempts_and_the_note_says_both_numbers(loop, world, tmp_path):
    done, run = made(loop, world, tmp_path)                                            # 3 test tasks, 4 attempts, the default levels
    first, second = notes_of(done.out)
    share = percent(power.chance_of_keeping_a_gain(3, 4))
    assert first.startswith("underpowered: with 3 judged test tasks at 4 attempts per task, a change that really adds 15 points is "
                            f"kept about {share} of the time, under the 80 % a run needs")
    assert "sealed" in first and "new `init`" in first and "more judged test tasks" in first
    assert "no number of attempts up to 8 is enough with 3; 20 would do, at 5 attempts" in first
    assert "--attempts" not in first and "More is not better" not in first
    assert notes_of(loop("status", run).out) == [first, second]


def test_enough_tasks_at_the_default_attempts_say_nothing(loop, world, tmp_path):
    done, run = made(loop, world, tmp_path, tasks=30)
    assert notes_of(done.out) == [] and "underpowered" not in done.out
    assert notes_of(loop("status", run).out) == []


@pytest.mark.parametrize("tasks,attempts,fix", [(30, 2, "--attempts test=4 (any of 4 to 8 would do)"),
                                                (30, 3, "--attempts test=4 (any of 4 to 8 would do)"),
                                                (20, 4, "--attempts test=5 (any of 5 to 8 would do)")])
def test_too_few_attempts_for_the_tasks_are_said_with_the_attempts_that_would_do(loop, world, tmp_path, tasks, attempts, fix):
    done, run = made(loop, world, tmp_path, "--attempts", f"test={attempts}", tasks=tasks)
    share = percent(power.chance_of_keeping_a_gain(tasks, attempts))
    first, second = notes_of(done.out)
    assert first.startswith(f"underpowered: with {tasks} judged test tasks at {attempts} attempts per task, a change that really "
                            f"adds 15 points is kept about {share} of the time, under the 80 % a run needs")
    assert fix in first and "or more judged test tasks" in first and "sealed" in first
    assert "More is not better" not in first                                    # here more attempts only help
    assert notes_of(loop("status", run).out) == [first, second]


def test_many_tasks_at_many_attempts_are_told_to_use_fewer_attempts_and_not_more_tasks(loop, world, tmp_path):
    """300 tasks at 8 attempts keep a real gain about 72 % of the time. More tasks would keep it less often, and the fix is the
    attempts: 1 to 4 do, and 4 is the nearest to the 8 the run was sealed with. The note says why more is not better."""
    done, run = made(loop, world, tmp_path, "--attempts", "test=8", tasks=300)
    first, second = notes_of(done.out)
    share = percent(power.chance_of_keeping_a_gain(300, 8))
    assert first.startswith(f"underpowered: with 300 judged test tasks at 8 attempts per task, a change that really adds 15 points is "
                            f"kept about {share} of the time, under the 80 % a run needs")
    assert "--attempts test=4 (any of 1 to 4 would do)" in first
    assert "(or more)" not in first and "more judged test tasks" not in first
    assert ("More is not better here: each task and each check is tested for a drop on its own at alpha, with no correction for how "
            "many there are, so a drop by chance blocks a real gain more often the more tasks and attempts there are "
            "(references/keep-rule.md)") in first
    assert notes_of(loop("status", run).out) == [first, second]


@pytest.mark.parametrize("numbers,said", [([4, 5, 6, 7, 8], "4 to 8"), ([1, 2, 3, 4], "1 to 4"), ([7], "7"), ([1, 2, 3, 5], "1 to 3 and 5"),
                                          ([1, 3, 5], "1, 3 and 5"), ([1, 2, 4, 5, 7], "1 to 2, 4 to 5 and 7"), ([2, 4], "2 and 4")])
def test_the_attempts_that_do_are_said_as_the_runs_they_make(numbers, said):
    assert power._spans(numbers) == said


def advice(monkeypatch, table, count, attempts, *, default=0.5):
    """`power._fix` for a run of `count` judged test tasks sealed with `attempts`, where the chance of keeping a gain is what `table`
    says for a (tasks, attempts) and `default` for any other: the advice as a function of the chances alone."""
    from types import SimpleNamespace

    def chance(tasks, number, **levels):
        return table.get((tasks, number), default)
    monkeypatch.setattr(power, "chance_of_keeping_a_gain", chance)
    return power._fix(SimpleNamespace(alpha=0.05, gain_alpha=0.1, keep_split="test"), count, attempts, chance(count, attempts))


def test_a_tie_between_two_numbers_of_attempts_goes_to_the_fewer_and_a_gap_is_said(monkeypatch):
    """Sealed with six, where five and seven both reach it and six does not: five, and the note names the gap and why more is worse."""
    table = {(200, number): 0.9 for number in (1, 2, 3, 4, 5, 7, 8)}
    fix = advice(monkeypatch, table, 200, 6)
    assert fix.startswith("--attempts test=5 (any of 1 to 5 and 7 to 8 would do)")
    assert fix.endswith(power.MULTIPLICITY) and ", or more judged" not in fix                   # no larger size in the table to ask for


def test_a_gap_below_the_most_attempts_is_said_even_where_eight_reaches_it(monkeypatch):
    table = {(200, 1): 0.9, (200, 3): 0.9, (200, 8): 0.9}
    assert advice(monkeypatch, table, 200, 2).endswith(power.MULTIPLICITY)
    assert power.MULTIPLICITY not in advice(monkeypatch, {(200, number): 0.9 for number in range(4, 9)}, 200, 2)      # 4 to 8: more is better


def test_the_size_that_would_do_is_the_first_of_the_table_that_does_and_the_attempts_it_needs(monkeypatch):
    """Twelve tasks reach it at no number of attempts, 20 do not either, and 30 do from three attempts: the note names 30 and three."""
    table = {(30, number): 0.9 for number in range(3, 9)}
    fix = advice(monkeypatch, table, 12, 4)
    assert fix == ("more judged test tasks (no number of attempts up to 8 is enough with 12; 30 would do, at 3 attempts)")


@pytest.mark.parametrize("attempts,tasks_helped", [(8, False), (1, True)])
def test_more_judged_tasks_are_named_only_where_a_larger_size_raises_the_chance(loop, world, tmp_path, attempts, tasks_helped):
    """50 tasks at alpha 0.2 are powered at three attempts only. Sealed with eight, more tasks (100) would keep a real gain less often
    (27 % against 52 %): the note names the attempts and not the tasks. Sealed with one, 100 tasks would keep it more often (82 %
    against 49 %): it names both. In each, more attempts than three are worse, and it says why."""
    add_test_tasks(world, 50)
    done = loop(*world.init_argv(tmp_path / "runs" / "fifty", pinned=False, extra=("--attempts", f"test={attempts}", "--alpha", "0.2")))
    assert done.code == 0, done.err
    first, _ = notes_of(done.out)
    assert power.attempts_reaching(50, alpha=0.2) == [3]
    assert "--attempts test=3 (the only number of attempts that does)" in first and "More is not better here" in first
    assert ("or more judged test tasks" in first) is tasks_helped
    assert (power.chance_of_keeping_a_gain(100, attempts, alpha=0.2) > power.chance_of_keeping_a_gain(50, attempts, alpha=0.2)) is tasks_helped


def test_the_note_names_what_lowers_the_blocks_where_neither_more_tasks_nor_attempts_would_help(loop, world, tmp_path):
    """100 tasks with an alpha of 0.2 and a gain_alpha of 0.001 keep a real gain less than four times in five at every number of
    attempts, and the table has no larger size to ask for: what the note can say is what both levels do (a smaller alpha blocks fewer
    chance drops, a larger gain_alpha asks for less evidence of a gain), which the simulation holds."""
    add_test_tasks(world, 100)
    run = tmp_path / "runs" / "wide"
    done = loop(*world.init_argv(run, pinned=False, extra=("--attempts", "test=2", "--alpha", "0.2", "--gain-alpha", "0.001")))
    assert done.code == 0, done.err
    first, second = notes_of(done.out)
    assert power.attempts_reaching(100, alpha=0.2, gain_alpha=0.001) == []
    assert ("no number of attempts up to 8 is enough with 100 tasks at alpha 0.2 and gain_alpha 0.001, and no larger size the table "
            "has (up to 100 judged tasks) reaches it") in first
    assert "more judged test tasks" not in first and "--attempts" not in first
    assert ("Either a smaller --alpha (it blocks fewer chance drops, and fewer real ones) or a larger --gain-alpha (it asks for less "
            "evidence of a gain) raises it") in first and "(references/keep-rule.md)" in first
    assert "alpha 0.2 and gain_alpha 0.001 as this run has them" in second
    assert power.chance_of_keeping_a_gain(100, 8, alpha=0.05, gain_alpha=0.001) >= power.POWERED          # a smaller alpha does
    assert (power.chance_of_keeping_a_gain(100, 3, alpha=0.2, gain_alpha=0.1)
            > power.chance_of_keeping_a_gain(100, 3, alpha=0.2, gain_alpha=0.001))                         # and so does a larger gain_alpha


@pytest.mark.parametrize("tasks,attempts", [(30, 4), (30, 5), (30, 8), (30, 20), (50, 4), (100, 6)])
def test_enough_attempts_for_the_tasks_are_not_called_underpowered(loop, world, tmp_path, tasks, attempts):
    done, run = made(loop, world, tmp_path, "--attempts", f"test={attempts}", tasks=tasks)
    assert notes_of(done.out) == [] and notes_of(loop("status", run).out) == []


def test_a_single_attempt_is_said_in_the_singular(loop, world, tmp_path):
    done, _ = made(loop, world, tmp_path, "--attempts", "test=1", tasks=30)
    assert "at 1 attempt per task" in notes_of(done.out)[0]


def test_the_second_note_says_what_the_simulation_assumes_and_the_levels_the_run_has(loop, world, tmp_path):
    done, _ = made(loop, world, tmp_path, "--attempts", "test=2", tasks=30)
    _, second = notes_of(done.out)
    for part in ("that is a seeded simulation of the rule (references/keep-rule.md)", "30 judged tasks in the table's proportions",
                 "40 % pass 80 % of the time", "30 % half the time", "30 % 15 %", "a base pass rate of 51.5 %",
                 "a gain of 15 points on every task", "alpha 0.05 and gain_alpha 0.1 as this run has them"):
        assert part in second, part


def test_a_level_other_than_the_default_is_the_levels_the_chance_is_worked_out_at(loop, world, tmp_path):
    done, _ = made(loop, world, tmp_path, "--attempts", "test=2", "--gain-alpha", "0.3", "--alpha", "0.1", tasks=10)
    first, second = notes_of(done.out)
    share = percent(power.chance_of_keeping_a_gain(10, 2, alpha=0.1, gain_alpha=0.3))
    assert f"kept about {share} of the time" in first and "alpha 0.1 and gain_alpha 0.3 as this run has them" in second
    assert "so the chance differs" not in second and "the table's is" not in second          # no longer a table of another run's levels


def harbor_suite_of(world, flagged, tasks):
    """The Harbor export's suite for a run of `tasks` test tasks, the ones named in `flagged` carrying `behavior_unchecked`."""
    cases = [{"case_id": f"case-test-{number:03d}", "task_dir": f"test-{number:03d}", "split": "test",
              **({"behavior_unchecked": True} if f"test-{number:03d}" in flagged else {})} for number in range(1, tasks + 1)]
    world.suite.write_text(json.dumps({"schema": "sai-evalset/harbor-suite/1", "name": "synthetic-helpdesk", "cases": cases}), encoding="utf-8")


def test_a_task_no_check_judges_does_not_count_toward_the_tasks_the_note_names(loop, world, tmp_path):
    flagged = {f"test-{number:03d}" for number in range(1, 13)}
    add_test_tasks(world, 30)
    harbor_suite_of(world, flagged, 30)
    done, run = made(loop, world, tmp_path)
    first, _ = notes_of(done.out)
    share = percent(power.chance_of_keeping_a_gain(18, 4))
    assert first.startswith("underpowered: with 18 judged test tasks at 4 attempts per task") and f"kept about {share}" in first
    assert notes_of(loop("status", run).out)[0] == first


def test_fewer_judged_tasks_than_the_minimum_are_said_to_give_no_verdict_at_all(loop, world, tmp_path):
    flagged = {f"test-{number:03d}" for number in range(1, 26)}
    add_test_tasks(world, 30)
    harbor_suite_of(world, flagged, 30)
    done, run = made(loop, world, tmp_path)
    (note,) = notes_of(done.out)
    assert note.startswith("underpowered: this run has 5 judged test tasks, fewer than the 10 its min_judged_tasks asks for")
    assert "every compare will give NO DECISION" in note and "more judged test tasks" in note
    assert notes_of(loop("status", run).out) == [note]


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
    assert all(len(line) < 800 for line in lines)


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


def test_a_rescope_to_a_looser_gain_level_changes_the_chance_the_status_says(loop, world, tmp_path):
    _, run = made(loop, world, tmp_path, "--attempts", "test=2", tasks=30)
    before = notes_of(loop("status", run).out)[0]
    assert loop("rescope", run, "--gain-alpha=0.2", "--reason=The agent's owner takes more of the risk of a gain that is chance.").code == 0
    after = notes_of(loop("status", run).out)
    share = percent(power.chance_of_keeping_a_gain(30, 2, gain_alpha=0.2))
    assert share != re.search(r"about (\d+ %)", before).group(1)
    assert not after or f"kept about {share} of the time" in after[0]


# the unit

def test_notes_follow_the_rules_it_is_given(loop, world, tmp_path):
    _, run = made(loop, world, tmp_path, tasks=30)
    rules = load_rules(run)
    assert power.notes(rules) == []
    two = replace(rules, attempts={**rules.attempts, "test": 2})
    assert len(power.notes(two)) == 2 and f"kept about {percent(power.GRID[(30, 2)])}" in power.notes(two)[0]
    assert power.notes(two, 100) == [] or "100 judged test tasks" in power.notes(two, 100)[0]
    few = power.notes(rules, 10)
    assert "10 judged test tasks at 4 attempts per task" in few[0]
    off = replace(two, gain_alpha=1.0)
    assert len(power.notes(off)) == 1 and power.notes(off)[0].startswith("the gain test is off")
