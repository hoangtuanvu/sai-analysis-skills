"""The keep rule: more passes (or as many and more checks), and no task and no check that passes SIGNIFICANTLY fewer times.

A task's passes, and a check's, are tested one-sided with Fisher's exact test, candidate against baseline, at alpha (0.05 unless
rules.yaml says otherwise); a drop that is not significant is listed for a person to read and does not block. The rule needs a
minimum of judged tasks (min_judged_tasks), else NO DECISION. Why: a rule that no task may pass even once fewer was nearly
unreachable for a stochastic agent (30 tasks, two attempts, a true gain of 15 points: P(more passes) 86 %, P(KEEP) 1.2 %)."""
from __future__ import annotations

import json

import pytest
from sai_loop.compare import DROP, INCOMPLETE, KEEP, NO_DECISION
from sai_loop.stats import fisher_less
from sai_loop.summary import Summary, Trial

from tests.helpers import read_json
from tests.helpers import screen as compare_summaries        # the screen for harm alone: test_gain.py has the gain test

SHA = "0" * 64


def arm(name, passes, attempts, *, checks=None, void=()):
    """A summary: each task's passes of `attempts` (a dict of task to passes), and per task a check c1 that passes with the
    trial and, where `checks` gives a task's trials, c2 as that list (true or false for each attempt)."""
    trials = []
    for task, count in passes.items():
        for attempt in range(1, attempts + 1):
            ok = attempt <= count
            extra = {} if checks is None or task not in checks else {"c2": checks[task][attempt - 1]}
            trials.append(Trial(task, attempt, 1.0 if ok else 0.0, False, None, {"c1": ok, **extra},
                                {"input": 1, "cached": 0, "output": 1}, 1, 1, 1.0, f"{task}__{name}{attempt}"))
    return Summary("job", name, "test", SHA, 0, tuple(trials))


def tasks(n, passes):
    return {f"t{i:02d}": passes for i in range(n)}


def rise(base, by):
    """`base` with the tasks named in `by` (a task to its new passes) changed."""
    return {**base, **by}


# (a) more passes, or as many and more checks

def test_more_passes_with_no_drop_keeps():
    base = tasks(10, 2)
    result = compare_summaries(arm("b", base, 4), arm("c", rise(base, {"t00": 3, "t01": 3}), 4))
    assert result.decision == KEEP and result.reasons[0] == "passes 22 vs 20"


def test_not_more_passes_drops_whatever_else_is_true():
    base = tasks(10, 2)
    assert compare_summaries(arm("b", base, 4), arm("c", base, 4)).decision == DROP
    assert compare_summaries(arm("b", base, 4), arm("c", rise(base, {"t00": 1}), 4)).decision == DROP


# (b) a significant drop blocks, an insignificant one does not

def test_a_significant_drop_on_one_task_blocks_a_gain_elsewhere():
    base = {**tasks(10, 2), "t00": 4}
    candidate = {**{f"t{i:02d}": 3 for i in range(1, 10)}, "t00": 0}       # 4 of 4 -> 0 of 4: p = 1/70
    result = compare_summaries(arm("b", base, 4), arm("c", candidate, 4))
    assert result.decision == DROP and fisher_less(0, 4, 4, 4) < 0.05
    assert any("t00" in reason and "significantly fewer" in reason and "p = 0.014" in reason for reason in result.reasons)
    lost = {item["task"]: item for item in result.flipped["lost"]}
    assert lost["t00"]["significant"] is True and lost["t00"]["p_drop"] == pytest.approx(1 / 70)


def test_a_hard_drop_at_two_attempts_is_listed_and_does_not_block():
    base = {**tasks(12, 1), "t00": 2}
    candidate = {**{f"t{i:02d}": 2 for i in range(1, 12)}, "t00": 0}       # 2 of 2 -> 0 of 2: p = 1/6, and eleven tasks gain
    result = compare_summaries(arm("b", base, 2), arm("c", candidate, 2))
    assert result.decision == KEEP
    (lost,) = result.flipped["lost"]
    assert lost["task"] == "t00" and (lost["baseline"], lost["candidate"], lost["attempts"]) == (2, 0, 2)
    assert lost["p_drop"] == pytest.approx(1 / 6) and lost["significant"] is False
    assert any("t00" in reason or "not significantly" in reason for reason in result.reasons)
    assert len(result.flipped["gained"]) == 11


def test_a_significant_drop_in_a_check_blocks():
    base = tasks(10, 2)
    candidate = rise(base, {"t00": 3, "t01": 3, "t02": 3})
    declining = {task: [False, False, False, False] for task in base}                     # c2: baseline 40 of 40 vs candidate 0 of 40
    baseline = arm("b", base, 4, checks={task: [True] * 4 for task in base})
    changed = arm("c", candidate, 4, checks=declining)
    result = compare_summaries(baseline, changed)
    assert result.decision == DROP
    assert any("check c2" in reason and "significantly fewer" in reason for reason in result.reasons)


def test_a_drop_in_a_check_that_is_not_significant_is_listed_and_does_not_block():
    base = tasks(10, 2)
    candidate = rise(base, {"t00": 3, "t01": 3})
    baseline = arm("b", base, 4, checks={task: [True, True, True, True] for task in base})
    changed = arm("c", candidate, 4, checks={**{task: [True, True, True, True] for task in base}, "t05": [False, True, True, True]})
    result = compare_summaries(baseline, changed)
    assert result.decision == KEEP
    (entry,) = [item for item in result.check_changes if item["check"] == "c2"]
    assert (entry["baseline"], entry["candidate"], entry["trials"]) == (40, 39, 40) and entry["significant"] is False


def test_a_check_the_candidate_never_reports_still_counts_as_none():
    base = tasks(10, 2)
    baseline = arm("b", base, 4, checks={task: [True] * 4 for task in base})
    result = compare_summaries(baseline, arm("c", rise(base, {"t00": 3, "t01": 3}), 4))        # no c2 at all: 40 -> 0
    assert result.decision == DROP and any("check c2" in reason for reason in result.reasons)


def test_a_check_only_the_candidate_reports_cannot_block():
    base = tasks(10, 2)
    changed = arm("c", rise(base, {"t00": 3, "t01": 3}), 4, checks={task: [False] * 4 for task in base})
    assert compare_summaries(arm("b", base, 4), changed).decision == KEEP


def test_alpha_is_the_runs_and_moves_what_blocks():
    base = {**tasks(12, 1), "t00": 2}
    candidate = {**{f"t{i:02d}": 2 for i in range(1, 12)}, "t00": 0}
    baseline, changed = arm("b", base, 2), arm("c", candidate, 2)
    assert compare_summaries(baseline, changed).decision == KEEP
    assert compare_summaries(baseline, changed, alpha=0.2).decision == DROP                # 1/6 < 0.2
    assert compare_summaries(baseline, changed, alpha=0.01).decision == KEEP


# the minimum of judged tasks

def test_fewer_judged_tasks_than_the_minimum_is_no_decision():
    base = tasks(4, 2)
    baseline, changed = arm("b", base, 4), arm("c", rise(base, {"t00": 4}), 4)
    result = compare_summaries(baseline, changed, min_judged=5)
    assert result.decision == NO_DECISION and "only 4 judged tasks" in result.reasons[0] and "at least 5" in result.reasons[0]
    assert compare_summaries(baseline, changed, min_judged=4).decision == KEEP


def test_unjudged_tasks_do_not_count_toward_the_minimum():
    base = tasks(12, 2)
    baseline, changed = arm("b", base, 4), arm("c", rise(base, {"t00": 4}), 4)
    unjudged = frozenset({"t08", "t09", "t10", "t11"})
    assert compare_summaries(baseline, changed, unjudged=unjudged, min_judged=9).decision == NO_DECISION
    assert compare_summaries(baseline, changed, unjudged=unjudged, min_judged=8).decision == KEEP


def test_a_significant_drop_only_on_an_unjudged_task_does_not_block():
    """Counted, t00 going from 4 of 4 to 0 of 4 (p = 1/70) blocks; left out as unjudged, it cannot."""
    base = {**tasks(11, 2), "t00": 4}
    candidate = {**{f"t{i:02d}": 3 for i in range(1, 11)}, "t00": 0}
    baseline, changed = arm("b", base, 4), arm("c", candidate, 4)
    assert compare_summaries(baseline, changed).decision == DROP
    left_out = compare_summaries(baseline, changed, unjudged=frozenset({"t00"}))
    assert left_out.decision == KEEP and left_out.flipped["lost"] == [] and left_out.unjudged["tasks"] == ["t00"]


def test_incomplete_and_different_attempts_still_come_first():
    base = tasks(10, 2)
    gone = Summary("job", "c", "test", SHA, 1, arm("c", base, 4).trials)
    assert compare_summaries(arm("b", base, 4), gone, min_judged=99).decision == INCOMPLETE
    assert compare_summaries(arm("b", base, 4), arm("c", base, 3), min_judged=99).decision == NO_DECISION


# what the person reads before they accept

def test_the_flipped_tasks_name_their_trials_on_both_sides():
    base = {**tasks(10, 2), "t00": 0}
    candidate = {**tasks(10, 2), "t00": 2, "t01": 0}
    result = compare_summaries(arm("b", base, 2), arm("c", candidate, 2))
    gained = {item["task"]: item for item in result.flipped["gained"]}
    lost = {item["task"]: item for item in result.flipped["lost"]}
    assert set(gained) == {"t00"} and set(lost) == {"t01"}
    assert gained["t00"]["trials"]["candidate"] == [{"attempt": 1, "reward": 1.0, "trial": "t00__c1"},
                                                    {"attempt": 2, "reward": 1.0, "trial": "t00__c2"}]
    assert gained["t00"]["trials"]["baseline"][0] == {"attempt": 1, "reward": 0.0, "trial": "t00__b1"}
    assert gained["t00"]["p_gain"] == pytest.approx(fisher_less(0, 2, 2, 2)) and "p_drop" not in gained["t00"]
    assert lost["t01"]["p_drop"] == pytest.approx(1 / 6) and lost["t01"]["significant"] is False


def test_a_task_that_did_not_change_is_not_flipped():
    base = tasks(10, 1)
    result = compare_summaries(arm("b", base, 2), arm("c", rise(base, {"t00": 2}), 2))
    assert [item["task"] for item in result.flipped["gained"]] == ["t00"] and result.flipped["lost"] == []


def test_the_chance_of_a_gain_this_large_is_reported_and_decides_nothing():
    base = tasks(10, 1)
    result = compare_summaries(arm("b", base, 2), arm("c", rise(base, {"t00": 2, "t01": 2}), 2))
    assert result.decision == KEEP and 0 < result.improvement_p < 1
    assert result.improvement_p == pytest.approx(fisher_less(10, 20, 12, 20))       # 12 passes against 10 of 20 trials each


def test_the_overlap_advisory_no_longer_says_that_more_attempts_separate_the_two():
    base = tasks(10, 1)
    result = compare_summaries(arm("b", base, 2), arm("c", rise(base, {"t00": 2}), 2))
    text = " ".join(result.advisory)
    assert "overlap" in text and "more attempts would separate the two" not in text
    assert "more tasks" in text and "alike" in text


# the record and the report

def test_the_json_record_holds_alpha_the_minimum_the_p_values_and_the_flips(loop, run, tmp_path):
    from tests.helpers import make_card, read_json, write
    from tests.summaries import BASE, KEEP, summary
    assert make_card(loop, run).code == 0
    base = write(tmp_path / "b.json", json.dumps(summary("baseline", BASE)))
    keep = write(tmp_path / "k.json", json.dumps(summary("A", KEEP)))
    assert loop("compare", run, "--round=0", "--candidate=A", f"--baseline={base}", f"--against={keep}").code == 0
    record = read_json(run / "round-0" / "compare-A.json")
    assert record["schema"] == "sai-loop/compare/2" and record["alpha"] == 0.05 and record["min_judged_tasks"] == 2
    assert record["judged_tasks"] == 3 and "worse_tasks" not in record and "worse_checks" not in record
    assert set(record["flipped"]) == {"gained", "lost"} and record["improvement_p"] is not None
    assert [item["task"] for item in record["flipped"]["gained"]] == ["test-001"]
    text = (run / "round-0" / "compare-A.md").read_text(encoding="utf-8")
    assert "Read before you accept" in text and "test-001" in text and "p = " in text


# the two numbers of the rule are the run's, sealed at init

def test_init_seals_alpha_and_the_least_judged_tasks_with_their_defaults(run):
    from sai_loop.workspace import Run
    from tests.helpers import read_yaml
    data = read_yaml(run / "rules.yaml")
    assert data["alpha"] == 0.05 and data["min_judged_tasks"] == 2                      # three test tasks: half, rounded up
    assert Run.open(run).rules.alpha == 0.05 and Run.open(run).rules.min_judged_tasks == 2
    assert read_json(run / "frozen" / "rules.json")["alpha"] == 0.05


@pytest.mark.parametrize("tasks,expected", [(1, 1), (3, 2), (12, 6), (19, 10), (20, 10), (30, 10), (500, 10)])
def test_the_default_least_judged_tasks_is_ten_or_half_of_the_test_tasks(tasks, expected):
    from sai_loop.rules import default_min_judged
    assert default_min_judged(tasks) == expected


def test_init_takes_alpha_and_the_least_judged_tasks(loop, world, tmp_path):
    from tests.helpers import read_yaml
    made = tmp_path / "runs" / "own"
    done = loop(*world.init_argv(made, extra=("--alpha", "0.1", "--min-judged-tasks", "3")))
    assert done.code == 0, done.err
    data = read_yaml(made / "rules.yaml")
    assert data["alpha"] == 0.1 and data["min_judged_tasks"] == 3


@pytest.mark.parametrize("flags", [("--alpha", "0"), ("--alpha", "-0.05"), ("--alpha", "0.5"), ("--alpha", "nan"),
                                   ("--min-judged-tasks", "0"), ("--min-judged-tasks", "4")])
def test_init_refuses_numbers_the_rule_cannot_use(loop, world, tmp_path, flags):
    made = tmp_path / "runs" / "bad"
    done = loop(*world.init_argv(made, extra=flags))
    assert done.code == 2 and done.key == "bad-input" and flags[0] in done.err and not made.exists()


def test_a_hand_edit_of_alpha_is_named_by_verify_frozen(loop, run):
    from tests.helpers import edit
    edit(run / "rules.yaml", "alpha: 0.05", "alpha: 0.2")
    done = loop("verify-frozen", run)
    assert done.code == 1 and "alpha" in done.out


def test_compare_uses_the_runs_least_judged_tasks(loop, world, tmp_path):
    """Three test tasks, and the run says it needs all three: one flagged unjudged leaves two, which is no verdict."""
    from tests.helpers import make_card, write
    from tests.summaries import BASE, KEEP, summary
    from tests.test_unjudged import harbor_suite
    harbor_suite(world, flagged=("test-003",))
    made = tmp_path / "runs" / "strict"
    assert loop(*world.init_argv(made, extra=("--min-judged-tasks", "3"))).code == 0
    assert make_card(loop, made).code == 0
    from tests.helpers import sha256_of
    sha = sha256_of(world.suite)
    base = write(tmp_path / "b.json", json.dumps(summary("baseline", BASE, suite_sha256=sha)))
    keep = write(tmp_path / "k.json", json.dumps(summary("A", KEEP, suite_sha256=sha)))
    done = loop("compare", made, "--round=0", "--candidate=A", f"--baseline={base}", f"--against={keep}")
    assert done.code == 1 and done.out.splitlines()[0] == "compare: NO DECISION" and "only 2 judged tasks" in done.out
    assert read_json(made / "round-0" / "compare-A.json")["min_judged_tasks"] == 3


def test_compare_uses_the_runs_alpha(loop, world, tmp_path):
    """REGRESS_TASK loses a trial of one task (p = 0.5): a drop only a high alpha counts."""
    from tests.helpers import make_card, sha256_of, write
    from tests.summaries import BASE, REGRESS_TASK, summary
    made = tmp_path / "runs" / "loose"
    assert loop(*world.init_argv(made, extra=("--alpha", "0.2"))).code == 0
    assert make_card(loop, made).code == 0
    sha = sha256_of(world.suite)
    base = write(tmp_path / "b.json", json.dumps(summary("baseline", BASE, suite_sha256=sha)))
    cand = write(tmp_path / "r.json", json.dumps(summary("A", REGRESS_TASK, suite_sha256=sha)))
    done = loop("compare", made, "--round=0", "--candidate=A", f"--baseline={base}", f"--against={cand}")
    assert done.code == 0 and done.out.splitlines()[0] == "compare: KEEP"               # 0.5 is not below 0.2
    assert read_json(made / "round-0" / "compare-A.json")["alpha"] == 0.2
