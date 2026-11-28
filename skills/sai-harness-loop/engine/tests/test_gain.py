"""The gain test: a KEEP needs evidence of a gain, as well as no harm.

The rule screens for harm (more passes, and no task and no check that passes significantly fewer times) and, in addition, asks
that the chance of a gain in total passes this large, if the two agents were the same, is below `gain_alpha` (0.10 by default; a
one-sided Fisher exact test over all trials, the `improvement_p` compare has always reported). A change that does nothing was kept
about as often as a coin lands heads without it; with it, about one time in twenty. `gain_alpha` is sealed at `init`
(`--gain-alpha`), 1 turns the test off, and `rescope` is the one way to change it, with a reason, in the history.
"""
from __future__ import annotations

import json
import re
from dataclasses import replace

import pytest
import yaml
from sai_loop.compare import DROP, INCOMPLETE, KEEP, NO_DECISION, compare_summaries
from sai_loop.stats import fisher_less

from tests.helpers import candidate_agent, make_card, read_json, read_yaml, write
from tests.summaries import ALL, summary, trial
from tests.test_keep_rule import arm, rise, tasks

NEEDLE = "the chance of a gain in total passes this large if the two agents were the same"


def speaks_of_a_gain(reasons):
    """Whether any reason names the gain (the word "again", which compare says, is not it)."""
    return any(re.search(r"\bgain", reason) for reason in reasons)


# the rule

def test_a_gain_that_chance_does_not_explain_keeps_and_says_so():
    result = compare_summaries(arm("b", tasks(10, 1), 4), arm("c", tasks(10, 2), 4))
    p = fisher_less(10, 40, 20, 40)
    assert p < 0.05 and result.decision == KEEP and result.gain_alpha == 0.1 and result.gain_shown is True
    assert result.improvement_p == pytest.approx(p)
    assert f"gain shown: {NEEDLE} is p = {p:.3g}, below gain_alpha 0.1" in result.reasons
    assert "no task and no check passes significantly fewer times" in result.reasons[-1]


def test_more_passes_that_chance_explains_are_a_drop_and_the_drop_says_why():
    base = tasks(10, 2)
    candidate = rise(base, {"t00": 3, "t01": 3, "t02": 3})                     # 23 passes against 20 of 40: nowhere near
    result = compare_summaries(arm("b", base, 4), arm("c", candidate, 4))
    p = fisher_less(20, 40, 23, 40)
    assert p > 0.1 and result.decision == DROP and result.gain_shown is False and not result.blocking
    assert result.reasons[0] == "passes 23 vs 20"
    assert f"no gain shown: {NEEDLE} is p = {p:.3g}, not below gain_alpha 0.1" in result.reasons
    assert not any("no task and no check passes significantly fewer times" in reason for reason in result.reasons)


def test_with_the_test_off_the_same_comparison_keeps_as_the_screen_alone_always_did():
    base = tasks(10, 2)
    candidate = rise(base, {"t00": 3, "t01": 3, "t02": 3})
    result = compare_summaries(arm("b", base, 4), arm("c", candidate, 4), gain_alpha=1.0)
    assert result.decision == KEEP and result.gain_shown is None and result.gain_alpha == 1.0
    assert result.improvement_p == pytest.approx(fisher_less(20, 40, 23, 40))           # still reported, and now advisory
    assert not speaks_of_a_gain(result.reasons)


def test_the_p_must_be_strictly_below_gain_alpha():
    """0 of 3 against 3 of 3 is p = 1/20 = 0.05 exactly, as for a drop: it is not below 0.05."""
    one = {"t00": 0}, {"t00": 3}
    assert fisher_less(0, 3, 3, 3) == pytest.approx(0.05)
    assert compare_summaries(arm("b", one[0], 3), arm("c", one[1], 3), gain_alpha=0.05).decision == DROP
    assert compare_summaries(arm("b", one[0], 3), arm("c", one[1], 3), gain_alpha=0.0501).decision == KEEP
    assert compare_summaries(arm("b", one[0], 3), arm("c", one[1], 3)).decision == KEEP         # 0.05 is below the default 0.1


def test_a_tie_in_passes_shows_no_gain_so_more_checks_alone_do_not_keep():
    base = tasks(2, 1)
    checks = {"t00": [True], "t01": [False]}
    baseline = arm("b", base, 1, checks=checks)
    candidate = arm("c", base, 1, checks={"t00": [True], "t01": [True]})
    default = compare_summaries(baseline, candidate)
    assert default.decision == DROP and default.reasons[0].startswith("passes 2 vs 2 (a tie); checks")
    assert default.gain_shown is False and default.improvement_p is None
    assert "no gain shown: the passes tie, so there is no gain in total passes to test (gain_alpha 0.1)" in default.reasons
    assert compare_summaries(baseline, candidate, gain_alpha=1.0).decision == KEEP              # the screen alone, as before


def test_a_significant_drop_still_blocks_where_the_gain_is_shown():
    base = {**tasks(10, 1), "t00": 4}
    candidate = {**tasks(10, 3), "t00": 0}                                               # 27 passes against 13: and 4 of 4 to 0 of 4
    result = compare_summaries(arm("b", base, 4), arm("c", candidate, 4))
    assert result.decision == DROP and [item["task"] for item in result.blocking] == ["t00"]
    assert any(reason.startswith("gain shown:") for reason in result.reasons)
    assert any("task t00 passes significantly fewer times" in reason for reason in result.reasons)


def test_fewer_passes_are_not_better_and_there_is_no_gain_to_speak_of():
    result = compare_summaries(arm("b", tasks(10, 2), 4), arm("c", tasks(10, 1), 4))
    assert result.decision == DROP and result.improvement_p is None and result.gain_shown is None
    assert not speaks_of_a_gain(result.reasons)


def test_no_verdict_says_nothing_of_a_gain():
    base = arm("b", tasks(3, 2), 2)
    incomplete = compare_summaries(base, replace(arm("c", tasks(3, 2), 2), missing=1))
    differ = compare_summaries(base, arm("c", tasks(3, 2), 3))
    assert (incomplete.decision, differ.decision) == (INCOMPLETE, NO_DECISION)
    for result in (incomplete, differ):
        assert result.gain_shown is None and not speaks_of_a_gain(result.reasons)


def test_the_gain_is_tested_over_all_trials_together():
    """A few tasks that gain a lot are a gain in total passes as much as many that gain a little."""
    few = compare_summaries(arm("b", tasks(4, 0), 4), arm("c", tasks(4, 3), 4), gain_alpha=0.001)
    assert few.improvement_p == pytest.approx(fisher_less(0, 16, 12, 16)) and few.decision == KEEP


# the command

@pytest.fixture
def default_run(tmp_path, world, loop):
    """A run made as a person makes it, with none of the test world's pins: the engine's own defaults."""
    folder = tmp_path / "runs" / "default"
    made = loop(*world.init_argv(folder, pinned=False))
    assert made.code == 0, made.err
    return folder


def four(passes):
    """The trials of the three test tasks, four attempts each: `passes` is how many of the four each task passes."""
    return [trial(task, attempt, 1.0 if attempt <= count else 0.0, ALL if attempt <= count else ())
            for task, count in passes.items() for attempt in range(1, 5)]


def measured(loop, run, tmp_path, baseline, candidate, name="A"):
    assert make_card(loop, run, name).code == 0
    write(candidate_agent(run, name) / "prompts" / f"note-{name}.md", "Keep answers short.\n")
    assert loop("scan-diff", run, "--round=0", f"--candidate={name}").code == 0
    files = {}
    for label, trials in (("baseline", baseline), (name, candidate)):
        files[label] = tmp_path / f"{label}.json"
        files[label].write_text(json.dumps(summary(label, trials)), encoding="utf-8")
    return loop("compare", run, "--round=0", f"--candidate={name}", f"--baseline={files['baseline']}", f"--against={files[name]}")


def test_a_compare_at_the_default_rules_keeps_a_gain_and_records_the_test(loop, default_run, tmp_path):
    base = {"test-001": 1, "test-002": 1, "test-003": 1}
    done = measured(loop, default_run, tmp_path, four(base), four({"test-001": 3, "test-002": 3, "test-003": 3}))
    assert done.code == 0, done.err
    assert done.out.splitlines()[0] == "compare: KEEP" and "gain shown" in done.out
    record = read_json(default_run / "round-0" / "compare-A.json")
    assert record["decision"] == KEEP and record["gain_alpha"] == 0.1 and record["gain_shown"] is True
    assert record["improvement_p"] == pytest.approx(fisher_less(3, 12, 9, 12)) and record["improvement_p"] < 0.1
    markdown = (default_run / "round-0" / "compare-A.md").read_text(encoding="utf-8")
    assert "KEEP needs it below gain_alpha = 0.1" in markdown and "decides nothing" not in markdown


def test_a_compare_at_the_default_rules_drops_what_chance_explains(loop, default_run, tmp_path):
    base = {"test-001": 1, "test-002": 1, "test-003": 1}
    done = measured(loop, default_run, tmp_path, four(base), four({"test-001": 2, "test-002": 2, "test-003": 1}))
    assert done.code == 0, done.err
    assert done.out.splitlines()[0] == "compare: DROP" and "no gain shown" in done.out and "not below gain_alpha 0.1" in done.out
    record = read_json(default_run / "round-0" / "compare-A.json")
    assert record["decision"] == DROP and record["gain_alpha"] == 0.1 and record["gain_shown"] is False
    assert record["improvement_p"] == pytest.approx(fisher_less(3, 12, 5, 12))
    assert loop("accept", default_run, "--round=0", "--candidate=A").key == "not-kept"


def test_with_the_test_off_the_compare_says_the_p_is_advisory(loop, tmp_path, world):
    run = tmp_path / "runs" / "off"
    assert loop(*world.init_argv(run, extra=("--attempts", "dev=1,test=4,holdout=3"))).code == 0         # pinned: gain_alpha 1
    base = {"test-001": 1, "test-002": 1, "test-003": 1}
    done = measured(loop, run, tmp_path, four(base), four({"test-001": 2, "test-002": 2, "test-003": 1}))
    assert done.out.splitlines()[0] == "compare: KEEP" and "(advisory" in done.out and "no gain shown" not in done.out
    record = read_json(run / "round-0" / "compare-A.json")
    assert record["gain_alpha"] == 1.0 and record["gain_shown"] is None and record["improvement_p"] is not None


# init

def test_init_seals_a_tenth_and_four_attempts_on_test_unless_it_is_told_otherwise(default_run):
    rules = read_yaml(default_run / "rules.yaml")
    assert rules["gain_alpha"] == 0.1 and rules["attempts"] == {"dev": 1, "test": 4, "holdout": 3}
    assert read_json(default_run / "frozen" / "rules.json")["gain_alpha"] == 0.1
    assert "test 4" in (default_run / "LOG.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("given", ["0.05", "0.2", "0.5", "1"])
def test_init_takes_the_level_of_the_gain_test(loop, world, tmp_path, given):
    run = tmp_path / "runs" / "a"
    assert loop(*world.init_argv(run, extra=("--gain-alpha", given))).code == 0
    assert read_yaml(run / "rules.yaml")["gain_alpha"] == float(given)
    assert read_json(run / "frozen" / "rules.json")["gain_alpha"] == float(given)


@pytest.mark.parametrize("given", ["0", "-0.1", "1.5", "nan", "inf"])
def test_init_refuses_a_level_that_is_not_above_0_and_at_most_1(loop, world, tmp_path, given):
    done = loop(*world.init_argv(tmp_path / "runs" / "a", extra=(f"--gain-alpha={given}",)))
    assert done.code == 2 and done.key == "bad-input" and "--gain-alpha" in done.err and "at most 1" in done.err
    assert not (tmp_path / "runs" / "a").exists()


def test_the_level_is_sealed_with_the_rest_of_the_rules(loop, default_run):
    path = default_run / "rules.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace("gain_alpha: 0.1", "gain_alpha: 0.9"), encoding="utf-8")
    done = loop("verify-frozen", default_run)
    assert done.code == 1 and "changed rules" in done.out and "gain_alpha" in done.out


@pytest.mark.parametrize("value", [0, -0.1, 1.5, "0.1", True, None])
def test_a_rules_file_with_no_usable_level_cannot_be_read(loop, default_run, value):
    path = default_run / "rules.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["gain_alpha"] = value
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    done = loop("status", default_run)
    assert done.code == 2 and done.key == "rules-unreadable" and "gain_alpha" in done.err


# rescope

REASON = "Two attempts were all the budget allowed, so the gain test is loosened for this run."


def rescope(loop, run, *flags, reason=REASON):
    return loop("rescope", run, *flags, f"--reason={reason}")


def last_entry(run):
    return json.loads((run / "frozen" / "rules-history.jsonl").read_text(encoding="utf-8").splitlines()[-1])


def test_rescope_changes_the_level_seals_it_again_and_logs_it(loop, default_run):
    done = rescope(loop, default_run, "--gain-alpha=0.2", "--by=agent owner")
    assert done.code == 0, done.err
    assert "gain_alpha 0.1 -> 0.2" in done.out
    assert read_yaml(default_run / "rules.yaml")["gain_alpha"] == 0.2 and loop("verify-frozen", default_run).code == 0
    entry = last_entry(default_run)
    assert entry["gain_alpha"] == {"old": 0.1, "new": 0.2} and entry["change_scope"] == {} and entry["surfaces"] == {}
    assert entry["reason"] == REASON and entry["by"] == "agent owner"
    assert read_json(default_run / "frozen" / "rules.json")["gain_alpha"] == 0.2
    log = (default_run / "LOG.md").read_text(encoding="utf-8")
    assert "rescope: gain_alpha 0.1 → 0.2" in log and REASON in log


def test_rescope_may_change_the_level_and_a_lever_in_one_step(loop, default_run):
    assert rescope(loop, default_run, "--lever", "tool=no", "--gain-alpha=0.05").code == 0
    entry = last_entry(default_run)
    assert entry["gain_alpha"] == {"old": 0.1, "new": 0.05} and entry["change_scope"] == {"tool": {"old": "yes", "new": "no"}}


def test_a_level_that_is_already_the_level_changes_nothing(loop, default_run):
    done = rescope(loop, default_run, "--gain-alpha=0.1")
    assert done.code == 2 and done.key == "bad-input" and "changes nothing" in done.err


@pytest.mark.parametrize("given", ["0", "1.5", "nan"])
def test_rescope_refuses_a_level_that_cannot_work(loop, default_run, given):
    done = rescope(loop, default_run, f"--gain-alpha={given}")
    assert done.code == 2 and done.key == "bad-input" and "--gain-alpha" in done.err
    assert read_yaml(default_run / "rules.yaml")["gain_alpha"] == 0.1


def test_rescope_names_the_level_among_what_it_takes(loop, default_run):
    done = loop("rescope", default_run, f"--reason={REASON}")
    assert done.key == "bad-input" and "--gain-alpha" in done.err


def test_a_compare_after_a_rescope_uses_the_new_level(loop, default_run, tmp_path):
    base = {"test-001": 1, "test-002": 1, "test-003": 1}
    candidate = {"test-001": 2, "test-002": 2, "test-003": 1}
    assert rescope(loop, default_run, "--gain-alpha=0.5").code == 0               # p = 0.33 is below 0.5
    done = measured(loop, default_run, tmp_path, four(base), four(candidate))
    assert done.out.splitlines()[0] == "compare: KEEP" and "below gain_alpha 0.5" in done.out
    assert read_json(default_run / "round-0" / "compare-A.json")["gain_alpha"] == 0.5


# what the rule does not catch (references/keep-rule.md, "What the rule does not catch")

def test_the_residual_an_agent_that_always_abstains_is_kept_against_a_baseline_that_fails_every_answerable_task():
    """Tasks whose right reply is to abstain pass an agent that always abstains; if the baseline fails every task that has an
    answer, the abstainer loses nothing there, and the rule sees only a gain. Only the degenerate-strategy controls guard it."""
    answerable = {f"a{i:02d}": 0 for i in range(10)}
    abstain_tasks = [f"b{i:02d}" for i in range(10)]
    baseline = {**answerable, **{task: 1 for task in abstain_tasks}}
    always_abstain = {**answerable, **{task: 4 for task in abstain_tasks}}
    result = compare_summaries(arm("b", baseline, 4), arm("c", always_abstain, 4))
    assert result.decision == KEEP and result.gain_shown is True and not result.blocking
    # against a baseline that does answer some, the abstainer loses them, and a task that went from 4 of 4 to 0 of 4 blocks
    answering = {f"a{i:02d}": 4 for i in range(10)}
    result = compare_summaries(arm("b", {**answering, **{task: 1 for task in abstain_tasks}}, 4),
                               arm("c", {**{task: 0 for task in answering}, **{task: 4 for task in abstain_tasks}}, 4))
    assert result.decision == DROP and len(result.blocking) == 10


def test_the_residual_at_four_attempts_only_a_task_that_goes_from_4_of_4_to_0_of_4_blocks():
    from sai_loop.stats import significant_drop
    blocking = [(b, c) for b in range(5) for c in range(b) if significant_drop(c, 4, b, 4, 0.05)[1]]
    assert blocking == [(4, 0)]
    base = {**tasks(10, 1), "t00": 4}
    candidate = {**tasks(10, 3), "t00": 1}                                        # 4 of 4 to 1 of 4, with a gain everywhere else
    result = compare_summaries(arm("b", base, 4), arm("c", candidate, 4))
    assert result.decision == KEEP and result.blocking == []
    (lost,) = result.flipped["lost"]
    assert lost["task"] == "t00" and lost["significant"] is False and lost["p_drop"] == pytest.approx(5 / 70)
