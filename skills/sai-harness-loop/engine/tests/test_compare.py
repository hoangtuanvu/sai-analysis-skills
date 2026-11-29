"""compare: the keep rule, on two summaries of the same tasks measured the same way.

KEEP only if the candidate passes more trials (or as many and more checks), no task passes fewer times and no check passes
fewer times. A void or missing trial makes the result INCOMPLETE and different attempts per task NO DECISION: neither is a
verdict. The rule never changes with the statistics beside it."""
from __future__ import annotations

import json

import pytest
from sai_loop.hashing import tree_sha256
from sai_loop.summary import parse_summary

from tests.helpers import NOW, candidate_agent, edit, make_card, read_json, write
from tests.helpers import screen as compare_summaries        # the screen for harm alone
from tests.summaries import (
    ALL,
    ATTEMPTS_DIFFER,
    BASE,
    FEWER,
    KEEP,
    MISSING,
    REGRESS_CHECK,
    REGRESS_TASK,
    TIE_EQUAL,
    TIE_FEWER_CHECKS,
    TIE_MORE_CHECKS,
    VOID,
    summary,
    trial,
)


def parsed(arm, items, **over):
    return parse_summary(summary(arm, items, **over), arm)


def decide(items, base=BASE, **over):
    return compare_summaries(parsed("baseline", base), parsed("A", items, **over))


# the rule

def test_more_passes_keep():
    result = decide(KEEP)
    assert result.decision == "KEEP" and result.flipped["lost"] == []
    assert result.reasons[0] == "passes 4 vs 3" and "no task and no check passes significantly fewer times" in result.reasons[-1]


def test_a_tie_on_passes_with_more_checks_keeps():
    result = decide(TIE_MORE_CHECKS)
    assert result.decision == "KEEP" and "passes 3 vs 3 (a tie)" in result.reasons[0] and "checks 13 vs 12" in result.reasons[0]


def test_a_tie_on_passes_and_on_checks_drops():
    result = decide(TIE_EQUAL)
    assert result.decision == "DROP" and "not better" in result.reasons[0]


def test_a_tie_on_passes_with_fewer_checks_drops_and_lists_the_check():
    result = decide(TIE_FEWER_CHECKS)
    assert result.decision == "DROP" and "not better" in result.reasons[0]
    (entry,) = [item for item in result.check_changes if item["check"] == "answers_question"]
    assert (entry["baseline"], entry["candidate"], entry["trials"], entry["significant"]) == (4, 3, 6, False)


def test_fewer_passes_drop():
    items = [trial("test-001", 1, 0.0, ()), *BASE[1:]]
    result = decide(items)
    assert result.decision == "DROP" and result.reasons[0].startswith("passes 2 vs 3")


def test_more_passes_with_a_task_passing_fewer_times_keeps_where_the_drop_is_chance_and_lists_it():
    """test-002 goes from 2 of 2 to 1 of 2 (p = 0.5): at two attempts that is nowhere near significant."""
    result = decide(REGRESS_TASK)
    assert result.decision == "KEEP" and [item["task"] for item in result.flipped["lost"]] == ["test-002"]
    (lost,) = result.flipped["lost"]
    assert (lost["baseline"], lost["candidate"], lost["attempts"], lost["significant"]) == (2, 1, 2, False)
    assert lost["p_drop"] == pytest.approx(0.5)
    assert any("1 task passes fewer times, not significantly (test-002)" in reason and "read it before you accept" in reason
               for reason in result.reasons)


def test_more_passes_with_a_check_passing_fewer_times_keeps_where_the_drop_is_chance_and_lists_it():
    result = decide(REGRESS_CHECK)
    assert result.decision == "KEEP"
    (entry,) = [item for item in result.check_changes if item["check"] == "cites_policy"]
    assert (entry["baseline"], entry["candidate"], entry["trials"], entry["significant"]) == (5, 4, 6, False)


def test_a_check_the_candidate_never_reports_counts_as_zero_passes():
    items = [{**item, "checks": {k: v for k, v in item["checks"].items() if k != "no_forbidden"}} for item in KEEP]
    result = decide(items)
    (entry,) = [item for item in result.check_changes if item["check"] == "no_forbidden"]
    assert (entry["baseline"], entry["candidate"]) == (3, 0) and entry["direction"] == "lost"
    assert entry["p_drop"] == pytest.approx(84 / 924) and entry["significant"] is False and result.decision == "KEEP"


def test_a_check_only_the_candidate_has_cannot_regress():
    items = [{**item, "checks": {**item["checks"], "brand_new": True}} for item in KEEP]
    assert decide(items).decision == "KEEP"


def test_a_reward_below_one_is_not_a_pass():
    items = [trial("test-001", 1, 0.999, ALL), *BASE[1:]]
    assert decide(items).decision == "DROP"


def test_void_or_missing_trials_make_it_incomplete_whatever_the_numbers():
    result = decide(VOID)
    assert result.decision == "INCOMPLETE" and result.incomplete["candidate"]["void"] == [
        ("test-002", 2, "gateway lost")] and result.incomplete["baseline"]["void"] == []
    result = decide(MISSING, missing=1)
    assert result.decision == "INCOMPLETE" and result.incomplete["candidate"]["missing"] == 1
    result = compare_summaries(parsed("baseline", VOID), parsed("A", KEEP))
    assert result.decision == "INCOMPLETE" and result.incomplete["baseline"]["void"][0][0] == "test-002"


def test_different_attempts_per_task_give_no_decision():
    result = decide(ATTEMPTS_DIFFER)
    assert result.decision == "NO DECISION" and result.attempts_differ == {"test-001": (2, 3)}


def test_different_tasks_give_no_decision():
    items = [item for item in KEEP if item["task"] != "test-003"] + [trial("test-009", 1, 1.0, ALL),
                                                                     trial("test-009", 2, 1.0, ALL)]
    result = decide(items)
    assert result.decision == "NO DECISION" and set(result.attempts_differ) == {"test-003", "test-009"}


def test_incomplete_comes_before_no_decision():
    items = [*VOID, trial("test-001", 3, 1.0, ALL)]
    assert decide(items).decision == "INCOMPLETE"


def test_the_rule_does_not_move_with_the_intervals():
    result = decide(KEEP)
    assert result.decision == "KEEP" and result.advisory and "overlap" in result.advisory[0]


def test_separate_intervals_carry_no_advisory():
    tasks = [f"t{n:02}" for n in range(40)]
    weak = [trial(task, a, 1.0 if (n < 2 and a == 1) else 0.0, ALL if (n < 2 and a == 1) else ()) for n, task in
            enumerate(tasks) for a in (1, 2)]
    strong = [trial(task, a, 1.0 if n < 35 else 0.0, ALL if n < 35 else ()) for n, task in enumerate(tasks)
              for a in (1, 2)]
    result = decide(strong, base=weak)
    assert result.decision == "KEEP" and result.advisory == []
    assert result.baseline["wilson95"][1] < result.candidate["wilson95"][0]


def test_the_comparison_reports_both_arms_statistics():
    result = decide(KEEP)
    assert result.baseline["passes"] == 3 and result.candidate["passes"] == 4
    assert result.candidate["pass_pow_k"] == {"tasks": 2, "of": 3}


# the command

def prepared(loop, run, tmp_path, lever="prompt"):
    assert make_card(loop, run, lever=lever).code == 0
    return tmp_path


def put(tmp_path, name, data):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def compare(loop, run, baseline, against, name="A", round_=0):
    return loop("compare", run, f"--round={round_}", f"--candidate={name}", f"--baseline={baseline}",
                f"--against={against}")


@pytest.fixture
def carded(loop, run, tmp_path):
    assert make_card(loop, run).code == 0
    return put(tmp_path, "baseline", summary("baseline", BASE))


def test_a_keep_is_reported_and_recorded(loop, run, tmp_path, carded):
    done = compare(loop, run, carded, put(tmp_path, "keep", summary("A", KEEP)))
    assert done.code == 0, done.err
    assert done.out.splitlines()[0] == "compare: KEEP" and "passes 4 vs 3" in done.out
    assert "wrote round-0/compare-A.json and round-0/compare-A.md" in done.out
    record = read_json(run / "round-0" / "compare-A.json")
    assert record["schema"] == "sai-loop/compare/2" and record["decision"] == "KEEP" and record["round"] == 0
    assert record["candidate"] == "A" and record["split"] == "test" and record["at"] == NOW
    assert record["arms"]["baseline"]["arm"] == "baseline" and record["arms"]["baseline"]["job"] == "job-baseline"
    assert record["arms"]["baseline"]["stats"]["passes"] == 3 and record["arms"]["candidate"]["stats"]["passes"] == 4
    assert record["arms"]["candidate"]["arm"] == "A" and record["reasons"][0] == "passes 4 vs 3"
    assert record["flipped"]["lost"] == [] and record["alpha"] == 0.05 and record["min_judged_tasks"] == 2
    assert record["baseline_tree_sha256"] == tree_sha256(run / "round-0" / "agent")
    assert record["candidate_tree_sha256"] == tree_sha256(candidate_agent(run))


def test_the_markdown_report_says_who_may_read_it_and_holds_the_numbers(loop, run, tmp_path, carded):
    compare(loop, run, carded, put(tmp_path, "keep", summary("A", KEEP)))
    text = (run / "round-0" / "compare-A.md").read_text(encoding="utf-8")
    assert text.startswith("# Round 0, candidate A: KEEP")
    assert "never show it to the experimenter" in text
    assert "| passes | 3 | 4 |" in text and "Wilson" in text and "pass@k" in text and "pass^k" in text
    assert "median tool calls" in text and "median tokens" in text


def test_a_drop_exits_zero_and_lists_the_tasks_that_passed_fewer_times(loop, run, tmp_path, carded):
    done = compare(loop, run, carded, put(tmp_path, "r", summary("A", FEWER)))
    assert done.code == 0 and done.out.splitlines()[0] == "compare: DROP" and "not better" in done.out
    assert "tasks that passed fewer times: 1 (test-002 1 of 2 vs 2 of 2 (p = 0.5))" in done.out
    (lost,) = read_json(run / "round-0" / "compare-A.json")["flipped"]["lost"]
    assert lost["task"] == "test-002" and lost["significant"] is False


def test_a_kept_candidate_that_lost_a_task_says_to_read_it_before_accepting(loop, run, tmp_path, carded):
    done = compare(loop, run, carded, put(tmp_path, "r", summary("A", REGRESS_TASK)))
    assert done.code == 0 and done.out.splitlines()[0] == "compare: KEEP" and "read these trials before you accept" in done.out
    text = (run / "round-0" / "compare-A.md").read_text(encoding="utf-8")
    assert "## Read before you accept: 1 task passed fewer times, 2 passed more times" in text and "test-002" in text


def test_an_incomplete_result_exits_one_and_says_what_to_run_again(loop, run, tmp_path, carded):
    done = compare(loop, run, carded, put(tmp_path, "v", summary("A", VOID)))
    assert done.code == 1 and done.out.splitlines()[0] == "compare: INCOMPLETE"
    assert "re-run" in done.out and "test-002" in done.out and "gateway lost" in done.out
    assert read_json(run / "round-0" / "compare-A.json")["decision"] == "INCOMPLETE"
    done = compare(loop, run, carded, put(tmp_path, "m", summary("A", MISSING, missing=1)))
    assert done.code == 1 and "1 missing" in done.out


def test_no_decision_exits_one(loop, run, tmp_path, carded):
    done = compare(loop, run, carded, put(tmp_path, "a", summary("A", ATTEMPTS_DIFFER)))
    assert done.code == 1 and done.out.splitlines()[0] == "compare: NO DECISION" and "test-001" in done.out
    assert read_json(run / "round-0" / "compare-A.json")["decision"] == "NO DECISION"


def test_a_summary_of_another_suite_is_refused(loop, run, tmp_path, carded):
    done = compare(loop, run, carded, put(tmp_path, "o", summary("A", KEEP, suite_sha256="0" * 64)))
    assert done.code == 2 and done.key == "suite-mismatch" and "o.json" in done.err
    done = compare(loop, run, put(tmp_path, "ob", summary("baseline", BASE, suite_sha256="1" * 64)),
                   put(tmp_path, "k", summary("A", KEEP)))
    assert done.code == 2 and "ob.json" in done.err
    assert not (run / "round-0" / "compare-A.json").exists()


def test_the_rule_is_read_on_the_test_split_only(loop, run, tmp_path, carded):
    done = compare(loop, run, put(tmp_path, "b2", summary("baseline", BASE, split="dev")),
                   put(tmp_path, "k2", summary("A", KEEP, split="dev")))
    assert done.code == 2 and done.key == "keep-split" and "test split" in done.err and "dev" in done.err


def test_the_two_summaries_must_be_of_the_same_split(loop, run, tmp_path, carded):
    done = compare(loop, run, carded, put(tmp_path, "d", summary("A", KEEP, split="dev")))
    assert done.code == 2 and "test split" in done.err


def test_the_holdout_is_never_read_through_compare(loop, run, tmp_path, carded):
    done = compare(loop, run, put(tmp_path, "h1", summary("baseline", BASE, split="holdout")),
                   put(tmp_path, "h2", summary("A", KEEP, split="holdout")))
    assert done.code == 2 and done.key == "holdout-compare" and "sai-loop holdout" in done.err


def test_a_bad_summary_is_refused(loop, run, tmp_path, carded):
    bad = put(tmp_path, "bad", {"schema": "other"})
    done = compare(loop, run, carded, bad)
    assert done.code == 2 and done.key == "summary-schema" and "bad.json" in done.err


def test_a_changed_frozen_item_stops_compare(loop, run, tmp_path, carded, world):
    write(world.test / "test-001" / "tests" / "expected.json", "{}")
    done = compare(loop, run, carded, put(tmp_path, "k3", summary("A", KEEP)))
    assert done.code == 2 and done.key == "frozen-changed" and "tasks.test" in done.err


def test_a_candidate_needs_a_card_and_an_agent(loop, run, tmp_path, carded):
    done = compare(loop, run, carded, put(tmp_path, "k4", summary("B", KEEP)), name="B")
    assert done.code == 2 and done.key == "no-card" and "sai-loop card" in done.err
    import shutil
    shutil.rmtree(candidate_agent(run))
    done = compare(loop, run, carded, put(tmp_path, "k5", summary("A", KEEP)))
    assert done.code == 2 and done.key == "no-candidate-agent" and "round-0/candidates/A/agent" in done.err


def test_the_measured_agents_are_checked_when_the_summary_names_them(loop, run, tmp_path, carded):
    edit(candidate_agent(run) / "agent.yaml", "temperature: 0.2", "temperature: 0.2\nrecursion_limit: 20")
    base = put(tmp_path, "ba", summary("baseline", BASE, agent_tree_sha256=tree_sha256(run / "round-0" / "agent")))
    good = put(tmp_path, "ga", summary("A", KEEP, agent_tree_sha256=tree_sha256(candidate_agent(run))))
    done = compare(loop, run, base, good)
    assert done.code == 0 and "unchecked" not in done.out
    wrong = put(tmp_path, "wa", summary("A", KEEP, agent_tree_sha256=tree_sha256(run / "round-0" / "agent")))
    done = compare(loop, run, base, wrong)
    assert done.code == 2 and done.key == "summary-agent" and "wa.json" in done.err
    assert "round-0/candidates/A/agent" in done.err
    wrong_base = put(tmp_path, "wb", summary("baseline", BASE, agent_tree_sha256="0" * 64))
    done = compare(loop, run, wrong_base, good)
    assert done.code == 2 and done.key == "summary-agent" and "wb.json" in done.err and "round-0/agent" in done.err


def test_attempts_other_than_the_run_fixes_are_said_but_do_not_change_the_rule(loop, run, tmp_path):
    """Three attempts where rules.yaml registers two (a job summarised with --attempts-override): said, and the rule is applied."""
    assert make_card(loop, run).code == 0
    thrice = lambda items: [*items, *({**item, "attempt": 3} for item in items if item["attempt"] == 2)]      # noqa: E731
    done = compare(loop, run, put(tmp_path, "b3", summary("baseline", thrice(BASE))),
                   put(tmp_path, "k3", summary("A", thrice(KEEP))))
    assert done.code == 0 and "rules.yaml fixes 2 attempts" in done.out
    assert done.out.splitlines()[0] == "compare: KEEP"


def test_the_decision_is_logged_without_a_task(loop, run, tmp_path, carded):
    from tests.helpers import record_clean_controls
    assert record_clean_controls(loop, run, tmp_path).code == 0         # recorded, so the compare is made as a first one is
    compare(loop, run, carded, put(tmp_path, "r2", summary("A", FEWER)))
    log = (run / "LOG.md").read_text(encoding="utf-8")
    assert f"- {NOW} [round 0] compare A: DROP\n" in log
    assert "test-002" not in log


def test_a_second_compare_in_an_open_round_replaces_the_first(loop, run, tmp_path, carded):
    compare(loop, run, carded, put(tmp_path, "v2", summary("A", VOID)))
    compare(loop, run, carded, put(tmp_path, "k7", summary("A", KEEP)))
    assert read_json(run / "round-0" / "compare-A.json")["decision"] == "KEEP"


def test_the_round_must_be_one_the_run_has(loop, run, tmp_path, carded):
    done = compare(loop, run, carded, put(tmp_path, "k8", summary("A", KEEP)), round_=9)
    assert done.code == 2 and "rounds 0 to 5" in done.err
