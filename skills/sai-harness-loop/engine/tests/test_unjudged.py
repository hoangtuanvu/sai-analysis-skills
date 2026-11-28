"""Cases no deterministic check covers: a suite case whose expected behaviour (abstain, clarify, refuse, refer) has no typed
check carries `behavior_unchecked: true`, and a confident wrong reply passes it. So such a task may not decide a KEEP: compare
leaves it out of every count and says "unjudged: N tasks; read their replies"."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from sai_loop import suite as suite_module
from sai_loop.compare import NO_DECISION
from sai_loop.suite import unjudged_tasks
from sai_loop.summary import parse_summary
from sai_loop.workspace import Run

from tests.harbor_jobs import job_from_summary
from tests.helpers import candidate_agent, make_card, read_json, sha256_of, write
from tests.helpers import screen as compare_summaries        # the screen for harm alone
from tests.summaries import ALL, BASE, KEEP, replaced, summary, trial

SPLITS = (("dev", ("dev-001", "dev-002")), ("test", ("test-001", "test-002", "test-003")),
          ("holdout", ("hold-001", "hold-002")))


def harbor_suite(world, flagged=(), *, keyed=False):
    """world.suite as the Harbor export writes it (sai-evalset/harbor-suite/1), the cases named flagged unchecked."""
    cases = []
    for split, tasks in SPLITS:
        for task in tasks:
            case = {"case_id": f"case-{task}", "task_dir": task, "task_name": f"synthetic/{task}", "split": split}
            if task in flagged:
                case["behavior_unchecked"] = True
            cases.append(case)
    data = {"schema": "sai-evalset/harbor-suite/1", "name": "synthetic-helpdesk",
            "cases": {case["case_id"]: case for case in cases} if keyed else cases}
    world.suite.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return sha256_of(world.suite)


@pytest.fixture
def flagged_run(tmp_path, world, loop):
    sha = harbor_suite(world, flagged=("test-003",))
    folder = tmp_path / "runs" / "flagged"
    assert loop(*world.init_argv(folder)).code == 0
    return folder, sha


def put(tmp_path, name, data):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def compare(loop, run, base, cand):
    return loop("compare", run, "--round=0", "--candidate=A", f"--baseline={base}", f"--against={cand}")


# the suite

def test_the_cases_a_suite_flags_are_found_by_the_runs_task_names(flagged_run):
    folder, _ = flagged_run
    run = Run.open(folder)
    assert unjudged_tasks(run, "test") == frozenset({"test-003"})
    assert unjudged_tasks(run, "dev") == frozenset() and unjudged_tasks(run, "holdout") == frozenset()


def test_a_suite_keyed_by_case_id_is_read_the_same(tmp_path, world, loop):
    harbor_suite(world, flagged=("dev-001", "test-002"), keyed=True)
    assert loop(*world.init_argv(tmp_path / "runs" / "keyed")).code == 0
    run = Run.open(tmp_path / "runs" / "keyed")
    assert unjudged_tasks(run, "test") == {"test-002"} and unjudged_tasks(run, "dev") == {"dev-001"}


@pytest.mark.parametrize("value", [False, "yes", 1, None])
def test_only_a_true_flag_counts(tmp_path, world, loop, value):
    harbor_suite(world)
    data = json.loads(world.suite.read_text(encoding="utf-8"))
    data["cases"][2]["behavior_unchecked"] = value
    world.suite.write_text(json.dumps(data), encoding="utf-8")
    assert loop(*world.init_argv(tmp_path / "runs" / "v")).code == 0
    assert unjudged_tasks(Run.open(tmp_path / "runs" / "v"), "test") == frozenset()


def test_a_suite_with_no_flags_has_no_unjudged_task(run):
    assert unjudged_tasks(Run.open(run), "test") == frozenset()


def test_a_flag_on_a_case_with_one_name_counts(tmp_path, world, loop):
    (world.suite).write_text(json.dumps({"cases": [{"id": "test-001", "behavior_unchecked": True}]}), encoding="utf-8")
    assert loop(*world.init_argv(tmp_path / "runs" / "one")).code == 0
    assert unjudged_tasks(Run.open(tmp_path / "runs" / "one"), "test") == {"test-001"}


def test_the_module_reads_names_the_harbor_export_gives(tmp_path, world, loop):
    harbor_suite(world)
    assert loop(*world.init_argv(tmp_path / "runs" / "names")).code == 0
    lookup = suite_module.task_lookup(Run.open(tmp_path / "runs" / "names"))
    assert lookup["case-test-001"] == ("test-001", "test") and lookup["synthetic/test-002"] == ("test-002", "test")
    assert lookup["test-003"] == ("test-003", "test") and lookup["case-hold-001"] == ("hold-001", "holdout")


# the rule

def parsed(arm, trials, sha, **over):
    return parse_summary(summary(arm, trials, suite_sha256=sha, **over), arm)


GAIN_ONLY_ON_THE_UNJUDGED = replaced(BASE, trial("test-003", 1, 1.0, ALL))
LOSS_ONLY_ON_THE_UNJUDGED = replaced(KEEP, trial("test-003", 1, 0.0, ()))


def test_a_gain_only_on_an_unjudged_task_does_not_keep(flagged_run):
    _, sha = flagged_run
    result = compare_summaries(parsed("b", BASE, sha), parsed("A", GAIN_ONLY_ON_THE_UNJUDGED, sha),
                               unjudged=frozenset({"test-003"}))
    assert result.decision == "DROP" and "not better" in result.reasons[0]
    assert compare_summaries(parsed("b", BASE, sha), parsed("A", GAIN_ONLY_ON_THE_UNJUDGED, sha)).decision == "KEEP"


def test_a_loss_only_on_an_unjudged_task_is_left_out_of_the_drops(flagged_run):
    _, sha = flagged_run
    base, cand = parsed("b", BASE, sha), parsed("A", LOSS_ONLY_ON_THE_UNJUDGED, sha)
    counted = compare_summaries(base, cand)
    assert [item["check"] for item in counted.check_changes if item["direction"] == "lost"] == ["cites_policy"]
    result = compare_summaries(base, cand, unjudged=frozenset({"test-003"}))
    assert result.decision == "KEEP" and all(item["direction"] != "lost" for item in result.check_changes)
    assert result.flipped["lost"] == []


def test_the_statistics_are_of_the_judged_trials_only(flagged_run):
    _, sha = flagged_run
    result = compare_summaries(parsed("b", BASE, sha), parsed("A", KEEP, sha), unjudged=frozenset({"test-003"}))
    assert result.baseline["trials"] == 4 and result.baseline["passes"] == 3 and "test-003" not in result.baseline["per_task"]
    assert result.candidate["passes"] == 4 and result.baseline["pass_at_k"] == {"tasks": 2, "of": 2}


def test_the_unjudged_tasks_present_are_reported(flagged_run):
    _, sha = flagged_run
    result = compare_summaries(parsed("b", BASE, sha), parsed("A", KEEP, sha), unjudged=frozenset({"test-003", "test-999"}))
    assert result.unjudged == {"tasks": ["test-003"], "trials": {"baseline": 2, "candidate": 2}}
    assert compare_summaries(parsed("b", BASE, sha), parsed("A", KEEP, sha)).unjudged == {
        "tasks": [], "trials": {"baseline": 0, "candidate": 0}}


def test_where_every_task_is_unjudged_nothing_is_decided(flagged_run):
    _, sha = flagged_run
    every = frozenset({"test-001", "test-002", "test-003"})
    result = compare_summaries(parsed("b", BASE, sha), parsed("A", KEEP, sha), unjudged=every)
    assert result.decision == NO_DECISION and "unjudged" in result.reasons[0] and "read their replies" in result.reasons[0]


def test_a_void_trial_of_an_unjudged_task_still_makes_it_incomplete(flagged_run):
    _, sha = flagged_run
    void = replaced(KEEP, trial("test-003", 2, None, (), void=True, reason="gateway lost"))
    result = compare_summaries(parsed("b", BASE, sha), parsed("A", void, sha), unjudged=frozenset({"test-003"}))
    assert result.decision == "INCOMPLETE"


def test_different_attempts_of_an_unjudged_task_are_still_no_decision(flagged_run):
    _, sha = flagged_run
    more = [*KEEP, trial("test-003", 3, 1.0, ALL)]
    result = compare_summaries(parsed("b", BASE, sha), parsed("A", more, sha), unjudged=frozenset({"test-003"}))
    assert result.decision == NO_DECISION and result.attempts_differ == {"test-003": (2, 3)}


# the command

def test_the_command_says_unjudged_and_leaves_those_tasks_out(loop, flagged_run, tmp_path):
    folder, sha = flagged_run
    assert make_card(loop, folder).code == 0
    base = put(tmp_path, "base", summary("baseline", BASE, suite_sha256=sha))
    done = compare(loop, folder, base, put(tmp_path, "cand", summary("A", GAIN_ONLY_ON_THE_UNJUDGED, suite_sha256=sha)))
    assert done.code == 0 and done.out.splitlines()[0] == "compare: DROP"
    assert "unjudged: 1 task; read their replies" in done.out
    record = read_json(folder / "round-0" / "compare-A.json")
    assert record["unjudged"] == {"tasks": ["test-003"], "trials": {"baseline": 2, "candidate": 2}}
    assert record["arms"]["baseline"]["stats"]["trials"] == 4
    text = (folder / "round-0" / "compare-A.md").read_text(encoding="utf-8")
    assert "## Unjudged" in text and "read their replies" in text and "test-003" in text and "confident wrong reply" in text


def test_the_unjudged_tasks_are_said_for_every_decision(loop, flagged_run, tmp_path):
    folder, sha = flagged_run
    make_card(loop, folder)
    void = replaced(KEEP, trial("test-001", 2, None, (), void=True, reason="gateway lost"))
    done = compare(loop, folder, put(tmp_path, "b", summary("baseline", BASE, suite_sha256=sha)),
                   put(tmp_path, "c", summary("A", void, suite_sha256=sha)))
    assert done.code == 1 and "unjudged: 1 task; read their replies" in done.out


def test_nothing_is_said_where_nothing_is_unjudged(loop, run, tmp_path):
    from tests.helpers import summary_files
    make_card(loop, run)
    files = summary_files(tmp_path)
    done = compare(loop, run, files["baseline"], files["keep"])
    assert "unjudged" not in done.out and "## Unjudged" not in (run / "round-0" / "compare-A.md").read_text(encoding="utf-8")
    assert read_json(run / "round-0" / "compare-A.json")["unjudged"]["tasks"] == []


def test_unjudged_tasks_never_make_a_keep_through_accept(loop, flagged_run, tmp_path):
    folder, sha = flagged_run
    make_card(loop, folder)
    write(candidate_agent(folder) / "prompts" / "n.md", "Keep answers short.\n")
    assert loop("scan-diff", folder, "--round=0", "--candidate=A").code == 0
    done = compare(loop, folder, put(tmp_path, "b", summary("baseline", BASE, suite_sha256=sha)),
                   put(tmp_path, "c", summary("A", GAIN_ONLY_ON_THE_UNJUDGED, suite_sha256=sha)))
    assert done.out.splitlines()[0] == "compare: DROP"
    assert loop("accept", folder, "--round=0", "--candidate=A").key == "not-kept"


# summarize

def test_summarize_says_which_of_the_jobs_tasks_are_unjudged(loop, flagged_run, tmp_path):
    folder, _ = flagged_run
    job = job_from_summary(tmp_path / "job", summary("baseline", BASE))
    done = loop("summarize", job, f"--run={folder}", "--split=test", "--arm=baseline", f"--out={tmp_path / 's.json'}")
    assert done.code == 0, done.err
    assert "unjudged: 1 task; read their replies" in done.out


def test_summarize_is_silent_where_nothing_is_unjudged(loop, run, tmp_path):
    job = job_from_summary(tmp_path / "job", summary("baseline", BASE))
    done = loop("summarize", job, f"--run={run}", "--split=test", "--arm=baseline", f"--out={tmp_path / 's.json'}")
    assert "unjudged" not in done.out


# the harbor hint

def test_every_harbor_run_hint_names_the_agent():
    """Harbor's default agent is the oracle, which solves every task: a hint to run a job must name its agent with -a."""
    root = Path(__file__).resolve().parents[2]
    found = []
    for path in [*(root / "engine" / "sai_loop").glob("*.py"), *(root / "references").glob("*.md")]:
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"harbor run", text):
            if not re.search(r"(^|\s)-a\s+\S+", text[match.start():match.start() + 240]):
                found.append(f"{path.name}:{text[:match.start()].count(chr(10)) + 1}")
    assert not found, found
