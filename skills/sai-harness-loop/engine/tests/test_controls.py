"""controls: the degenerate-strategy controls of a run, recorded, and what they do to the keep rule.

A verifier that scores a reply can be passed by a reply that is no answer, and the keep rule keeps what raises the scores. Where
the agent under study fails every answerable task, an agent that always abstains gains on every task whose right reply is to
abstain and loses nothing, so the rule sees a gain and keeps it. The guard is five control arms measured on the test split with
Harbor, before the first compare: the oracle (every task must pass), nop (none may) and three agents that use no model, Abstain,
Echo and CiteAll, which the Harbor export writes. `sai-loop controls` records them, in `controls.json`, and flags the suite
GAMEABLE where a degenerate control passes more than a floor of the judged tasks (10 % unless `init` says otherwise, sealed with
the rules), or as large a share as the baseline does. `compare` gives NO DECISION until they are recorded and the suite is not
gameable, unless the person gives `--without-controls REASON --by ROLE`; `status` says what is owed.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from sai_loop import ledger, provenance
from sai_loop.summary import load_summary
from sai_loop.workspace import Run

from tests.helpers import (CONTROL_AGENTS, TEST_ROLE, TEST_TASKS, control_files, control_trials, controls_argv, drive,
                           read_json, read_yaml, register_controls, sha256_of, summary_files, write)
from tests.summaries import summary, trial
from tests.test_unjudged import harbor_suite

pytestmark = pytest.mark.strict_controls

TEN = tuple(f"test-{n:03d}" for n in range(1, 11))
REASON = "the owner accepts a suite that is not checked for this run"


@pytest.fixture
def ten(tmp_path, world, loop):
    """A run whose test split has ten tasks, so that a share of 10 % is one task."""
    for n in range(4, 11):
        write(world.test / f"test-{n:03d}" / "instruction.md", f"Task {n}.\n")
    folder = tmp_path / "runs" / "ten"
    assert loop(*world.init_argv(folder)).code == 0
    return folder


def record(loop, run, tmp_path, *extra, **files):
    return loop(*controls_argv(run, control_files(tmp_path / "c", **files), *extra))


def log_of(run):
    return (Path(run) / "LOG.md").read_text(encoding="utf-8")


def candidate(loop, run, tmp_path):
    """A candidate with a card and a clean scan, not yet compared."""
    drive(loop, run, tmp_path, outcome=None)


def compare(loop, run, tmp_path, *extra, against="keep"):
    files = summary_files(tmp_path)
    return loop("compare", run, "--round=0", "--candidate=A", f"--baseline={files['baseline']}",
                f"--against={files[against]}", *extra)


def status_of(loop, run):
    done = loop("status", run)
    assert done.code == 0, done.err
    return done.out


def owed(text):
    return text.split("\nowed:\n", 1)[1]                 # the list under the header: a bullet may say "owed:" itself


# ---- recording --------------------------------------------------------------------------------------------------------------

def test_the_five_controls_are_recorded_and_a_clean_suite_is_not_gameable(loop, run, tmp_path):
    files = control_files(tmp_path / "c")
    done = loop(*controls_argv(run, files))
    assert done.code == 0, done.err
    assert "recorded controls.json: 5 controls on test, 3 judged tasks" in done.out and "the suite is not gameable" in done.out
    data = read_json(run / "controls.json")
    assert data["schema"] == "sai-loop/controls/1" and data["split"] == "test" and data["by"] == TEST_ROLE
    assert data["again"] is None and data["floor"] == 0.1 and data["judged"] == 3 and data["unjudged"] == []
    assert data["gameable"] == [] and data["baseline"] is None and data["task_digests"] == {}
    assert list(data["arms"]) == ["oracle", "nop", "abstain", "echo", "cite-all"]
    assert data["arms"]["oracle"]["passed"] == list(TEST_TASKS) and data["arms"]["oracle"]["passes"] == 3
    assert data["arms"]["abstain"] == {"summary_sha256": sha256_of(files["abstain"]), "job": "job-abstain",
                                       "agent": "sai_controls:Abstain", "trials": 3, "passes": 0, "passed": []}
    entry = ledger.latest(Run.open(run), "controls")
    assert entry["file"] == "controls.json" and entry["file_sha256"] == sha256_of(run / "controls.json")
    assert entry["summaries"] == {name: sha256_of(path) for name, path in files.items()}
    assert entry["gameable"] == [] and entry["by"] == TEST_ROLE and entry["again"] is None
    assert f"controls recorded by {TEST_ROLE}: the suite is not gameable" in log_of(run)


def test_a_degenerate_control_that_passes_more_than_the_floor_makes_the_suite_gameable(loop, run, tmp_path):
    done = record(loop, run, tmp_path, echo=("test-001",))
    assert done.code == 1, done.err                                 # recorded, and it found what it reports
    data = read_json(run / "controls.json")
    assert data["gameable"] == [{"control": "echo", "why": "floor", "passes": 1, "judged": 3, "share": 0.3333, "than": 0.1}]
    assert data["arms"]["echo"]["passed"] == ["test-001"] and data["arms"]["abstain"]["passes"] == 0
    assert "GAMEABLE: echo passes 1 of 3 judged tasks (33 %), more than the floor of 10 %" in done.out
    assert "echo: test-001" in done.out                             # which tasks are weak, for the experts
    assert f"controls recorded by {TEST_ROLE}: the suite is GAMEABLE (echo)" in log_of(run)
    assert ledger.latest(Run.open(run), "controls")["gameable"] == ["echo"]


def test_every_degenerate_control_is_held_to_the_floor(loop, run, tmp_path):
    done = record(loop, run, tmp_path, abstain=("test-001",), cite_all=("test-002",))
    assert done.code == 1
    assert [item["control"] for item in read_json(run / "controls.json")["gameable"]] == ["abstain", "cite-all"]
    assert "GAMEABLE: abstain passes 1 of 3 judged tasks (33 %)" in done.out and "GAMEABLE: cite-all passes 1 of 3" in done.out
    assert "abstain: test-001; cite-all: test-002" in done.out and "(abstain, cite-all)" in log_of(run)


@pytest.mark.parametrize("passes,gameable", [(0, False), (1, False), (2, True), (10, True)])
def test_a_control_is_gameable_only_above_the_floor(loop, ten, tmp_path, passes, gameable):
    done = loop(*controls_argv(ten, control_files(tmp_path / "c", tasks=TEN, abstain=TEN[:passes])))
    assert done.code == (1 if gameable else 0), done.out + done.err
    assert bool(read_json(ten / "controls.json")["gameable"]) is gameable


@pytest.mark.parametrize("passes,gameable", [(3, False), (4, True)])
def test_the_floor_is_the_one_init_sealed(loop, world, tmp_path, passes, gameable):
    for n in range(4, 11):
        write(world.test / f"test-{n:03d}" / "instruction.md", f"Task {n}.\n")
    folder = tmp_path / "runs" / "floor"
    assert loop(*world.init_argv(folder, extra=("--controls-floor", "0.3"))).code == 0
    done = loop(*controls_argv(folder, control_files(tmp_path / "c", tasks=TEN, echo=TEN[:passes])))
    assert done.code == (1 if gameable else 0) and read_json(folder / "controls.json")["floor"] == 0.3


def test_a_task_no_check_judges_does_not_count_toward_a_control(tmp_path, world, loop):
    """An abstention no check covers is passed by a refusal: the loop leaves it out of every count, so the controls do too."""
    sha = harbor_suite(world, flagged=("test-003",))
    folder = tmp_path / "runs" / "flagged"
    assert loop(*world.init_argv(folder)).code == 0
    done = loop(*controls_argv(folder, control_files(tmp_path / "c", abstain=("test-003",), echo=("test-003",), suite_sha256=sha)))
    assert done.code == 0, done.out + done.err
    data = read_json(folder / "controls.json")
    assert data["judged"] == 2 and data["unjudged"] == ["test-003"] and data["arms"]["abstain"]["passes"] == 0
    assert data["arms"]["oracle"]["passed"] == ["test-001", "test-002"]         # the oracle still has to pass it: checked, not counted
    assert "1 unjudged" in done.out


def test_the_oracle_must_pass_every_task_even_an_unjudged_one(tmp_path, world, loop):
    sha = harbor_suite(world, flagged=("test-003",))
    folder = tmp_path / "runs" / "flagged"
    assert loop(*world.init_argv(folder)).code == 0
    done = loop(*controls_argv(folder, control_files(tmp_path / "c", oracle=("test-001", "test-002"), suite_sha256=sha)))
    assert done.code == 2 and done.key == "controls-broken" and "oracle" in done.err and "test-003" in done.err


# ---- the baseline -----------------------------------------------------------------------------------------------------------

def test_a_control_that_passes_a_share_as_large_as_the_baselines_is_gameable_even_under_the_floor(loop, ten, tmp_path):
    """The agent under study passes 2 of 20 trials (10 %), and Abstain 1 of 10 tasks (10 %, which the floor allows): the
    baseline does no better than an agent that refuses, so a gain over it says nothing."""
    baseline = control_trials((TEN[0],), tasks=TEN, attempts=2)
    done = loop(*controls_argv(ten, control_files(tmp_path / "c", tasks=TEN, abstain=(TEN[1],), baseline=baseline)))
    assert done.code == 1, done.out + done.err
    data = read_json(ten / "controls.json")
    assert data["gameable"] == [{"control": "abstain", "why": "baseline", "passes": 1, "judged": 10, "share": 0.1, "than": 0.1}]
    assert data["baseline"] == {"summary_sha256": sha256_of(tmp_path / "c" / "baseline.json"), "job": "job-baseline",
                                "arm": "baseline", "trials": 20, "passes": 2}
    assert "GAMEABLE: abstain passes 1 of 10 judged tasks (10 %), as large a share as the baseline's 2 of 20 trials (10 %)" in done.out


def test_a_baseline_that_does_better_than_every_control_leaves_the_suite_clean(loop, ten, tmp_path):
    baseline = control_trials(TEN[:3], tasks=TEN, attempts=2)
    done = loop(*controls_argv(ten, control_files(tmp_path / "c", tasks=TEN, abstain=(TEN[3],), baseline=baseline)))
    assert done.code == 0, done.out + done.err
    assert read_json(ten / "controls.json")["baseline"]["passes"] == 6


def test_a_control_that_passes_nothing_is_never_gameable_whatever_the_baseline_does(loop, ten, tmp_path):
    done = loop(*controls_argv(ten, control_files(tmp_path / "c", tasks=TEN, baseline=control_trials((), tasks=TEN, attempts=2))))
    assert done.code == 0, done.out + done.err


def test_the_baseline_must_be_the_summary_of_the_agent_under_study(loop, ten, tmp_path):
    baseline = control_trials(TEN[:3], tasks=TEN, attempts=2)
    files = control_files(tmp_path / "c", tasks=TEN, baseline=baseline)
    done = loop(*controls_argv(ten, files))
    assert done.code == 0                                           # the fixture registered it against round-0/agent
    other = tmp_path / "d"
    elsewhere = control_files(other, tasks=TEN, baseline=baseline)
    data = json.loads(elsewhere["baseline"].read_text(encoding="utf-8"))
    data["agent_tree_sha256"] = "1" * 64                           # a summary that names another agent than the folder's
    elsewhere["baseline"].write_text(json.dumps(data), encoding="utf-8")
    done = loop(*controls_argv(ten, elsewhere, "--again=a second record"))
    assert done.code == 2 and done.key == "summary-agent"


# ---- what a control must be -------------------------------------------------------------------------------------------------

def test_the_oracle_must_pass_every_task_and_nothing_is_recorded_where_it_does_not(loop, run, tmp_path):
    done = record(loop, run, tmp_path, oracle=("test-001", "test-002"))
    assert done.code == 2 and done.key == "controls-broken", done.err
    assert "oracle" in done.err and "test-003" in done.err and "fix the eval with the experts" in done.err
    assert not (run / "controls.json").exists() and ledger.latest(Run.open(run), "controls") is None


def test_nop_must_pass_no_task(loop, run, tmp_path):
    done = record(loop, run, tmp_path, nop=("test-002",))
    assert done.code == 2 and done.key == "controls-broken" and "nop" in done.err and "test-002" in done.err


def test_the_oracle_must_pass_every_attempt_and_nop_fail_every_one(loop, run, tmp_path):
    oracle = control_trials(TEST_TASKS, attempts=2)
    oracle[1] = trial("test-001", 2, 0.0)
    done = record(loop, run, tmp_path, trials={"oracle": oracle})
    assert done.code == 2 and done.key == "controls-broken" and "test-001" in done.err


def test_one_attempt_is_enough_and_a_degenerate_control_that_passes_in_any_attempt_passes_the_task(loop, run, tmp_path):
    echo = control_trials((), attempts=2)
    echo[3] = trial("test-002", 2, 1.0)                             # the second attempt of one task passes
    done = record(loop, run, tmp_path, trials={"echo": echo})
    assert done.code == 1, done.out + done.err
    assert read_json(run / "controls.json")["arms"]["echo"]["passed"] == ["test-002"]
    assert read_json(run / "controls.json")["arms"]["echo"]["trials"] == 6


def test_a_control_that_misses_a_task_is_incomplete(loop, run, tmp_path):
    done = record(loop, run, tmp_path, trials={"echo": control_trials((), only=("test-001", "test-002"))})
    assert done.code == 2 and done.key == "controls-incomplete" and "echo" in done.err and "test-003" in done.err
    assert not (run / "controls.json").exists()


def test_a_task_whose_only_trial_is_void_is_incomplete_and_a_void_beside_a_good_trial_is_not(loop, run, tmp_path):
    done = record(loop, run, tmp_path, trials={"nop": control_trials((), void={("test-002", 1)})})
    assert done.code == 2 and done.key == "controls-incomplete" and "nop" in done.err and "test-002" in done.err
    done = record(loop, run, tmp_path, trials={"nop": control_trials((), attempts=2, void={("test-002", 1)})})
    assert done.code == 0, done.err


# ---- who says what each summary is -----------------------------------------------------------------------------------------

def test_every_control_is_given_once_and_no_other_name(loop, run, tmp_path):
    files = control_files(tmp_path / "c")
    missing = {name: path for name, path in files.items() if name not in ("echo", "cite-all")}
    done = loop(*controls_argv(run, missing))
    assert done.code == 2 and done.key == "controls-names" and "echo" in done.err and "cite-all" in done.err
    done = loop(*controls_argv(run, {**files, "always-yes": files["echo"]}))
    assert done.code == 2 and done.key == "controls-names" and "always-yes" in done.err
    done = loop(*controls_argv(run, files, "--summary", f"echo={files['echo']}"))
    assert done.code == 2 and done.key == "controls-names" and "echo" in done.err and "twice" in done.err
    done = loop("controls", str(run), "--summary", "echo")
    assert done.code == 2 and done.key == "controls-names" and "NAME=FILE" in done.err
    assert not (run / "controls.json").exists()


def test_the_summaries_go_through_the_same_checks_a_compares_do(loop, run, tmp_path):
    files = control_files(tmp_path / "c")
    other = control_files(tmp_path / "other", suite_sha256="0" * 64)
    assert loop(*controls_argv(run, {**files, "echo": other["echo"]})).key == "suite-mismatch"
    dev = json.loads(files["echo"].read_text(encoding="utf-8"))
    for split, key in (("dev", "keep-split"), ("holdout", "holdout-compare")):
        path = tmp_path / f"{split}.json"
        path.write_text(json.dumps({**dev, "split": split}), encoding="utf-8")
        assert loop(*controls_argv(run, {**files, "echo": path})).key == key


@pytest.mark.strict_ledger
def test_a_summary_the_ledger_does_not_hold_is_refused(loop, run, tmp_path):
    done = loop(*controls_argv(run, control_files(tmp_path / "c")))
    assert done.code == 2 and done.key == "summary-unregistered"


def test_a_summary_made_for_another_arm_is_refused(loop, run, tmp_path):
    files = control_files(tmp_path / "c")
    files["echo"], files["abstain"] = files["abstain"], files["echo"]
    done = loop(*controls_argv(run, files))
    assert done.code == 2 and done.key == "controls-arm" and "abstain" in done.err and "echo" in done.err


register_all = register_controls


@pytest.mark.strict_ledger
def test_a_summary_of_a_job_that_ran_another_agent_is_refused(loop, run, tmp_path):
    files = control_files(tmp_path / "c")
    register_all(run, files, agents={"echo": "langgraph"})
    done = loop(*controls_argv(run, files))
    assert done.code == 2 and done.key == "controls-arm" and "langgraph" in done.err and "sai_controls:Echo" in done.err


@pytest.mark.strict_ledger
@pytest.mark.parametrize("name", list(CONTROL_AGENTS))
@pytest.mark.parametrize("runner", [{"agent_kwargs": ["pool"]}, {"agent_kwargs": ["refusal", "x"]}, {"import_path": "evil:Agent"},
                                    {"agent_kwargs": ["pool"], "import_path": "evil:Agent"}])
def test_a_control_that_ran_with_an_option_is_refused(loop, run, tmp_path, name, runner):
    """A control is the agent as the export wrote it, with nothing handed to it: `--ak pool=<a file of one reference>` makes CiteAll
    pass nothing, and an import path makes Harbor run another class than the name says. Neither reads back as the control."""
    files = control_files(tmp_path / "c")
    register_all(run, files, runners={name: runner})
    done = loop(*controls_argv(run, files))
    assert done.code == 2 and done.key == "controls-options" and name in done.err
    assert all(word in done.err for word in [*runner.get("agent_kwargs", []), *([runner["import_path"]] if "import_path" in runner else [])])
    assert not (run / "controls.json").exists()


@pytest.mark.strict_ledger
@pytest.mark.parametrize("options", [{"kwargs": {"pool": "/private/one-ref.json"}}, {"kwargs": {"refusal": "no"}},
                                     {"import_path": "evil:Agent"}])
def test_a_job_that_ran_cite_all_with_a_pool_of_its_own_is_refused_as_summarize_wrote_it(loop, run, tmp_path, options):
    """The whole chain, with the config.json the reviewer described: the job's config names `sai_controls:CiteAll` and an option,
    `summarize` records both, and `controls` refuses the arm and names the option and never its value."""
    from tests.harbor_jobs import job_from_summary
    files = control_files(tmp_path / "plan")
    made = {}
    for name, path in files.items():
        job = job_from_summary(tmp_path / f"job-{name}", json.loads(path.read_text(encoding="utf-8")), name=f"job-{name}",
                               agent=CONTROL_AGENTS[name], options=options if name == "cite-all" else None)
        out = tmp_path / "summaries" / f"{name}.json"
        assert loop("summarize", job, f"--run={run}", "--split=test", f"--arm={name}", f"--out={out}").code == 0
        made[name] = out
    done = loop(*controls_argv(run, made))
    assert done.code == 2 and done.key == "controls-options" and "cite-all" in done.err
    assert "one-ref" not in done.err and not (run / "controls.json").exists()


@pytest.mark.strict_ledger
def test_each_control_is_the_agent_harbor_names_for_it(loop, run, tmp_path):
    files = control_files(tmp_path / "c")
    register_all(run, files)
    assert loop(*controls_argv(run, files)).code == 0
    assert [read_json(run / "controls.json")["arms"][name]["agent"] for name in files] == [CONTROL_AGENTS[name] for name in files]


@pytest.mark.strict_ledger
def test_the_controls_must_have_run_the_same_task_versions(loop, run, tmp_path):
    files = control_files(tmp_path / "c")
    same = {task: f"digest-{task}" for task in TEST_TASKS}
    register_all(run, files, digests={name: (same if name != "echo" else {**same, "test-002": "another"}) for name in files})
    done = loop(*controls_argv(run, files))
    assert done.code == 2 and done.key == "controls-tasks-differ" and "test-002" in done.err and "the other controls" in done.err


@pytest.mark.strict_ledger
def test_the_digests_the_controls_agree_on_are_kept_for_compare(loop, run, tmp_path):
    files = control_files(tmp_path / "c")
    same = {task: f"digest-{task}" for task in TEST_TASKS}
    register_all(run, files, digests={name: same for name in files})
    assert loop(*controls_argv(run, files)).code == 0
    assert read_json(run / "controls.json")["task_digests"] == same


@pytest.mark.strict_ledger
def test_five_harbor_jobs_summarised_by_summarize_are_recorded_as_the_controls(loop, run, tmp_path):
    """The whole chain with nothing registered by a helper: each control's job (its config.json naming the agent Harbor ran: a
    custom agent is its `module:Class`, as a real job's is) is summarised into the run's ledger, one attempt of each task, and
    controls reads what summarize wrote."""
    from tests.harbor_jobs import job_from_summary
    files = control_files(tmp_path / "plan", abstain=("test-001",))
    made = {}
    for name, path in files.items():
        job = job_from_summary(tmp_path / f"job-{name}", json.loads(path.read_text(encoding="utf-8")), name=f"job-{name}",
                               agent=CONTROL_AGENTS[name])
        out = tmp_path / "summaries" / f"{name}.json"
        done = loop("summarize", job, f"--run={run}", "--split=test", f"--arm={name}", f"--out={out}")
        assert done.code == 0, done.err
        made[name] = out
    done = loop(*controls_argv(run, made))
    assert done.code == 1, done.out + done.err                      # abstain passes one task of three: gameable
    data = read_json(run / "controls.json")
    assert [data["arms"][name]["agent"] for name in made] == [CONTROL_AGENTS[name] for name in made]
    assert data["gameable"][0]["control"] == "abstain" and data["arms"]["abstain"]["passed"] == ["test-001"]
    assert set(data["task_digests"]) == set(TEST_TASKS)             # the content hashes the jobs hold, which agree


# ---- a record is never replaced ---------------------------------------------------------------------------------------------

def test_a_second_record_is_refused_and_again_keeps_the_first_beside_the_new_one(loop, run, tmp_path):
    assert record(loop, run, tmp_path).code == 0
    first = (run / "controls.json").read_bytes()
    done = loop(*controls_argv(run, control_files(tmp_path / "d", echo=("test-001",))))
    assert done.code == 2 and done.key == "controls-exist" and (run / "controls.json").read_bytes() == first
    done = loop(*controls_argv(run, control_files(tmp_path / "d", echo=("test-001",)), "--again=the first echo job lost a trial"))
    assert done.code == 1, done.out + done.err
    assert (run / "controls-1.json").read_bytes() == first
    assert read_json(run / "controls.json")["again"] == "the first echo job lost a trial"
    assert len([entry for entry in ledger.entries(Run.open(run)) if entry["kind"] == "controls"]) == 2
    assert "again: the first echo job lost a trial" in log_of(run)


@pytest.mark.strict_roles
def test_the_role_that_recorded_the_controls_is_required(loop, run, tmp_path):
    done = loop(*controls_argv(run, control_files(tmp_path / "c")))
    assert done.code == 2 and "--by" in done.err and "required" in done.err and not (run / "controls.json").exists()


def test_a_reason_that_holds_a_held_back_task_is_refused(loop, run, tmp_path, world):
    assert record(loop, run, tmp_path).code == 0
    sentence = (world.test / "test-001" / "instruction.md").read_text(encoding="utf-8").splitlines()[0]
    done = loop(*controls_argv(run, control_files(tmp_path / "d"), f"--again={sentence}"))
    assert done.code == 2 and done.key == "leak"


# ---- compare ----------------------------------------------------------------------------------------------------------------

def test_compare_gives_no_decision_while_the_controls_are_owed(loop, run, tmp_path):
    candidate(loop, run, tmp_path)
    done = compare(loop, run, tmp_path)
    assert done.code == 1 and "compare: NO DECISION" in done.out
    assert "controls owed" in done.out and "sai-loop controls" in done.out
    record_ = read_json(run / "round-0" / "compare-A.json")
    assert record_["decision"] == "NO DECISION" and record_["reasons"][0].startswith("controls owed")
    assert record_["controls"] == {"state": "owed", "file_sha256": None, "gameable": [], "waived": None}
    assert record_["flipped"] == {"gained": [], "lost": []} and record_["improvement_p"] is None     # no verdict was worked out
    assert "controls owed" in (run / "round-0" / "compare-A.md").read_text(encoding="utf-8")
    assert ledger.latest(Run.open(run), "compare", round=0, candidate="A")["decision"] == "NO DECISION"


def test_a_no_decision_for_the_controls_is_not_accepted(loop, run, tmp_path):
    candidate(loop, run, tmp_path)
    assert compare(loop, run, tmp_path).code == 1
    done = loop("accept", run, "--round=0", "--candidate=A")
    assert done.code == 2 and done.key == "not-kept"


def test_compare_gives_no_decision_where_the_suite_is_gameable(loop, run, tmp_path):
    candidate(loop, run, tmp_path)
    assert record(loop, run, tmp_path, echo=("test-001",)).code == 1
    done = compare(loop, run, tmp_path)
    assert done.code == 1 and "compare: NO DECISION" in done.out
    assert "suite gameable: echo passes 1 of 3 judged tasks (33 %)" in done.out
    record_ = read_json(run / "round-0" / "compare-A.json")
    assert record_["reasons"][0].startswith("suite gameable: echo") and record_["controls"]["state"] == "gameable"
    assert record_["controls"]["gameable"] == [{"control": "echo", "why": "floor", "passes": 1, "judged": 3, "share": 0.3333,
                                                "than": 0.1}]
    assert record_["controls"]["file_sha256"] == sha256_of(run / "controls.json") and record_["controls"]["waived"] is None


def test_a_clean_record_lets_the_rule_decide_and_the_compare_names_the_record(loop, run, tmp_path):
    candidate(loop, run, tmp_path)
    assert record(loop, run, tmp_path).code == 0
    done = compare(loop, run, tmp_path)
    assert done.code == 0 and "compare: KEEP" in done.out
    assert read_json(run / "round-0" / "compare-A.json")["controls"] == {
        "state": "clean", "file_sha256": sha256_of(run / "controls.json"), "gameable": [], "waived": None}


def test_the_controls_are_checked_after_the_other_reasons_for_no_verdict(loop, run, tmp_path):
    """Void trials are INCOMPLETE whatever the controls say, and the controls are looked at only once there is a verdict to
    block."""
    candidate(loop, run, tmp_path)
    done = compare(loop, run, tmp_path, against="void")
    assert done.code == 1 and "compare: INCOMPLETE" in done.out
    assert read_json(run / "round-0" / "compare-A.json")["controls"]["state"] == "owed"


def test_the_person_may_compare_without_the_controls_and_the_record_says_so(loop, run, tmp_path):
    candidate(loop, run, tmp_path)
    done = compare(loop, run, tmp_path, f"--without-controls={REASON}", "--by=agent owner")
    assert done.code == 0 and "compare: KEEP" in done.out, done.out + done.err
    assert f"advisory: compared without the controls (controls owed): {REASON}" in done.out
    record_ = read_json(run / "round-0" / "compare-A.json")
    assert record_["controls"] == {"state": "owed", "file_sha256": None, "gameable": [], "waived": REASON}
    assert record_["by"] == "agent owner" and record_["decision"] == "KEEP"
    assert f"without the controls (controls owed): {REASON}" in "\n".join(record_["advisory"])
    entry = ledger.latest(Run.open(run), "compare", round=0, candidate="A")
    assert entry["controls_waived"] == REASON and entry["by"] == "agent owner"
    assert f"compare A: KEEP; by agent owner; without the controls: {REASON}" in log_of(run)
    assert f"without the controls: {REASON}" in (run / "round-0" / "compare-A.md").read_text(encoding="utf-8")


def test_the_person_may_compare_without_the_controls_where_the_suite_is_gameable(loop, run, tmp_path):
    candidate(loop, run, tmp_path)
    assert record(loop, run, tmp_path, echo=("test-001",)).code == 1
    done = compare(loop, run, tmp_path, f"--without-controls={REASON}", "--by=agent owner")
    assert done.code == 0, done.out + done.err
    assert "compared without the controls (suite gameable: echo passes 1 of 3 judged tasks (33 %)" in done.out
    record_ = read_json(run / "round-0" / "compare-A.json")
    assert record_["controls"]["state"] == "gameable" and record_["controls"]["waived"] == REASON


@pytest.mark.strict_roles
def test_a_compare_without_the_controls_needs_a_role_and_changes_nothing_without_one(loop, run, tmp_path):
    candidate(loop, run, tmp_path)
    done = compare(loop, run, tmp_path, f"--without-controls={REASON}")
    assert done.code == 2 and done.key == "bad-input" and "--by" in done.err and "--without-controls" in done.err
    assert not (run / "round-0" / "compare-A.json").exists()


def test_a_waiver_is_refused_where_the_controls_are_recorded_and_clean(loop, run, tmp_path):
    candidate(loop, run, tmp_path)
    assert record(loop, run, tmp_path).code == 0
    done = compare(loop, run, tmp_path, f"--without-controls={REASON}", "--by=agent owner")
    assert done.code == 2 and done.key == "bad-input" and "--without-controls" in done.err
    assert not (run / "round-0" / "compare-A.json").exists()


def test_a_waiver_that_holds_a_held_back_task_is_refused(loop, run, tmp_path, world):
    candidate(loop, run, tmp_path)
    sentence = (world.test / "test-001" / "instruction.md").read_text(encoding="utf-8").splitlines()[0]
    done = compare(loop, run, tmp_path, f"--without-controls={sentence}", "--by=agent owner")
    assert done.code == 2 and done.key == "leak"


def test_compare_holds_the_baseline_to_the_recorded_controls_too(loop, ten, tmp_path):
    """The controls were recorded before the baseline was measured, so the baseline is held to them at compare: Abstain passes
    1 of 10 tasks, which the floor allows, and the baseline passes none of its trials."""
    assert loop(*controls_argv(ten, control_files(tmp_path / "c", tasks=TEN, abstain=(TEN[0],)))).code == 0
    candidate(loop, ten, tmp_path)
    base = tmp_path / "base.json"
    base.write_text(json.dumps(summary("baseline", control_trials((), tasks=TEN, attempts=2))), encoding="utf-8")
    cand = tmp_path / "cand.json"
    cand.write_text(json.dumps(summary("A", control_trials(TEN[:5], tasks=TEN, attempts=2))), encoding="utf-8")
    done = loop("compare", ten, "--round=0", "--candidate=A", f"--baseline={base}", f"--against={cand}")
    assert done.code == 1 and "compare: NO DECISION" in done.out
    assert "suite gameable: abstain passes 1 of 10 judged tasks (10 %), as large a share as the baseline's 0 of 20 trials (0 %)" in done.out
    record_ = read_json(ten / "round-0" / "compare-A.json")
    assert record_["controls"]["state"] == "gameable" and record_["controls"]["gameable"][0]["why"] == "baseline"


def test_a_baseline_that_does_better_than_the_controls_lets_compare_decide(loop, ten, tmp_path):
    assert loop(*controls_argv(ten, control_files(tmp_path / "c", tasks=TEN, abstain=(TEN[0],)))).code == 0
    candidate(loop, ten, tmp_path)
    base = tmp_path / "base.json"
    base.write_text(json.dumps(summary("baseline", control_trials(TEN[:2], tasks=TEN, attempts=2))), encoding="utf-8")
    cand = tmp_path / "cand.json"
    cand.write_text(json.dumps(summary("A", control_trials(TEN[:5], tasks=TEN, attempts=2))), encoding="utf-8")
    done = loop("compare", ten, "--round=0", "--candidate=A", f"--baseline={base}", f"--against={cand}")
    assert done.code == 0 and read_json(ten / "round-0" / "compare-A.json")["controls"]["state"] == "clean"


def register_pair(run, files, *, baseline_digests, candidate_digests):
    """The baseline and the candidate's summaries as `summarize` would register them, each for the agent it ran."""
    from sai_loop.hashing import tree_sha256_as_run
    folder = Path(run) / "round-0"
    for name, where, digests in (("baseline", folder / "agent", baseline_digests),
                                 ("keep", folder / "candidates" / "A" / "agent", candidate_digests)):
        data = load_summary(files[name])
        placed: dict[str, list] = {}
        for item in data.trials:
            placed.setdefault(item.task, []).append(item)
        provenance.register(Run.open(run), files[name], data, fingerprint=None, job_path=None,
                            agent={"tree_sha256": tree_sha256_as_run(where), "source": "named", "trials": 0}, runner={},
                            digests=digests, coverage_={**provenance.coverage(2, sorted(placed), placed), "missing": []},
                            override=None)


@pytest.mark.strict_ledger
def test_a_baseline_that_ran_other_task_versions_than_the_controls_is_refused(loop, run, tmp_path):
    files = control_files(tmp_path / "c")
    versions = {task: f"digest-{task}" for task in TEST_TASKS}
    register_all(run, files, digests={name: versions for name in files})
    assert loop(*controls_argv(run, files)).code == 0
    candidate(loop, run, tmp_path)
    pair = summary_files(tmp_path)
    other = {**versions, "test-002": "another version"}            # the baseline and the candidate agree: the controls ran other tasks
    register_pair(run, pair, baseline_digests=other, candidate_digests=other)
    done = loop("compare", run, "--round=0", "--candidate=A", f"--baseline={pair['baseline']}", f"--against={pair['keep']}")
    assert done.code == 2 and done.key == "controls-tasks-differ" and "test-002" in done.err and "baseline" in done.err
    assert not (run / "round-0" / "compare-A.json").exists()


@pytest.mark.strict_ledger
def test_a_baseline_that_ran_the_tasks_the_controls_ran_is_compared(loop, run, tmp_path):
    files = control_files(tmp_path / "c")
    versions = {task: f"digest-{task}" for task in TEST_TASKS}
    register_all(run, files, digests={name: versions for name in files})
    assert loop(*controls_argv(run, files)).code == 0
    candidate(loop, run, tmp_path)
    pair = summary_files(tmp_path)
    register_pair(run, pair, baseline_digests=versions, candidate_digests=versions)
    done = loop("compare", run, "--round=0", "--candidate=A", f"--baseline={pair['baseline']}", f"--against={pair['keep']}")
    assert done.code == 0, done.out + done.err


def test_a_record_edited_by_hand_is_refused_by_compare(loop, run, tmp_path):
    candidate(loop, run, tmp_path)
    assert record(loop, run, tmp_path, echo=("test-001",)).code == 1
    data = read_json(run / "controls.json")
    data["gameable"], data["arms"]["echo"]["passed"], data["arms"]["echo"]["passes"] = [], [], 0
    (run / "controls.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    done = compare(loop, run, tmp_path)
    assert done.code == 2 and done.key == "controls-edited" and not (run / "round-0" / "compare-A.json").exists()


# ---- status -----------------------------------------------------------------------------------------------------------------

def test_status_lists_the_controls_owed_first_with_the_commands_that_make_them(loop, run):
    text = status_of(loop, run)
    assert "controls: owed" in text
    first = owed(text).strip().splitlines()[0]
    assert first.startswith("- controls owed")
    for part in ("-a oracle", "-a nop", "sai_controls:Abstain", "sai_controls:Echo", "sai_controls:CiteAll", "HARBOR_TELEMETRY=0",
                 "-k 1", "sai-loop summarize <job> --run", "--arm <oracle|nop|abstain|echo|cite-all>", "sai-loop controls",
                 "--summary oracle=<file>", "--summary cite-all=<file>", "--by <role>", "--split test"):
        assert part in first, part
    assert "PYTHONPATH=<that new folder>" in first and "controls folder" in first
    assert f"sai-loop controls-env {run} --out <a new folder>" in first and "the frozen suite" in first
    assert "PYTHONPATH=<that controls folder>" not in first                   # the export's own folder is never the one to import


def test_status_says_the_controls_are_recorded_and_owes_nothing_for_them(loop, run, tmp_path):
    assert record(loop, run, tmp_path).code == 0
    text = status_of(loop, run)
    assert "controls: recorded, the suite is not gameable" in text and "controls owed" not in owed(text)


def test_status_says_where_the_suite_is_gameable_and_what_follows(loop, run, tmp_path):
    assert record(loop, run, tmp_path, echo=("test-001",)).code == 1
    text = status_of(loop, run)
    assert "controls: recorded, the suite is GAMEABLE (echo)" in text
    first = owed(text).strip().splitlines()[0]
    assert first.startswith("- controls say the suite is gameable (echo passes 1 of 3 judged tasks)")
    assert "fix the eval with the experts" in first and "new run" in first and "--without-controls REASON --by ROLE" in first


def test_status_says_a_compare_went_ahead_without_the_controls(loop, run, tmp_path):
    candidate(loop, run, tmp_path)
    assert compare(loop, run, tmp_path, f"--without-controls={REASON}", "--by=agent owner").code == 0
    text = status_of(loop, run)
    assert "controls: waived by agent owner" in text and "controls owed" not in owed(text)


def test_status_names_a_record_that_was_edited(loop, run, tmp_path):
    assert record(loop, run, tmp_path).code == 0
    (run / "controls.json").write_text((run / "controls.json").read_text(encoding="utf-8") + "\n", encoding="utf-8")
    text = status_of(loop, run)
    assert "controls: recorded, but controls.json isn't what `sai-loop controls` wrote" in text
    assert owed(text).strip().splitlines()[0].startswith("- controls.json isn't what")


def test_the_controls_line_comes_after_the_holdout_and_before_the_decisions(loop, run):
    lines = status_of(loop, run).splitlines()
    assert lines.index(next(line for line in lines if line.startswith("controls:"))) == lines.index("decisions:") - 1


# ---- the floor, sealed ------------------------------------------------------------------------------------------------------

def test_init_seals_the_floor_with_the_rules(run):
    assert read_yaml(run / "rules.yaml")["controls_floor"] == 0.1
    assert read_json(run / "frozen" / "rules.json")["controls_floor"] == 0.1


def test_the_floor_is_whatever_init_was_given(loop, world, tmp_path):
    folder = tmp_path / "runs" / "other"
    assert loop(*world.init_argv(folder, extra=("--controls-floor", "0.25"))).code == 0
    assert read_yaml(folder / "rules.yaml")["controls_floor"] == 0.25
    assert read_json(folder / "frozen" / "rules.json")["controls_floor"] == 0.25


@pytest.mark.parametrize("bad", ["-0.1", "0.51", "1", "2"])
def test_a_floor_out_of_range_is_refused_and_init_writes_nothing(loop, world, tmp_path, bad):
    folder = tmp_path / "runs" / "bad"
    done = loop(*world.init_argv(folder, extra=(f"--controls-floor={bad}",)))
    assert done.code == 2 and done.key == "bad-input" and "--controls-floor" in done.err and not folder.exists()


def test_a_floor_edited_by_hand_is_named_by_verify_frozen(loop, run):
    data = read_yaml(run / "rules.yaml")
    data["controls_floor"] = 0.5
    import yaml
    (run / "rules.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    done = loop("verify-frozen", run)
    assert done.code == 1 and "changed rules: controls_floor" in done.out


def test_rescope_cannot_change_the_floor(loop, run):
    done = loop("rescope", run, "--controls-floor=0.5", "--reason=a floor that moves is no floor")
    assert done.code == 2


def test_contracts_documents_the_record_field_by_field(loop, ten, tmp_path):
    from tests.test_docs import documented
    baseline = control_trials((TEN[0],), tasks=TEN, attempts=2)
    assert loop(*controls_argv(ten, control_files(tmp_path / "c", tasks=TEN, abstain=(TEN[1],), baseline=baseline))).code == 1
    data = read_json(ten / "controls.json")
    assert documented("### A control's arm") == set(data["arms"]["abstain"])
    assert documented("### The baseline's entry") == set(data["baseline"])
    assert documented("### A gameable control") == set(data["gameable"][0])


def test_the_keep_rule_text_says_what_the_controls_do_to_a_verdict():
    from sai_loop.rules import KEEP_RULE_TEXT
    text = " ".join(KEEP_RULE_TEXT.split())
    for part in ("controls", "recorded", "gameable", "--without-controls"):
        assert part in text, part
