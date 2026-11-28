"""summarize: a Harbor job's folder made into the summary compare reads (sai-loop/summary/1), by the run's own task names and
suite. It reads numbers and names only: never a task's text, a trajectory's messages or a verifier's output."""
from __future__ import annotations

import json

import pytest
from sai_loop import summarize as summarize_module
from sai_loop.hashing import tree_sha256
from sai_loop.summary import parse_summary

from tests.harbor_jobs import SECRET, job_from_summary, write_job
from tests.helpers import SUITE_SHA, candidate_agent, make_card, read_json, write
from tests.summaries import FIXTURES as SUMMARIES

OK = {"reward": 1, "cites_policy": 1, "answers_question": 1}
HALF = {"reward": 0.5, "cites_policy": 1, "answers_question": 0}



def bare(trials):
    """Trials without the runner's name for each: the name is the folder the trial was read from."""
    return [{key: value for key, value in item.items() if key != "trial"} for item in trials]

def summarize(loop, run, job, out, *, split="test", arm="baseline", agent=None):
    argv = ["summarize", job, f"--run={run}", f"--split={split}", f"--arm={arm}", f"--out={out}"]
    if agent is not None:
        argv.append(f"--agent={agent}")
    return loop(*argv)


def one(loop, run, tmp_path, specs, *, n_total=None, split="test", **job):
    """Summarise a job of `specs` and read the summary: (Result, summary dict or None)."""
    folder = write_job(tmp_path / "job", specs, n_total=n_total, **job)
    out = tmp_path / "out" / "summary.json"
    done = summarize(loop, run, folder, out, split=split)
    return done, (read_json(out) if done.code == 0 else None)


def trial(data, task, attempt):
    return next(item for item in data["trials"] if item["task"] == task and item["attempt"] == attempt)


# the whole job

def test_a_job_summarises_back_to_the_trials_it_was_built_from(loop, run, tmp_path):
    job = job_from_summary(tmp_path / "job", SUMMARIES["baseline"], name="synthetic-baseline-job")
    out = tmp_path / "out" / "baseline.json"
    done = summarize(loop, run, job, out)
    assert done.code == 0, done.err
    data = read_json(out)
    assert bare(data["trials"]) == sorted(SUMMARIES["baseline"]["trials"], key=lambda item: (item["task"], item["attempt"]))
    assert all(item["trial"].startswith(item["task"] + "__") for item in data["trials"])
    assert {key: data[key] for key in ("schema", "job", "arm", "split", "suite_sha256", "missing")} == {
        "schema": "sai-loop/summary/1", "job": "synthetic-baseline-job", "arm": "baseline", "split": "test",
        "suite_sha256": SUITE_SHA, "missing": 0}
    assert "agent_tree_sha256" not in data
    assert parse_summary(data, "the summary").split == "test"
    assert f"wrote {out}: 6 trials of 3 tasks on test (arm baseline, job synthetic-baseline-job); 0 void, 0 missing" in done.out


def test_the_static_job_fixture_summarises_the_same_way(loop, run, tmp_path):
    from tests.helpers import FIXTURES

    out = tmp_path / "s.json"
    assert summarize(loop, run, FIXTURES / "harbor" / "baseline-job", out).code == 0
    data = read_json(out)
    assert bare(data["trials"]) == sorted(SUMMARIES["baseline"]["trials"], key=lambda item: (item["task"], item["attempt"]))
    assert sorted(item["trial"] for item in data["trials"]) == sorted(path.name for path in (FIXTURES / "harbor" / "baseline-job").iterdir()
                                                                      if path.is_dir() and "__" in path.name)


@pytest.mark.strict_ledger
def test_a_summary_made_from_jobs_goes_through_compare(loop, run, tmp_path):
    """No help from the test's fixture: the summaries are the ones summarize registered, each against the folder it names."""
    assert make_card(loop, run).code == 0
    write(candidate_agent(run) / "prompts" / "n.md", "Keep answers short.\n")
    base = summarize(loop, run, job_from_summary(tmp_path / "b", SUMMARIES["baseline"]), tmp_path / "b.json",
                     agent=run / "round-0" / "agent")
    keep = summarize(loop, run, job_from_summary(tmp_path / "k", SUMMARIES["keep"]), tmp_path / "k.json", arm="A",
                     agent=candidate_agent(run))
    assert base.code == 0 and keep.code == 0
    done = loop("compare", run, "--round=0", "--candidate=A", f"--baseline={tmp_path / 'b.json'}",
                f"--against={tmp_path / 'k.json'}")
    assert done.code == 0 and done.out.splitlines()[0] == "compare: KEEP"


def test_the_summary_is_built_by_the_one_place_that_knows_the_contract(loop, run, tmp_path, monkeypatch):
    seen = {}

    real = summarize_module.build_summary

    def fake(records, **kwargs):
        seen.update(records=list(records), **kwargs)
        return real(seen["records"], **kwargs)
    monkeypatch.setattr(summarize_module, "build_summary", fake)
    job = job_from_summary(tmp_path / "job", SUMMARIES["baseline"], name="synthetic-baseline-job")
    assert summarize(loop, run, job, tmp_path / "s.json", arm="X").code == 0
    assert seen["job"] == "synthetic-baseline-job" and seen["arm"] == "X" and seen["split"] == "test"
    assert seen["suite_sha256"] == SUITE_SHA and seen["missing"] == 0 and len(seen["records"]) == 6
    assert set(seen["records"][0]) >= {"task", "attempt", "reward", "void", "void_reason", "checks", "tokens", "tool_calls",
                                       "turns", "duration_s"}


def test_nothing_of_a_tasks_content_is_read_or_printed(loop, run, tmp_path):
    job = job_from_summary(tmp_path / "job", SUMMARIES["baseline"])
    out = tmp_path / "s.json"
    done = summarize(loop, run, job, out)
    assert SECRET not in done.out and SECRET not in done.err and SECRET not in out.read_text(encoding="utf-8")


# which task a trial is of

def test_the_task_is_the_run_task_a_folder_or_a_name_matches(loop, run, tmp_path):
    done, data = one(loop, run, tmp_path, [
        {"task": "test-001", "rewards": OK},
        {"task": "wrapper", "dir_prefix": "wrapper", "task_path": "tasks/other", "task_name": "synthetic/test-002",
         "rewards": OK},
        {"task": "case-test-003", "dir_prefix": "case-test-003", "task_path": "tasks/zz", "task_name": "x", "rewards": OK}])
    assert done.code == 0, done.err
    assert sorted({item["task"] for item in data["trials"]}) == ["test-001", "test-002", "test-003"]


def test_a_task_name_with_a_path_matches_by_its_last_part(loop, run, tmp_path):
    done, data = one(loop, run, tmp_path, [{"task": "x", "dir_prefix": "x", "task_path": "tasks/x",
                                            "task_name": "org/team/test-001", "rewards": OK}])
    assert done.code == 0 and data["trials"][0]["task"] == "test-001"


def test_a_trial_of_a_task_the_run_does_not_have_is_refused(loop, run, tmp_path):
    done, _ = one(loop, run, tmp_path, [{"task": "test-001", "rewards": OK}, {"task": "stranger-9", "rewards": OK}])
    assert done.code == 2 and done.key == "bad-input" and "outside the test split" in done.err
    assert "1 the run doesn't know" in done.err and not (tmp_path / "out" / "summary.json").exists()


def test_a_trial_of_another_split_is_said_to_be_of_that_split(loop, run, tmp_path):
    done, _ = one(loop, run, tmp_path, [{"task": "test-001", "rewards": OK}, {"task": "hold-001", "rewards": OK},
                                        {"task": "dev-001", "rewards": OK}])
    assert done.code == 2 and "1 of the holdout split" in done.err and "1 of the dev split" in done.err
    assert "one job for each split" in done.err


def test_the_dev_split_takes_dev_tasks(loop, run, tmp_path):
    done, data = one(loop, run, tmp_path, [{"task": "dev-001", "rewards": OK}, {"task": "dev-002", "rewards": OK}],
                     split="dev")
    assert done.code == 0, done.err
    assert data["split"] == "dev" and {item["task"] for item in data["trials"]} == {"dev-001", "dev-002"}


def test_a_split_the_run_does_not_have_is_refused(loop, tmp_path, world):
    folder = tmp_path / "runs" / "nohold"
    assert loop(*world.init_argv(folder, holdout=False)).code == 0
    job = write_job(tmp_path / "job", [{"task": "hold-001", "rewards": OK}])
    done = summarize(loop, folder, job, tmp_path / "s.json", split="holdout")
    assert done.code == 2 and done.key == "bad-input" and "--split" in done.err and "dev, test" in done.err


# attempts

def test_attempts_are_numbered_by_start_time(loop, run, tmp_path):
    done, data = one(loop, run, tmp_path, [
        {"task": "test-001", "id": "zzzzzzz", "offset": 10, "rewards": OK},
        {"task": "test-001", "id": "aaaaaaa", "offset": 90, "rewards": {"reward": 0, "cites_policy": 0, "answers_question": 0}}])
    assert done.code == 0
    assert trial(data, "test-001", 1)["reward"] == 1 and trial(data, "test-001", 2)["reward"] == 0


# reward, checks and void

def test_the_reward_is_the_verifiers_and_every_other_key_a_check(loop, run, tmp_path):
    done, data = one(loop, run, tmp_path, [{"task": "test-001", "rewards": {"reward": 0.5, "a": 1, "b": 0, "c": 0.5, "d": 1.0}}])
    first = data["trials"][0]
    assert first["reward"] == 0.5 and first["checks"] == {"a": True, "b": False, "c": False, "d": True}
    assert first["void"] is False and first["void_reason"] is None


@pytest.mark.parametrize("exception,rewards,valid,reason", [
    ("ApiRateLimitError", None, None, "ApiRateLimitError"),
    ("ApiRateLimitError", {"reward": 0}, None, "ApiRateLimitError"),
    ("EnvironmentStartTimeoutError", None, None, "EnvironmentStartTimeoutError"),
    ("VerifierTimeoutError", {"reward": 0}, None, "VerifierTimeoutError"),
    ("SomethingHarborHasNotHeardOf", {"reward": 1}, True, "SomethingHarborHasNotHeardOf"),
    (None, None, None, "no grade"),
    ("AgentTimeoutError", None, None, "no grade"),
    (None, {"cites_policy": 1}, None, "no grade"),
    (None, {"reward": 1}, False, "reward not valid"),
])
def test_a_trial_the_infrastructure_lost_is_void_with_its_reason(loop, run, tmp_path, exception, rewards, valid, reason):
    done, data = one(loop, run, tmp_path, [{"task": "test-001", "rewards": rewards, "exception": exception,
                                            "reward_valid": valid}])
    assert done.code == 0, done.err
    first = data["trials"][0]
    assert first["void"] is True and first["void_reason"] == reason and first["reward"] is None and first["checks"] == {}
    assert "1 void" in done.out and f"{reason} 1" in done.out


@pytest.mark.parametrize("exception", ["AgentTimeoutError", "NonZeroAgentExitCodeError", "ContextWindowExceededError",
                                       "AgentSafetyRefusalError"])
def test_an_agents_own_failure_is_scored_not_void(loop, run, tmp_path, exception):
    done, data = one(loop, run, tmp_path, [{"task": "test-001", "rewards": {"reward": 0, "cites_policy": 0},
                                            "exception": exception}])
    first = data["trials"][0]
    assert first["void"] is False and first["reward"] == 0 and first["checks"] == {"cites_policy": False}
    assert "0 void" in done.out


def test_an_exception_message_is_never_the_void_reason(loop, run, tmp_path):
    done, data = one(loop, run, tmp_path, [{"task": "test-001", "rewards": None, "exception": "GatewayLost"}])
    assert data["trials"][0]["void_reason"] == "GatewayLost" and SECRET not in done.out + done.err


def test_a_very_long_exception_name_is_cut_to_a_label(loop, run, tmp_path):
    done, data = one(loop, run, tmp_path, [{"task": "test-001", "rewards": None, "exception": "E" * 300}])
    assert done.code == 0 and len(data["trials"][0]["void_reason"]) == 120


@pytest.mark.parametrize("reward", [2, -0.5, "1", True, [1]])
def test_a_reward_that_is_not_a_number_from_0_to_1_is_refused(loop, run, tmp_path, reward):
    done, _ = one(loop, run, tmp_path, [{"task": "test-001", "rewards": {"reward": reward}}])
    assert done.code == 2 and done.key == "bad-input" and "test-001__" in done.err and "from 0 to 1" in done.err
    assert not (tmp_path / "out" / "summary.json").exists()


# what is missing

def test_trials_the_job_expected_and_never_wrote_are_missing(loop, run, tmp_path):
    done, data = one(loop, run, tmp_path, SPECS_ALL, n_total=8)
    assert done.code == 0 and data["missing"] == 2 and "6 trials" in done.out and "2 missing" in done.out
    assert "the job expected 8 trials and wrote 6" in done.out


def test_a_trial_folder_without_a_result_is_missing_not_counted(loop, run, tmp_path):
    specs = [*SPECS_ALL[:-1], {**SPECS_ALL[-1], "write_result": False}]
    done, data = one(loop, run, tmp_path, specs, n_total=6)
    assert done.code == 0 and data["missing"] == 1 and len(data["trials"]) == 5


def test_a_trial_result_that_cannot_be_read_is_missing_and_said(loop, run, tmp_path):
    folder = write_job(tmp_path / "job", SPECS_ALL)
    (next(folder.glob("test-002__*")) / "result.json").write_text("{oops " + SECRET, encoding="utf-8")
    out = tmp_path / "s.json"
    done = summarize(loop, run, folder, out)
    assert done.code == 0 and read_json(out)["missing"] == 1 and "1 trial result couldn't be read" in done.out
    assert SECRET not in done.out + done.err


def test_a_job_that_covers_less_of_the_split_than_the_run_registered_is_missing_the_rest(loop, run, tmp_path):
    specs = [spec for spec in SPECS_ALL if spec["task"] != "test-003"]
    done, data = one(loop, run, tmp_path, specs)               # the job itself expected 4, and wrote 4
    assert done.code == 0 and data["missing"] == 2
    assert "the run registers 2 attempts of each of the 3 tasks" in done.out


def test_one_attempt_short_of_the_registered_two_is_missing(loop, run, tmp_path):
    specs = SPECS_ALL[:-1]
    done, data = one(loop, run, tmp_path, specs)
    assert data["missing"] == 1


def test_more_attempts_than_registered_are_refused_unless_a_reason_overrides_them(loop, run, tmp_path):
    specs = [*SPECS_ALL, {"task": "test-001", "attempt": 3, "rewards": OK}]
    done, _ = one(loop, run, tmp_path, specs)
    assert done.code == 2 and done.key == "attempts-not-registered" and "test-001 has 3 trials" in done.err
    assert "--attempts-override" in done.err and not (tmp_path / "out" / "summary.json").exists()
    folder = tmp_path / "job"
    out = tmp_path / "out" / "summary.json"
    done = loop("summarize", folder, f"--run={run}", "--split=test", "--arm=baseline", f"--out={out}",
                "--attempts-override=a third attempt was asked for")
    data = read_json(out)
    assert done.code == 0 and data["missing"] == 0 and len(data["trials"]) == 7
    assert "attempts override: a third attempt was asked for" in done.out


def test_a_job_with_no_trial_written_is_all_missing(loop, run, tmp_path):
    done, data = one(loop, run, tmp_path, [], n_total=6)
    assert done.code == 0 and data["trials"] == [] and data["missing"] == 6


def test_a_job_without_its_total_counts_what_the_run_registered(loop, run, tmp_path):
    folder = write_job(tmp_path / "job", SPECS_ALL[:-1])
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    del result["n_total_trials"]
    (folder / "result.json").write_text(json.dumps(result), encoding="utf-8")
    out = tmp_path / "s.json"
    assert summarize(loop, run, folder, out).code == 0 and read_json(out)["missing"] == 1


SPECS_ALL = [{"task": task, "attempt": attempt, "rewards": OK} for task in ("test-001", "test-002", "test-003")
             for attempt in (1, 2)]


# tokens, tool calls, turns and the time

@pytest.mark.parametrize("spec,tokens", [
    ({"atif": "final", "tokens": (1000, 200, 300)}, {"input": 1000, "cached": 200, "output": 300}),
    ({"atif": "steps", "tokens": (1000, 200, 300), "turns": 3}, {"input": 1000, "cached": 200, "output": 300}),
    ({"atif": "none", "agent_tokens": (500, 50, 70)}, {"input": 500, "cached": 50, "output": 70}),
    ({"atif": "final", "tokens": (1000, 200, 300), "agent_tokens": (1, 1, 1)}, {"input": 1000, "cached": 200, "output": 300}),
    ({"atif": "none", "agent_tokens": (0, 0, 0)}, {"input": None, "cached": None, "output": None}),
    ({"atif": "none"}, {"input": None, "cached": None, "output": None}),
    ({"atif": "final", "tokens": None}, {"input": None, "cached": None, "output": None}),
    ({"atif": "bad", "agent_tokens": (9, 3, 4)}, {"input": 9, "cached": 3, "output": 4}),
    ({"atif": "bad"}, {"input": None, "cached": None, "output": None}),
])
def test_tokens_come_from_the_trajectory_then_the_trial(loop, run, tmp_path, spec, tokens):
    done, data = one(loop, run, tmp_path, [{"task": "test-001", "rewards": OK, **spec}])
    assert done.code == 0 and data["trials"][0]["tokens"] == tokens


def test_tool_calls_and_turns_are_counted_from_the_steps(loop, run, tmp_path):
    done, data = one(loop, run, tmp_path, [{"task": "test-001", "rewards": OK, "turns": 3, "tool_calls": 5,
                                            "deterministic": 2, "tokens": (1, 1, 1)}])
    first = data["trials"][0]
    assert first["turns"] == 3 and first["tool_calls"] == 5            # a step that made no model call is not a turn


@pytest.mark.parametrize("atif", ["none", "bad"])
def test_without_a_readable_trajectory_there_is_nothing_to_count(loop, run, tmp_path, atif):
    done, data = one(loop, run, tmp_path, [{"task": "test-001", "rewards": OK, "atif": atif}])
    first = data["trials"][0]
    assert first["turns"] is None and first["tool_calls"] is None
    assert "1 trial has no readable trajectory" in done.out and SECRET not in done.out + done.err


def test_the_duration_is_the_agents_execution_then_the_whole_trial(loop, run, tmp_path):
    done, data = one(loop, run, tmp_path, [{"task": "test-001", "rewards": OK, "duration_s": 12.5},
                                           {"task": "test-002", "rewards": OK, "duration_s": None}])
    assert trial(data, "test-001", 1)["duration_s"] == 12.5 and trial(data, "test-002", 1)["duration_s"] == 60.0


def test_a_trial_without_any_times_has_no_duration(loop, run, tmp_path):
    folder = write_job(tmp_path / "job", [{"task": "test-001", "rewards": OK, "duration_s": None}])
    path = next(folder.glob("test-001__*")) / "result.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    result["started_at"] = result["finished_at"] = result["agent_execution"] = None
    path.write_text(json.dumps(result), encoding="utf-8")
    out = tmp_path / "s.json"
    assert summarize(loop, run, folder, out).code == 0 and read_json(out)["trials"][0]["duration_s"] is None


# the agent, the job and the file

def test_the_agent_that_was_measured_is_hashed_when_it_is_named(loop, run, tmp_path, world):
    job = write_job(tmp_path / "job", SPECS_ALL)
    out = tmp_path / "s.json"
    assert summarize(loop, run, job, out, agent=world.agent).code == 0
    assert read_json(out)["agent_tree_sha256"] == tree_sha256(world.agent)


def test_an_agent_folder_that_is_not_there_is_refused(loop, run, tmp_path):
    job = write_job(tmp_path / "job", SPECS_ALL)
    done = summarize(loop, run, job, tmp_path / "s.json", agent=tmp_path / "nowhere")
    assert done.code == 2 and done.key == "bad-input" and "--agent" in done.err and not (tmp_path / "s.json").exists()


def test_a_summary_is_never_overwritten(loop, run, tmp_path):
    job = write_job(tmp_path / "job", SPECS_ALL)
    out = write(tmp_path / "s.json", "evidence")
    done = summarize(loop, run, job, out)
    assert done.code == 2 and done.key == "bad-input" and "never overwritten" in done.err
    assert out.read_text(encoding="utf-8") == "evidence"


def test_the_job_name_is_the_configs_or_else_the_folders(loop, run, tmp_path):
    folder = write_job(tmp_path / "my-job", SPECS_ALL, name="the-configs-name")
    out = tmp_path / "a.json"
    assert summarize(loop, run, folder, out).code == 0 and read_json(out)["job"] == "the-configs-name"
    (folder / "config.json").write_text("{}", encoding="utf-8")
    out2 = tmp_path / "b.json"
    assert summarize(loop, run, folder, out2).code == 0 and read_json(out2)["job"] == "my-job"


@pytest.mark.parametrize("damage", ["no result", "not json", "a list"])
def test_a_folder_that_is_not_a_harbor_job_is_refused(loop, run, tmp_path, damage):
    folder = write_job(tmp_path / "job", SPECS_ALL)
    result = folder / "result.json"
    if damage == "no result":
        result.unlink()
    else:
        result.write_text("{oops" if damage == "not json" else "[1]", encoding="utf-8")
    done = summarize(loop, run, folder, tmp_path / "s.json")
    assert done.code == 2 and done.key == "bad-input" and "result.json" in done.err and "Harbor job" in done.err


def test_something_that_is_not_a_folder_is_refused(loop, run, tmp_path):
    done = summarize(loop, run, tmp_path / "nowhere", tmp_path / "s.json")
    assert done.code == 2 and done.key == "bad-input" and "Harbor job" in done.err


def test_the_arm_is_a_label(loop, run, tmp_path):
    job = write_job(tmp_path / "job", SPECS_ALL)
    done = summarize(loop, run, job, tmp_path / "s.json", arm="two\nlines")
    assert done.code == 2 and done.key == "summary-schema"


def test_a_folder_that_is_not_a_run_is_refused(loop, tmp_path):
    job = write_job(tmp_path / "job", SPECS_ALL)
    done = summarize(loop, tmp_path, job, tmp_path / "s.json")
    assert done.code == 2 and done.key == "not-a-run"


def test_the_split_is_one_of_three(loop, run, tmp_path):
    job = write_job(tmp_path / "job", SPECS_ALL)
    assert summarize(loop, run, job, tmp_path / "s.json", split="val").code == 2
