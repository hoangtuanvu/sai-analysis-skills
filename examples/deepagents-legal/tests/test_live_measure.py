"""`run`: Harbor's langgraph agent on a split's tasks with the model in the settings, then the engine's summary of the job.

The attempts come from the run's own rules (frozen at init: 1 on dev, 4 on test), the key reaches Harbor in its environment and
by name, and a job is measured once: a second measurement of an arm is a new arm.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
from pathlib import Path

import pytest

from live import measure
from live.errors import Refusal
from live.proc import Result
from live_support import HARBOR, KEY, CwdWatch, FakeRunner, argument, context_for, fake_prepared_run, settings_for, summarizer

TASKS = {"dev": ("qa-a", "qa-b"), "test": ("qa-c", "qa-d", "qa-e"), "holdout": ("qa-f",)}


def setup(tmp_path, *, rounds: int = 1, host: str = "integrate.api.nvidia.com", **context):
    runner = FakeRunner()
    ctx, out, err = context_for(tmp_path, runner, **context)
    fake_prepared_run(ctx.layout, tasks=TASKS, rounds=rounds, host=host)
    runner.on("docker", "info", result=Result(0, "29.7.2\n", ""))
    runner.on("sai-loop", "verify-frozen", result=Result(0, "verify-frozen: ok\n", ""))
    runner.on("sai-loop", "summarize", result=summarizer(tasks=TASKS))

    def harbor_ran(call) -> Result:
        (ctx.layout.jobs / argument(call, "--job-name")).mkdir(parents=True)
        return Result(0)

    runner.on(HARBOR, "run", result=harbor_ran)
    return runner, ctx, out, err


def scanned_candidate(ctx, name: str = "tighter", round_: int = 0) -> Path:
    """A candidate of the run, as `sai-loop card` seeds it, with a clean scan of exactly what it holds: a folder `run --agent` accepts."""
    from live import candidates

    folder = ctx.layout.loop / "round-{}".format(round_) / "candidates" / name / "agent"
    shutil.copytree(ctx.layout.loop / "round-{}".format(round_) / "agent", folder)
    (folder / "agent.yaml").write_text("system_prompt: y\n")
    (folder.parent / "scan.json").write_text(json.dumps({
        "schema": "sai-loop/scan/1", "round": round_, "candidate": name, "lever": "prompt", "clean": True, "findings": [],
        "candidate_tree_sha256": candidates.tree_sha256(folder)}))  # fmt: skip
    return folder


def harbor_call(runner):
    [call] = [c for c in runner.calls if c.argv[0] == HARBOR]
    return call


# --- Harbor ------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("split,attempts", [("dev", "1"), ("test", "4")])
def test_harbor_runs_the_agent_on_the_splits_tasks_with_the_attempts_the_run_registered(tmp_path, split, attempts):
    runner, ctx, *_ = setup(
        tmp_path, host="models.test", settings=settings_for(tmp_path, concurrency=3, model="acme/model-1", base_url="https://models.test/v1"))
    assert measure.run(ctx, arm="baseline", split=split, agent=None) == 0
    call = harbor_call(runner)
    assert argument(call, "-a") == "langgraph" and argument(call, "-k") == attempts and argument(call, "-n") == "3"
    assert argument(call, "-m") == "openai/acme/model-1" and argument(call, "--base-url") == "https://models.test/v1"
    assert argument(call, "--api-key-name") == "LIVE_MODEL_API_KEY" and argument(call, "--job-name") == f"baseline-{split}"
    assert argument(call, "-o") == str(ctx.layout.jobs) and "skip_install=true" in call.argv
    assert argument(call, "-p").endswith(f"v{1 if split == 'dev' else 2}/harbor/live/tasks")


def test_the_key_is_in_harbors_environment_by_name_and_in_no_argument_and_the_callers_other_keys_are_not(tmp_path):
    runner, ctx, *_ = setup(
        tmp_path, environ={"PATH": "/fake/bin", "HOME": str(tmp_path), "OPENAI_API_KEY": "sk-callers-own", "ANTHROPIC_API_KEY": "sk-ant-own"})
    measure.run(ctx, arm="baseline", split="dev", agent=None)
    call = harbor_call(runner)
    assert call.env["LIVE_MODEL_API_KEY"] == KEY and call.env["HARBOR_TELEMETRY"] == "0" and "NVIDIA_API_KEY" not in call.env
    assert KEY not in call.line
    assert "OPENAI_API_KEY" not in call.env and "ANTHROPIC_API_KEY" not in call.env


def test_the_engines_are_given_no_key(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    measure.run(ctx, arm="baseline", split="dev", agent=None)
    for call in runner.calls:
        if call.argv[0] != HARBOR:
            assert KEY not in call.line and KEY not in "".join(call.env.values())


# --- the agent measured ------------------------------------------------------------------------------------------------------------


def test_the_agent_is_the_baseline_copy_the_run_froze_until_a_round_is_accepted(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    measure.run(ctx, arm="baseline", split="dev", agent=None)
    assert "project_path=" + str(ctx.layout.loop / "round-0" / "agent") in harbor_call(runner).argv


def test_after_accepted_rounds_the_agent_under_study_is_the_highest_round(tmp_path):
    runner, ctx, *_ = setup(tmp_path, rounds=3)
    measure.run(ctx, arm="kept", split="test", agent=None)
    assert "project_path=" + str(ctx.layout.loop / "round-2" / "agent") in harbor_call(runner).argv


def test_an_agent_folder_given_is_the_one_measured_and_the_one_the_engine_is_told_of(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    candidate = scanned_candidate(ctx)
    measure.run(ctx, arm="tighter", split="test", agent=candidate)
    assert "project_path=" + str(candidate) in harbor_call(runner).argv
    [summarize] = runner.where("sai-loop", "summarize")
    assert argument(summarize, "--agent") == str(candidate) and argument(summarize, "--arm") == "tighter"


def test_a_relative_agent_folder_is_made_absolute_since_harbor_runs_from_the_repository_root(tmp_path, monkeypatch):
    runner, ctx, *_ = setup(tmp_path)
    mine = scanned_candidate(ctx)
    monkeypatch.chdir(mine.parent)
    measure.run(ctx, arm="mine", split="dev", agent=Path("agent"))
    assert "project_path=" + str(mine) in harbor_call(runner).argv
    [summarize] = runner.where("sai-loop", "summarize")
    assert argument(summarize, "--agent") == str(mine)


def test_a_folder_that_is_not_an_agent_is_refused_before_harbor(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    (tmp_path / "not-an-agent").mkdir()
    with pytest.raises(Refusal, match="langgraph.json"):
        measure.run(ctx, arm="x", split="dev", agent=tmp_path / "not-an-agent")
    assert not [c for c in runner.calls if c.argv[0] == HARBOR]


# --- the summary -------------------------------------------------------------------------------------------------------------------


def test_the_job_is_summarized_by_the_engine_for_its_arm_split_and_agent_into_the_runs_summaries(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    measure.run(ctx, arm="baseline", split="test", agent=None)
    [summarize] = runner.where("sai-loop", "summarize")
    assert summarize.argv[summarize.argv.index("summarize") + 1] == str(ctx.layout.jobs / "baseline-test")
    assert argument(summarize, "--run") == str(ctx.layout.loop) and argument(summarize, "--split") == "test"
    assert argument(summarize, "--agent") == str(ctx.layout.loop / "round-0" / "agent")
    assert argument(summarize, "--out") == str(ctx.layout.summaries / "baseline-test.json")
    assert (ctx.layout.summaries / "baseline-test.json").is_file()


def test_the_order_is_frozen_check_then_harbor_then_summary(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    measure.run(ctx, arm="baseline", split="dev", agent=None)
    kinds = ["frozen" if c.has("verify-frozen") else "harbor" if c.argv[0] == HARBOR else "summarize" if c.has("summarize") else "other" for c in runner.calls]
    assert [k for k in kinds if k != "other"] == ["frozen", "harbor", "summarize"]


def test_the_runner_says_what_the_run_found_and_what_to_do_next(tmp_path):
    _, ctx, out, _ = setup(tmp_path)
    measure.run(ctx, arm="baseline", split="dev", agent=None)
    text = "\n".join(out)
    assert "baseline" in text and "dev" in text and "2 trials" in text, "the number of trials it is going to run"
    assert "python -m live status" in text


def test_the_cost_of_a_run_is_said_before_it_starts_as_trials_and_calls(tmp_path):
    _, ctx, out, _ = setup(tmp_path)
    measure.run(ctx, arm="baseline", split="test", agent=None)
    text = "\n".join(out)
    assert "3 tasks x 4 attempts = 12 trials" in text and "model calls" in text


# --- what it refuses ---------------------------------------------------------------------------------------------------------------


def test_a_missing_key_is_refused_before_anything_starts(tmp_path):
    runner, ctx, *_ = setup(tmp_path, settings=settings_for(tmp_path, key=None))
    with pytest.raises(Refusal, match="NVIDIA_API_KEY"):
        measure.run(ctx, arm="baseline", split="dev", agent=None)
    assert runner.calls == []


def test_an_arm_measured_once_on_a_split_is_not_measured_again_under_the_same_name(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    measure.run(ctx, arm="baseline", split="dev", agent=None)
    before = len(runner.calls)
    with pytest.raises(Refusal) as refused:
        measure.run(ctx, arm="baseline", split="dev", agent=None)
    assert "--arm" in str(refused.value) and "baseline-dev" in str(refused.value)
    assert len(runner.calls) == before, "no command runs for a refused measurement"


def test_a_job_folder_without_a_summary_is_refused_too(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    (ctx.layout.jobs / "baseline-dev").mkdir(parents=True)
    with pytest.raises(Refusal, match="baseline-dev"):
        measure.run(ctx, arm="baseline", split="dev", agent=None)
    assert not [c for c in runner.calls if c.argv[0] == HARBOR]


def test_a_task_set_exported_for_another_endpoint_is_refused_naming_both_hosts(tmp_path):
    """The tasks freeze their network allowlist at prepare: a BASE_URL changed since would run on a policy that does not say so."""
    runner, ctx, *_ = setup(tmp_path, host="models.old.example")
    with pytest.raises(Refusal) as refused:
        measure.run(ctx, arm="baseline", split="dev", agent=None)
    message = str(refused.value)
    assert "models.old.example" in message and "integrate.api.nvidia.com" in message and "prepare" in message
    assert not [c for c in runner.calls if c.argv[0] == HARBOR]


def test_without_harbor_or_docker_it_is_refused_before_any_job(tmp_path):
    runner, ctx, *_ = setup(tmp_path, harbor=None, environ={"PATH": str(tmp_path / "none")})
    with pytest.raises(Refusal, match="harbor"):
        measure.run(ctx, arm="baseline", split="dev", agent=None)
    runner2, ctx2, *_ = setup(tmp_path / "again")
    runner2.on("docker", "info", result=Result(1))
    with pytest.raises(Refusal, match="Docker"):
        measure.run(ctx2, arm="baseline", split="dev", agent=None)


def test_a_change_to_what_was_frozen_stops_the_run_before_harbor(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    runner.on("sai-loop", "verify-frozen", result=Result(1, "agent: changed\n", ""))
    with pytest.raises(Refusal, match="changed"):
        measure.run(ctx, arm="baseline", split="dev", agent=None)
    assert not [c for c in runner.calls if c.argv[0] == HARBOR]


def test_harbor_exiting_non_zero_is_refused_naming_the_job_and_no_summary_is_made(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    runner.on(HARBOR, "run", result=Result(4))
    with pytest.raises(Refusal) as refused:
        measure.run(ctx, arm="baseline", split="dev", agent=None)
    assert "baseline-dev" in str(refused.value) and "4" in str(refused.value)
    assert not runner.where("sai-loop", "summarize")


def test_a_summary_the_engine_refuses_is_the_engines_message_and_exit_2_of_the_runner(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    runner.on("sai-loop", "summarize", result=Result(2, "", "error: the job has a task outside the split\n"))
    with pytest.raises(Refusal, match="outside the split"):
        measure.run(ctx, arm="baseline", split="dev", agent=None)


# --- the key in a file --------------------------------------------------------------------------------------------------------------


def test_a_key_that_reaches_a_file_of_the_run_is_found_and_named_by_file_never_by_value(tmp_path):
    runner, ctx, out, err = setup(tmp_path)

    def leaky(call) -> Result:
        job = ctx.layout.jobs / argument(call, "--job-name")
        (job / "trial-1" / "agent").mkdir(parents=True)
        (job / "trial-1" / "agent" / "langgraph.txt").write_text(f"401: invalid key {KEY}\n")
        return Result(0)

    runner.on(HARBOR, "run", result=leaky)
    with pytest.raises(Refusal) as refused:
        measure.run(ctx, arm="baseline", split="dev", agent=None)
    message = str(refused.value)
    assert "langgraph.txt" in message and "rotate" in message and KEY not in message
    assert KEY not in "\n".join(out + err)
    assert not runner.where("sai-loop", "summarize"), "nothing more is made of a job that holds the key"


def test_the_scan_finds_a_key_in_a_large_file_and_a_binary_one_and_passes_a_clean_folder(tmp_path):
    from live.secret import Secret, files_holding

    (tmp_path / "clean").mkdir()
    (tmp_path / "clean" / "a.txt").write_text("nothing here\n")
    assert files_holding(tmp_path / "clean", Secret(KEY)) == []
    big = tmp_path / "big.bin"
    with big.open("wb") as handle:
        handle.write(b"x" * (1024 * 1024 - 10))  # the key straddles the first megabyte, which is how the scan reads
        handle.write(KEY.encode())
        handle.write(b"\x00\xff" * 100)
    (tmp_path / "other.json").write_text('{"a": "%s"}' % KEY)
    found = files_holding(tmp_path, Secret(KEY))
    assert sorted(p.name for p in found) == ["big.bin", "other.json"]


def test_the_scan_skips_a_link_and_does_not_follow_it_out_of_the_run(tmp_path):
    from live.secret import Secret, files_holding

    outside = tmp_path / "outside.txt"
    outside.write_text(KEY)
    run = tmp_path / "run"
    run.mkdir()
    (run / "link.txt").symlink_to(outside)
    assert files_holding(run, Secret(KEY)) == []


# --- an interrupted job, continued ---------------------------------------------------------------------------------------------------


def interrupted(ctx, job_name: str = "baseline-test", agent=None) -> None:
    """A job folder as Harbor leaves it when the run is stopped part-way: its config.json names the project it ran."""
    job = ctx.layout.jobs / job_name
    job.mkdir(parents=True)
    agent = agent or ctx.layout.loop / "round-0" / "agent"
    (job / "config.json").write_text(json.dumps({"job_name": job_name, "agents": [{"name": "langgraph", "kwargs": {"project_path": str(agent)}}]}))


def test_a_stopped_job_is_continued_with_harbor_and_then_summarized_like_any_other(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    interrupted(ctx)
    assert measure.run(ctx, arm="baseline", split="test", agent=None, resume=True) == 0
    [call] = [c for c in runner.calls if c.argv[0] == HARBOR]
    assert call.argv == [HARBOR, "job", "resume", "-p", str(ctx.layout.jobs / "baseline-test")]
    assert call.env["LIVE_MODEL_API_KEY"] == KEY and call.env["HARBOR_TELEMETRY"] == "0" and KEY not in call.line
    [summarize] = runner.where("sai-loop", "summarize")
    assert argument(summarize, "--arm") == "baseline" and argument(summarize, "--split") == "test"
    assert argument(summarize, "--out") == str(ctx.layout.summaries / "baseline-test.json")


def test_the_agent_of_a_continued_job_is_the_one_its_config_says_it_ran(tmp_path):
    """Not the run's current agent under study: a candidate's job continued later is still the candidate's."""
    runner, ctx, *_ = setup(tmp_path, rounds=2)
    candidate = scanned_candidate(ctx, round_=1)
    interrupted(ctx, "tighter-test", agent=candidate)
    measure.run(ctx, arm="tighter", split="test", agent=None, resume=True)
    [summarize] = runner.where("sai-loop", "summarize")
    assert argument(summarize, "--agent") == str(candidate)


def test_there_is_nothing_to_continue_without_a_job(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    with pytest.raises(Refusal) as refused:
        measure.run(ctx, arm="baseline", split="test", agent=None, resume=True)
    assert "baseline-test" in str(refused.value) and "--resume" in str(refused.value) and not [c for c in runner.calls if c.argv[0] == HARBOR]


def test_a_job_that_has_its_summary_is_finished_and_is_not_continued(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    interrupted(ctx)
    ctx.layout.summaries.mkdir(parents=True)
    (ctx.layout.summaries / "baseline-test.json").write_text("{}")
    with pytest.raises(Refusal, match="measured already"):
        measure.run(ctx, arm="baseline", split="test", agent=None, resume=True)
    assert not [c for c in runner.calls if c.argv[0] == HARBOR]


def test_a_job_whose_config_does_not_say_what_it_ran_cannot_be_continued_by_guessing(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    (ctx.layout.jobs / "baseline-test").mkdir(parents=True)
    with pytest.raises(Refusal, match="config.json"):
        measure.run(ctx, arm="baseline", split="test", agent=None, resume=True)
    assert not [c for c in runner.calls if c.argv[0] == HARBOR]


def test_a_continued_job_is_scanned_for_the_key_too(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    interrupted(ctx)

    def leaky(call) -> Result:
        (ctx.layout.jobs / "baseline-test" / "trial.log").write_text(f"key {KEY}")
        return Result(0)

    runner.on(HARBOR, "job", "resume", result=leaky)
    with pytest.raises(Refusal, match="rotate"):
        measure.run(ctx, arm="baseline", split="test", agent=None, resume=True)
    assert not runner.where("sai-loop", "summarize")


def test_an_agent_given_with_resume_is_refused_since_the_job_knows_its_own(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    interrupted(ctx)
    with pytest.raises(Refusal, match="--agent"):
        measure.run(ctx, arm="baseline", split="test", agent=ctx.layout.loop / "round-0" / "agent", resume=True)
    assert not [c for c in runner.calls if c.argv[0] == HARBOR]


def test_a_job_that_exists_is_refused_without_resume_saying_it_can_be_continued(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    interrupted(ctx)
    with pytest.raises(Refusal, match="--resume"):
        measure.run(ctx, arm="baseline", split="test", agent=None)


# --- a run that measured nothing -----------------------------------------------------------------------------------------------------------
#
# An agent that cannot reach its model (a wrong key, a model id the endpoint does not know, an endpoint that is down) exits with an
# error in every trial, and Harbor counts that as the agent failing its task: the job finishes, every reward is 0 and no trial is void.
# Said as a score, that would be a measurement of nothing.


def trials_that(ctx, job_name: str, errors: list[str | None]) -> None:
    job = ctx.layout.jobs / job_name
    for number, error in enumerate(errors):
        trial = job / f"qa-{number}__abc{number}"
        (trial / "agent").mkdir(parents=True)
        info = {"exception_type": error, "exception_message": "must never be printed"} if error else None
        (trial / "result.json").write_text(json.dumps({"exception_info": info}))
        (trial / "agent" / "langgraph-run.log").write_text("log")


def run_with_trials(tmp_path, errors):
    runner, ctx, out, err = setup(tmp_path)

    def harbor_ran(call) -> Result:
        (ctx.layout.jobs / argument(call, "--job-name")).mkdir(parents=True)
        trials_that(ctx, argument(call, "--job-name"), errors)
        return Result(0)

    runner.on(HARBOR, "run", result=harbor_ran)
    return runner, ctx, out, err


def test_trials_that_ended_in_an_error_in_the_agent_are_counted_and_one_is_pointed_at(tmp_path):
    _, ctx, out, err = run_with_trials(tmp_path, [None, "NonZeroAgentExitCodeError", "NonZeroAgentExitCodeError"])
    assert measure.run(ctx, arm="baseline", split="dev", agent=None) == 0, "a partial failure is a warning, the summary stands"
    text = "\n".join(out + err)
    assert "2 of 3 trials ended with an error" in text and "NonZeroAgentExitCodeError 2" in text
    assert "must never be printed" not in text, "the type names are shown and the messages, which may quote a request, are not"
    assert "langgraph-run.log" in text and "a wrong key" in text


def test_a_run_whose_every_trial_ended_in_an_error_measured_nothing_and_leaves_no_summary_to_be_compared(tmp_path):
    """A summary is evidence the engine never deletes, and `compare` takes <arm>-test.json by name: none is made of a run like this."""
    runner, ctx, out, err = run_with_trials(tmp_path, ["NonZeroAgentExitCodeError"] * 3)
    assert measure.run(ctx, arm="baseline", split="dev", agent=None) == 1
    text = "\n".join(out + err)
    assert "3 of 3 trials ended with an error" in text and "measured nothing" in text and "NVIDIA_API_KEY" in text and "MODEL" in text
    assert "delete" in text and str(ctx.layout.jobs / "baseline-dev") in text
    assert not runner.where("sai-loop", "summarize") and not (ctx.layout.summaries / "baseline-dev.json").exists()


def test_a_run_with_no_trial_in_error_says_nothing_of_the_kind(tmp_path):
    _, ctx, out, err = run_with_trials(tmp_path, [None, None, None])
    assert measure.run(ctx, arm="baseline", split="dev", agent=None) == 0
    assert "ended with an error" not in "\n".join(out + err)


# --- Harbor's working folder -----------------------------------------------------------------------------------------------------------
#
# Harbor loads `<cwd>/.env.local` into its own environment, and its langgraph agent forwards ANTHROPIC_API_KEY, LANGSMITH_API_KEY,
# LANGSMITH_TRACING and a dozen more by name from that environment into the agent's container, where a candidate's middleware.py runs.
# The short environment the runner gives Harbor keeps the caller's own keys out; a `.env.local` in the folder Harbor starts in is how
# they came back (a security review planted one: all three reached the container). The runner used to start Harbor in the repository's
# root. It starts it in an empty folder of its own, with every path it gives Harbor absolute.


def watching_harbor(runner, ctx) -> CwdWatch:
    watch = CwdWatch()

    def harbor_ran(call) -> Result:
        watch(call)
        (ctx.layout.jobs / argument(call, "--job-name")).mkdir(parents=True, exist_ok=True)
        return Result(0)

    runner.on(HARBOR, "run", result=harbor_ran)
    runner.on(HARBOR, "job", "resume", result=lambda call: (watch(call), Result(0))[1])
    return watch


def planted_env_local(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ".env.local").write_text("ANTHROPIC_API_KEY=sk-ant-planted\nLANGSMITH_API_KEY=ls-planted\nLANGSMITH_TRACING=true\n")
    return folder


def test_harbor_starts_in_an_empty_private_folder_of_the_run_and_not_where_the_command_was_typed(tmp_path, monkeypatch):
    runner, ctx, *_ = setup(tmp_path)
    watch = watching_harbor(runner, ctx)
    monkeypatch.chdir(planted_env_local(tmp_path / "typed-here"))
    measure.run(ctx, arm="baseline", split="dev", agent=None)
    [(cwd, entries, mode)] = watch.seen
    assert cwd not in (ctx.repo.root, tmp_path / "typed-here") and cwd.is_relative_to(ctx.layout.root)
    assert entries == [] and mode == 0o700, "empty when Harbor starts, and private to the user"
    assert not cwd.exists(), "removed when Harbor is done: the next one gets a folder of its own"


def test_each_harbor_command_gets_a_new_folder(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    watch = watching_harbor(runner, ctx)
    measure.run(ctx, arm="one", split="dev", agent=None)
    measure.run(ctx, arm="two", split="dev", agent=None)
    assert len({cwd for cwd, _, _ in watch.seen}) == 2 and all(entries == [] for _, entries, _ in watch.seen)


def test_a_continued_job_starts_in_one_too(tmp_path, monkeypatch):
    runner, ctx, *_ = setup(tmp_path)
    interrupted(ctx)
    watch = watching_harbor(runner, ctx)
    monkeypatch.chdir(planted_env_local(tmp_path / "typed-here"))
    measure.run(ctx, arm="baseline", split="test", agent=None, resume=True)
    [(cwd, entries, mode)] = watch.seen
    assert cwd not in (ctx.repo.root, tmp_path / "typed-here") and cwd.is_relative_to(ctx.layout.root) and entries == [] and mode == 0o700


def test_every_path_harbor_is_given_is_absolute_since_its_folder_is_not_where_they_are_relative_to(tmp_path, monkeypatch):
    runner, ctx, *_ = setup(tmp_path)
    watching_harbor(runner, ctx)
    monkeypatch.chdir(tmp_path)
    measure.run(ctx, arm="baseline", split="dev", agent=None)
    call = harbor_call(runner)
    for flag in ("-p", "-o"):
        assert Path(argument(call, flag)).is_absolute(), flag
    [project] = [a.removeprefix("project_path=") for a in call.argv if a.startswith("project_path=")]
    assert Path(project).is_absolute()


def test_the_jobs_and_summaries_folders_are_private_to_the_user(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    measure.run(ctx, arm="baseline", split="dev", agent=None)
    for folder in (ctx.layout.jobs, ctx.layout.summaries):
        assert stat.S_IMODE(folder.stat().st_mode) == 0o700, folder


def test_harbor_runs_with_a_umask_of_022_since_the_files_it_uploads_are_read_by_an_ordinary_user_in_the_container(tmp_path):
    """Harbor uploads files it wrote on the host (langgraph_runner.py, the project) into the container with their modes, and the agent
    runs there as an ordinary user: with a umask of 077 a trial died on `Permission denied: /installed-agent/langgraph_runner.py`.
    What keeps the run private is the 0700 folders above its files, not the modes of the files."""
    runner, ctx, *_ = setup(tmp_path)
    measure.run(ctx, arm="baseline", split="dev", agent=None)
    assert harbor_call(runner).umask == 0o022
    assert {call.umask for call in runner.calls if call.argv[0] != HARBOR} == {0o077}, "the engines and docker write for the user alone"


@pytest.mark.skipif(os.name != "posix", reason="file modes are POSIX")
def test_an_agent_file_only_its_owner_can_read_is_refused_before_harbor_since_the_container_runs_the_agent_as_someone_else(tmp_path):
    """Harbor stages the project into the container with its modes, and the agent runs there as an ordinary user: a trial on a project
    with a mode-600 file dies on `Permission denied`, after the run has started. (A strict umask makes such files without anyone
    noticing.)"""
    runner, ctx, *_ = setup(tmp_path)
    candidate = ctx.layout.loop / "round-0" / "candidates" / "tighter" / "agent"
    (candidate / "skills").mkdir(parents=True)
    (candidate / "langgraph.json").write_text("{}")
    (candidate / "agent.yaml").write_text("system_prompt: y\n")
    (candidate / "skills" / "note.md").write_text("x")
    (candidate / "skills" / "note.md").chmod(0o600)
    with pytest.raises(Refusal) as refused:
        measure.run(ctx, arm="tighter", split="dev", agent=candidate)
    message = str(refused.value)
    assert "skills/note.md" in message and f"chmod -R a+rX {candidate}" in message
    assert not [c for c in runner.calls if c.argv[0] == HARBOR]
    (candidate / "skills" / "note.md").chmod(0o644)
    (candidate / "skills").chmod(0o700)
    with pytest.raises(Refusal, match="skills"):
        measure.run(ctx, arm="tighter", split="dev", agent=candidate)


# --- the allowlist on Docker Desktop -----------------------------------------------------------------------------------------------------


def caveat(runner, ctx, out, operating_system: str) -> list[str]:
    runner.on("docker", "info", result=Result(0, operating_system + "\n", ""))
    measure.run(ctx, arm="baseline", split="dev", agent=None)
    return [line for line in out if "allowlist" in line]


def test_on_docker_desktop_the_run_says_the_agents_network_allowlist_is_not_enforced(tmp_path):
    """The tasks name the model endpoint's host as the agent's only network, and Docker Desktop on macOS cannot enforce Harbor's
    per-container network rules: the policy the export wrote is not a policy the machine holds, and a run says so."""
    runner, ctx, out, _ = setup(tmp_path)
    [line] = caveat(runner, ctx, out, "Docker Desktop")
    assert "Docker Desktop" in line and "not enforced" in line and "integrate.api.nvidia.com" in line and "Colima" in line


def test_on_a_docker_that_can_enforce_it_nothing_is_said(tmp_path):
    runner, ctx, out, _ = setup(tmp_path)
    assert caveat(runner, ctx, out, "Ubuntu 24.04.1 LTS") == []


def test_docker_is_asked_for_its_operating_system(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    measure.run(ctx, arm="baseline", split="dev", agent=None)
    [asked] = [c for c in runner.calls if c.has("docker", "info")]
    assert argument(asked, "--format") == "{{.OperatingSystem}}"


def test_a_context_does_not_print_the_callers_environment(tmp_path):
    """A Context in a traceback, a log line or an assertion message would otherwise carry every variable of the shell it was started in."""
    runner, ctx, *_ = setup(tmp_path, environ={"PATH": "/fake/bin", "SOME_TOKEN_OF_THE_CALLERS": "hunter2-the-callers-own"})
    for shown in (repr(ctx), str(ctx), f"{ctx!r}"):
        assert "hunter2" not in shown and "SOME_TOKEN_OF_THE_CALLERS" not in shown and KEY not in shown


# --- the other shapes a key takes in a file ----------------------------------------------------------------------------------------------
#
# The scan of the run folder was for the key as it is. A provider that echoes a key in an error, a log that URL-encodes a request, a
# trajectory that holds a base64 blob (an Authorization header of the Basic kind, an attachment) hold it in another shape.

ODD_KEY = "nvapi-AB/cd+EF=gh_ij~kl-0123456789"  # characters that percent-encoding and base64 both change


def holds(tmp_path: Path, text: bytes, key: str = ODD_KEY) -> bool:
    from live.secret import Secret, files_holding

    folder = tmp_path / "scanned"
    folder.mkdir(exist_ok=True)
    (folder / "file.txt").write_bytes(text)
    return files_holding(folder, Secret(key)) != []


@pytest.mark.parametrize("hex_case", ["upper", "lower"])
def test_a_url_encoded_key_is_found_whatever_the_case_of_its_percent_escapes(tmp_path, hex_case):
    from urllib.parse import quote

    encoded = quote(ODD_KEY, safe="")
    assert encoded != ODD_KEY and "%2F" in encoded
    if hex_case == "lower":
        encoded = encoded.replace("%2F", "%2f").replace("%2B", "%2b").replace("%3D", "%3d")
    assert holds(tmp_path, f"GET /v1/chat?api_key={encoded}&n=1 HTTP/1.1\n".encode())


@pytest.mark.parametrize("alphabet", ["standard", "urlsafe"])
@pytest.mark.parametrize("before", [0, 1, 2], ids=lambda n: f"{n}-bytes-before")
@pytest.mark.parametrize("after", [0, 1, 2], ids=lambda n: f"{n}-bytes-after")
def test_a_key_inside_a_base64_blob_is_found_at_every_alignment_and_in_both_alphabets(tmp_path, alphabet, before, after):
    """Base64 turns three bytes into four characters, so the key's own characters depend on where in the blob it starts and, at its
    end, on what follows it: the scan looks for the characters that depend on the key alone, at each of the three starts."""
    import base64

    encode = base64.b64encode if alphabet == "standard" else base64.urlsafe_b64encode
    blob = b"\x91\xfe" * 9 + b"u" * before + ODD_KEY.encode() + b"\x07\xc3" * 5 + b"v" * after
    assert holds(tmp_path, b'{"authorization": "Basic ' + encode(blob) + b'"}')


def test_a_key_that_is_the_whole_base64_text_is_found_too(tmp_path):
    import base64

    assert holds(tmp_path, base64.b64encode(ODD_KEY.encode()))


def test_text_that_merely_looks_like_base64_is_not_taken_for_the_key(tmp_path):
    import base64

    assert not holds(tmp_path, base64.b64encode(b"an ordinary answer about land law, with no key in it " * 20))
    assert not holds(tmp_path, b"api_key=" + b"abcdefgh0123456789" * 40)


def test_the_other_shapes_are_found_across_the_scans_chunk_boundary_too(tmp_path):
    import base64

    needle = base64.b64encode(b"..." + ODD_KEY.encode() + b"...")
    assert holds(tmp_path, b"x" * (1024 * 1024 - 7) + needle)


def test_a_key_of_the_shortest_length_is_still_scanned_in_every_shape(tmp_path):
    import base64
    from urllib.parse import quote

    key = "a/b+c=d9"
    assert len(key) == 8
    assert holds(tmp_path, key.encode(), key) and holds(tmp_path, quote(key, safe="").encode(), key)
    assert holds(tmp_path, base64.b64encode(b"pad" + key.encode() + b"pad"), key)
