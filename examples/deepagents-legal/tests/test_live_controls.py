"""`controls`: the five controls of the run, summarized by the engine, judged, and (by the person's word) recorded.

The oracle solves each task from its reference, so every task must score 1; nop does nothing, so every task must score 0. Both run on
every split. Three agents that use no model, which the Harbor export ships beside the test tasks (Abstain, Echo and CiteAll), run on
test too, from the copy `sai-loop controls-env` made after holding their two files to the hashes the run's frozen suite names: Harbor
imports them into its own process, so it is never pointed at the export's own folder. A task the oracle cannot solve or that nop passes
is broken, and the loop is never run on a broken task: fix the eval set and prepare a new run. The five go to `sai-loop controls` only
when the person gives their role with --by: recording is a person's step.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from live import controls as controls_step
from live.errors import Refusal
from live.layout import SPLITS
from live.proc import Result
from live_support import (CONTROL_ARMS, CONTROL_REWARDS, HARBOR, KEY, CwdWatch, FakeRunner, argument, context_for, controls_env_makes,
                          fake_prepared_run, settings_for, summarizer, summary_text)

TASKS = {"dev": ("qa-a", "qa-b"), "test": ("qa-c", "qa-d", "qa-e"), "holdout": ("qa-f",)}
DEGENERATE = (("abstain", "Abstain"), ("echo", "Echo"), ("cite-all", "CiteAll"))  # the arm's label, and its class in sai_controls


def wanted(arm: str) -> float:
    """What a control scores on a sound suite: the oracle 1, and nop and the agents that use no model 0."""
    return CONTROL_REWARDS[arm]


def setup(tmp_path, *, scenario=None, **context):
    runner = FakeRunner()
    ctx, out, err = context_for(tmp_path, runner, **context)
    folders = fake_prepared_run(ctx.layout, tasks=TASKS)
    runner.on("docker", "info", result=Result(0, "29.7.2\n", ""))
    runner.on("sai-loop", "verify-frozen", result=Result(0, "verify-frozen: ok\n", ""))
    runner.on("sai-loop", "summarize", result=summarizer(scenario, tasks=TASKS))
    runner.on("sai-loop", "controls-env", result=controls_env_makes)
    ctx.layout.jobs.mkdir()
    ctx.layout.summaries.mkdir()

    def harbor_ran(call) -> Result:
        (ctx.layout.jobs / argument(call, "--job-name")).mkdir()
        return Result(0)

    runner.on(HARBOR, "run", result=harbor_ran)
    return runner, ctx, out, err, folders


def harbor_calls(runner):
    return [c for c in runner.calls if c.argv[0] == HARBOR]


def degenerate_calls(runner):
    """Harbor's runs of the three agents that use no model: they are imported as module:Class."""
    return [c for c in harbor_calls(runner) if "sai_controls" in argument(c, "-a")]


def oracle_and_nop_calls(runner):
    return [c for c in harbor_calls(runner) if "sai_controls" not in argument(c, "-a")]


# --- what is run -----------------------------------------------------------------------------------------------------------------


def test_the_oracle_and_nop_run_on_every_split_in_order_with_one_attempt_and_no_model(tmp_path):
    runner, ctx, _, _, folders = setup(tmp_path)
    assert controls_step.controls(ctx) == 0
    calls = oracle_and_nop_calls(runner)
    assert [(argument(c, "--job-name"), argument(c, "-a")) for c in calls] == [
        (f"control-{arm}-{split}", arm) for split in SPLITS for arm in ("oracle", "nop")
    ]  # fmt: skip
    for call in calls:
        split = argument(call, "--job-name").rsplit("-", 1)[1]
        assert argument(call, "-p") == str(folders[split]) and argument(call, "-k") == "1" and argument(call, "-o") == str(ctx.layout.jobs)
        assert "-m" not in call.argv and "--base-url" not in call.argv and "--api-key-name" not in call.argv


def test_controls_run_four_at_a_time_since_they_call_no_model_whatever_concurrency_the_settings_give(tmp_path):
    runner, ctx, *_ = setup(tmp_path, settings=settings_for(tmp_path, concurrency=1))
    controls_step.controls(ctx)
    assert {argument(c, "-n") for c in harbor_calls(runner)} == {str(controls_step.CONCURRENCY)} == {"4"}


def test_harbor_gets_telemetry_off_and_no_key_for_a_control_though_the_settings_have_one(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    controls_step.controls(ctx)
    assert len(harbor_calls(runner)) == 9
    for call in harbor_calls(runner):
        assert call.env["HARBOR_TELEMETRY"] == "0" and not {"NVIDIA_API_KEY", "LIVE_MODEL_API_KEY"} & set(call.env)
        assert KEY not in call.line and KEY not in "".join(call.env.values())
        assert "VIRTUAL_ENV" not in call.env and set(call.env) <= {"PATH", "HOME", "HARBOR_TELEMETRY", "PYTHONPATH"}
    assert all("PYTHONPATH" not in c.env for c in oracle_and_nop_calls(runner)), "the oracle and nop need nothing on the path"


def test_each_job_is_summarized_by_the_engine_under_its_arm_and_split_into_the_runs_summaries(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    controls_step.controls(ctx)
    summaries = runner.where("sai-loop", "summarize")
    assert [(argument(c, "--arm"), argument(c, "--split")) for c in summaries] == [
        *((arm, split) for split in SPLITS for arm in ("oracle", "nop")), *((arm, "test") for arm, _ in DEGENERATE)
    ]  # fmt: skip
    for call in summaries:
        name = f"control-{argument(call, '--arm')}-{argument(call, '--split')}"
        assert call.argv[call.argv.index("summarize") + 1] == str(ctx.layout.jobs / name)
        assert argument(call, "--run") == str(ctx.layout.loop) and argument(call, "--out") == str(ctx.layout.summaries / f"{name}.json")
        assert "--agent" not in call.argv, "a control is no agent folder"


def test_what_is_frozen_is_verified_before_anything_runs(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    controls_step.controls(ctx)
    first = next(i for i, c in enumerate(runner.calls) if c.argv[0] == HARBOR)
    assert any(c.has("sai-loop", "verify-frozen") for c in runner.calls[:first])


def test_a_change_to_what_was_frozen_stops_controls_before_harbor_starts(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    runner.on("sai-loop", "verify-frozen", result=Result(1, "tasks-dev: changed\nverify-frozen: 1 changed\n", ""))
    with pytest.raises(Refusal, match="changed"):
        controls_step.controls(ctx)
    assert harbor_calls(runner) == [] and runner.where("sai-loop", "controls-env") == []


# --- what it needs -----------------------------------------------------------------------------------------------------------------


def test_without_harbor_it_is_refused_saying_how_to_install_it(tmp_path):
    runner, ctx, *_ = setup(tmp_path, harbor=None, environ={"PATH": str(tmp_path / "empty")})
    with pytest.raises(Refusal) as refused:
        controls_step.controls(ctx)
    assert "uv tool install harbor==0.27.0" in str(refused.value) and "HARBOR_BIN" in str(refused.value)
    assert runner.calls == [] or not harbor_calls(runner)


def test_with_docker_down_it_is_refused_before_harbor_starts(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    runner.on("docker", "info", result=Result(1, "", "Cannot connect to the Docker daemon"))
    with pytest.raises(Refusal, match="Docker"):
        controls_step.controls(ctx)
    assert harbor_calls(runner) == []


def test_harbor_exiting_non_zero_stops_controls_naming_the_job(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    runner.on(HARBOR, "run", "control-nop-dev", result=Result(3))
    with pytest.raises(Refusal) as refused:
        controls_step.controls(ctx)
    assert "control-nop-dev" in str(refused.value) and "3" in str(refused.value)
    assert not any(argument(c, "--arm") == "oracle" and argument(c, "--split") == "test" for c in runner.where("sai-loop", "summarize"))


# --- the verdict on the oracle and nop ---------------------------------------------------------------------------------------------


def test_when_the_oracle_scores_one_and_nop_zero_everywhere_controls_say_so_and_exit_0(tmp_path):
    _, ctx, out, _, _ = setup(tmp_path)
    assert controls_step.controls(ctx) == 0
    text = "\n".join(out)
    assert "controls: ok" in text and "oracle" in text and "nop" in text
    for split in SPLITS:
        assert split in text


def test_a_task_the_oracle_cannot_solve_fails_the_controls_and_is_named(tmp_path):
    scenario = lambda arm, split: {t: (0.0 if (arm, split, t) == ("oracle", "test", "qa-d") else wanted(arm)) for t in TASKS[split]}
    _, ctx, out, err, _ = setup(tmp_path, scenario=scenario)
    assert controls_step.controls(ctx) == 1
    text = "\n".join(out + err)
    assert "controls: FAILED" in text and "qa-d" in text and "oracle" in text and "never change the run" in text
    assert "qa-c" not in text.split("controls: FAILED")[1], "only the broken task is named"


def test_a_task_nop_passes_fails_the_controls_and_is_named(tmp_path):
    scenario = lambda arm, split: {t: (1.0 if (arm, split, t) == ("nop", "dev", "qa-b") else wanted(arm)) for t in TASKS[split]}
    _, ctx, out, err, _ = setup(tmp_path, scenario=scenario)
    assert controls_step.controls(ctx) == 1
    text = "\n".join(out + err)
    assert "qa-b" in text and "nop" in text and "scored 1" in text


def test_a_partial_reward_is_not_a_one_or_a_zero(tmp_path):
    scenario = lambda arm, split: {t: (0.5 if (arm, t) == ("oracle", "qa-f") else wanted(arm)) for t in TASKS[split]}
    _, ctx, out, err, _ = setup(tmp_path, scenario=scenario)
    assert controls_step.controls(ctx) == 1 and "qa-f" in "\n".join(out + err)


def test_a_trial_the_infrastructure_lost_or_a_task_with_no_trial_is_no_pass_for_a_control(tmp_path):
    def scenario(arm, split):
        rewards = {t: wanted(arm) for t in TASKS[split]}
        if (arm, split) == ("oracle", "dev"):
            rewards["qa-a"] = None  # void
        if (arm, split) == ("nop", "test"):
            del rewards["qa-e"]  # never run
        return rewards

    _, ctx, out, err, _ = setup(tmp_path, scenario=scenario)
    assert controls_step.controls(ctx) == 1
    text = "\n".join(out + err)
    assert "qa-a" in text and "no grade" in text and "qa-e" in text and "no trial" in text


# --- a run that is picked up again -----------------------------------------------------------------------------------------------------


def test_a_control_already_summarized_is_not_run_again(tmp_path):
    runner, ctx, out, _, _ = setup(tmp_path)
    (ctx.layout.summaries / "control-oracle-dev.json").write_text(summary_text("oracle", "dev", {"qa-a": 1.0, "qa-b": 1.0}), encoding="utf-8")
    assert controls_step.controls(ctx) == 0
    assert "control-oracle-dev" not in [argument(c, "--job-name") for c in harbor_calls(runner)]
    assert len(harbor_calls(runner)) == 8 and "already summarized" in "\n".join(out)


def test_a_job_folder_with_no_summary_is_an_interrupted_one_and_is_refused_saying_what_to_do(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    (ctx.layout.jobs / "control-oracle-dev").mkdir()
    with pytest.raises(Refusal) as refused:
        controls_step.controls(ctx)
    assert str(ctx.layout.jobs / "control-oracle-dev") in str(refused.value) and "delete" in str(refused.value)
    assert harbor_calls(runner) == []


# --- the three agents that use no model: from the engine's verified copy -----------------------------------------------------------------


def test_the_agents_that_use_no_model_run_on_test_one_attempt_each_as_module_and_class(tmp_path):
    runner, ctx, _, _, folders = setup(tmp_path)
    assert controls_step.controls(ctx) == 0
    calls = degenerate_calls(runner)
    assert [(argument(c, "--job-name"), argument(c, "-a")) for c in calls] == [
        (f"control-{arm}-test", f"sai_controls:{cls}") for arm, cls in DEGENERATE
    ]  # fmt: skip
    for call in calls:
        assert argument(call, "-p") == str(folders["test"]) and argument(call, "-k") == "1" and argument(call, "-o") == str(ctx.layout.jobs)
        assert "--ak" not in call.argv, "the engine refuses a control that ran with an option"
        assert "-m" not in call.argv and "--base-url" not in call.argv and "--api-key-name" not in call.argv and "--agent-import-path" not in call.argv
    assert [argument(c, "-a") for c in harbor_calls(runner)][-3:] == [f"sai_controls:{cls}" for _, cls in DEGENERATE], "after the oracle and nop"


def test_they_are_run_from_the_copy_the_engine_made_and_never_from_the_exports_own_folder(tmp_path):
    runner, ctx, _, _, folders = setup(tmp_path)
    exports_own = folders["test"].parent / "controls"
    exports_own.mkdir()
    (exports_own / "sai_controls.py").write_text("# the export's own file: Harbor would import it into its own process, unchecked\n")
    assert controls_step.controls(ctx) == 0
    [made] = runner.where("sai-loop", "controls-env")
    copy = argument(made, "--out")
    calls = degenerate_calls(runner)
    assert len(calls) == 3
    for call in calls:
        assert call.env["PYTHONPATH"] == copy
    for call in runner.calls:
        assert str(exports_own) not in call.line and str(exports_own) not in "".join(call.env.values()), call.line


def test_the_engine_is_given_the_run_and_a_new_folder_of_the_runs_own_before_any_harbor_job(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    controls_step.controls(ctx)
    [made] = runner.where("sai-loop", "controls-env")
    assert made.argv[made.argv.index("controls-env") + 1] == str(ctx.layout.loop)
    assert Path(argument(made, "--out")).is_relative_to(ctx.layout.root), "the copy is in the run's folder, which is private to the user"
    assert runner.calls.index(made) < runner.calls.index(harbor_calls(runner)[0]), "verified first: a changed control stops the step before the long runs"
    assert made.capture, "the engine's words are read by the step, which says them where it must"


def test_the_copy_is_made_new_each_time_and_gone_when_the_step_is_done(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    seen: list[Path] = []
    runner.on(HARBOR, "run", "sai_controls:Echo", result=lambda call: (seen.append(Path(call.env["PYTHONPATH"])), (ctx.layout.jobs / argument(call, "--job-name")).mkdir(), Result(0))[2])
    controls_step.controls(ctx)
    [copy] = seen
    assert not copy.exists() and not copy.parent.exists(), "removed when the step is done: nothing of it is left to be trusted later"
    assert not list(ctx.layout.root.glob("controls-env*")), "and no folder of it is left in the run"


def test_the_copy_is_gone_when_a_job_failed_too(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    runner.on(HARBOR, "run", "control-echo-test", result=Result(7))
    with pytest.raises(Refusal, match="control-echo-test"):
        controls_step.controls(ctx)
    assert not list(ctx.layout.root.glob("controls-env*"))


def test_the_copy_is_in_a_private_folder_the_runner_removes_even_though_the_engine_made_its_files_read_only(tmp_path):
    """The engine writes the files mode 0400 in a 0700 folder: removing the folder must still work."""
    runner, ctx, *_ = setup(tmp_path)

    def made(call) -> Result:
        done = controls_env_makes(call)
        for file in Path(argument(call, "--out")).iterdir():
            file.chmod(0o400)
        return done

    runner.on("sai-loop", "controls-env", result=made)
    controls_step.controls(ctx)
    assert not list(ctx.layout.root.glob("controls-env*"))


def test_an_engine_that_refuses_the_controls_stops_the_step_before_any_harbor_job_with_its_own_words(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    runner.on("sai-loop", "controls-env", result=Result(2, "", "error: sai_controls.py hashes to 0a1b2c and the suite names 3d4e5f: the controls changed since the export\n"))
    with pytest.raises(Refusal) as refused:
        controls_step.controls(ctx)
    message = str(refused.value)
    assert "controls-env" in message and "hashes to 0a1b2c" in message and "the controls changed since the export" in message
    assert harbor_calls(runner) == [], "not the oracle either: the long runs wait for a copy that is sound"
    assert not list(ctx.layout.root.glob("controls-env*"))


def test_a_suite_whose_export_shipped_no_controls_is_refused_saying_to_export_again(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    runner.on("sai-loop", "controls-env", result=Result(2, "", "error: suite.json lists no controls (a Harbor export of a current sai-evalset ships them)\n"))
    with pytest.raises(Refusal, match="lists no controls"):
        controls_step.controls(ctx)
    assert harbor_calls(runner) == []


def test_with_all_three_already_summarized_no_copy_is_made(tmp_path):
    runner, ctx, out, _, _ = setup(tmp_path)
    controls_step.controls(ctx)
    runner.calls.clear()
    assert controls_step.controls(ctx) == 0
    assert runner.where("sai-loop", "controls-env") == [] and harbor_calls(runner) == []
    assert "already summarized" in "\n".join(out)


def test_with_one_of_the_three_left_a_new_copy_is_made_and_only_that_one_runs(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    controls_step.controls(ctx)
    (ctx.layout.summaries / "control-echo-test.json").unlink()
    (ctx.layout.jobs / "control-echo-test").rmdir()
    runner.calls.clear()
    assert controls_step.controls(ctx) == 0
    assert len(runner.where("sai-loop", "controls-env")) == 1
    assert [argument(c, "--job-name") for c in harbor_calls(runner)] == ["control-echo-test"]


def test_each_degenerate_control_is_summarized_under_its_own_arm_on_test(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    controls_step.controls(ctx)
    summaries = {argument(c, "--arm"): c for c in runner.where("sai-loop", "summarize")}
    assert set(summaries) == set(CONTROL_ARMS)
    for arm, _cls in DEGENERATE:
        call = summaries[arm]
        assert argument(call, "--split") == "test" and argument(call, "--out") == str(ctx.layout.summaries / f"control-{arm}-test.json")
        assert "--agent" not in call.argv


def test_a_task_a_degenerate_control_passes_is_named_as_weak_and_does_not_fail_the_controls(tmp_path):
    def scenario(arm, split):
        rewards = {t: wanted(arm) for t in TASKS[split]}
        if (arm, split) == ("echo", "test"):
            rewards["qa-d"] = 1.0
        return rewards

    runner, ctx, out, err, folders = setup(tmp_path, scenario=scenario)
    assert controls_step.controls(ctx) == 0
    text = "\n".join(out)
    assert "abstain passes 0 of 3" in text and "echo passes 1 of 3" in text and "cite-all passes 0 of 3" in text
    assert "qa-d" in text.split("echo passes 1 of 3")[1].splitlines()[0] and "weak" in text


def test_an_agent_that_uses_no_model_whose_trials_were_all_lost_fails_the_controls_and_is_named(tmp_path):
    """Found by the integration pass: real Harbor raised in every trial of the three (they lacked a capability), Harbor itself exited 0, and
    the step went on to say `controls: ok so far` with three controls that had measured nothing."""
    scenario = lambda arm, split: {t: (None if arm == "abstain" else wanted(arm)) for t in TASKS[split]}
    runner, ctx, out, err, _ = setup(tmp_path, scenario=scenario)
    assert controls_step.controls(ctx, by="agent owner") == 1
    text = "\n".join(out + err)
    assert "controls: FAILED" in text and "abstain on test: qa-c has no grade" in text and "qa-e has no grade" in text
    assert "echo on test" not in text, "only the control that measured nothing is named"
    assert engine_calls_to_controls(runner) == [], "nothing is recorded of a measurement that was not made"


def test_an_agent_that_uses_no_model_with_no_trial_for_a_task_fails_the_controls(tmp_path):
    def scenario(arm, split):
        rewards = {t: wanted(arm) for t in TASKS[split]}
        if (arm, split) == ("cite-all", "test"):
            del rewards["qa-d"]
        return rewards

    _, ctx, out, err, _ = setup(tmp_path, scenario=scenario)
    assert controls_step.controls(ctx) == 1
    assert "cite-all on test: qa-d has no trial" in "\n".join(out + err)


def test_what_a_task_scores_for_an_agent_that_uses_no_model_is_not_judged_a_pass_is_what_makes_it_weak(tmp_path):
    scenario = lambda arm, split: {t: (0.5 if arm == "echo" else wanted(arm)) for t in TASKS[split]}
    _, ctx, out, _, _ = setup(tmp_path, scenario=scenario)
    assert controls_step.controls(ctx) == 0, "a reward of 0.5 is neither a pass nor a lost trial: the engine decides what it means"


def test_a_degenerate_control_that_could_not_run_is_said_and_the_step_stops_on_it(tmp_path):
    runner, ctx, out, err, folders = setup(tmp_path)
    runner.on(HARBOR, "run", "control-echo-test", result=Result(7))
    with pytest.raises(Refusal, match="control-echo-test"):
        controls_step.controls(ctx)
    assert "control-cite-all-test" not in [argument(c, "--job-name") for c in harbor_calls(runner)]


# --- recording the five: the person's step ---------------------------------------------------------------------------------------------


def five_summaries(ctx) -> dict[str, str]:
    return {arm: str(ctx.layout.summaries / f"control-{arm}-test.json") for arm in CONTROL_ARMS}


def engine_calls_to_controls(runner):
    return [c for c in runner.calls if c.has("sai-loop", "controls")]


def test_the_engine_is_never_asked_whether_it_has_a_controls_command(tmp_path):
    """The two engines are of one checkout, so the command is there: it is used, not looked for."""
    runner, ctx, *_ = setup(tmp_path)
    controls_step.controls(ctx, by="agent owner")
    assert not [c for c in runner.calls if "--help" in c.argv]


def test_without_by_the_command_that_records_them_is_shown_for_the_person_and_not_run(tmp_path):
    runner, ctx, out, _, _ = setup(tmp_path)
    assert controls_step.controls(ctx) == 0
    assert engine_calls_to_controls(runner) == [], "recording is the person's step: it is shown, never taken for them"
    text = "\n".join(out)
    assert "sai-loop" in text and "controls" in text and str(ctx.layout.loop) in text and "--by" in text and "person" in text
    for arm, path in five_summaries(ctx).items():
        assert f"--summary {arm}={path}" in text
    assert "controls: ok" in text


def test_the_command_shown_is_the_engines_own_with_the_five_summaries_in_the_engines_order(tmp_path):
    _, ctx, out, _, _ = setup(tmp_path)
    controls_step.controls(ctx)
    [shown] = [line.strip() for line in out if "sai-loop controls" in line and "--summary" in line]
    words = shown.split()
    assert words[:5] == ["/fake/bin/uv", "run", "--frozen", "--project", str(ctx.repo.loop_engine)] and words[5:8] == ["sai-loop", "controls", str(ctx.layout.loop)]
    assert [w for i, w in enumerate(words) if words[i - 1] == "--summary"] == [f"{arm}={path}" for arm, path in five_summaries(ctx).items()]
    assert "--by" in words and shown.endswith("--by '<your role>'")


def test_with_by_the_person_records_them_and_the_engines_answer_is_the_steps(tmp_path):
    runner, ctx, out, _, _ = setup(tmp_path)
    runner.on("sai-loop", "controls", str(ctx.layout.loop), result=Result(0, "recorded controls.json: 5 controls on test, 18 judged tasks\nthe suite is not gameable\n", ""))
    assert controls_step.controls(ctx, by="agent owner") == 0
    [call] = engine_calls_to_controls(runner)
    assert call.argv[call.argv.index("controls") + 1] == str(ctx.layout.loop)
    assert [a for i, a in enumerate(call.argv) if call.argv[i - 1] == "--summary"] == [f"{arm}={path}" for arm, path in five_summaries(ctx).items()]
    assert argument(call, "--by") == "agent owner" and "--again" not in call.argv
    text = "\n".join(out)
    assert "recorded controls.json" in text and "the suite is not gameable" in text and "controls: ok" in text
    assert "next: python -m live run --arm baseline --split dev" in text


def test_the_five_are_recorded_after_all_of_them_were_summarized(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    controls_step.controls(ctx, by="agent owner")
    [call] = engine_calls_to_controls(runner)
    summarized = [c for c in runner.calls if c.has("sai-loop", "summarize")]
    assert all(runner.calls.index(c) < runner.calls.index(call) for c in summarized)


def test_the_baseline_is_not_given_to_the_record_since_compare_holds_it_to_the_controls_itself(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    (ctx.layout.summaries / "baseline-test.json").write_text(summary_text("baseline", "test", {"qa-c": 1.0}), encoding="utf-8")
    controls_step.controls(ctx, by="agent owner")
    [call] = engine_calls_to_controls(runner)
    assert not any(a.startswith("baseline=") for a in call.argv)


def test_a_suite_the_engine_calls_gameable_fails_the_step_and_says_what_follows(tmp_path):
    runner, ctx, out, err, _ = setup(tmp_path)
    runner.on("sai-loop", "controls", str(ctx.layout.loop), result=Result(
        1, "recorded controls.json: 5 controls on test, 18 judged tasks\nGAMEABLE: echo passes 8 of 18 judged tasks (44 %), more than the floor of 15 %\n"
           "weak tasks (fix them with the experts, and start a new run): echo: qa-c, qa-d\n", ""))  # fmt: skip
    assert controls_step.controls(ctx, by="agent owner") == 1
    text = "\n".join(out + err)
    assert "GAMEABLE: echo passes 8 of 18" in text and "weak tasks" in text
    assert "controls: FAILED" in text and "compare" in text and "controls: ok" not in text


def test_an_engine_that_refuses_the_record_is_a_refusal_with_its_message(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    runner.on("sai-loop", "controls", str(ctx.layout.loop), result=Result(2, "", "error: controls.json exists already: a record is never replaced\n"))
    with pytest.raises(Refusal, match="never replaced"):
        controls_step.controls(ctx, by="agent owner")


def test_a_broken_suite_is_not_recorded_as_anything_the_command_is_neither_shown_nor_run(tmp_path):
    scenario = lambda arm, split: {t: (0.0 if (arm, split, t) == ("oracle", "test", "qa-d") else wanted(arm)) for t in TASKS[split]}
    runner, ctx, out, err, folders = setup(tmp_path, scenario=scenario)
    runner.on("sai-loop", "controls", str(ctx.layout.loop), result=Result(0))
    assert controls_step.controls(ctx, by="agent owner") == 1
    assert engine_calls_to_controls(runner) == [] and "To record them" not in "\n".join(out)


def test_the_controls_start_harbor_in_an_empty_private_folder_too(tmp_path, monkeypatch):
    """The same planted .env.local would reach the container of an oracle run as well (see test_live_measure.py)."""
    runner, ctx, _, _, folders = setup(tmp_path)
    watch = CwdWatch()
    runner.on(HARBOR, "run", result=lambda call: (watch(call), (ctx.layout.jobs / argument(call, "--job-name")).mkdir(), Result(0))[2])
    typed = tmp_path / "typed-here"
    typed.mkdir()
    (typed / ".env.local").write_text("LANGSMITH_TRACING=true\n")
    monkeypatch.chdir(typed)
    assert controls_step.controls(ctx) == 0
    assert len(watch.seen) == 9
    for cwd, entries, mode in watch.seen:
        assert cwd not in (ctx.repo.root, typed) and cwd.is_relative_to(ctx.layout.root) and entries == [] and mode == 0o700


def test_the_controls_run_harbor_with_a_umask_of_022_too(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    controls_step.controls(ctx)
    assert {call.umask for call in harbor_calls(runner)} == {0o022}


def test_the_engines_copy_is_made_with_the_engines_own_private_umask_not_harbors(tmp_path):
    """The engine sets the folder's and the files' modes itself, and writes nothing else: it runs as every engine command does."""
    runner, ctx, *_ = setup(tmp_path)
    controls_step.controls(ctx)
    [made] = runner.where("sai-loop", "controls-env")
    assert made.umask == 0o077 and made.cwd == ctx.repo.root and made.env["HARBOR_TELEMETRY"] == "0" and "VIRTUAL_ENV" not in made.env


@pytest.mark.skipif(os.name != "posix", reason="modes")
def test_the_folder_the_copy_goes_in_is_private_to_the_user(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    modes: list[int] = []
    runner.on("sai-loop", "controls-env", result=lambda call: (modes.append(stat.S_IMODE(Path(argument(call, "--out")).parent.stat().st_mode)), controls_env_makes(call))[1])
    controls_step.controls(ctx)
    assert modes == [0o700]
