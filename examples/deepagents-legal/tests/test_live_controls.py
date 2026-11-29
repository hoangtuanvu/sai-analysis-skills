"""`controls`: Harbor's oracle and nop on every split's tasks, summarized by the engine, and the verdict on them.

The oracle solves each task from its reference, so every task must score 1; nop does nothing, so every task must score 0. A task
that fails either is broken, and the loop is never run on a broken task: fix the eval set and prepare a new run.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from live import controls as controls_step
from live.errors import Refusal
from live.layout import SPLITS
from live.proc import Result
from live_support import HARBOR, KEY, CwdWatch, FakeRunner, argument, context_for, fake_prepared_run, settings_for, summary_text

TASKS = {"dev": ("qa-a", "qa-b"), "test": ("qa-c", "qa-d", "qa-e"), "holdout": ("qa-f",)}


def setup(tmp_path, *, scenario=None, engine_has_controls: bool = False, **context):
    runner = FakeRunner()
    ctx, out, err = context_for(tmp_path, runner, **context)
    folders = fake_prepared_run(ctx.layout, tasks=TASKS)
    runner.on("docker", "info", result=Result(0, "29.7.2\n", ""))
    runner.on("sai-loop", "verify-frozen", result=Result(0, "verify-frozen: ok\n", ""))
    from live_support import summarizer

    runner.on("sai-loop", "summarize", result=summarizer(scenario, tasks=TASKS))
    runner.on("sai-loop", "controls", "--help", result=Result(0 if engine_has_controls else 2, "", ""))
    ctx.layout.jobs.mkdir()
    ctx.layout.summaries.mkdir()

    def harbor_ran(call) -> Result:
        (ctx.layout.jobs / argument(call, "--job-name")).mkdir()
        return Result(0)

    runner.on(HARBOR, "run", result=harbor_ran)
    return runner, ctx, out, err, folders


def harbor_calls(runner):
    return [c for c in runner.calls if c.argv[0] == HARBOR]


# --- what is run -----------------------------------------------------------------------------------------------------------------


def test_the_oracle_and_nop_run_on_every_split_in_order_with_one_attempt_and_no_model(tmp_path):
    runner, ctx, _, _, folders = setup(tmp_path)
    assert controls_step.controls(ctx) == 0
    calls = harbor_calls(runner)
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
    for call in harbor_calls(runner):
        assert call.env["HARBOR_TELEMETRY"] == "0" and not {"NVIDIA_API_KEY", "LIVE_MODEL_API_KEY"} & set(call.env)
        assert KEY not in call.line and KEY not in "".join(call.env.values())
        assert "VIRTUAL_ENV" not in call.env and set(call.env) <= {"PATH", "HOME", "HARBOR_TELEMETRY"}


def test_each_job_is_summarized_by_the_engine_under_its_arm_and_split_into_the_runs_summaries(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    controls_step.controls(ctx)
    summaries = runner.where("sai-loop", "summarize")
    assert [(argument(c, "--arm"), argument(c, "--split")) for c in summaries] == [(arm, split) for split in SPLITS for arm in ("oracle", "nop")]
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
    assert harbor_calls(runner) == []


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


# --- the verdict -------------------------------------------------------------------------------------------------------------------


def test_when_the_oracle_scores_one_and_nop_zero_everywhere_controls_say_so_and_exit_0(tmp_path):
    _, ctx, out, _, _ = setup(tmp_path)
    assert controls_step.controls(ctx) == 0
    text = "\n".join(out)
    assert "controls: ok" in text and "oracle" in text and "nop" in text
    for split in SPLITS:
        assert split in text


def test_a_task_the_oracle_cannot_solve_fails_the_controls_and_is_named(tmp_path):
    scenario = lambda arm, split: {t: (0.0 if (arm, split, t) == ("oracle", "test", "qa-d") else {"oracle": 1.0, "nop": 0.0}[arm]) for t in TASKS[split]}
    _, ctx, out, err, _ = setup(tmp_path, scenario=scenario)
    assert controls_step.controls(ctx) == 1
    text = "\n".join(out + err)
    assert "controls: FAILED" in text and "qa-d" in text and "oracle" in text and "never change the run" in text
    assert "qa-c" not in text.split("controls: FAILED")[1], "only the broken task is named"


def test_a_task_nop_passes_fails_the_controls_and_is_named(tmp_path):
    scenario = lambda arm, split: {t: (1.0 if (arm, split, t) == ("nop", "dev", "qa-b") else {"oracle": 1.0, "nop": 0.0}[arm]) for t in TASKS[split]}
    _, ctx, out, err, _ = setup(tmp_path, scenario=scenario)
    assert controls_step.controls(ctx) == 1
    text = "\n".join(out + err)
    assert "qa-b" in text and "nop" in text and "scored 1" in text


def test_a_partial_reward_is_not_a_one_or_a_zero(tmp_path):
    scenario = lambda arm, split: {t: (0.5 if (arm, t) == ("oracle", "qa-f") else {"oracle": 1.0, "nop": 0.0}[arm]) for t in TASKS[split]}
    _, ctx, out, err, _ = setup(tmp_path, scenario=scenario)
    assert controls_step.controls(ctx) == 1 and "qa-f" in "\n".join(out + err)


def test_a_trial_the_infrastructure_lost_or_a_task_with_no_trial_is_no_pass_for_a_control(tmp_path):
    def scenario(arm, split):
        rewards = {t: {"oracle": 1.0, "nop": 0.0}[arm] for t in TASKS[split]}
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
    assert len(harbor_calls(runner)) == 5 and "already summarized" in "\n".join(out)


def test_a_job_folder_with_no_summary_is_an_interrupted_one_and_is_refused_saying_what_to_do(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    (ctx.layout.jobs / "control-oracle-dev").mkdir()
    with pytest.raises(Refusal) as refused:
        controls_step.controls(ctx)
    assert str(ctx.layout.jobs / "control-oracle-dev") in str(refused.value) and "delete" in str(refused.value)
    assert harbor_calls(runner) == []


# --- the degenerate controls, where the export ships them -----------------------------------------------------------------------------------
#
# sai-eval-set's Harbor export can ship three agents that use no model next to the tasks, controls/sai_controls.py: Abstain, Echo and
# CiteAll. A task one of them passes is weak. And sai-loop can record the five controls (the oracle, nop and these) in one step, the
# person's, with --by: `sai-loop controls <run> --summary oracle=FILE ... --by ROLE`. Neither is in every checkout of the engines, so
# each is looked for before it is used.

DEGENERATE = (("abstain", "Abstain"), ("echo", "Echo"), ("cite-all", "CiteAll"))


def shipped(folders) -> Path:
    """The export's controls/ folder, as sai-eval-set writes it beside the test tasks."""
    controls = folders["test"].parent / "controls"
    controls.mkdir()
    (controls / "sai_controls.py").write_text("# the engine's own file\n")
    return controls


def test_the_degenerate_controls_the_export_ships_run_on_test_with_their_folder_on_pythonpath(tmp_path):
    runner, ctx, _, _, folders = setup(tmp_path)
    controls_folder = shipped(folders)
    assert controls_step.controls(ctx) == 0
    calls = [c for c in harbor_calls(runner) if "sai_controls" in " ".join(c.argv)]
    assert [(argument(c, "--job-name"), argument(c, "-a")) for c in calls] == [
        (f"control-{arm}-test", f"sai_controls:{cls}") for arm, cls in DEGENERATE
    ]  # fmt: skip
    for call in calls:
        assert argument(call, "-p") == str(folders["test"]) and argument(call, "-k") == "1"
        assert call.env["PYTHONPATH"] == str(controls_folder) and call.env["HARBOR_TELEMETRY"] == "0" and not {"NVIDIA_API_KEY", "LIVE_MODEL_API_KEY"} & set(call.env)
    others = [c for c in harbor_calls(runner) if c not in calls]
    assert len(others) == 6 and all("PYTHONPATH" not in c.env for c in others), "the oracle and nop need nothing on the path"


def test_each_degenerate_control_is_summarized_under_its_own_arm_on_test(tmp_path):
    runner, ctx, _, _, folders = setup(tmp_path)
    shipped(folders)
    controls_step.controls(ctx)
    summaries = {argument(c, "--arm"): c for c in runner.where("sai-loop", "summarize")}
    assert set(summaries) == {"oracle", "nop", "abstain", "echo", "cite-all"}
    for arm, _cls in DEGENERATE:
        call = summaries[arm]
        assert argument(call, "--split") == "test" and argument(call, "--out") == str(ctx.layout.summaries / f"control-{arm}-test.json")
        assert "--agent" not in call.argv


def test_where_the_export_ships_none_nothing_of_the_kind_is_run(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    controls_step.controls(ctx)
    assert not [c for c in harbor_calls(runner) if "sai_controls" in " ".join(c.argv)] and len(harbor_calls(runner)) == 6


def test_a_task_a_degenerate_control_passes_is_named_as_weak_and_does_not_fail_the_controls(tmp_path):
    def scenario(arm, split):
        rewards = {t: {"oracle": 1.0, "nop": 0.0}.get(arm, 0.0) for t in TASKS[split]}
        if (arm, split) == ("echo", "test"):
            rewards["qa-d"] = 1.0
        return rewards

    runner, ctx, out, err, folders = setup(tmp_path, scenario=scenario)
    shipped(folders)
    assert controls_step.controls(ctx) == 0
    text = "\n".join(out)
    assert "abstain passes 0 of 3" in text and "echo passes 1 of 3" in text and "cite-all passes 0 of 3" in text
    assert "qa-d" in text.split("echo passes 1 of 3")[1].splitlines()[0] and "weak" in text


def test_a_degenerate_control_that_could_not_run_is_said_and_the_rest_still_stands(tmp_path):
    runner, ctx, out, err, folders = setup(tmp_path)
    shipped(folders)
    runner.on(HARBOR, "run", "control-echo-test", result=Result(7))
    with pytest.raises(Refusal, match="control-echo-test"):
        controls_step.controls(ctx)


def five_summaries(ctx) -> dict[str, str]:
    return {arm: str(ctx.layout.summaries / f"control-{arm}-test.json") for arm in ("oracle", "nop", "abstain", "echo", "cite-all")}


def engine_calls_to_controls(runner):
    return [c for c in runner.calls if c.has("sai-loop", "controls") and "--help" not in c.argv]


def test_where_the_engine_records_controls_the_command_is_shown_for_the_person_and_not_run(tmp_path):
    runner, ctx, out, _, folders = setup(tmp_path, engine_has_controls=True)
    shipped(folders)
    assert controls_step.controls(ctx) == 0
    assert engine_calls_to_controls(runner) == [], "recording is the person's step: it is shown, never taken for them"
    text = "\n".join(out)
    assert "sai-loop controls" in text and str(ctx.layout.loop) in text and "--by" in text and "person" in text
    for arm, path in five_summaries(ctx).items():
        assert f"--summary {arm}={path}" in text


def test_with_by_the_person_records_them_and_the_engines_answer_is_the_steps(tmp_path):
    runner, ctx, out, _, folders = setup(tmp_path, engine_has_controls=True)
    shipped(folders)
    runner.on("sai-loop", "controls", str(ctx.layout.loop), result=Result(0, "recorded controls.json: 5 controls on test\n", ""))
    assert controls_step.controls(ctx, by="agent owner") == 0
    [call] = engine_calls_to_controls(runner)
    assert call.argv[call.argv.index("controls") + 1] == str(ctx.layout.loop)
    assert [a for i, a in enumerate(call.argv) if call.argv[i - 1] == "--summary"] == [f"{arm}={path}" for arm, path in five_summaries(ctx).items()]
    assert argument(call, "--by") == "agent owner"
    assert "recorded controls.json" in "\n".join(out)


def test_a_suite_the_engine_calls_gameable_fails_the_step(tmp_path):
    runner, ctx, out, err, folders = setup(tmp_path, engine_has_controls=True)
    shipped(folders)
    runner.on("sai-loop", "controls", str(ctx.layout.loop), result=Result(1, "the suite is gameable: echo passes 40 % of the judged tasks\n", ""))
    assert controls_step.controls(ctx, by="agent owner") == 1
    assert "gameable" in "\n".join(out + err)


def test_an_engine_that_refuses_the_call_is_a_refusal_with_its_message(tmp_path):
    runner, ctx, *_ , folders = setup(tmp_path, engine_has_controls=True)
    shipped(folders)
    runner.on("sai-loop", "controls", str(ctx.layout.loop), result=Result(2, "", "error: --by is the person's step\n"))
    with pytest.raises(Refusal, match="person's step"):
        controls_step.controls(ctx, by="agent owner")


def test_where_the_export_shipped_no_degenerate_controls_the_engine_is_not_given_a_partial_record(tmp_path):
    runner, ctx, out, err, _ = setup(tmp_path, engine_has_controls=True)
    assert controls_step.controls(ctx, by="agent owner") == 0
    assert engine_calls_to_controls(runner) == []
    text = "\n".join(out + err)
    assert "sai-loop controls" in text and "abstain" in text and "not recorded" in text


def test_where_the_engine_has_no_controls_command_nothing_is_shown_or_run(tmp_path):
    runner, ctx, out, _, folders = setup(tmp_path, engine_has_controls=False)
    shipped(folders)
    controls_step.controls(ctx)
    assert engine_calls_to_controls(runner) == [] and "sai-loop controls" not in "\n".join(out)


def test_a_broken_suite_is_not_recorded_as_anything_the_command_is_neither_shown_nor_run(tmp_path):
    scenario = lambda arm, split: {t: (0.0 if (arm, split, t) == ("oracle", "test", "qa-d") else {"oracle": 1.0, "nop": 0.0, "abstain": 0.0, "echo": 0.0, "cite-all": 0.0}[arm]) for t in TASKS[split]}
    runner, ctx, out, err, folders = setup(tmp_path, scenario=scenario, engine_has_controls=True)
    shipped(folders)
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
    assert len(watch.seen) == 6
    for cwd, entries, mode in watch.seen:
        assert cwd not in (ctx.repo.root, typed) and cwd.is_relative_to(ctx.layout.root) and entries == [] and mode == 0o700


def test_the_controls_run_harbor_with_a_umask_of_022_too(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    controls_step.controls(ctx)
    assert {call.umask for call in harbor_calls(runner)} == {0o022}
