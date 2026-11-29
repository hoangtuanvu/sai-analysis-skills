"""`compare` and `status`: the engine's own commands, given the run's paths so that the user does not have to."""

from __future__ import annotations

import pytest

from live import compare as compare_step
from live.errors import Refusal
from live.proc import Result
from live_support import FakeRunner, argument, context_for, fake_prepared_run, summary_text

TASKS = {"dev": ("qa-a",), "test": ("qa-c", "qa-d"), "holdout": ("qa-f",)}


def setup(tmp_path):
    runner = FakeRunner()
    ctx, out, err = context_for(tmp_path, runner)
    fake_prepared_run(ctx.layout, tasks=TASKS)
    ctx.layout.summaries.mkdir()
    candidate = ctx.layout.loop / "round-0" / "candidates" / "tighter" / "agent"
    candidate.mkdir(parents=True)
    return runner, ctx, out, err, candidate


def write(ctx, arm: str, split: str = "test") -> None:
    (ctx.layout.summaries / f"{arm}-{split}.json").write_text(summary_text(arm, split, {"qa-c": 1.0, "qa-d": 0.0}), encoding="utf-8")


def test_compare_gives_the_engine_the_round_the_candidate_and_the_two_test_summaries(tmp_path):
    runner, ctx, _, _, candidate = setup(tmp_path)
    write(ctx, "baseline")
    write(ctx, "tighter")
    runner.on("sai-loop", "compare", result=Result(0))
    assert compare_step.compare(ctx, candidate=candidate, baseline="baseline") == 0
    [call] = runner.where("sai-loop", "compare")
    assert call.argv[call.argv.index("compare") + 1] == str(ctx.layout.loop)
    assert argument(call, "--round") == "0" and argument(call, "--candidate") == "tighter"
    assert argument(call, "--baseline") == str(ctx.layout.summaries / "baseline-test.json")
    assert argument(call, "--against") == str(ctx.layout.summaries / "tighter-test.json")
    assert not call.capture, "the engine's verdict is printed as it says it"


def test_the_round_is_the_one_in_the_candidates_path_and_the_baseline_an_arm_the_user_names(tmp_path):
    runner, ctx, _, _, _ = setup(tmp_path)
    later = ctx.layout.loop / "round-2" / "candidates" / "b.1" / "agent"
    later.mkdir(parents=True)
    write(ctx, "kept-a")
    write(ctx, "b.1")
    runner.on("sai-loop", "compare", result=Result(0))
    compare_step.compare(ctx, candidate=later, baseline="kept-a")
    [call] = runner.where("sai-loop", "compare")
    assert argument(call, "--round") == "2" and argument(call, "--candidate") == "b.1"
    assert argument(call, "--baseline") == str(ctx.layout.summaries / "kept-a-test.json")


@pytest.mark.parametrize("code", [0, 1, 2])
def test_the_engines_exit_code_is_the_runners(tmp_path, code):
    runner, ctx, _, _, candidate = setup(tmp_path)
    write(ctx, "baseline")
    write(ctx, "tighter")
    runner.on("sai-loop", "compare", result=Result(code))
    assert compare_step.compare(ctx, candidate=candidate, baseline="baseline") == code


def test_a_missing_summary_is_refused_saying_which_run_to_make(tmp_path):
    runner, ctx, _, _, candidate = setup(tmp_path)
    write(ctx, "baseline")
    with pytest.raises(Refusal) as refused:
        compare_step.compare(ctx, candidate=candidate, baseline="baseline")
    assert "python -m live run --arm tighter" in str(refused.value) and "--split test" in str(refused.value)
    assert not runner.where("sai-loop", "compare")
    ctx.layout.summaries.joinpath("baseline-test.json").unlink()
    write(ctx, "tighter")
    with pytest.raises(Refusal, match="python -m live run --arm baseline"):
        compare_step.compare(ctx, candidate=candidate, baseline="baseline")


@pytest.mark.parametrize("where", ["round-0/agent", "round-0/candidates/tighter", "round-x/candidates/t/agent", "round-0/candidates/t/agent/skills",
                                   "elsewhere/round-0/candidates/t/agent"])
def test_a_folder_that_is_not_a_candidates_agent_in_the_run_is_refused_saying_where_it_is(tmp_path, where):
    runner, ctx, *_ = setup(tmp_path)
    folder = ctx.layout.loop / where if not where.startswith("elsewhere") else tmp_path / where
    folder.mkdir(parents=True, exist_ok=True)
    with pytest.raises(Refusal) as refused:
        compare_step.compare(ctx, candidate=folder, baseline="baseline")
    assert "round-N/candidates" in str(refused.value) and not runner.where("sai-loop", "compare")


def test_status_is_the_engines_with_the_run_folder_and_what_has_been_measured(tmp_path):
    runner, ctx, out, _, _ = setup(tmp_path)
    write(ctx, "baseline", "dev")
    write(ctx, "baseline", "test")
    write(ctx, "tighter")
    (ctx.layout.summaries / "control-oracle-dev.json").write_text("{}")
    runner.on("sai-loop", "status", result=Result(0))
    assert compare_step.status(ctx) == 0
    [call] = runner.where("sai-loop", "status")
    assert call.argv[-1] == str(ctx.layout.loop) and not call.capture
    text = "\n".join(out)
    assert str(ctx.layout.root) in text and "baseline on dev, test" in text and "tighter on test" in text
    assert "controls: not all summarized yet" in text and "python -m live controls" in text


def test_status_says_when_the_five_controls_are_all_summarized(tmp_path):
    runner, ctx, out, _, _ = setup(tmp_path)
    for arm in ("oracle", "nop"):
        for split in ("dev", "test", "holdout"):
            (ctx.layout.summaries / f"control-{arm}-{split}.json").write_text("{}")
    for arm in ("abstain", "echo", "cite-all"):
        (ctx.layout.summaries / f"control-{arm}-test.json").write_text("{}")
    compare_step.status(ctx)
    assert "controls: the five are summarized" in "\n".join(out)


def test_the_oracle_and_nop_alone_are_not_all_the_controls_any_more(tmp_path):
    """The three agents that use no model are controls too: without them on test the five cannot be recorded."""
    runner, ctx, out, _, _ = setup(tmp_path)
    for arm in ("oracle", "nop"):
        for split in ("dev", "test", "holdout"):
            (ctx.layout.summaries / f"control-{arm}-{split}.json").write_text("{}")
    compare_step.status(ctx)
    text = "\n".join(out)
    assert "controls: not all summarized yet" in text and "controls: the five are summarized" not in text


# --- a compare that gives no verdict, and the controls it may be waiting for ---------------------------------------------------------------


def test_a_compare_with_no_verdict_while_the_controls_are_not_recorded_says_how_they_are(tmp_path):
    runner, ctx, out, _, candidate = setup(tmp_path)
    write(ctx, "baseline")
    write(ctx, "tighter")
    runner.on("sai-loop", "compare", result=Result(1))
    assert compare_step.compare(ctx, candidate=candidate, baseline="baseline") == 1
    text = "\n".join(out)
    assert "controls" in text and "python -m live controls --by" in text and "person" in text


def test_nothing_is_said_of_the_controls_once_they_are_recorded_or_the_compare_gave_a_verdict(tmp_path):
    runner, ctx, out, _, candidate = setup(tmp_path)
    write(ctx, "baseline")
    write(ctx, "tighter")
    runner.on("sai-loop", "compare", result=Result(0))
    compare_step.compare(ctx, candidate=candidate, baseline="baseline")
    runner.on("sai-loop", "compare", result=Result(1))
    (ctx.layout.loop / "controls.json").write_text("{}")
    compare_step.compare(ctx, candidate=candidate, baseline="baseline")
    assert "python -m live controls" not in "\n".join(out)


# --- what the runner would do next ----------------------------------------------------------------------------------------------------


def hints(ctx_out: list[str]) -> list[str]:
    return [line for line in ctx_out if line.lstrip().startswith("next with the runner:")]


def test_status_points_at_the_runners_own_command_for_the_baseline_on_dev_first(tmp_path):
    runner, ctx, out, _, _ = setup(tmp_path)
    runner.on("sai-loop", "status", result=Result(0))
    compare_step.status(ctx)
    assert hints(out) == ["next with the runner: python -m live run --arm baseline --split dev"]


def test_then_for_the_baseline_on_test(tmp_path):
    runner, ctx, out, _, _ = setup(tmp_path)
    write(ctx, "baseline", "dev")
    compare_step.status(ctx)
    assert hints(out) == ["next with the runner: python -m live run --arm baseline --split test"]


def test_once_the_baseline_is_measured_on_both_the_rest_is_the_loops_and_no_runner_command_is_pointed_at(tmp_path):
    runner, ctx, out, _, _ = setup(tmp_path)
    write(ctx, "baseline", "dev")
    write(ctx, "baseline", "test")
    compare_step.status(ctx)
    assert hints(out) == []
