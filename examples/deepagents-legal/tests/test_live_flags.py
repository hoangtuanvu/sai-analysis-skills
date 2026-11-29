"""Every engine command the runner starts, or shows for a person to run, is one the real engine parses.

The engines (`sai-loop`, `sai-evalset`) take a long option whole: no abbreviation of one survives, since an ask rule reads the flag in
the command's text and `--with` would otherwise be `--without-controls`. The runner's tests answer for the engines with a fake, which
would let `--summ` or a flag the engine never had pass for years, so this holds each argument list the runner builds, in every
step, to the engine's own parser, run in the engine's own environment (`parse_args` of its `_parser()`: nothing is executed).
"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

from live import candidates, measure
from live import compare as compare_step
from live import controls as controls_step
from live import prepare as prepare_step
from live.proc import Result
from live_support import (HARBOR, UV, FakeRunner, argument, context_for, controls_env_makes, engines_say, fake_prepared_run, summarizer,
                          summary_text)

pytestmark = pytest.mark.skipif(shutil.which("uv") is None, reason="the engines are started with uv")

TASKS = {"dev": ("qa-a", "qa-b"), "test": ("qa-c", "qa-d", "qa-e"), "holdout": ("qa-f",)}
# What reads an engine's argument list: its package, and the module that makes its parser.
ENGINES = {"sai-loop": "sai_loop", "sai-evalset": "sai_evalset"}
PARSE = """
import contextlib, io, json, sys
from {package}.cli import _parser

verdicts = []
for argv in json.load(sys.stdin):
    said = io.StringIO()
    try:
        with contextlib.redirect_stderr(said), contextlib.redirect_stdout(io.StringIO()):
            _parser().parse_args(argv)
        verdicts.append(None)
    except SystemExit as stop:
        verdicts.append((said.getvalue().strip().splitlines() or [f"exit {{stop.code}}"])[-1])
print(json.dumps(verdicts))
"""


def started(runner: FakeRunner) -> dict[str, list[list[str]]]:
    """The arguments of each engine command the runner started, by tool: what comes after `uv run --frozen --project <engine>`."""
    found: dict[str, list[list[str]]] = {tool: [] for tool in ENGINES}
    for call in runner.calls:
        if call.argv[:2] == [UV, "run"] and call.argv[5] in ENGINES:
            found[call.argv[5]].append(call.argv[6:])
    return found


def shown(lines: list[str]) -> dict[str, list[list[str]]]:
    """The engine commands the runner printed for a person to run, from the lines it said."""
    found: dict[str, list[list[str]]] = {tool: [] for tool in ENGINES}
    for line in lines:
        for tool in ENGINES:
            if line.strip().startswith(f"{UV} run") and f" {tool} " in line:
                words = shlex.split(line)
                found[tool].append(words[words.index(tool) + 1 :])
    return found


def refused_by(real_engine: Path, tool: str, commands: list[list[str]]) -> list[tuple[list[str], str]]:
    """The commands the engine's own parser does not take, each with what it said."""
    if not commands:
        return []
    done = subprocess.run(
        [shutil.which("uv") or "uv", "run", "--frozen", "--project", str(real_engine), "python", "-c", PARSE.format(package=ENGINES[tool])],
        input=json.dumps(commands), capture_output=True, text=True, timeout=300, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-1500:]
    return [(argv, said) for argv, said in zip(commands, json.loads(done.stdout.splitlines()[-1])) if said is not None]


def assert_engines_take(ctx, found: dict[str, list[list[str]]]) -> None:
    engines = {"sai-loop": ctx.repo.loop_engine, "sai-evalset": ctx.repo.evalset_engine}
    problems = {tool: refused_by(engines[tool], tool, commands) for tool, commands in found.items()}
    assert {tool: items for tool, items in problems.items() if items} == {}, "an engine refused arguments the runner gives it"


def merge(*parts: dict[str, list[list[str]]]) -> dict[str, list[list[str]]]:
    return {tool: [argv for part in parts for argv in part[tool]] for tool in ENGINES}


# --- the parser check itself has teeth ---------------------------------------------------------------------------------------------


def test_an_abbreviated_flag_a_flag_the_engine_never_had_and_a_missing_one_are_each_refused(tmp_path):
    ctx, _, _ = context_for(tmp_path, FakeRunner())
    bad = [["summarize", "/j", "--run", "/r", "--spl", "test", "--arm", "a", "--out", "/o"],
           ["summarize", "/j", "--run", "/r", "--split", "test", "--arm", "a", "--out", "/o", "--nope"],
           ["summarize", "/j", "--run", "/r", "--split", "test", "--arm", "a"]]
    good = [["summarize", "/j", "--run", "/r", "--split", "test", "--arm", "a", "--out", "/o"]]
    assert [argv for argv, _ in refused_by(ctx.repo.loop_engine, "sai-loop", [*bad, *good])] == bad


# --- the steps, run on a fake that records what each would start ----------------------------------------------------------------------


def test_every_sai_evalset_and_sai_loop_command_prepare_starts_is_one_the_engines_parse(tmp_path):
    runner = FakeRunner()
    ctx, _, _ = context_for(tmp_path, runner)
    engines_say(runner, ctx.layout)
    assert prepare_step.prepare(ctx) == 0
    found = started(runner)
    assert len(found["sai-evalset"]) > 15 and len(found["sai-loop"]) == 1, "the whole walkthrough, the three exports and the init"
    assert_engines_take(ctx, found)


def test_every_sai_loop_command_the_other_steps_start_or_show_is_one_the_engine_parses(tmp_path):
    runner = FakeRunner()
    ctx, out, err = context_for(tmp_path, runner)
    fake_prepared_run(ctx.layout, tasks=TASKS)
    ctx.layout.jobs.mkdir()
    ctx.layout.summaries.mkdir()
    runner.on("docker", "info", result=Result(0, "29.7.2\n", ""))
    runner.on("sai-loop", "verify-frozen", result=Result(0, "verify-frozen: ok\n", ""))
    runner.on("sai-loop", "summarize", result=summarizer(tasks=TASKS))
    runner.on("sai-loop", "controls-env", result=controls_env_makes)
    runner.on(HARBOR, "run", result=lambda call: (ctx.layout.jobs / argument(call, "--job-name")).mkdir() or Result(0))

    assert controls_step.controls(ctx) == 0  # without --by: the command is shown for the person
    assert controls_step.controls(ctx, by="agent owner") == 0  # with it: the command is run
    assert measure.run(ctx, arm="baseline", split="dev", agent=None) == 0
    candidate = ctx.layout.loop / "round-0" / "candidates" / "tighter" / "agent"
    candidate.mkdir(parents=True)
    for arm in ("baseline", "tighter"):
        (ctx.layout.summaries / f"{arm}-test.json").write_text(summary_text(arm, "test", {"qa-c": 1.0, "qa-d": 0.0, "qa-e": 1.0}), encoding="utf-8")
    assert compare_step.compare(ctx, candidate=candidate, baseline="baseline") == 0
    assert compare_step.status(ctx) == 0

    ran = started(runner)
    said = shown([*out, *err])
    scan = shlex.split(candidates._scan_command(ctx, 0, "tighter"))  # the command a refusal gives for a person to take
    commands = merge(ran, said, {"sai-loop": [scan[scan.index("sai-loop") + 1 :]], "sai-evalset": []})
    names = {argv[0] for argv in commands["sai-loop"]}
    assert {"verify-frozen", "summarize", "controls-env", "controls", "compare", "status", "scan-diff"} <= names, names
    assert len(said["sai-loop"]) == 1 and said["sai-loop"][0][0] == "controls", "the shown command is the one that records the five"
    assert_engines_take(ctx, commands)
