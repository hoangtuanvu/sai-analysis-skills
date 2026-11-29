"""`prepare`: the walkthrough's commands, the three Harbor exports and sai-loop init, into a run folder outside the repository.

The commands are examples/legal-agent/walkthrough.md's, held to it by a test: when the walkthrough gains a step or changes one,
this fails until prepare says the same. The sequence is read here from a fake runner; one test runs it for real, on the two
engines (no Docker, no model, about fifteen seconds).
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

import legal_agent_data as data
from live import prepare as prepare_step
from live.context import make_context
from live.errors import Refusal
from live.layout import MARKER, SPLITS, RunLayout
from live.proc import Result
from live.rules import read_rules
from live_support import EVAL_SET_TASKS, KEY, FakeRunner, context_for, engines_say, settings_for

WALKTHROUGH = data.LEGAL_AGENT / "walkthrough.md"
REPO = data.EXAMPLE.parents[1]


# --- the walkthrough, and prepare's copy of it ---------------------------------------------------------------------------------


def placeholders(word: str) -> str:
    """The walkthrough's folders as the placeholders prepare's own commands use (the longest name first: one is a prefix)."""
    for folder, placeholder in (("eval-sets/example-adjudicated", "<adjudicated>"), ("eval-sets/example-returned", "<returned>"),
                                ("eval-sets/example", "<set>")):
        if word.startswith(folder):
            return placeholder + word[len(folder):]
    return word


def walkthrough_commands() -> list[tuple[str, ...]]:
    """The commands of walkthrough.md up to `card`, each as (tool, arguments...) with the run's folders as placeholders."""
    commands: list[tuple[str, ...]] = []
    for block in re.findall(r"```bash\n(.*?)```", WALKTHROUGH.read_text(encoding="utf-8"), re.DOTALL):
        for line in block.splitlines():
            if not line.strip():
                continue
            words = shlex.split(line)
            while words and re.fullmatch(r"[A-Z_]+=\S*", words[0]):
                words.pop(0)  # SAI_TODAY=2099-06-01
            if words[0] == "uv":
                assert words[1:5] == ["run", "--frozen", "--project", "skills/sai-eval-set/engine"], line
                words = words[5:]
            words = [placeholders(word) for word in words]
            commands.append(tuple(words))
    stop = next(i for i, c in enumerate(commands) if c[:2] == ("sai-evalset", "export"))
    assert commands[stop - 1][:2] == ("sai-evalset", "card"), "the walkthrough ends its gate with card, then exports"
    return commands[:stop]


def test_prepare_runs_the_commands_of_the_walkthrough_in_its_order():
    assert prepare_step.WALKTHROUGH == tuple(walkthrough_commands())


def test_the_walkthrough_fixes_the_engines_today_at_the_one_prepare_uses():
    assert re.search(r"SAI_TODAY=(\S+)", WALKTHROUGH.read_text(encoding="utf-8")).group(1) == prepare_step.commands.TODAY


# --- the sequence, read from a fake runner ----------------------------------------------------------------------------------------


def prepared(tmp_path: Path, **settings) -> tuple[FakeRunner, list[str], list[str], RunLayout]:
    runner = FakeRunner()
    ctx, out, err = context_for(tmp_path, runner, settings=settings_for(tmp_path, **settings))
    engines_say(runner, ctx.layout)
    assert prepare_step.prepare(ctx) == 0
    return runner, out, err, ctx.layout


def engine_calls(runner: FakeRunner) -> list[list[str]]:
    """Each engine call as its tool and arguments, after the `uv run --frozen --project <engine>` that starts it."""
    return [call.argv[5:] for call in runner.calls if call.argv[:2] == ["/fake/bin/uv", "run"]]


def test_prepare_starts_with_the_walkthroughs_commands_and_then_exports_each_split_and_freezes_the_run(tmp_path):
    runner, _, _, layout = prepared(tmp_path)

    def shape(words) -> tuple[str, str]:
        return (words[0], Path(words[1]).name if words[0] == "python" else words[1])

    tools = [shape(c) for c in engine_calls(runner)]
    walk = [shape(c) for c in prepare_step.WALKTHROUGH if c[0] != "cp"]
    assert tools == [*walk, ("sai-evalset", "export"), ("sai-evalset", "export"), ("sai-evalset", "export"), ("sai-loop", "init")]
    assert layout.eval_set.is_dir()


def test_the_cp_steps_of_the_walkthrough_copy_the_plan_and_the_cases_into_the_set(tmp_path):
    _, _, _, layout = prepared(tmp_path)
    assert (layout.eval_set / "plan.yaml").read_bytes() == (data.LEGAL_AGENT / "plan.yaml").read_bytes()
    assert sorted(p.name for p in (layout.eval_set / "cases").glob("*.yaml")) == sorted(p.name for p in (data.LEGAL_AGENT / "cases").glob("*.yaml"))


def test_every_engine_call_names_the_run_folders_and_none_the_walkthroughs_own(tmp_path):
    runner, _, _, layout = prepared(tmp_path)
    words = " ".join(" ".join(c) for c in engine_calls(runner))
    assert "eval-sets/" not in words and "<set>" not in words and "<returned>" not in words
    assert str(layout.eval_set) in words and str(layout.returned) in words and str(layout.adjudicated) in words


def test_the_globs_of_the_walkthrough_become_the_files_they_name_in_the_order_a_shell_gives(tmp_path):
    runner, _, _, layout = prepared(tmp_path)
    [mine] = [c for c in engine_calls(runner) if c[:2] == ["sai-evalset", "mine"]]
    singles = [a for a in mine if "one-per-file" in a]
    assert singles == sorted(str(p) for p in (data.LEGAL_AGENT / "traces" / "one-per-file").glob("*.json")) and singles
    merges = [c for c in engine_calls(runner) if c[:2] == ["sai-evalset", "merge"]]
    assert len(merges) == 2 and all(not any("*" in a for a in c) for c in merges)


def test_the_export_runs_with_a_umask_of_022_because_the_containers_read_the_tasks_and_every_other_engine_command_with_077(tmp_path):
    """The export writes the tasks: Harbor copies them into the containers with their modes (solve.sh, the verifier, the world the image
    is built from), and the agent runs there as an ordinary user. Under 077 the oracle died on `exit 126` for every task, which an
    end-to-end run found. Everything else the engines write is for the user alone."""
    runner, *_ = prepared(tmp_path)
    exports = [call for call in runner.calls if call.has("sai-evalset", "export")]
    assert len(exports) == 3 and {call.umask for call in exports} == {0o022}
    assert {call.umask for call in runner.calls if call not in exports} == {0o077}


def test_the_sai_evalset_commands_run_on_the_examples_date_from_the_repository_root(tmp_path):
    runner, *_ = prepared(tmp_path)
    for call in runner.where("sai-evalset"):
        assert call.env["SAI_TODAY"] == "2099-06-01" and call.cwd == REPO
        assert call.env["HARBOR_TELEMETRY"] == "0" and "VIRTUAL_ENV" not in call.env


@pytest.mark.parametrize("base_url,host", [("https://integrate.api.nvidia.com/v1", "integrate.api.nvidia.com"),
                                           ("http://host.docker.internal:8123/v1", "host.docker.internal")])
def test_each_split_is_exported_once_with_the_world_the_server_and_the_endpoints_host_on_the_allowlist(tmp_path, base_url, host):
    runner, *_ = prepared(tmp_path, base_url=base_url)
    exports = [c for c in engine_calls(runner) if c[:2] == ["sai-evalset", "export"]]
    assert [c[c.index("--split") + 1] for c in exports] == list(SPLITS)
    for export in exports:
        assert export[export.index("--allowed-host") + 1] == host and export[export.index("--agent-network") + 1] == "allowlist"
        assert export[export.index("--environment") + 1] == str(REPO / "examples/deepagents-legal/environment")
        assert export[export.index("--mcp") + 1] == str(REPO / "examples/deepagents-legal/mcp.toml")
        assert ("--holdout" in export) == (export[export.index("--split") + 1] == "holdout")


def test_init_freezes_what_the_exports_wrote_and_the_example_s_own_agent_and_ethos(tmp_path):
    runner, _, _, layout = prepared(tmp_path)
    [init] = [c for c in engine_calls(runner) if c[:2] == ["sai-loop", "init"]]
    release = layout.eval_set / "release"
    assert init[2] == str(layout.loop)
    assert [init[i + 1] for i, a in enumerate(init) if a == "--suite"] == [str(release / f"v{n}" / "harbor" / "live" / "suite.json") for n in (1, 2, 3)]
    assert [init[i + 1] for i, a in enumerate(init) if a == "--tasks"] == [f"{s}={release / f'v{n}' / 'harbor' / 'live' / 'tasks'}" for n, s in enumerate(SPLITS, 1)]
    assert init[init.index("--agent") + 1] == str(REPO / "examples/deepagents-legal/agent")
    assert init[init.index("--ethos") + 1] == str(REPO / "examples/deepagents-legal/ETHOS.md")


def test_init_is_given_the_controls_floor_this_example_seals_and_prepare_says_so(tmp_path):
    runner, out, _, _ = prepared(tmp_path)
    [init] = [c for c in engine_calls(runner) if c[:2] == ["sai-loop", "init"]]
    assert init[init.index("--controls-floor") + 1] == "0.15"
    text = "\n".join(out)
    assert "controls floor 0.15" in text and "default is 0.10" in text, "a floor that is not the engine's default is said, not left to be found"


def test_prepare_does_not_need_harbor_docker_or_the_key(tmp_path):
    runner = FakeRunner()
    ctx, out, err = context_for(tmp_path, runner, settings=settings_for(tmp_path, key=None), harbor=None)
    engines_say(runner, ctx.layout)
    assert prepare_step.prepare(ctx) == 0
    assert not [c for c in runner.calls if "docker" in c.argv[0] or "harbor" in c.argv[0]]


def test_a_missing_key_is_said_at_the_end_of_prepare_as_what_run_will_need(tmp_path):
    runner = FakeRunner()
    ctx, out, err = context_for(tmp_path, runner, settings=settings_for(tmp_path, key=None))
    engines_say(runner, ctx.layout)
    prepare_step.prepare(ctx)
    text = "\n".join(out + err)
    assert "NVIDIA_API_KEY" in text and str(tmp_path / "live.env") in text


def test_prepare_says_what_to_run_next_and_where_the_run_is(tmp_path):
    _, out, _, layout = prepared(tmp_path)
    text = "\n".join(out)
    assert "python -m live controls" in text and "python -m live run --arm baseline --split dev" in text and str(layout.root) in text


def test_the_run_folder_and_its_log_are_private_to_the_user(tmp_path):
    """The run holds Harbor's transcripts, which are as private as the questions: nobody else on the machine reads them."""
    _, _, _, layout = prepared(tmp_path)
    assert stat.S_IMODE(layout.root.stat().st_mode) == 0o700 and stat.S_IMODE(layout.prepare_log.stat().st_mode) == 0o600


def test_a_run_folder_that_was_there_empty_and_open_is_made_private_too(tmp_path):
    runner = FakeRunner()
    ctx, *_ = context_for(tmp_path, runner)
    ctx.layout.root.mkdir(mode=0o755)
    ctx.layout.root.chmod(0o755)
    engines_say(runner, ctx.layout)
    assert prepare_step.prepare(ctx) == 0
    assert stat.S_IMODE(ctx.layout.root.stat().st_mode) == 0o700


def test_prepare_logs_every_command_and_never_the_key(tmp_path):
    runner, _, _, layout = prepared(tmp_path)
    log = layout.prepare_log.read_text(encoding="utf-8")
    assert "sai-evalset init" in log and "sai-evalset export" in log and "sai-loop init" in log
    assert KEY not in log
    for call in runner.calls:
        assert KEY not in call.line and KEY not in "".join(call.env.values()), "no engine gets the key"


def test_a_step_that_fails_stops_prepare_and_names_it_its_output_and_how_to_start_again(tmp_path):
    runner = FakeRunner()
    ctx, out, err = context_for(tmp_path, runner)
    engines_say(runner, ctx.layout)
    runner.on("sai-evalset", "build", result=Result(1, "", "error: 3 problems in cases/qa.yaml\n"))
    with pytest.raises(Refusal) as refused:
        prepare_step.prepare(ctx)
    message = str(refused.value)
    assert "sai-evalset build" in message and "3 problems in cases/qa.yaml" in message
    assert str(ctx.layout.prepare_log) in message and "delete" in message and str(ctx.layout.root) in message
    assert not runner.where("sai-evalset", "split"), "nothing runs after a step that failed"


def test_a_run_folder_that_is_not_new_is_refused_before_any_command(tmp_path):
    runner = FakeRunner()
    ctx, *_ = context_for(tmp_path, runner)
    ctx.layout.root.mkdir()
    (ctx.layout.root / "old.txt").write_text("x")
    with pytest.raises(Refusal, match="RUN_DIR"):
        prepare_step.prepare(ctx)
    assert runner.calls == []


def test_prepare_marks_the_folder_as_its_own_before_its_first_command(tmp_path):
    runner = FakeRunner()
    ctx, *_ = context_for(tmp_path, runner)
    seen = []
    runner.on_call(lambda call: not seen, lambda call: (seen.append((ctx.layout.root / MARKER).is_file()), Result(0, "made\n", ""))[1])
    engines_say(runner, ctx.layout)
    runner.on("sai-evalset", "init", result=lambda call: ((ctx.layout.eval_set / "cases").mkdir(parents=True), Result(0, "", ""))[1])
    prepare_step.prepare(ctx)
    assert seen == [True], "the first command ran in a folder already marked as the runner's"
    assert (ctx.layout.root / MARKER).read_text(encoding="utf-8").startswith("made by")


def test_a_run_folder_git_would_track_is_refused_before_any_command(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=work, check=True)
    runner = FakeRunner()
    ctx, *_ = context_for(tmp_path, runner, settings=settings_for(tmp_path, run_dir=work / "run"))
    with pytest.raises(Refusal, match="git"):
        prepare_step.prepare(ctx)
    assert runner.calls == [] and not (work / "run").exists()


def test_an_export_that_does_not_say_where_it_wrote_is_refused_not_guessed_at(tmp_path):
    runner = FakeRunner()
    ctx, *_ = context_for(tmp_path, runner)
    engines_say(runner, ctx.layout)
    runner.on("sai-evalset", "export", result=Result(0, "wrote something somewhere\n", ""))
    with pytest.raises(Refusal, match="export"):
        prepare_step.prepare(ctx)


# --- the whole of it, on the real engines -------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_run(tmp_path_factory):
    """One prepared run on the two real engines (about fifteen seconds), shared by the tests of this section."""
    if shutil.which("uv") is None:
        pytest.skip("the engines are started with uv")
    where = tmp_path_factory.mktemp("real-run")
    settings = settings_for(where, run_dir=where / "run", base_url="https://models.example.test/v1")
    out: list[str] = []
    ctx = make_context(settings, out=out.append, err=out.append)
    assert prepare_step.prepare(ctx) == 0, "\n".join(out)
    return ctx


def test_prepare_on_the_real_engines_leaves_a_frozen_run_with_tasks_that_allow_only_the_endpoints_host(real_run):
    ctx = real_run
    layout = ctx.layout
    checked = subprocess.run(
        ["uv", "run", "--frozen", "--project", str(REPO / "skills/sai-harness-loop/engine"), "sai-loop", "verify-frozen", str(layout.loop)],
        capture_output=True, text=True, cwd=REPO,
    )  # fmt: skip
    assert checked.returncode == 0 and "verify-frozen: ok" in checked.stdout, checked.stdout + checked.stderr

    import json
    import tomllib

    rules = json.loads(layout.rules_json.read_text(encoding="utf-8"))
    assert set(rules["tasks"]) == set(SPLITS) and rules["attempts"] == {"dev": 1, "test": 4, "holdout": 3}
    assert rules["controls_floor"] == 0.15, "the floor prepare gave `init` is sealed with the rules (the engine's default is 0.10)"
    assert {split: entry["tasks"] for split, entry in rules["tasks"].items()} == EVAL_SET_TASKS, "the README's cost paragraph quotes these"
    for split in SPLITS:
        folder = Path(rules["tasks"][split]["path"])
        tasks = sorted(p for p in folder.iterdir() if p.is_dir())
        assert tasks and len(tasks) == rules["tasks"][split]["tasks"], split
        agent = tomllib.loads((tasks[0] / "task.toml").read_text(encoding="utf-8"))["agent"]
        assert agent["network_mode"] == "allowlist" and agent["allowed_hosts"] == ["models.example.test"]
    assert (layout.loop / "round-0" / "agent" / "langgraph.json").is_file()
    assert (layout.eval_set / "card.md").is_file() and layout.prepare_log.is_file()

    # What the containers read must be readable by an ordinary user: the tasks (solve.sh, the verifier, the image's build context)
    # and the agent's project. The run is private by its folders, not by these files' modes.
    for folder in [*(Path(rules["tasks"][split]["path"]) for split in SPLITS), layout.loop / "round-0" / "agent"]:
        for where, names, files in os.walk(folder):
            for name in names:
                assert stat.S_IMODE((Path(where) / name).stat().st_mode) & 0o005 == 0o005, f"{Path(where) / name} cannot be entered by others"
            for name in files:
                assert stat.S_IMODE((Path(where) / name).stat().st_mode) & 0o004, f"{Path(where) / name} cannot be read by others"
    assert stat.S_IMODE(layout.root.stat().st_mode) == 0o700 and stat.S_IMODE(layout.eval_set.stat().st_mode) in (0o700, 0o755), "the run folder is the control"
    assert KEY not in layout.prepare_log.read_text(encoding="utf-8")


def exports_controls(ctx) -> Path:
    """The controls/ folder the Harbor export wrote beside the test tasks: Harbor must never be pointed at it."""
    return read_rules(ctx.layout)["test"].path.parent / "controls"


def test_the_real_engine_checks_the_exports_controls_and_copies_exactly_what_it_checked(real_run):
    ctx = real_run
    shipped = exports_controls(ctx)
    with ctx.verified_controls() as folder:
        assert sorted(p.name for p in folder.iterdir()) == ["pool.json", "sai_controls.py"]
        assert folder != shipped and folder.is_relative_to(ctx.layout.root)
        assert stat.S_IMODE(folder.stat().st_mode) == 0o700 and stat.S_IMODE(folder.parent.stat().st_mode) == 0o700
        for name in ("pool.json", "sai_controls.py"):
            assert (folder / name).read_bytes() == (shipped / name).read_bytes()
            assert stat.S_IMODE((folder / name).stat().st_mode) == 0o400
    assert not folder.exists() and not folder.parent.exists(), "nothing of the copy outlives the step"


def test_a_control_changed_after_the_freeze_is_refused_by_the_real_engine_before_anything_is_copied(real_run):
    ctx = real_run
    pool = exports_controls(ctx) / "pool.json"
    original = pool.read_bytes()
    pool.write_bytes(original + b"\n")  # still JSON, no longer the bytes the frozen suite names
    try:
        with pytest.raises(Refusal) as refused:
            with ctx.verified_controls():
                raise AssertionError("a changed control must not be handed to Harbor")
    finally:
        pool.write_bytes(original)
    assert "pool.json" in str(refused.value) and "controls-env" in str(refused.value)
    assert not list(ctx.layout.root.glob("controls-env*"))
