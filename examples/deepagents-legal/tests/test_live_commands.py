"""The processes the runner starts, as argv and environment: what Harbor and the two engines are given, and what they are not.

Nothing here starts anything. The key travels one way only: in the environment of the Harbor process, under a private name,
LIVE_MODEL_API_KEY, which Harbor is told to read by name (`--api-key-name`) and puts into the agent's container as OPENAI_API_KEY,
once. It is never an argument of the runner's or of Harbor's, so it is in no shell history and in none of the config.json files
Harbor writes. It is not hidden from the host's process list, because Harbor itself starts `docker compose exec -e OPENAI_API_KEY=<key>`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from live import commands
from live.secret import Secret

KEY = "nvapi-" "TEST-not-a-real-key-0123456789abcdef"
UV = "/opt/bin/uv"
EVALSET = Path("/repo/skills/sai-eval-set/engine")
LOOP = Path("/repo/skills/sai-harness-loop/engine")


# --- the two engines, started the way the skills write them -----------------------------------------------------------------


def test_an_engine_command_is_uv_run_frozen_project_and_the_tool():
    assert commands.evalset(UV, EVALSET, "check", "/r/set") == [UV, "run", "--frozen", "--project", str(EVALSET), "sai-evalset", "check", "/r/set"]
    assert commands.loop(UV, LOOP, "status", "/r/loop") == [UV, "run", "--frozen", "--project", str(LOOP), "sai-loop", "status", "/r/loop"]
    assert commands.evalset_python(UV, EVALSET, "/s/fill.py", "/r/set", "/r/out") == [
        UV, "run", "--frozen", "--project", str(EVALSET), "python", "/s/fill.py", "/r/set", "/r/out",
    ]  # fmt: skip


def test_an_engine_environment_is_the_callers_without_the_active_virtualenv():
    """uv warns when VIRTUAL_ENV is another project's environment: the runner runs in the example's, the engines in their own."""
    env = commands.engine_env({"PATH": "/bin", "HOME": "/h", "VIRTUAL_ENV": "/x/.venv", "UV_CACHE_DIR": "/c"})
    assert env["PATH"] == "/bin" and env["UV_CACHE_DIR"] == "/c" and "VIRTUAL_ENV" not in env
    assert env["HARBOR_TELEMETRY"] == "0" and env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert "SAI_TODAY" not in env


def test_the_evalset_commands_get_the_examples_today_so_that_the_laws_of_2099_are_not_in_the_future():
    assert commands.engine_env({}, today=True)["SAI_TODAY"] == commands.TODAY == "2099-06-01"


# --- Harbor: the agent under study ------------------------------------------------------------------------------------------


def agent_argv(**overrides) -> list[str]:
    arguments = dict(
        tasks=Path("/r/tasks"), agent=Path("/r/loop/round-0/agent"), model="nvidia/nemotron-3.5-super-vl-120b-a12b",
        base_url="https://integrate.api.nvidia.com/v1", attempts=4, concurrency=2, jobs=Path("/r/jobs"), job_name="baseline-test",
    )  # fmt: skip
    arguments.update(overrides)
    return commands.harbor_agent("/bin/harbor", **arguments)


def test_the_agent_command_is_the_one_the_loop_documents_with_the_key_named_and_never_given():
    assert agent_argv() == [
        "/bin/harbor", "run", "-p", "/r/tasks", "-a", "langgraph",
        "--ak", "project_path=/r/loop/round-0/agent", "--ak", "skip_install=true",
        "-m", "openai/nvidia/nemotron-3.5-super-vl-120b-a12b", "--base-url", "https://integrate.api.nvidia.com/v1",
        "--api-key-name", "LIVE_MODEL_API_KEY",
        "-k", "4", "-n", "2", "-o", "/r/jobs", "--job-name", "baseline-test", "-y",
    ]  # fmt: skip


def test_the_agent_command_names_the_agent_and_never_leaves_it_to_harbors_default_which_is_the_oracle():
    argv = agent_argv()
    assert argv[argv.index("-a") + 1] == "langgraph"
    assert "oracle" not in argv


def test_the_attempts_and_the_concurrency_are_the_numbers_given():
    argv = agent_argv(attempts=1, concurrency=7)
    assert argv[argv.index("-k") + 1] == "1" and argv[argv.index("-n") + 1] == "7"


def test_no_argument_of_the_agent_command_holds_a_key_or_a_url_with_a_credential():
    """The key's name is an argument (LIVE_MODEL_API_KEY, which `--api-key-name` takes); its value never is."""
    for argument in agent_argv():
        assert KEY not in argument and "@" not in argument


# --- Harbor: the controls ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("arm", ["oracle", "nop"])
def test_a_control_command_names_its_agent_runs_one_attempt_and_needs_no_model(arm):
    argv = commands.harbor_control("/bin/harbor", tasks=Path("/r/tasks"), arm=arm, concurrency=4, jobs=Path("/r/jobs"), job_name=f"control-{arm}-dev")
    assert argv == ["/bin/harbor", "run", "-p", "/r/tasks", "-a", arm, "-k", "1", "-n", "4", "-o", "/r/jobs", "--job-name", f"control-{arm}-dev", "-y"]
    assert "-m" not in argv and "--base-url" not in argv and "--api-key-name" not in argv


def test_a_stopped_job_is_continued_by_harbors_own_resume_which_needs_no_model_arguments():
    assert commands.harbor_resume("/bin/harbor", Path("/r/jobs/baseline-test")) == ["/bin/harbor", "job", "resume", "-p", "/r/jobs/baseline-test"]


# --- Harbor's environment: what it needs, the key, and nothing else of the caller's -----------------------------------------


CALLERS = {
    "PATH": "/bin:/usr/bin", "HOME": "/h", "USER": "u", "LANG": "en_US.UTF-8", "TMPDIR": "/t", "DOCKER_HOST": "unix:///d.sock",
    "OPENAI_API_KEY": "sk-callers-own-openai", "ANTHROPIC_API_KEY": "sk-ant-callers-own", "LANGSMITH_API_KEY": "ls-callers-own",
    "NVIDIA_API_KEY": "nvapi-" "callers-own-from-the-shell", "AWS_SECRET_ACCESS_KEY": "aws-callers-own", "GITHUB_TOKEN": "gh-callers-own",
}  # fmt: skip


def test_harbor_gets_what_it_and_docker_need_the_key_and_telemetry_off_and_nothing_else():
    env = commands.harbor_env(CALLERS, Secret(KEY))
    assert env == {
        "PATH": "/bin:/usr/bin", "HOME": "/h", "USER": "u", "LANG": "en_US.UTF-8", "TMPDIR": "/t", "DOCKER_HOST": "unix:///d.sock",
        "HARBOR_TELEMETRY": "0", "LIVE_MODEL_API_KEY": KEY,
    }  # fmt: skip


def test_harbor_forwards_provider_keys_it_finds_into_the_agents_container_so_none_of_the_callers_reaches_it():
    """Harbor's langgraph agent forwards OPENAI_API_KEY, ANTHROPIC_API_KEY, LANGSMITH_API_KEY and more by name from its own
    environment into the container, where a candidate's middleware.py runs: only the key of this run may be there."""
    env = commands.harbor_env(CALLERS, Secret(KEY))
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LANGSMITH_API_KEY", "AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN"):
        assert name not in env, name
    assert env["LIVE_MODEL_API_KEY"] == KEY, "the file's key, not the one in the shell"
    assert "NVIDIA_API_KEY" not in env, "the shell's own key of that name is not passed on, and the file's is not given that name"


def test_a_control_gets_no_key_at_all_even_when_the_shell_has_one():
    env = commands.harbor_env(CALLERS, None)
    assert "NVIDIA_API_KEY" not in env and "LIVE_MODEL_API_KEY" not in env and env["HARBOR_TELEMETRY"] == "0"


# The names Harbor 0.27.0's langgraph agent forwards from its own environment into the agent's container
# (agents/installed/langgraph.py, _FORWARDED_ENV_VARS): a key held under one of them is in the container once through the name
# Harbor projects it to (OPENAI_API_KEY) and once more through the forward.
HARBOR_FORWARDS = (
    "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY", "FIREWORKS_API_KEY", "OPENROUTER_API_KEY", "BASETEN_API_KEY", "GROQ_API_KEY",
    "XAI_API_KEY", "NVIDIA_API_KEY", "OLLAMA_API_KEY", "OLLAMA_HOST", "LANGSMITH_API_KEY", "LANGSMITH_TRACING", "LANGSMITH_TRACING_V2",
    "LANGSMITH_PROJECT", "LANGSMITH_WORKSPACE_ID", "LANGSMITH_PROFILE", "LANGSMITH_ENDPOINT", "LANGSMITH_DATASET",
    "HARBOR_LANGSMITH_PARENT", "HARBOR_LANGSMITH_BAGGAGE",
)  # fmt: skip


def test_the_key_goes_to_harbor_under_a_name_it_does_not_forward_so_that_the_container_holds_one_copy():
    assert commands.HARBOR_KEY_NAME == "LIVE_MODEL_API_KEY"
    assert commands.HARBOR_KEY_NAME not in HARBOR_FORWARDS and "NVIDIA_API_KEY" in HARBOR_FORWARDS, "why the settings' own name is not used"
    env = commands.harbor_env(CALLERS, Secret(KEY))
    assert [name for name, value in env.items() if value == KEY] == [commands.HARBOR_KEY_NAME], "one variable holds the key"
    assert not set(env) & set(HARBOR_FORWARDS), "nothing Harbor forwards by name is in its environment"


def test_a_custom_agent_is_imported_from_a_folder_put_on_pythonpath_for_harbor_alone():
    env = commands.harbor_env(CALLERS, None, pythonpath=Path("/r/release/controls"))
    assert env["PYTHONPATH"] == "/r/release/controls" and "PYTHONPATH" not in commands.harbor_env({**CALLERS, "PYTHONPATH": "/x"}, None)


def test_harbors_environment_is_built_from_what_exists():
    assert commands.harbor_env({"PATH": "/bin"}, None) == {"PATH": "/bin", "HARBOR_TELEMETRY": "0"}


# --- the sai-evalset export of one split ------------------------------------------------------------------------------------


def export_args(split: str, host: str = "integrate.api.nvidia.com") -> list[str]:
    return commands.export_args(
        split, eval_set=Path("/r/eval-set"), environment=Path("/repo/examples/deepagents-legal/environment"),
        mcp=Path("/repo/examples/deepagents-legal/mcp.toml"), host=host, name="live",
    )  # fmt: skip


@pytest.mark.parametrize("split", ["dev", "test"])
def test_a_dev_or_test_export_holds_the_world_the_mcp_server_and_the_endpoints_host_and_nothing_else(split):
    assert export_args(split) == [
        "export", "/r/eval-set", "--format", "harbor", "--split", split,
        "--environment", "/repo/examples/deepagents-legal/environment", "--mcp", "/repo/examples/deepagents-legal/mcp.toml",
        "--agent-network", "allowlist", "--allowed-host", "integrate.api.nvidia.com", "--name", "live",
    ]  # fmt: skip


def test_only_the_holdouts_export_says_the_holdout_may_leave_its_custody():
    argv = export_args("holdout")
    assert argv[:6] == ["export", "/r/eval-set", "--format", "harbor", "--split", "holdout"] and "--holdout" in argv
    assert "--holdout" not in export_args("dev") and "--holdout" not in export_args("test")


def test_the_allowed_host_is_the_endpoints_host_not_a_url():
    argv = export_args("dev", host="host.docker.internal")
    assert argv[argv.index("--allowed-host") + 1] == "host.docker.internal"


# --- sai-loop init ----------------------------------------------------------------------------------------------------------


def test_init_freezes_the_three_suites_the_three_task_folders_the_baseline_agent_and_the_ethos():
    argv = commands.init_args(
        Path("/r/loop"), suites={"dev": Path("/s/dev.json"), "test": Path("/s/test.json"), "holdout": Path("/s/hold.json")},
        tasks={"dev": Path("/t/dev"), "test": Path("/t/test"), "holdout": Path("/t/hold")},
        agent=Path("/repo/examples/deepagents-legal/agent"), ethos=Path("/repo/examples/deepagents-legal/ETHOS.md"),
    )  # fmt: skip
    assert argv == [
        "init", "/r/loop", "--suite", "/s/dev.json", "--suite", "/s/test.json", "--suite", "/s/hold.json",
        "--tasks", "dev=/t/dev", "--tasks", "test=/t/test", "--tasks", "holdout=/t/hold",
        "--agent", "/repo/examples/deepagents-legal/agent", "--ethos", "/repo/examples/deepagents-legal/ETHOS.md",
        "--controls-floor", "0.15",
    ]  # fmt: skip


# --- the controls' floor, which this example seals at init ---------------------------------------------------------------------------


def test_this_example_seals_a_controls_floor_of_15_percent_where_the_engines_default_is_10():
    """Two of the 18 test cases are weak in a known way (Echo passes 2 of 18, CiteAll 2 of 18: 11 % each), and the engine's default
    floor, 10 %, would call the suite gameable on them. A floor of 15 % tolerates two such cases and not a third (3 of 18 is 17 %)."""
    assert commands.CONTROLS_FLOOR == 0.15
    assert 2 / 18 < commands.CONTROLS_FLOOR < 3 / 18, "two weak cases of the 18 are under it, a third is over it"
    argv = commands.init_args(Path("/r/loop"), suites={}, tasks={}, agent=Path("/a"), ethos=Path("/e"))
    assert argv[-2:] == ["--controls-floor", "0.15"]


def test_the_floor_is_explained_where_it_is_set_as_a_rule_fixed_before_any_measurement_and_no_waiver():
    source = Path(commands.__file__).read_text(encoding="utf-8")
    above = source[: source.index("CONTROLS_FLOOR =")].rsplit("\n\n", 1)[-1]  # the block of comments right above the constant
    for fragment in ("two questions name their article", "Echo", "CiteAll", "11 %", "before any measurement", "not a waiver", "experts"):
        assert fragment in above, fragment
