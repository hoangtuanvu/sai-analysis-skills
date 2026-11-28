"""The example's README and ETHOS held to what the example does: a doc that says one thing while the code does another fails."""

from __future__ import annotations

import re
import subprocess

import pytest
import yaml

import legal_agent_data as data

README = data.EXAMPLE / "README.md"
ETHOS = data.EXAMPLE / "ETHOS.md"
HARNESS = data.EXAMPLE / "environment" / "harness" / "legal_harness"
WORLD = data.EXAMPLE / "environment" / "world" / "legal_world"


def readme() -> str:
    return README.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "command",
    [
        "sai-evalset export <set> --format harbor --environment examples/deepagents-legal/environment "
        "--mcp examples/deepagents-legal/mcp.toml",
        "HARBOR_TELEMETRY=0 harbor run -p <tasks> -a langgraph --ak project_path=<agent dir> --ak skip_install=true "
        "-m openai/<model> --base-url <OpenAI-compatible endpoint>",
        "sai-trace compass-input",
        "sai-loop init",
        "sai-loop card",
        "sai-loop scan-diff",
        "sai-loop compare",
        "sai-loop accept",
        "sai-loop holdout",
    ],
)
def test_the_readme_gives_each_loop_command_as_its_tool_names_it(command):
    assert command in " ".join(readme().split()), command


def test_the_readme_says_live_runs_need_an_endpoint_and_a_key_and_that_no_results_are_checked_in():
    text = " ".join(readme().split()).lower()
    assert "live runs need a model endpoint and a key" in text
    assert "results are not checked in" in text
    assert "offline" in text


def test_every_file_the_readme_links_to_exists():
    links = re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", readme())
    assert links, "the README links to the parts of the example"
    for link in links:
        if "://" in link:
            continue
        assert (data.EXAMPLE / link).resolve().exists(), link


def test_the_readme_names_every_part_of_the_example():
    text = readme()
    for part in ("agent/", "environment/Dockerfile", "environment/world/", "environment/harness/", "mcp.toml", "ETHOS.md", "tests/"):
        assert part in text, part
        assert (data.EXAMPLE / part.rstrip("/")).exists(), part


def test_every_environment_variable_the_readme_names_is_read_by_the_code():
    text = readme()
    code = "".join(p.read_text(encoding="utf-8") for p in [*HARNESS.glob("*.py"), *WORLD.glob("*.py")])
    for name in ("LEGAL_RELAY_CONTENT", "LEGAL_RELAY", "SAI_ARTIFACTS_DIR", "LEGAL_WORLD_CORPUS"):
        assert name in text, name
        assert name in code, f"{name} is in the README but nothing reads it"


def test_the_readme_says_how_a_stopped_run_leaves_its_files():
    text = " ".join(readme().split())
    for fragment in (
        "replaced atomically each time a call begins, ends or is refused",
        "no result: the run ended first",
        "A SIGTERM or SIGHUP cancels the run",
        "recursion limit, 100 steps by default",
        "`recursion_limit: <5 to 1000>` in `agent.yaml`",
        "Relay failed",
        "cut at 64 KiB",
        "each subagent's model calls are limited too, to half the recursion limit rounded up (50 by default)",
        "`ModelCallLimitExceededError`",
        "arguments are cut the same way",
    ):
        assert fragment in text, fragment


def test_the_readme_says_how_long_the_harness_waits_for_an_mcp_server_and_a_tool_and_the_numbers_are_the_codes():
    from legal_harness import tools

    text = " ".join(readme().split())
    for fragment in (
        f"waits {tools.MCP_START_TIMEOUT:g} s for each MCP server to start",
        f"{tools.MCP_CALL_TIMEOUT:g} s for the answer to any one MCP request",
        "`MCP_START_TIMEOUT` and `MCP_CALL_TIMEOUT` in `environment/harness/legal_harness/tools.py`",
        "tool call that is late comes back as an error the agent is told",
        "a server that does not start stops the run",
    ):
        assert fragment in text, fragment


def test_the_lever_table_lists_the_recursion_limit_and_the_subagent_call_limit_and_the_ethos_scopes_it():
    table = " ".join(readme().split())
    assert "| step limit |" in table and "`agent.yaml#recursion_limit`" in table
    assert "each subagent's model calls" in table, "the table says the limit reaches subagents as a call limit"
    ethos = " ".join(ETHOS.read_text(encoding="utf-8").split())
    assert "Step limit (`agent.yaml#recursion_limit`, and with it each subagent's model-call limit): with-approval" in ethos


def test_the_data_section_names_the_credential_words_and_the_whole_configurable():
    text = " ".join(data_section().split())
    for fragment in (
        "or anywhere else in the run's `configurable`",
        "`Ocp-Apim-Subscription-Key`, `X-Gateway-Key`, `Cookie` and `X-Auth`",
        "a count such as `max_tokens` is not one",
    ):
        assert fragment in text, fragment


def test_the_readme_says_the_harness_is_typed_declares_what_it_imports_and_warms_relay_once():
    text = " ".join(readme().split())
    for fragment in (
        "the harness type-checks (mypy, configured in `environment/harness/pyproject.toml`, run by `tests/test_typing.py`)",
        "each local package lists every package it imports",
        "a session fixture pays for the first Relay run's imports once",
    ):
        assert fragment in text, fragment
    assert (data.EXAMPLE / "tests" / "test_typing.py").is_file()


def test_the_readme_says_which_calls_the_file_holds_and_which_it_cannot():
    """The file holds what the harness can see: say it, including the calls no tool ran and the one gap that is left."""
    text = " ".join(readme().split())
    for fragment in (
        "the calls of the agent and of its subagents",
        "A call that no tool ran at all",
        "a tool name the agent does not have",
        "when the agent's next model call begins",
        "with the text the agent was told",
        "after the calls of its reply that did run",
        "made in the very last step before a run was stopped",
    ):
        assert fragment in text, fragment
    assert "It holds every call that reached a tool" not in text, "the old claim, which left these calls out"


def test_the_artifact_contract_in_the_readme_is_the_one_the_harness_writes():
    text = readme()
    for fragment in ("final-answer.txt", "tool-calls.jsonl", "index", "arguments", "result", "error", "/logs/artifacts"):
        assert fragment in text, fragment


def test_the_readme_regenerates_both_requirements_files_with_the_commands_in_their_headers():
    text = " ".join(readme().split())
    for name in ("requirements.txt", "build-requirements.txt"):
        header = (data.EXAMPLE / "environment" / name).read_text().splitlines()[1]
        command = header.removeprefix("#").strip()
        assert command.startswith("uv export") and "--no-hashes" not in command
        assert command in text, name


def test_the_readme_points_at_the_whole_harbor_trial_check_and_it_is_there():
    assert "tests/harbor_trial_check.py" in readme()
    assert (data.EXAMPLE / "tests" / "harbor_trial_check.py").is_file()
    for fragment in ("by the digest of its multi-architecture index", "--require-hashes", "not root"):
        assert fragment in " ".join(readme().split()), fragment


def test_the_readme_sends_the_reader_to_the_worlds_planted_problems():
    assert "planted problems" in readme().lower()
    assert "environment/world/README.md" in readme()


def test_no_caches_or_virtualenvs_are_tracked():
    """No caches or virtualenvs are committed with the example (the repo's .gitignore holds them back)."""
    tracked = subprocess.run(["git", "ls-files", str(data.EXAMPLE)], capture_output=True, text=True, cwd=data.EXAMPLE).stdout
    for name in tracked.splitlines():
        assert "__pycache__" not in name and ".venv" not in name and not name.endswith(".pyc"), name


def test_the_ethos_has_the_sections_both_blueprint_examples_have_and_a_change_scope():
    text = ETHOS.read_text(encoding="utf-8")
    front = yaml.safe_load(text.split("---")[1])
    assert front["name"] == "legal-assistant" and front["schema_version"] == 1
    sections = re.findall(r"^## (.+)$", text, re.MULTILINE)
    for needed in ("Mission", "Intended behavior", "Failure conditions", "Change Scope"):
        assert needed in sections, needed
    scope = text[text.index("## Change Scope"):]
    scope = scope[: scope.index("\n## ", 1)]
    assert re.search(r"Model selection.*: with-approval", scope)
    for lever in ("System prompt", "Tool descriptions", "Routing", "Skills", "Middleware"):
        assert re.search(rf"{lever}.*: yes", scope), lever
    assert re.search(r"world.*tasks.*verifiers.*ETHOS.*: no", scope, re.IGNORECASE)


def test_the_ethos_levers_are_the_files_of_the_agent_folder():
    scope = ETHOS.read_text(encoding="utf-8")
    for lever in ("agent.yaml#system_prompt", "tools.yaml", "agent.yaml#subagents", "skills/", "middleware.py", "agent.yaml#model"):
        assert lever in scope, lever


# --- the Relay section ------------------------------------------------------------------------------------------------


def relay_section() -> str:
    text = readme()
    start = text.index("## NeMo Relay, optional")
    return text[start : text.index("\n## ", start + 1)]


def test_the_identifier_table_in_the_readme_is_the_one_the_real_engine_measures():
    """The README's numbers are read off the policy, so that a change of pattern cannot leave them stale."""
    import id_samples
    from relay_probe import survival_table

    strip, phone = survival_table(), survival_table("builtin-phone")
    rows = {}
    for line in relay_section().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 5 and cells[2].endswith("%"):
            rows[cells[0]] = (cells[2], cells[3])
    assert set(rows) == set(id_samples.families()), "one row per family of identifiers"
    for family, (stripped, builtin) in rows.items():
        assert stripped == f"{strip[family]:.1f}%", family
        assert builtin == f"{phone[family]:.1f}%", family


def test_the_relay_section_says_what_the_policy_does_and_what_it_does_not():
    text = " ".join(relay_section().split())
    for fragment in (
        "What Relay writes is stripped",
        "LEGAL_RELAY_CONTENT=1",
        "never prints the value",
        "What still survives",
        "teams add patterns",
        "tool names, argument keys, subagent types, scope names and the type names of exceptions",
        "nine or more digits",
        "49 characters or more",
        "not printable ASCII",
        "lookaround",
        "The policy is listed before the exporters",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "opentelemetry: {enabled: false}",
        "never closes the activation while a run's callback handler is attached",
    ):
        assert fragment in text, fragment
    assert "LEGAL_RELAY_STRIP=1" not in text, "the old flag does nothing now"


def test_the_relay_section_says_exactly_which_digit_runs_the_policy_removes_and_what_it_never_sees():
    """The claims are the ones tests/test_relay_policy.py pins against the real engine: a run of nine digits is not removed when
    it touches a letter or an underscore, a number in JSON is not a string, and the text of an exception is a string."""
    text = " ".join(relay_section().split())
    for fragment in (
        "every run of nine or more digits that does not touch a letter or an underscore",
        "`KH0123456789` and `user_0912345678`",
        "the digit rule is a word boundary",
        "**Numbers.**",
        "A number in JSON (`{\"customer_id\": 912345678}` with an int, not a string) is published as it is, whatever its length",
        "give a tool its ids as strings",
        "Add a pattern for your own id shapes",
        "**Exception text.**",
        "a message with a space is replaced whole",
        "a one-token message (`Down('Timeout')`) goes through",
        "the type names of exceptions",
    ):
        assert fragment in text, fragment
    assert "every run of nine or more digits (a phone" not in text, "the old claim, which left out the glued runs"
    assert "the text of exceptions are the model's" not in text, "the old claim: exception text is stripped like any string"


# --- Before you use your data -----------------------------------------------------------------------------------------


def data_section() -> str:
    text = readme()
    start = text.index("## Before you use your data")
    return text[start : text.index("\n## ", start + 1)]


def test_the_data_section_is_near_the_top_before_the_parts_and_the_loop():
    text = readme()
    assert text.index("## Before you use your data") < text.index("## What is in this folder") < text.index("## The loop")


def test_the_data_section_says_which_endpoint_sees_what():
    text = " ".join(data_section().split())
    for fragment in (
        "the model endpoint gets the full content",
        "traceparent",
        "x-dynamo-session-id",
        "x-dynamo-parent-session-id",
        "agent/result.json",
        "langgraph.txt",
        "keep the full transcript",
        "LangSmith",
    ):
        assert fragment in text, fragment


def test_the_data_section_says_how_the_key_travels_and_how_the_network_is_held():
    text = " ".join(data_section().split())
    for fragment in (
        "OPENAI_API_KEY",
        "never in `--ak`, in `model_kwargs` or in a URL's userinfo",
        "config.json",
        "--agent-network allowlist",
        "defaults to public",
        "Docker Desktop",
        "scoped, budget-capped key",
    ):
        assert fragment in text, fragment


def test_the_data_section_says_how_an_http_mcp_servers_credential_travels():
    text = " ".join(data_section().split())
    for fragment in (
        "A credential for an HTTP MCP server",
        "as a template",
        "Harbor refuses a literal credential there",
        "`${VAR}` and `${VAR:-default}` in from the container's environment",
        "`--ae`",
        "variable that is not set stops the run",
        "a value with a line break is refused",
        "neither error prints a value",
    ):
        assert fragment in text, fragment


def test_the_data_section_says_middleware_is_code_with_the_key_in_reach():
    text = " ".join(data_section().split())
    for fragment in (
        "middleware.py",
        "runs in the agent's process, with the key",
        "can rewrite the artifacts",
        "only your own reviewed agent folder",
        "scan-diff",
        "human read",
    ):
        assert fragment in text, fragment


def test_the_readme_lists_what_the_harness_refuses_instead_of_ignoring():
    text = " ".join(readme().split())
    for fragment in ("a skill folder with no `SKILL.md`", "an empty `enabled` list", "a `skills_dir` that is not there", "a task with no MCP servers", "an MCP header whose `${VAR}` is not set"):
        assert fragment in text, fragment
