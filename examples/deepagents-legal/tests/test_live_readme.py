"""The README's "Run it live" held to the runner: a command it gives exists, a setting it names is read, a number it quotes is the code's."""

from __future__ import annotations

import re
import shlex

import pytest

import legal_agent_data as data
from live.cli import build_parser
from live.measure import CALLS_PER_TRIAL
from live.settings import DEFAULT_CONCURRENCY, KNOWN
from live_support import EVAL_SET_TASKS

README = data.EXAMPLE / "README.md"
ATTEMPTS = {"dev": 1, "test": 4, "holdout": 3}  # sai-loop's defaults, which `init` registers (the real-engines prepare test reads them back)


def section() -> str:
    text = README.read_text(encoding="utf-8")
    start = text.index("## Run it live")
    return text[start : text.index("\n## ", start + 1)]


def live_commands() -> list[list[str]]:
    """Each `uv run --frozen python -m live ...` line of the section, as the arguments after `live`."""
    found = []
    for line in section().splitlines():
        line = line.split("#")[0].strip()
        if line.startswith("uv run --frozen python -m live "):
            found.append(shlex.split(line)[6:])
    return found


def test_the_readme_gives_every_step_of_the_runner_as_a_command():
    steps = {words[0] for words in live_commands()}
    assert steps == {"prepare", "controls", "run", "compare", "status"}


@pytest.mark.parametrize("words", live_commands(), ids=lambda words: " ".join(words[:5]))
def test_each_command_the_readme_gives_is_one_the_runner_parses(words):
    args = build_parser().parse_args(words)
    assert args.step == words[0]


def test_the_readme_names_every_setting_the_runner_reads():
    text = section()
    for name in KNOWN:
        assert f"`{name}`" in text or f"`{name}=" in text, name


def test_the_readme_says_the_default_run_folder_and_concurrency_the_settings_have():
    text = " ".join(section().split())
    assert "~/.cache/sai-analysis-skills/deepagents-legal/live" in text
    assert f"`CONCURRENCY` defaults to {DEFAULT_CONCURRENCY}" in text


def test_the_readme_says_what_a_live_run_is_not():
    text = " ".join(section().split()).lower()
    for fragment in ("results are not checked in", "a key exported in your shell is never used", "scoped, budget-capped key",
                     "docker desktop on macos cannot enforce", "compass is not wired yet"):
        assert fragment in text, fragment


def test_the_readme_says_plainly_that_the_key_is_in_the_process_list_while_a_trial_runs_and_says_what_it_does_about_it():
    """Harbor starts each command in the container as `docker compose exec -e OPENAI_API_KEY=<key>`: no arrangement of the runner keeps
    that out of `ps`, and a README that says "never in an argument" would be wrong. What the runner does is one copy, under a name
    Harbor does not forward, so the container holds the key once."""
    text = " ".join(section().split())
    for fragment in (
        "readable from the process list",
        "rotate the key after a run on a shared host",
        "a machine only you use",
        "a private name (`LIVE_MODEL_API_KEY`",
        "one copy, as `OPENAI_API_KEY`",
        "in no argument the runner starts",
    ):
        assert fragment in text, fragment
    assert "never in an argument, a log line or a file" not in text, "the claim the process list shows to be false"


def test_the_cost_paragraph_is_the_arithmetic_of_the_eval_set_the_runner_prepares():
    """One round with two candidates: the baseline on dev and on test, and each candidate on test; the holdout adds the final agent
    and the baseline, three attempts each."""
    tasks, attempts = EVAL_SET_TASKS, ATTEMPTS
    round_trials = tasks["dev"] * attempts["dev"] + tasks["test"] * attempts["test"] * (1 + 2)
    holdout_trials = 2 * tasks["holdout"] * attempts["holdout"]
    low, high = (round_trials * n for n in CALLS_PER_TRIAL)
    text = " ".join(section().split())
    assert f"{tasks['dev']} dev, {tasks['test']} test and {tasks['holdout']} holdout tasks" in text
    assert f"{round_trials} trials" in text and f"adds {holdout_trials} trials" in text
    assert f"roughly {round(low, -2):,} to {round(high, -2):,} model calls" in text, (low, high)
    assert f"about {CALLS_PER_TRIAL[0]} to {CALLS_PER_TRIAL[1]}" in text


def test_the_readme_says_how_a_stopped_run_is_continued_and_the_runner_has_that_flag():
    assert "`run --arm <arm> --split <split> --resume`" in " ".join(section().split())
    assert build_parser().parse_args(["run", "--arm", "a", "--split", "dev", "--resume"]).resume is True


def test_the_readme_says_what_controls_does_beyond_the_oracle_and_nop_and_the_runner_has_that_flag():
    text = " ".join(section().split())
    for fragment in ("a task one of them passes is named as weak", "recording is a person's step", '`controls --by "<your role>"`'):
        assert fragment in text, fragment
    assert build_parser().parse_args(["controls", "--by", "agent owner"]).by == "agent owner"


def test_the_readme_says_how_the_three_agents_that_use_no_model_are_run_and_never_from_the_exports_own_folder():
    text = " ".join(section().split())
    for fragment in ("`sai-loop controls-env`", "the three agents that use no model", "the export's own folder", "five controls",
                     "a task with no graded trial fails the step, whichever control it is"):
        assert fragment in text, fragment


def test_the_readme_says_what_floor_prepare_seals_and_why_and_that_it_is_no_waiver():
    from live import commands

    text = " ".join(section().split())
    assert f"`--controls-floor {commands.CONTROLS_FLOOR:g}`" in text and "the engine's default is 0.10" in text
    for fragment in ("two questions name their article", "Echo passes 2 of the 18 test tasks", "CiteAll passes 2 of 18", "11 %",
                     "a rule fixed before any measurement", "not a waiver", "the experts' follow-up", "a third weak case"):
        assert fragment in text, fragment


def test_the_readme_installs_the_settings_file_private_and_says_a_readable_one_with_a_key_is_refused():
    text = " ".join(section().split())
    assert "install -m 600 .env.example .env" in text
    assert "a `.env` that holds a key and that others can read is refused" in text
    assert "cp .env.example .env" not in text, "a plain cp makes a file of mode 644"


def test_the_readme_says_a_candidate_runs_with_the_key_only_after_a_clean_scan_and_names_the_code_to_read():
    text = " ".join(section().split())
    for fragment in (
        "only after `sai-loop scan-diff` found it clean",
        "the tree that is about to run",
        "the executable files it adds or changes",
        "read before the key goes to them",
    ):
        assert fragment in text, fragment


def test_the_readme_says_run_names_the_unenforced_allowlist_on_docker_desktop_and_never_offers_to_delete_what_it_did_not_make():
    text = " ".join(section().split())
    assert "`run` says so each time it starts on Docker Desktop" in text


def test_the_readme_pins_the_harbor_it_installs():
    """The example was run with Harbor 0.27.0, whose files and flags the runner reads: an install line with no version gets another."""
    text = " ".join(section().split())
    assert "`uv tool install harbor==0.27.0`" in text and "uv tool install harbor`" not in text


def test_the_readme_says_base_url_is_https_or_an_address_on_this_machine():
    text = " ".join(section().split())
    assert "`BASE_URL` has to be `https://`, or an address on this machine" in text and "clear text" in text


def test_the_readme_says_the_scan_is_for_the_key_as_it_is_url_encoded_and_base64():
    assert "(as it is, URL-encoded and in base64)" in " ".join(section().split())


def test_the_readme_says_what_keeps_the_run_private_and_when_the_runner_offers_to_delete():
    text = " ".join(section().split())
    for fragment in ("and `summaries/`, mode 700", "what keeps them from the other users of the machine is those folders",
                     "the tasks the export writes are read there in the same way",
                     "offers to delete a folder only if it made it", "a `.live-run` marker"):
        assert fragment in text, fragment
