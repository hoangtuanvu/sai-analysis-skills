"""SKILL.md and references/on-prem.md, held to the engine.

SKILL.md has the house frontmatter, rules, commands and steps; it names every sai-loop command the parser has (and none it has not),
and for each the flags the parser takes (a required one outside brackets, and no flag that is not the parser's) and its positionals;
wherever it shows a `sai-loop <command> …` the command and its flags exist; its levers are the engine's, with their scope and
surfaces; every Harbor command it shows, and every Harbor hint the engine prints, turns Harbor's telemetry off and names its agent;
and the commands it shows of the other tools are held to those tools' own command lines where they sit beside this skill (it
copies no maturity label of an NVIDIA piece: it points at the catalog). on-prem.md says what runs where, what never leaves,
how keys and the network are kept, and what to do in a first week.
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import pytest
import yaml
from sai_loop import cli as cli_module
from sai_loop import rules

SKILL = Path(__file__).resolve().parents[2]
REPO = SKILL.parents[1]


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.is_file() else ""


TEXT = read(SKILL / "SKILL.md")
ONPREM = read(SKILL / "references" / "on-prem.md")
FLAG = re.compile(r"(?<![\w-])--[a-z][a-z-]*")


def flat(text: str) -> str:
    """Text as one line of words, so that a phrase is found wherever the document wraps it."""
    return " ".join(text.split())


def part(text: str, heading: str) -> str:
    """The text under a heading, to the next heading of the same or a higher level."""
    level = len(heading) - len(heading.lstrip("#"))
    start = text.index(heading + "\n")
    rest = text[start + len(heading):]
    following = re.search(rf"\n#{{1,{level}}} ", rest)
    return rest[:following.start()] if following else rest


def parsers() -> dict[str, argparse.ArgumentParser]:
    sub = next(a for a in cli_module._parser()._actions if isinstance(a, argparse._SubParsersAction))
    return dict(sub.choices)


def flags_of(parser: argparse.ArgumentParser) -> set[str]:
    return {opt for action in parser._actions for opt in action.option_strings if opt.startswith("--") and opt != "--help"}


def must_show(parser: argparse.ArgumentParser) -> set[str]:
    """The flags a command can't be run without: the required ones, and those of a required group of alternatives."""
    needed = {opt for action in parser._actions if action.required for opt in action.option_strings}
    for group in parser._mutually_exclusive_groups:
        if group.required:
            needed |= {opt for action in group._group_actions for opt in action.option_strings}
    return {opt for opt in needed if opt.startswith("--")}


def positionals(parser: argparse.ArgumentParser) -> list[str]:
    return [action.dest for action in parser._actions if not action.option_strings and action.dest != "help"]


def places(usage: str) -> dict[str, list[bool]]:
    """Each flag of a usage line, and for each place it is written whether that place is in brackets."""
    found: dict[str, list[bool]] = {}
    for match in FLAG.finditer(usage):
        found.setdefault(match.group(0), []).append(usage.count("[", 0, match.start()) > usage.count("]", 0, match.start()))
    return found


def bullets(text: str) -> dict[str, str]:
    """The first code span of each bullet that starts with one, by its first word."""
    return {span.split()[0]: span for span in re.findall(r"^- `([^`]+)`", text, re.MULTILINE)}


def code_pieces(text: str) -> list[str]:
    """Every inline code span, and every line of a fenced block."""
    fenced = re.findall(r"```\w*\n(.*?)```", text, re.DOTALL)
    spans = re.findall(r"`([^`\n]+)`", re.sub(r"```.*?```", "", text, flags=re.DOTALL))
    return spans + [line for block in fenced for line in block.splitlines()]


# the house shape

def test_frontmatter():
    assert TEXT.startswith("---\n"), "SKILL.md is not there yet"
    front = yaml.safe_load(TEXT.split("---")[1])
    assert set(front) == {"name", "description"} and front["name"] == "sai-harness-loop"
    assert front["description"].startswith("Use when") and len(front["description"]) <= 500


def test_the_sections_are_the_house_ones_in_order():
    headings = re.findall(r"^## (.+)$", TEXT, re.MULTILINE)
    assert headings[:2] == ["Rules (non-negotiable)", "The commands"], headings
    assert headings[-1] == "Resuming"
    steps = [h for h in headings if re.match(r"\d+\. ", h)]
    assert [h.split(".")[0] for h in steps] == [str(n) for n in range(9)]
    assert steps[0] == "0. Say it once" and steps[8] == "8. Hand off"
    before_steps = headings[:headings.index(steps[0])]
    assert any(h.startswith("Levers") for h in before_steps) and "The NVIDIA stack" in before_steps


def test_the_skill_stays_a_page_a_reader_can_hold():
    """The controls step (record five control arms before round 0) took the page from 42,000 to about 43,000 bytes: the bound is 44,000."""
    assert 12_000 < len(TEXT.encode("utf-8")) < 44_000


def test_the_skill_points_at_what_it_relies_on():
    for name in ("references/contracts.md", "references/keep-rule.md", "references/on-prem.md", "examples/deepagents-legal/"):
        assert name in TEXT, name
    for name in ("contracts.md", "keep-rule.md", "on-prem.md"):
        assert (SKILL / "references" / name).is_file(), name


def test_the_worked_example_is_there_where_it_is_merged():
    example = REPO / "examples" / "deepagents-legal"
    if not example.is_dir():
        pytest.skip("examples/deepagents-legal is not merged into this checkout")
    assert (example / "ETHOS.md").is_file() and (example / "agent" / "agent.yaml").is_file()


# the rules

RULE_PHRASES = (
    "The engine judges", "`compare`", "verify-frozen", "fresh session", "round-N/agent/", "the dev tasks", "ETHOS.md", "LOG.md",
    "Compass insights", "the test or holdout tasks", "rules.yaml", "frozen/", "compare-", "One lever per candidate", "scan-diff",
    "`accept`", "`rescope`", "`holdout`", "with-approval", "`--approved`", "--endpoint-cleared", "unmasked", "HARBOR_TELEMETRY=0",
    "-a", "middleware.py", "Never send anything", "a model you host yourselves")


def test_the_rules_say_what_must_never_be_dropped():
    rules_text = flat(part(TEXT, "## Rules (non-negotiable)"))
    assert [p for p in RULE_PHRASES if p not in rules_text] == []


def test_the_rules_keep_the_experimenter_from_the_judged_tasks():
    text = flat(part(TEXT, "## Rules (non-negotiable)"))
    for sentence in ("fresh session", "sees only", "Never the test or holdout tasks"):
        assert sentence in text, sentence


def test_the_experimenters_brief_is_a_folder_and_its_text_says_what_to_do_and_what_not_to():
    from sai_loop.brief import BRIEF_TEXT
    text = flat(BRIEF_TEXT)
    for words in ("This folder is all you have", "agent/", "dev-tasks/", "ETHOS.md", "LOG.md", "insights/", "review/", "propose, and edit nothing",
                  "Do not look for anything outside this folder", "run no program of the engine", "nothing specific to a case",
                  "middleware (code)"):
        assert words in text, words
    steps = flat(part(TEXT, "## 6. A round"))
    for words in ("sai-loop brief <run> --round N --out <brief>", "--insights <insights file>", "--review <review file>",
                  "working folder", "Read BRIEF.md in this folder, and only what is in this folder", "First propose, and edit nothing",
                  "sai-loop brief <run> --round N --candidate NAME --out <brief-NAME>", "CARD.md",
                  "rsync -a --delete <brief-NAME>/agent/ <run>/round-N/candidates/NAME/agent/"):
        assert words in steps, words


def test_the_settings_the_skill_points_at_are_shipped_and_the_rules_say_to_use_them():
    rules_text = flat(part(TEXT, "## Rules (non-negotiable)"))
    assert "references/settings-orchestrator.json" in rules_text and "ask the person at the prompt" in rules_text
    assert "--by" in rules_text and "their role" in rules_text
    for name in ("settings-orchestrator.json", "settings-experimenter.json"):
        assert (SKILL / "references" / name).is_file(), name
        assert isinstance(yaml.safe_load(read(SKILL / "references" / name)), dict)


def test_a_sandbox_is_named_the_stronger_control_beside_the_deny_rules_the_skill_ships():
    rules_text = flat(part(TEXT, "## Rules (non-negotiable)"))
    for words in ("Those deny rules are the weaker control", "a sandbox is the stronger one", "NVIDIA OpenShell",
                  "leaves the run folder outside its policy altogether", "with the deny rules beside it"):
        assert words in rules_text, words
    assert "inside a sandbox where you have one" in flat(part(TEXT, "## 6. A round"))
    assert "the experimenter session there too, with the run folder outside its policy" in flat(part(TEXT, "## The NVIDIA stack"))


def test_the_skill_says_what_the_gain_test_is_and_that_test_has_four_attempts():
    commands = flat(part(TEXT, "## The commands"))
    for words in ("[--attempts dev=1,test=4,holdout=3] [--alpha P] [--gain-alpha P]",
                  "`--gain-alpha` (0.10) the level the chance of a gain must be below for one (1 turns that test off)",
                  "`init` and `status` print an `underpowered` note", "less than an 80 % chance of a KEEP",
                  "the judged test tasks and the attempts", "(the grid in `references/keep-rule.md`)",
                  "and say so where the gain test is off",
                  "and its gain is shown (the chance of a gain this large if the agents were the same, over all trials, is below gain_alpha)",
                  "[--surfaces FILE] [--gain-alpha P] --reason TEXT", "or the level of the gain test",
                  "its `note:` lines say again what `init` said of the run's power"):
        assert words in commands, words
    assert "(1 on dev, 4 on test, 3 on the holdout" in flat(part(TEXT, "## 1. Scope"))
    round_text = flat(part(TEXT, "## 6. A round"))
    assert "(`attempts.test`, 4)" in round_text and "(a KEEP has it below gain_alpha; one near it is weak)" in round_text
    assert "as often as a coin lands heads" not in TEXT


def test_only_summarize_registers_a_summary_and_no_document_says_another_runner_may_write_one():
    contracts = read(SKILL / "references" / "contracts.md")
    keep_rule = read(SKILL / "references" / "keep-rule.md")
    for name, text in (("SKILL.md", TEXT), ("on-prem.md", ONPREM), ("keep-rule.md", keep_rule), ("contracts.md", contracts)):
        for stale in ("any other runner can write the summary files itself", "any runner that writes the summary",
                      "any runner that can write the summary"):
            assert stale not in flat(text), (name, stale)
    for name, text in (("SKILL.md", TEXT), ("on-prem.md", ONPREM)):
        assert "only `sai-loop summarize` registers a summary" in flat(text), name
        assert "job folder in Harbor's layout" in flat(text), name
        assert "(`summary-unregistered`)" in flat(text) or "is refused" in flat(text), name
    assert "for any agent harness whose runs `sai-loop summarize` can read (a Harbor job folder)" in flat(keep_rule)


def test_the_rules_say_plainly_that_the_seals_and_the_ledger_are_tamper_evident_and_not_tamper_proof():
    text = flat(part(TEXT, "## Rules (non-negotiable)"))
    for words in ("tamper-evident, not tamper-proof", "can write into the run folder", "append a chained ledger entry",
                  "reseal the rules", "file permissions", "a sandbox", "not the engine"):
        assert words in text, words


def test_the_rules_say_the_deny_rules_name_the_tasks_and_the_suite_too_and_compare_again_is_asked():
    rules_text = flat(part(TEXT, "## Rules (non-negotiable)"))
    assert "deny the run's folder, the folders of the dev, test and holdout tasks and the suite that `rules.yaml` names, and the engine" in rules_text
    assert ("(`--approved`, `--by-judgement`, `--endpoint-cleared`, `--attempts-override`, `--early`, `--controls-floor` of `init`, "
            "`--again` of `compare`, `controls` and `final`, and `--without-controls` of `compare`)") in rules_text
    assert "take a flag whole and no abbreviation of one (`--with` is not `--without-controls`)" in rules_text
    assert "with `--by` and their role, which the record keeps and the engine requires" in rules_text


# the commands

def test_the_commands_section_names_every_command_the_parser_has_and_no_other():
    engine = part(TEXT, "### sai-loop")
    assert set(bullets(engine)) == set(parsers())


@pytest.mark.parametrize("command", sorted(parsers()))
def test_each_command_shows_its_positionals_and_its_flags(command):
    parser = parsers()[command]
    usage = bullets(part(TEXT, "### sai-loop")).get(command, "")
    assert usage, f"{command} has no bullet"
    shown = places(usage)
    assert set(shown) == flags_of(parser), (set(shown) ^ flags_of(parser))
    assert re.findall(r"<(\w+)>", usage.split(" --")[0]) == positionals(parser)
    for flag in must_show(parser):
        assert not all(shown[flag]), f"{flag} is required: it is written only in brackets"


def test_every_sai_loop_command_the_documents_show_is_the_parsers():
    known = parsers()
    wrong = []
    for name, text in (("SKILL.md", TEXT), ("on-prem.md", ONPREM)):
        for piece in code_pieces(text):
            for match in re.finditer(r"sai-loop\s+([a-z][a-z-]*)\b([^`;|&\n]*)", piece):
                command, rest = match.groups()
                if command not in known:
                    wrong.append(f"{name}: sai-loop {command}")
                else:
                    wrong += [f"{name}: sai-loop {command} {flag}" for flag in FLAG.findall(rest) if flag not in flags_of(known[command])]
    assert wrong == []
    assert "sai-loop" in TEXT, "SKILL.md is not there yet"


def test_the_commands_section_says_how_the_engine_is_run_and_how_it_exits():
    commands = part(TEXT, "## The commands")
    assert "uv run --frozen --project <skill>/engine sai-loop <command>" in commands
    assert re.search(r"0 done, 1 .*, 2 refused", " ".join(commands.split()))


# Harbor

def harbor_runs(text: str) -> list[tuple[str, str]]:
    """(what comes before, what comes after on the line) of each `harbor run`."""
    return [(text[max(0, m.start() - 24):m.start()], re.split(r"[`\n]", text[m.end():])[0] + text[m.end():m.end() + 240])
            for m in re.finditer(r"harbor run\b", text)]


@pytest.mark.parametrize("name,text", [("SKILL.md", TEXT), ("on-prem.md", ONPREM), ("rounds.py", read(SKILL / "engine" / "sai_loop" / "rounds.py")),
                                       ("controls.py", read(SKILL / "engine" / "sai_loop" / "controls.py"))])
def test_every_harbor_run_shown_turns_telemetry_off_and_names_its_agent(name, text):
    found = harbor_runs(text)
    assert found, f"{name} shows no Harbor run"
    for before, after in found:
        assert before.endswith("HARBOR_TELEMETRY=0 "), (name, before, after[:60])
        assert re.search(r"(^|\s)-a\s+\S+", after[:240]), (name, after[:80])


def test_the_hints_the_engine_prints_turn_harbor_telemetry_off(loop, run):
    done = loop("status", run)
    assert "HARBOR_TELEMETRY=0 harbor run -p <the test tasks folder> -a <agent> -k 2" in done.out


def test_the_skill_shows_the_harbor_runs_of_each_kind():
    commands = flat(part(TEXT, "### The other tools"))
    assert "-a langgraph --ak project_path=<agent dir> --ak skip_install=true -m openai/<model> --base-url <endpoint>" in commands
    assert "-a oracle" in commands and "-a nop" in commands and "must score 1" in commands and "must score 0" in commands
    for flag in ("-p ", "-k ", "-n ", "-o ", "--job-name ", "-y"):
        assert f" {flag}" in commands, flag


# the other tools' commands, held where they sit beside this skill

def sibling(env: str, *where: str) -> str:
    path = Path(os.environ.get(env, SKILL.parent.joinpath(*where)))
    return read(path)


def shown(tool: str) -> str:
    return next((span for span in re.findall(r"^- `([^`]+)`", part(TEXT, "### The other tools"), re.MULTILINE)
                 if span.startswith(tool)), "")


def test_the_trace_command_is_held_to_sai_trace_reviews_command_line():
    source = sibling("SAI_TRACE_CLI_SOURCE", "sai-trace-review", "engine", "sai_trace", "cli.py")
    if '"compass-input"' not in source:
        pytest.skip("sai-trace-review's compass-input is not beside this skill yet")
    usage = shown("sai-trace compass-input")
    assert usage and "--endpoint-cleared" in usage and "--out" in usage
    assert [flag for flag in FLAG.findall(usage) if f'"{flag}"' not in source] == []


def test_the_export_command_is_held_to_sai_eval_sets_command_line():
    source = sibling("SAI_EVALSET_CLI_SOURCE", "sai-eval-set", "engine", "sai_evalset", "cli.py")
    if '"--environment"' not in source:
        pytest.skip("sai-eval-set's Harbor export is not beside this skill yet")
    usage = shown("sai-evalset export")
    assert usage and "--format harbor" in usage
    assert [flag for flag in FLAG.findall(usage) if f'"{flag}"' not in source] == []


def test_the_other_tools_commands_are_written_as_the_team_runs_them():
    tools = flat(part(TEXT, "### The other tools"))
    for words in ("sai-trace compass-input <trace files…> --out <dir> --endpoint-cleared", "[--hide-file FILE]", "[--ethos ETHOS.md]",
                  "[--exclude LABEL]", "[--check]", "sai-evalset export <set> --format harbor --split dev|test|holdout",
                  "[--holdout]", "(--image REF | --environment DIR)", "[--mcp FILE.toml]",
                  "[--agent-network allowlist --allowed-host H]", "[--name N]", "cd <bundle> && compass --config compass.yaml",
                  "npx skills add nvidia/skills --skill ethos-orchestrate --skill ethos-explore --skill ethos-write --agent <assistant>",
                  "npx skills add NVIDIA-NeMo/eval-author --skill '*' --agent <assistant>"):
        assert words in tools, words


# the levers and the stack

def lever_rows() -> dict[str, tuple[str, str]]:
    section = [h for h in re.findall(r"^## (Levers.*)$", TEXT, re.MULTILINE)]
    body = part(TEXT, f"## {section[0]}") if section else ""
    return {lever: (scope, cell) for lever, scope, cell in re.findall(r"^\| `(\w+)` \| ([\w-]+) \| (.*?) \|", body, re.MULTILINE)}


def test_the_levers_are_the_engines_with_their_scope_and_surfaces():
    rows = lever_rows()
    assert set(rows) == set(rules.LEVERS)
    for lever, (scope, cell) in rows.items():
        assert scope == rules.DEFAULT_SCOPE[lever], lever
        assert all(f"`{pattern}`" in cell for pattern in rules.DEFAULT_SURFACES[lever]), lever


def test_the_levers_say_what_a_deep_agents_agent_changes_and_what_needs_a_person():
    section = flat(part(TEXT, next(f"## {h}" for h in re.findall(r"^## (Levers.*)$", TEXT, re.MULTILINE))))
    for words in ("tools.yaml", "subagent", "per-subagent model", "plan", "Agent Skills", "middleware.py", "NeMo Switchyard",
                  "Relay plugin", "rescope --surfaces", "with-approval", "examples/deepagents-legal/"):
        assert words in section, words


STACK = ("NeMo Relay", "NeMo Compass", "NeMo Eval Author", "Harbor", "NeMo Fabric", "OpenShell", "NemoClaw")


def test_the_stack_map_names_each_piece_and_says_what_it_does_in_the_loop():
    stack = flat(part(TEXT, "## The NVIDIA stack"))
    assert [name for name in STACK if name not in stack] == []
    assert "NeMo Switchyard" in stack and "sai-trace stacks --problem" in stack


def test_no_maturity_label_is_copied_into_the_skill_and_the_catalog_is_pointed_at():
    """A maturity is NVIDIA's and changes: the skill says to look it up, and carries no table of labels that would go stale."""
    stack = part(TEXT, "## The NVIDIA stack")
    assert "look it up, never copy it from here" in flat(stack) and "sai-trace stacks --problem <words>" in stack
    assert not [line for line in stack.splitlines() if line.startswith("|")]
    assert not re.search(r"\|\s*(beta|research preview|preview|no label)", stack, re.IGNORECASE)


def test_every_executable_file_of_a_candidate_is_read_by_a_person():
    rules_text = flat(part(TEXT, "## Rules (non-negotiable)"))
    for words in ("Every executable file a candidate adds or changes", "`middleware.py`", "anything under `tools/`", "a script in a skill",
                  "The person reads each of them first"):
        assert words in rules_text, words


def test_the_eval_step_sends_the_controls_to_the_step_that_records_them():
    eval_step = flat(part(TEXT, "## 4. The eval"))
    assert "A follow-up, not yet run by anything here" not in eval_step
    for words in ("Run the controls on every split before round 0", "oracle", "nop", "the controls of step 5"):
        assert words in eval_step, words


def test_the_controls_step_comes_before_round_zero_and_says_what_to_do_if_the_suite_is_gameable():
    freeze = part(TEXT, "## 5. Freeze")
    assert freeze.index("### Controls") > freeze.index("sai-loop init") and "## 6. A round" in TEXT
    step = flat(part(TEXT, "### Controls"))
    for words in ("before round 0", "oracle", "nop", "abstain", "echo", "cite-all", "sai_controls:Abstain", "sai_controls:Echo",
                  "sai_controls:CiteAll", "PYTHONPATH=", "HARBOR_TELEMETRY=0", "-k 1", "no model", "sai-loop summarize",
                  "--arm cite-all", "sai-loop controls", "--summary oracle=", "--by", "controls owed", "NO DECISION",
                  "suite gameable", "a task a control passes is weak", "fix the eval with the experts", "start a new run",
                  "never by editing a frozen task", "--without-controls", "the person", "judged tasks", "unjudged",
                  "sai-loop controls-env <run> --out <a new folder>", "hashes of the frozen suite", "mode 0700",
                  "Never `PYTHONPATH` the export's own folder", "give them no `--ak`"):
        assert words in step, words
    assert "sai-loop controls" in flat(part(TEXT, "## 6. A round")) or "controls" in flat(part(TEXT, "## 6. A round"))


def test_the_orchestrators_settings_ask_the_person_before_a_compare_without_the_controls():
    import json
    asked = json.loads(read(SKILL / "references" / "settings-orchestrator.json"))["permissions"]["ask"]
    assert "Bash(*--without-controls*)" in asked
    assert "`--without-controls`" in flat(read(SKILL / "references" / "contracts.md"))


def test_the_orchestrators_settings_ask_for_the_controls_again_and_the_floor_and_the_contracts_say_a_flag_is_written_whole():
    import json
    asked = json.loads(read(SKILL / "references" / "settings-orchestrator.json"))["permissions"]["ask"]
    assert "Bash(*sai-loop controls*--again*)" in asked and "Bash(*--controls-floor*)" in asked
    contracts = flat(read(SKILL / "references" / "contracts.md"))
    assert "`--controls-floor` of `init`, `--again` of `compare`, `controls` and `final`" in contracts
    assert "every parser here refuses an abbreviation of a long option (exit 2, `unrecognized arguments`)" in contracts


def test_the_documents_say_a_keep_made_without_the_controls_is_marked_in_the_decision_status_and_final_report():
    step = flat(part(TEXT, "### Controls"))
    assert "a keep made so says it, with the reason and the role, in the decision, in `status` and in the final report" in step
    contracts = flat(read(SKILL / "references" / "contracts.md"))
    assert contracts.count("`controls_waived`") >= 3                      # the decision, its ledger entry and the final report
    assert "carries both into its decision, the `status` line and the final report" in flat(read(SKILL / "references" / "keep-rule.md"))


def test_the_review_is_the_one_product_of_production_traces_the_experimenter_reads():
    evidence = flat(part(TEXT, "## 3. Evidence from production traces"))
    assert "the one product of production traces the experimenter may read" in evidence
    assert "Compass insights made from many production traces go to the people" in evidence and "not to the experimenter" in evidence
    assert "(The insights it reads are those of the dev trajectories, step 6.)" in evidence


# the steps

def test_the_steps_name_the_commands_that_carry_them_out():
    for step, words in (("## 4. The eval", ("sai-evalset export", "--format harbor", "-a oracle", "-a nop", "behavior_unchecked")),
                        ("## 5. Freeze", ("init", "--suite", "verify-frozen", "rescope")),
                        ("## 6. A round", ("status", "summarize", "traces", "compass", "card", "scan-diff", "compare", "accept",
                                           "log", "Eval Author", "sai-eval-set", "next run")),
                        ("## 7. Stop, the holdout, the final report", ("status", "holdout", "summarize", "final")),
                        ("## 8. Hand off", ("what changed", "measured effect", "what transfers", "can't see", "handoff", "code"))):
        text = flat(part(TEXT, step))
        assert [w for w in words if w not in text] == [], (step, [w for w in words if w not in text])


def test_the_scope_step_asks_for_the_endpoint_policy_and_the_ethos_step_for_a_change_scope():
    assert "endpoint" in flat(part(TEXT, "## 1. Scope")) and "cleared" in flat(part(TEXT, "## 1. Scope"))
    ethos = flat(part(TEXT, "## 2. Intended behaviour: ETHOS.md"))
    for words in ("Change Scope", "the owner confirms", "never edited", "ethos-orchestrate", "sai-trace-review"):
        assert words in ethos, words
    assert "sai-trace-review" in part(TEXT, "## 3. Evidence from production traces") and "compass-input" in part(
        TEXT, "## 3. Evidence from production traces")


def test_the_first_step_asks_for_the_users_yes_before_anything_is_read():
    first = flat(part(TEXT, "## 0. Say it once"))
    assert "Only continue if your organisation's policy allows" in first and "Compass" in first


def test_resuming_starts_from_status_and_verify_frozen():
    resuming = part(TEXT, "## Resuming")
    assert "status" in resuming and "verify-frozen" in resuming


# on-prem.md

def test_on_prem_has_its_sections_in_order():
    headings = re.findall(r"^## (.+)$", ONPREM, re.MULTILINE)
    assert headings[:4] == ["What runs where", "What never leaves", "Keys and the network", "A first-week checklist"], headings
    assert ONPREM.startswith("# Running the loop inside your own infrastructure")


def test_on_prem_says_what_runs_where():
    where = flat(part(ONPREM, "## What runs where"))
    for words in ("trace store", "Compass", "NIM", "api_base", "Harbor", "langgraph", "langgraph.json", "experts",
                  "--endpoint-cleared", "sai-trace-review", "sai-evalset", "sai-loop"):
        assert words in where, words


def test_on_prem_says_what_never_leaves_and_which_telemetry_is_off():
    never = flat(part(ONPREM, "## What never leaves"))
    for words in ("HARBOR_TELEMETRY=0", "COMPASS_TELEMETRY_LANGSMITH_API_KEY", "LANGSMITH_TRACING", "OTEL_EXPORTER_OTLP_ENDPOINT",
                  "git", "holdout", "mirror"):
        assert words in never, words


def test_on_prem_says_how_keys_and_the_network_are_kept():
    keys = flat(part(ONPREM, "## Keys and the network"))
    for words in ("OPENAI_API_KEY", "COMPASS_API_KEY", "--ak", "allowlist", "--agent-network allowlist --allowed-host", "Docker Desktop",
                  "Colima", "not enforced", "scoped", "budget-capped", ".env", "${VAR}"):
        assert words in keys, words


def test_on_prem_ends_in_a_first_week_checklist_of_things_to_do():
    items = [flat(item) for item in re.split(r"^- \[ \] ", part(ONPREM, "## A first-week checklist"), flags=re.MULTILINE)[1:]]
    assert len(items) >= 10
    joined = " ".join(items)
    for words in ("oracle", "nop", "allowlist", "init", "verify-frozen", "holdout", "owner", "endpoint"):
        assert words in joined, words
