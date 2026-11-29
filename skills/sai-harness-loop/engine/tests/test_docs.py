"""The skill's references, held to the engine.

contracts.md names every schema, command, refusal, lever, surface, finding kind and limit the engine has, tables the fields of
each record it writes (and no others), and its examples load; keep-rule.md states the rule as the engine stores it and its
worked examples are what compare computes. This repository is shared outside NVIDIA, so no internal name appears in the
skill, this test included.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import re
from pathlib import Path

import yaml
from sai_loop import card as card_module
from sai_loop import cli as cli_module
from sai_loop import controls, final, harbor, protect, rounds, rules, scan, summary, traces, workspace
from sai_loop.compare import compare_summaries
from sai_loop.frozen import LISTED
from sai_loop.refusals import REFUSALS
from sai_loop.stats import arm_stats
from sai_loop.summary import Summary, Trial, parse_summary

from tests.helpers import FIXTURES, drive, read_json, read_yaml
from tests.summaries import ALL, trial
from tests.summaries import summary as summary_of
from tests.summaries import FIXTURES as SUMMARIES

BASE_HOLDOUT = [trial(task, attempt, 1.0, ALL) for task in ("hold-001", "hold-002") for attempt in (1, 2)]
SKILL = Path(__file__).resolve().parents[2]
CONTRACTS = (SKILL / "references" / "contracts.md").read_text(encoding="utf-8")
KEEP_RULE = (SKILL / "references" / "keep-rule.md").read_text(encoding="utf-8")

# The first 16 hex digits of the sha256 of each internal repository, package, customer or person's name: none may be
# written in this repository, which is shared outside NVIDIA, this test included.
INTERNAL = {"02ea116488120d88", "1ca7b47120998d24", "c4d3bdef611ebe3f", "4b25bd10760dd42c", "1db6f4ca3324cb37",
            "bbe4926ae6eae447", "9eae4a14ef0aa2f2", "bd5076468b045dee", "a72f7eb9e1171988", "976619b115febc0f",
            "81e5538af2cf4177", "fa159d3b67bc482f", "7f86eb55a4a5548b", "f5929f1247fdb250", "ee4a777c96f0542c",
            "9d91871a7d3987e2", "0e0c27086e25618b", "09b71d1f041967ef", "782e4d4ed73551c5"}


def section(text: str, heading: str) -> str:
    """The text under a heading, to the next heading of the same or a higher level."""
    level = len(heading) - len(heading.lstrip("#"))
    start = text.index(heading + "\n")
    rest = text[start + len(heading):]
    following = re.search(rf"\n#{{1,{level}}} ", rest)
    return rest[:following.start()] if following else rest


def documented(heading: str, text: str = CONTRACTS) -> set[str]:
    """The names in the first column of the tables directly under a heading (not under its subheadings), where a row starts
    with a name in backticks."""
    own = section(text, heading).split("\n### ")[0]
    return set(re.findall(r"^\| `([\w.#*/-]+)` \|", own, re.MULTILINE))


def blocks(heading: str, language: str, text: str = CONTRACTS) -> list[str]:
    return re.findall(rf"```{language}\n(.*?)```", section(text, heading), re.DOTALL)


# the commands, schemas and refusals

def test_contracts_names_every_command_and_how_it_exits():
    sub = next(a for a in cli_module._parser()._actions if isinstance(a, argparse._SubParsersAction))
    rows = dict(re.findall(r"^\| `([\w-]+)` \| (.*) \|$", section(CONTRACTS, "## Exit codes"), re.MULTILINE))
    assert set(rows) == set(sub.choices)
    for command in ("verify-frozen", "scan-diff", "compare", "controls"):
        assert "1" in rows[command]


def test_contracts_names_every_schema():
    schemas = {rules.SCHEMA, card_module.SCHEMA, scan.SCHEMA, rounds.DECISION_SCHEMA, rounds.HOLDOUT_SCHEMA, final.SCHEMA, traces.SCHEMA,
               workspace.JOURNAL_SCHEMA, controls.SCHEMA, "sai-loop/summary/1", "sai-loop/compare/2", "sai-loop/suite/1"}
    assert not [name for name in schemas if f"`{name}`" not in CONTRACTS]
    assert set(re.findall(r"`(sai-loop/[a-z]+/\d)`", CONTRACTS)) == schemas


def test_contracts_lists_every_refusal_and_no_other():
    listed = documented("## When the engine refuses")
    assert listed == set(REFUSALS), listed ^ set(REFUSALS)


def test_the_levers_and_their_surfaces_are_the_engines():
    rows = {}
    for lever, scope, surfaces in re.findall(r"^\| `(\w+)` \| ([\w-]+) \| (.*) \|$",
                                             section(CONTRACTS, "## Levers and their surfaces"), re.MULTILINE):
        rows[lever] = (scope, re.findall(r"`([^`]+)`", surfaces))
    assert rows == {lever: (rules.DEFAULT_SCOPE[lever], rules.DEFAULT_SURFACES[lever]) for lever in rules.LEVERS}


def test_the_scan_says_what_it_finds_and_what_it_cannot():
    text = " ".join((section(CONTRACTS, "## What scan-diff reports") + section(CONTRACTS, "## Limits")).split())
    for part in ("NFKC", "zero-width", "snake_case", "camelCase", "base64", "HTML entity", "solution/", "every task's `expected.json` holds",
                 "a paraphrase", "a translation", "homoglyph", "ROT13", "a clean scan is not proof"):
        assert part in text, part


def test_the_finding_kinds_are_the_engines():
    assert documented("## What scan-diff reports") == set(scan.FINDING_KINDS)


def test_the_limits_are_the_engines():
    limits = {"hypothesis": card_module.MAX_HYPOTHESIS, "change": card_module.MAX_CHANGE, "note": workspace.MAX_NOTE,
              "reason": workspace.MAX_REASON, "evidence ref": card_module.MAX_REF, "candidate name": card_module.MAX_NAME,
              "rounds": rules.MAX_ROUNDS, "candidates a round": rules.MAX_CANDIDATES,
              "words in a shingle": protect.SHINGLE, "id characters": protect.MIN_ID_CHARS,
              "expected-value characters": protect.MIN_EXPECTED_CHARS, "common shingle tasks": protect.COMMON_MIN_TASKS,
              "findings shown": scan.MAX_SHOWN, "files listed": LISTED, "label characters": summary.MAX_LABEL}
    rows = dict(re.findall(r"^\| ([a-z -]+) \| `([\d.]+)` \|", section(CONTRACTS, "## Limits"), re.MULTILINE))
    assert {name: float(value) for name, value in rows.items()} == {name: float(value) for name, value in limits.items()} | {
        "common shingle share": protect.COMMON_SHARE}


def test_contracts_says_the_rules_are_sealed_whole_and_rescope_is_the_one_way_to_change_three_fields():
    text = " ".join(section(CONTRACTS, "## rules.yaml").split())
    assert "frozen/rules.json" in text and "frozen/rules-history.jsonl" in text and "`rescope`" in text
    assert set(rules.SEALED) == {"schema", "created", "engine", "suite", "ethos", "agent", "tasks", "budget", "attempts",
                                 "keep_split", "alpha", "gain_alpha", "min_judged_tasks", "controls_floor", "change_scope",
                                 "surfaces", "keep_rule"}
    assert all(f"`{name}`" in text for name in rules.SEALED)
    assert "by hand" in text and "never" in text
    assert "The exceptions are `change_scope`, `surfaces` and `gain_alpha`, which the person who owns the run changes with `rescope`" in text


def test_the_documents_give_the_defaults_the_engine_has():
    assert rules.DEFAULT_ATTEMPTS == {"dev": 1, "test": 4, "holdout": 3}
    assert (rules.DEFAULT_ALPHA, rules.DEFAULT_GAIN_ALPHA, rules.MAX_GAIN_ALPHA) == (0.05, 0.10, 1.0)
    assert "1, 4 and 3 for dev, test and holdout" in " ".join(section(CONTRACTS, "## rules.yaml").split())
    assert "(4 on `test` by default)" in " ".join(KEEP_RULE.split())
    assert re.search(r"^\| `test` \|[^|]*\|[^|]*\| 4 \|$", section(KEEP_RULE, "## The splits and the attempts"), re.MULTILINE)
    text = " ".join(KEEP_RULE.split())
    assert "`alpha` is 0.05, `gain_alpha` is 0.10" in text and "`--gain-alpha 1` turns the gain test off" in text
    assert "`rescope --gain-alpha P --reason TEXT`" in text


# the records

def test_the_summary_fields_are_the_engines():
    assert documented("## The summary") - {"schema"} == {field.name for field in dataclasses.fields(Summary)}
    assert documented("### A trial") == {field.name for field in dataclasses.fields(Trial)}


def test_the_flipped_tasks_and_the_changed_checks_are_documented_field_by_field():
    from tests.test_keep_rule import arm
    from sai_loop.compare import compare_summaries
    base = {f"t{i:02d}": 2 for i in range(10)}
    lost_and_gained = {**base, "t00": 0, "t01": 3}
    result = compare_summaries(arm("b", {**base, "t09": 1}, 4), arm("c", lost_and_gained, 4))
    lost, gained = result.flipped["lost"][0], result.flipped["gained"][0]
    assert documented("### A flipped task") == set(lost) | set(gained)
    full, partial = {task: [True] * 4 for task in base}, {task: [True, True, True, False] for task in base}
    gained_check = compare_summaries(arm("b", base, 4, checks=partial), arm("c", base, 4, checks=full)).check_changes
    lost_check = compare_summaries(arm("b", base, 4, checks=full), arm("c", base, 4, checks=partial)).check_changes
    assert {item["direction"] for item in (*gained_check, *lost_check)} == {"gained", "lost"}
    assert documented("### A changed check") == {key for item in (*gained_check, *lost_check) for key in item}


def test_the_statistics_of_an_arm_are_the_engines():
    assert documented("### An arm's statistics") == set(arm_stats(()))


def test_the_agents_own_failures_are_harbors_error_policys():
    assert documented("### Void trials") == set(harbor.AGENT_OWN)


def test_the_void_rule_says_it_is_stricter_than_harbors_where_a_type_is_not_in_harbors_table():
    """Harbor 0.27.0's error policy keeps a reward valid, and retries, for a type its table does not list
    (UNKNOWN_ERROR_POLICY): the engine voids it instead, and both documents say that is their choice and not Harbor's."""
    for text in (section(CONTRACTS, "### Void trials"), harbor.__doc__):
        flat = " ".join(text.split())
        assert "UNKNOWN_ERROR_POLICY" in flat and "stricter than Harbor" in flat, flat[:80]
        assert "is the infrastructure's" not in flat and "as Harbor's error policy has it" not in flat
    assert "Harbor scores it, this engine voids it" in " ".join(Path(harbor.__file__).read_text(encoding="utf-8").split())


def test_the_summary_section_says_summarize_makes_the_summary_and_nothing_else_is_admitted():
    text = " ".join(section(CONTRACTS, "## The summary").split())
    assert "`sai-loop summarize <job>` makes one from a Harbor job" in text
    assert "will make" not in text and "A later" not in text
    assert "never reads a runner's job folder: any runner needs only to write this file" not in text
    assert "`compare` and `final` read this file and never a runner's job folder" in text and "(`summary-unregistered`)" in text


def test_the_summary_example_parses():
    example = json.loads(blocks("## The summary", "json")[0])
    parsed = parse_summary(example, "contracts.md")
    assert parsed.split == "test" and len(parsed.trials) >= 2 and any(trial.void for trial in parsed.trials)


def test_the_rules_example_loads(tmp_path):
    example = yaml.safe_load(blocks("## rules.yaml", "yaml")[0])
    (tmp_path / "rules.yaml").write_text(yaml.safe_dump(example), encoding="utf-8")
    loaded = rules.load_rules(tmp_path)
    assert loaded.rounds == 6 and loaded.change_scope["model"] == rules.APPROVAL and set(loaded.tasks) == set(rules.SPLITS)


def test_the_suite_example_lists_ids_the_engine_reads():
    example = json.loads(blocks("## suite.json", "json")[0])
    assert protect.suite_ids(example) and example["schema"] == "sai-loop/suite/1"
    assert json.loads((FIXTURES / "suite.json").read_text(encoding="utf-8"))["schema"] == "sai-loop/suite/1"


def test_each_record_documents_the_fields_the_engine_writes(loop, run, tmp_path, monkeypatch):
    drive(loop, run, tmp_path)                                   # which records the controls before it compares
    assert loop("accept", run, "--round=0", "--candidate=A").code == 0
    assert loop("holdout", run, "--early", "writing the docs test").code == 0
    assert loop("rescope", run, "--lever", "tool=no", "--reason", "writing the docs test").code == 0
    for name, trials in (("baseline", BASE_HOLDOUT), ("final", BASE_HOLDOUT)):
        (tmp_path / f"{name}.json").write_text(json.dumps(summary_of(name, trials, split="holdout")), encoding="utf-8")
    assert loop("final", run, f"--baseline={tmp_path / 'baseline.json'}", f"--final={tmp_path / 'final.json'}").code == 0
    from tests.compass_fakes import install_stub_uv
    from tests.harbor_jobs import write_job
    install_stub_uv(tmp_path, monkeypatch)
    job = write_job(tmp_path / "devjob", [{"task": "dev-001", "rewards": {"reward": 1}}])
    assert loop("traces", job, f"--out={tmp_path / 'bundle'}", "--endpoint-cleared", f"--run={run}").code == 0
    folder = run / "round-0"
    expected = {
        "### manifest.json": set(read_json(tmp_path / "bundle" / "manifest.json")),
        "## final.json": set(read_json(run / "final.json")),
        "## rules-history.jsonl": set(json.loads((run / "frozen" / "rules-history.jsonl").read_text(
            encoding="utf-8").splitlines()[-1])),
        "## rules.yaml": set(read_yaml(run / "rules.yaml")),
        "## card.yaml": set(read_yaml(folder / "candidates" / "A" / "card.yaml")),
        "## scan.json": set(read_json(folder / "candidates" / "A" / "scan.json")),
        "## compare-NAME.json": set(read_json(folder / "compare-A.json")),
        "## decision.json": set(read_json(folder / "decision.json")),
        "## controls.json": set(read_json(run / "controls.json")),
        "## holdout.json": set(read_json(run / "holdout.json")),
        "### A holdout read": set(read_json(run / "holdout.json")["reads"][0]),
    }
    for heading, fields in expected.items():
        assert documented(heading) == fields, (heading, documented(heading) ^ fields)


def test_the_documented_finding_fields_are_those_of_scan_json():
    assert documented("### A finding") == {"kind", "file", "line", "task", "detail"}


def test_contracts_says_how_the_conversion_is_kept_apart():
    text = " ".join(section(CONTRACTS, "## traces").split())
    for name in ("COMPASS_TELEMETRY_LANGSMITH_API_KEY", "LangSmith", "nemo-compass==0.2.2", "python -I -P", "uv venv",
                 "--require-hashes --no-deps --no-build", "compass_requirements.txt", "never imports Compass", "stdin", "dev",
                 "needs the run frozen"):
        assert name in text, name
    for name in traces.ENV_NAMES:
        assert f"`{name}`" in text, name
    for prefix in traces.ENV_PREFIXES:
        assert f"`{prefix}*`" in text, prefix
    for suffix in traces.ENV_SUFFIXES:
        assert f"`*{suffix}`" in text, suffix


# the experimenter

def test_contracts_says_what_the_experimenter_may_read():
    text = " ".join(section(CONTRACTS, "## Who reads what").split())
    for part in ("round-N/agent/", "the dev tasks", "ETHOS.md", "LOG.md"):
        assert part in text
    assert "never" in text and "rules.yaml" in text and "compare-NAME.md" in text


def test_contracts_says_plainly_what_the_ledger_is_not():
    text = " ".join(section(CONTRACTS, "## ledger.jsonl").split())
    for part in ("tamper-evident, not tamper-proof", "can write into the run's folder", "append a chained ledger entry",
                 "reseal the rules", "file permissions", "a sandbox", "not the engine", "`sai-loop brief`"):
        assert part in text, part
    assert "`accept` says how many times a candidate was compared (`compared N times`)" in text


def test_contracts_says_the_experimenters_settings_deny_the_tasks_folders_and_the_suite_and_the_steps_need_a_role():
    text = " ".join(section(CONTRACTS, "## Who reads what").split())
    for part in ("the folders of the dev, test and holdout tasks and the suite that `rules.yaml` names",
                 "`sai-loop accept`, `holdout` or `rescope` and before any command that carries a flag that stands for a person",
                 "`compare --again`", "each of those steps also needs `--by ROLE`", "which is recorded"):
        assert part in text, part


def test_contracts_says_how_the_controls_code_is_checked_and_copied_and_what_a_runner_keeps_of_the_options():
    text = " ".join(CONTRACTS.split())
    for part in ("`sai-loop controls-env <run> --out DIR`", "the sha256 the **frozen** test split's suite.json names", "`module_sha256`",
                 "`pool_sha256`", "mode 0700 and the files read-only", "`controls-code-changed`", "`controls-env-suite`",
                 "`controls-env-out`", "`controls-options`", "`agent_kwargs` (the names of the agent's kwargs, sorted, never a value",
                 "`import_path` (Harbor imports that class whatever the name says)", "reads each file once"):
        assert part in text, part
    exits = section(CONTRACTS, "## Exit codes")
    assert "| `controls-env` | 0 the verified copy of the controls' code was made; 2 refused" in exits


# the keep rule

def test_the_keep_rule_is_stated_as_the_engine_stores_it():
    assert " ".join(rules.KEEP_RULE_TEXT.split()) in " ".join(KEEP_RULE.split())


def test_the_keep_rule_reference_names_what_it_reports():
    for word in ("Wilson", "pass@k", "pass^k", "INCOMPLETE", "NO DECISION", "per-task", "median", "advisory", "stop rule"):
        assert word in KEEP_RULE, word


def test_the_keep_rule_says_what_an_unjudged_task_does():
    text = " ".join(KEEP_RULE.split())
    for part in ("behavior_unchecked", "unjudged: N tasks; read their replies", "confident wrong reply", "left out of"):
        assert part in text, part


def test_contracts_names_the_harbor_suite_and_its_flag():
    text = " ".join(section(CONTRACTS, "## suite.json").split())
    assert "sai-evalset/harbor-suite/1" in text and "behavior_unchecked" in text and "unjudged" in text


def test_the_worked_examples_are_what_compare_computes():
    rows = re.findall(r"^\| ([\w-]+) \| (\d+ vs \d+|-) \| (\d+ vs \d+|-) \| (KEEP|DROP|INCOMPLETE|NO DECISION) \|$",
                      section(KEEP_RULE, "## Worked examples"), re.MULTILINE)
    assert {name for name, *_ in rows} >= {"keep", "tie-more-checks", "tie-equal", "tie-fewer-checks", "fewer-passes",
                                           "regress-task", "regress-check", "void", "missing", "attempts-differ"}
    base = parse_summary(SUMMARIES["baseline"], "baseline")
    for name, passes, checks, verdict in rows:
        result = compare_summaries(base, parse_summary(SUMMARIES[name], name), alpha=0.05, min_judged=2, gain_alpha=1.0)
        assert result.decision == verdict, name
        if verdict in ("KEEP", "DROP"):
            assert passes == f"{result.candidate['passes']} vs {result.baseline['passes']}", name
            assert checks == f"{result.candidate['checks']} vs {result.baseline['checks']}", name


def power_rows():
    """The power table of keep-rule.md by attempts: the screen's +15, no-change and -10 columns, then the default rule's."""
    found = re.findall(r"^\| (\d) \| ([\d.]+) % \| ([\d.]+) % \| ([\d.]+) % \| ([\d.]+) % \| ([\d.]+) % \| ([\d.]+) % \|$",
                       section(KEEP_RULE, "## What a KEEP says"), re.MULTILINE)
    return {int(row[0]): tuple(float(cell) for cell in row[1:]) for row in found}


def test_the_power_table_is_the_simulations_and_the_engine_reads_its_gain_column():
    """The share of simulated comparisons the rule keeps (tests/power.py: 30 tasks, seeded), the screen alone and the default rule;
    the default rule's +15 point column is what `init` and `status` read (sai_loop/power.py)."""
    from sai_loop import power
    from tests.power import RUNS, keep_rates
    rows = power_rows()
    assert set(rows) == set(RUNS) == {1, 2, 3, 4, 5, 6, 7, 8}
    for attempts, runs in RUNS.items():
        cells = [keep_rates(delta, attempts, runs) for delta in (0.15, 0.0, -0.10)]
        measured = tuple(float(f"{cell[rule] * 100:.1f}") for rule in ("screen", "default") for cell in cells)
        assert rows[attempts] == measured, attempts
    assert power.GAIN_KEPT == {attempts: round(row[3] / 100, 3) for attempts, row in rows.items()}


def grid_rows():
    """The grid of keep-rule.md by judged test tasks: the default rule's share kept for a real gain of 15 points at one to eight
    attempts."""
    found = re.findall(r"^\| (\d+) \| ((?:[\d.]+ % \| ){7}[\d.]+ %) \|$", section(KEEP_RULE, "## What a KEEP says"), re.MULTILINE)
    return {int(tasks): tuple(float(cell.removesuffix(" %")) for cell in cells.split(" | ")) for tasks, cells in found}


def test_the_grid_of_the_keep_rule_is_the_engines_own_and_the_engine_reads_it():
    """init and status read the chance for the run's own judged test tasks and attempts: the 30-task table's default column above
    for 30 tasks, and this grid (sai_loop/power.py's GRID, which the tests hold to its seeded simulation) for the other sizes."""
    from sai_loop import power
    rows = grid_rows()
    assert tuple(rows) == power.GRID_TASKS
    for tasks, shares in rows.items():
        assert shares == tuple(float(f"{power.GRID[(tasks, attempts)] * 100:.1f}") for attempts in range(1, 9)), tasks
    text = " ".join(section(KEEP_RULE, "## What a KEEP says").split())
    for part in ("judged test tasks", "the tasks in the table's proportions", "more tasks can keep a real gain less often at many attempts",
                 "no correction for how many there are", "simulates the others", "off the grid"):
        assert part in text, part


def test_what_the_keep_rule_says_of_its_table_is_what_the_table_says():
    rows = power_rows()
    text = " ".join(section(KEEP_RULE, "## What a KEEP says").split())
    assert all(40 <= row[1] <= 50 for row in rows.values()) and "about as often as a coin lands heads" in text
    assert all(3 <= row[4] <= 5.5 for row in rows.values()) and "does nothing 3 to 5 % of the time" in text
    assert [attempts for attempts, row in rows.items() if row[3] >= 80] == [4, 5, 6, 7, 8]
    assert "kept at least four times in five from four attempts (87.8 %)" in text and rows[4][3] == 87.8
    assert max(row[5] for row in rows.values()) <= 0.2 and "a loss at most 0.2 % of the time" in text
    for part in ("the gain test is what tells the first two apart", "conservative", "the same tasks", "the best case in four ways",
                 "the same on every task", "hypothesis that survived one measurement", "holdout"):
        assert part in text, part
    assert "`init` and `status` read it for the run's own judged test tasks" in text


def test_the_keep_rule_says_why_a_keep_needs_a_gain_and_how_much_the_test_can_show():
    from sai_loop.stats import fisher_less
    text = " ".join(section(KEEP_RULE, "## Why a KEEP needs a gain").split())
    for part in ("evidence of a gain", "`improvement_p`", "`gain_alpha`, 0.10 by default", "a tie in passes shows no gain",
                 "`underpowered` note", "judged test tasks and attempts", "at 30 tasks, at one, two or three attempts"):
        assert part.lower() in text.lower(), part

    def least(trials, base):
        """The fewest passes more than `base` that a side of `trials` trials needs for the gain test at 0.10."""
        return next(more for more in range(1, trials - base + 1) if fisher_less(base, trials, base + more, trials) < 0.10)

    assert (least(120, 60), least(60, 30)) == (11, 8)
    assert "(120 trials a side) a candidate must pass 11 more trials than a baseline that passes half of them (9 points)" in text
    assert "(60 trials a side) 8 more (13 points)" in text
    assert f"10 passes against 20 is p = {fisher_less(10, 40, 20, 40):.2g}" in text
    assert f"20 against 23 is p = {fisher_less(20, 40, 23, 40):.2g}" in text


def test_the_keep_rule_says_what_it_does_not_catch_and_the_two_residuals_are_true():
    from sai_loop.stats import fisher_less, significant_drop
    text = " ".join(section(KEEP_RULE, "## What the rule does not catch").split())
    assert [(b, c) for b in range(5) for c in range(b) if significant_drop(c, 4, b, 4, 0.05)[1]] == [(4, 0)]
    assert "a follow-up, not yet run by anything here" not in text
    for part in ("always abstains", "a baseline that fails every answerable task", "a degenerate-strategy control",
                 "`sai-loop controls`", "GAMEABLE", "an agent that cites a handful of provisions", "oracle and nop",
                 "at four attempts only a task that goes from 4 of 4 to 0 of 4 blocks",
                 f"4 of 4 to 1 of 4 is p = {fisher_less(1, 4, 4, 4):.2g}", f"4 of 4 to 0 of 4 is p = {fisher_less(0, 4, 4, 4):.2g}",
                 "listed for the person"):
        assert part in text, part


def test_the_keep_rule_reference_has_a_section_on_the_controls_and_the_engine_has_its_defaults():
    assert (rules.DEFAULT_CONTROLS_FLOOR, rules.MAX_CONTROLS_FLOOR) == (0.10, 0.5)
    text = " ".join(section(KEEP_RULE, "## The controls").split())
    for part in ("oracle", "nop", "abstain", "echo", "cite-all", "`sai-loop controls`", "`controls.json`", "`controls_floor`",
                 "10 %", "judged tasks", "as large a share as the baseline", "NO DECISION", "controls owed", "suite gameable",
                 "`--without-controls`", "fix the eval with the experts", "start a new run", "never by editing", "unjudged",
                 "one attempt", "does not catch"):
        assert part in text, part
    assert "`controls_floor` is 0.10" in " ".join(KEEP_RULE.split())


def test_the_keep_rule_records_the_decisions_behind_the_gain_test_the_level_and_the_attempts():
    text = " ".join(section(KEEP_RULE, "## Decisions on record").split())
    for part in ("2026-11-29, the controls", "`sai-loop controls`", "`controls_floor`",
                 "2026-11-29, the gain", "The gain test is the default", "`improvement_p` below `gain_alpha` (0.10)",
                 "`rescope` may change it", "1 turns the test off", "2026-11-29, the attempts", "`test` has four attempts by default",
                 "it had two", "`holdout` keeps three and `dev` one", "`underpowered` note", "2026-11-28, the drops", "Left open"):
        assert part in text, part


def test_under_the_default_gain_test_no_worked_example_is_kept_and_the_text_says_so():
    from sai_loop.stats import fisher_less
    base = parse_summary(SUMMARIES["baseline"], "baseline")
    text = " ".join(section(KEEP_RULE, "## Worked examples").split())
    for name in ("keep", "tie-more-checks", "regress-task", "regress-check"):
        result = compare_summaries(base, parse_summary(SUMMARIES[name], name), alpha=0.05, min_judged=2)
        assert result.decision == "DROP" and result.gain_shown is not True, name
        screen = compare_summaries(base, parse_summary(SUMMARIES[name], name), alpha=0.05, min_judged=2, gain_alpha=1.0)
        assert screen.decision == "KEEP", name
    assert fisher_less(3, 6, 4, 6) == 0.5 and "4 passes against 3 of 6 trials is p = 0.5" in text
    assert "`gain_alpha` 1" in text and "(`tie-more-checks` is a KEEP only with the test off)" in text


def test_the_keep_rule_explains_why_a_drop_must_be_significant():
    text = " ".join(section(KEEP_RULE, "## Why a drop must be significant to block").split())
    for part in ("1.2 %", "86 %", "Fisher", "alpha", "p = 1/6", "exactly 0.05", "1/70", "flipped", "33 tests", "no correction"):
        assert part in text, part


def test_the_source_of_the_rule_is_cited_with_the_day_it_was_read():
    assert "github.com/NVIDIA/nemoclaw-community" in KEEP_RULE
    assert re.search(r"\b2026-11-27\b", KEEP_RULE)


# no internal name

def test_no_internal_name_in_the_skill():
    found = []
    for path in SKILL.rglob("*"):
        if not path.is_file() or {".venv", "__pycache__", ".pytest_cache", "htmlcov"} & set(path.parts):
            continue
        for token in re.findall(r"[a-z0-9]+", path.read_text(encoding="utf-8", errors="ignore").lower()):
            if hashlib.sha256(token.encode()).hexdigest()[:16] in INTERNAL:
                found.append(str(path.relative_to(SKILL)))
    assert not found, sorted(set(found))
