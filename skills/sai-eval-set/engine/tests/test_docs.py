"""The skill's text, held to the engine.

SKILL.md names every command the parser has (and none it hasn't), quotes the limits as the engine holds them, and has its
consent step. The checklist lists every rule and refusal; sheets.md the tabs' columns; the labelling guide the fields a
sheet fills in; the references the sizes the stats give, and each public source with its URL and the day it was read.
Their YAML examples pass build and check with no schema, build, conversation, plan or pack-grammar problem.
"""

import argparse
import hashlib
import re
from datetime import date
from pathlib import Path

import yaml
from sai_evalset.check import check
from sai_evalset.cli import _parser
from sai_evalset.limits import (ANSWER_MAX_CHARS, CELL_MAX_CHARS, EVIDENCE_BLANK_ROWS, HISTORY_KEY_MIN_WORDS,
                                LANGFUSE_ID_MAX, MAX_TRACES_DEFAULT, MAX_VERBATIM_USER_CHARS, MIN_PAIRS, PAGE_SIZE,
                                TOOL_RESULT_MAX_CHARS)
from sai_evalset.packs.vn_legal.negatives import EXPECTED
from sai_evalset.refusals import REFUSALS
from sai_evalset.rules import RULES
from sai_evalset.sheets import COLUMNS, GUIDE_FIELDS
from sai_evalset.workspace import Workspace

SKILL = Path(__file__).resolve().parents[2]
TEXT = (SKILL / "SKILL.md").read_text(encoding="utf-8")
CASES = (SKILL / "references" / "cases.md").read_text(encoding="utf-8")
PLAN = (SKILL / "references" / "plan.md").read_text(encoding="utf-8")
PACK = (SKILL / "references" / "packs" / "vn-legal.md").read_text(encoding="utf-8")
CHECKLIST, SHEETS, EXPORTS, GUIDE = (SKILL / "references" / name for name in
                                     ("checklist.md", "sheets.md", "exports.md", "labelling-guide.md"))
BLOCK = re.compile(r"```yaml\n(.*?)```", re.DOTALL)
RULE_ROW = re.compile(r"^\| ([A-Z]+-[\w-]+) \| (\w+) \| (.*) \|$", re.MULTILINE)
DATED = re.compile(r"\b20\d\d-\d\d-\d\d\b")


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def section(text: str, heading: str) -> str:
    start = text.index(heading + "\n")
    rest = text[start + len(heading):]
    following = re.search(r"\n## ", rest)
    return rest[:following.start()] if following else rest


def test_frontmatter():
    front = yaml.safe_load(TEXT.split("---")[1])
    assert front["name"] == "sai-eval-set" and front["description"].startswith("Use when")


def test_commands_section_matches_parser():
    sub = next(a for a in _parser()._actions if isinstance(a, argparse._SubParsersAction))
    named = set(re.findall(r"^- `(\w+)", section(TEXT, "## The commands"), re.MULTILINE))
    assert named == set(sub.choices)


def test_limits_quoted():
    words = TEXT + CASES + PLAN + PACK + read(SHEETS) + read(CHECKLIST) + read(EXPORTS)
    for value in (MAX_VERBATIM_USER_CHARS, PAGE_SIZE, ANSWER_MAX_CHARS, MAX_TRACES_DEFAULT, TOOL_RESULT_MAX_CHARS,
                  CELL_MAX_CHARS, EVIDENCE_BLANK_ROWS, HISTORY_KEY_MIN_WORDS, MIN_PAIRS, LANGFUSE_ID_MAX):
        assert f"{value:,}" in words or str(value) in words, value
    # a command is typed as written: argparse refuses "5,000", so SKILL.md never puts a thousands comma in one
    assert f"--max-traces {MAX_TRACES_DEFAULT}" in TEXT
    commands = re.findall(r"`([^`\n]+)`", TEXT)
    assert not [c for c in commands if re.search(r"\d,\d{3}", c)], commands


def test_steps_zero_to_eleven():
    assert re.findall(r"^## (\d+)\. ", TEXT, re.MULTILINE) == [str(n) for n in range(12)]


def test_skill_answers_the_open_points():
    """What Part 1's fresh agents asked: id_pattern's match, each negative's expected values, the path from draft to
    eligible, and who confirms a conversation's history."""
    for words in ("whole match", "packs/vn-legal.md", "From draft to eligible", "history_neutral"):
        assert words in TEXT, words


def test_stats_numbers_in_plan_md():
    assert all(re.search(rf"\b{n}\b", PLAN) for n in (62, 246, 116, 312, 88, 196))


def test_checklist_lists_every_rule():
    """Every rule's row, as the registry says it, in checklist.md alone: cases.md and vn-legal.md link to it."""
    rows = {m.group(1): (m.group(2), m.group(3).replace("`", "")) for m in RULE_ROW.finditer(read(CHECKLIST))}
    wrong = [rule.id for rule in RULES.values() if rows.get(rule.id) != (rule.severity, rule.text.replace("`", ""))]
    assert not wrong and set(rows) == set(RULES), wrong or set(rows) - set(RULES)
    assert not RULE_ROW.search(CASES) and not RULE_ROW.search(PACK)


def test_checklist_lists_every_refusal():
    refusals = section(read(CHECKLIST), "## When the engine refuses")
    assert not [key for key in REFUSALS if f"`{key}`" not in refusals]


def test_sheets_md_columns_match_the_engine():
    lines = read(SHEETS).splitlines()
    for tab, columns in COLUMNS.items():
        line = next((line for line in lines if line.startswith(f"- **{tab}:**")), "")
        assert re.findall(r"`([^`]+)`", line) == list(columns), tab


def test_guide_placeholders_match():
    assert set(re.findall(r"\{(\w+)\}", read(GUIDE))) == set(GUIDE_FIELDS)


def test_sources_are_cited_with_dates():
    """Each public source a reference rests on: its URL and the day it was read, on the line that cites it."""
    cited = {CHECKLIST: ("arXiv:1803.09010", "arXiv:2411.00640", "arXiv:2505.06120", "10.1177/001316446002000104"),
             EXPORTS: ("langfuse.com", "docs.nvidia.com", "NVIDIA-AI-Blueprints/rag"),
             SHEETS: ("CSV_Injection", "openpyxl.readthedocs.io"),
             SKILL / "references" / "packs" / "vn-legal.md": ("13/2023/NĐ-CP",)}
    for path, keys in cited.items():
        lines = read(path).splitlines()
        missing = [key for key in keys if not any(key in line and "https://" in line and DATED.search(line)
                                                  for line in lines)]
        assert not missing, (path.name, missing)


def test_negative_table_says_what_each_kind_expects():
    for kind, spec in EXPECTED.items():
        row = next(line for line in PACK.splitlines() if line.startswith(f"| `{kind}` |"))
        assert all(f"`{behavior}`" in row for behavior in spec["behaviors"]), kind
        assert f"premise `{spec['premise']}`" in row, kind


def test_duplicate_ids_are_scoped_as_build_holds_them():
    assert "a case's in the set, or a rubric item's or a check's in its case" in RULES["SCH-duplicate-id"].text


# The first 16 hex digits of the sha256 of each internal repository, package or commit name: this repository is shared
# outside NVIDIA, so none may be written in it, this test included.
INTERNAL = {"02ea116488120d88", "1ca7b47120998d24", "c4d3bdef611ebe3f", "4b25bd10760dd42c", "1db6f4ca3324cb37",
            "bbe4926ae6eae447", "9eae4a14ef0aa2f2"}


def test_no_internal_name_in_the_skill_or_its_example():
    found = []
    for root in (SKILL, SKILL.parents[1] / "examples" / "legal-agent"):
        for path in root.rglob("*"):
            if not path.is_file() or {".venv", "__pycache__", ".pytest_cache"} & set(path.parts):
                continue
            for token in re.findall(r"[\w.-]+", path.read_text(encoding="utf-8", errors="ignore").lower()):
                if hashlib.sha256(token.strip(".").encode()).hexdigest()[:16] in INTERNAL:
                    found.append(str(path.relative_to(root)))
    assert not found, sorted(set(found))


def test_consent_section():
    """The engine sends nothing anywhere, but what it prints reaches the agent's model: consent says so."""
    consent = " ".join(section(TEXT, "## 0. Say it once").split())
    assert "Continue only" in consent
    assert "nothing leaves" not in consent and "the model" in consent


def test_reference_examples_pass(tmp_path):
    plan = next(block for block in BLOCK.findall(PLAN) if block.startswith("plan: 1"))
    cases = [block for block in BLOCK.findall(CASES + read(SHEETS)) if block.startswith("- case_id:")]
    kinds = {match for block in cases for match in re.findall(r"^  kind: (\w+)", block, re.MULTILINE)}
    assert {"qa", "retrieval", "conversation"} <= kinds and any("documents:" in block for block in cases) and \
        any("variant_of:" in block for block in cases)
    ws = Workspace.create(tmp_path / "set", pack="vn-legal", label="References", seed=7, today=date(2099, 6, 1))
    (ws.root / "plan.yaml").write_text(plan, encoding="utf-8")
    for n, block in enumerate(cases, 1):
        (ws.root / "cases" / f"ref-{n}.yaml").write_text(block, encoding="utf-8")
    model = ("VN-ref-grammar", "VN-not-canonical", "VN-as-of-missing", "VN-pin-after-as-of",
             "VN-required-forbidden-overlap")
    found = [p for p in check(ws, today=date(2099, 6, 1)).problems
             if p.rule.startswith(("SCH-", "BLD-", "CNV-", "PLN-")) or p.rule in model]
    assert not found, found


README, CONTRIBUTING = (SKILL.parents[1] / name for name in ("README.md", "CONTRIBUTING.md"))


def test_readme_row_names_the_skill_and_its_gate():
    row = next((line for line in read(README).splitlines() if line.startswith("| [`sai-eval-set`]")), "")
    assert "(skills/sai-eval-set/SKILL.md)" in row and "`check` reports 0 errors" in row, row


def test_readme_positions_the_tools():
    """The skill prepares and gates the data; the tools around it write, run or generate, each linked to its page."""
    text = read(README)
    for name in ("NeMo Eval Author", "NeMo Helix", "rag-eval", "Data Designer"):
        assert any(name in line and "https://" in line for line in text.splitlines()), name
    assert "never a dependency" in " ".join(text.split())


def test_contributing_says_how_to_add_a_pack():
    from sai_evalset.packs import Pack
    pack = section(read(CONTRIBUTING), "### Add a domain pack")
    methods = [name for name, value in vars(Pack).items() if callable(value) and not name.startswith("_")]
    assert methods and not [name for name in methods if f"`{name}`" not in pack], methods
    assert all(word in pack for word in ("references/packs/", "`PACKS`", "`get_pack`", "synthetic"))
    assert "COPIED.md" in read(CONTRIBUTING) and "skills/sai-eval-set/engine" in read(CONTRIBUTING)
