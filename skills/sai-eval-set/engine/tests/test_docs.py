"""The skill's text, held to the engine.

SKILL.md names every command the parser has (and none it hasn't), quotes the limits as the engine holds them, and has its
consent step. The references list every rule and quote the sizes the stats give. Their YAML examples pass build and check
with no schema, build, plan or pack-grammar problem.
"""

import argparse
import hashlib
import re
from datetime import date
from pathlib import Path

import yaml
from sai_evalset.check import check
from sai_evalset.cli import _parser
from sai_evalset.limits import ANSWER_MAX_CHARS, MAX_TRACES_DEFAULT, MAX_VERBATIM_USER_CHARS, PAGE_SIZE
from sai_evalset.rules import RULES
from sai_evalset.workspace import Workspace

SKILL = Path(__file__).resolve().parents[2]
TEXT = (SKILL / "SKILL.md").read_text(encoding="utf-8")
CASES = (SKILL / "references" / "cases.md").read_text(encoding="utf-8")
PLAN = (SKILL / "references" / "plan.md").read_text(encoding="utf-8")
PACK = (SKILL / "references" / "packs" / "vn-legal.md").read_text(encoding="utf-8")
BLOCK = re.compile(r"```yaml\n(.*?)```", re.DOTALL)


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
    words = TEXT + CASES + PLAN
    for value in (MAX_VERBATIM_USER_CHARS, PAGE_SIZE, ANSWER_MAX_CHARS, MAX_TRACES_DEFAULT):
        assert f"{value:,}" in words or str(value) in words, value


def test_stats_numbers_in_plan_md():
    assert all(re.search(rf"\b{n}\b", PLAN) for n in (62, 246, 116, 312, 88, 196))


def test_every_rule_id_listed():
    missing = [rule for rule in RULES if rule not in CASES and rule not in PACK]
    assert not missing, missing


def test_rule_tables_say_what_the_registry_says():
    rows = {m.group(1): (m.group(2), m.group(3).replace("`", "")) for m in
            re.finditer(r"^\| ([A-Z]+-[\w-]+) \| (\w+) \| (.*) \|$", CASES + PACK, re.MULTILINE)}
    wrong = [rule.id for rule in RULES.values() if rows.get(rule.id) != (rule.severity, rule.text.replace("`", ""))]
    assert not wrong, wrong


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
    cases = [block for block in BLOCK.findall(CASES) if block.startswith("- case_id:")]
    assert cases
    ws = Workspace.create(tmp_path / "set", pack="vn-legal", label="References", seed=7, today=date(2099, 6, 1))
    (ws.root / "plan.yaml").write_text(plan, encoding="utf-8")
    for n, block in enumerate(cases, 1):
        (ws.root / "cases" / f"ref-{n}.yaml").write_text(block, encoding="utf-8")
    model = ("VN-ref-grammar", "VN-not-canonical", "VN-as-of-missing", "VN-pin-after-as-of",
             "VN-required-forbidden-overlap")
    found = [p for p in check(ws, today=date(2099, 6, 1)).problems
             if p.rule.startswith(("SCH-", "BLD-", "PLN-")) or p.rule in model]
    assert not found, found
