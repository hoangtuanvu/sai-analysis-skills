"""card: the dataset card, which states the gate and says what the set holds, where it came from and who keeps it.
The golden card is of a small synthetic set (UPDATE_GOLDEN=1 writes it again, to be read before it is committed)."""

import os
from datetime import date
from pathlib import Path

import yaml
from sai_evalset.card import card
from sai_evalset.workspace import Workspace

from tests.legal import PLANTED
from tests.plans import plan_data, qa_draft
from tests.traces import cli

TODAY = date(2099, 6, 1)
ENV = {**os.environ, "SAI_TODAY": "2099-06-01"}
GOLDEN = Path(__file__).parent / "fixtures" / "card" / "small.md"
STATUS = "id,version_from,effective_from,effective_to,status,replaced_by\n31/2099/QH99,2099-01-01,2099-01-01,,in_force,\n"


def small_set(tmp_path, *, notes=None, **plan_changes):
    ws = Workspace.create(tmp_path / "set", pack="vn-legal", label="Small synthetic set", seed=7, today=TODAY)
    (ws.root / "plan.yaml").write_text(yaml.safe_dump(plan_data(**plan_changes), allow_unicode=True), encoding="utf-8")
    cases = [qa_draft(), qa_draft(case_id="qa-land-0002", question="Tách thửa đất cần gì?", persona="lawyer",
                                  notes=notes)]
    (ws.root / "cases" / "qa.yaml").write_text(yaml.safe_dump(cases, allow_unicode=True), encoding="utf-8")
    (tmp_path / "status.csv").write_text(STATUS, encoding="utf-8")
    assert cli("inputs", ws.root, tmp_path / "status.csv", "--kind", "status", env=ENV).returncode == 0
    return Workspace.open(ws.root)


def test_card_matches_golden(tmp_path):
    markdown, data = card(small_set(tmp_path), today=TODAY)
    if os.environ.get("UPDATE_GOLDEN") == "1":
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(markdown.read_text(encoding="utf-8"), encoding="utf-8")
    assert markdown.read_text(encoding="utf-8") == GOLDEN.read_text(encoding="utf-8")
    assert data.is_file()


def test_card_states_gate_status(tmp_path):
    markdown, _ = card(small_set(tmp_path), today=TODAY)
    lines = markdown.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "# Small synthetic set" and lines[2].startswith("Gate: not passed (")
    headings = [line for line in lines if line.startswith("## ")]
    assert headings == ["## Coverage against the plan", "## Motivation", "## Composition", "## Collection",
                        "## Labelling", "## Uses", "## Distribution", "## Maintenance"]


def test_card_reads_not_stated(tmp_path):
    ws = small_set(tmp_path)
    data = yaml.safe_load((ws.root / "plan.yaml").read_text(encoding="utf-8"))
    del data["uses"]
    (ws.root / "plan.yaml").write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    text = card(Workspace.open(ws.root), today=TODAY)[0].read_text(encoding="utf-8")
    assert "## Uses\n\nnot stated in the plan" in text


def test_card_quotes_what_each_source_is_for(tmp_path):
    ws = small_set(tmp_path, sources=[{"id": "S1", "use": "the team's questions"}, "S2: the law's versions"])
    text = card(ws, today=TODAY)[0].read_text(encoding="utf-8")
    collection = text.split("## Collection")[1].split("## Labelling")[0]
    assert "\n- id: S1; use: the team's questions\n- S2: the law's versions\n" in collection


def test_card_holds_no_planted_values(tmp_path):
    ws = small_set(tmp_path, notes=f"Gọi {PLANTED['phone']}", purpose=f"Hỏi {PLANTED['name']} trước.")
    markdown, data = card(ws, today=TODAY)
    for path in (markdown, data):
        text = path.read_text(encoding="utf-8")
        assert not [value for value in PLANTED.values() if value in text], path.name
