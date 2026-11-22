"""card: the dataset card, which states the gate and says what the set holds, where it came from, how it was labelled
and who keeps it. The golden card is of a small synthetic set, split and labelled (UPDATE_GOLDEN=1 writes it again, to
be read before it is committed). Every case and label here is made up, and the laws fictional (…/2099)."""

import json
import os
from collections import Counter
from datetime import date
from pathlib import Path

import yaml
from sai_evalset.card import card, results
from sai_evalset.labels import read_events
from sai_evalset.mine import mine
from sai_evalset.model import validate_plan
from sai_evalset.packs import get_pack
from sai_evalset.workspace import Workspace

from tests.flows import STATUS, labelled_set, make_set, mixed, split_set
from tests.legal import PLANTED, legal_trace
from tests.plans import plan_data, qa_draft

TODAY = date(2099, 6, 1)
GOLDEN = Path(__file__).parent / "fixtures" / "card" / "small.md"
ALL_TEST = {"dev": 0.0, "test": 1.0, "holdout": 0.0}
TWICE = {**plan_data()["labelling"], "double_share": 1.0}
SLICES = {"reported": ["unaccented"], "tracked": ["colloquial"]}
FAKE = qa_draft(case_id="qa-fake-0003", negative="fake_doc", question="Nghị định 77/2099/ND-CP quy định gì?",
                expected={"behavior": "abstain", "premise": "false", "evidence": {"forbidden": ["77/2099/NĐ-CP"]},
                          "reference_answer": "Không có nghị định này."})
DOC = {"ref": "src:user-docs:ket-luan-01", "role": "selected", "name": "Kết luận số 01 năm 2099.pdf"}


def small_set(tmp_path, *, notes=None, **plan_changes):
    """Three cases (two answers on one article, a fake document to abstain on), split into test and labelled twice,
    blind, by L1 and L2, who accept every draft."""
    cases = [qa_draft(), qa_draft(case_id="qa-land-0002", question="Tách thửa đất cần gì?", persona="lawyer",
                                  notes=notes), FAKE]
    plan_changes = {"splits": ALL_TEST, "labelling": TWICE, "slices": SLICES, **plan_changes}
    return labelled_set(tmp_path, cases, label="Small synthetic set", status=STATUS, modified=TODAY, **plan_changes)


def text_of(ws):
    return card(Workspace.open(ws.root), today=TODAY)[0].read_text(encoding="utf-8")


def test_card_matches_golden(tmp_path):
    markdown, data = card(small_set(tmp_path), today=TODAY)
    if os.environ.get("UPDATE_GOLDEN") == "1":
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(markdown.read_text(encoding="utf-8"), encoding="utf-8")
    assert markdown.read_text(encoding="utf-8") == GOLDEN.read_text(encoding="utf-8")
    assert data.is_file()


def test_card_states_gate_status(tmp_path):
    lines = text_of(small_set(tmp_path)).splitlines()
    assert lines[0] == "# Small synthetic set" and lines[2].startswith("Gate: not passed (")
    headings = [line for line in lines if line.startswith("## ")]
    assert headings == ["## Coverage against the plan", "## Motivation", "## Composition", "## Collection",
                        "## Labelling", "## Results you can read off it", "## Uses", "## Distribution",
                        "## Maintenance"]


def test_card_reads_not_stated(tmp_path):
    ws = small_set(tmp_path)
    data = yaml.safe_load((ws.root / "plan.yaml").read_text(encoding="utf-8"))
    del data["uses"]
    (ws.root / "plan.yaml").write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    text = text_of(ws)
    assert "## Uses\n\nnot stated in the plan" in text and "Holdout custody: not stated in the plan." in text


def test_card_quotes_what_each_source_is_for(tmp_path):
    ws = small_set(tmp_path, sources=[{"id": "S1", "use": "the team's questions"}, "S2: the law's versions"])
    collection = text_of(ws).split("## Collection")[1].split("## Labelling")[0]
    assert "\n- id: S1; use: the team's questions\n- S2: the law's versions\n" in collection


def test_card_reports_agreement_and_rates(tmp_path):
    ws = labelled_set(tmp_path, mixed(2), splits=ALL_TEST, labelling=TWICE)
    taken = Counter(event["action"] for event in read_events(ws) if event["labeller"] == "L1"
                    and event["kind"] == "label" and event["item"] not in ("case", "comment"))
    assert set(taken) == {"accept", "write"}                     # accepted where the drafts show, written where blind
    share = round(100 * taken["accept"] / sum(taken.values()))
    text = text_of(ws)
    assert "κ 1.00" in text and \
        f"L1: accept {taken['accept']} ({share}%), edit 0 (0%), write {taken['write']} ({100 - share}%)" in text


def test_card_counts_attrition_per_slice(tmp_path):
    plain = qa_draft(case_id="qa-plain-0005", question="Thu tuc tach thua dat can giay to gi?")   # typed without accents
    ws = labelled_set(tmp_path, mixed(4) + [plain], retire=["qa-plain-0005"], splits=ALL_TEST, labelling=TWICE)
    assert "unaccented: retire 1" in text_of(ws)


def test_card_collection_dates_masks_and_clean_share(tmp_path):
    ws = make_set(tmp_path, [], status=None)
    traces = []
    for n, day in enumerate(range(5, 13)):
        trace = legal_trace(trace_id=f"m-{n}", session=f"session-{n}", answer="Đáp.",
                            user=f"Gửi {PLANTED['name']}: hỏi về đất?" if n == 0 else f"Câu hỏi số {n} về đất đai?")
        traces.append({**trace, "timestamp": f"2099-03-{day:02d}T03:00:00.000Z"})    # asked on that day, in Hanoi
    (tmp_path / "t.json").write_text(json.dumps(traces, ensure_ascii=False), encoding="utf-8")
    mine(ws, [tmp_path / "t.json"])
    text = text_of(ws)
    assert "asked 2099-03-05 to 2099-03-12" in text and "masked name 1" in text and "clean 7 of 8" in text
    assert PLANTED["name"] not in text


def test_card_wilson_and_paired_n():
    plan = validate_plan(plan_data(kinds=["qa", "retrieval", "conversation"]), pack=get_pack("vn-legal"))[0]
    cases = [{"case_id": f"qa-{n:02d}", "kind": "qa", "eligible": True, "slices": ["unaccented"]} for n in range(59)]
    cases += [{"case_id": f"conv-{n}", "kind": "conversation", "eligible": True, "slices": ["unaccented"],
               "inherits": f"qa-{n:02d}"} for n in range(3)]
    lines, rows = results(plan, cases)
    assert any("unaccented: ±9.8 points at n 62" in line and "paired n 3" in line for line in lines), lines
    assert rows == [{"slice": "unaccented", "eligible": 62, "halfwidth_pp": 9.8, "paired_n": 3}]


def test_card_counts_cases_with_documents(tmp_path):
    ws = split_set(tmp_path, [qa_draft(documents=[dict(DOC)]),
                              qa_draft(case_id="qa-land-0002", question="Tách thửa đất cần gì?")])
    assert "Cases that carry documents: 1." in text_of(ws)


def test_card_holds_no_planted_values(tmp_path):
    ws = small_set(tmp_path, notes=f"Gọi {PLANTED['phone']}", purpose=f"Hỏi {PLANTED['name']} trước.")
    markdown, data = card(ws, today=TODAY)
    for path in (markdown, data):
        text = path.read_text(encoding="utf-8")
        assert not [value for value in PLANTED.values() if value in text], path.name
