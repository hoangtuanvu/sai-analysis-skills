"""sheet: the XLSX label and confirm sheets, one per labeller, each row bound to the case it shows. Every case here is
made up, and the laws fictional (…/2099)."""

import json
import zipfile

import openpyxl
import pytest
from sai_evalset.build import build
from sai_evalset.candidates import load_candidates
from sai_evalset.mine import mine
from sai_evalset.refusals import Refusal
from sai_evalset.sheets import issue
from sai_evalset.split import split
from sai_evalset.workspace import Workspace

from tests.flows import ENV, make_set, split_set, write_cases
from tests.legal import PLANTED, leaked, legal_trace
from tests.plans import qa_draft
from tests.traces import cli
from tests.xlsx import cells, dump

DOC = {"ref": "src:user-docs:ket-luan-01", "role": "selected", "name": "Kết luận số 01 năm 2099.pdf"}
CORPUS = "ref,corpus_id,name\nsrc:user-docs:ket-luan-01,u-01,Kết luận số 01 năm 2099.pdf\n"
ALL_TEST = {"dev": 0.0, "test": 1.0, "holdout": 0.0}
WITH_CONVERSATIONS = ["qa", "retrieval", "conversation"]


def twenty():
    """20 qa cases, 4 on each of 5 articles: split into 8 dev, 8 test and 4 holdout."""
    return [qa_draft(case_id=f"qa-d{a}-{i:02d}", question=f"Câu hỏi {i} về Điều {a}?",
                     expected={"behavior": "answer", "evidence": {"required": [f"31/2099/QH99#d{a}.k{i % 3 + 1}"]},
                               "reference_answer": f"Theo Điều {a}."})
            for a in range(5, 10) for i in range(4)]


def by_labeller(issued):
    return {sheet.labeller: sheet for sheet in issued}


def in_split(ws, *splits):
    return {case["case_id"] for case in build(ws, write=False).cases if case["split"] in splits}


def record_of(ws, sheet):
    return json.loads((ws.root / "sheets" / "issued" / f"{sheet.sheet_id}.json").read_text(encoding="utf-8"))


def test_sheet_refuses_before_split(tmp_path):
    with pytest.raises(Refusal) as caught:
        issue(make_set(tmp_path, twenty(), status=None), task="label", labellers=["L1", "L2"])
    assert caught.value.key == "no-splits"


def test_sheet_refuses_a_stale_build(tmp_path):
    cases = twenty()
    ws = split_set(tmp_path, cases)
    cases[0]["question"] = "Một câu hỏi khác về Điều 5?"
    write_cases(ws, cases)
    with pytest.raises(Refusal) as caught:
        issue(Workspace.open(ws.root), task="label", labellers=["L1", "L2"])
    assert caught.value.key == "stale-build"


def test_sheet_refuses_unknown_and_named_labellers(tmp_path):
    ws = split_set(tmp_path, twenty())
    for given in (["L1", "L9"], ["L1", "Nguyen"], ["L1", "L3"]):              # L3 is the plan's adjudicator
        with pytest.raises(Refusal) as caught:
            issue(ws, task="label", labellers=given)
        assert caught.value.key == "labeller" and "Nguyen" not in str(caught.value)
    with pytest.raises(Refusal) as caught:
        issue(ws, task="label", labellers=["L1"])
    assert caught.value.key == "bad-input" and "double_share: 0" in str(caught.value)


def test_label_sheets_cover_test_and_holdout(tmp_path):
    ws = split_set(tmp_path, twenty())
    sheets = by_labeller(issue(ws, task="label", labellers=["L1", "L2"]))
    first, second = set(sheets["L1"].cases), set(sheets["L2"].cases)
    assert first | second == in_split(ws, "test", "holdout") and len(first & second) == 3
    assert set(sheets["L1"].blind) == set(sheets["L2"].blind) == first & second
    assert all(sheet.path.is_file() and sheet.path.name == f"{sheet.sheet_id}.xlsx" for sheet in sheets.values())
    assert {entry["id"] for entry in Workspace.open(ws.root).data["sheets"]} == {"label-L1-01", "label-L2-01"}


def stratified(tmp_path, double):
    cases = [qa_draft(case_id=f"qa-a{i}", question=f"Câu hỏi trả lời số {i}?",
                      expected={"behavior": "answer", "evidence": {"required": [f"31/2099/QH99#d{10 + i}"]}})
             for i in range(8)]
    cases += [qa_draft(case_id="qa-abstain", question="Nghị định 77/2099/NĐ-CP nói gì?",
                       expected={"behavior": "abstain", "evidence": {"forbidden": ["77/2099/NĐ-CP"]}}),
              qa_draft(case_id="qa-partial", question="Câu hỏi trả lời một phần?",
                       expected={"behavior": "partial", "evidence": {"required": ["31/2099/QH99#d30"]}})]
    ws = split_set(tmp_path, cases, name=f"set-{double}", splits=ALL_TEST)
    return {case_id for sheet in issue(ws, task="label", labellers=["L1", "L2"], double=double) for case_id in sheet.blind}


def test_double_share_is_stratified_by_draft_behaviour(tmp_path):
    three = stratified(tmp_path, 0.3)
    assert len(three) == 3 and {"qa-abstain", "qa-partial"} <= three
    two = stratified(tmp_path, 0.2)
    assert len(two) == 2 and "qa-abstain" in two and "qa-partial" not in two


def test_blind_rows_hide_the_drafts(tmp_path):
    ws = split_set(tmp_path, twenty())
    sheets = by_labeller(issue(ws, task="label", labellers=["L1", "L2"]))
    case_id = sorted(sheets["L1"].blind)[0]
    rows = {who: next(row for row in cells(sheet.path, "Cases", full=True) if row["case_id"]["value"] == case_id)
            for who, sheet in sheets.items()}
    for row in rows.values():
        assert [row[key]["value"] for key in ("draft behaviour", "draft premise", "draft as_of")] == ["—"] * 3
    primary = next(who for who, sheet in sheets.items()
                   if any(r["case_id"] == case_id and r["tab"] == "Cases" and r["primary"]
                          for r in record_of(ws, sheet)["rows"]))
    secondary = ({"L1", "L2"} - {primary}).pop()
    assert rows[secondary]["reference answer"]["value"] == "—" and rows[secondary]["reference answer"]["locked"]
    assert rows[primary]["reference answer"]["locked"] is False
    evidence = [row for row in cells(sheets[primary].path, "Evidence") if row["case_id"] == case_id]
    assert evidence and all(row["document"] is None for row in evidence)


def test_dev_share(tmp_path):
    ws = split_set(tmp_path, twenty())
    issued = issue(ws, task="label", labellers=["L1", "L2"], dev_share=0.25)
    on = {case_id for sheet in issued for case_id in sheet.cases}
    assert len(on & in_split(ws, "dev")) == 2 and len(on) == 14


def test_cells_are_text_and_guarded(tmp_path):
    cases = twenty()
    for i, case in enumerate(cases):
        case["expected"]["reference_answer"] = "=HYPERLINK(1)" if i % 2 else "- gạch đầu dòng"
    sheet = by_labeller(issue(split_set(tmp_path, cases), task="label", labellers=["L1", "L2"]))["L1"]
    shown = [row["draft reference answer"] for row in cells(sheet.path, "Cases", full=True)]
    guarded = [cell for cell in shown if cell["value"] != "—"]
    assert {cell["value"] for cell in guarded} == {"=HYPERLINK(1)", "- gạch đầu dòng"}
    assert all(cell["type"] == "s" and cell["quote"] for cell in guarded)


def test_lists_and_meta_are_very_hidden(tmp_path):
    ws = split_set(tmp_path, twenty())
    sheet = by_labeller(issue(ws, task="label", labellers=["L1", "L2"]))["L1"]
    book = openpyxl.load_workbook(sheet.path)
    assert book["Lists"].sheet_state == book["_meta"].sheet_state == "veryHidden"
    meta = {row[0].value: row[1].value for row in book["_meta"].iter_rows()}
    assert meta["rows_sha"] == record_of(ws, sheet)["rows_sha"] and meta["sheet_id"] == sheet.sheet_id
    assert meta["layout"] == "1" and book["Cases"].protection.sheet


def test_documents_show_with_their_corpus_ids(tmp_path):
    cases = twenty()
    for case in cases[::2]:
        case["documents"] = [dict(DOC)]
    ws = split_set(tmp_path, cases)
    (ws.root / "inputs").mkdir(exist_ok=True)
    (ws.root / "inputs" / "corpus_map.csv").write_text(CORPUS, encoding="utf-8")
    build(Workspace.open(ws.root))
    rows = [row for sheet in issue(Workspace.open(ws.root), task="label", labellers=["L1", "L2"])
            for row in cells(sheet.path, "Cases", full=True)]
    with_documents = [row for row in rows if row["documents"]["value"] != "—"]
    without = [row for row in rows if row["documents"]["value"] == "—"]
    assert with_documents and without
    assert all(row["documents"]["value"] == "Kết luận số 01 năm 2099.pdf — u-01" for row in with_documents)
    assert any(row["documents_ok"]["locked"] is False for row in with_documents)
    assert all(row["documents_ok"]["value"] == "—" and row["documents_ok"]["locked"] for row in without)


def test_conversation_over_32000_characters_goes_to_turns(tmp_path):
    conv = {"case_id": "conv-long", "kind": "conversation", "origin": "authored", "persona": "citizen",
            "domain": "land", "job": "ask",
            "input": {"mode": "replay", "turns": [
                {"n": 1, "user": {"text": "Chào bạn."}, "assistant": {"text": "Đây là nội dung dài. " * 1700}},
                {"n": 2, "user": {"text": "Cấp đổi sổ đỏ mất bao lâu?"}}]},
            "expected": {"behavior": "answer", "evidence": {"required": ["31/2099/QH99#d7.k1"]}}}
    ws = split_set(tmp_path, [conv], kinds=WITH_CONVERSATIONS, splits=ALL_TEST)
    sheet = next(sheet for sheet in issue(ws, task="label", labellers=["L1", "L2"], double=0)
                 if "conv-long" in sheet.cases)
    assert next(row for row in cells(sheet.path, "Cases") if row["case_id"] == "conv-long")["conversation"] == \
        "see the Turns tab"
    turns = [row for row in cells(sheet.path, "Turns") if row["case_id"] == "conv-long"]
    assert [(row["n"], row["role"]) for row in turns] == [("1", "user"), ("1", "assistant"), ("2", "user")]
    assert len(turns[1]["text"]) <= 32_000 and "conv-long" in turns[1]["text"]


def test_confirm_sheet_rows(tmp_path):
    parent = qa_draft(case_id="qa-land-0001", question="Thời hạn cấp đổi sổ đỏ?",
                      expected={"behavior": "answer", "evidence": {"required": ["31/2099/QH99#d7.k1"]}})
    lead = {"n": 1, "user": {"text": "Chào bạn."}}
    conv = {"case_id": "conv-k2", "kind": "conversation", "origin": "composed", "persona": "citizen",
            "domain": "land", "job": "ask", "inherits": "qa-land-0001",
            "input": {"mode": "live", "turns": [lead, {"n": 2}]}}
    with_documents = {**conv, "case_id": "conv-k2-docs",
                      "input": {"mode": "live", "turns": [{"n": 1, "user": {"text": "Tóm tắt văn bản này.",
                                                                            "documents": [dict(DOC)]}}, {"n": 2}]}}
    colloquial = {"case_id": "qa-land-0001-colloquial", "kind": "qa", "origin": "variant",
                  "variant_of": "qa-land-0001", "question": "sổ đỏ cấp lại mất bao lâu vậy?"}
    ws = split_set(tmp_path, [parent, conv, with_documents, colloquial], kinds=WITH_CONVERSATIONS)
    confirmed = issue(ws, task="confirm", labellers=["L1"], dev_share=1.0)
    rows = sorted((row["case_id"], row["item"]) for sheet in confirmed for row in cells(sheet.path, "Confirm"))
    assert rows == [("conv-k2", "history_neutral"), ("conv-k2-docs", "documents_ok"),
                    ("conv-k2-docs", "history_neutral"), ("qa-land-0001-colloquial", "variant_ok")]
    labelled = issue(ws, task="label", labellers=["L1", "L2"], dev_share=1.0)
    assert {case_id for sheet in labelled for case_id in sheet.cases} == {"qa-land-0001"}


def test_guide_tab_is_filled(tmp_path):
    sheet = by_labeller(issue(split_set(tmp_path, twenty()), task="label", labellers=["L1", "L2"]))["L1"]
    text = "\n".join(str(row[0].value) for row in openpyxl.load_workbook(sheet.path)["Hướng dẫn"].iter_rows()
                     if row[0].value)
    assert "L1" in text and "2099-06-01" in text and "{" not in text


def test_sheets_are_deterministic(tmp_path):
    one, two = (issue(split_set(tmp_path, twenty(), name=name), task="label", labellers=["L1", "L2"])
                for name in ("one", "two"))
    assert [sheet.path.read_bytes() for sheet in one] == [sheet.path.read_bytes() for sheet in two]
    assert dump(one[0].path) == dump(two[0].path)


def test_no_planted_value_in_unzipped_sheets(tmp_path):
    ws = make_set(tmp_path, [], status=None, slices={"reported": [], "tracked": []})
    trace = legal_trace(trace_id="p1", user=f"Tôi là {PLANTED['name']}, gọi {PLANTED['phone']}: ly hôn thế nào?",
                        answer=f"Chào {PLANTED['name']}, hãy nộp đơn.")
    (tmp_path / "t.json").write_text(json.dumps([trace], ensure_ascii=False), encoding="utf-8")
    mine(ws, [tmp_path / "t.json"])
    turn = next(r["id"] for r in load_candidates(Workspace.open(ws.root)).values() if r["kind"] == "turn")
    planted = qa_draft(case_id="qa-planted", origin="log", question="Ly hôn đơn phương thế nào?", **{"from": turn})
    write_cases(ws, twenty() + [planted])
    split(Workspace.open(ws.root))
    issued = issue(Workspace.open(ws.root), task="label", labellers=["L1", "L2"], dev_share=1.0)
    assert any("qa-planted" in sheet.cases for sheet in issued)
    for sheet in issued:
        with zipfile.ZipFile(sheet.path) as book:
            for name in book.namelist():
                assert leaked(book.read(name).decode("utf-8", errors="ignore")) == [], name


def test_sheet_cli(tmp_path):
    ws = split_set(tmp_path, twenty())
    run = cli("sheet", ws.root, "--task", "label", "--labellers", "L1,L2", env=ENV)
    assert run.returncode == 0 and "label-L1-01.xlsx" in run.stdout and "label-L2-01.xlsx" in run.stdout


def test_open_date_and_number_cells_are_formatted_as_text(tmp_path):
    """An expert's "01/02/2099" in a General cell becomes a US date (2099-01-02) in Excel; "7" a number: the open as_of,
    version and path cells are text-formatted, so what is typed stays what was typed."""
    ws = split_set(tmp_path, twenty())
    sheet = issue(ws, task="label", labellers=["L1", "L2"])[0]
    book = openpyxl.load_workbook(sheet.path)
    for tab, names in (("Cases", ("as_of",)), ("Evidence", ("annex", "article", "clause", "point", "version"))):
        rows = book[tab]
        short = [str(cell.value).split(" · ")[0] for cell in rows[1]]
        for name in names:
            column = [row[short.index(name)] for row in rows.iter_rows(min_row=2)]
            unlocked = [cell for cell in column if not cell.protection.locked]
            assert unlocked and all(cell.number_format == "@" for cell in unlocked), (tab, name)
