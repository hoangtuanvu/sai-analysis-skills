"""merge: returned sheets read back into label events, hash-chained, all or nothing. Every case and value here is made
up, and the laws fictional (…/2099)."""

import hashlib
import json
from datetime import date, datetime

import openpyxl
import pytest
from sai_evalset.check import check
from sai_evalset.labels import LABELS_FILE, read_events
from sai_evalset.merge import merge, rebuild
from sai_evalset.refusals import Refusal
from sai_evalset.sheets import issue
from sai_evalset.workspace import Workspace

from tests.flows import ENV, TODAY, fill, signed, split_set, write_cases
from tests.legal import PLANTED
from tests.plans import qa_draft
from tests.traces import cli

DOC = {"ref": "src:user-docs:ket-luan-01", "role": "selected", "name": "Kết luận số 01 năm 2099.pdf"}


def twenty(documents=False):
    return [qa_draft(case_id=f"qa-d{a}-{i:02d}", question=f"Câu hỏi {i} về Điều {a}?",
                     expected={"behavior": "answer", "evidence": {"required": [f"31/2099/QH99#d{a}.k{i % 3 + 1}"]},
                               "reference_answer": f"Theo Điều {a}."}, **({"documents": [dict(DOC)]} if documents else {}))
            for a in range(5, 10) for i in range(4)]


def issued(tmp_path, cases=None, name="set"):
    ws = split_set(tmp_path, cases or twenty(), name=name)
    sheets = {sheet.labeller: sheet for sheet in issue(ws, task="label", labellers=["L1", "L2"])}
    return Workspace.open(ws.root), sheets


def refused(ws, files, key):
    with pytest.raises(Refusal) as caught:
        merge(Workspace.open(ws.root), files)
    assert caught.value.key == key, str(caught.value)
    return str(caught.value)


def single(sheet):
    """A case on the sheet that isn't on the double share: its drafts show."""
    return sorted(set(sheet.cases) - set(sheet.blind))[0]


def test_merge_records_events_in_a_hash_chain(tmp_path):
    ws, sheets = issued(tmp_path)
    reports = merge(ws, [fill(sheets["L1"].path, tmp_path / "L1.xlsx", **signed(ws, sheets["L1"]))])
    lines = (ws.root / LABELS_FILE).read_bytes().splitlines(keepends=True)
    events = [json.loads(line) for line in lines]
    assert events and [event["seq"] for event in events] == list(range(1, len(events) + 1))
    assert all(event["prev"] == (hashlib.sha256(lines[n - 1]).hexdigest() if n else "") for n, event in enumerate(events))
    assert Workspace.open(ws.root).data["labels_head"] == hashlib.sha256(lines[-1]).hexdigest()
    assert reports[0].cases == len(sheets["L1"].cases) and {event["labeller"] for event in events} == {"L1"}
    assert "INT-label-chain" not in {p.rule for p in check(Workspace.open(ws.root), today=TODAY).problems}


def test_merge_refuses_unknown_merged_and_tampered_sheets(tmp_path):
    ws, sheets = issued(tmp_path)
    plain = tmp_path / "plain.xlsx"
    openpyxl.Workbook().save(plain)
    refused(ws, [plain], "sheet-unknown")
    good = fill(sheets["L1"].path, tmp_path / "L1.xlsx", **signed(ws, sheets["L1"]))
    merge(Workspace.open(ws.root), [good])
    refused(ws, [good], "sheet-merged")
    for name, change in (("deleted", lambda book: book["Cases"].delete_rows(2)),
                         ("edited", lambda book: setattr(book["Cases"].cell(2, 4), "value", "Một câu hỏi khác?"))):
        book = openpyxl.load_workbook(sheets["L2"].path)
        change(book)
        book.save(tmp_path / f"{name}.xlsx")
        refused(ws, [tmp_path / f"{name}.xlsx"], "sheet-rows")


def test_merge_refuses_stale_rows(tmp_path):
    cases = twenty()
    ws, sheets = issued(tmp_path, cases)
    changed = single(sheets["L1"])
    next(case for case in cases if case["case_id"] == changed)["question"] = "Một câu hỏi khác hẳn?"
    write_cases(ws, cases)
    assert changed in refused(ws, [fill(sheets["L1"].path, tmp_path / "L1.xlsx", **signed(ws, sheets["L1"]))], "sheet-stale")


def test_merge_refuses_bad_values_without_quoting_them(tmp_path):
    ws, sheets = issued(tmp_path)
    ids = sorted(set(sheets["L1"].cases) - set(sheets["L1"].blind))
    bad = fill(sheets["L1"].path, tmp_path / "bad.xlsx", cases={
        ids[0]: {"action": "edit", "behaviour": "maybe"},
        ids[1]: {"action": "edit", "as_of": "2099-02-30"},
        ids[2]: {"action": "accept", "comment": "=1+1"},
        ids[3]: {"action": "accept", "comment": f"Gọi {PLANTED['phone']} nhé"},
        ids[4]: {"action": "edit"}},
        evidence={ids[4]: [{"role": "required", "document": "31/2099/QH99", "article": "x"}]})
    message = refused(ws, [bad], "sheet-values")
    assert all(name in message for name in ("behaviour", "as_of", "comment", "article", "row "))
    run = cli("merge", ws.root, bad, env=ENV)
    assert run.returncode == 2 and "fix those cells" in run.stderr
    assert all(text not in run.stderr for text in ("maybe", "2099-02-30", "=1+1", PLANTED["phone"]))
    assert not (ws.root / LABELS_FILE).exists()


def test_merge_is_all_or_nothing_across_files(tmp_path):
    ws, sheets = issued(tmp_path)
    good = fill(sheets["L1"].path, tmp_path / "L1.xlsx", **signed(ws, sheets["L1"]))
    bad = fill(sheets["L2"].path, tmp_path / "L2.xlsx", cases={"*": {"action": "accept", "behaviour": "maybe"}})
    refused(ws, [good, bad], "sheet-values")
    assert not (ws.root / LABELS_FILE).exists()
    assert all(entry["merged"] is None for entry in Workspace.open(ws.root).data["sheets"])


def test_merge_reads_a_sheet_resaved_with_other_cell_types(tmp_path):
    ws, sheets = issued(tmp_path, twenty(documents=True))
    case_id = single(sheets["L1"])
    filled = fill(sheets["L1"].path, tmp_path / "L1.xlsx", blank_rows=3,
                  cases={case_id: {"action": "edit", "as_of": datetime(2099, 6, 1), "documents_ok": True}},
                  evidence={case_id: [{"role": "required", "document": "31/2099/QH99", "article": 7.0}]})
    merge(ws, [filled])
    values = json.dumps([event["value"] for event in read_events(Workspace.open(ws.root))
                         if event["case_id"] == case_id], ensure_ascii=False)
    assert "2099-06-01" in values and '"yes"' in values and "31/2099/QH99#d7" in values


def test_merge_reads_evidence_cells_as_lawyers_type_them(tmp_path):
    ws, sheets = issued(tmp_path)
    case_id = single(sheets["L1"])
    typed = {"role": "required", "document": "Nghị định số 15/2099/ND-CP", "article": "Điều 5", "clause": "2.",
             "point": "a)", "version": "01/02/2099"}
    merge(ws, [fill(sheets["L1"].path, tmp_path / "L1.xlsx", cases={case_id: {"action": "edit"}},
                    evidence={case_id: [typed]})])
    evidence = next(event["value"] for event in read_events(Workspace.open(ws.root))
                    if event["case_id"] == case_id and event["item"] == "evidence")
    assert evidence["required"] == ["15/2099/NĐ-CP#d5.k2.a@2099-02-01"]
    ws, sheets = issued(tmp_path, name="again")
    case_id = single(sheets["L1"])
    message = refused(ws, [fill(sheets["L1"].path, tmp_path / "again-L1.xlsx", cases={case_id: {"action": "edit"}},
                                evidence={case_id: [{**typed, "article": "5a?"}]})], "sheet-values")
    assert "column article" in message and "row " in message


def test_evidence_left_to_a_comment_stays_unsigned(tmp_path):
    ws, sheets = issued(tmp_path)
    case_id = single(sheets["L1"])
    merge(ws, [fill(sheets["L1"].path, tmp_path / "L1.xlsx", cases={case_id: {"action": "edit", "comment": "Luật Đất đai"}},
                    evidence={case_id: []})])
    items = {event["item"] for event in read_events(Workspace.open(ws.root)) if event["case_id"] == case_id}
    assert "behavior" in items and "comment" in items and "evidence" not in items
    ws, sheets = issued(tmp_path, name="again")
    case_id = single(sheets["L1"])
    refused(ws, [fill(sheets["L1"].path, tmp_path / "again-L1.xlsx", cases={case_id: {"action": "edit"}},
                      evidence={case_id: []})], "sheet-values")


def test_labelled_on_comes_from_the_workbook(tmp_path):
    ws, sheets = issued(tmp_path)
    merge(ws, [fill(sheets["L1"].path, tmp_path / "L1.xlsx", modified=date(2099, 6, 3), **signed(ws, sheets["L1"]))])
    assert {event["labelled_on"] for event in read_events(Workspace.open(ws.root))} == {"2099-06-03"}


def test_rebuild_replays_the_returned_sheets(tmp_path):
    ws, sheets = issued(tmp_path)
    merge(ws, [fill(sheets["L1"].path, tmp_path / "L1.xlsx", **signed(ws, sheets["L1"]))])
    path = ws.root / LABELS_FILE
    before = path.read_bytes()
    path.write_bytes(before.replace(b'"accept"', b'"edit"', 1))
    assert "INT-label-chain" in {p.rule for p in check(Workspace.open(ws.root), today=TODAY).problems}
    assert rebuild(Workspace.open(ws.root)) == len(before.splitlines())
    assert path.read_bytes() == before


def test_merge_cli_reports_kappa_on_pairs(tmp_path):
    ws, sheets = issued(tmp_path)
    one = fill(sheets["L1"].path, tmp_path / "L1.xlsx", **signed(ws, sheets["L1"]))
    two = fill(sheets["L2"].path, tmp_path / "L2.xlsx", **signed(ws, sheets["L2"]))
    run = cli("merge", ws.root, one, two, env=ENV)
    assert run.returncode == 0, run.stderr
    assert "merged label-L1-01 (L1)" in run.stdout and "over 3 pairs" in run.stdout


def test_a_blind_row_needs_the_labellers_own_values(tmp_path):
    """On a blind row the drafts are hidden: accept, or an edit leaving behaviour, premise, as_of or evidence blank,
    would sign drafts the labeller never saw."""
    ws, sheets = issued(tmp_path)
    case_id = sorted(sheets["L1"].blind)[0]
    for name, values, evidence in (
            ("accept", {"action": "accept"}, None),
            ("blank", {"action": "edit", "behaviour": "answer", "premise": "ok"}, None),
            ("no-evidence", {"action": "edit", "behaviour": "answer", "premise": "ok", "as_of": "2099-06-01",
                             "comment": "Luật Đất đai"}, {case_id: []})):
        message = refused(ws, [fill(sheets["L1"].path, tmp_path / f"{name}.xlsx", cases={case_id: values},
                                    evidence=evidence)], "sheet-values")
        assert "a blind row needs your own values: choose write" in message, name
    written = {"action": "write", "behaviour": "answer", "premise": "ok", "as_of": "2099-06-01"}
    merge(ws, [fill(sheets["L1"].path, tmp_path / "write.xlsx", cases={case_id: written},
                    evidence={case_id: [{"role": "required", "document": "31/2099/QH99", "article": "5"}]})])
    assert {event["action"] for event in read_events(Workspace.open(ws.root)) if event["case_id"] == case_id
            and event["item"] in ("behavior", "premise", "evidence")} == {"write"}


def test_a_path_written_in_the_document_cell_is_kept(tmp_path):
    """"31/2099/QH99#d7" or "Điều 7 Luật 31/2099/QH99" with the article cell blank is article 7, not the whole law; an
    article cell that says otherwise is refused."""
    ws, sheets = issued(tmp_path)
    ids = sorted(set(sheets["L1"].cases) - set(sheets["L1"].blind))
    merge(ws, [fill(sheets["L1"].path, tmp_path / "L1.xlsx", cases={ids[0]: {"action": "edit"}, ids[1]: {"action": "edit"}},
                    evidence={ids[0]: [{"role": "required", "document": "31/2099/QH99#d7"}],
                              ids[1]: [{"role": "required", "document": "Điều 7 khoản 2 Luật 31/2099/QH99"}]})])
    found = {event["case_id"]: event["value"]["required"] for event in read_events(Workspace.open(ws.root))
             if event["item"] == "evidence" and event["case_id"] in ids[:2]}
    assert found == {ids[0]: ["31/2099/QH99#d7"], ids[1]: ["31/2099/QH99#d7.k2"]}
    ws, sheets = issued(tmp_path, name="again")
    case_id = single(sheets["L1"])
    message = refused(ws, [fill(sheets["L1"].path, tmp_path / "again-L1.xlsx", cases={case_id: {"action": "edit"}},
                                evidence={case_id: [{"role": "required", "document": "31/2099/QH99#d7",
                                                     "article": "8"}]})], "sheet-values")
    assert "column article" in message


def test_a_row_filled_without_an_action_is_refused(tmp_path):
    """Cells filled with the action left blank would merge as nothing, and the sheet could never be returned again."""
    ws, sheets = issued(tmp_path, twenty())
    case_id = single(sheets["L1"])
    message = refused(ws, [fill(sheets["L1"].path, tmp_path / "L1.xlsx", cases={case_id: {"behaviour": "abstain"}})],
                      "sheet-values")
    assert "column action" in message and "filled, but no action" in message
    rubric_ws, rubric_sheets = issued(tmp_path, [{**case, "expected": {**case["expected"], "rubric": [
        {"id": "r1", "text": "Nêu thời hạn", "weight": "important"}]}} for case in twenty()], name="rubric")
    case_id = single(rubric_sheets["L1"])
    message = refused(rubric_ws, [fill(rubric_sheets["L1"].path, tmp_path / "rubric-L1.xlsx",
                                       rubric={(case_id, "r1"): {"weight": "pitfall"}})], "sheet-values")
    assert "Rubric row" in message and "filled, but no action" in message
    assert all(entry["merged"] is None for entry in Workspace.open(rubric_ws.root).data["sheets"])
