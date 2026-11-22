"""import: a team's question set into masked, deduplicated question candidates. Every row here is made up."""

import json
import os
import time
import unicodedata
from datetime import date

import pytest
import yaml
from sai_evalset.imports import import_table
from sai_evalset.refusals import Refusal
from sai_evalset.workspace import Workspace

from tests.legal import PLANTED, leaked
from tests.plans import plan_data
from tests.traces import cli

ENV = {**os.environ, "SAI_TODAY": "2099-06-01"}
HEADER = ["Mã", "Câu hỏi", "Trả lời", "Lĩnh vực", "Người trả lời", "Ngày trả lời", "Căn cứ"]
MAP = "question=Câu hỏi,answer=Trả lời,id=Mã,topic=Lĩnh vực,labeller=Người trả lời,answered_on=Ngày trả lời,evidence=Căn cứ"


def make_set(tmp_path):
    ws = Workspace.create(tmp_path / "set", pack="vn-legal", label="Synthetic", seed=7, today=date(2099, 6, 1))
    (ws.root / "plan.yaml").write_text(yaml.safe_dump(plan_data(), allow_unicode=True), encoding="utf-8")
    return ws


def questions(tmp_path, rows, name="questions.csv"):
    lines = [",".join(HEADER)] + [",".join(f'"{cell}"' for cell in row) for row in rows]
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def row(n, question, answer="Phạt tiền.", topic="giao thông", who="Luật sư Trần Văn Một", on="2099-03-05", basis=""):
    return [str(n), question, answer, topic, who, on, basis]


def imported(ws):
    return [json.loads(line) for line in (ws.root / "candidates" / "imported.jsonl").read_text().splitlines()]


def test_columns_and_refusals_mask_the_headers(tmp_path):
    """A file without a header row puts its first row where the headers go."""
    ws = make_set(tmp_path)
    path = tmp_path / "raw.csv"
    path.write_text(f"Ông {PLANTED['name']} ({PLANTED['phone']}) hỏi về đất,Đáp\nCâu khác,Đáp khác\n", encoding="utf-8")
    run = cli("import", ws.root, path, "--columns", env=ENV)
    assert run.returncode == 0 and not leaked(run.stdout + run.stderr), run.stdout
    run = cli("import", ws.root, path, "--map", "question=Câu hỏi", env=ENV)
    assert run.returncode == 2 and "Câu hỏi" in run.stderr and not leaked(run.stdout + run.stderr), run.stderr


def test_evidence_column_keeps_no_personal_data(tmp_path):
    ws = Workspace.create(tmp_path / "generic", pack="generic", label="Generic", seed=7, today=date(2099, 6, 1))
    path = questions(tmp_path, [row(1, "Câu hỏi?", basis=f"{PLANTED['phone']}; CCCD:{PLANTED['cccd']}; DOC-7")])
    import_table(ws, path, MAP)
    record = imported(ws)[0]
    assert not leaked(json.dumps(record, ensure_ascii=False)) and "DOC-7" in record["cited"]


def test_imported_answers_and_questions_are_kept_whole(tmp_path):
    """An imported answer becomes a reference answer an expert signs: it is never cut (the spec: imported benchmark
    text has no length limit)."""
    ws = make_set(tmp_path)
    answer = ("Theo Điều 7 Luật 31/2099/QH99, " + "thủ tục gồm nhiều bước. " * 300).strip()   # cells are read trimmed
    question = ("Hỏi về thủ tục: " + "chi tiết vụ việc. " * 300).strip()
    import_table(ws, questions(tmp_path, [row(1, question, answer=answer)]), MAP)
    record = imported(ws)[0]
    assert record["answer"] == {"text": answer, "chars": len(answer)} and record["question"]["text"] == question


def test_a_corrupt_workbook_is_refused_not_a_crash(tmp_path):
    ws = make_set(tmp_path)
    (tmp_path / "q.xlsx").write_bytes(b"PK\x03\x04 not a workbook")
    for extra in (["--columns"], ["--map", "question=Câu hỏi"]):
        run = cli("import", ws.root, tmp_path / "q.xlsx", *extra, env=ENV)
        assert run.returncode == 2 and "Traceback" not in run.stderr and "q.xlsx" in run.stderr, run.stderr


def test_import_again_after_privacy_yaml_changes(tmp_path):
    ws = make_set(tmp_path)
    path = questions(tmp_path, [row(1, "Gửi Lan Anh: phạt bao nhiêu?")])
    import_table(ws, path, MAP)
    (ws.root / "privacy.yaml").write_text("hide: [Lan Anh]\n", encoding="utf-8")
    report = import_table(Workspace.open(ws.root), path, MAP)
    assert not report.already
    assert "Lan Anh" not in (ws.root / "candidates" / "imported.jsonl").read_text(encoding="utf-8")


def test_columns_lists_headers_counts_and_masked_preview(tmp_path):
    ws = make_set(tmp_path)
    path = questions(tmp_path, [row(1, f"Gọi {PLANTED['phone']} được không?")])
    run = cli("import", ws.root, path, "--columns", env=ENV)
    assert run.returncode == 0, run.stderr
    assert "Câu hỏi" in run.stdout and "<phone>" in run.stdout and PLANTED["phone"] not in run.stdout


def test_missing_column_refused_lists_headers(tmp_path):
    ws = make_set(tmp_path)
    path = questions(tmp_path, [row(1, "Vượt đèn đỏ?")])
    run = cli("import", ws.root, path, "--map", "question=Câu hỏi X", env=ENV)
    assert run.returncode == 2 and "Câu hỏi, Trả lời" in run.stderr
    with pytest.raises(Refusal) as caught:
        import_table(ws, path, "question=Câu hỏi X")
    assert caught.value.key == "missing-column"
    with pytest.raises(Refusal) as caught:
        import_table(ws, path, "query=Câu hỏi")
    assert caught.value.key == "bad-map"


def test_import_folds_duplicates(tmp_path):
    ws = make_set(tmp_path)
    path = questions(tmp_path, [row(1, "Vượt đèn đỏ bị phạt?"), row(2, "vuot den do bi phat"),
                                row(3, "VƯỢT ĐÈN ĐỎ BỊ PHẠT!!"), row(4, "")])
    report = import_table(ws, path, MAP)
    assert (report.rows, report.duplicates, report.empty) == (3, 2, 1)
    records = imported(ws)
    assert records[0]["dup_of"] is None and [r["dup_of"] for r in records[1:]] == [records[0]["id"]] * 2
    assert "unaccented" in records[1]["flags"] and "clean" in records[0]["flags"]


def test_labeller_names_become_pseudonyms(tmp_path):
    ws = make_set(tmp_path)
    path = questions(tmp_path, [row(1, "A?", who="Luật sư Trần Văn Một"), row(2, "B?", who="Luật sư Lê Thị Hai"),
                                row(3, "C?", who="Luật sư Trần Văn Một")])
    import_table(ws, path, MAP)
    assert [r["answered_by"] for r in imported(ws)] == ["ext-1", "ext-2", "ext-1"]
    for name in ("candidates/imported.jsonl", "import.md"):
        text = (ws.root / name).read_text(encoding="utf-8")
        assert "Trần Văn Một" not in text and "Lê Thị Hai" not in text


def test_who_answered_is_answered_by_and_labeller_still_reads(tmp_path):
    """The question set's own answerers are not the plan's labellers: the field is answered_by; labeller= is its old
    spelling, still read."""
    ws = make_set(tmp_path)
    path = questions(tmp_path, [row(1, "A?", who="Luật sư Trần Văn Một")])
    import_table(ws, path, MAP.replace("labeller=", "answered_by="))
    assert imported(ws)[0]["answered_by"] == "ext-1"


def test_imported_text_is_nfc_in_every_pack(tmp_path):
    ws = Workspace.create(tmp_path / "generic", pack="generic", label="Generic", seed=7, today=date(2099, 6, 1))
    nfd = unicodedata.normalize("NFD", "Vượt đèn đỏ bị phạt bao nhiêu?")
    import_table(ws, questions(tmp_path, [row(1, nfd, answer=nfd, topic=unicodedata.normalize("NFD", "giao thông"))]),
                 MAP)
    record = imported(ws)[0]
    assert all(unicodedata.is_normalized("NFC", text)
               for text in (record["question"]["text"], record["answer"]["text"], record["topic"]))


def test_answered_on_formats(tmp_path):
    ws = make_set(tmp_path)
    path = questions(tmp_path, [row(1, "A?", on="2099-03-05"), row(2, "B?", on="05/03/2099"), row(3, "C?", on="mai")])
    report = import_table(ws, path, MAP)
    assert [r["answered_on"] for r in imported(ws)] == ["2099-03-05", "2099-03-05", None]
    assert (report.dated, report.undated) == (2, 1)


def test_citations_from_answer_and_evidence_column(tmp_path):
    ws = make_set(tmp_path)
    path = questions(tmp_path, [row(1, "A?", answer="Theo Điều 5 Luật 31/2099/QH99.",
                                    basis="15/2099/NĐ-CP#d5; 05/2090/QH90")])
    import_table(ws, path, MAP)
    assert imported(ws)[0]["cited"] == ["31/2099/QH99#d5", "15/2099/NĐ-CP#d5", "05/2090/QH90"]


def test_import_writes_no_planted_values(tmp_path):
    ws = make_set(tmp_path)
    path = questions(tmp_path, [row(1, f"Tôi là {PLANTED['name']}, CCCD {PLANTED['cccd']}.",
                                    answer=f"Gọi {PLANTED['phone']}, xe {PLANTED['plate']}, {PLANTED['address']}.")])
    import_table(ws, path, MAP)
    for name in ("candidates/imported.jsonl", "import.md"):
        text = (ws.root / name).read_text(encoding="utf-8")
        assert not [value for value in PLANTED.values() if value in text], name


def test_import_same_file_twice_noop(tmp_path):
    ws = make_set(tmp_path)
    path = questions(tmp_path, [row(1, "A?")])
    import_table(ws, path, MAP)
    before = (ws.root / "candidates" / "imported.jsonl").read_bytes()
    assert import_table(Workspace.open(ws.root), path, MAP).already
    assert (ws.root / "candidates" / "imported.jsonl").read_bytes() == before


def test_import_changed_file_refused(tmp_path):
    ws = make_set(tmp_path)
    path = questions(tmp_path, [row(1, "A?")])
    import_table(ws, path, MAP)
    questions(tmp_path, [row(1, "B?")])
    with pytest.raises(Refusal) as caught:
        import_table(Workspace.open(ws.root), path, MAP)
    assert caught.value.key == "source-changed"


def test_formula_cell_refused(tmp_path):
    import io

    import openpyxl
    ws = make_set(tmp_path)
    book = openpyxl.Workbook()
    book.active.append(["Câu hỏi", "Trả lời"])
    book.active.append(["A?", "=1+1"])
    out = io.BytesIO()
    book.save(out)
    path = tmp_path / "q.xlsx"
    path.write_bytes(out.getvalue())
    with pytest.raises(Refusal) as caught:
        import_table(ws, path, "question=Câu hỏi,answer=Trả lời")
    assert caught.value.key == "formula-cell" and "row 2" in str(caught.value)


@pytest.mark.slow
def test_import_10000_rows_budget(tmp_path):
    ws = make_set(tmp_path)
    path = questions(tmp_path, [row(n, f"Câu hỏi số {n % 7000} về đất đai?") for n in range(10000)])
    started = time.perf_counter()
    report = import_table(ws, path, MAP)
    assert report.rows == 10000 and report.duplicates == 3000 and time.perf_counter() - started < 30
