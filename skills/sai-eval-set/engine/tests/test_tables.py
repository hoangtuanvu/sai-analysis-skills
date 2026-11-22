"""Reading a question set: CSV, XLSX and JSON Lines, with the quirks spreadsheets have."""

import io
from datetime import datetime

import openpyxl
import pytest
from sai_evalset.tables import FormulaCell, read_table


def xlsx(*rows) -> bytes:
    book = openpyxl.Workbook()
    sheet = book.active
    for row in rows:
        sheet.append(list(row))
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


def test_csv_bom_semicolon():
    data = "﻿Mã;Câu hỏi;Trả lời\n1;Vượt đèn đỏ?;Phạt.\n\n".encode()
    table = read_table("q.csv", data)
    assert table.headers == ["Mã", "Câu hỏi", "Trả lời"]
    assert list(table.rows) == [(2, {"Mã": "1", "Câu hỏi": "Vượt đèn đỏ?", "Trả lời": "Phạt."})]


def test_jsonl_table():
    table = read_table("q.jsonl", b'{"q": "A?", "n": 1}\n{"q": "B?", "extra": {"x": 1}}\n')
    assert table.headers == ["q", "n", "extra"]
    assert list(table.rows)[1] == (2, {"q": "B?", "n": None, "extra": '{"x": 1}'})


def test_xlsx_quirks():
    data = xlsx(["Mã", None, "Câu hỏi", "Câu hỏi", "Ngày"], [123.0, "x", "A?", "B?", datetime(2099, 3, 5, 8, 30)],
                [None] * 5, [None] * 5)
    table = read_table("q.xlsx", data)
    assert table.headers == ["Mã", "column 2", "Câu hỏi", "Câu hỏi (2)", "Ngày"]
    assert list(table.rows) == [(2, {"Mã": "123", "column 2": "x", "Câu hỏi": "A?", "Câu hỏi (2)": "B?",
                                     "Ngày": "2099-03-05"})]


def test_formula_in_mapped_column_raises():
    table = read_table("q.xlsx", xlsx(["Câu hỏi", "Trả lời"], ["A?", "=1+1"]), formulas_in={"Trả lời"})
    with pytest.raises(FormulaCell) as caught:
        list(table.rows)
    assert (caught.value.row, caught.value.column) == (2, "Trả lời")


def test_formula_in_other_column_ignored():
    table = read_table("q.xlsx", xlsx(["Câu hỏi", "Trả lời"], ["A?", "=1+1"]), formulas_in={"Câu hỏi"})
    assert [cells["Câu hỏi"] for _, cells in table.rows] == ["A?"]


def test_unknown_format_and_bad_encoding():
    with pytest.raises(ValueError, match="neither CSV, XLSX nor JSON Lines"):
        read_table("q.pdf", b"%PDF")
    with pytest.raises(ValueError, match="UTF-8"):
        list(read_table("q.csv", b"C\xe2u h\xf3i\nV\xe0\n").rows)          # Latin-1 bytes, not UTF-8


def test_headers_stay_unique():
    table = read_table("q.csv", "Câu hỏi,Câu hỏi,Câu hỏi (2)\na,b,c\n".encode("utf-8"))
    assert table.headers == ["Câu hỏi", "Câu hỏi (3)", "Câu hỏi (2)"]


def test_defusedxml_active():
    import openpyxl.xml
    assert openpyxl.xml.DEFUSEDXML is True
