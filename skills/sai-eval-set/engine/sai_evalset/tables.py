"""Reading a question set: CSV, an Excel workbook (.xlsx) or JSON Lines.

- **CSV:** UTF-8, with or without a BOM; comma, semicolon or tab.
- **Excel:** the named sheet, or the first.
- **Cells:** every cell becomes text. An id stored as 123.0 reads 123, and a date cell its ISO date. A header left blank
  reads "column <n>", and a repeated one "<name> (2)". An empty row is skipped.
- **Formulas:** one in a column the import uses is refused, since its value is whatever Excel last computed, if
  anything.

Row numbers are as the source shows them: the header is row 1.
"""
from __future__ import annotations

import csv
import io
import json
import unicodedata
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from datetime import date, datetime

import openpyxl

from .limits import COLUMN_PREVIEW
from .masking import Masker


@dataclass
class Table:
    headers: list[str]
    rows: Iterator[tuple[int, dict[str, str | None]]]


class FormulaCell(Exception):
    def __init__(self, row: int, column: str) -> None:
        super().__init__(f"row {row}, column {column} holds a formula")
        self.row = row
        self.column = column


def cell_text(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, int | float):
        return str(value)
    if isinstance(value, dict | list):
        return json.dumps(value, ensure_ascii=False)
    text = unicodedata.normalize("NFC", str(value)).strip()
    return text or None


def _headers(raw: list[object]) -> list[str]:
    """The row's names, each once: a name repeated takes " (n)", the smallest n ≥ 2 no other header of the row has."""
    names = [cell_text(value) or f"column {n}" for n, value in enumerate(raw, 1)]
    taken = set(names)
    headers: list[str] = []
    for name in names:
        if name in headers:
            n = 2
            while f"{name} ({n})" in taken:
                n += 1
            name = f"{name} ({n})"
            taken.add(name)
        headers.append(name)
    return headers


def _kept(cells: dict[str, str | None]) -> bool:
    return any(value is not None for value in cells.values())


def _csv(data: bytes) -> Table:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("isn't UTF-8 text: save it as CSV UTF-8") from None
    try:
        dialect = csv.Sniffer().sniff(text[:65536], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    reader = csv.reader(io.StringIO(text), dialect)
    headers = _headers(next(reader, []))

    def rows() -> Iterator[tuple[int, dict[str, str | None]]]:
        for n, row in enumerate(reader, 2):
            cells = {header: cell_text(row[i]) if i < len(row) else None for i, header in enumerate(headers)}
            if _kept(cells):
                yield n, cells

    return Table(headers, rows())


def _xlsx(data: bytes, sheet: str | None, formulas_in: Collection[str]) -> Table:
    try:
        book = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=False)
    except Exception:          # a zip that isn't a workbook, a broken part: what openpyxl raises varies by the damage
        raise ValueError("isn't a workbook Excel can open: save it again as .xlsx, or export it as CSV") from None
    if sheet is not None and sheet not in book.sheetnames:
        book.close()
        raise ValueError(f"has no sheet {sheet}: its sheets are {', '.join(book.sheetnames)}")
    found = book[sheet] if sheet is not None else book.worksheets[0]
    rows_of = found.iter_rows()
    first = next(rows_of, ())
    headers = _headers([cell.value for cell in first])

    def rows() -> Iterator[tuple[int, dict[str, str | None]]]:
        try:
            for n, row in enumerate(rows_of, 2):
                cells: dict[str, str | None] = {}
                for i, header in enumerate(headers):
                    cell = row[i] if i < len(row) else None
                    if cell is not None and header in formulas_in and getattr(cell, "data_type", None) == "f":
                        raise FormulaCell(n, header)
                    cells[header] = cell_text(cell.value) if cell is not None else None
                if _kept(cells):
                    yield n, cells
        finally:
            book.close()

    return Table(headers, rows())


def _jsonl(data: bytes) -> Table:
    lines = data.decode("utf-8-sig").splitlines()
    headers: list[str] = []
    parsed: list[tuple[int, dict]] = []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except ValueError:
            raise ValueError(f"line {n} isn't JSON: export one object per line") from None
        if not isinstance(item, dict):
            raise ValueError(f"line {n} isn't an object: export one object per line")
        if len(parsed) < 1000:
            headers += [key for key in item if key not in headers]
        parsed.append((n, item))
    rows = ((n, {header: cell_text(item.get(header)) for header in headers}) for n, item in parsed)
    return Table(headers, (row for row in rows if _kept(row[1])))


def read_table(name: str, data: bytes, *, sheet: str | None = None, formulas_in: Collection[str] = ()) -> Table:
    suffix = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    if suffix in ("csv", "tsv", "txt"):
        return _csv(data)
    if suffix == "xlsx":
        return _xlsx(data, sheet, formulas_in)
    if suffix == "jsonl":
        return _jsonl(data)
    raise ValueError("is neither CSV, XLSX nor JSON Lines: export it as one of those")


def column_summary(table: Table, masker: Masker) -> list[tuple[str, int, str]]:
    """(header, how many rows fill it, its first value masked and cut) for every column."""
    counts = dict.fromkeys(table.headers, 0)
    first: dict[str, str] = {}
    for _, cells in table.rows:
        for header, value in cells.items():
            if value is not None:
                counts[header] += 1
                first.setdefault(header, value)
    return [(header, counts[header], masker.mask(first.get(header, ""))[:COLUMN_PREVIEW]) for header in table.headers]
