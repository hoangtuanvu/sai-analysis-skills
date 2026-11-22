"""Reading an issued workbook back in tests: a tab's rows by header, and a structural dump to compare two workbooks."""

import openpyxl


def cells(path, tab, *, full=False) -> list[dict]:
    """A tab's rows, each {header: value}, a header read up to " · ". With full, each value is the cell's
    {"value", "locked", "type", "quote"}."""
    sheet = openpyxl.load_workbook(path)[tab]
    rows = list(sheet.iter_rows())
    headers = [str(cell.value).split(" · ")[0] for cell in rows[0]]
    if not full:
        return [{header: cell.value for header, cell in zip(headers, row)} for row in rows[1:]]
    return [{header: {"value": cell.value, "locked": cell.protection.locked, "type": cell.data_type,
                      "quote": bool(cell.quotePrefix)} for header, cell in zip(headers, row)} for row in rows[1:]]


def dump(path) -> str:
    """The workbook's structure: each tab and its state, then each cell's coordinate, value, type, lock and quote
    prefix, then the tab's data validations."""
    book = openpyxl.load_workbook(path)
    lines = []
    for sheet in book.worksheets:
        lines.append(f"# {sheet.title} {sheet.sheet_state} protected={sheet.protection.sheet}")
        for row in sheet.iter_rows():
            for cell in row:
                if cell.value is not None or not cell.protection.locked:
                    lines.append(f"{cell.coordinate} {cell.value!r} {cell.data_type} locked={cell.protection.locked} "
                                 f"quote={bool(cell.quotePrefix)}")
        for rule in sheet.data_validations.dataValidation:
            lines.append(f"valid {rule.sqref} {rule.formula1}")
    return "\n".join(lines)
