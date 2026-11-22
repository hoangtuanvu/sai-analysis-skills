"""fill_sheets.py <set> <out>: the made-up experts of the legal-agent example fill the sheets the engine issued.

For every sheet in <set>/sheets/issued/ that <set>/set.json doesn't record as merged, it writes <out>/<sheet_id>.xlsx:
- label sheets: L1 and L2 accept every row and every rubric item. On a blind row, where the drafts are hidden, they
  write the values the engine compiled (build/set.jsonl). L2 disagrees twice on its blind rows: on the premise of the
  first case that has one, and on the evidence of the next case that rests on required evidence (it keeps one required
  reference and adds another article);
- adjudicate sheets: L3 decides for the value that equals the draft;
- confirm sheets: yes on every row.

Each workbook is saved with fixed timestamps (zip entries dated 1980-01-01, modified on the day the sheet was issued),
so a run gives the same files every time. It reads only what the set holds and needs openpyxl alone; from the
repository root:

    uv run --frozen --project skills/sai-eval-set/engine python examples/legal-agent/fill_sheets.py <set> <out>

Nothing here is a real expert's judgement: in a real run, the experts fill the sheets themselves.
"""
from __future__ import annotations

import io
import json
import re
import sys
import zipfile
from pathlib import Path

import openpyxl

ROLES = ("required", "acceptable", "forbidden")
CONFIRMED = ("documents_ok", "history_neutral", "variant_ok", "reconfirm")


def _short(header: object) -> str:
    return str(header).split(" · ")[0]


def _rows(sheet) -> tuple[dict[str, int], list[int]]:
    """The tab's columns by short name, and its row numbers below the header."""
    return {_short(cell.value): cell.column for cell in sheet[1]}, list(range(2, sheet.max_row + 1))


def _parts(ref: str) -> dict[str, str | None]:
    """A reference as the Evidence tab's cells."""
    body, _, pin = ref.partition("@")
    doc, _, path = body.partition("#")
    cells = {"document": doc, "annex": None, "article": None, "clause": None, "point": None, "version": pin or None}
    for part in path.split(".") if path else []:
        if re.fullmatch(r"pl\w+", part):
            cells["annex"] = part[2:]
        elif re.fullmatch(r"d\d+\w*", part) and cells["article"] is None:
            cells["article"] = part[1:]
        elif re.fullmatch(r"k\d+\w*", part) and cells["clause"] is None:
            cells["clause"] = part[1:]
        else:
            cells["point"] = part
    return cells


def _evidence(case: dict) -> dict[str, list[str]]:
    given = (case.get("expected") or {}).get("evidence") or {}
    return {role: list(given.get(role) or []) for role in ROLES}


def _another_article(refs: list[str]) -> list[str]:
    """One required reference kept, and another article of its document added: what an expert who disagrees writes."""
    kept = refs[0]
    doc = kept.partition("@")[0].partition("#")[0]
    taken = [int(_parts(ref)["article"]) for ref in refs if ref.startswith(doc + "#") and (_parts(ref)["article"] or "")
             .isdigit()]
    return [kept, f"{doc}#d{max(taken, default=0) + 1}"]


def _draft(case: dict, item: str) -> object:
    expected = case.get("expected") or {}
    if item == "evidence":
        return {**_evidence(case), "as_of": case.get("as_of")}
    if item == "premise":
        return expected.get("premise") or "ok"
    if item.startswith("rubric:"):
        return next((entry for entry in expected.get("rubric") or [] if f"rubric:{entry.get('id')}" == item), None)
    if item in CONFIRMED:
        return "yes"
    return expected.get(item)


def _same(value: object, draft: object) -> bool:
    if isinstance(value, dict) and isinstance(draft, dict) and "as_of" in draft:
        return all(sorted(value.get(role) or []) == sorted(draft.get(role) or []) for role in ROLES) and \
            value.get("as_of") == draft.get("as_of")
    return value == draft


def _label(book, record: dict, compiled: dict[str, dict]) -> None:
    bound = {(row["tab"], row["row"]): row for row in record["rows"]}
    blind = sorted(row["case_id"] for row in record["rows"] if row["tab"] == "Cases" and row["blind"])
    disagree: dict[str, str] = {}
    if record["labeller"] == "L2":
        claims = [case_id for case_id in blind if compiled[case_id]["kind"] != "retrieval"]
        if claims:
            disagree[claims[0]] = "premise"
        rest = [case_id for case_id in blind if case_id not in disagree and _evidence(compiled[case_id])["required"]]
        if rest:
            disagree[rest[0]] = "evidence"
    cases = book["Cases"]
    columns, numbers = _rows(cases)
    written: dict[str, dict[str, list[str]]] = {}
    for n in numbers:
        binding = bound.get(("Cases", n))
        if binding is None:
            continue
        if not binding["blind"]:
            cases.cell(n, columns["action"]).value = "accept"
            continue
        case = compiled[binding["case_id"]]
        expected = case.get("expected") or {}
        cases.cell(n, columns["action"]).value = "write"
        if case["kind"] != "retrieval":
            premise = expected.get("premise") or "ok"
            if disagree.get(case["case_id"]) == "premise":
                premise = "outdated" if premise == "ok" else "ok"
            cases.cell(n, columns["behaviour"]).value = expected.get("behavior")
            cases.cell(n, columns["premise"]).value = premise
        cases.cell(n, columns["as_of"]).value = case.get("as_of")
        refs = _evidence(case)
        if disagree.get(case["case_id"]) == "evidence":
            refs["required"] = _another_article(refs["required"])
        written[case["case_id"]] = refs
    evidence = book["Evidence"]
    columns, numbers = _rows(evidence)
    free: dict[str, list[int]] = {}
    for n in numbers:
        case_id = evidence.cell(n, columns["case_id"]).value
        if case_id in written and not any(evidence.cell(n, column).value for name, column in columns.items()
                                          if name != "case_id"):
            free.setdefault(case_id, []).append(n)
    end = evidence.max_row
    for case_id, refs in sorted(written.items()):
        for role, ref in ((role, ref) for role in ROLES for ref in refs[role]):
            if free.get(case_id):
                n = free[case_id].pop(0)
            else:                                        # more references than blank rows: a row added below
                end += 1
                n = end
                evidence.cell(n, columns["case_id"]).value = case_id
            evidence.cell(n, columns["role"]).value = role
            for name, value in _parts(ref).items():
                evidence.cell(n, columns[name]).value = value
    rubric = book["Rubric"]
    columns, numbers = _rows(rubric)
    for n in numbers:
        if ("Rubric", n) in bound:
            rubric.cell(n, columns["action"]).value = "accept"


def _adjudicate(book, record: dict, compiled: dict[str, dict]) -> None:
    disputes = book["Disputes"]
    columns, _ = _rows(disputes)
    for row in record["rows"]:
        if row["tab"] != "Disputes":
            continue
        (item,) = row["items"]
        draft = _draft(compiled[row["case_id"]], item)
        decision = "2" if not _same(row["values"][0], draft) and _same(row["values"][1], draft) else "1"
        disputes.cell(row["row"], columns["decision"]).value = decision


def _confirm(book) -> None:
    confirm = book["Confirm"]
    columns, numbers = _rows(confirm)
    for n in numbers:
        if confirm.cell(n, columns["case_id"]).value:
            confirm.cell(n, columns["answer"]).value = "yes"


def _frozen(data: bytes, on: str) -> bytes:
    """The workbook with every zip entry dated 1980-01-01 and its core properties dated `on`."""
    stamp = f"{on}T00:00:00Z".encode("ascii")
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as source, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as target:
        for info in source.infolist():
            body = source.read(info.filename)
            if info.filename == "docProps/core.xml":
                body = re.sub(rb"(<dcterms:(created|modified)[^>]*>)[^<]*(</dcterms:\2>)",
                              lambda match: match.group(1) + stamp + match.group(3), body)
            entry = zipfile.ZipInfo(info.filename, date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type, entry.external_attr = zipfile.ZIP_DEFLATED, info.external_attr
            target.writestr(entry, body)
    return out.getvalue()


def main(set_folder: str, out_folder: str) -> None:
    root, out = Path(set_folder), Path(out_folder)
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads((root / "set.json").read_text(encoding="utf-8"))
    built = (root / "build" / "set.jsonl").read_text(encoding="utf-8").splitlines()
    compiled = {case["case_id"]: case for case in map(json.loads, built)}
    for entry in data.get("sheets", []):
        if entry.get("merged"):
            continue
        record = json.loads((root / "sheets" / "issued" / f"{entry['id']}.json").read_text(encoding="utf-8"))
        book = openpyxl.load_workbook(root / entry["file"])
        if entry["task"] == "label":
            _label(book, record, compiled)
        elif entry["task"] == "adjudicate":
            _adjudicate(book, record, compiled)
        else:
            _confirm(book)
        saved = io.BytesIO()
        book.save(saved)
        path = out / f"{entry['id']}.xlsx"
        path.write_bytes(_frozen(saved.getvalue(), entry["issued"]))
        print(path)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: fill_sheets.py <set> <out>: fills the sheets <set> issued and hasn't merged, into <out>")
    main(sys.argv[1], sys.argv[2])
