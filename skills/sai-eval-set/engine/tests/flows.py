"""Sets made the way a run makes them, for tests that need a whole set: a plan, case drafts and a status table. Every
case here is made up, and the laws fictional (…/2099)."""

import os
from datetime import date

import yaml
from sai_evalset.workspace import Workspace

from tests.plans import plan_data
from tests.traces import cli

TODAY = date(2099, 6, 1)
ENV = {**os.environ, "SAI_TODAY": "2099-06-01"}
STATUS = ("id,version_from,effective_from,effective_to,status,replaced_by\n"
          "31/2099/QH99,2099-01-01,2099-01-01,,in_force,\n"
          "05/2090/QH90,2090-01-01,2090-07-01,2095-01-01,repealed,31/2099/QH99\n")


def make_set(tmp_path, cases, *, status=STATUS, seed=7, name="set", label="Synthetic", **plan_changes):
    """A set in tmp_path/<name> with plan_data(**plan_changes), cases/qa.yaml holding `cases`, and the status table
    added through the command line (None: no status table)."""
    ws = Workspace.create(tmp_path / name, pack="vn-legal", label=label, seed=seed, today=TODAY)
    (ws.root / "plan.yaml").write_text(yaml.safe_dump(plan_data(**plan_changes), allow_unicode=True), encoding="utf-8")
    write_cases(ws, cases)
    if status is not None:
        (tmp_path / "status.csv").write_text(status, encoding="utf-8")
        assert cli("inputs", ws.root, tmp_path / "status.csv", "--kind", "status", env=ENV).returncode == 0
    return Workspace.open(ws.root)


def split_set(tmp_path, cases, *, name="set", seed=7, status=None, label="Synthetic", **plan_changes):
    """A set built and split: the engine's unaccented variants left out unless the plan's slices say otherwise."""
    from sai_evalset.split import split
    plan_changes.setdefault("slices", {"reported": [], "tracked": ["colloquial"]})
    ws = make_set(tmp_path, cases, status=status, seed=seed, name=name, label=label, **plan_changes)
    split(ws)
    return Workspace.open(ws.root)


def fill(issued, out, *, cases=None, evidence=None, rubric=None, confirm=None, disputes=None, modified=None,
         blank_rows=0):
    """An issued sheet filled as an expert would, saved to `out`. `cases` maps a case id ("*" for every row) to
    {header: value}; `evidence` maps a case id to the rows its Evidence cells now hold ({header: value} each);
    `rubric` maps (case id, item id) to {header: value}; `confirm` maps (case id, item) to an answer. Values keep their
    Python type, as a spreadsheet would store them. `modified` dates the workbook; `blank_rows` adds blank rows."""
    import io

    import openpyxl
    from openpyxl.styles import Protection
    from sai_evalset.sheets import freeze_xlsx

    book = openpyxl.load_workbook(issued)

    def rows_of(tab):
        sheet = book[tab]
        names = [str(cell.value).split(" · ")[0] for cell in sheet[1]]
        return names, list(sheet.iter_rows(min_row=2))

    if "Cases" in book.sheetnames:
        names, rows = rows_of("Cases")
        for row in rows:
            for name, value in ((cases or {}).get(row[0].value) or (cases or {}).get("*") or {}).items():
                row[names.index(name)].value = value
    if "Evidence" in book.sheetnames and evidence is not None:
        names, rows = rows_of("Evidence")
        for case_id, refs in evidence.items():
            mine = [row for row in rows if row[0].value == case_id]
            for row in mine:
                for cell in row[1:]:
                    cell.value = None
            sheet = book["Evidence"]
            for n, ref in enumerate(refs):
                if n < len(mine):
                    row = mine[n]
                else:                                    # more references than blank rows: a row added below
                    end = sheet.max_row + 1
                    sheet.cell(end, 1).value = case_id
                    row = [sheet.cell(end, column + 1) for column in range(len(names))]
                for name, value in ref.items():
                    row[names.index(name)].value = value
    if "Rubric" in book.sheetnames:
        names, rows = rows_of("Rubric")
        for row in rows:
            for name, value in ((rubric or {}).get((row[0].value, row[1].value)) or {}).items():
                row[names.index(name)].value = value
    if "Disputes" in book.sheetnames:
        names, rows = rows_of("Disputes")
        for row in rows:
            for name, value in ((disputes or {}).get((row[0].value, row[1].value)) or {}).items():
                row[names.index(name)].value = value
    if "Confirm" in book.sheetnames:
        names, rows = rows_of("Confirm")
        for row in rows:
            answer = (confirm or {}).get((row[0].value, row[1].value))
            if answer is not None:
                row[names.index("answer")].value = answer
    for sheet in book.worksheets:
        for n in range(blank_rows):                       # styled, empty: what a spreadsheet leaves below the rows
            sheet.cell(sheet.max_row + 1, 1).protection = Protection(locked=False)
    data = io.BytesIO()
    book.save(data)
    out.write_bytes(freeze_xlsx(data.getvalue(), modified) if modified else data.getvalue())
    return out


CLAIMLESS = ("abstain", "clarify", "refuse", "refer")


def evidence_cells(ws, refs_by_role):
    """References by role as Evidence rows ({header: value} each), the way a lawyer would type them."""
    from sai_evalset.sheets import EVIDENCE, _evidence_parts

    names = [header.split(" · ")[0] for header in EVIDENCE.get(ws.pack.id, EVIDENCE["generic"])][2:]
    return [{"role": role, **{name: value for name, value in zip(names, _evidence_parts(ref, ws.pack)) if value}}
            for role in ("required", "acceptable", "forbidden") for ref in refs_by_role.get(role) or []]


def signed(ws, sheet, *, drafts=None):
    """fill()'s cases and evidence for a label sheet signed as its drafts say: accept where the drafts show, and on a
    blind row, where they're hidden, the same values written."""
    from sai_evalset.build import build

    drafts = drafts or {case["case_id"]: case for case in build(ws, write=False).cases}
    cases, evidence = {}, {}
    for case_id in sheet.cases:
        if case_id not in sheet.blind:
            cases[case_id] = {"action": "accept"}
            continue
        case = drafts[case_id]
        expected = case.get("expected") or {}
        cases[case_id] = {"action": "write", "as_of": case.get("as_of")}
        if case["kind"] != "retrieval":
            cases[case_id].update(behaviour=expected.get("behavior"), premise=expected.get("premise") or "ok")
        evidence[case_id] = evidence_cells(ws, expected.get("evidence") or {})
    return {"cases": cases, "evidence": evidence}


def label_all(ws, tmp_path, *, disagree=(), retire=(), modified=None):
    """Label sheets for L1 and L2, filled and merged: every draft accepted where it shows and written where it's hidden
    (a blind row), except that L2 gives another behaviour for each (case_id, "behavior") in `disagree`, and L1 retires
    each case id in `retire`; then a confirm sheet for L1,
    answered yes and merged."""
    from sai_evalset.build import build
    from sai_evalset.merge import merge
    from sai_evalset.sheets import issue
    from tests.xlsx import cells

    drafts = {case["case_id"]: case for case in build(ws, write=False).cases}
    files = []
    for sheet in issue(ws, task="label", labellers=["L1", "L2"]):
        given = signed(ws, sheet, drafts=drafts)
        values, evidence = given["cases"], given["evidence"]
        for case_id in sheet.cases:
            behavior = (drafts[case_id].get("expected") or {}).get("behavior")
            if sheet.labeller == "L1" and case_id in retire:
                values[case_id] = {"action": "retire"}
                evidence.pop(case_id, None)
            elif sheet.labeller == "L2" and (case_id, "behavior") in disagree:
                other = "answer" if behavior in CLAIMLESS else "abstain"
                action = "write" if case_id in sheet.blind else "edit"
                values[case_id] = {**values[case_id], "action": action, "behaviour": other}
                evidence[case_id] = [] if other in CLAIMLESS else \
                    [{"role": "required", "document": "31/2099/QH99", "article": "7"}]
        files.append(fill(sheet.path, tmp_path / f"{ws.root.name}-{sheet.sheet_id}.xlsx", cases=values,
                          evidence=evidence or None, modified=modified))
    merge(Workspace.open(ws.root), files)
    for sheet in issue(Workspace.open(ws.root), task="confirm", labellers=["L1"], dev_share=1.0):
        answers = {(row["case_id"], row["item"]): "yes" for row in cells(sheet.path, "Confirm")}
        merge(Workspace.open(ws.root), [fill(sheet.path, tmp_path / f"{ws.root.name}-{sheet.sheet_id}.xlsx",
                                             confirm=answers, modified=modified)])
    return Workspace.open(ws.root)


def mixed(n=6):
    """Cases whose drafts alternate answer and abstain, each on its own article."""
    from tests.plans import qa_draft

    return [qa_draft(case_id=f"qa-k-{k:02d}", question=f"Câu hỏi thứ {k} về thời hạn?",
                     expected={"behavior": "answer", "evidence": {"required": [f"31/2099/QH99#d{10 + k}"]},
                               "reference_answer": "Có."} if k % 2 else
                     {"behavior": "abstain", "evidence": {"forbidden": ["77/2099/NĐ-CP"]}, "reference_answer": "Không."})
            for k in range(1, n + 1)]


def replan(ws, **changes):
    """The set's plan.yaml with `changes` made, as the plan's owner would make them after labelling."""
    path = ws.root / "plan.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data.update(changes)
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return Workspace.open(ws.root)


def labelled_set(tmp_path, cases, *, disagree=(), retire=(), name="set", modified=None, **plan_changes):
    """A set split, then labelled by label_all."""
    return label_all(split_set(tmp_path, cases, name=name, **plan_changes), tmp_path, disagree=disagree, retire=retire,
                     modified=modified)


def write_cases(ws, cases, name="qa.yaml"):
    (ws.root / "cases" / name).write_text(yaml.safe_dump(cases, allow_unicode=True, sort_keys=False), encoding="utf-8")
