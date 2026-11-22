"""sheet: the XLSX sheets experts fill in, one per labeller, and the record that binds each of their rows to what it shows.

**Label sheets** hold the test and holdout cases (and a --dev-share of dev cases) that have a gating item not yet signed:
not the engine's variants or derived cases, nor inheriting conversations and authored variants (confirm sheets ask
about those), nor retired cases or cases already on a label sheet not merged yet. A blind double share of them,
stratified by draft behaviour, goes to two labellers each with the drafts hidden; the first of the pair also writes the
reference answer, rubric and documents_ok, which are labelled once. Every other case goes to one labeller.

**Confirm sheets** ask yes or no: history_neutral for an inheriting conversation, documents_ok for one whose turns carry
documents, variant_ok for an authored variant.

Each sheet has the guide (references/labelling-guide.md, filled in), the bound tabs (Cases, Evidence, Rubric, Turns,
Confirm), and the very hidden Lists and _meta. A bound tab is protected, with only the cells an expert fills unlocked,
and each list column checks its values against Lists. Every cell is text: one that starts like a formula is stored with
a quote prefix (COPIED.md, "Ported code"). The record, sheets/issued/<sheet_id>.json, binds each row to its case's
case_sha and each item's draft by item_sha, and rows_sha covers every locked cell, so merge knows a row that changed.
The workbook's bytes depend only on its content and the day it was issued.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import random
import re
import unicodedata
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import openpyxl
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Protection
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from .build import BUILT, build
from .labels import SIGNED, current, gating_items, read_events
from .limits import CELL_MAX_CHARS, EVIDENCE_BLANK_ROWS
from .model import BEHAVIORS, EVIDENCE_ROLES, LABELLER, PREMISES, WEIGHTS
from .packs import RefError
from .refusals import Refusal
from .split import retired
from .workspace import Workspace, atomic_write, dumps_json, dumps_jsonl

TASKS = ("label", "adjudicate", "confirm")
ACTIONS = ("accept", "edit", "write", "reject", "unsure", "retire")
RUBRIC_ACTIONS = ("accept", "edit", "delete")
YES_NO = ("yes", "no")
FORMULA_LEADS = ("=", "+", "-", "@", "\t", "\r")
GUIDE_FIELDS = ("label", "labeller", "task", "as_of", "cases", "blind")
GUIDE = Path(__file__).resolve().parents[2] / "references" / "labelling-guide.md"
ISSUED = "sheets/issued"
DASH = "—"
TEXT_FORMATTED = frozenset({"as_of", "version", "annex", "article", "clause", "point", "part"})
GUIDE_TAB = "Hướng dẫn"
CASES = ("case_id", "split", "kind", "question · câu hỏi", "conversation · hội thoại", "documents · tài liệu",
         "draft behaviour", "draft premise", "draft as_of", "draft reference answer", "behaviour · hành vi",
         "premise · tiền đề", "as_of · ngày áp dụng", "reference answer · câu trả lời mẫu", "documents_ok · tài liệu đúng",
         "action · thao tác", "comment · ghi chú")
EVIDENCE = {"vn-legal": ("case_id", "role · vai trò", "document · số văn bản", "annex · phụ lục", "article · điều",
                         "clause · khoản", "point · điểm", "version · phiên bản"),
            "generic": ("case_id", "role", "document", "part", "version")}
COLUMNS: dict[str, tuple[str, ...]] = {
    "Cases": CASES, "Evidence": EVIDENCE["vn-legal"],
    "Rubric": ("case_id", "id", "draft text", "draft weight", "draft veto", "text", "weight", "veto", "action", "comment"),
    "Turns": ("case_id", "n", "role", "text"),
    "Confirm": ("case_id", "item", "question", "context", "answer · trả lời", "comment"),
    "Disputes": ("case_id", "item", "question · câu hỏi", "value 1", "value 2", "decision · quyết định",
                 "value · giá trị", "comment · ghi chú"),
}
EDITABLE: dict[str, frozenset[str]] = {
    "Disputes": frozenset({"decision", "value", "comment"}),
    "Cases": frozenset({"behaviour", "premise", "as_of", "reference answer", "documents_ok", "action", "comment"}),
    "Evidence": frozenset({"case_id", "role", "document", "annex", "article", "clause", "point", "part", "version"}),
    "Rubric": frozenset({"text", "weight", "veto", "action", "comment"}),
    "Turns": frozenset(),
    "Confirm": frozenset({"answer", "comment"}),
}
BOUND = ("Cases", "Rubric", "Turns", "Confirm", "Disputes")    # the tabs a record binds; Evidence rows are written
DECISIONS = ("1", "2", "write")
LISTS = {"behaviour": BEHAVIORS, "premise": PREMISES, "action": ACTIONS, "yes/no": YES_NO, "role": EVIDENCE_ROLES,
         "weight": WEIGHTS, "rubric action": RUBRIC_ACTIONS, "decision": DECISIONS}
CHECKED = {("Cases", "behaviour"): "behaviour", ("Cases", "premise"): "premise", ("Cases", "action"): "action",
           ("Cases", "documents_ok"): "yes/no", ("Evidence", "role"): "role", ("Rubric", "weight"): "weight",
           ("Rubric", "veto"): "yes/no", ("Rubric", "action"): "rubric action", ("Confirm", "answer"): "yes/no",
           ("Disputes", "decision"): "decision"}
QUESTIONS = {
    "history_neutral": "Do the earlier turns leave the answer to the last question as it is? · Các lượt trước có giữ "
                       "nguyên câu trả lời cho câu hỏi cuối không?",
    "documents_ok": "Does the case rest on the right documents? · Trường hợp có dựa đúng tài liệu không?",
    "variant_ok": "Does this wording ask what the case it rewords asks? · Cách hỏi này có hỏi đúng điều câu gốc hỏi "
                  "không?",
    "reconfirm": "Is the case still right as it stands, law and answer? · Trường hợp này còn đúng như hiện tại, cả "
                 "căn cứ lẫn câu trả lời, không?",
}
ITEM_QUESTIONS = {"behavior": "How should the agent behave? · Trợ lý nên xử lý thế nào?",
                  "premise": "Is the question's premise right? · Tiền đề của câu hỏi có đúng không?",
                  "evidence": "Which provisions must the answer rest on? · Câu trả lời phải dựa trên căn cứ nào?"}


@dataclass
class Issued:
    sheet_id: str
    labeller: str
    task: str
    path: Path
    cases: list[str]
    blind: list[str] = field(default_factory=list)


def normalize_cell(text: str) -> str:
    """What a round trip through a spreadsheet may change: line ends, the composition of accents, outer spaces."""
    return unicodedata.normalize("NFC", str(text).replace("\r\n", "\n").replace("\r", "\n")).strip()


def put_text(cell, text: str) -> None:
    """A text cell, never a formula: one that starts like a formula keeps a quote prefix."""
    cell.value = ILLEGAL_CHARACTERS_RE.sub("", text)
    cell.data_type = "s"
    if cell.value.startswith(FORMULA_LEADS):
        cell.quotePrefix = True


def item_sha(value: object) -> str:
    return hashlib.sha256(dumps_json(value)).hexdigest()


def read_cell(value: object) -> str:
    """A cell's value as text, whatever type a spreadsheet saved it as: a date as ISO, a bool as yes or no, a whole
    number without its ".0"; "" for an empty cell."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return normalize_cell(str(value))


def rows_sha(book) -> str:
    """The sha256 over every bound row's locked cells, read as text: what the expert can't change. A row left blank
    (a spreadsheet may add some below the last) counts for nothing."""
    rows = []
    for tab in BOUND:
        if tab not in book.sheetnames:
            continue
        for row in book[tab].iter_rows(min_row=2, max_col=len(COLUMNS[tab])):
            if any(read_cell(cell.value) for cell in row):
                rows.append([tab] + [read_cell(cell.value) for cell in row if cell.protection.locked])
    return hashlib.sha256(dumps_json(rows)).hexdigest()


def freeze_xlsx(data: bytes, on: date) -> bytes:
    """The workbook with every zip entry dated 1980-01-01 and its core properties created and modified `on`: the same
    content gives the same bytes."""
    stamp = f"{on.isoformat()}T00:00:00Z".encode("ascii")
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


def _count(share: float, n: int) -> int:
    return math.ceil(round(share * n, 9))                # 0.3 × 10 is 3.0000000000000004


def _behaviour(case: Mapping) -> str:
    return (case.get("expected") or {}).get("behavior") or case["kind"]


def _doubled(cases: Sequence[Mapping], wanted: int, rng: random.Random) -> set[str]:
    """`wanted` cases stratified by draft behaviour: one of each behaviour while the total allows, the largest strata
    first (ties alphabetical), the rest by largest remainder."""
    strata: dict[str, list[str]] = {}
    for case in cases:
        strata.setdefault(_behaviour(case), []).append(case["case_id"])
    counts = dict.fromkeys(strata, 0)
    for name in sorted(strata, key=lambda s: (-len(strata[s]), s)):
        if sum(counts.values()) < wanted:
            counts[name] = 1
    left = wanted - sum(counts.values())
    room = {name: len(members) - counts[name] for name, members in strata.items()}
    if left > 0 and sum(room.values()):
        shares = {name: left * room[name] / sum(room.values()) for name in strata}
        extra = {name: int(share) for name, share in shares.items()}
        for name in sorted(strata, key=lambda s: (-(shares[s] - extra[s]), s))[:left - sum(extra.values())]:
            extra[name] += 1
        for name in strata:
            counts[name] += min(extra[name], room[name])
    return {case_id for name in sorted(strata) for case_id in rng.sample(sorted(strata[name]), counts[name])}


def _documents(case: Mapping) -> list[tuple[int | None, dict]]:
    """A case's documents, with the turn that carries each (None for a qa case's)."""
    found = [(None, document) for document in case.get("documents") or []]
    for turn in (case.get("input") or {}).get("turns") or []:
        found += [(turn["n"], document) for document in turn["user"].get("documents") or []]
    return found


def _documents_text(case: Mapping) -> str:
    lines = [(f"turn {n}: " if n is not None else "") + f"{document.get('name')} — "
             f"{document.get('corpus_id') or 'not in the corpus map'}" for n, document in _documents(case)]
    return "\n".join(lines) or DASH


def _messages(case: Mapping, *, whole: bool = False) -> list[tuple[int, str, str]]:
    """A conversation's messages before its question (with it, when whole): (n, role, text), tool calls named."""
    given = case.get("input") or {}
    found = []
    for turn in given.get("turns") or []:
        if turn["n"] >= given.get("target_turn", 0):
            if whole:
                found.append((turn["n"], "user", turn["user"]["text"]))
            continue
        found.append((turn["n"], "user", turn["user"]["text"]))
        reply = turn.get("assistant")
        if reply is not None:
            calls = ", ".join(call["name"] for call in reply.get("tool_calls") or [])
            found.append((turn["n"], "assistant", (f"[tools: {calls}] " if calls else "") + (reply.get("text") or "")))
    return found


def _cut(text: str, case_id: str) -> str:
    if len(text) <= CELL_MAX_CHARS:
        return text
    note = f"… (cut here: `show {case_id}` prints it whole)"
    return text[:CELL_MAX_CHARS - len(note)] + note


def _evidence_parts(ref: str, pack) -> list[str | None]:
    """A reference as the Evidence tab's cells: vn-legal's document, annex, article, clause, point and version, or
    generic's document, part and version."""
    width = len(EVIDENCE.get(pack.id, EVIDENCE["generic"])) - 2
    try:
        parsed = pack.parse_ref(ref)
    except RefError:
        return [ref] + [None] * (width - 1)
    version = parsed.pin.isoformat() if parsed.pin else None
    if pack.id != "vn-legal":
        return [parsed.doc, parsed.path, version]
    annex = article = clause = point = None
    for part in (parsed.path or "").split("."):
        if part.startswith("pl"):
            annex = part[2:]
        elif part.startswith("d") and article is None:
            article = part[1:]
        elif part.startswith("k") and part[1:2].isdigit():
            clause = part[1:]
        elif part:
            point = part
    return [parsed.doc, annex, article, clause, point, version]


class _Tab:
    """One tab being written: its headers, and a row at a time with the cells an expert fills unlocked."""

    def __init__(self, book, title: str, headers: Sequence[str]) -> None:
        self.sheet = book.create_sheet(title)
        self.short = [header.split(" · ")[0] for header in headers]
        for column, header in enumerate(headers, 1):
            put_text(self.sheet.cell(1, column), header)
        self.rows = 1

    def add(self, values: Mapping[str, str | None], *, open_: Sequence[str] = ()) -> int:
        self.rows += 1
        for column, name in enumerate(self.short, 1):
            cell = self.sheet.cell(self.rows, column)
            if values.get(name) is not None:
                put_text(cell, values[name])
            if name in open_:
                cell.protection = Protection(locked=False)
                if name in TEXT_FORMATTED:                  # what an expert types stays text: "01/02/2099", "7"
                    cell.number_format = "@"
        return self.rows

    def seal(self) -> None:
        self.sheet.protection.sheet = True
        for (tab, name), listed in CHECKED.items():
            if tab == self.sheet.title and name in self.short and self.rows > 1:
                column = get_column_letter(self.short.index(name) + 1)
                source = get_column_letter(list(LISTS).index(listed) + 1)
                rule = DataValidation(type="list", formula1=f"=Lists!${source}$2:${source}${len(LISTS[listed]) + 1}",
                                      allow_blank=True)
                self.sheet.add_data_validation(rule)
                rule.add(f"{column}2:{column}{self.rows}")


def _check_labellers(plan, task: str, labellers: Sequence[str]) -> None:
    role = "adjudicator" if task == "adjudicate" else "expert"
    known = {(entry["id"], entry["role"]) for entry in plan.labellers}       # one id may hold both roles
    if not labellers:
        raise Refusal("labeller", what="no labeller given")
    for given in labellers:
        if not LABELLER.fullmatch(given):
            raise Refusal("labeller", what="a value given as a labeller isn't a labeller id")
        if (given, role) not in known:
            raise Refusal("labeller", what=f"{given} isn't one of the plan's {role}s")
    if len(set(labellers)) != len(labellers):
        raise Refusal("labeller", what="a labeller is given twice")


def issue(ws: Workspace, *, task: str, labellers: Sequence[str], double: float | None = None,
          dev_share: float = 0.0) -> list[Issued]:
    plan, _ = ws.plan()
    if plan is None:
        raise Refusal("bad-input", name="plan.yaml", problem="isn't valid yet: run `check` to see what to fix")
    if task not in TASKS:
        raise Refusal("bad-input", name=f"--task {task}", problem=f"isn't a sheet's task: {', '.join(TASKS)}")
    _check_labellers(plan, task, labellers)
    share = plan.double_share if double is None else double
    if not (0 <= share <= 1 and 0 <= dev_share <= 1):
        raise Refusal("bad-input", name="--double or --dev-share", problem="a share from 0 to 1: 0.2 is a fifth")
    if task == "label" and share > 0 and len(labellers) < 2:
        raise Refusal("bad-input", name="--labellers", problem="name two experts, or set labelling.double_share: 0 in "
                                                               "the plan (agreement can't be measured then)")
    built = build(ws, write=False)
    if not any(case.get("split") for case in built.cases):
        raise Refusal("no-splits")
    written = ws.root / BUILT                # the drafts' content, not today's eligibility, makes a build stale
    on_file = {case["case_id"]: case["case_sha"] for case in map(json.loads, written.read_text(encoding="utf-8")
                                                                .splitlines())} if written.is_file() else None
    if on_file != {case["case_id"]: case["case_sha"] for case in built.cases}:
        raise Refusal("stale-build")
    entries = ws.data.setdefault("sheets", [])
    seed = ws.data["seed"]
    pending = {row["case_id"] for entry in entries if entry["task"] == task and entry.get("merged") is None
               for row in _record(ws, entry["id"])["rows"]} if task == "label" else set()
    compiled = {case["case_id"]: case for case in built.cases}
    events = read_events(ws)
    wanted = {"label": _labelled, "confirm": lambda case: bool(confirm_rows(case, compiled, ws.today)),
              "adjudicate": lambda case: any(_disputes(case, events, adjudicator, seed) for adjudicator in labellers)}
    usable = [case for case in built.cases if not retired(case) and case["case_id"] not in pending and wanted[task](case)]
    dev = sorted((case for case in usable if case["split"] == "dev"), key=lambda case: case["case_id"])
    chosen = [case for case in usable if case["split"] in ("test", "holdout")]
    chosen += random.Random(f"{seed}:dev-share").sample(dev, _count(dev_share, len(dev)))
    chosen.sort(key=lambda case: case["case_id"])
    number = 1 + max((entry.get("round", 0) for entry in entries if entry["task"] == task), default=0)
    doubled = _doubled(chosen, _count(share, len(chosen)), random.Random(f"{seed}:double:{number}")) \
        if task == "label" and len(labellers) > 1 else set()
    on: dict[str, list[tuple[dict, bool, bool]]] = {labeller: [] for labeller in labellers}    # (case, blind, primary)
    for i, case_id in enumerate(sorted(doubled)):
        on[labellers[i % len(labellers)]].append((compiled[case_id], True, True))
        on[labellers[(i + 1) % len(labellers)]].append((compiled[case_id], True, False))
    rest = [case for case in chosen if case["case_id"] not in doubled]
    random.Random(f"{seed}:assign:{number}").shuffle(rest)
    for i, case in enumerate(rest):
        able = [name for name in labellers if task != "adjudicate" or _disputes(case, events, name, seed)]
        on[able[i % len(able)]].append((case, False, True))   # an adjudicator never decides a case they labelled
    issued = []
    for labeller in labellers:
        rows = sorted(on[labeller], key=lambda item: item[0]["case_id"])
        if not rows:
            continue
        nn = 1 + sum(entry["task"] == task and entry["labeller"] == labeller for entry in entries)
        sheet_id = f"{task}-{labeller}-{nn:02d}"
        data, record = _workbook(ws, plan, task, labeller, sheet_id, rows, compiled, events)
        path = ws.root / ISSUED / f"{sheet_id}.xlsx"
        atomic_write(path, data)
        ws.write_derived(f"{ISSUED}/{sheet_id}.json", dumps_json(record))
        entries.append({"id": sheet_id, "task": task, "labeller": labeller, "issued": ws.today.isoformat(),
                        "file": f"{ISSUED}/{sheet_id}.xlsx", "sha256": hashlib.sha256(data).hexdigest(),
                        "merged": None, "round": number})
        ws.save()
        issued.append(Issued(sheet_id, labeller, task, path, [case["case_id"] for case, _, _ in rows],
                             [case["case_id"] for case, blind, _ in rows if blind]))
    return issued


def _record(ws: Workspace, sheet_id: str) -> dict:
    return json.loads((ws.root / ISSUED / f"{sheet_id}.json").read_text(encoding="utf-8"))


def _unsigned(case: Mapping, item: str) -> bool:
    label = (case.get("labels") or {}).get(item) or {}
    return label.get("origin") not in SIGNED or bool(label.get("disputed"))


def _labelled(case: Mapping) -> bool:
    """A case a label sheet asks about: one of its gating items is neither signed nor disputed (a dispute goes to an
    adjudicator)."""
    labels = case.get("labels") or {}
    return any(_unsigned(case, item) and not (labels.get(item) or {}).get("disputed") for item in gating_items(case))


def _disputes(case: Mapping, events: Sequence[Mapping], adjudicator: str, seed: int) -> list[tuple[str, list]]:
    """The case's disputed items this adjudicator didn't label, each with the two values in a seeded order."""
    latest: dict[str, dict[str, object]] = {}
    for event in current(events, case):
        if event["kind"] != "adjudicate" and event["item"] != "comment":
            latest.setdefault(event["item"], {})[event["labeller"]] = event["action"] if event["item"] == "case" \
                else event["value"]
    found = []
    for item, label in sorted((case.get("labels") or {}).items()):
        by = latest.get(item, {})
        if not label.get("disputed") or adjudicator in label.get("by", []) or adjudicator in by or len(by) < 2:
            continue
        values = [by[name] for name in sorted(by)[:2]]
        random.Random(f"{seed}:adjudicate:{case['case_id']}:{item}").shuffle(values)
        found.append((item, values))
    return found


def _shown(value: object) -> str:
    """A labelled value as an adjudicator reads it: evidence one reference a line, never who gave it."""
    if isinstance(value, Mapping):
        lines = [f"{role}: {ref}" for role in EVIDENCE_ROLES for ref in value.get(role) or []]
        return "\n".join(lines + ([f"as_of: {value['as_of']}"] if value.get("as_of") else [])) or DASH
    return DASH if value is None else str(value)


def _guide(ws: Workspace, plan, task: str, labeller: str, rows: Sequence) -> list[str]:
    if not GUIDE.is_file():
        raise Refusal("bad-input", name="references/labelling-guide.md", problem="is missing from the skill: install "
                                                                                 "the skill whole")
    values = {"label": ws.data.get("label", ""), "labeller": labeller, "task": task,
              "as_of": plan.as_of.isoformat() if plan.as_of else "each case's as_of", "cases": str(len(rows)),
              "blind": str(sum(1 for _, blind, _ in rows if blind))}
    text = GUIDE.read_text(encoding="utf-8")
    for name in GUIDE_FIELDS:
        text = text.replace("{" + name + "}", values[name])
    return [paragraph.strip().lstrip("# ") for paragraph in re.split(r"\n\s*\n", text) if paragraph.strip()]


def _workbook(ws: Workspace, plan, task: str, labeller: str, sheet_id: str, rows: Sequence,
              compiled: Mapping[str, dict], events: Sequence[Mapping]) -> tuple[bytes, dict]:
    book = openpyxl.Workbook()
    guide = book.active
    guide.title = GUIDE_TAB
    for n, paragraph in enumerate(_guide(ws, plan, task, labeller, rows), 1):
        put_text(guide.cell(n, 1), paragraph)
    record_rows: list[dict] = []
    tabs: list[_Tab] = []
    if task == "label":
        cases_tab = _Tab(book, "Cases", CASES)
        evidence_tab = _Tab(book, "Evidence", EVIDENCE.get(ws.pack.id, EVIDENCE["generic"]))
        rubric_tab = _Tab(book, "Rubric", COLUMNS["Rubric"])
        turns_tab = None
        tabs += [cases_tab, evidence_tab, rubric_tab]
        for case, blind, primary in rows:
            binding = {"case_id": case["case_id"], "case_sha": case["case_sha"], "blind": blind, "primary": primary}
            history = "\n".join(f"{n} · {role}: {text}" for n, role, text in _messages(case))
            if len(history) > CELL_MAX_CHARS:
                if turns_tab is None:
                    turns_tab = _Tab(book, "Turns", COLUMNS["Turns"])
                    tabs.append(turns_tab)
                for n, role, text in _messages(case, whole=True):
                    row = turns_tab.add({"case_id": case["case_id"], "n": str(n), "role": role,
                                         "text": _cut(text, case["case_id"])})
                    record_rows.append({"tab": "Turns", "row": row, "items": {}, **binding})
                history = "see the Turns tab"
            record_rows.append(_case_row(cases_tab, case, blind, primary, history or DASH))
            for ref_role in () if blind else EVIDENCE_ROLES:
                for ref in ((case.get("expected") or {}).get("evidence") or {}).get(ref_role) or []:
                    evidence_tab.add({"case_id": case["case_id"], evidence_tab.short[1]: ref_role,
                                      **dict(zip(evidence_tab.short[2:], _evidence_parts(ref, ws.pack)))},
                                     open_=evidence_tab.short)
            for _ in range(EVIDENCE_BLANK_ROWS):
                evidence_tab.add({"case_id": case["case_id"]}, open_=evidence_tab.short)
            for item in (case.get("expected") or {}).get("rubric") or [] if primary else []:
                row = rubric_tab.add({"case_id": case["case_id"], "id": item["id"], "draft text": item["text"],
                                      "draft weight": item["weight"], "draft veto": "yes" if item.get("veto") else "no"},
                                     open_=("text", "weight", "veto", "action", "comment"))
                record_rows.append({"tab": "Rubric", "row": row, "items": {f"rubric:{item['id']}": item_sha(item)},
                                    **binding})
    elif task == "adjudicate":
        disputes_tab = _Tab(book, "Disputes", COLUMNS["Disputes"])
        evidence_tab = None
        tabs.append(disputes_tab)
        for case, _, _ in rows:
            for item, values in _disputes(case, events, labeller, ws.data["seed"]):
                row = disputes_tab.add({"case_id": case["case_id"], "item": item,
                                        "question": _cut(f"{ITEM_QUESTIONS.get(item, item)}\n{case.get('question')}",
                                                         case["case_id"]),
                                        "value 1": _cut(_shown(values[0]), case["case_id"]),
                                        "value 2": _cut(_shown(values[1]), case["case_id"])},
                                       open_=("decision", "value", "comment"))
                record_rows.append({"tab": "Disputes", "row": row, "case_id": case["case_id"],
                                    "case_sha": case["case_sha"], "items": {item: item_sha(values)}, "values": values,
                                    "blind": False, "primary": True})
                if item == "evidence":                  # for evidence written anew
                    if evidence_tab is None:
                        evidence_tab = _Tab(book, "Evidence", EVIDENCE.get(ws.pack.id, EVIDENCE["generic"]))
                        tabs.append(evidence_tab)
                    for _ in range(EVIDENCE_BLANK_ROWS):
                        evidence_tab.add({"case_id": case["case_id"]}, open_=evidence_tab.short)
    else:
        confirm_tab = _Tab(book, "Confirm", COLUMNS["Confirm"])
        tabs.append(confirm_tab)
        for case, _, _ in rows:
            for item, value, context in confirm_rows(case, compiled, ws.today):
                row = confirm_tab.add({"case_id": case["case_id"], "item": item, "question": QUESTIONS[item],
                                       "context": _cut(context, case["case_id"])}, open_=("answer", "comment"))
                record_rows.append({"tab": "Confirm", "row": row, "case_id": case["case_id"],
                                    "case_sha": case["case_sha"], "items": {item: item_sha(value)}, "blind": False,
                                    "primary": True})
    for tab in tabs:
        tab.seal()
    lists = book.create_sheet("Lists")
    for column, (name, values) in enumerate(LISTS.items(), 1):
        for n, value in enumerate((name, *values), 1):
            put_text(lists.cell(n, column), value)
    lists.sheet_state = "veryHidden"
    sha = rows_sha(book)
    meta = book.create_sheet("_meta")
    for n, (key, value) in enumerate((("sheet_id", sheet_id), ("task", task), ("labeller", labeller),
                                      ("set", ws.data.get("label", "")), ("issued", ws.today.isoformat()),
                                      ("rows_sha", sha), ("layout", "1")), 1):
        put_text(meta.cell(n, 1), key)
        put_text(meta.cell(n, 2), value)
    meta.sheet_state = "veryHidden"
    out = io.BytesIO()
    book.save(out)
    record = {"id": sheet_id, "task": task, "labeller": labeller, "issued": ws.today.isoformat(), "rows_sha": sha,
              "rows": record_rows}
    return freeze_xlsx(out.getvalue(), ws.today), record


def _case_row(tab: _Tab, case: Mapping, blind: bool, primary: bool, history: str) -> dict:
    """One row of the Cases tab, and its binding: the items this labeller signs on it."""
    expected = case.get("expected") or {}
    evidence = expected.get("evidence") or {}
    claims = case["kind"] != "retrieval"
    documents = _documents(case)
    case_id = case["case_id"]
    values = {"case_id": case_id, "split": case.get("split"), "kind": case["kind"],
              "question": _cut(case.get("question") or DASH, case_id), "conversation": history,
              "documents": _cut(_documents_text(case), case_id), "draft behaviour": DASH, "draft premise": DASH,
              "draft as_of": DASH, "draft reference answer": DASH}
    if not blind:
        values.update({"draft behaviour": (expected.get("behavior") or DASH) if claims else DASH,
                       "draft premise": (expected.get("premise") or DASH) if claims else DASH,
                       "draft as_of": case.get("as_of") or DASH})
    if claims and primary:
        values["draft reference answer"] = _cut(expected.get("reference_answer") or DASH, case_id)
    open_ = ["as_of", "action", "comment"]
    if claims:
        open_ += ["behaviour", "premise"]
    else:
        values.update(behaviour=DASH, premise=DASH)
    if claims and primary:
        open_.append("reference answer")
    else:
        values["reference answer"] = DASH
    if documents and primary:
        open_.append("documents_ok")
    else:
        values["documents_ok"] = DASH
    items = {"evidence": item_sha({"required": evidence.get("required") or [], "acceptable": evidence.get("acceptable")
                                   or [], "forbidden": evidence.get("forbidden") or [], "as_of": case.get("as_of")})}
    if claims:
        items.update(behavior=item_sha(expected.get("behavior")), premise=item_sha(expected.get("premise")))
        if primary:
            items["reference_answer"] = item_sha(expected.get("reference_answer"))
    if documents and primary:
        items["documents_ok"] = item_sha([document for _, document in documents])
    row = tab.add(values, open_=open_)
    return {"tab": "Cases", "row": row, "case_id": case_id, "case_sha": case["case_sha"], "items": items,
            "blind": blind, "primary": primary}


def confirm_rows(case: Mapping, compiled: Mapping[str, dict], today: date) -> list[tuple[str, object, str]]:
    """The confirm rows a case still needs: (item, the value it binds to, the context shown). A protected case past
    its expires_on needs a reconfirm row."""
    found = []
    if case.get("inherits"):
        history = "\n".join(f"{n} · {role}: {text}" for n, role, text in _messages(case))
        found.append(("history_neutral", case["input"]["turns"], f"{history}\n→ {case.get('question')}"))
        documents = _documents(case)
        if documents:
            found.append(("documents_ok", [document for _, document in documents], _documents_text(case)))
    elif case.get("origin") == "variant" and not case.get("generated"):
        parent = compiled.get(case.get("variant_of")) or {}
        found.append(("variant_ok", {"question": case.get("question"), "of": parent.get("question")},
                      f"{parent.get('question')}\n→ {case.get('question')}"))
    found = [row for row in found if _unsigned(case, row[0])]
    if case.get("split") in ("test", "holdout") and case.get("expires_on") and case["expires_on"] < today.isoformat():
        expected = case.get("expected") or {}
        found.append(("reconfirm", expected, f"{case.get('question')}\n→ {expected.get('behavior') or DASH}: "
                                             f"{expected.get('reference_answer') or DASH}"))
    return found
