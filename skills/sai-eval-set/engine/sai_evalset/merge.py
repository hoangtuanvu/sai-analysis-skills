"""merge: returned sheets read back into label events, every file checked before any is merged.

A returned workbook must be one this set issued and hasn't merged (sheet-unknown, sheet-merged), with its rows and every
locked cell as issued (sheet-rows, by rows_sha), on cases whose content hasn't changed since (sheet-stale). Every value is
then read by its type and checked: values from the lists, real dates, references that read (a lawyer's "Nghị định số
15/2099/ND-CP", "Điều 5", "2.", "a)" read as 15/2099/NĐ-CP#d5.k2.a, and a path the document cell names fills the
blank cells), documents the status table and corpus map hold, no formula anywhere, no personal data in the free text. Any problem refuses the whole batch (sheet-values), naming rows and
columns, never what they hold.

A Cases row's action decides its events:
- accept takes every draft, and a value written that differs from its draft is refused;
- edit takes each filled cell and the draft for a blank one; the Evidence rows are the evidence (a row not blind shows
  the drafts' references, prefilled);
- on a blind row, where the drafts are hidden, accept is refused, and so is a blank behaviour, premise or as_of, or no
  Evidence row unless the behaviour written is one that rests on no evidence: the labeller's own values, or nothing
  (only a reference answer and documents_ok, shown to the first of the pair, may be left to their drafts);
- write takes what was written, and needs the behaviour and as_of;
- reject, unsure and retire give one event, item `case`; a blank action, none, and a row (Cases or Rubric) whose
  cells are filled with its action blank is refused.
An answer with no required evidence is refused unless the comment names the law (the evidence then stays unsigned). Each
item gives one event (a comment too), bound to the record's case_sha and item_sha. labelled_on is the workbook's last
save when it is on or after the day the sheet went out, else the day of the merge.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import openpyxl

from .agreement import kappa
from .build import build
from .corpus import load_corpus_map
from .labels import append_events, read_events
from .model import BEHAVIORS, CLAIMLESS, EVIDENCE_ROLES, PREMISES, WEIGHTS
from .packs import RefError, as_date
from .refusals import Refusal
from .sheets import (ACTIONS, CASES, COLUMNS, DASH, DECISIONS, EVIDENCE, ISSUED, RUBRIC_ACTIONS, YES_NO, read_cell,
                     rows_sha)
from .status import load_status
from .workspace import Workspace, atomic_write

RETURNED = "sheets/returned"
NAMED = 5                         # a refusal names this many cases, then counts the rest
_DMY = re.compile(r"(\d{1,2})/(\d{1,2})/(\d{4})")
_PATH_PARTS = {"annex": (r"[1-9][0-9]{0,2}", ("phụ lục", "phu luc"), "pl"),
               "article": (r"[1-9][0-9]{0,3}[a-z]?", ("điều", "dieu"), "d"),
               "clause": (r"[1-9][0-9]{0,2}[a-z]?", ("khoản", "khoan"), "k"),
               "point": (r"[a-zđ][1-9]?", ("điểm", "diem"), "")}
BLIND = "a blind row needs your own values: choose write"
UNACTED = "filled, but no action: choose one, or clear the row's cells"
_CASE_CELLS = ("behaviour", "premise", "as_of", "reference answer", "documents_ok", "comment")
_COLUMN = {"behavior": "behaviour", "premise": "premise", "as_of": "as_of", "reference_answer": "reference answer"}


@dataclass
class MergeReport:
    sheet_id: str
    labeller: str
    cases: int
    events: int
    actions: Counter = field(default_factory=Counter)
    kappa: float | None = None
    pairs: int = 0


@dataclass
class _Returned:
    sheet_id: str
    labeller: str
    data: bytes
    sha: str
    events: list[dict]
    actions: Counter


def _plan(ws: Workspace):
    plan, _ = ws.plan()
    if plan is None:
        raise Refusal("bad-input", name="plan.yaml", problem="isn't valid yet: run `check` to see what to fix, then merge")
    return plan


def _some(ids: Sequence[str]) -> str:
    return ", ".join(ids[:NAMED]) + (f" and {len(ids) - NAMED} more" if len(ids) > NAMED else "")


def _date(text: str) -> str | None:
    """A date written YYYY-MM-DD or d/m/yyyy, as ISO; None for anything else."""
    found = as_date(text)
    if found is None and (match := _DMY.fullmatch(text)):
        try:
            found = date(int(match.group(3)), int(match.group(2)), int(match.group(1)))
        except ValueError:
            return None
    return found.isoformat() if found else None


def _strip(text: str, words: Sequence[str]) -> str:
    """A path part as a lawyer types it ("Điều 5", "2.", "a)"), without its word, trailing "." or ")" and spaces."""
    text = text.strip()
    for word in words:
        if text.lower().startswith(word):
            text = text[len(word):]
            break
    return text.strip().rstrip(".)").strip()


def double_kappa(events: Sequence[Mapping]) -> tuple[float | None, int]:
    """κ on the blind double share's behaviour, over the cases both of whose labellers are merged, and their count."""
    given: dict[str, dict[str, str]] = {}
    for event in events:
        if event.get("blind") and event.get("item") == "behavior":
            given.setdefault(event["case_id"], {})[event["labeller"]] = event["value"]
    pairs = [sorted(by.items()) for by in given.values() if len(by) >= 2]
    if not pairs:
        return None, 0
    return kappa([pair[0][1] for pair in pairs], [pair[1][1] for pair in pairs]), len(pairs)


class _Reader:
    """One returned workbook read into events, its problems collected rather than raised."""

    def __init__(self, ws: Workspace, plan, record: Mapping, book, cases: Mapping[str, dict], *, data: bytes,
                 merged_at: str) -> None:
        self.record, self.book, self.cases = record, book, cases
        self.pack, self.masker = ws.pack, ws.masker()
        self.status, self.corpus = load_status(ws), load_corpus_map(ws)
        self.problems: list[str] = []
        self.events: list[dict] = []
        self.actions: Counter = Counter()
        self.sha = hashlib.sha256(data).hexdigest()
        self.bindings = {(row["tab"], row["row"]): row for row in record["rows"]}
        wanted = "adjudicator" if record["task"] == "adjudicate" else "expert"     # one id may hold both roles
        roles = [entry["role"] for entry in plan.labellers if entry["id"] == record["labeller"]]
        self.role = wanted if wanted in roles else (roles[0] if roles else None)
        saved = book.properties.modified
        issued = date.fromisoformat(record["issued"])
        self.labelled_on = saved.date().isoformat() if saved is not None and saved.date() >= issued else merged_at
        self.merged_at = merged_at

    def bad(self, tab: str, row: int, column: str, why: str) -> None:
        self.problems.append(f"{tab} row {row} column {column} ({why})")

    def private(self, tab: str, row: int, column: str, text: str) -> None:
        kinds = sorted({kind for kind, _ in self.masker.find(text)})
        if kinds:
            self.bad(tab, row, column, f"personal data: {', '.join(kinds)}")

    def rows(self, tab: str) -> list[tuple[int, dict[str, str]]]:
        if tab not in self.book.sheetnames:
            return []
        sheet = self.book[tab]
        names = [read_cell(cell.value).split(" · ")[0] for cell in sheet[1]]
        found = []
        for row in sheet.iter_rows(min_row=2):
            values = {name: read_cell(cell.value) for name, cell in zip(names, row) if name}
            if any(values.values()):
                found.append((row[0].row, {name: "" if text == DASH else text for name, text in values.items()}))
        return found

    def event(self, binding: Mapping, item: str, action: str, value: object) -> None:
        self.events.append({"kind": self.record["task"], "sheet": self.record["id"], "sheet_sha": self.sha,
                            "labeller": self.record["labeller"], "role": self.role, "case_id": binding["case_id"],
                            "item": item, "action": action, "value": value, "case_sha": binding["case_sha"],
                            "item_sha": binding["items"].get(item), "blind": binding["blind"],
                            "labelled_on": self.labelled_on, "merged_at": self.merged_at})

    def formulas(self) -> None:
        for sheet in self.book.worksheets:
            names = [read_cell(cell.value).split(" · ")[0] for cell in sheet[1]]
            for row in sheet.iter_rows():
                for cell in row:
                    if cell.data_type == "f":
                        known = cell.column <= len(names) and names[cell.column - 1]
                        self.bad(sheet.title, cell.row, names[cell.column - 1] if known else cell.column_letter,
                                 "a formula")

    def holds(self, ref: str) -> bool:
        doc = ref.partition("#")[0].partition("@")[0]
        in_status = self.status is None or any(key == doc or key.startswith(doc + "#") for key in self.status)
        in_corpus = self.corpus is None or any(row.ref.partition("#")[0].partition("@")[0] == doc
                                               for row in self.corpus.rows)
        return in_status and in_corpus

    def document(self, text: str) -> tuple[str | None, dict[str, str]]:
        """A document number as written, read by the pack or the one numbered citation the text makes, and the path
        parts the cell names too ("31/2099/QH99#d7", "Điều 7 khoản 2 Luật 31/2099/QH99"), by the Evidence column they
        belong in."""
        try:
            parsed = self.pack.parse_ref(text)
        except RefError:
            docs = list(dict.fromkeys(ref.partition("#")[0] for ref in self.pack.refs_in_text(text)))
            if len(docs) != 1:
                return None, {}
            found = {}
            if self.pack.id == "vn-legal":
                for name, (shape, words, _) in _PATH_PARTS.items():
                    match = re.search(rf"(?:{'|'.join(words)})\s+({shape})(?![0-9a-zđ])", text.lower())
                    if match:
                        found[name] = match.group(1)
            return docs[0], found
        found = {}
        if self.pack.id != "vn-legal":
            found = {"part": parsed.path} if parsed.path else {}
        else:
            for part in (parsed.path or "").split("."):
                for name, (shape, _, lead) in _PATH_PARTS.items():
                    if name not in found and part.startswith(lead) and re.fullmatch(shape, part[len(lead):]):
                        found[name] = part[len(lead):]
                        break
        if parsed.pin:
            found["version"] = parsed.pin.isoformat()
        return parsed.doc, found

    def reference(self, n: int, values: Mapping[str, str]) -> str | None:
        doc, named = self.document(values.get("document", ""))
        if doc is None:
            self.bad("Evidence", n, "document", "not a document number the pack reads")
            return None
        values = dict(values)
        for name, given in named.items():         # a part the document cell names stands where its own cell is blank
            words = _PATH_PARTS[name][1] if name in _PATH_PARTS else ()
            own = _strip(values.get(name, ""), words).lower() if name in _PATH_PARTS else values.get(name, "")
            if name == "version" and own:
                own = _date(own) or own
            if not own:
                values[name] = given
            elif own != given:
                self.bad("Evidence", n, name, "differs from what the document cell names: keep one")
                return None
        if self.pack.id == "vn-legal":
            parts = []
            for name, (shape, words, lead) in _PATH_PARTS.items():
                text = _strip(values.get(name, ""), words).lower()
                if not text:
                    continue
                if not re.fullmatch(shape, text):
                    self.bad("Evidence", n, name, f"not {'an' if name in ('annex', 'article') else 'a'} {name} a law "
                                                  "has")
                    return None
                parts.append(f"{lead}{text}")
            path = ".".join(parts)
        else:
            path = values.get("part", "")
        version = values.get("version", "")
        pin = _date(version) if version else None
        if version and pin is None:
            self.bad("Evidence", n, "version", "not a date: write YYYY-MM-DD or d/m/yyyy")
            return None
        ref = doc + (f"#{path}" if path else "") + (f"@{pin}" if pin else "")
        try:
            self.pack.parse_ref(ref)
        except RefError:
            self.bad("Evidence", n, "point" if values.get("point") else "clause" if values.get("clause") else "article",
                     "not a provision path a law has")
            return None
        return ref

    def evidence(self, rows: Sequence[tuple[int, Mapping[str, str]]]) -> tuple[dict[str, list[str]], bool]:
        """The references a case's Evidence rows hold, by role, and whether any row holds one."""
        found: dict[str, list[str]] = {role: [] for role in EVIDENCE_ROLES}
        filled = False
        for n, values in rows:
            if not any(text for name, text in values.items() if name != "case_id"):
                continue
            filled = True
            role = values.get("role", "")
            if role not in EVIDENCE_ROLES:
                self.bad("Evidence", n, "role", "not one of the list's values")
            ref = self.reference(n, values)
            if ref is None or role not in EVIDENCE_ROLES:
                continue
            if role != "forbidden" and not self.holds(ref):
                self.bad("Evidence", n, "document", "not a document inputs/status.csv and corpus_map.csv hold")
            if ref not in found[role]:
                found[role].append(ref)
        return found, filled

    def case_row(self, n: int, values: Mapping[str, str], evidence_rows) -> None:
        binding = self.bindings.get(("Cases", n))
        case = self.cases.get(binding["case_id"]) if binding else None
        if binding is None or case is None:
            return
        action, comment = values.get("action", ""), values.get("comment", "")
        if comment:
            self.private("Cases", n, "comment", comment)
        if action and action not in ACTIONS:
            self.bad("Cases", n, "action", "not one of the list's values")
            return
        if not action:
            if any(values.get(name) for name in _CASE_CELLS):
                self.bad("Cases", n, "action", UNACTED)
            return
        self.actions[action] += 1
        if comment:
            self.event(binding, "comment", "comment", comment)
        if action in ("reject", "unsure", "retire"):
            self.event(binding, "case", action, None)
            return
        expected = case.get("expected") or {}
        claims = case["kind"] != "retrieval"
        drafts = {"behavior": expected.get("behavior"), "premise": expected.get("premise") or "ok",
                  "as_of": case.get("as_of"), "reference_answer": expected.get("reference_answer")}
        written: dict[str, str | None] = {}
        for key, listed in (("behavior", BEHAVIORS), ("premise", PREMISES)):
            text = values.get(_COLUMN[key], "")
            if text and text not in listed:
                self.bad("Cases", n, _COLUMN[key], "not one of the list's values")
            written[key] = text or None
        as_of = values.get("as_of", "")
        written["as_of"] = _date(as_of) if as_of else None
        if as_of and written["as_of"] is None:
            self.bad("Cases", n, "as_of", "not a date: write YYYY-MM-DD or d/m/yyyy")
        written["reference_answer"] = values.get("reference answer") or None
        if written["reference_answer"]:
            self.private("Cases", n, "reference answer", written["reference_answer"])
        documents_ok = values.get("documents_ok", "")
        if documents_ok and documents_ok not in YES_NO:
            self.bad("Cases", n, "documents_ok", "not one of the list's values")
        if action == "write" and claims:
            for key in ("behavior", "as_of"):
                if not written[key]:
                    self.bad("Cases", n, _COLUMN[key], "write needs it")
        blind = binding["blind"]
        if blind and action == "accept":
            self.bad("Cases", n, "action", BLIND)
            return
        if blind:                              # drafts hidden: a blank cell would sign a draft the labeller never saw
            for key in ("behavior", "premise", "as_of") if claims else ("as_of",):
                if not written[key]:
                    self.bad("Cases", n, _COLUMN[key], BLIND)
        resolved = {}
        for key, draft in drafts.items():
            if action == "accept" and written[key] is not None and written[key] != draft:
                self.bad("Cases", n, _COLUMN[key], "differs from the draft: choose edit")
            resolved[key] = draft if action == "accept" or written[key] is None else written[key]
        draft_evidence = {role: list((expected.get("evidence") or {}).get(role) or []) for role in EVIDENCE_ROLES}
        refs, filled = self.evidence(evidence_rows)
        if blind and not filled and (not claims or written["behavior"] not in CLAIMLESS):
            self.bad("Cases", n, "evidence", BLIND)
            return
        if action == "accept":
            if filled and {role: sorted(refs[role]) for role in refs} != \
                    {role: sorted(draft_evidence[role]) for role in draft_evidence}:
                self.bad("Cases", n, "action", "its Evidence rows differ from the draft: choose edit")
            refs = draft_evidence
        behavior = resolved["behavior"]
        unsigned = False
        if claims and behavior in ("answer", "partial") and not refs["required"]:
            if comment:
                unsigned = True                    # a law known by its title: the comment names it
            else:
                self.bad("Cases", n, "behaviour", f"an {behavior} rests on required evidence: add an Evidence row, "
                                                  "or name the law in the comment")
        if claims and behavior in CLAIMLESS and (refs["required"] or refs["acceptable"]):
            self.bad("Cases", n, "behaviour", f"a case expected to {behavior} rests on no required or acceptable "
                                              "evidence")
        value_of = {"behavior": behavior, "premise": resolved["premise"], "reference_answer": resolved["reference_answer"],
                    "evidence": {**refs, "as_of": resolved["as_of"]}, "documents_ok": documents_ok or "yes"}
        draft_of = {**drafts, "evidence": {**draft_evidence, "as_of": drafts["as_of"]}, "documents_ok": "yes"}
        typed = {"behavior": written["behavior"], "premise": written["premise"],
                 "reference_answer": written["reference_answer"], "documents_ok": documents_ok or None,
                 "evidence": filled or written["as_of"]}
        for item in binding["items"]:
            if item == "evidence" and unsigned:
                continue
            if action == "accept":
                done = "accept"
            elif action == "write" and typed.get(item):
                done = "write"
            else:
                done = "edit" if value_of[item] != draft_of[item] else "accept"
            self.event(binding, item, done, value_of[item])

    def rubric_row(self, n: int, values: Mapping[str, str]) -> None:
        binding = self.bindings.get(("Rubric", n))
        case = self.cases.get(binding["case_id"]) if binding else None
        action = values.get("action", "")
        if binding is None or case is None:
            return
        if not action:
            if any(values.get(name) for name in ("text", "weight", "veto", "comment")):
                self.bad("Rubric", n, "action", UNACTED)
            return
        if action not in RUBRIC_ACTIONS:
            self.bad("Rubric", n, "action", "not one of the list's values")
            return
        draft = next((item for item in (case.get("expected") or {}).get("rubric") or []
                      if item.get("id") == values.get("id")), None)
        if draft is None:
            return
        text, weight, veto = values.get("text", ""), values.get("weight", ""), values.get("veto", "")
        if weight and weight not in WEIGHTS:
            self.bad("Rubric", n, "weight", "not one of the list's values")
        if veto and veto not in YES_NO:
            self.bad("Rubric", n, "veto", "not one of the list's values")
        for column in ("text", "comment"):
            if values.get(column):
                self.private("Rubric", n, column, values[column])
        edited = {**draft, **({"text": text} if text else {}), **({"weight": weight} if weight else {}),
                  **({"veto": veto == "yes"} if veto else {})}
        if action == "accept" and edited != draft:
            self.bad("Rubric", n, "action", "a cell differs from the draft: choose edit")
        self.event(binding, f"rubric:{draft['id']}", action, None if action == "delete" else edited)
        if values.get("comment"):
            self.event(binding, "comment", "comment", values["comment"])

    def confirm_row(self, n: int, values: Mapping[str, str]) -> None:
        binding = self.bindings.get(("Confirm", n))
        if binding is None:
            return
        answer, comment = values.get("answer", ""), values.get("comment", "")
        if answer and answer not in YES_NO:
            self.bad("Confirm", n, "answer", "not one of the list's values")
        if comment:
            self.private("Confirm", n, "comment", comment)
        if answer:
            self.actions["answer"] += 1
            self.event(binding, values.get("item", ""), "write", answer)
        if comment:
            self.event(binding, "comment", "comment", comment)

    def dispute_row(self, n: int, values: Mapping[str, str], evidence_rows) -> None:
        """An adjudicator's decision: value 1 or 2 as shown, or a value written anew (evidence on the Evidence tab)."""
        binding = self.bindings.get(("Disputes", n))
        decision, comment, item = values.get("decision", ""), values.get("comment", ""), values.get("item", "")
        if binding is None:
            return
        if comment:
            self.private("Disputes", n, "comment", comment)
        if not decision:
            return
        if decision not in DECISIONS:
            self.bad("Disputes", n, "decision", "not one of the list's values")
            return
        if decision != "write":
            value = binding["values"][int(decision) - 1]
        elif item == "evidence":
            refs, filled = self.evidence(evidence_rows)
            if not filled:
                self.bad("Disputes", n, "value", "write the evidence on the Evidence tab")
                return
            value = {**refs, "as_of": (self.cases.get(binding["case_id"]) or {}).get("as_of")}
        else:
            value = values.get("value", "")
            listed = {"behavior": BEHAVIORS, "premise": PREMISES, "documents_ok": YES_NO}.get(item)
            if not value or (listed and value not in listed):
                self.bad("Disputes", n, "value", "write the value, from the list when the item has one")
                return
            self.private("Disputes", n, "value", value)
        self.actions[decision] += 1
        self.event(binding, item, "decide", value)
        if comment:
            self.event(binding, "comment", "comment", comment)

    def read(self) -> None:
        self.formulas()
        if self.record["task"] == "confirm":
            for n, values in self.rows("Confirm"):
                self.confirm_row(n, values)
            return
        by_case: dict[str, list] = {}
        for n, values in self.rows("Evidence"):
            by_case.setdefault(values.get("case_id", ""), []).append((n, values))
        if self.record["task"] == "adjudicate":
            for n, values in self.rows("Disputes"):
                self.dispute_row(n, values, by_case.get(values.get("case_id", ""), []))
            return
        for n, values in self.rows("Cases"):
            self.case_row(n, values, by_case.get(values.get("case_id", ""), []))
        for n, values in self.rows("Rubric"):
            self.rubric_row(n, values)


def _read(ws: Workspace, plan, path: Path, entries: Mapping[str, dict], cases: Mapping[str, dict], *, merged_at: str,
          replay: bool = False) -> _Returned:
    data = path.read_bytes()
    try:
        book = openpyxl.load_workbook(io.BytesIO(data))
    except Exception:                           # openpyxl raises many kinds on a file that isn't a workbook
        raise Refusal("bad-input", name=path.name, problem="isn't a workbook: return the .xlsx the engine issued") \
            from None
    if "_meta" not in book.sheetnames:
        raise Refusal("sheet-unknown", name=path.name)
    meta = {read_cell(row[0].value): read_cell(row[1].value) for row in book["_meta"].iter_rows(max_col=2)
            if row[0].value is not None}
    entry = entries.get(meta.get("sheet_id", ""))
    if entry is None:
        raise Refusal("sheet-unknown", name=path.name)
    if entry.get("merged") is not None and not replay:
        raise Refusal("sheet-merged", name=path.name, sheet=entry["id"])
    record = json.loads((ws.root / ISSUED / f"{entry['id']}.json").read_text(encoding="utf-8"))
    headers = {**COLUMNS, "Cases": CASES, "Evidence": EVIDENCE.get(ws.pack.id, EVIDENCE["generic"])}
    if meta.get("labeller") != record["labeller"] or meta.get("layout") != "1" or rows_sha(book) != record["rows_sha"] \
            or any(tab in book.sheetnames and [read_cell(cell.value) for cell in book[tab][1]][:len(names)] != list(names)
                   for tab, names in headers.items()):
        raise Refusal("sheet-rows", name=path.name)
    if not replay:
        stale = sorted({row["case_id"] for row in record["rows"]
                        if (cases.get(row["case_id"]) or {}).get("case_sha") != row["case_sha"]})
        if stale:
            raise Refusal("sheet-stale", name=path.name, cases=_some(stale))
    reader = _Reader(ws, plan, record, book, cases, data=data, merged_at=merged_at)
    reader.read()
    if reader.problems:
        raise Refusal("sheet-values", name=path.name, cells="; ".join(reader.problems))
    return _Returned(entry["id"], record["labeller"], data, reader.sha, reader.events, reader.actions)


def merge(ws: Workspace, files: Sequence[Path]) -> list[MergeReport]:
    """Merge returned sheets, all or none: every file is read and checked before any is merged."""
    plan = _plan(ws)
    cases = {case["case_id"]: case for case in build(ws, write=False).cases}
    entries = {entry["id"]: entry for entry in ws.data.get("sheets", [])}
    done: list[_Returned] = []
    for path in files:
        returned = _read(ws, plan, Path(path), entries, cases, merged_at=ws.today.isoformat())
        if any(other.sheet_id == returned.sheet_id for other in done):
            raise Refusal("sheet-merged", name=Path(path).name, sheet=returned.sheet_id)
        done.append(returned)
    order = 1 + max((entry["merged"].get("order", 0) for entry in entries.values() if entry.get("merged")), default=0)
    for n, returned in enumerate(done):
        atomic_write(ws.root / RETURNED / f"{returned.sheet_id}.xlsx", returned.data)
        entries[returned.sheet_id]["merged"] = {"on": ws.today.isoformat(), "sha256": returned.sha,
                                                "file": f"{RETURNED}/{returned.sheet_id}.xlsx", "order": order + n}
    append_events(ws, [event for returned in done for event in returned.events])
    build(ws)
    value, pairs = double_kappa(read_events(ws))
    return [MergeReport(returned.sheet_id, returned.labeller, len({event["case_id"] for event in returned.events}),
                        len(returned.events), returned.actions, value, pairs) for returned in done]


def rebuild(ws: Workspace) -> int:
    """labels.jsonl made again from sheets/returned/, in the order the sheets were merged, each with the day it was
    merged: the number of events."""
    plan = _plan(ws)
    cases = {case["case_id"]: case for case in build(ws, write=False).cases}
    entries = {entry["id"]: entry for entry in ws.data.get("sheets", [])}
    events = []
    for entry in sorted((entry for entry in entries.values() if entry.get("merged")),
                        key=lambda entry: entry["merged"].get("order", 0)):
        path = ws.root / entry["merged"]["file"]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != entry["merged"]["sha256"]:
            raise Refusal("source-changed", name=path.name, sid=entry["id"])
        events += _read(ws, plan, path, entries, cases, merged_at=entry["merged"]["on"], replay=True).events
    append_events(ws, events, fresh=True)
    build(ws)
    return len(events)
