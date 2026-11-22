"""import: a team's question set (an existing benchmark, a lawyers' sheet) into masked question candidates.

`--map` says which column holds what: the question (required), and the answer, an id, a topic, the evidence, who
answered and when (optional).
- **Masking:** every text kept is masked.
- **Labellers:** names become ext-1, ext-2 and so on, and are never stored.
- **Dates:** written YYYY-MM-DD or d/m/yyyy are read as dates.
- **Citations:** those in the answer, and the references in the evidence column, become the case's draft evidence.
- **Duplicates:** a question that folds the same as one imported before (any accents, case or punctuation, from any
  import source of the set) is marked `dup_of` it, so it is sampled once.

The file is pinned like a trace export: imported again with the same map, it is a no-op; with other bytes, it is
refused.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from .masking import Masker
from .near import near_pairs
from .packs import RefError
from .refusals import Refusal
from .tables import FormulaCell, read_table
from .workspace import Workspace, dumps_jsonl, sha256_bytes

FIELDS = ("question", "answer", "id", "topic", "evidence", "answered_by", "answered_on")
ALIASES = {"labeller": "answered_by"}       # the old name: the question set's answerers, not the plan's labellers
IMPORTED = "candidates/imported.jsonl"
SUMMARY = "import.md"
_DMY = re.compile(r"(\d{1,2})/(\d{1,2})/(\d{4})")


@dataclass
class ImportReport:
    source: str = ""
    rows: int = 0
    empty: int = 0
    duplicates: int = 0
    with_answer: int = 0
    with_citations: int = 0
    dated: int = 0
    undated: int = 0
    labellers: int = 0
    topics: Counter = field(default_factory=Counter)
    masks: Counter = field(default_factory=Counter)
    clean: int = 0
    unaccented: int = 0
    already: bool = False


def nfc(text: str) -> str:
    """Stored text is NFC in every pack (M1): the generic pack's masker doesn't read NFC."""
    return unicodedata.normalize("NFC", text)


def parse_map(text: str, headers: list[str], *, name: str = "the file", masker: Masker | None = None) -> dict[str, str]:
    """The map's field → column pairs. A refusal masks the headers it lists: a file with no header row puts its first
    row there."""
    said = masker.mask if masker is not None else str
    mapping: dict[str, str] = {}
    for pair in text.split(","):
        key, equals, column = pair.partition("=")
        key, column = key.strip(), column.strip()
        if not equals or not key or not column:
            raise Refusal("bad-map", problem=f"has {said(pair.strip())!r}, which isn't field=column")
        key = ALIASES.get(key, key)
        if key not in FIELDS:
            raise Refusal("bad-map", problem=f"names {said(key)}, which isn't one of {', '.join(FIELDS)}")
        if key in mapping:
            raise Refusal("bad-map", problem=f"maps {key} twice")
        if column not in headers:
            raise Refusal("missing-column", name=name, column=said(column),
                          columns=", ".join(said(header) for header in headers))
        mapping[key] = column
    if "question" not in mapping:
        raise Refusal("bad-map", problem="has no question column")
    return mapping


def answered_on(text: str | None) -> str | None:
    if not text:
        return None
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            return date.fromisoformat(text).isoformat()
        if match := _DMY.fullmatch(text):
            day, month, year = map(int, match.groups())
            return date(year, month, day).isoformat()
    except ValueError:
        return None
    return None


def load_imported(ws: Workspace) -> list[dict]:
    path = ws.root / IMPORTED
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def import_table(ws: Workspace, path: Path, mapping_text: str, *, sheet: str | None = None) -> ImportReport:
    path = Path(os.path.abspath(path))
    masker, pack = ws.masker(), ws.pack
    found = masker.find(path.stem.replace("_", " "))
    if found:
        raise Refusal("name-personal", what="a file's name", kinds=", ".join(sorted({k for k, _ in found})))
    data = path.read_bytes()
    sha = sha256_bytes(data)
    pinned = next((s for s in ws.data["sources"] if s["path"] == str(path)), None)
    hide = ws.hide_digest()                                         # a name added to privacy.yaml reads the file again
    if pinned is not None:
        if pinned["sha256"] != sha:
            raise Refusal("source-changed", name=pinned["name"], sid=pinned["id"])
        if pinned.get("map_text") == mapping_text and pinned.get("sheet") == sheet and pinned.get("hide") == hide:
            return ImportReport(source=pinned["id"], already=True)
    try:
        headers = read_table(path.name, data, sheet=sheet).headers
        mapping = parse_map(mapping_text, headers, name=path.name, masker=masker)
        table = read_table(path.name, data, sheet=sheet, formulas_in=set(mapping.values()))
        rows = list(table.rows)
    except FormulaCell as cell:
        raise Refusal("formula-cell", name=path.name, row=cell.row, column=masker.mask(str(cell.column))) from None
    except ValueError as exc:
        raise Refusal("bad-input", name=path.name, problem=masker.mask(str(exc))) from None
    sid = pinned["id"] if pinned is not None else f"S{len(ws.data['sources']) + 1}"
    others = [r for r in load_imported(ws) if r["source"] != sid]
    seen = {}
    for record in others:
        seen.setdefault(pack.fold(record["question"]["text"]), record["id"])
    report = ImportReport(source=sid)
    labellers: dict[str, str] = {}
    records = []
    for n, cells in rows:
        question = cells.get(mapping["question"])
        if not question:
            report.empty += 1
            continue
        answer = cells.get(mapping["answer"]) if "answer" in mapping else None
        who = cells.get(mapping["answered_by"]) if "answered_by" in mapping else None
        if who:
            labellers.setdefault(who, f"ext-{len(labellers) + 1}")
        when = answered_on(cells.get(mapping["answered_on"])) if "answered_on" in mapping else None
        cited = [ref for ref in pack.refs_in_text(answer or "") if not masker.find(ref)]
        for item in re.split(r"[;\n]", cells.get(mapping["evidence"]) or "") if "evidence" in mapping else []:
            item = item.strip()
            if not item or masker.find(item):                       # a phone or an ID is no evidence, and stays out
                continue
            try:
                pack.parse_ref(item)
                cited.append(item)
            except RefError:
                cited += [ref for ref in pack.refs_in_text(item) if not masker.find(ref)]
        masked = nfc(masker.mask(question))
        record = {
            "id": "q-" + sha256_bytes(f"{sha}\n{n}".encode())[:12], "kind": "question", "source": sid, "row": n,
            "question": {"text": masked, "chars": len(question)},            # imported text is kept whole: an
            "answer": {"text": nfc(masker.mask(answer)), "chars": len(answer)} if answer else None,   # expert signs it
            "ext_id": masker.mask(cells[mapping["id"]]) if "id" in mapping and cells.get(mapping["id"]) else None,
            "topic": nfc(masker.mask(cells[mapping["topic"]])) if "topic" in mapping and cells.get(mapping["topic"]) else None,
            "answered_on": when, "answered_by": labellers[who] if who else None,
            "cited": list(dict.fromkeys(cited)),
            "flags": sorted(({"clean"} if masker.clean(question) else set())
                            | ({"unaccented"} if pack.unaccented(question) else set())),
            "masks": masker.scan({"question": question, "answer": answer or "",
                                  "id": cells.get(mapping.get("id", "")) or "",
                                  "topic": cells.get(mapping.get("topic", "")) or ""}),
        }
        key = pack.fold(masked)
        record["dup_of"] = seen.get(key)
        if record["dup_of"] is None:
            seen[key] = record["id"]
        else:
            report.duplicates += 1
        records.append(record)
        report.rows += 1
        report.with_answer += bool(answer)
        report.with_citations += bool(record["cited"])
        report.dated += when is not None
        report.undated += when is None and "answered_on" in mapping
        report.topics.update([record["topic"]] if record["topic"] else [])
        report.masks.update(record["masks"])
        report.clean += "clean" in record["flags"]
        report.unaccented += "unaccented" in record["flags"]
    report.labellers = len(labellers)
    extra = {"map": mapping, "map_text": mapping_text, "sheet": sheet, "hide": hide, "rows": report.rows}
    if pinned is not None:
        pinned.update(extra)
    else:
        ws.add_source(path, kind="import", sha256=sha, size=len(data), extra=extra)
    everything = sorted(others + records, key=lambda r: (int(r["source"][1:]), r["row"]))
    _mark_near(everything, pack)
    ws.write_derived(IMPORTED, dumps_jsonl(everything))
    ws.write_derived(SUMMARY, _summary(ws, everything).encode("utf-8"))           # pinned, as the candidates are
    ws.save()
    return report


def _mark_near(records: list[dict], pack) -> None:
    """Each question's `near_of`: the first earlier question, across every import, worded almost as it is (a Jaccard of
    word 3-grams at NEAR_DUPLICATE_JACCARD or more) without being its exact duplicate, which is `dup_of`'s."""
    order = {record["id"]: n for n, record in enumerate(records)}
    folded = {record["id"]: pack.fold(record["question"]["text"]) for record in records}
    earlier: dict[str, str] = {}
    for a, b in near_pairs({record["id"]: record["question"]["text"] for record in records}, pack.fold):
        if folded[a] == folded[b]:
            continue
        first, later = sorted((a, b), key=order.__getitem__)
        if later not in earlier or order[first] < order[earlier[later]]:
            earlier[later] = first
    for record in records:
        record["near_of"] = earlier.get(record["id"])


def _summary(ws: Workspace, records: list[dict]) -> str:
    masker = ws.masker()
    lines = ["# Imported questions", "", "| source | file | sha256 | rows | duplicates | with an answer | with citations |",
             "|---|---|---|---|---|---|---|"]
    for source in (s for s in ws.data["sources"] if s["kind"] == "import"):
        mine = [r for r in records if r["source"] == source["id"]]
        lines.append(f"| {source['id']} | {masker.mask(source['name'])} | {source['sha256'][:12]} | {len(mine)} | "
                     f"{sum(r['dup_of'] is not None for r in mine)} | {sum(r['answer'] is not None for r in mine)} | "
                     f"{sum(bool(r['cited']) for r in mine)} |")
    masks = Counter()
    for record in records:
        masks.update(record["masks"])
    topics = Counter(r["topic"] for r in records if r["topic"])
    dated = [r["answered_on"] for r in records if r["answered_on"]]
    lines += ["",
              f"Questions: {len(records)}, {sum(r['dup_of'] is None for r in records)} once each after folding. "
              f"Clean: {sum('clean' in r['flags'] for r in records)}; typed without accents: "
              f"{sum('unaccented' in r['flags'] for r in records)}.",
              f"Near-duplicates: {sum(r.get('near_of') is not None for r in records)} (worded almost as an earlier "
              "question: sample leaves them out, and split keeps each with it).",
              "Answered: " + (f"{min(dated)} to {max(dated)}" if dated else "no dates") +
              f"; answered by: {len({r['answered_by'] for r in records if r.get('answered_by')})} people (as ext-n ids).",
              "Masked: " + (", ".join(f"{kind} {n}" for kind, n in sorted(masks.items())) or "nothing") + ".",
              "Topics: " + (", ".join(f"{topic} {n}" for topic, n in topics.most_common(20)) or "none") + ".",
              "", "Next: `sai-evalset list <set> --kind question` pages them, and `sample` drafts cases from them.", ""]
    return "\n".join(lines)
