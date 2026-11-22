"""The corpus map: inputs/corpus_map.csv, a team's refs, each with the id its corpus gives it and, optionally, a file's
name.

- `ref` is in the pack's grammar, or `src:<source>:<id>` for a document with no number (a user's upload, say).
- `corpus_id` is the id the team's corpus gives the document, article or provision: exports name it.
- `name`, optional, is the file's name as the corpus or a user names it. Mining finds the documents a turn rests on by
  their names, compared folded and unmasked, in memory only (a mined name is stored masked).

A ref, or a folded name, names one row: a second is refused at `inputs` time, by its row, never quoting the name.
"""
from __future__ import annotations

import csv
import hashlib
import io
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date

from .packs import Pack, RefError
from .refusals import Refusal
from .status import version_on
from .workspace import Workspace

CORPUS_FILE = "inputs/corpus_map.csv"


@dataclass(frozen=True)
class CorpusRow:
    ref: str
    corpus_id: str
    name: str | None


@dataclass(frozen=True)
class CorpusMap:
    rows: tuple[CorpusRow, ...]
    names: Mapping[str, CorpusRow]                          # keyed by name_key(row.name)
    refs: Mapping[str, CorpusRow] = field(default_factory=dict)
    ids: Mapping[str, CorpusRow] = field(default_factory=dict)

    def by_ref(self, ref: str) -> CorpusRow | None:
        """The row of the ref as written, else of the ref without its @pin."""
        return self.refs.get(ref) or self.refs.get(ref.partition("@")[0])

    def by_name(self, key: str) -> CorpusRow | None:
        return self.names.get(key)

    def by_corpus_id(self, corpus_id: str) -> CorpusRow | None:
        return self.ids.get(corpus_id)

    def at_level(self, ref: str, level: str, *, pack: Pack, status: Mapping | None, as_of: date | None) -> str | None:
        """The corpus id of `ref` at a corpus's unit: `document`, its document's row; `article`, its article's
        (pack.cluster_key; a ref naming no article has none); `provision`, its row pinned to the version the status
        table has in force on as_of, else its row as written. None when the map holds no such row."""
        try:
            parsed = pack.parse_ref(ref)
        except RefError:
            return None
        row = None
        if level == "document":
            row = self.by_ref(parsed.doc)
        elif level == "article":
            key = pack.cluster_key(ref)
            row = self.by_ref(key) if key != parsed.doc else None
        else:
            if parsed.pin is None and status is not None and as_of is not None:
                version = version_on(status, parsed, as_of)
                body = parsed.doc + (f"#{parsed.path}" if parsed.path else "")
                row = self.refs.get(f"{body}@{version.isoformat()}") if version is not None else None
            row = row or self.by_ref(ref)
        return row.corpus_id if row is not None else None


def name_key(name: str, pack: Pack) -> str:
    """How a file's name is compared: folded, never masked (two names that differ only in a person's name or a plate
    are two files). The key lives in memory only: a mined name is stored masked."""
    return pack.fold(name)


def parse_corpus_map(data: bytes, pack: Pack) -> CorpusMap:
    """The map's rows, or a ValueError "row N: <what>: <do instead>" for the first row that can't be read."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("isn't UTF-8: save it as UTF-8 CSV") from None
    reader = csv.DictReader(io.StringIO(text))
    if not {"ref", "corpus_id"} <= set(reader.fieldnames or []):
        raise ValueError("a corpus map's first row names its columns: ref, corpus_id, and name if you have file names")
    rows: list[CorpusRow] = []
    refs: dict[str, CorpusRow] = {}
    ids: dict[str, CorpusRow] = {}
    names: dict[str, CorpusRow] = {}
    rows_of_names: dict[str, int] = {}
    for n, raw in enumerate(reader, start=2):
        ref = (raw.get("ref") or "").strip()
        corpus_id = (raw.get("corpus_id") or "").strip()
        name = (raw.get("name") or "").strip() or None
        try:
            pack.parse_ref(ref)
        except RefError as exc:
            raise ValueError(f"row {n}: {exc}") from None
        if not corpus_id:
            raise ValueError(f"row {n}: corpus_id is empty: give the id the corpus has for {ref}")
        if ref in refs:
            raise ValueError(f"row {n}: {ref} is mapped twice: keep one row for it")
        row = CorpusRow(ref, corpus_id, name)
        if name is not None:
            key = name_key(name, pack)
            if key in names:
                raise ValueError(f"row {n}: its name reads as row {rows_of_names[key]}'s: give each file one row")
            names[key], rows_of_names[key] = row, n
        rows.append(row)
        refs[ref] = row
        ids.setdefault(corpus_id, row)
    return CorpusMap(tuple(rows), names, refs, ids)


def load_corpus_map(ws: Workspace) -> CorpusMap | None:
    """The set's corpus map, or None when the team gave none."""
    path = ws.root / CORPUS_FILE
    if not path.is_file():
        return None
    try:
        return parse_corpus_map(path.read_bytes(), ws.pack)
    except ValueError as exc:
        raise Refusal("bad-input", name=CORPUS_FILE,
                      problem=f"{exc}: fix it and add it again with `inputs --kind corpus_map`") from None


def corpus_digest(ws: Workspace) -> str | None:
    """A digest of the corpus map's bytes, or None: mine reads a source again when it changes."""
    path = ws.root / CORPUS_FILE
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12] if path.is_file() else None
