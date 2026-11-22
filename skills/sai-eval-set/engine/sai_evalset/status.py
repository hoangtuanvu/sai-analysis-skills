"""The team's status table (inputs/status.csv): which versions of a law are in force when.

One row per version of a document or a provision:
- `id`: the document or provision, no pin;
- `version_from`: the date that version took effect, which a pin names;
- `effective_from` and `effective_to`: from and until when it applies;
- `status`;
- `replaced_by`.

A provision's own rows take the place of its article's, and an article's those of its document's. A reference is in
force on a date when a version of the most specific row it has applies on that date: effective_from ≤ date <
effective_to, an empty bound being open. With a pin, only the pinned version counts.
"""
from __future__ import annotations

import csv
import io
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date

from .packs import Pack, Ref, RefError, as_date

STATUS_COLUMNS = ("id", "version_from", "effective_from", "effective_to", "status", "replaced_by")
STATUSES = ("in_force", "amended", "repealed", "expired", "suspended", "not_yet_in_force")


@dataclass(frozen=True)
class Version:
    id: str
    version_from: date
    effective_from: date | None
    effective_to: date | None
    status: str
    replaced_by: str | None


STATUS_FILE = "inputs/status.csv"


def parse_status(data: bytes, pack: Pack) -> dict[str, list[Version]]:
    """The table's versions by id, each id's sorted by version_from: a ValueError says which row is wrong and how."""
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    columns = set(reader.fieldnames or [])
    if not set(STATUS_COLUMNS) <= columns:
        raise ValueError(f"a status table's first row names its columns: {', '.join(STATUS_COLUMNS)}")
    table: dict[str, list[Version]] = {}
    for n, row in enumerate(reader, start=2):
        ident = (row.get("id") or "").strip()
        try:
            if "@" in ident:
                raise ValueError("an id has no pin: its versions are rows")
            pack.parse_ref(ident)
            replaced = (row.get("replaced_by") or "").strip() or None
            if replaced:
                pack.parse_ref(replaced)
        except (RefError, ValueError) as exc:
            raise ValueError(f"row {n}: {exc}") from None
        dates = {name: (row.get(name) or "").strip() for name in ("version_from", "effective_from", "effective_to")}
        parsed = {name: as_date(text) if text else None for name, text in dates.items()}
        if parsed["version_from"] is None or any(dates[name] and parsed[name] is None for name in dates):
            raise ValueError(f"row {n}: version_from is a date, and the effective dates are dates or empty "
                             "(YYYY-MM-DD)")
        status = (row.get("status") or "").strip()
        if status not in STATUSES:
            raise ValueError(f"row {n}: status is one of {', '.join(STATUSES)}")
        table.setdefault(ident, []).append(Version(ident, parsed["version_from"], parsed["effective_from"],
                                                   parsed["effective_to"], status, replaced))
    for versions in table.values():
        versions.sort(key=lambda v: v.version_from)
    return table


def load_status(ws) -> dict[str, list[Version]] | None:
    """The workspace's status table, or None when the team gave none."""
    path = ws.root / STATUS_FILE
    if not path.is_file():
        return None
    return parse_status(path.read_bytes(), ws.pack)


def versions_of(status: Mapping[str, list[Version]], ref: Ref) -> list[Version] | None:
    """The rows that speak for `ref`: its own, else its parent provision's, up to its document's."""
    parts = ref.path.split(".") if ref.path else []
    for cut in range(len(parts), 0, -1):
        found = status.get(f"{ref.doc}#{'.'.join(parts[:cut])}")
        if found:
            return found
    return status.get(ref.doc) or None


def ended_versions(status: Mapping[str, list[Version]], ref: Ref, on: date) -> list[str]:
    """Each version of the rows speaking for `ref` that ended by `on`, as `ref` pinned to it (its pin left off first):
    evidence a case judged on `on` must not rest on."""
    body = ref.doc + (f"#{ref.path}" if ref.path else "")
    return [f"{body}@{v.version_from.isoformat()}" for v in versions_of(status, ref) or []
            if v.effective_to is not None and v.effective_to <= on]


def predecessors(status: Mapping[str, list[Version]], doc: str) -> list[str]:
    """The ids the table says `doc` replaced, sorted."""
    return sorted({v.id for versions in status.values() for v in versions if v.replaced_by == doc})


def stale_refs(case: Mapping, status: Mapping[str, list[Version]] | None, pack: Pack, today: date) -> list[str]:
    """The required and acceptable references of a case judged now (as_of_mode now) that aren't in force today."""
    if status is None or case.get("as_of_mode") != "now":
        return []
    evidence = (case.get("expected") or {}).get("evidence") or {}
    found = []
    for text in list(evidence.get("required") or []) + list(evidence.get("acceptable") or []):
        try:
            ref = pack.parse_ref(text)
        except RefError:
            continue
        if in_force(status, ref, today) is False:
            found.append(text)
    return found


def version_on(status: Mapping[str, list[Version]], ref: Ref, on: date) -> date | None:
    """The version_from of the version of `ref` in force on `on` (the latest, if two apply), or None."""
    applying = [v.version_from for v in versions_of(status, ref) or []
                if (v.effective_from is None or v.effective_from <= on) and (v.effective_to is None or on < v.effective_to)]
    return max(applying, default=None)


def in_force(status: Mapping[str, list[Version]], ref: Ref, on: date) -> bool | None:
    """Whether `ref` is in force on `on`; None when the table says nothing of it (or of its pinned version)."""
    versions = versions_of(status, ref)
    if versions is None:
        return None
    if ref.pin is not None:
        versions = [v for v in versions if v.version_from == ref.pin]
        if not versions:
            return None
    return any((v.effective_from is None or v.effective_from <= on) and (v.effective_to is None or on < v.effective_to)
               for v in versions)
