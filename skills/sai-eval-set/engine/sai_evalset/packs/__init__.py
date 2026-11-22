"""Domain packs: what an eval set's domain adds to the core.

A pack says how to mask its texts, how to fold them for comparison, what an evidence reference looks like and how to
find one in a text, which references belong together (a cluster), what its cases must also hold, and the skeleton of a
coverage plan. `generic` suits any agent; `vn-legal` is for agents that answer from Vietnamese law.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from ..masking import Masker

PACKS: tuple[str, ...] = ("generic", "vn-legal")
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


@dataclass(frozen=True)
class Ref:
    """An evidence reference: a document, optionally a path inside it, optionally the version it is pinned to (the
    date that version took effect)."""
    doc: str
    path: str | None = None
    pin: date | None = None

    def __str__(self) -> str:
        return self.doc + (f"#{self.path}" if self.path else "") + (f"@{self.pin.isoformat()}" if self.pin else "")


class RefError(ValueError):
    """A reference a pack can't read: the message says what to write instead, and `rule` is the rule it breaks."""

    def __init__(self, message: str, rule: str) -> None:
        super().__init__(message)
        self.rule = rule


def as_date(value: object) -> date | None:
    """A date written as YAML reads one (a date) or as YYYY-MM-DD text, else None."""
    if isinstance(value, date):
        return value
    if isinstance(value, str) and _ISO_DATE.fullmatch(value):
        try:
            return date.fromisoformat(value)
        except ValueError:
            return None
    return None


def split_pin(ref: str, rule: str) -> tuple[str, date | None]:
    """`ref` without its `@YYYY-MM-DD` pin, and the pin's date: a RefError of `rule` for a pin that isn't a date."""
    body, at, pin = ref.partition("@")
    if not at:
        return body, None
    try:
        if not _ISO_DATE.fullmatch(pin):
            raise ValueError(pin)
        return body, date.fromisoformat(pin)
    except ValueError:
        raise RefError(f"{ref}: a pin is the date its version took effect, as @YYYY-MM-DD", rule) from None


class Pack(Protocol):
    id: str
    version: str
    timezone: str
    needs_as_of: bool          # a plan must give as_of

    def masker(self, hide: Sequence[str] = ()) -> Masker: ...
    def fold(self, text: str) -> str: ...
    def unaccented(self, text: str) -> bool: ...
    def unaccent(self, text: str) -> str: ...      # the text as typed without the language's marks
    def parse_ref(self, ref: str) -> Any: ...
    def refs_in_text(self, text: str) -> list[str]: ...
    def cluster_key(self, ref: str) -> str: ...
    def case_problems(self, case: Mapping, where: str, plan: Any) -> list[Any]: ...
    def plan_skeleton(self) -> str: ...


def get_pack(pack_id: str) -> Pack:
    """The pack named `pack_id`: a KeyError for any other name (the caller lists PACKS)."""
    if pack_id == "generic":
        from .generic import PACK
        return PACK
    if pack_id == "vn-legal":
        from .vn_legal import PACK
        return PACK
    raise KeyError(pack_id)
