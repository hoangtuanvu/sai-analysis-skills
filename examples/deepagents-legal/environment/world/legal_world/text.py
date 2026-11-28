"""How the world reads a Vietnamese text: lower case, no accents, đ as d, split into words and numbers."""

from __future__ import annotations

import re
import unicodedata

_WORD = re.compile(r"[a-z0-9]+")


def fold(text: str) -> str:
    """The text as typed with no Vietnamese input method: case, accents and the stroke of the đ are gone."""
    marks = unicodedata.normalize("NFD", text.casefold())
    return "".join(c for c in marks if unicodedata.category(c) != "Mn").replace("đ", "d")


def tokens(text: str) -> list[str]:
    """The words and numbers of a text, folded: "31/2099/QH99" is 31, 2099 and qh99."""
    return _WORD.findall(fold(text))
