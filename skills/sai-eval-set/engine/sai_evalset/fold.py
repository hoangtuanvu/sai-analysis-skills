"""Folding text to compare it.

`fold` keeps only the words, which makes two texts the same question. Adapted from a golden set's isolation key (COPIED.md,
Ported code):
- NFKD folds compatibility forms (full-width letters, ligatures) and separates each letter from its tone and vowel marks;
- the marks (Mn) and invisible format characters such as a zero-width space (Cf) are dropped;
- đ/Đ have no decomposition and, like the look-alikes ð/Ð, are mapped to d;
- after case folding, every run of punctuation, symbols and spacing becomes one space.
So a question and its unaccented, unpunctuated or look-alike spelling fold the same. Two questions that differ only in
diacritics also fold the same, which is the safe direction for a leakage check.

`strip_marks` drops only the marks (and maps đ to d), keeping case, spacing and punctuation: the unaccented spelling
Vietnamese is often typed in.
"""
from __future__ import annotations

import re
import unicodedata

_PLAIN_D = str.maketrans({"đ": "d", "Đ": "D", "ð": "d", "Ð": "D"})
_NON_WORD = re.compile(r"[\W_]+")


def fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text or "")
    kept = "".join(ch for ch in decomposed if unicodedata.category(ch) not in ("Mn", "Cf"))
    return _NON_WORD.sub(" ", kept.translate(_PLAIN_D).casefold()).strip()


def strip_marks(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text or "")
    kept = "".join(ch for ch in decomposed if unicodedata.category(ch) not in ("Mn", "Cf"))
    return unicodedata.normalize("NFC", kept.translate(_PLAIN_D))
