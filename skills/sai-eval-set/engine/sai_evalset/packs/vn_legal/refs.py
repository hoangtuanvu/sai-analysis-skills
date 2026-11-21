"""Vietnamese legal references.

Adapted from the author's earlier NVIDIA code (COPIED.md, Ported code). It covers:
- the canonical document number: 100/2019/NĐ-CP, 45/2019/QH14, 03/VBHN-VPQH, 1234/QĐ-TTg, or src:<source>:<id> for a
  document without one;
- the provision path under it, [pl<n>.][d<n>[a-z].][k<n>[a-z].][<point letter>[digit]]: annex, Điều, Khoản, Điểm;
- finding and canonicalising document numbers in running text;
- the text normalisation all of it reads through.

Parsing checks shape only: a reference that parses need not name a real document or provision.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

POINT_LETTERS: tuple[str, ...] = tuple("abcdđeghiklmnopqrstuvxy")  # no f, j, w, z

_NUMBER_RE = re.compile(
    r"[0-9]{1,4}[a-z]?/(?:(?:19|20)[0-9]{2}/)?[A-ZĐ]{1,8}[0-9]{0,2}(?:-[A-ZĐa-z0-9]{1,8}){0,4}"
)
_SOURCE_RE = re.compile(r"src:[a-z0-9-]+:[A-Za-z0-9._-]+")
_SUFFIX_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_ANNEX_RE = re.compile(r"pl([1-9][0-9]{0,2})")
_ARTICLE_RE = re.compile(r"d([1-9][0-9]{0,3}[a-z]?)")
_CLAUSE_RE = re.compile(r"k([1-9][0-9]{0,2}[a-z]?)")
_POINT_RE = re.compile(r"([a-zđ])([1-9]?)")


class IdError(ValueError):
    """A string that isn't a canonical identifier."""


@dataclass(frozen=True, slots=True)
class DocumentId:
    number: str
    issuer_suffix: str | None = None       # ~slug: a local collision (12/2024/QĐ-UBND~ha-noi)

    def __post_init__(self) -> None:
        if not (_NUMBER_RE.fullmatch(self.number) or _SOURCE_RE.fullmatch(self.number)):
            raise IdError(f"not a canonical document number: {self.number!r}")
        if self.issuer_suffix is not None and not _SUFFIX_RE.fullmatch(self.issuer_suffix):
            raise IdError(f"invalid issuer suffix: {self.issuer_suffix!r}")

    @classmethod
    def parse(cls, raw: str) -> DocumentId:
        number, sep, suffix = raw.partition("~")
        return cls(number, suffix if sep else None)


def _split_path(raw: str) -> tuple[int | None, str | None, str | None, str | None]:
    segments = raw.split(".")
    if not raw or any(not seg for seg in segments):
        raise IdError(f"empty provision path segment in {raw!r}")
    annex: int | None = None
    article = clause = point = None
    i = 0
    if i < len(segments) and (m := _ANNEX_RE.fullmatch(segments[i])):
        annex, i = int(m.group(1)), i + 1
    if i < len(segments) and (m := _ARTICLE_RE.fullmatch(segments[i])):
        article, i = m.group(1), i + 1
    has_parent = annex is not None or article is not None
    if has_parent and i < len(segments) and (m := _CLAUSE_RE.fullmatch(segments[i])):
        clause, i = m.group(1), i + 1
    if has_parent and i < len(segments):
        m = _POINT_RE.fullmatch(segments[i])
        if m is not None and m.group(1) in POINT_LETTERS:
            point, i = segments[i], i + 1
    if i != len(segments):
        raise IdError(f"not a canonical provision path: {raw!r}")
    return annex, article, clause, point


@dataclass(frozen=True, slots=True)
class ProvisionPath:
    annex: int | None = None
    article: str | None = None
    clause: str | None = None
    point: str | None = None

    def __post_init__(self) -> None:
        # Formatting then re-parsing must give the same parts: this validates every label and rejects ambiguous
        # combinations such as a point "k1" directly under an article.
        if _split_path(str(self)) != (self.annex, self.article, self.clause, self.point):
            raise IdError(f"ambiguous or invalid provision path parts: {self!r}")

    @classmethod
    def parse(cls, raw: str) -> ProvisionPath:
        return cls(*_split_path(raw))

    def __str__(self) -> str:
        parts = []
        if self.annex is not None:
            parts.append(f"pl{self.annex}")
        if self.article is not None:
            parts.append(f"d{self.article}")
        if self.clause is not None:
            parts.append(f"k{self.clause}")
        if self.point is not None:
            parts.append(self.point)
        return ".".join(parts)


# ---- text normalisation (normalize.py) ----------------------------------------------------------------------------

# Look-alikes: ETH (U+00D0/U+00F0) and African D (U+0189) typed instead of D with stroke.
_LOOKALIKES = str.maketrans({"Ð": "Đ", "ð": "đ", "Ɖ": "Đ"})
# Invisible characters dropped before NFC: zero-width space/joiners, word joiner, BOM, soft hyphen, LRM/RLM, Mongolian
# vowel separator, combining grapheme joiner.
_ZERO_WIDTH = dict.fromkeys((0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF, 0x00AD, 0x200E, 0x200F, 0x180E, 0x034F), None)
# Line breaks other than CR/LF: LS, PS, NEL, VT, FF.
_LINE_BREAKS = {ord(ch): "\n" for ch in map(chr, (0x2028, 0x2029, 0x0085, 0x000B, 0x000C))}
# Hyphen to minus-sign look-alikes (U+2010..U+2015, U+2212) between word characters are a hyphen: "100/2019/NĐ-CP"
# typed with an en dash is still that document number.
_DASH_BETWEEN_WORDS = re.compile("(?<=\\w)[" + chr(0x2010) + "-" + chr(0x2015) + chr(0x2212) + "](?=\\w)")
_SPACES = re.compile(r"[ \t  -   　]+")
_TONE_MARKS = ("̀", "́", "̉", "̃", "̣")  # huyền sắc hỏi ngã nặng
_CLUSTERS = ("oa", "oe", "uy")
_COMBINING = chr(0x0300) + "-" + chr(0x036F)


def _build_tone_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for cluster in _CLUSTERS:
        first, second = cluster[0], cluster[1]
        for f, s in ((first, second), (first.upper(), second.upper()), (first.upper(), second)):
            for mark in _TONE_MARKS:
                mapping[f + unicodedata.normalize("NFC", s + mark)] = unicodedata.normalize("NFC", f + mark) + s
    return mapping


_TONE_MAP = _build_tone_map()
_TONE_RE = re.compile(r"(?<![qQ])(" + "|".join(map(re.escape, _TONE_MAP)) + r")(?![\w" + _COMBINING + "])")


def normalize_text(text: str) -> str:
    """The same words as the same characters: line breaks, invisible characters, NFC, look-alikes, dashes, the old and
    new placement of a tone mark (hoà → hòa), and runs of spaces."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").translate(_LINE_BREAKS)
    text = text.translate(_ZERO_WIDTH)
    text = unicodedata.normalize("NFC", text).translate(_LOOKALIKES)
    text = _DASH_BETWEEN_WORDS.sub("-", text)
    text = _TONE_RE.sub(lambda m: _TONE_MAP[m.group(1)], text)
    text = unicodedata.normalize("NFC", text)
    return "\n".join(_SPACES.sub(" ", line).strip() for line in text.split("\n"))


# ---- document numbers (docnumber.py) -------------------------------------------------------------------------------

# SEARCH_PATTERN must be compiled with re.IGNORECASE. Continuation segments: either an immediate -seg (any case), or a
# same-line spaced hyphen followed only by an UPPERCASE code token. A number is read whole or not at all: one followed
# at once by "-" (any segment the grammar does not take) or by "/" and an uppercase letter or a digit ("09/TT/LB",
# "95/1997/TT/BTC") is a longer code the grammar does not read, and no prefix of it is read.
SEARCH_PATTERN = (
    r"(?<![0-9][.,])(?<![\w/])(?P<num>[0-9]{1,4}[a-z]?)\s*/\s*(?:(?P<year>(?:19|20)[0-9]{2})\s*/\s*)?"
    r"(?P<code>[a-zđ]{1,8}[0-9]{0,2}(?:(?:-[a-zđ0-9]{1,8}|[ \t]*-[ \t]*(?-i:[A-ZĐ][A-ZĐ0-9]{0,7})))"
    r"{0,4})(?![\w-])(?!/(?-i:[A-ZĐ0-9]))"
)
_SEARCH_RE = re.compile(SEARCH_PATTERN, re.IGNORECASE)
_CANONICALIZE_RE = re.compile(
    r"(?<![0-9][.,])(?P<num>[0-9]{1,4}[a-z]?)\s*/\s*(?:(?P<year>(?:19|20)[0-9]{2})\s*/\s*)?"
    r"(?P<code>[a-zđ]{1,8}[0-9]{0,2}(?:\s*-\s*[a-zđ0-9]{1,8}){0,4})", re.IGNORECASE)
_NUM_PARTS = re.compile(r"([0-9]+)([a-z]?)")
_CANONICAL_SEGMENTS = {"ND": "NĐ", "QD": "QĐ", "HDND": "HĐND", "HDTP": "HĐTP", "BLDTBXH": "BLĐTBXH",
                       "BGDDT": "BGDĐT", "BKHDT": "BKHĐT", "TLD": "TLĐ", "TTG": "TTg"}


@dataclass(frozen=True, slots=True)
class DocNumberMatch:
    canonical: str
    surface: str
    start: int
    end: int


def _canonical(match: re.Match[str]) -> str | None:
    num = _NUM_PARTS.fullmatch(match.group("num").lower())
    if num is None or int(num.group(1)) == 0:
        return None
    number = f"{int(num.group(1)):02d}{num.group(2)}"
    code = "-".join(_CANONICAL_SEGMENTS.get(seg.strip().upper(), seg.strip().upper())
                    for seg in match.group("code").split("-"))
    year = match.group("year")
    candidate = f"{number}/{year}/{code}" if year else f"{number}/{code}"
    try:
        DocumentId.parse(candidate)
    except IdError:
        return None
    return candidate


def canonicalize(raw: str) -> str | None:
    """The canonical form of a document number written any common way (stray quotes included), or None."""
    normalized = normalize_text(raw).strip().strip("'\"" + chr(8216) + chr(8217) + chr(8220) + chr(8221))
    match = _CANONICALIZE_RE.fullmatch(normalized)
    return _canonical(match) if match else None


def find_document_numbers(text: str) -> list[DocNumberMatch]:
    """The document numbers in already-normalised text; offsets refer to `text`."""
    found = []
    for match in _SEARCH_RE.finditer(text):
        canonical = _canonical(match)
        if canonical is not None:
            found.append(DocNumberMatch(canonical, match.group(0), match.start(), match.end()))
    return found
