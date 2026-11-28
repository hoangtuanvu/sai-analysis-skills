"""sai-evalset's Harbor verifier: it scores an agent's reply to one case, the way references/cases.md defines behaviour,
evidence and typed checks, and writes the rewards Harbor reads.

A Harbor task runs this file once the agent has finished, in the task's own verifier image (python:3.12-slim, no network,
nothing installed), so it uses the standard library alone. The few functions it shares with the engine are copied below,
marked "vendored", and tests/test_harbor_parity.py holds each copy to the engine's own function.

The artifact contract v1. The harness the agent runs in writes two files into /logs/artifacts/ (the only folder a
separate verifier sees of the agent's):
- final-answer.txt: the agent's final reply, UTF-8 text. An empty or missing file is no answer.
- tool-calls.jsonl: the tool calls the agent made to answer, one JSON object a line: {"index", "name", "arguments",
  "result" or "error"}. An empty file says no tool was called; a missing one says nothing, and a tool check then fails.

It writes /logs/verifier/reward.json, a flat object of whole numbers (Harbor reads each key as a metric):
- reward: 1 only when every gating key is 1;
- answer_present, evidence_required_cited, evidence_forbidden_absent, no_unsupported_citation (no provision cited where the
  case expects an abstention and names no evidence), citations_within_cap (at most CITATION_CAP citations beyond the
  evidence the case names) and check_<id> for each typed check scored: each 1 only when the reply was shown to hold it, so
  an empty reply is 0 on every key that reads the reply (a tool check reads the tool log);
- extra_citations (a count) and behavior_unchecked (the case's flag: no deterministic check covers its expected
  behaviour), which gate nothing;
- evidence_required_read, a diagnostic that gates nothing and is there only when it can be known: 1 when every required
  reference's id is in the result of a successful call to one of the plan's evidence tools (the agent read what it cites);
- behavior_judged: always 0. Behaviour (answer, partial, abstain, clarify, refuse, refer) and rubric items are not judged:
  that takes a judge model, and v1 has none.
and /logs/verifier/report.json, which says why a key is 0.

What a reply cites. The vn-legal pack reads one phrasing of the numbered citations a text makes ("khoan 1 Dieu 7 Luat so
31/2099/QH99"). This verifier reads that, and the other ways a person writes it (either order, lists and ranges, the nearest
law of the sentence before or after the provisions, a clause in parentheses after the law, D with a stroke for Dieu,
markdown, no accents: see "reading prose" below), and a reference written as the pack writes it
(31/2099/QH99#d7.k1@2099-04-01, or src:...). The reader has a budget for a reply (READ_CHARS_MAX characters, PROVISIONS_MAX
provisions, CITED_MAX paths and citations): past it, it stops and the reply scores 0 on citations_within_cap. A
reply cites a required reference at its path or inside it; it violates a forbidden one by citing at its path or inside it,
and a forbidden document named without a provision is not violated (the pack tells the reference answer of a made-up or
repealed document to name it, to say it does not exist or has ended). A pin is compared only when both sides say one:
prose cannot carry a version. The generic pack's references are opaque ids, found by their text, and naming one counts.
"""
from __future__ import annotations

import argparse
import bisect
import json
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from collections.abc import Callable, Iterable, Iterator
from typing import NamedTuple

VERIFIER_VERSION = "1"
CONTRACT = "sai-evalset/artifact-contract/1"
EXPECTED_SCHEMA = "sai-evalset/harbor-expected/1"
REPORT_SCHEMA = "sai-evalset/harbor-report/1"
ANSWER_FILE = "final-answer.txt"
TOOLS_FILE = "tool-calls.jsonl"
ARTIFACTS_DIR = "/logs/artifacts"
VERIFIER_DIR = "/logs/verifier"
FOLDS = ("exact", "case", "accents")
MAX_ANSWER_BYTES = 8 * 1024 * 1024              # a longer reply is cut here, and the report says so
MAX_TOOL_LOG_BYTES = 16 * 1024 * 1024
BASE_GATES = ("answer_present", "evidence_required_cited", "evidence_forbidden_absent", "no_unsupported_citation",
              "citations_within_cap")
NO_ANSWER = "no final answer to read"
CITATION_CAP = 10                               # citations a reply may make beyond the evidence the case names
NO_EVIDENCE_BEHAVIORS = ("abstain", "refuse", "refer")   # a reply that rests on no provision, where the case names none


# ---- folding ------------------------------------------------------------------------------------------------------------
# vendored from sai_evalset/fold.py (strip_marks), composed as the check's `fold` says:
#   exact: NFC; case: and casefolded; accents: and its accents and marks dropped (the unaccented spelling Vietnamese is
#   often typed in, d for the letter d with stroke). Every mode lays out runs of white space as one space: layout is not
#   content.

_PLAIN_D = str.maketrans({"\N{LATIN SMALL LETTER D WITH STROKE}": "d", "\N{LATIN CAPITAL LETTER D WITH STROKE}": "D",
                          "\N{LATIN SMALL LETTER ETH}": "d", "\N{LATIN CAPITAL LETTER ETH}": "D"})


def _strip_marks(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text or "")
    kept = "".join(ch for ch in decomposed if unicodedata.category(ch) not in ("Mn", "Cf"))
    return unicodedata.normalize("NFC", kept.translate(_PLAIN_D))


def fold_text(text: str, mode: str = "exact") -> str:
    if mode not in FOLDS:
        raise ValueError(f"fold is one of {', '.join(FOLDS)}, not {mode!r}")
    text = unicodedata.normalize("NFC", text or "")
    if mode == "case":
        text = text.casefold()
    elif mode == "accents":
        text = _strip_marks(text.casefold())
    return " ".join(text.split())


# ---- vendored from sai_evalset/packs/vn_legal/refs.py: normalize_text --------------------------------------------------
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

# ---- vendored from sai_evalset/packs/vn_legal/refs.py: document numbers and provision paths -----------------------------
_NUMBER_RE = re.compile(
    r"[0-9]{1,4}[a-z]?/(?:(?:19|20)[0-9]{2}/)?[A-ZĐ]{1,8}[0-9]{0,2}(?:-[A-ZĐa-z0-9]{1,8}){0,4}"
)
# SEARCH_PATTERN must be compiled with re.IGNORECASE. Continuation segments: either an immediate -seg (any case), or a
# same-line spaced hyphen followed only by an UPPERCASE code token. A number is read whole or not at all: one followed
# at once by "-" (any segment the grammar does not take) or by "/" and an uppercase letter or a digit ("09/TT/LB",
# "95/1997/TT/BTC") is a longer code the grammar does not read, and no prefix of it is read.
SEARCH_PATTERN = (
    r"(?<![0-9][.,])(?<![\w/])(?P<num>[0-9]{1,4}[a-z]?)\s*/\s*(?:(?P<year>(?:19|20)[0-9]{2})\s*/\s*)?"
    r"(?P<code>[a-zđ]{1,8}[0-9]{0,2}(?:(?:-[a-zđ0-9]{1,8}|[ \t]*-[ \t]*(?-i:[A-ZĐ][A-ZĐ0-9]{0,7})))"
    r"{0,4})(?![\w-])(?!/(?-i:[A-ZĐ0-9]))"
)
_NUM_PARTS = re.compile(r"([0-9]+)([a-z]?)")
_CANONICAL_SEGMENTS = {"ND": "NĐ", "QD": "QĐ", "HDND": "HĐND", "HDTP": "HĐTP", "BLDTBXH": "BLĐTBXH",
                       "BGDDT": "BGDĐT", "BKHDT": "BKHĐT", "TLD": "TLĐ", "TTG": "TTg"}


class IdError(ValueError):
    """A string that isn't a canonical identifier."""


POINT_LETTERS: tuple[str, ...] = tuple("abcdđeghiklmnopqrstuvxy")  # no f, j, w, z
_ANNEX_RE = re.compile(r"pl([1-9][0-9]{0,2})")
_ARTICLE_RE = re.compile(r"d([1-9][0-9]{0,3}[a-z]?)")
_CLAUSE_RE = re.compile(r"k([1-9][0-9]{0,2}[a-z]?)")
_POINT_RE = re.compile(r"([a-zđ])([1-9]?)")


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


def _canonical(match: re.Match[str]) -> str | None:
    """refs.py's _canonical: the canonical form of a document number found in text, or None."""
    num = _NUM_PARTS.fullmatch(match.group("num").lower())
    if num is None or int(num.group(1)) == 0:
        return None
    number = f"{int(num.group(1)):02d}{num.group(2)}"
    code = "-".join(_CANONICAL_SEGMENTS.get(seg.strip().upper(), seg.strip().upper())
                    for seg in match.group("code").split("-"))
    year = match.group("year")
    candidate = f"{number}/{year}/{code}" if year else f"{number}/{code}"
    return candidate if _NUMBER_RE.fullmatch(candidate) else None


def _format_path(annex: int | None, article: str | None, clause: str | None, point: str | None) -> str:
    parts = []
    if annex is not None:
        parts.append(f"pl{annex}")
    if article is not None:
        parts.append(f"d{article}")
    if clause is not None:
        parts.append(f"k{clause}")
    if point is not None:
        parts.append(point)
    return ".".join(parts)


def _canonical_path(raw: str) -> str | None:
    """refs.py's ProvisionPath.parse then str: the path as the pack writes it, or None for one it cannot read."""
    try:
        parts = _split_path(raw)
        text = _format_path(*parts)
        return text if _split_path(text) == parts else None
    except IdError:
        return None


# ---- vendored from sai_evalset/packs/vn_legal/__init__.py: _CITATION and refs_in_text ---------------------------------------
_CITATION = re.compile(
    r"(?:điểm\s+(?P<point>[a-zđ])\s*,?\s*)?"
    r"(?:khoản\s+(?P<clause>[0-9]+[a-z]?)\s*,?\s*)?"
    r"(?:điều\s+(?P<article>[0-9]+[a-z]?)\s*,?\s*(?:của\s+)?)?"
    r"(?:(?:bộ luật|luật|nghị định|nghị quyết|thông tư liên tịch|thông tư|quyết định|pháp lệnh|chỉ thị|lệnh"
    r"|hiến pháp)\s+)?(?:số\s+)?" + SEARCH_PATTERN,
    re.IGNORECASE)


def _numbered(text: str) -> Iterator[tuple[int, int, str, str | None]]:
    """(start, end, document, path) of each numbered citation in normalised text, as the pack reads it: the Dieu, Khoan
    and Diem said right before the number make its path."""
    for match in _CITATION.finditer(text):
        doc = _canonical(match)
        if doc is None:
            continue
        parts = []
        if match.group("article"):
            parts.append(f"d{match.group('article').lower()}")
            if match.group("clause"):
                parts.append(f"k{match.group('clause').lower()}")
                if match.group("point"):
                    parts.append(match.group("point").lower())
        yield match.start(), match.end(), doc, (_canonical_path(".".join(parts)) if parts else None)


def refs_in_text(text: str) -> list[str]:
    """The pack's refs_in_text: the numbered citations in `text`, canonical, each once, in text order."""
    found: list[str] = []
    for _, _, doc, path in _numbered(normalize_text(text or "")):
        ref = f"{doc}#{path}" if path else doc
        if ref not in found:
            found.append(ref)
    return found


# ---- citations: what a reply cites ----------------------------------------------------------------------------------------

class Citation(NamedTuple):
    doc: str
    path: str | None
    pin: str | None


_DSTROKE = "\N{LATIN SMALL LETTER D WITH STROKE}"
# What may follow a document number written as a reference: #path and @YYYY-MM-DD, each optional.
_TAIL = re.compile(rf"(?:#(?P<path>[a-z0-9{_DSTROKE}]+(?:\.[a-z0-9{_DSTROKE}]+)*))?(?:@(?P<pin>\d{{4}}-\d{{2}}-\d{{2}}))?")
_SOURCE_DOC = re.compile(r"(?<![\w:/-])(?P<doc>src:[a-z0-9-]+:[A-Za-z0-9._-]*[A-Za-z0-9])")
_TRAILING = ".,;:!?)]}'\""


def _pin(text: str | None) -> str | None:
    if text is None:
        return None
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError:
        return None


def _written(text: str, end: int) -> tuple[str | None, str | None]:
    """The path and the pin written right after a document number that ends at `end` (#d7.k1@2099-04-01), each None when
    not written, or not one the pack reads."""
    tail = _TAIL.match(text, end)          # every part is optional: it always matches
    return (_canonical_path(tail.group("path")) if tail.group("path") else None), _pin(tail.group("pin"))


# The pack reads one phrasing ("khoan 1 Dieu 7 Luat so N"), and a gating key that reads one phrasing misses the others: a
# required citation written "Dieu 7 khoan 1 Luat so N" scored 0, and a forbidden one written so scored 1. This reader keeps the
# pack's (the result holds every provision the pack reads) and also reads what a person writes:
# - Dieu, Khoan and Diem in any case, with or without accents, in either order, with their lists (7, 8 / 7 va 8 / khoan 1, khoan 2 /
#   diem a, b) and ranges (7 den 9, 7-9), up to MEMBERS_MAX a list;
# - markdown emphasis and code marks (* _ `) around the words;
# - D with a stroke for Dieu (D7, D.7);
# - each run of provisions goes with the NEAREST law of its own sentence: the law that follows it ("khoan 1 Dieu 7 Luat Dat dai nam
#   2099 so N": the law's own name, from its type word to its number, is part of the law, and so are a "cua" before it and a "so"
#   before the number) or the law before it ("Luat so N (khoan 1 Dieu 7)", "Luat so N, Dieu 7"); distance is the letters between,
#   with no limit, a parenthesis or a colon opened right after a law ties what is inside to it, a law named inside a
#   parenthesis that has closed is not the one the next provision follows, and a tie goes to the law that follows, as the pack
#   reads; a sentence with one law gives it to every provision of the sentence, either side of it;
# - a clause or a point after the law's number ("Dieu 7 Luat so N (khoan 1)") goes with the article before it;
# - each provision with its own law, and several provisions of one law that are not a list ("khoan 1 Dieu 7 va khoan 2 Dieu 8").
# A provision in a sentence with no law number, a clause or a point of no article, and a number the path grammar cannot hold name
# no provision. A reference written out (31/2099/QH99#d7.k1@2099-04-01) beats the words before it.

MEMBERS_MAX = 50                  # a list or a range of articles, clauses or points names at most this many
PATHS_MAX = 200                   # and one citation of provisions at most this many paths
# What one reply may cost the reader. Past any of these it stops, says why (`Cited.cut`), and the reply scores 0 on
# citations_within_cap: a reply that names thousands of provisions is not an answer, and reading it must not hang.
READ_CHARS_MAX = 1_000_000        # characters of a reply read for citations
PROVISIONS_MAX = 5000             # provisions (Dieu 7, khoan 1 ...) looked at
CITED_MAX = 1000                  # paths expanded, and citations (documents and provisions) kept
GAP_MAX = 400                     # characters between a provision and a law that are weighed: farther is far
FAR = 10 ** 6
_MARKS = re.compile(r"[*`]|(?<![A-Za-z0-9])_|_(?![A-Za-z0-9])")        # emphasis and code marks a reply may put around words
_SEARCH_RE = re.compile(SEARCH_PATTERN, re.IGNORECASE)
_DASHES = "\N{EN DASH}\N{EM DASH}"
_NUM = r"[1-9][0-9]{0,3}[a-z]?"
_JOIN = rf"(?:\s*[,;]\s*|\s+(?:va|hoac)\s+|\s*[-{_DASHES}]\s*|\s+(?:den|to)\s+)"
_NUMS = rf"{_NUM}(?:{_JOIN}{_NUM})*"
_LETTERS = r"[a-z](?:\s*[,;]\s*[a-z]|\s+(?:va|hoac)\s+[a-z])*"
_PROVISION = re.compile(
    rf"\b(?:(?:(?P<art>dieu)\s*|(?P<ab>d)\.?\s*)(?P<an>{_NUMS})|(?P<cl>khoan)\s*(?P<cn>{_NUMS})"
    rf"|(?P<pt>diem)\s+(?P<pn>{_LETTERS}))"
    r"(?![\w/])(?!\s*/)", re.IGNORECASE)
_MEMBER = re.compile(rf"(?P<n>{_NUM})|(?P<range>\s+(?:den|to)\s+|\s*[-{_DASHES}]\s*)", re.IGNORECASE)
_SINGLE = re.compile(r"(?<![a-z])[a-z](?![a-z])", re.IGNORECASE)
_LIGHT = re.compile(rf"[\s,;:()\[\]{_DASHES}-]*(?:(?:va|hoac|cua|tai|theo|thuoc|trong|den|to|tu)\b[\s,;:()\[\]{_DASHES}-]*)*",
                    re.IGNORECASE)
_AND = re.compile(r"\b(?:va|hoac)\b|;", re.IGNORECASE)
_BREAK = re.compile(r"[;!?\n]|\.(?=\s|$)")
_TYPE = re.compile(r"\b(?:bo\s+luat|luat|nghi\s+dinh|nghi\s+quyet|thong\s+tu|quyet\s+dinh|phap\s+lenh|chi\s+thi|lenh"
                   r"|hien\s+phap)\b", re.IGNORECASE)
_LINKS = frozenset(("cua", "trong", "thuoc", "tai", "theo", "o"))      # of, in, belonging to, at, according to: they join
_WORD = re.compile(r"\w+")
_RANGE = re.compile(rf"\s*(?:den|to|[-{_DASHES}])\s*", re.IGNORECASE)
_RANK = {"pt": 0, "cl": 1, "art": 2}                 # a path runs from the article (2) down to the point (0)


def _fold_table() -> dict[int, str]:
    """Each Latin letter with marks to the letter without, and d with stroke to d: one character to one, so that a position in
    the folded text is a position in the text."""
    table = {}
    for code in [*range(0xC0, 0x250), *range(0x1E00, 0x1F00)]:
        base = unicodedata.normalize("NFD", chr(code))[0]
        if base.isascii() and base.isalpha():
            table[code] = base
    table.update({0x110: "D", 0x111: "d", 0xD0: "D", 0xF0: "d"})
    return table


_FOLD = _fold_table()


class _Provision(NamedTuple):
    start: int
    end: int
    kind: str                  # art, cl or pt
    members: list              # the numbers or letters it names
    gap: str                   # in a run: the text between the one before and this one


def _between(first: str, last: str) -> list[str]:
    """The numbers strictly between two, when they are whole numbers one after the other and a range of that length is listed."""
    if first.isdigit() and last.isdigit() and 1 < int(last) - int(first) <= MEMBERS_MAX:
        return [str(n) for n in range(int(first) + 1, int(last))]
    return []


def _members(listed: str) -> list[str]:
    """The numbers a list names, in order: "7, 8" and "7 va 8" are two, "7 den 9" and "7-9" every number from 7 to 9 (a range
    too long to list keeps its ends)."""
    found: list[str] = []
    ranged = False
    for token in _MEMBER.finditer(listed):
        number = token.group("n")
        if number is None:
            ranged = True
            continue
        if ranged and found:
            found += _between(found[-1], number)
        found.append(number.lower())
        ranged = False
        if len(found) >= MEMBERS_MAX:
            break
    return found


def _point(char: str) -> str | None:
    char = "\N{LATIN SMALL LETTER D WITH STROKE}" if char in "\N{LATIN SMALL LETTER D WITH STROKE}\N{LATIN CAPITAL LETTER D WITH STROKE}" \
        else char.lower()
    return char if char in POINT_LETTERS else None


class _Budget:
    """What one reply has left to cost the reader: provisions to look at, paths to expand. `cut` says what ran out first."""

    def __init__(self) -> None:
        self.paths = CITED_MAX
        self.cut: str | None = None
        self.end: int | None = None            # where in the text it ran out: nothing from there on is read

    def stop(self, why: str, at: int | None = None) -> None:
        self.cut = self.cut or why
        if at is not None:
            self.end = at if self.end is None else min(self.end, at)


def _provisions(plain: str, folded: str, budget: _Budget) -> list[_Provision]:
    found: list[_Provision] = []
    for match in _PROVISION.finditer(folded):
        if match.group("ab") and plain[match.start()] not in "\N{LATIN CAPITAL LETTER D WITH STROKE}\N{LATIN SMALL LETTER D WITH STROKE}":
            continue                           # a D with no stroke (d7, Vitamin D7) is no abbreviation of Dieu
        kind, group = ("art", "an") if match.group("art") or match.group("ab") else \
            ("cl", "cn") if match.group("cl") else ("pt", "pn")
        begin, finish = match.span(group)
        if kind == "pt":
            members = [letter for hit in _SINGLE.finditer(folded, begin, finish) if (letter := _point(plain[hit.start()]))]
        else:
            members = _members(folded[begin:finish])
        if members:
            if len(found) >= PROVISIONS_MAX:
                budget.stop(f"the reply names more than {PROVISIONS_MAX:,} provisions: the rest were not read", match.start())
                break
            found.append(_Provision(match.start(), match.end(), kind, members, ""))
    return found


def _hierarchies(run: list[_Provision]) -> list[list[_Provision]]:
    """The citations a run of provisions makes: pt, cl and art in order (or art, cl, pt) make one; a list repeats a level; the
    other direction, or "va" between two levels ("Dieu 7 va khoan 1 Dieu 8"), starts another."""
    found: list[list[_Provision]] = []
    current: list[_Provision] = []
    direction = None
    last = 0
    for provision in run:
        rank = _RANK[provision.kind]
        if current and rank == last and _RANGE.fullmatch(provision.gap):          # "Dieu 7 den Dieu 9": every article between
            provision = provision._replace(members=[*_between(current[-1].members[-1], provision.members[0]),
                                                    *provision.members])
        if current and rank != last:
            if _AND.search(provision.gap):
                found.append(current)
                current, direction = [], None
            elif direction is None:
                direction = "up" if rank > last else "down"
            elif (direction == "up") == (rank < last):
                found.append(current)
                current, direction = [], None
        current.append(provision)
        last = rank
    if current:
        found.append(current)
    return found


def _paths(hierarchy: list[_Provision], budget: _Budget, at: int) -> list[str | None]:
    """The paths one citation of provisions names: every article, with every clause, with every point; None where it names no
    article (a clause or a point of no article is not a provision a path can say). A citation names at most PATHS_MAX, and a
    reply at most CITED_MAX: past that nothing more is expanded, and the budget says so."""
    level: dict[str, list[str]] = {"art": [], "cl": [], "pt": []}
    for provision in hierarchy:
        level[provision.kind] += provision.members
    articles, clauses, points = ([*dict.fromkeys(level[kind])][:MEMBERS_MAX] for kind in ("art", "cl", "pt"))
    found: list[str | None] = []
    room = min(PATHS_MAX, budget.paths)
    for article in articles:
        for clause in clauses or [None]:
            for point in points or [None]:
                if len(found) >= room:
                    if room == budget.paths:
                        budget.stop(f"the reply names more than {CITED_MAX:,} paths: the rest were not expanded", at)
                    budget.paths -= len(found)
                    return found
                parts = [f"d{article}", *([f"k{clause}"] if clause else []), *([point] if point else [])]
                path = _canonical_path(".".join(parts))
                if path and path not in found:
                    found.append(path)
    budget.paths -= len(found)
    return found or [None]


def _extend(base: str, hierarchy: list[_Provision], budget: _Budget, at: int) -> list[str]:
    """The paths of a clause or a point written after the article of its law ("Dieu 7 Luat so N (khoan 1)"): `base` with it
    added, or `base` itself where the two do not fit (the article has its clause already)."""
    _, _, clause, point = _split_path(base)
    level: dict[str, list[str]] = {"cl": [], "pt": []}
    for provision in hierarchy:
        level[provision.kind] += provision.members
    clauses, points = ([*dict.fromkeys(level[kind])][:MEMBERS_MAX] for kind in ("cl", "pt"))
    if point is not None or (clause is not None and clauses) or not (clauses or points):
        return [base]
    found: list[str] = []
    room = min(PATHS_MAX, budget.paths)
    for new_clause in (clauses or [None]) if clause is None else [None]:
        stem = base if new_clause is None else f"{base}.k{new_clause}"
        for new_point in points or [None]:
            if len(found) >= room:
                if room == budget.paths:
                    budget.stop(f"the reply names more than {CITED_MAX:,} paths: the rest were not expanded", at)
                budget.paths -= len(found)
                return found or [base]
            path = _canonical_path(stem if new_point is None else f"{stem}.{new_point}")
            if path and path not in found:
                found.append(path)
    budget.paths -= len(found)
    return found or [base]


def _forward_cost(gap: str) -> int:
    """How far a run of provisions is from the document number that follows it: the letters between them, leaving out the law's
    own name (from its type word, Luat, Nghi dinh, Bo luat ..., to the number) with the "so" before the number and the "cua" or
    "trong" before the name. A parenthesis closed between them (the run was inside it, and belongs to what came before) costs
    one more. FAR where the gap is long."""
    if len(gap) > GAP_MAX:
        return FAR
    named = _TYPE.search(gap)
    words = _WORD.findall((gap[:named.start()] if named else gap).lower())
    while words and (words[-1] in _LINKS or (named is None and words[-1] == "so")):
        words.pop()
    return sum(map(len, words)) + gap.lstrip().startswith(")")


def _backward_cost(gap: str) -> int:
    """How far a run of provisions is from the document number before it: the letters between them, leaving out the "tai" or
    "theo" that join them. A parenthesis or a colon opened right after the number (the run is inside it) ties the run to the
    law: one less. FAR where the gap is long."""
    if len(gap) > GAP_MAX:
        return FAR
    words = _WORD.findall(gap.lower())
    while words and words[-1] in _LINKS:
        words.pop()
    return sum(map(len, words)) - gap.rstrip().endswith(("(", ":"))


def _prose(plain: str, budget: _Budget) -> list[tuple[int, Citation]]:
    """(position, citation) of what prose cites: each document number with the provisions that go with it. A run of provisions
    goes with the nearest document of its own sentence (a tie goes to the one that follows)."""
    folded = plain.translate(_FOLD)
    documents = [(m.start(), m.end(), doc) for m in _SEARCH_RE.finditer(plain) if (doc := _canonical(m))]
    documents += [(m.start(), m.end(), m.group("doc")) for m in _SOURCE_DOC.finditer(plain)]
    items = sorted([(d[0], 1, d) for d in documents] + [(p.start, 0, p) for p in _provisions(plain, folded, budget)],
                   key=lambda item: (item[0], item[1]))
    sequence: list[tuple[str, object]] = []               # runs of provisions, and documents, in text order
    run: list[_Provision] = []
    for _, kind, item in items:
        if kind == 1:
            if run:
                sequence.append(("run", run))
                run = []
            sequence.append(("doc", item))
        elif run and _LIGHT.fullmatch(folded, run[-1].end, item.start):
            run.append(item._replace(gap=folded[run[-1].end:item.start]))
        else:
            if run:
                sequence.append(("run", run))
            run = [item]
    if run:
        sequence.append(("run", run))
    breaks = [m.start() for m in _BREAK.finditer(folded)]

    def sentence(position: int) -> int:
        return bisect.bisect_left(breaks, position)

    before: list[int | None] = []                          # the document before each element, and the one after
    last = None
    for i, (kind, _) in enumerate(sequence):
        before.append(last)
        last = i if kind == "doc" else last
    after: list[int | None] = [None] * len(sequence)
    following = None
    for i in range(len(sequence) - 1, -1, -1):
        after[i] = following
        following = i if sequence[i][0] == "doc" else following

    def reach(index: int) -> int:                          # where a document ends, its #path@pin written after the number too
        return _TAIL.match(plain, sequence[index][1][1]).end()

    def has_article(hierarchy: list[_Provision]) -> bool:
        return any(provision.kind == "art" for provision in hierarchy)

    attached: dict[int, list[tuple[int, list[str | None]]]] = {}
    for i, (kind, value) in enumerate(sequence):
        if kind != "run":
            continue
        hierarchies = _hierarchies(value)
        begin = value[0].start
        if i and sequence[i - 1][0] == "doc" and attached.get(i - 1) and not has_article(hierarchies[0]) \
                and sentence(sequence[i - 1][1][0]) == sentence(begin) \
                and _LIGHT.fullmatch(folded, reach(i - 1), begin):
            # "Dieu 7 Luat so N (khoan 1)": a clause or a point written after the law goes with the article before it
            position, paths = attached[i - 1][-1]
            merged = [*dict.fromkeys(new for path in paths if path for new in _extend(path, hierarchies[0], budget, begin))]
            attached[i - 1][-1] = (position, merged or paths)
            hierarchies = hierarchies[1:]
            begin = hierarchies[0][0].start if hierarchies else begin
        hierarchies = [hierarchy for hierarchy in hierarchies if has_article(hierarchy)]    # a clause of no article names none
        if not hierarchies:
            continue
        back, ahead = before[i], after[i]
        if back is not None and folded[reach(back):begin].lstrip().startswith(")") and before[back] is not None \
                and sentence(sequence[before[back]][1][0]) == sentence(begin):
            back = before[back]                            # a law named inside a parenthesis that closed is not the one it follows
        if back is not None and sentence(sequence[back][1][0]) != sentence(begin):
            back = None
        if ahead is not None and sentence(sequence[ahead][1][0]) != sentence(value[-1].end - 1):
            ahead = None
        if back is None and ahead is None:
            continue
        if back is not None and ahead is not None:
            target = back if _backward_cost(folded[reach(back):begin]) \
                < _forward_cost(folded[value[-1].end:sequence[ahead][1][0]]) else ahead
        else:
            target = back if back is not None else ahead
        paths = [path for hierarchy in hierarchies for path in _paths(hierarchy, budget, begin)]
        attached.setdefault(target, []).append((begin, paths))
    found: list[tuple[int, Citation]] = []
    for i, (kind, value) in enumerate(sequence):
        if kind != "doc" or (budget.end is not None and value[0] >= budget.end):
            continue
        start, end, doc = value
        written, pin = _written(plain, end)
        groups = attached.get(i, [])
        paths = [*dict.fromkeys(path for _, group in groups for path in group if path)]
        for path in [written] if written else paths or [None]:
            found.append((min([start, *(position for position, _ in groups)]), Citation(doc, path, pin)))
    return found


def _vn_citations(text: str, budget: _Budget) -> list[Citation]:
    plain = _MARKS.sub(" ", normalize_text(text or ""))
    found = _prose(plain, budget)
    covered = {(citation.doc, ".".join(parts[:n])) for _, citation in found if citation.path
               for parts in [citation.path.split(".")] for n in range(1, len(parts) + 1)}
    for start, end, doc, path in _numbered(plain):
        written, pin = _written(plain, end)
        if budget.end is not None and start >= budget.end:
            break
        if (written or path) and (doc, written or path) not in covered:     # a path of the pack's this reader did not name
            found.append((start, Citation(doc, written or path, pin)))
    return _kept(list(dict.fromkeys(citation for _, citation in sorted(found, key=lambda item: item[0]))), budget)


def _kept(found: list[Citation], budget: _Budget) -> list[Citation]:
    """The citations a reply may have: CITED_MAX, the first ones."""
    if len(found) > CITED_MAX:
        budget.stop(f"the reply makes more than {CITED_MAX:,} citations: the rest were not read")
        return found[:CITED_MAX]
    return found


def _generic_citations(text: str, known_docs: Iterable[str]) -> list[Citation]:
    docs = sorted({doc for doc in known_docs if doc}, key=len, reverse=True)
    if not docs:
        return []
    pattern = re.compile(r"(?<![\w#@./-])(?P<doc>" + "|".join(map(re.escape, docs)) + r")(?![\w-]|\.\w)"
                         r"(?:#(?P<path>[^\s#@]+))?(?:@(?P<pin>\d{4}-\d{2}-\d{2}))?")
    found = []
    for match in pattern.finditer(unicodedata.normalize("NFC", text or "")):
        path = (match.group("path") or "").rstrip(_TRAILING) or None
        found.append(Citation(match.group("doc"), path, _pin(match.group("pin"))))
    return list(dict.fromkeys(found))


class Cited(NamedTuple):
    """What a reply cites, and, where the reader stopped before the end of it (the reply was too long, named too many
    provisions or paths or citations), why."""
    found: list[Citation]
    cut: str | None = None


def read_reply(text: str, pack: str | None, known_docs: Iterable[str] = ()) -> Cited:
    """What `text` cites, each once in text order: for vn-legal the pack's numbered citations and references written as
    the pack writes them; for any other pack the ids in `known_docs`, found by their text. The reader reads READ_CHARS_MAX
    characters, looks at PROVISIONS_MAX provisions, expands CITED_MAX paths and keeps CITED_MAX citations: past one of them it
    stops, and `cut` says which."""
    text = text or ""
    budget = _Budget()
    if len(text) > READ_CHARS_MAX:
        text = text[:READ_CHARS_MAX]
        budget.stop(f"the reply is longer than {READ_CHARS_MAX:,} characters: the rest was not read")
    if pack == "vn-legal":
        found = _vn_citations(text, budget)
    else:
        found = _kept(_generic_citations(text, known_docs), budget)
    return Cited(found, budget.cut)


def citations(text: str, pack: str | None, known_docs: Iterable[str] = ()) -> list[Citation]:
    """What `text` cites (read_reply's citations, without why a long reply was cut short)."""
    return read_reply(text, pack, known_docs).found


def _within(path: str, outer: str) -> bool:
    return path == outer or path.startswith(outer + ".")


def covers(cited: Citation, ref: dict) -> bool:
    """Whether a citation meets a required reference: its document, at its path or inside it, and its version when both
    say one."""
    if cited.doc != ref["doc"] or (cited.pin and ref.get("pin") and cited.pin != ref["pin"]):
        return False
    return ref.get("path") is None or (cited.path is not None and _within(cited.path, ref["path"]))


def related(cited: Citation, ref: dict) -> bool:
    """Whether a citation is of what a reference names, of what holds it, or of what lies in it: the same document (at the
    same version where both say one), and the same path, one inside the other, or one of them naming the document alone."""
    if cited.doc != ref["doc"] or (cited.pin and ref.get("pin") and cited.pin != ref["pin"]):
        return False
    return ref.get("path") is None or cited.path is None or _within(cited.path, ref["path"]) \
        or _within(ref["path"], cited.path)


def violates(cited: Citation, ref: dict, *, naming_counts: bool) -> bool:
    """Whether a citation rests on a forbidden reference: a provision at its path or inside it, a version only when the
    reply names it, and the document named alone only where `naming_counts` (an opaque pack has no provisions to cite)."""
    if cited.doc != ref["doc"] or (ref.get("pin") and cited.pin != ref["pin"]):
        return False
    if ref.get("path") is None:
        return naming_counts or cited.path is not None
    return cited.path is not None and _within(cited.path, ref["path"])


# ---- the status table, baked: each id's versions, and whether each is in force on the case's as_of -------------------------
# vendored from sai_evalset/status.py (versions_of, in_force), over rows {id: [{"version", "in_force"}]}.

def versions_of(rows: dict, doc: str, path: str | None) -> list[dict] | None:
    parts = path.split(".") if path else []
    for cut in range(len(parts), 0, -1):
        found = rows.get(f"{doc}#{'.'.join(parts[:cut])}")
        if found:
            return found
    return rows.get(doc) or None


def in_force(rows: dict, doc: str, path: str | None, pin: str | None) -> bool | None:
    """Whether the reference is in force on as_of; None when the table says nothing of it (or of its pinned version)."""
    versions = versions_of(rows, doc, path)
    if versions is None:
        return None
    if pin is not None:
        versions = [version for version in versions if version["version"] == pin]
        if not versions:
            return None
    return any(version["in_force"] for version in versions)


# ---- the tool log ----------------------------------------------------------------------------------------------------------

class Call(NamedTuple):
    name: str
    args: str
    result: str | None = None                    # what the tool returned, as text; None when the log keeps none
    failed: bool = False                         # the entry has an error


@dataclass
class ToolLog:
    present: bool                                # the harness wrote tool-calls.jsonl
    calls: list = field(default_factory=list)    # the entries that read
    malformed: int = 0                           # the lines that did not

    @property
    def has_results(self) -> bool:
        return any(call.result is not None for call in self.calls)


def _strings(value: object) -> list[str]:
    """Every string value in a parsed JSON value, in order (a walk with no recursion: a log's JSON may be deep)."""
    found: list[str] = []
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            found.append(item)
        elif isinstance(item, dict):
            stack.extend(reversed(list(item.values())))
        elif isinstance(item, list):
            stack.extend(reversed(item))
    return found


def _args_text(arguments: object) -> str:
    """The text a check looks in for a call's arguments: an object (or JSON text of one: a harness that dumps with
    ensure_ascii writes \\u1ea5 for a letter) as JSON with its non-ASCII text kept and its keys sorted, followed by each
    string in it that JSON writes with an escape (a quote, a backslash, a control code) as the string itself, so that a
    needle holding one is found. Text that is not JSON is the text it is."""
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except (ValueError, RecursionError):
            return arguments
        if isinstance(parsed, str):
            return parsed
        if not isinstance(parsed, dict | list):
            return arguments
        arguments = parsed
    if arguments is None:
        return ""
    try:
        text = json.dumps(arguments, ensure_ascii=False, sort_keys=True, default=str)
    except (ValueError, RecursionError, TypeError):
        return ""                                  # nested too deep to write out (or not JSON at all): no text to look in
    return text + "".join("\n" + item for item in _strings(arguments)
                          if any(char in '"\\' or ord(char) < 32 for char in item))


def _result_text(result: object) -> str | None:
    """A result as text: a string as it is, anything else as JSON."""
    if result is None or isinstance(result, str):
        return result
    return json.dumps(result, ensure_ascii=False, sort_keys=True, default=str)


def parse_tool_calls(text: str | None) -> ToolLog:
    """The log's calls; None is a log that was never written."""
    if text is None:
        return ToolLog(False)
    log = ToolLog(True)
    for line in text.split("\n"):                       # JSON Lines: a line ends at a newline, not at U+2028
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except (ValueError, RecursionError):
            entry = None
        if isinstance(entry, dict) and isinstance(entry.get("name"), str) and entry["name"]:
            log.calls.append(Call(entry["name"], _args_text(entry.get("arguments")), _result_text(entry.get("result")),
                                  entry.get("error") not in (None, False, "")))
        else:
            log.malformed += 1
    return log


def _read(path: str | Path, limit: int) -> tuple[str | None, bool]:
    """The text of a file (a BOM and bad bytes tolerated), cut at `limit` bytes; None where it can't be read."""
    try:
        with open(path, "rb") as handle:
            data = handle.read(limit + 1)
    except OSError:
        return None, False
    return data[:limit].decode("utf-8-sig", errors="replace"), len(data) > limit


def read_tool_calls(path: str | Path) -> ToolLog:
    text, _ = _read(path, MAX_TOOL_LOG_BYTES)
    return parse_tool_calls(text)


# ---- evidence_required_read ------------------------------------------------------------------------------------------------

def read_covers(read: Citation, ref: dict) -> bool:
    """Whether an id an evidence tool returned covers a required reference: the same provision, or the one it is part of
    (the article holds its clause); not a part of it (a point is not the whole clause). A pin is compared when both say
    one."""
    if read.doc != ref["doc"] or (read.pin and ref.get("pin") and read.pin != ref["pin"]):
        return False
    if ref.get("path") is None or read.path is None:
        return True
    return ref["path"] == read.path or ref["path"].startswith(read.path + ".")


def read_citations(expected: dict, tools: ToolLog) -> list[Citation]:
    """The ids the plan's evidence tools returned: in each successful call's result, each whole match of the plan's
    id_pattern (a match that runs on into a letter or digit is cut short and dropped, as the engine drops it), or with no
    pattern the pack's citations."""
    spec = expected.get("evidence_read") or {}
    pack = expected.get("pack")
    known = {ref["doc"] for group in (expected.get("evidence") or {}).values() for ref in group}
    pattern = re.compile(spec["id_pattern"]) if spec.get("id_pattern") else None
    found: list[Citation] = []
    for call in tools.calls:
        if call.name not in (spec.get("tools") or []) or call.failed or call.result is None:
            continue
        if pattern is None:
            found += citations(call.result, pack, known)
            continue
        for match in pattern.finditer(call.result):
            if not call.result[match.end():match.end() + 1].isalnum():
                found += citations(match.group(0), pack, known)
    return list(dict.fromkeys(found))


def _read_key(expected: dict, required: list, tools: ToolLog) -> tuple[int | None, str | None]:
    """(the evidence_required_read key or None, why it can't be known or what was not read)."""
    spec = expected.get("evidence_read")
    if not spec or not spec.get("tools"):
        return None, "the plan names no evidence tool"
    if not required:
        return None, "the case requires no reference"
    if not tools.present:
        return None, f"no {TOOLS_FILE}"
    if not tools.has_results:
        return None, f"{TOOLS_FILE} holds no result"
    seen = read_citations(expected, tools)
    unread = [ref["ref"] for ref in required if not any(read_covers(found, ref) for found in seen)]
    return (0, f"not read: {', '.join(unread)}") if unread else (1, None)


# ---- the score -------------------------------------------------------------------------------------------------------------

@dataclass
class Verdict:
    rewards: dict
    reasons: dict
    report: dict


def _texts(check: dict, lists: dict) -> list[str]:
    given = check.get("any_of")
    if given is not None and not isinstance(given, list):
        raise ValueError(f"check {check.get('id')} has an any_of that is not a list of texts")
    found = list(given or [])
    if check.get("list") is not None:
        if check["list"] not in lists:
            raise ValueError(f"check {check.get('id')} names the list {check['list']!r}, which expected.json lacks")
        if not isinstance(lists[check["list"]], list):
            raise ValueError(f"check {check.get('id')} names the list {check['list']!r}, which is not a list of texts")
        found += lists[check["list"]]
    return [text for text in found if isinstance(text, str) and text]


def _ref_text(cited: Citation) -> str:
    return cited.doc + (f"#{cited.path}" if cited.path else "") + (f"@{cited.pin}" if cited.pin else "")


def _run_check(check: dict, expected: dict, folded: Callable[[str], str], present: bool, cites: list[Citation],
               tools: ToolLog) -> tuple[int, str | None]:
    """(1 or 0, why not) for one typed check; `folded(mode)` is the reply folded as that mode says."""
    kind = check.get("type")
    if kind in ("must_contain", "must_not_contain"):
        if not present:
            return 0, NO_ANSWER
        mode = check.get("fold") or "exact"
        reply = folded(mode)
        needles = _texts(check, expected.get("lists") or {})
        hits = [text for text in needles if fold_text(text, mode) in reply]
        if kind == "must_contain":
            return (1, None) if hits else (0, f"none of the {len(needles)} texts it asks for is in the reply")
        return (0, f"the reply holds {', '.join(repr(text) for text in hits[:3])}, which it must not") if hits else (1, None)
    if kind in ("tool_called", "tool_not_called"):
        if not tools.present:
            return 0, f"no {TOOLS_FILE}: the harness did not report its tool calls"
        name = check["name"]
        given = check.get("args_contain")
        needles = [given] if isinstance(given, str) else list(given or [])
        count = sum(1 for call in tools.calls if call.name == name
                    and all(fold_text(text) in fold_text(call.args) for text in needles))
        if kind == "tool_called":
            minimum = check.get("min", 1)
            return (1, None) if count >= minimum else (0, f"{name} was called {count} times, and the check needs {minimum}")
        if tools.malformed:
            return 0, f"{tools.malformed} lines of {TOOLS_FILE} did not read, so no call can be ruled out"
        return (1, None) if count == 0 else (0, f"{name} was called {count} times")
    if kind == "vn.cites_in_force":
        if not present:
            return 0, NO_ANSWER
        rows = expected.get("status")
        if rows is None:
            raise ValueError(f"check {check.get('id')} needs the status table, which expected.json lacks")
        ended = [_ref_text(cited) for cited in cites if (cited.path or cited.pin)
                 and in_force(rows, cited.doc, cited.path, cited.pin) is False]
        return (0, f"the reply cites what is not in force on {expected.get('as_of')}: {', '.join(ended)}") if ended \
            else (1, None)
    raise ValueError(f"check {check.get('id')} has the type {kind!r}, which this verifier does not score")


def score(expected: dict, answer: str | None, tools: ToolLog, *, answer_cut: bool = False) -> Verdict:
    present = bool(answer and answer.strip())
    text = answer or ""
    evidence = expected.get("evidence") or {}
    required, acceptable, forbidden = (evidence.get(role) or [] for role in ("required", "acceptable", "forbidden"))
    pack = expected.get("pack")
    known = {ref["doc"] for group in (required, acceptable, forbidden) for ref in group}
    reading = read_reply(text, pack, known) if present else Cited([])
    cites = reading.found
    reasons: dict[str, list[str]] = {}
    keys: dict[str, int] = {"answer_present": int(present)}
    if not present:
        reasons["answer_present"] = [f"no final answer: {ANSWER_FILE} is missing or empty"]
    missing = [ref["ref"] for ref in required if not any(covers(cited, ref) for cited in cites)]
    keys["evidence_required_cited"] = int(present and not missing)
    if not present:
        reasons["evidence_required_cited"] = [NO_ANSWER]
    elif missing:
        reasons["evidence_required_cited"] = [f"not cited: {', '.join(missing)}"]
    relied = [ref["ref"] for ref in forbidden
              if any(violates(cited, ref, naming_counts=pack != "vn-legal") for cited in cites)]
    unread = bool(forbidden) and reading.cut is not None            # what was not read cannot be shown to hold no forbidden citation
    keys["evidence_forbidden_absent"] = int(present and not relied and not unread)
    if not present:
        reasons["evidence_forbidden_absent"] = [NO_ANSWER]
    elif relied:
        reasons["evidence_forbidden_absent"] = [f"cited what is forbidden: {', '.join(relied)}"]
    elif unread:
        reasons["evidence_forbidden_absent"] = [f"not shown: the verifier stopped reading citations: {reading.cut}"]
    behavior = expected.get("behavior")
    extra = [cited for cited in cites if not any(related(cited, ref) for ref in (*required, *acceptable))]
    asked = behavior in NO_EVIDENCE_BEHAVIORS and not required and not acceptable
    unsupported = [cited for cited in cites if cited.path] if asked else []
    keys["no_unsupported_citation"] = int(present and not unsupported and not (asked and reading.cut))
    keys["citations_within_cap"] = int(present and len(extra) <= CITATION_CAP and reading.cut is None)
    if not present:
        reasons["no_unsupported_citation"] = reasons["citations_within_cap"] = [NO_ANSWER]
    if present and unsupported:
        reasons["no_unsupported_citation"] = [f"the case expects the reply to {behavior} and names no evidence, and the reply "
                                              f"cites {', '.join(_ref_text(cited) for cited in unsupported[:3])}"]
    elif present and asked and reading.cut:
        reasons["no_unsupported_citation"] = [f"not shown: the verifier stopped reading citations: {reading.cut}"]
    if present and reading.cut:
        reasons["citations_within_cap"] = [f"the verifier stopped reading citations: {reading.cut}"]
    elif present and len(extra) > CITATION_CAP:
        reasons["citations_within_cap"] = [f"{len(extra)} citations beyond the evidence the case names, where up to "
                                           f"{CITATION_CAP} are allowed: {', '.join(_ref_text(cited) for cited in extra[:3])}, ..."]
    gating = list(BASE_GATES)
    folds: dict[str, str] = {}

    def folded(mode: str) -> str:
        if mode not in folds:
            folds[mode] = fold_text(text, mode)
        return folds[mode]

    for check in expected.get("checks") or []:
        key = f"check_{check['id']}"
        keys[key], why = _run_check(check, expected, folded, present, cites, tools)
        gating.append(key)
        if why:
            reasons[key] = [f"{check.get('type')}: {why}"]
    read, why = _read_key(expected, required, tools)
    diagnostic = {} if read is None else {"evidence_required_read": read}
    if read == 0:
        reasons["evidence_required_read"] = [why]
    unchecked = bool(expected.get("behavior_unchecked"))
    rewards = {"reward": int(all(keys[key] == 1 for key in gating)), **keys, "extra_citations": len(extra) if present else 0,
               "behavior_unchecked": int(unchecked), **diagnostic, "behavior_judged": 0}
    report = {
        "schema": REPORT_SCHEMA, "verifier": VERIFIER_VERSION, "contract": CONTRACT, "case_id": expected.get("case_id"),
        "pack": pack, "behavior": expected.get("behavior"), "behavior_judged": False, "behavior_unchecked": unchecked, "rubric_judged": False,
        "answer_present": present, "answer_chars": len(text), "answer_cut": answer_cut, "tool_log_present": tools.present,
        "tool_calls": len(tools.calls), "tool_calls_malformed": tools.malformed,
        "cited": [{"doc": cited.doc, "path": cited.path, "pin": cited.pin} for cited in cites],
        "extra_citations": [_ref_text(cited) for cited in extra[:20]], "citation_cap": CITATION_CAP,
        "citations_cut": reading.cut,
        "gating": gating, "diagnostic": diagnostic,
        "diagnostic_unavailable": {} if read is not None else {"evidence_required_read": why},
        "rewards": rewards, "reasons": reasons,
        "unscored_checks": list(expected.get("unscored") or [])}
    return Verdict(rewards, reasons, report)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score an agent's reply to one case, for Harbor.")
    parser.add_argument("--expected", default=str(Path(__file__).resolve().parent / "expected.json"))
    parser.add_argument("--artifacts", default=ARTIFACTS_DIR)
    parser.add_argument("--out", default=VERIFIER_DIR)
    args = parser.parse_args(argv)
    # A verifier that cannot read what it scores raises: no reward file, so Harbor reports an error, never a zero.
    expected = json.loads(Path(args.expected).read_text(encoding="utf-8"))
    if not isinstance(expected, dict) or expected.get("schema") != EXPECTED_SCHEMA:
        raise ValueError(f"{args.expected} is not a {EXPECTED_SCHEMA} file")
    artifacts = Path(args.artifacts)
    answer, cut = _read(artifacts / ANSWER_FILE, MAX_ANSWER_BYTES)
    verdict = score(expected, answer, read_tool_calls(artifacts / TOOLS_FILE), answer_cut=cut)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(verdict.report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out / "reward.json").write_text(json.dumps(verdict.rewards) + "\n", encoding="utf-8")
    print(json.dumps(verdict.rewards))
    return 0


if __name__ == "__main__":
    sys.exit(main())
