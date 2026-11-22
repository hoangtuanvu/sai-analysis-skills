"""The Vietnamese pack's detectors: the shaped personal data of Vietnamese text, and what must never be masked.

The ID, tax and bank-account numbers, phone numbers and plates are adapted from earlier telemetry detectors (COPIED.md,
Ported code). Keyword-anchored numbers come first (MST, CCCD/CMND, account), then bare digit runs
(13-19 digits: an account or card; 12: a CCCD), then mobile and landline numbers, then plates. Here a pattern's group
`v` is what gets masked, so the keyword before a number stays ("CCCD: <id>"). Two heuristics follow, which the telemetry
list doesn't have: house addresses (số 12 ngõ 34 ...) and names (an honorific such as anh, chị or ông, or a common
surname, then capitalised syllables). Names are a heuristic only: the skill keeps the rest out by procedure.

Never masked: an amount of money (a number that doesn't start with 0, then đồng, VNĐ or đ, but not "đồng ý"), the
provinces' names (Hà Nội starts like a name), and the one-letter placeholders lawyers write (ông A, bà B, công ty X),
which the name patterns can't match. E-mail addresses are found even when glued to a Vietnamese letter.
"""
from __future__ import annotations

import re
import sys
import unicodedata

from ... import privacy
from ...fold import strip_marks
from ...masking import Detector
from .data import HONORIFICS, LOWER, PLACES, SURNAMES, UPPER


def _alt(*words: str) -> str:
    return "(?:" + "|".join(re.escape(word) for word in words) + ")"


_MST = _alt("mã số thuế", "ma so thue", "mst", "mã số doanh nghiệp", "ma so doanh nghiep", "msdn")
_ACCOUNT = _alt("số tài khoản", "so tai khoan", "stk", "tk", "tài khoản", "tai khoan")
_CCCD = _alt("cccd", "cmnd", "cmt", "cmtnd", "căn cước", "can cuoc", "chứng minh", "chung minh", "định danh",
             "dinh danh")
_SYLLABLE = rf"[{UPPER}][{LOWER}]+"
_CAPS = rf"[{UPPER}]{{2,}}"
_STREET = r"(?i:ngõ|ngách|hẻm|kiệt|đường|phố|ngo|ngach|hem|kiet|duong|pho)"
_NUMBER = r"\d+[a-zA-Z]?(?:/\d+[a-zA-Z]?)*"

EMAIL = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")
MST = re.compile(rf"(?i)\b{_MST}[^0-9]{{0,15}}(?P<v>[0-9](?:[ .-]?[0-9]){{9,}})")
ACCOUNT_KEYWORD = re.compile(rf"(?i)\b{_ACCOUNT}[^0-9]{{0,15}}(?P<v>[0-9](?:[ .-]?[0-9]){{5,}})")
CCCD_KEYWORD = re.compile(rf"(?i)\b{_CCCD}[^0-9]{{0,20}}(?P<v>[0-9](?:[ .-]?[0-9]){{8,}})")
ACCOUNT_BARE = re.compile(r"(?<![0-9A-Za-z_])(?P<v>[0-9]{13,19})")
CCCD_BARE = re.compile(r"(?<![0-9A-Za-z_])(?P<v>[0-9]{12})")
_PHONE_START = r"(?=[(+0])(?:(?<![0-9a-z_+])|(?<=sđt)|(?<=sdt)|(?<=đt)|(?<=tel))"   # the lookahead skips fast
MOBILE = re.compile(rf"(?i){_PHONE_START}(?P<v>(?:\(?\+?84\)?[ .-]?|\(?0)[35789][0-9](?:\)?[ .-]?[0-9]){{7}})")
LANDLINE = re.compile(rf"(?i){_PHONE_START}(?P<v>(?:\(?\+?84\)?[ .-]?|\(?0)2[0-9](?:\)?[ .-]?[0-9]){{8}})")
PLATE = re.compile(r"(?i)(?=[0-9])(?<![0-9a-z_])(?P<v>[0-9]{2}[ -]?[a-z][a-z0-9]?[ -]?(?:[0-9]{3}[.-]?[0-9]{2}|[0-9]{4}))")
ADDRESS = re.compile(rf"(?i:\bs[ốo])\s+{_NUMBER},?\s+{_STREET}(?:\s+(?:{_NUMBER}|{_STREET}|{_SYLLABLE})){{1,6}}")


def _firsts(words: tuple[str, ...], *, any_case: bool) -> str:
    letters = {word[0] for word in words} | ({word[0].upper() for word in words} if any_case else set())
    return f"(?=[{re.escape(''.join(sorted(letters)))}])"


# Typed without accents, chị and ông are chi and ong; the other honorifics' plain spellings are common words (ba is
# three, co has, bac north), so they stay out.
_HONORIFICS = HONORIFICS + ("chi", "ong")
HONORIFIC_NAME = re.compile(rf"(?i:\b{_firsts(_HONORIFICS, any_case=True)}{_alt(*_HONORIFICS)}\s+)"
                            rf"(?P<v>{_SYLLABLE}(?:\s+{_SYLLABLE}){{0,3}}|{_CAPS}(?:\s+{_CAPS}){{1,3}})")
SURNAME_NAME = re.compile(rf"\b{_firsts(SURNAMES, any_case=False)}{_alt(*SURNAMES)}(?:\s+{_SYLLABLE}){{1,3}}\b")
# A surname typed without accents is often a common word too (Do, To, Ho), so it needs two names after it.
_PLAIN = tuple(sorted({strip_marks(surname) for surname in SURNAMES} - set(SURNAMES)))
PLAIN_SURNAME_NAME = re.compile(rf"\b{_firsts(_PLAIN, any_case=False)}{_alt(*_PLAIN)}(?:\s+{_SYLLABLE}){{2,3}}\b")
NAME_CUE = re.compile(rf"(?i:\bh[ọo]\s+(?:v[àa]\s+)?t[êe]n|\bt[êe]n)\s*:\s*"
                      rf"(?P<v>(?:{_SYLLABLE}|{_CAPS})(?:\s+(?:{_SYLLABLE}|{_CAPS})){{1,3}})")

AMOUNT = re.compile(r"(?i)(?<![\d.,])[1-9]\d*(?:[.,]\d{3})*(?:[.,]\d+)?\s?(?:đồng|vnđ|vnd|đ)(?!\w)(?!\s*ý)")
BARE_AMOUNT = re.compile(r"(?<![\d.,])[1-9]\d{0,2}(?:(?:\.\d{3}){2,}|(?:,\d{3}){2,})(?![.,]?\d)")   # 1.000.000 and up

DETECTORS: tuple[Detector, ...] = (
    Detector("secret", privacy.PATTERNS["secret"]),
    Detector("email", EMAIL),
    Detector("id", MST, "v"),
    Detector("account", ACCOUNT_KEYWORD, "v"),
    Detector("id", CCCD_KEYWORD, "v"),
    Detector("account", ACCOUNT_BARE, "v"),
    Detector("id", CCCD_BARE, "v"),
    Detector("phone", MOBILE, "v"),
    Detector("phone", LANDLINE, "v"),
    Detector("plate", PLATE, "v"),
    Detector("phone", privacy.PATTERNS["phone"]),               # what the generic pack masks, the amounts shielded
    Detector("long_number", privacy.PATTERNS["long_number"]),
    Detector("address", ADDRESS),
    Detector("name", NAME_CUE, "v"),
    Detector("name", HONORIFIC_NAME, "v"),
    Detector("name", SURNAME_NAME),
    Detector("name", PLAIN_SURNAME_NAME),
)
PROTECT: tuple[re.Pattern[str], ...] = (AMOUNT, BARE_AMOUNT)
ALLOW: tuple[str, ...] = tuple(dict.fromkeys(PLACES + tuple(strip_marks(place) for place in PLACES)))


def _format_class() -> str:
    """A regex class of every format character (Unicode category Cf): zero-width spaces and joiners, the BOM, bidi
    marks, the Mongolian vowel separator."""
    ranges: list[list[int]] = []
    for code in range(sys.maxunicode + 1):
        if unicodedata.category(chr(code)) == "Cf":
            if ranges and ranges[-1][1] == code - 1:
                ranges[-1][1] = code
            else:
                ranges.append([code, code])
    return "[" + "".join(re.escape(chr(a)) if a == b else f"{re.escape(chr(a))}-{re.escape(chr(b))}"
                         for a, b in ranges) + "]"


_FORMAT_CLASS = _format_class()
_FORMAT = re.compile(_FORMAT_CLASS)
_JOINING = re.compile(rf"(?<=[^\W\d_]){_FORMAT_CLASS}+(?=[^\W\d_])")    # between two letters: it splits a word


def prepare(text: str) -> str:
    """The text as the detectors read it: NFC; an invisible format character between two letters dropped (it splits a
    word, M8), any other made a space."""
    return _FORMAT.sub(" ", _JOINING.sub("", unicodedata.normalize("NFC", text)))
