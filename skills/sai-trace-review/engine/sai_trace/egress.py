"""The egress layer of `compass-input`: what must not leave in a bundle that goes to a model endpoint, found with high
recall.

privacy.py's `mask` stays what it is, for what the engine shows (digest.md, `show`, reports): a reader there is a person at
the keyboard. Here the reader is a model at an endpoint the engine doesn't control, so a miss costs more than an over-mask,
and this layer finds more, in more forms:

- Every text is read through a normalized view (NFKC, with the invisible format characters dropped, the dashes, dots and
  spaces of other scripts made plain, and percent-encoding, HTML entities, \\u escapes and `[at]` / `[dot]` read), with an
  offset map back into the original, so that `jane.roe%40example.com`, `jane.roe&#64;example.com` and `jane.roe＠example.com`
  are one address and the span cut out is the text as written.
- E-mail addresses; Vietnamese and international phone numbers with +84, (+84), 84, 0084 or 0 prefixes and any one to three
  marks between the groups (spaces, dots, dashes, slashes, pipes, parentheses, a pair of stars), but not across a list item,
  a sentence end or a plus; ID, tax, account and card numbers (a run of nine digits or more, wherever it sits, glued to a
  letter or between hyphens, and spaced groups of three to six digits that make twelve to nineteen); a number said in words.
- The shapes of personal.py: a Vietnamese licence plate, a passport number, IPv4 and IPv6 and MAC addresses, a pair of
  coordinates, a date of birth or an address after its label; and a base64 string that decodes to any of what is found here.
- Not everything: what has letters or markup between its digits, an address with letters between its parts, a hash or other
  hex string (an id, a hash and a key look alike), a postal address that no label introduces, a name nobody listed. The gate
  (gate.py) refuses some of those where it can see them; the rest is on the list compass_input.NOT_COVERED says.
- Credentials in the forms they travel in: vendor prefixes, JWTs, PEM blocks, Authorization / x-api-key / Cookie headers, a
  URL's user:password, a query string's token / key / sig, environment lines (`export X=…`), and any value beside a key whose
  words say credential (token, secret, key, pass, auth, cookie, session) by its length and shape.
- Media (a data URI, or a long base64 run) as a placeholder that carries the payload's sha256.
- The names a person listed, as whole words in any case, with or without accents, as a handle (nguyen_van_binh,
  NguyenVanBinh) and percent-encoded; and the ids a trace carries (a session id, a user id) wherever they recur.

Nothing here is the gate: gate.py reads what is left with other code, so that a hole in a detector here is not a hole in
both. The masker (compass_mask.py) decides what each find is replaced by."""
from __future__ import annotations

import base64
import bisect
import binascii
import hashlib
import html
import json
import re
import unicodedata
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache

from . import credentials, personal
from .credentials import (
    _STEM,
    MEDIA_PLACEHOLDER,
    OWN_TOKEN,
    _entropy,
    key_words,
    looks_secret,
    secret_by_key,
    sensitive_key,
)

__all__ = ["MEDIA_PLACEHOLDER", "OWN_TOKEN", "Listed", "NameMatcher", "Span", "detect", "fold", "key_words", "looks_secret",
           "make_view", "media_placeholder", "numeric_key", "secret_by_key", "sensitive_key", "split_pem_places"]

# ---- what is found ------------------------------------------------------------------------------------------------

PRIORITY = {"secret": 0, "media": 1, "email": 2, "phone": 3, "long_number": 4, "pii": 4, "session": 5, "user": 5,
            "name": 6}
MIN_NAME = 2
MIN_ID = 4


@dataclass(frozen=True)
class Span:
    """A find: [start, end) in the original text, its kind, and the value a pseudonym is made from (the same for the same
    thing however it was written: a phone number's national digits, an address in lower case, a name as listed)."""
    start: int
    end: int
    kind: str
    value: str


# ---- the normalized view ------------------------------------------------------------------------------------------

# Every character a reader does not see (Unicode's default-ignorable code points and the format characters, Cf) and the
# keycap, which a person puts around a digit: dropped before anything is read, so that `0912<CGJ>345` is one number. By
# explicit ranges, as the reviewers' sweep found them (a combining grapheme joiner, the variation selectors, the hangul
# fillers and the Mongolian selectors were missing from a shorter list).
_IGNORABLE_RANGES = (
    (0x00AD, 0x00AD), (0x034F, 0x034F), (0x0600, 0x0605), (0x061C, 0x061C), (0x06DD, 0x06DD), (0x070F, 0x070F),
    (0x0890, 0x0891), (0x08E2, 0x08E2), (0x115F, 0x1160), (0x17B4, 0x17B5), (0x180B, 0x180F), (0x200B, 0x200F),
    (0x202A, 0x202E), (0x2060, 0x206F), (0x20E3, 0x20E3), (0x3164, 0x3164), (0xFE00, 0xFE0F), (0xFEFF, 0xFEFF),
    (0xFFA0, 0xFFA0), (0xFFF0, 0xFFFB), (0x110BD, 0x110BD), (0x110CD, 0x110CD), (0x13430, 0x1343F), (0x1BCA0, 0x1BCA3),
    (0x1D173, 0x1D17A), (0xE0000, 0xE0FFF))
_CF = re.compile("[" + "".join(f"{chr(a)}-{chr(b)}" if a != b else chr(a) for a, b in _IGNORABLE_RANGES) + "]")
_TRANSLATE = {ord(c): "-" for c in "‐‑‒–—―−﹘﹣－"}
_TRANSLATE |= {ord(c): "." for c in "·•∙⋅․・‧。｡"}
_TRANSLATE |= {ord(c): " " for c in "              "
                                    " 　"}
_PLAINS = re.compile("[" + "".join(map(chr, _TRANSLATE)) + "]")
_ESCAPES = re.compile(
    r"(?P<pct>(?:%[0-9A-Fa-f]{2})+)"
    r"|(?P<ent>&(?:#[0-9]{1,7}|#[xX][0-9A-Fa-f]{1,6}|[A-Za-z][A-Za-z0-9]{1,31});)"
    r"|(?P<uni>(?:\\{1,16}u[0-9A-Fa-f]{4})+)"
    r"|(?P<hex>(?:\\{1,16}x[0-9A-Fa-f]{2})+)"
    r"|(?P<at>[ \t]{0,16}[\[({<][ \t]{0,16}(?:at|@)[ \t]{0,16}[\])}>][ \t]{0,16})"
    r"|(?P<dot>[ \t]{0,16}[\[({<][ \t]{0,16}dot[ \t]{0,16}[\])}>][ \t]{0,16})", re.IGNORECASE)
MAX_ROUNDS = 6                                   # percent-encoding inside percent-encoding, and so on


@dataclass
class View:
    """A text as the detectors read it. `starts` / `ends` give, for each character of `text`, the range of the original it
    came from; both None where the view is the original."""
    text: str
    starts: list[int] | None = None
    ends: list[int] | None = None

    def span(self, a: int, b: int) -> tuple[int, int]:
        if self.starts is None or self.ends is None:
            return a, b
        return self.starts[a], self.ends[b - 1]


def _decode(found: re.Match) -> str | None:
    kind, text = found.lastgroup, found.group()
    if kind == "pct":
        raw = bytes.fromhex(text.replace("%", ""))
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return "".join(chr(b) if b < 0x80 else f"%{b:02X}" for b in raw)
    if kind == "ent":
        decoded = html.unescape(text)
        return decoded if decoded != text else None
    if kind == "hex":                                  # `\x40`: a Python repr's escape, once or written again in a string
        return bytes.fromhex(re.sub(r"\\+x", "", text)).decode("latin-1")
    if kind == "uni":                                  # `\\u0040` is `\u0040` written once more inside a JSON string
        try:
            return json.loads('"' + re.sub(r"\\+u", r"\\u", text) + '"')
        except ValueError:
            return None
    return "@" if kind == "at" else "."


def _round(text: str, starts: list[int], ends: list[int]) -> tuple[str, list[int], list[int], bool]:
    """One pass of the decoders and the character normalization over `text`, each character carrying the original range it
    came from."""
    out: list[str] = []
    new_starts: list[int] = []
    new_ends: list[int] = []
    changed = False

    def plain(a: int, b: int) -> None:
        nonlocal changed
        piece = text[a:b]
        if piece.isascii():
            out.append(piece)
            new_starts.extend(starts[a:b])
            new_ends.extend(ends[a:b])
            return
        for i in range(a, b):
            ch = text[i]
            if _CF.match(ch) or unicodedata.category(ch) in ("Mn", "Me"):
                changed = True                          # nothing a reader sees: an accent on a letter is not part of it
                continue
            mapped = _TRANSLATE.get(ord(ch))
            if mapped is None:
                mapped = unicodedata.normalize("NFKC", ch)
            if mapped != ch:
                changed = True
            out.append(mapped)
            new_starts.extend([starts[i]] * len(mapped))
            new_ends.extend([ends[i]] * len(mapped))

    last = 0
    for found in _ESCAPES.finditer(text):
        plain(last, found.start())
        decoded = _decode(found)
        if decoded is None:
            plain(found.start(), found.end())
        else:
            changed = True
            out.append(decoded)
            new_starts.extend([starts[found.start()]] * len(decoded))
            new_ends.extend([ends[found.end() - 1]] * len(decoded))
        last = found.end()
    plain(last, len(text))
    return "".join(out), new_starts, new_ends, changed


def make_view(text: str) -> View:
    """`text` as the detectors read it. Text that needs none of it (plain ASCII, or already NFKC with nothing escaped) is its
    own view."""
    if text.isascii():
        if not _ESCAPES.search(text):
            return View(text)
    elif (unicodedata.is_normalized("NFKC", text) and not _CF.search(text) and not _PLAINS.search(text)
          and not _ESCAPES.search(text)
          and not any(unicodedata.category(ch) in ("Mn", "Me") for ch in text if not ch.isascii())):
        return View(text)
    current, starts = text, list(range(len(text)))
    ends = [i + 1 for i in starts]
    for _ in range(MAX_ROUNDS):
        current, starts, ends, changed = _round(current, starts, ends)
        if not changed:
            break
    return View(current, starts, ends)


# ---- e-mail addresses ---------------------------------------------------------------------------------------------

# An address may start right after a dot, a hyphen or a plus that ended the address before it (`a@b.cc.d@e.ff`): the engine's
# own pattern does not read the second one, and here a miss costs more than an over-mask.
# An underscore may follow the address (`_jane@evil.example_`, markdown emphasis): it is not a letter of the domain.
# Bounded like every pattern here (a local part is at most 64 characters, a label 63, a name 15 labels): a pattern with an
# unbounded run in it takes time that grows with the square of a hostile string, and any user can write one.
EMAIL = re.compile(r"(?<!\w)[\w.%+'!#$&*-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63}){0,15}\.[^\W\d_]{2,63}(?![^\W_])")


EMAIL_WORDS = re.compile(r"(?<![\w.])(?P<l>[A-Za-z0-9][A-Za-z0-9._%+\-]{0,62}[A-Za-z0-9]) (?:at|AT|At) "
                         r"(?P<d>[A-Za-z0-9\-]{1,63}(?: (?:dot|DOT|Dot) [A-Za-z0-9\-]{1,63}){1,4})(?![\w])")


def _emails(text: str) -> Iterator[Span]:
    for found in EMAIL.finditer(text):
        yield Span(found.start(), found.end(), "email", found.group().casefold())
    if " at " in text.lower():                          # jane.roe at example dot com: a local part with a mark in it
        for found in EMAIL_WORDS.finditer(text):
            if any(ch in found.group("l") for ch in "._-+%") or any(ch.isdigit() for ch in found.group("l")):
                yield Span(found.start(), found.end(), "email", found.group().casefold())


# ---- phone numbers, and ID, tax, account and card numbers ----------------------------------------------------------

_GROUP = re.compile(r"\d+")
_CONNECTOR = re.compile(r"[^A-Za-z0-9\n]{1,3}")                 # what may stand between two groups of one number: any mark
# Where one number ends and the next begins: a list item or a sentence ends (`678, 091`, `678. 091`), or a plus starts
# a number (`678 +84`, `678 (+84`). The groups on either side are not one number, whatever marks lie between them.
_ENDS = re.compile(r"[,;.!?]\s|.\+")
_VN = re.compile(r"(?:0084|84|0)0?(?P<n>[2-9][0-9]{8,9})")
_FRACTION = re.compile(r"[0-9]\.")
# What is an id and not a number: a UUID, and a run of 16 or more hexadecimal digits with a letter in it (a span id, a
# trace id, a hash). The digits in them are groups of digits joined by their own hyphens, or by nothing: 2 % of random
# UUIDv4 held a chain that read as a number, and the id was rewritten.
_SKIP = re.compile(r"(?<![0-9A-Za-z])(?:[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
                   r"|(?=[0-9]*[a-fA-F])[0-9a-fA-F]{16,})(?![0-9A-Za-z])")
MAX_DIGITS = 24                                                  # longer than any number worth reading as one
MIN_DIGITS = 8                                                   # shorter than any number `_read` reads (+84 912 345 6)


def _ascii(piece: str) -> str:
    """Digits of any script as ASCII digits."""
    return piece if piece.isascii() else "".join(str(unicodedata.decimal(ch, 0)) for ch in piece)


def _vn(digits: str) -> str | None:
    """The national form of a Vietnamese number written as `digits` (0912345678, 84912345678, 0084…), or None."""
    found = _VN.fullmatch(digits)
    return "0" + found.group("n") if found else None


def _chains(text: str, skips: list[tuple[int, int]]) -> Iterator[list[tuple[int, int]]]:
    """Groups of digits joined by one to three separator characters, in order. A group inside an id (`skips`: a UUID, a long
    hexadecimal run) is no group: it ends the chain before it and starts none."""
    chain: list[tuple[int, int]] = []
    starts = [a for a, _ in skips]
    for found in _GROUP.finditer(text):
        group = found.span()
        at = bisect.bisect_right(starts, group[0]) - 1
        if at >= 0 and group[1] <= skips[at][1]:
            if chain:
                yield chain
            chain = []
            continue
        if chain and _CONNECTOR.fullmatch(text, chain[-1][1], group[0]) and not _ENDS.search(text, chain[-1][1], group[0]):
            chain.append(group)
        else:
            if chain:
                yield chain
            chain = [group]
    if chain:
        yield chain


def _numbers(text: str) -> Iterator[Span]:
    """Phone numbers and long numbers: from each group of a chain, the longest run of whole groups that reads as one."""
    skips = [found.span() for found in _SKIP.finditer(text)]
    for chain in _chains(text, skips):
        i = 0
        while i < len(chain):
            best: tuple[int, str, str] | None = None
            digits = ""
            several = _may_join(text, chain[i])
            for j in range(i, len(chain)):
                if j > i and not several:                            # no run of groups from here reads as one number
                    break
                digits += _ascii(text[chain[j][0]:chain[j][1]])
                if len(digits) > MAX_DIGITS:
                    break
                if len(digits) < MIN_DIGITS:                         # nothing is read from fewer: not worth the look
                    continue
                read = _read(text, chain, i, j, digits)
                if read is not None:
                    best = (j, *read)
            if best is None:
                i += 1
                continue
            j, kind, value = best
            start, end = chain[i][0], chain[j][1]
            if kind == "phone":
                start, end = _wrapped(text, start, end)
            yield Span(start, end, kind, value)
            i = j + 1


def _may_join(text: str, group: tuple[int, int]) -> bool:
    """Whether a run of groups that starts at `group` can read as one number: it starts a Vietnamese number (0, 84), a
    number written with a plus, or a group of three digits or more (a card, a tax code). Where it cannot, only the group
    alone is read, so that a hostile run of one-digit groups costs a step each, not twenty."""
    first, last = group
    if text[first - 1:first] == "+" or text[first - 2:first] == "(+" or last - first >= 3:
        return True
    ch = text[first]
    return (ch if ch.isascii() else _ascii(ch)) in "08"


def _read(text: str, chain: list[tuple[int, int]], i: int, j: int, digits: str) -> tuple[str, str] | None:
    """What the groups i..j of a chain are, as (kind, canonical value), or None."""
    first = chain[i][0]
    if i == j:                                               # one group: a run of digits
        if len(digits) < 9:
            return None
        if first >= 2 and _FRACTION.fullmatch(text, first - 2, first):
            return None                                      # the decimals of a fraction are not an ID
        national = _vn(digits)
        return ("phone", national) if national else ("long_number", digits)
    national = _vn(digits)
    if national and len(digits) >= 10:
        return "phone", national
    if (text[first - 1:first] == "+" or text[first - 2:first] == "(+") and 8 <= len(digits) <= MAX_DIGITS:
        return "phone", digits
    sizes = [b - a for a, b in chain[i:j + 1]]                # (every gap is a connector: _chains made it so)
    if sizes[0] <= 3 and sizes[1:] and all(size == 3 for size in sizes[1:]):
        gaps = {text[chain[k][1]:chain[k + 1][0]] for k in range(i, j)}
        if len(gaps) == 1 and gaps <= {".", ",", " "} and text[first] != "0":
            return None                                       # a sum: 150.000.000.000, 150,000,000,000, 150 000 000 000
    if sizes[0] == 10 and sizes[1:] == [3] and text[chain[i][1]:chain[j][0]] == "-":
        return "long_number", digits                          # 0123456789-001: a tax code and its branch
    if all(3 <= size <= 6 for size in sizes) and 12 <= len(digits) <= 19 and (len(sizes) >= 3 or len(digits) >= 12):
        return "long_number", digits
    return None


def _wrapped(text: str, start: int, end: int) -> tuple[int, int]:
    """A phone number's span with the + and the parenthesis it is written with: (+84) 912…, +84 (0) 912…, (024) 3825…"""
    while start > 0 and text[start - 1] in "+(" and end - start < 40:
        start -= 1
    inside = text[start:end]
    if inside.count("(") > inside.count(")") and text[end:end + 1] == ")":
        end += 1
    return start, end


# ---- credentials --------------------------------------------------------------------------------------------------

VALUE_BOUND = 512                                # characters a pattern reads of a value (`_whole` reads the rest of a
LONG_VALUE = 16_384                              # secret's: at most this many)
VENDOR = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"sk-(?:proj-|ant-|or-)?[A-Za-z0-9_\-]{16,}|(?:sk|rk|pk)_(?:live|test)_[A-Za-z0-9]{16,}"
    r"|nvapi-[A-Za-z0-9_\-]{16,}|(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
    r"|glpat-[A-Za-z0-9_\-]{16,}|hf_[A-Za-z0-9]{20,}|xox[abprs]-[A-Za-z0-9\-]{10,}|xapp-[A-Za-z0-9\-]{10,}"
    r"|(?:AKIA|ASIA|AGPA|AIDA|AROA|ANPA|ANVA)[A-Z0-9]{16}|AIza[0-9A-Za-z_\-]{30,}|ya29\.[0-9A-Za-z_\-]{20,}"
    r"|eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}(?:\.[A-Za-z0-9_\-]{8,})?|SG\.[A-Za-z0-9_\-]{16,}\.[A-Za-z0-9_\-]{16,}"
    r"|npm_[A-Za-z0-9]{30,}|pypi-[A-Za-z0-9_\-]{30,})")
BEARER = re.compile(r"(?i)(?<![A-Za-z0-9])bearer\s+[A-Za-z0-9._~+/&=%\-]{16,}")      # a token and the query glued to it
AMZ = re.compile(r"(?i)(?<![A-Za-z0-9-])X-Amz-(?:Signature|Credential|Security-Token)=(?P<v>[^&\s\"'#<>]{8,})")
BASIC = re.compile(r"(?i:(?<![A-Za-z0-9])basic)\s+(?=[A-Za-z0-9+/][a-z+/]*[A-Z0-9])"
                   r"(?:(?:[A-Za-z0-9+/]{4})+(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)|(?:[A-Za-z0-9+/]{4}){3,})"
                   r"(?![A-Za-z0-9+/])[A-Za-z0-9._~+/&=%\-]*")
HEADER = re.compile(
    r"(?i)(?<![A-Za-z0-9-])(?:proxy-authorization|authorization|x-api-key|api-key|x-auth-token|x-access-token"
    r"|x-amz-security-token|x-csrf-token|x-xsrf-token|set-cookie|cookie)[\"']?[ \t]{0,8}:[ \t]{0,8}"
    rf"(?P<v>[^\r\n\"']{{6,{VALUE_BOUND}}})")
USERINFO = re.compile(r"(?i)(?<![A-Za-z0-9+.\-])[a-z][a-z0-9+.\-]{1,15}://"
                      r"(?P<v>[^/\s?#]{0,200}:[^/\s?#]{0,200})@(?=[^@/\s?#])")
PEM = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----[\s\S]*?"
                 r"(?:-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----|\Z)")
# Every key is tried where a word starts, and a match consumes nothing (a lookahead), so a pair inside the quoted value of
# another key (`"env": "export PASSWORD=x"`), or a key right after a bare value (`stack:demo:secret-one`), is found too.
ASSIGN = re.compile(
    r"(?<![A-Za-z0-9_])(?=(?P<k>[A-Za-z_][A-Za-z0-9_.\-]{0,62})(?:\\{0,4}[\"'])?[ \t]{0,8}[:=][ \t]{0,8}"
    rf"(?:\\{{0,4}}[\"“”](?P<dq>[^\"“”'\r\n]{{0,{VALUE_BOUND}}})[\"“”']?"
    rf"|'(?P<sq>[^'\"\r\n]{{0,{VALUE_BOUND}}})[\"']?"
    rf"|(?P<bare>[^\s\"',;&|?<>(){{}}\[\]]{{1,{VALUE_BOUND}}})))")
STEM = _STEM                                     # the words a label can hold: the prefilter of every label rule
NUMERIC = frozenset({"time", "timestamp", "ts", "epoch", "created", "updated", "modified", "expires", "expiry", "at", "ms",
                     "ns", "us", "millis", "micros", "nanos", "duration", "latency", "elapsed", "size", "bytes", "length",
                     "count", "total", "cost", "price", "amount", "balance", "sum", "seed", "offset", "limit"})


def numeric_key(key: str | None) -> bool:
    """Whether a key names a number that is a measure, not an identifier (a time, a size, a count, a cost): a long integer
    beside it is a quantity, not an ID."""
    return bool(key) and any(word in NUMERIC for word in key_words(key or ""))


@lru_cache(maxsize=16)
def _stop_at(stops: str) -> re.Pattern[str]:
    return re.compile("[" + re.escape(stops) + "]")


def _whole(text: str, start: int, stops: str) -> str:
    """The value that starts at `start`, to the first of `stops`: for a value that a bounded pattern cut (a secret longer
    than VALUE_BOUND, which a pattern read only for the keys that say credential), at most LONG_VALUE characters."""
    limit = min(len(text), start + LONG_VALUE)
    found = _stop_at(stops).search(text, start, limit)
    return text[start:found.start() if found else limit]


def _secrets(text: str) -> Iterator[Span]:
    for found in VENDOR.finditer(text):
        yield Span(found.start(), found.end(), "secret", found.group())
    for pattern in (BEARER, BASIC):
        for found in pattern.finditer(text):
            yield Span(found.start(), found.end(), "secret", found.group())
    for found in PEM.finditer(text):
        yield Span(found.start(), found.end(), "secret", found.group())
    for found in AMZ.finditer(text):
        yield Span(found.start("v"), found.end("v"), "secret", found.group("v"))
    inside = 0                                          # a value read to its end holds the matches that start in it
    for found in HEADER.finditer(text):
        if found.start() < inside:
            continue
        value = found.group("v").rstrip()
        if len(value) >= VALUE_BOUND:
            value = _whole(text, found.start("v"), "\r\n\"'")
        if looks_secret(value, "strong"):
            inside = found.start("v") + len(value)
            yield Span(found.start("v"), inside, "secret", value)
    inside = 0
    if STEM.search(text):
        for found in ASSIGN.finditer(text):
            if found.start() < inside:
                continue
            strength = sensitive_key(found.group("k"))
            if strength is None:
                continue
            for group in ("dq", "sq", "bare"):
                value = found.group(group)
                if value is not None and len(value) >= VALUE_BOUND:      # a value as long as the bound: read to its end
                    value = _whole(text, found.start(group), "\r\n\"“”'" if group != "bare" else " \t\r\n\"',;&|?<>(){}[]")
                if value is not None:
                    value = value.rstrip("\\")                  # the backslash of an escaped closing quote is not the value
                if value and looks_secret(value, strength):
                    inside = max(inside, found.start(group) + len(value))
                    yield Span(found.start(group), found.start(group) + len(value), "secret", value)


def _personal(text: str) -> Iterator[Span]:
    """Plates, passports, addresses of the network, coordinates, dates of birth, addresses and numbers said in words."""
    for start, end in personal.scan(text):
        yield Span(start, end, "pii", text[start:end])


_B64 = re.compile(r"(?<![A-Za-z0-9+/_\-=])[A-Za-z0-9+/_\-]{24,4096}={0,2}(?![A-Za-z0-9+/_\-=])")
MAX_NESTED = 2                                     # base64 inside base64


def _unbase64(token: str) -> str | None:
    """The text a base64 or base64url token decodes to, or None where it is not base64 of text (binary, or too short)."""
    body = token.rstrip("=")
    if len(body) % 4 == 1:
        return None
    padded = body + "=" * (-len(body) % 4)
    try:
        raw = (base64.urlsafe_b64decode(padded) if ("-" in body or "_" in body) else base64.b64decode(padded, validate=True))
        decoded = raw.decode("utf-8")
    except (binascii.Error, ValueError):
        return None
    shown = sum(ch.isprintable() or ch in "\n\r\t" for ch in decoded)
    words = sum(ch.isalnum() or ch.isspace() for ch in decoded)
    return decoded if len(decoded) >= 8 and shown >= 0.9 * len(decoded) and words >= 0.6 * len(decoded) else None


def _encoded(text: str, media: list[Span], depth: int = 0) -> Iterator[Span]:
    """A base64 string that decodes to text that holds anything this layer finds (an address, a number, a credential, a
    plate): the whole string. One that decodes to nothing personal, or to bytes, is left; a payload of 200 characters or
    more is the media rule's, and so is each line of a payload wrapped in lines."""
    if depth >= MAX_NESTED:
        return
    for found in _B64.finditer(text):
        token = found.group()
        if len(token) >= MIN_MEDIA or any(m.start <= found.start() and found.end() <= m.end for m in media):
            continue
        decoded = _unbase64(token)
        if decoded is None:
            continue
        inner = [*_secrets(decoded), *_labels(decoded, []), *_emails(decoded), *_numbers(decoded),
                 *_encoded(decoded, [], depth + 1)]
        if inner:
            yield Span(found.start(), found.end(), "secret", token)


def _labels(text: str, media: list[Span]) -> Iterator[Span]:
    """Credentials by the label beside them, and vendors' tokens (credentials.py), and a long random token with no label,
    which is left to the media rule where that finds it a payload (base64 of a picture is as random as a key)."""
    for start, end in credentials.scan(text):
        yield Span(start, end, "secret", text[start:end])
    for start, end in credentials.random_tokens(text):
        if not any(m.start <= start and end <= m.end for m in media):
            yield Span(start, end, "secret", text[start:end])


def _userinfo(text: str) -> list[Span]:
    """The user:password of each URL. Found apart from the other credentials, because the password and the host after it
    read as an address (`pass@host.example`), which must not take the host with it."""
    return [Span(found.start("v"), found.end("v"), "secret", found.group("v")) for found in USERINFO.finditer(text)]


# ---- media --------------------------------------------------------------------------------------------------------

DATA_URI = re.compile(r"data:[A-Za-z0-9.+\-/]*(?:;[A-Za-z0-9.+\-=_]+)*;base64,[A-Za-z0-9+/=_\-]+")
BLOB = re.compile(r"(?<![A-Za-z0-9+/=_\-])[A-Za-z0-9+/_\-=]{200,}(?![A-Za-z0-9+/=_\-])")   # chunks each padded: `=` inside
B64_LINE = re.compile(r"[A-Za-z0-9+/]{40,100}={0,2}")
B64_TAIL = re.compile(r"[A-Za-z0-9+/]{1,100}={0,2}")
MIN_LINES = 3                                                    # lines in a row that make a wrapped payload
MIN_MEDIA = 200                                                  # characters of base64 that no word of text is


def media_placeholder(payload: str) -> str:
    """What stands for a payload: its sha256 (first 16 hex digits) and its length in characters, so that two traces that
    carry one picture can be seen to, and nothing of the picture travels."""
    digest = hashlib.sha256(payload.encode("utf-8", "surrogatepass")).hexdigest()
    return f"[media sha256:{digest[:16]} {len(payload)} chars]"


def _wrapped_lines(text: str) -> Iterator[Span]:
    """Base64 wrapped in lines, as MIME and PEM write it: three lines or more in a row of 40 to 100 characters of it in mixed
    case (a list of hashes is lower case only), and the shorter line that ends the block."""
    start = end = -1
    lines = 0
    position = 0
    for line in text.split("\n"):
        body = line.rstrip("\r \t")
        solid = (len(body) >= 40 and B64_LINE.fullmatch(body) is not None and any(c.islower() for c in body)
                 and any(c.isupper() for c in body) and _entropy(body) >= 4.3)
        if solid:
            if lines == 0:
                start = position
            lines, end = lines + 1, position + len(body)
        else:
            if lines >= MIN_LINES:
                if B64_TAIL.fullmatch(body) and len(body) >= 4:
                    end = position + len(body)
                yield Span(start, end, "media", text[start:end])
            lines = 0
        position += len(line) + 1
    if lines >= MIN_LINES:
        yield Span(start, end, "media", text[start:end])


def _media(text: str) -> Iterator[Span]:
    for found in DATA_URI.finditer(text):
        yield Span(found.start(), found.end(), "media", found.group())
    for found in BLOB.finditer(text):
        if _entropy(found.group()) >= 3.0:                   # a payload is not a run of one letter (padding is not media)
            yield Span(found.start(), found.end(), "media", found.group())
    if "\n" in text:
        yield from _wrapped_lines(text)


# ---- what a person listed -----------------------------------------------------------------------------------------

_WORD = re.compile(r"[^\W_]+")
_GENERIC_IDS = frozenset({"anonymous", "default", "unknown", "none", "null", "guest", "admin", "system", "user", "users",
                          "test", "tester", "demo", "example", "session", "sessions", "true", "false", "undefined"})
_ID_RUN = re.compile(r"[\w.:\-]+")
_ID_TOKEN = re.compile(r"[\w.:\-]+")
_ID_SEPARATOR = "_.:-"
_MAX_RUN = 300


def fold(text: str) -> tuple[str, list[int] | None]:
    """`text` without accents (đ as d) and in lower case, with, for each of its characters, the index in `text` of the
    character it came from (None where they are the same)."""
    if text.isascii():
        return text.lower(), None
    out: list[str] = []
    index: list[int] = []
    for i, ch in enumerate(text):
        for part in unicodedata.normalize("NFKD", ch):
            if unicodedata.category(part) == "Mn":
                continue
            for low in ("d" if part in "đĐ" else part).casefold():
                out.append(low)
                index.append(i)
    return "".join(out), index


@dataclass(frozen=True)
class _Name:
    canonical: str                                 # the words, folded, one space apart
    joined: str                                    # the words, folded, with nothing between
    gap: re.Pattern[str]                           # what may stand between two words of it


class NameMatcher:
    """Names as whole-word phrases over folded text, any case, with or without accents: a text word may be the whole name
    (nguyenvanbinh) or its first words joined, and the words may be apart by spaces, `_`, `.`, `-` and any punctuation
    the name itself has."""

    def __init__(self, names: Sequence[str]) -> None:
        self._by_start: dict[str, list[_Name]] = {}
        for raw in names:
            name = " ".join(str(raw).split())
            if len(name) < MIN_NAME:
                raise ValueError(f"a name to hide needs at least {MIN_NAME} characters (a shorter one would mask every "
                                 "word it spells)")
            folded, _ = fold(unicodedata.normalize("NFC", name))
            words = _WORD.findall(folded)
            if not words:
                raise ValueError(f"a name to hide needs a letter or a digit in it: {len(name)} characters, none of them one")
            extra = "".join(sorted({ch for ch in folded if not ch.isalnum() and not ch.isspace()} - set("_.-")))
            entry = _Name(" ".join(words), "".join(words), re.compile(r"[\s_.\-'’" + re.escape(extra) + "]*"))
            joined = ""
            for position, word in enumerate(words):
                joined += word
                if position == 0 or len(words) > 1:
                    self._by_start.setdefault(joined, []).append(entry)

    def __bool__(self) -> bool:
        return bool(self._by_start)

    def find(self, folded: str) -> list[tuple[int, int, str]]:
        """(start, end, canonical name) of each name in folded text."""
        words = [found.span() for found in _WORD.finditer(folded)]
        out: list[tuple[int, int, str]] = []
        i = 0
        while i < len(words):
            first = folded[words[i][0]:words[i][1]]
            best: tuple[int, _Name] | None = None
            for entry in self._by_start.get(first, ()):
                acc, j = first, i
                while acc != entry.joined and j + 1 < len(words):
                    if not entry.gap.fullmatch(folded[words[j][1]:words[j + 1][0]]):
                        break
                    j += 1
                    acc += folded[words[j][0]:words[j][1]]
                    if not entry.joined.startswith(acc):
                        break
                if acc == entry.joined and (best is None or j > best[0]):
                    best = (j, entry)
            if best is None:
                i += 1
                continue
            out.append((words[i][0], words[best[0]][1], best[1].canonical))
            i = best[0] + 1
        return out


class Listed:
    """What a person named, and what a trace carries, that must not travel: names to hide, and ids (a session id, a user id)
    wherever they recur."""

    def __init__(self, names: Sequence[str] = ()) -> None:
        self._names = NameMatcher(names)
        self._ids: dict[str, tuple[str, str]] = {}               # casefolded id -> (kind, the id as it was given)
        self._odd: list[tuple[re.Pattern[str], str, str]] = []   # ids with characters a token does not hold

    def __bool__(self) -> bool:
        return bool(self._names) or bool(self._ids) or bool(self._odd)

    def add_id(self, kind: str, value: str) -> bool:
        """Adds an id to look for in text. False where it isn't new, is shorter than four characters, or is a word no trace
        means as an id (anonymous, default, guest…): its field is masked all the same, but not every use of the word."""
        text = value.strip() if isinstance(value, str) else ""
        key = text.casefold()
        if len(text) < MIN_ID or key in _GENERIC_IDS or key in self._ids or any(o[2] == text for o in self._odd):
            return False
        if _ID_TOKEN.fullmatch(text):
            self._ids[key] = (kind, text)
        else:
            self._odd.append((re.compile(r"(?<!\w)" + re.escape(text) + r"(?!\w)", re.IGNORECASE), kind, text))
        return True

    def spans(self, view: View) -> list[Span]:
        """The names and the ids in a view, as spans of the view."""
        out: list[Span] = []
        text = view.text
        if self._names:
            folded, index = fold(text)
            for a, b, canonical in self._names.find(folded):
                start = a if index is None else index[a]
                end = b if index is None else index[b - 1] + 1
                while end < len(text) and unicodedata.category(text[end]) == "Mn":
                    end += 1
                for opening, closing in ("()", "[]", "{}"):          # O'Brien (QA): the bracket the name opened
                    if text.count(opening, start, end) > text.count(closing, start, end) and text[end:end + 1] == closing:
                        end += 1
                out.append(Span(start, end, "name", canonical))
        if self._ids:
            out.extend(self._id_spans(text))
        for pattern, kind, canonical in self._odd:
            out.extend(Span(found.start(), found.end(), kind, canonical) for found in pattern.finditer(text))
        return out

    def _id_spans(self, text: str) -> Iterator[Span]:
        for run in _ID_RUN.finditer(text):
            token = run.group()
            if len(token) < MIN_ID or len(token) > _MAX_RUN:
                continue
            segments = [found.span() for found in re.finditer(r"[^" + re.escape(_ID_SEPARATOR) + r"]+", token)]
            if len(segments) > 16:
                segments = [(0, len(token))]
            for a in range(len(segments)):
                for b in range(a, len(segments)):
                    start, end = segments[a][0], segments[b][1]
                    hit = self._ids.get(token[start:end].casefold())
                    if hit is not None:
                        yield Span(run.start() + start, run.start() + end, hit[0], hit[1])


# ---- finding everything -------------------------------------------------------------------------------------------

def _merge(spans: list[Span]) -> list[Span]:
    """Overlapping finds are one: the union, as the kind that outranks (a secret over an address over a number over an id
    over a name)."""
    spans.sort(key=lambda s: (s.start, -s.end))
    out: list[Span] = []
    for span in spans:
        if out and span.start < out[-1].end:
            last = out[-1]
            winner = last if PRIORITY[last.kind] <= PRIORITY[span.kind] else span
            out[-1] = Span(last.start, max(last.end, span.end), winner.kind, winner.value)
        else:
            out.append(span)
    return out


def detect(text: str, listed: Listed | None = None) -> list[Span]:
    """Everything in `text` that must not travel, as non-overlapping spans of the text as written, in order."""
    if not text:
        return []
    view = make_view(text)
    mapped = [_mapped(view, span) for span in _shapes(view.text)]
    if view.starts is not None:                         # also as written: a decoder must not hide what the text shows
        mapped.extend(_shapes(text))
    if listed is not None and listed:
        mapped.extend(_mapped(view, span) for span in listed.spans(view))
    return _merge(mapped)


def _mapped(view: View, span: Span) -> Span:
    start, end = view.span(span.start, span.end)
    return Span(start, end, span.kind, span.value)


def _shapes(text: str) -> list[Span]:
    """Everything with a shape in `text` (addresses, numbers, credentials, media), as spans of it."""
    userinfo = _userinfo(text)
    emails = [e for e in _emails(text) if not any(u.start <= e.start < u.end for u in userinfo)]
    media = list(_media(text))
    found = [*_secrets(text), *_labels(text, media), *userinfo, *media, *emails, *_numbers(text), *_personal(text),
             *_encoded(text, media)]
    if "[media " not in text:
        return found
    own = [placeholder.span() for placeholder in MEDIA_PLACEHOLDER.finditer(text)]          # in order, and apart
    starts = [a for a, _ in own]
    kept = []
    for span in found:
        at = bisect.bisect_right(starts, span.start) - 1                    # the last placeholder that starts at or before
        if at < 0 or span.end > own[at][1]:
            kept.append(span)
    return kept


# ---- a private key split across strings ---------------------------------------------------------------------------

_BEGIN = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----")
_END = re.compile(r"-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----")


def _ordered(value: object) -> Iterator[tuple[tuple[int, ...], str, str]]:
    """The keys and strings of a value in the order its JSON dump writes them: (path of indices, "key" or "value", text)."""
    stack: list[tuple[tuple[int, ...], object, str]] = [((), value, "value")]
    while stack:
        at, item, kind = stack.pop()
        if isinstance(item, str):
            yield at, kind, item
        elif isinstance(item, dict):
            keys, values = list(item.keys()), list(item.values())
            for i in reversed(range(len(keys))):
                stack.append(((*at, i), values[i], "value"))
                stack.append(((*at, i), keys[i], "key"))
        elif isinstance(item, list):
            for i in reversed(range(len(item))):
                stack.append(((*at, i), item[i], "value"))


def split_pem_places(value: object) -> set[tuple[tuple[int, ...], str]]:
    """The places (path of indices, "key" or "value") of the strings and keys a private key's block touches where it is split
    across the strings of a value: its BEGIN line in one string, its END line in another, and every key and string between.
    A block inside one string is that string's own (the PEM pattern finds it); a BEGIN with no END after it touches
    nothing here."""
    places: set[tuple[tuple[int, ...], str]] = set()
    pending: list[tuple[tuple[int, ...], str]] = []
    inside = False
    for at, kind, text in _ordered(value):
        if not inside:
            begin = _BEGIN.search(text)
            if begin is None or _END.search(text, begin.end()):
                continue
            inside, pending = True, [(at, kind)]
        else:
            pending.append((at, kind))
            if _END.search(text):
                places.update(pending)
                inside, pending = False, []
    return places
