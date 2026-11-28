"""The gate: a second, independent look at the finished text of a bundle, before anything is written.

`compass-input` masks with the egress layer (egress.py), which is built for recall: it over-masks, and its mistakes are
meant to be false alarms. A bundle goes to a model endpoint the engine doesn't control, so something must also be able to
say "no" when the masker missed. Both reviewers broke a gate that was the masker's own detectors run again: what one missed,
the other missed, and the gate said fine. This module therefore imports nothing from the masker, the egress layer or
privacy.py (a test holds it to that): its readers are its own, built the other way round. The egress layer finds shapes with
patterns over a normalized view; the gate tokenizes (groups of digits, runs of token characters, words) and asks questions
of the tokens. Where the two disagree, the bundle is refused (exit 2), and the refusal names the kind and the field, never a
value.

Built for precision: it refuses what a reader would call personal data in a bundle that is about to travel, and not the
shapes a masker is right to be wary of (a hash, a date, an id, a sum of money, a version, a value no credential could be).
A gate that refused benign traces would be switched off, and then it would guard nothing.

Its spec is its own and coarser than the masker's (the round-2 review: a gate written from the same ideas as the masker
misses what the masker misses): a number is nine digits or more once the marks between its groups are stripped, whatever
the marks are, unless it is a date, a time, a sum, a version or an id; an address is an `@` between word characters and a
dotted domain; a token is a run of 32 characters or more that no one would type; a value beside a word for a secret is
refused unless it is a mask or plainly a word, a placeholder or a measure. It shares no constant with the masker side (a
test holds it to that, and to its imports).

What it reads, and how: every string and every key of a JSON value (JSON inside strings to a fixed point, 64 levels), as
written and as a reader decodes it (NFKC, no format characters, percent-encoding, HTML entities, `\\u` escapes, `[at]`,
other scripts' digits), for e-mail addresses; phone, ID, tax, card and account numbers (nine digits or more, in groups);
credentials (vendor prefixes, headers, URL passwords, query parameters, `NAME=value` lines, a value beside a key that says
token, secret, password, key, auth, cookie or session); media (a data URI, a long base64 run, base64 wrapped in lines); the
names a person listed, and the ids the raw traces carry (a userId, a sessionId, in the places a client puts them), wherever
they recur. An integer of nine digits or more is a number, unless its key names a measure. What the masker writes
(`<email>`, `secret-<letters>`, the media placeholder) is read as masked."""
from __future__ import annotations

import bisect
import html
import json
import math
import re
import unicodedata
import urllib.parse
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

MAX_LEVELS = 72                  # JSON strings inside JSON strings that are read; deeper is a refusal of its own
MAX_DEPTH = 256                  # arrays and objects inside arrays and objects
MAX_FINDINGS = 500               # a trace that holds more is refused all the same
MAX_TEXT = 3_000_000             # characters of one string the gate reads: a longer one is a finding of its own
RUN = 160                        # characters read of one token, one value, one run: what is longer is read by its head
MEMO_CHARS = 32_000_000          # characters of texts remembered (a prompt every call repeats is read once)
MIN_ID = 4                       # an id shorter than this is not looked for in text
MAX_NUMBER = 26                  # digits: a longer run is not a number anyone writes down
DECODE_ROUNDS = 8                # layers of encoding peeled off a string (percent, entity, escape): more than the masker

# The field names of a Langfuse trace: all a finding may say about where it is (a key a person chose may be personal data).
FIELDS = frozenset({
    "id", "name", "timestamp", "input", "output", "metadata", "tags", "public", "environment", "release", "version",
    "userId", "sessionId", "htmlPath", "scores", "observations", "latency", "totalCost", "externalId", "bookmarked",
    "traceId", "type", "startTime", "endTime", "completionStartTime", "level", "statusMessage", "parentObservationId",
    "model", "modelParameters", "modelId", "promptName", "promptVersion", "promptId", "usage", "usageDetails", "costDetails",
    "promptTokens", "completionTokens", "totalTokens", "timeToFirstToken", "unit", "comment", "value", "stringValue",
    "dataType", "source", "authorUserId", "observationId", "configId", "queueId", "createdAt", "updatedAt", "projectId"})

GENERIC_IDS = frozenset({"anonymous", "default", "unknown", "none", "null", "nobody", "guest", "admin", "root", "system",
                         "user", "users", "test", "tester", "demo", "example", "session", "sessions", "public", "n/a",
                         "true", "false", "undefined"})
ID_KEYS = frozenset({"sessionid", "userid", "enduserid", "langfusesessionid", "langfuseuserid", "authoruserid"})
ID_PARENTS = frozenset({"user", "enduser", "session", "langfuseuser", "langfusesession"})   # {"user": {"id": ...}}

# The coarse spec's words for a secret. A key with a word of HOLDS holds one (`db_password`, `clientSecret`); with a word of
# LIKELY it does when its value is long and mixed (`token`, `session`); with a word of CODES when the value is a short
# number (`otp`, `pin`); `key` is a secret's beside a word of KEYS_OF (`private_key`), and one beside a word of API_OF
# (`api_key`) when the value is no word. A key that also says what the value is about, not what it is (`password_hint`,
# `token_type`), holds none.
HOLDS = frozenset({"password", "passwd", "pwd", "passphrase", "passcode", "secret", "secrets", "credential", "credentials",
                   "cred", "creds"})
# A number beside one of these is a password (`"password": 123456`); one beside `secret` is a count (the manifest's).
PASSWORDS = frozenset({"password", "passwd", "pwd", "passphrase"})
SOFT = frozenset({"pass"})        # a verb and a test's outcome too: a secret's only beside a value that is no plain word
LIKELY = frozenset({"token", "tokens", "key", "keys", "apikey", "auth", "authorization", "bearer", "cookie", "cookies",
                    "session", "sessionid", "sid", "jwt", "signature", "sig", "pass", "hmac", "sas", "otp", "pin"})
ID_LIKE = frozenset({"session", "sessionid", "sid"})    # what such a key holds is an id as often as a secret: a longer bar
CODES = frozenset({"otp", "totp", "hotp", "pin", "cvv", "cvc", "passcode", "mfa"})
KEYS_OF = frozenset({"private", "secret", "signing", "encryption", "decryption", "master", "root", "symmetric", "shared",
                     "wrapping"})                                                     # beside `key`: a secret's
API_OF = frozenset({"api", "access", "service", "client", "app", "auth", "license", "licence", "ssh", "gpg", "pgp", "jwt",
                    "hmac", "webhook", "bearer", "admin"})
DESCRIBES = frozenset({"hint", "hints", "length", "policy", "rule", "rules", "label", "prompt", "field", "type", "name",
                       "status", "error", "errors", "placeholder", "strength", "reset", "required", "mask", "masked", "min",
                       "max", "count", "expires", "expiry", "changed", "updated", "enabled", "url", "uri", "description",
                       "title", "help", "message", "example", "format", "pattern", "regex"})
MEASURE = frozenset({"time", "timestamp", "ts", "epoch", "created", "updated", "modified", "expires", "expiry", "at", "ms",
                     "ns", "us", "millis", "micros", "nanos", "duration", "latency", "elapsed", "size", "bytes", "length",
                     "count", "total", "cost", "price", "amount", "balance", "sum", "seed", "offset", "limit", "tokens",
                     "maximum", "minimum", "max", "min", "threshold", "quota", "ttl"})      # the last: a schema's bounds
MEASURE_FIELDS = frozenset({"modelparameters", "usage", "usagedetails", "costdetails", "metrics"})
PAIR_NAMES = frozenset({"name", "key", "field", "variable", "env", "header"})   # {"name": "API_KEY", "value": "..."}
PAIR_VALUES = frozenset({"value", "val"})
SCHEMES = frozenset({"bearer", "basic", "token", "digest", "negotiate", "hmac", "apikey", "aws4-hmac-sha256"})
HEADERS = ("proxy-authorization", "authorization", "x-api-key", "api-key", "x-auth-token", "x-access-token", "set-cookie",
           "cookie", "x-csrf-token", "x-xsrf-token", "x-amz-security-token")
PLACEHOLDERS = frozenset({"", "none", "null", "nil", "undefined", "true", "false", "n/a", "na", "tbd", "todo", "changeme",
                          "placeholder", "redacted", "masked", "hidden", "removed", "example", "dummy", "secret", "password",
                          "token", "string", "required", "optional", "bearer"})
VENDORS = (("sk-", 16), ("sk_live_", 16), ("sk_test_", 16), ("rk_live_", 16), ("nvapi-", 16), ("ghp_", 20), ("gho_", 20),
           ("ghu_", 20), ("ghs_", 20), ("ghr_", 20), ("github_pat_", 20), ("glpat-", 16), ("hf_", 20), ("xoxa-", 10),
           ("xoxb-", 10), ("xoxp-", 10), ("xoxr-", 10), ("xoxs-", 10), ("xapp-", 10), ("AIza", 30), ("ya29.", 20),
           ("npm_", 30), ("pypi-", 30))
QUERY_KEYS = frozenset({"token", "key", "apikey", "secret", "sig", "signature", "password", "passwd", "pwd", "auth",
                        "session", "sid", "credential", "otp", "jwt", "hmac", "sas"})


@dataclass(frozen=True)
class Finding:
    """A kind of thing found, and the field of the trace it was found in. Never the thing, nor a key a person chose."""
    kind: str          # email | number | secret | media | name | id | unreadable
    where: str


def summarize(findings: Sequence[Finding]) -> str:
    """`email ×2, secret ×1 (in input, observations[1].output)`: how many strings held each kind, and the fields."""
    if not findings:
        return ""
    counts = Counter(f.kind for f in findings)
    places = sorted({f.where for f in findings})
    shown = ", ".join(places[:6]) + ("…" if len(places) > 6 else "")
    return ", ".join(f"{kind} ×{n}" for kind, n in sorted(counts.items())) + f" (in {shown})"


# ---- reading a string as a reader decodes it -----------------------------------------------------------------------------

_ESCAPE = re.compile(r"\\{1,16}u([0-9a-fA-F]{4})|\\{1,16}x([0-9a-fA-F]{2})")
_AT = re.compile(r"\s{0,16}[\[(]\s{0,16}at\s{0,16}[\])]\s{0,16}", re.IGNORECASE)
_DOT = re.compile(r"\s{0,16}[\[(]\s{0,16}dot\s{0,16}[\])]\s{0,16}", re.IGNORECASE)
_ZERO = re.compile(r"\s{0,16}\(0\)\s{0,16}")
_OWN = re.compile(r"<(?:email|phone|number|secret|name|pii)>"
                  r"|(?<![A-Za-z0-9])(?:session|user|email|phone|number|secret|name|pii|file)-[a-z]{12,54}(?![A-Za-z0-9])"
                  r"|\[media sha256:[0-9a-f]{16} [0-9]+ chars\]")


def _unescape(found: re.Match[str]) -> str:
    return chr(int(found.group(1) or found.group(2), 16))


def _plain(text: str) -> str:
    """Other scripts' digits as ASCII digits, every space as a space, every dash as a hyphen, format characters gone."""
    table: dict[int, str | None] = {}
    for ch in set(text):
        if ch.isascii():
            continue
        category = unicodedata.category(ch)
        if category == "Cf":
            table[ord(ch)] = None
        elif category == "Zs":
            table[ord(ch)] = " "
        elif category == "Nd":
            table[ord(ch)] = str(unicodedata.decimal(ch))
        elif category == "Pd" or ch == "−":
            table[ord(ch)] = "-"
    return text.translate(table) if table else text


def _clean(text: str) -> str:
    """`text` as a reader decodes it, in up to DECODE_ROUNDS rounds (a layer of encoding may hide another)."""
    for _ in range(DECODE_ROUNDS):
        before = text
        if not text.isascii():
            text = _plain(unicodedata.normalize("NFKC", text))
        if "%" in text:
            text = urllib.parse.unquote(text)
        if "&" in text and ";" in text:
            text = html.unescape(text)
        if "\\" in text:
            text = _ESCAPE.sub(_unescape, text)
        if text == before:
            break
    if "[" in text or "(" in text:
        text = _ZERO.sub(" ", _DOT.sub(".", _AT.sub("@", text))) if "(0)" in text else _DOT.sub(".", _AT.sub("@", text))
    return text


def _fold(text: str) -> str:
    """Lower case, no accents (đ as d): what a name is compared in."""
    if text.isascii():
        return text.casefold()
    parts = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in parts if unicodedata.category(ch) != "Mn").casefold().replace("đ", "d")


def _words(key: str) -> set[str]:
    """The words of a key, lower-cased: each run between separators, and the parts of camelCase (a key written ToKeN is a
    token, `keyword` is not a key)."""
    words: set[str] = set()
    for segment in re.split(r"[^A-Za-z0-9]+", unicodedata.normalize("NFKC", key)):
        if not segment:
            continue
        words.add(segment.lower())
        words.update(part.lower() for part in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+", segment))
    return words


def _masked(value: str) -> bool:
    """Whether a value is nothing a credential could be: a placeholder, or only what the masker wrote."""
    text = _OWN.sub("", value).strip().strip("\"'").strip()
    return text.lower() in PLACEHOLDERS or text.startswith(("<", "{", "${", "%(", "$")) or len(set(text)) <= 2


# ---- shapes, each read from tokens -------------------------------------------------------------------------------------

_RUN = re.compile(r"[0-9]+")
_ENDING = re.compile(r"[!?,.;]\s|\S\+|\s[|*/+=<>%^&]\s|\t")      # a list item, a sentence, a cell, an operator
_LINE_END = "\r\n\u2028\u2029\x0b\x0c\x85"
_HEX = frozenset("0123456789abcdefABCDEF")
_UUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_VN = re.compile(r"(?:0084|84|0)[2-9][0-9]{8,9}")
_AWS = re.compile(r"(?<![A-Za-z0-9])(?:AKIA|ASIA|AGPA|AIDA|AROA|ANPA|ANVA)[A-Z0-9]{16}(?![A-Za-z0-9])")


_LOCAL = frozenset("._%+-'!#$&*/")


_QUOTED = re.compile(r"[\w .!#$%&'*+/-]{1,64}")


def _domain_after(view: str, at: int, spaced: bool) -> bool:
    """Whether a dotted domain follows `at`: two labels or more, the last of letters only and two or more of them. Where the
    address is spaced (`jane . roe @ example . com`), so may its dots be."""
    pos = at + 1
    labels = 0
    last = ""
    while labels < 12:
        while spaced and pos < len(view) and view[pos] in " \t" and view[pos - 1] in " \t@.":
            pos += 1
        start = pos
        while pos < len(view) and pos - start < 63 and (view[pos].isalnum() or view[pos] == "-"):
            pos += 1
        if pos == start:
            break
        last = view[start:pos].strip("-")
        labels += 1
        probe = pos
        while spaced and probe < len(view) and view[probe] in " \t" and probe - pos < 2:
            probe += 1
        if probe < len(view) and view[probe] == ".":
            pos = probe + 1
        else:
            break
    return labels >= 2 and last.isalpha() and len(last) >= 2


def _has_email(view: str) -> bool:
    """An `@` with a word character before it and a dotted domain after it, written any way a reader can still read: tight,
    or with a space or two on each side, or dots spaced as well, a quoted local part, any character an address may hold."""
    at = view.find("@")
    while at != -1:
        before = at
        while before > 0 and at - before < 2 and view[before - 1] in " \t":
            before -= 1
        padded = before < at
        after = at + 1
        while after < len(view) and after - at <= 2 and view[after] in " \t":
            after += 1
        letter = view[before - 1] if before > 0 else ""
        quoted = letter == '"' and _QUOTED.fullmatch(view[max(0, before - 66):before - 1].rpartition('"')[2]) is not None
        if (letter.isalnum() or letter in _LOCAL or quoted) and (not padded or after > at + 1) \
                and _domain_after(view, at, spaced=padded or after > at + 1):
            return True
        at = view.find("@", at + 1)
    return False


def _inside_hex(view: str, start: int, end: int) -> bool:
    """Whether a run of digits is part of a hash or an id written in hexadecimal (a UUID, a 16 or 32 digit id): digits are
    most of what such an id is made of, and none of them is a number."""
    left, right = start, end
    while left > 0 and start - left < RUN and view[left - 1].isalnum():
        left -= 1
    while right < len(view) and right - end < RUN and view[right].isalnum():
        right += 1
    word = view[left:right]
    if len(word) >= 12 and set(word) <= _HEX and any(ch.isalpha() for ch in word):
        return True
    low, high = max(0, start - 36), min(len(view), end + 36)
    return any(m.start() <= start and end <= m.end() for m in _UUID.finditer(view, low, high))


def _is_year(digits: str) -> bool:
    return len(digits) == 4 and digits[:2] in ("19", "20")


def _joins(gap: str) -> bool:
    """Whether `gap` can stand between two groups of digits of one number: one to three characters, none a letter, a digit
    or a line end, and not the end of a list item or a sentence (`678, 091`), the start of a number (`678 +84`), a cell of a
    table (`| 62 | 100 |`) or an operator between spaces (`500 * 1024`). Tight, a pipe or a star joins (`0912|345|678`)."""
    return (0 < len(gap) <= 3 and not any(ch.isalnum() or ch in _LINE_END for ch in gap)
            and _ENDING.search(gap) is None)


def _temporal(view: str, chain: list[tuple[int, int]], k: int) -> int:
    """How many groups of `chain` from `k` are a date (2026-11-20, 20/11/2026) or a time (10:15, 10:15:30.123456); else 0."""
    sizes = [b - a for a, b in chain[k:k + 3]]
    if len(sizes) >= 2 and sizes[:2] == [8, 6] and view[chain[k][1]:chain[k + 1][0]] in ("-", "_"):
        day, clock = view[chain[k][0]:chain[k][1]], view[chain[k + 1][0]:chain[k + 1][1]]
        if (1900 <= int(day[:4]) <= 2100 and 1 <= int(day[4:6]) <= 12 and 1 <= int(day[6:]) <= 31
                and int(clock[:2]) <= 23 and int(clock[2:4]) <= 59 and int(clock[4:]) <= 60):
            return 2                                        # 20261030-091500: how a run is named after its start
    if len(sizes) >= 3:
        gaps = [view[chain[k + i][1]:chain[k + i + 1][0]] for i in range(2)]
        if gaps[0] == gaps[1] and gaps[0] in ("-", "/", ".") and (
                (sizes[0] == 4 and sizes[1] <= 2 and sizes[2] <= 2 and 1900 <= int(view[chain[k][0]:chain[k][1]]) <= 2100)
                or (sizes[0] <= 2 and sizes[1] <= 2 and sizes[2] == 4
                    and 1900 <= int(view[chain[k + 2][0]:chain[k + 2][1]]) <= 2100)):
            return 3
    if len(sizes) >= 2 and sizes[0] <= 2 and sizes[1] == 2 and view[chain[k][1]:chain[k + 1][0]] == ":":
        count = 2
        if k + 2 < len(chain) and chain[k + 2][1] - chain[k + 2][0] == 2 and view[chain[k + 1][1]:chain[k + 2][0]] == ":":
            count = 3
            if (k + 3 < len(chain) and view[chain[k + 2][1]:chain[k + 3][0]] in (".", ",")
                    and chain[k + 3][1] - chain[k + 3][0] <= 9):
                count = 4
        return count
    return 0


def _pieces(view: str, chain: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """The chain without the dates and times in it, in the pieces they leave."""
    pieces: list[list[tuple[int, int]]] = []
    current: list[tuple[int, int]] = []
    k = 0
    while k < len(chain):
        taken = _temporal(view, chain, k)
        if taken:
            if current:
                pieces.append(current)
                current = []
            k += taken
        else:
            current.append(chain[k])
            k += 1
    if current:
        pieces.append(current)
    return pieces


def _sum_like(digits: list[str], gaps: list[str]) -> bool:
    """A sum written with thousands marks (12.500.000.000, 1,234,567.89, 12 500 000 000): a lead of one to three digits and
    groups of exactly three, one mark throughout, and at most a decimal tail."""
    if len(digits) >= 3 and gaps[-1] in (".", ",") and len(digits[-1]) <= 2 and gaps[-1] != gaps[0]:
        digits, gaps = digits[:-1], gaps[:-1]
    return (len(digits) >= 2 and len(digits[0]) <= 3 and digits[0][0] != "0" and all(len(d) == 3 for d in digits[1:])
            and len(set(gaps)) == 1 and gaps[0] in (".", ",", " "))


def _chain_is_number(view: str, chain: list[tuple[int, int]]) -> bool:
    """Whether groups of digits joined by marks read as one number once the marks are stripped: a phone, an ID, a tax code,
    an account or a card. A date or a time in the chain, a fraction, a version or an address of the network, a sum written
    with thousands marks and a list of years are not."""
    for piece in _pieces(view, chain):
        digits = [view[a:b] for a, b in piece]
        gaps = [view[piece[k][1]:piece[k + 1][0]] for k in range(len(piece) - 1)]
        joined = "".join(digits)
        total = len(joined)
        if total < 9 or total > MAX_NUMBER:
            continue
        if len(piece) == 1:
            start, end = piece[0]
            if start >= 2 and view[start - 1] == "." and view[start - 2].isdigit():
                continue                                    # the decimals of a fraction
            if not _inside_hex(view, start, end):
                return True
            continue
        if sum(len(d) == 1 for d in digits) * 2 > len(digits) and len(set(gaps)) > 1:
            continue                                        # digits among marks of every kind (`[0-9]{4}-[0-9]{2}`)
        if _VN.fullmatch(joined) and total >= 10:
            return True                                     # a Vietnamese number, however it is grouped
        if _inside_hex(view, piece[0][0], piece[-1][1]):
            continue
        if all(gap == "." for gap in gaps) and (len(piece) == 2 or all(len(d) <= 3 for d in digits)):
            continue                                        # a fraction, a version, an address of the network
        if _sum_like(digits, gaps) or all(_is_year(d) for d in digits):
            continue
        big = max(len(d) for d in digits)
        if sum(len(d) == 1 for d in digits) * 2 > len(digits):
            continue                                        # mostly lone digits are no number unless a Vietnamese one
        if total >= 10 and big >= 3 or total == 9 and (big >= 4 or big >= 3 and digits[0][0] == "0"):
            return True
    return False


_WORD = re.compile(r"[0-9A-Za-z\-]+")


def _id_runs(view: str) -> list[tuple[int, int]]:
    """Where an id is in `view`, and a number is not: five hyphen-joined runs of 8, 4, 4, 4 and 12 hexadecimal digits (a
    UUID, however it is written around), and any run of 16 or more with a letter in it (a span id, a trace id, a hash)."""
    spans: list[tuple[int, int]] = []
    for found in _WORD.finditer(view):
        word, base = found.group(), found.start()
        if len(word) < 16:
            continue
        parts, at = [], 0
        for part in word.split("-"):
            parts.append((part, base + at, base + at + len(part)))
            at += len(part) + 1
        for k in range(len(parts) - 4):
            five = parts[k:k + 5]
            if [len(p) for p, _, _ in five] == [8, 4, 4, 4, 12] and all(set(p) <= _HEX for p, _, _ in five):
                spans.append((five[0][1], five[4][2]))
        spans.extend((a, b) for part, a, b in parts if len(part) >= 16 and set(part) <= _HEX
                     and any(ch.isalpha() for ch in part))
    return sorted(spans)


def _has_number(view: str) -> bool:
    if sum(view.count(d) for d in "0123456789") < 9:
        return False
    groups = [found.span() for found in _RUN.finditer(view)]
    ids = _id_runs(view)
    if ids:                                             # the digits of an id are no groups: nothing is read across them
        starts = [a for a, _ in ids]
        groups = [(a, b) for a, b in groups
                  if not (bisect.bisect_right(starts, a) and b <= ids[bisect.bisect_right(starts, a) - 1][1])]
    i = 0
    while i < len(groups):
        chain = [groups[i]]
        j = i
        while j + 1 < len(groups):
            if not _joins(view[groups[j][1]:groups[j + 1][0]]):
                break
            chain.append(groups[j + 1])
            j += 1
        i = j + 1
        if _chain_is_number(view, chain):
            return True
    return False


def _token_run(view: str, start: int, extra: str = "_-") -> int:
    """The end of the run of token characters from `start`, read to at most RUN characters: a token needs no more to be
    long enough, and a run of thousands of `sk-` would otherwise be read from each one to its end."""
    end = start
    limit = min(len(view), start + RUN)
    while end < limit and (view[end].isalnum() or view[end] in extra):
        end += 1
    return end


def _vendor_token(view: str) -> bool:
    for prefix, need in VENDORS:
        at = view.find(prefix)
        while at != -1:
            if (at == 0 or not view[at - 1].isalnum()) and _token_run(view, at + len(prefix)) - at - len(prefix) >= need:
                return True
            at = view.find(prefix, at + 1)
    if _AWS.search(view):
        return True
    at = view.find("eyJ")
    while at != -1:
        end = _token_run(view, at, "_-.")
        if (at == 0 or not view[at - 1].isalnum()) and [len(p) >= 6 for p in view[at:end].split(".")[:3]].count(True) >= 2:
            return True
        at = view.find("eyJ", at + 1)
    return False


def _cookie_holds_a_value(text: str) -> bool:
    """`name=value; name=value`: a value of eight characters or more with a digit in it is a session, not a setting."""
    pairs = (piece.strip().partition("=") for piece in text.split(";"))
    return any(len(value) >= 8 and any(c.isdigit() for c in value) for _, _, value in pairs)


def _credential_value(value: str, key: str | None, prose: str | None = None) -> bool:
    """Whether `value`, beside `key`, is a credential, by the coarse spec. A key that holds a secret (password, secret) takes
    any value of four characters or more that is not a placeholder or a mask (a word of four or five letters is not one); a
    key that is likely to (token, session, key) takes a value no sentence would be: twelve characters, no space, a digit and
    a letter, or a scheme (Bearer, Basic) and a token, or a cookie with a value in it; a code key (otp, pin, cvv) a number of
    three to eight digits. `prose` is the text after the value, where the value stood in a sentence: a word that goes on
    into more words is prose."""
    words = _words(key or "")
    if words & DESCRIBES:
        return False
    holds = bool(words & HOLDS) or ("key" in words and bool(words & KEYS_OF))
    soft = bool(words & SOFT or ("key" in words and words & API_OF)) and not holds
    if not holds and not soft and not words & LIKELY and not words & CODES:
        return False
    text = value.strip()
    if _masked(text):
        return False
    first, _, rest = text.partition(" ")
    if first.lower() in SCHEMES and len(_OWN.sub("", rest).strip()) >= 8:
        return True
    if words & {"cookie", "cookies"} or (key or "").lower().endswith("cookie"):
        return _cookie_holds_a_value(text)
    if _OWN.search(text):
        return False                                           # a mask in the value: the masker has been here
    plain = text
    if words & CODES and 3 <= len(plain) <= 8 and plain.isascii() and plain.isdigit():
        return True
    if prose is not None and plain.isalpha() and plain.islower() and re.match(r"[,.;:!?]{0,2}\s+[A-Za-z]", prose):
        return False                                           # `password: invalid, try again`: the sentence goes on
    if holds or soft:
        word = plain.isalpha() and plain.islower()
        if soft and not words & SOFT:                          # an API key: eight characters, and no word
            mixed = any(c.isupper() for c in plain) and any(c.islower() for c in plain)
            return len(plain) >= 8 and not any(c.isspace() for c in plain) and (mixed or any(c.isdigit() for c in plain))
        return len(plain) >= 4 and (len(plain) >= 6 and not soft or not word)
    bar = 16 if words & ID_LIKE and not words & (LIKELY - ID_LIKE) else 12
    return (len(plain) >= bar and not any(c.isspace() for c in plain) and any(c.isdigit() for c in plain)
            and any(c.isalpha() for c in plain))


def _assignments(view: str) -> bool:
    """`NAME=value`, `name: value`, `"name": "value"` and the headers, read from each `:` and `=` backwards and forwards."""
    low = view.lower()
    if not any(stem in low for stem in ("token", "secret", "key", "pass", "pwd", "auth", "cookie", "session", "sig",
                                        "cred", "bearer", "otp", "jwt", "sid", "hmac", "sas", "pin", "cvv", "cvc")):
        return False
    for mark in (":", "="):
        at = view.find(mark)
        while at != -1:
            left = at
            while left > 0 and at - left < 16 and view[left - 1] in " \t\"'":
                left -= 1
            start = left
            while start > 0 and left - start < 64 and (view[start - 1].isalnum() or view[start - 1] in "_.-"):
                start -= 1
            key = view[start:left]
            if key and len(key) <= 60:
                tail = at + 1
                while tail < len(view) and tail - at < 16 and view[tail] in " \t\"'":
                    tail += 1
                if key.lower() in HEADERS:
                    end = tail
                    while end < len(view) and end - tail < RUN and view[end] not in "\r\n\"'":
                        end += 1
                    as_key = "cookie" if "cookie" in key.lower() else key.replace("-", "_") + "_token"
                    if _credential_value(view[tail:end], as_key):
                        return True
                    value = view[tail:end].strip()
                    if not _masked(value) and " " not in value and len(value) >= 12 and any(c.isdigit() for c in value):
                        return True
                else:
                    end = tail
                    while end < len(view) and end - tail < RUN and view[end] not in " \t\r\n\"',;&|<>(){}[]`\x00":
                        end += 1
                    if end > tail and view[end:end + 1] in ("(", "[") and re.fullmatch(r"[A-Za-z_][\w.]*", view[tail:end]):
                        pass                                  # `api_key=INSIDE["x"]`, `password=read(path)`: code
                    elif end > tail and _credential_value(view[tail:end], key, view[end:end + 24]):
                        return True
            at = view.find(mark, at + 1)
    return False


def _query_secret(view: str) -> bool:
    for found in re.finditer(r"[?&;]([A-Za-z0-9_.\-]{1,40})=([^&\s\"'#<>\x00]{8,})", view):
        if _words(found.group(1)) & QUERY_KEYS and not _masked(found.group(2)):
            return True
    return False


def _userinfo_secret(view: str) -> bool:
    at = view.find("://")
    while at != -1:
        end = at + 3
        while end < len(view) and end - at < 256 and view[end] not in "/?# \t\r\n\"'<>":
            end += 1
        authority = view[at + 3:end]
        if "@" in authority:
            user, _, _ = authority.rpartition("@")
            _, colon, password = user.partition(":")
            if colon and len(_OWN.sub("", password)) >= 4 and not _masked(password):
                return True
        at = view.find("://", at + 3)
    return False


def _bearer_secret(view: str) -> bool:
    low = view.lower()
    at = low.find("bearer")
    while at != -1:
        end = at + 6
        if (at == 0 or not low[at - 1].isalnum()) and end < len(view) and view[end].isspace():
            while end < len(view) and end - at < 24 and view[end].isspace():
                end += 1
            stop = _token_run(view, end, "._~+/=-")
            if stop - end >= 16:
                return True
        at = low.find("bearer", at + 6)
    return False


def _pem_header(view: str) -> bool:
    """`-----BEGIN [RSA |EC |OPENSSH ]PRIVATE KEY-----`: the line every private key block starts with. A mention of the
    marker, a pattern for it, a public key or the END line alone is not a key."""
    at = view.find("-----BEGIN ")
    while at != -1:
        close = view.find("-----", at + 11, at + 60)
        label = view[at + 11:close] if close != -1 else ""
        plain = all(ch.isupper() or ch.isdigit() or ch == " " for ch in label)
        if plain and label.removesuffix(" BLOCK").endswith("PRIVATE KEY"):
            return True
        at = view.find("-----BEGIN ", at + 11)
    return False


_KEYISH = re.compile(r"[A-Za-z0-9+/_=\-]{32,}")
_HEXISH = _HEX | frozenset("-_")                 # hexadecimal digits, and the marks an id may be cut by
_PLAIN_WORD = re.compile(r"[A-Z]?[a-z]{3,}")


def _bits(text: str) -> float:
    """The entropy of `text` in bits a character."""
    counts = Counter(text)
    size = len(text)
    return -sum(n / size * math.log2(n / size) for n in counts.values())


def _random_token(view: str) -> bool:
    """A run of 32 characters or more that no one would type, wherever it stands: a digit and a letter in it, the entropy
    of a random string (4.3 bits a character), and not an id or a hash (hexadecimal), a path (short pieces between slashes),
    or words run together (an identifier, a slug, a header name)."""
    if len(view) < 32:
        return False
    for found in _KEYISH.finditer(view):
        for run in _UUID.sub(" ", found.group()[:RUN]).split():       # a UUID in a path or a query is an id, not a token
            if len(run) >= 32 and _token_like(run):
                return True
    return False


def _token_like(run: str) -> bool:
    if set(run) <= _HEXISH or not any(c.isdigit() for c in run) or not any(c.isalpha() for c in run):
        return False
    if run.count("/") >= 2 and len(run) < 12 * (run.count("/") + 1):
        return False                                        # a path: short pieces between slashes
    if sum(len(word) for word in _PLAIN_WORD.findall(run)) >= 0.6 * len(run):
        return False
    pieces = re.split(r"[-_]", run)
    if len(pieces) >= 4 and len(run) < 8 * len(pieces):
        return False                                        # a slug or a model's name: many short pieces
    return _bits(run) >= 4.3                                   # below it, a string is structured (a PEM header), not random


def _has_secret(view: str) -> bool:
    if _pem_header(view):
        return True
    return (_vendor_token(view) or _bearer_secret(view) or _userinfo_secret(view) or _query_secret(view)
            or _assignments(view) or _random_token(view))


_BASE64 = re.compile(r"[A-Za-z0-9+/_\-=]{120,}")
_B64_LINE = re.compile(r"[A-Za-z0-9+/]{32,120}={0,2}")


def _data_uri(view: str) -> bool:
    """`data:<type>;base64,<payload>`: a payload of sixteen base64 characters or more, so that the words that name the
    scheme (a line of code that looks for ";base64,") are not one."""
    low = view.lower()
    at = low.find(";base64,")
    while at != -1:
        start = low.rfind("data:", max(0, at - 120), at)
        payload = at + 8
        while payload < len(view) and (view[payload].isalnum() or view[payload] in "+/=_-"):
            payload += 1
        if start != -1 and not any(ch.isspace() for ch in low[start:at]) and payload - at - 8 >= 16:
            return True
        at = low.find(";base64,", at + 8)
    return False


def _wrapped_base64(view: str) -> bool:
    """Three lines in a row of 32 to 120 base64 characters, no space, in mixed case: how MIME and PEM write a payload."""
    run = 0
    for line in view.splitlines():
        line = line.rstrip()
        if (len(line) >= 32 and _B64_LINE.fullmatch(line) and any(c.islower() for c in line)
                and any(c.isupper() for c in line) and any(c.isdigit() or c in "+/" for c in line)):
            run += 1
            if run >= 3:
                return True
        else:
            run = 0
    return False


def _has_media(view: str) -> bool:
    if _data_uri(view) or ("\n" in view and _wrapped_base64(view)):
        return True
    for found in _BASE64.finditer(view):
        run = found.group()
        if any(c.isdigit() for c in run) and any(c.isupper() for c in run) and any(c.islower() for c in run):
            return True
    return False


def _shapes(view: str) -> set[str]:
    """What shape in a view is personal data. Whatever the masker wrote in a place is blanked first: it is read as masked."""
    view = _OWN.sub("\x00", view)
    found: set[str] = set()
    if "@" in view and _has_email(view):
        found.add("email")
    if _has_number(view):
        found.add("number")
    if _has_secret(view):
        found.add("secret")
    if _has_media(view):
        found.add("media")
    return found


# ---- names and ids -----------------------------------------------------------------------------------------------------

_TOKEN = re.compile(r"(?:(?!_)\w)+")
_SEGMENT = re.compile(r"[^_.:\-]+")
_SPACES = " \t\r\n_.-'’"


@dataclass(frozen=True)
class _Name:
    target: str                       # the words of the name, folded, with nothing between
    allowed: frozenset[str]           # what may stand between two of its words


def _names(raw: Iterable[str]) -> dict[str, list[_Name]]:
    by_first: dict[str, list[_Name]] = {}
    for name in raw:
        folded = _fold(unicodedata.normalize("NFC", " ".join(str(name).split())))
        words = _TOKEN.findall(folded)
        if not words:
            continue
        extra = {ch for ch in folded if not ch.isalnum() and not ch.isspace()}
        entry = _Name("".join(words), frozenset(_SPACES) | frozenset(extra))
        by_first.setdefault(entry.target[0], []).append(entry)
    return by_first


def _has_name(folded: str, names: dict[str, list[_Name]]) -> bool:
    """Whether the words of a listed name stand together in `folded` text: whole words, one after another with only spaces
    and the name's own punctuation between (or run together as a handle), and no letter beside the ends."""
    tokens = [(found.group(), found.start(), found.end()) for found in _TOKEN.finditer(folded)]
    for i, (word, _, _) in enumerate(tokens):
        for entry in names.get(word[0], ()):
            acc, j = word, i
            while acc != entry.target and entry.target.startswith(acc) and j + 1 < len(tokens):
                if not set(folded[tokens[j][2]:tokens[j + 1][1]]) <= entry.allowed:
                    break
                j += 1
                acc += tokens[j][0]
            if acc == entry.target:
                return True
    return False


def _has_id(low: str, ids: set[str], odd: list[re.Pattern[str]]) -> bool:
    for found in re.finditer(r"[\w.:\-]+", low):
        run = found.group()
        if len(run) < MIN_ID or len(run) > 300:
            continue
        segments = [seg.span() for seg in _SEGMENT.finditer(run)][:16]
        for a in range(len(segments)):
            for b in range(a, len(segments)):
                if run[segments[a][0]:segments[b][1]] in ids:
                    return True
    return any(pattern.search(low) for pattern in odd)


def _id_family(key: str) -> bool:
    return re.sub(r"[^a-z]", "", key.lower()) in ID_KEYS


# ---- JSON in strings -----------------------------------------------------------------------------------------------------

_UNREADABLE = object()


def _container(text: str) -> Any:
    """What a string holds as JSON (an object, a list, or the string a JSON string literal holds), None if it holds nothing
    of the kind, `_UNREADABLE` if it is too deeply nested for Python's JSON reader."""
    first = text.lstrip()[:1]
    if first not in ("{", "[", '"') or len(text) < 2:
        return None
    try:
        parsed = json.loads(text)
    except RecursionError:
        return _UNREADABLE
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict | list | str) else None


def _secret_number(number: int, key: str) -> bool:
    """`"pin": 4821`, `"password": 123456`: a whole number of three to eight digits beside a key for a secret or a code."""
    words = _words(key)
    return (not words & DESCRIBES and bool(words & (PASSWORDS | CODES)) and 3 <= len(str(abs(number))) <= 8
            and not _measure(key))


def _measure(key: str | None) -> bool:
    return bool(key) and (key.lower() in MEASURE_FIELDS or bool(_words(key) & MEASURE))


def _digits(number: int) -> bool:
    return 10 ** 8 <= abs(number) < 10 ** MAX_NUMBER


# ---- the gate ----------------------------------------------------------------------------------------------------------

class Gate:
    """The second look. `names` are the names a person listed to hide; `raw` the traces as they were read (before masking),
    from which the ids a client put in them are learned by this module's own reading of them: a userId and a sessionId at
    the trace, an observation, a score, in metadata and in modelParameters. Any of them found in the finished text is a
    finding."""

    def __init__(self, names: Sequence[str] = (), raw: Iterable[dict] = ()) -> None:
        self._names = _names(names)
        self._ids: set[str] = set()
        self._odd: list[re.Pattern[str]] = []
        for trace in raw:
            self._learn(trace)
        self._memo: dict[str, frozenset[str]] = {}
        self._held = 0

    # ---- public --------------------------------------------------------------------------------------------------------

    def trace(self, body: dict) -> list[Finding]:
        """What a finished trace body still holds, by kind and field. Empty: nothing the gate would refuse."""
        found: list[Finding] = []
        for key, value in body.items():
            found += self._named(key, key if key in FIELDS else "other")
            if key in ("observations", "scores") and isinstance(value, list):
                for n, item in enumerate(value):
                    if not isinstance(item, dict):
                        found += self._value(item, f"{key}[{n}]", key)
                        continue
                    for field, content in item.items():
                        where = f"{key}[{n}].{field if field in FIELDS else 'other'}"
                        found += self._named(field, where) + self._value(content, where, field)
            else:
                found += self._value(value, key if key in FIELDS else "other", key)
            if len(found) > MAX_FINDINGS:
                break
        return found

    def _named(self, name: Any, where: str) -> list[Finding]:
        """What the name of a field holds: a client's own field may be called anything."""
        return [Finding(kind, where) for kind in sorted(self._scan(name))] if isinstance(name, str) else []

    def text(self, text: str, where: str = "text") -> list[Finding]:
        """What a text (the masked ETHOS file, the config) still holds."""
        return self._value(text, where, None)

    def value(self, value: Any, where: str) -> list[Finding]:
        """What any JSON value (the manifest) still holds."""
        return self._value(value, where, None)

    # ---- walking -------------------------------------------------------------------------------------------------------

    def _value(self, root: Any, where: str, key: str | None) -> list[Finding]:
        found: list[Finding] = []
        stack: list[tuple[Any, str | None, int, int, bool]] = [(root, key, 0, 0, _measure(key))]
        while stack and len(found) <= MAX_FINDINGS:
            item, name, level, depth, measure = stack.pop()
            if depth > MAX_DEPTH:
                found.append(Finding("unreadable", where))
                continue
            if isinstance(item, str):
                if len(item) > MAX_TEXT:
                    found.append(Finding("unreadable", where))
                    continue
                if name is not None and _credential_value(item, name):
                    found.append(Finding("secret", where))
                parsed = _container(item)
                if parsed is _UNREADABLE or (parsed is not None and level >= MAX_LEVELS):
                    found.append(Finding("unreadable", where))
                elif parsed is not None:          # JSON in a string is read as the JSON it is (its keys, its numbers)
                    stack.append((parsed, name, level + 1, depth + 1, measure))
                else:
                    found += [Finding(kind, where) for kind in sorted(self._scan(item))]
            elif isinstance(item, bool) or item is None or isinstance(item, float):
                continue
            elif isinstance(item, int):
                if _digits(item) and not measure:
                    found.append(Finding("number", where))
                elif name is not None and _secret_number(item, name):
                    found.append(Finding("secret", where))
            elif isinstance(item, dict):
                self._pairs(item, found, where)
                for child_key, child in item.items():
                    if isinstance(child_key, str):
                        found += [Finding(kind, where) for kind in sorted(self._scan(child_key))]
                    stack.append((child, child_key if isinstance(child_key, str) else None, level, depth + 1,
                                  measure or _measure(child_key if isinstance(child_key, str) else None)))
            elif isinstance(item, list):
                stack.extend((child, name, level, depth + 1, measure) for child in item)
        return found

    @staticmethod
    def _pairs(item: dict, found: list[Finding], where: str) -> None:
        """{"name": "API_KEY", "value": "..."}: the value is a credential where the name beside it says so."""
        label = next((v for k, v in item.items() if k in PAIR_NAMES and isinstance(v, str)), None)
        if label is None:
            return
        for k, v in item.items():
            if k in PAIR_VALUES and isinstance(v, str) and _credential_value(v, label):
                found.append(Finding("secret", where))

    # ---- reading one string --------------------------------------------------------------------------------------------

    def _scan(self, text: str) -> frozenset[str]:
        if len(text) < 2:
            return frozenset()
        known = self._memo.get(text)
        if known is None:
            known = self._read(text)
            if self._held + len(text) <= MEMO_CHARS:
                self._memo[text] = known
                self._held += len(text)
        return known

    def _read(self, text: str) -> frozenset[str]:
        clean = _clean(text)
        found = _shapes(clean)
        if clean != text:
            found |= _shapes(text)
        if self._names and _has_name(_fold(clean), self._names):
            found.add("name")
        if (self._ids or self._odd) and _has_id(clean.casefold(), self._ids, self._odd):
            found.add("id")
        return frozenset(found)

    # ---- learning the ids of the raw traces ------------------------------------------------------------------------------

    def _add(self, value: Any) -> None:
        if not isinstance(value, str):
            return
        text = value.strip()
        key = text.casefold()
        if len(text) < MIN_ID or key in GENERIC_IDS:
            return
        if re.fullmatch(r"[\w.:\-]+", text):
            self._ids.add(key)
        else:
            self._odd.append(re.compile(r"(?<![0-9A-Za-z])" + re.escape(key) + r"(?![0-9A-Za-z])"))

    def _learn(self, trace: dict) -> None:
        for key in ("userId", "sessionId"):
            self._add(trace.get(key))
        self._learn_in(trace.get("metadata"))
        for obs in trace.get("observations") or []:
            if not isinstance(obs, dict):
                continue
            self._add(obs.get("userId"))
            self._add(obs.get("sessionId"))
            self._learn_in(obs.get("metadata"))
            parameters = obs.get("modelParameters")
            self._learn_in(parameters)
            if isinstance(parameters, dict):
                self._add(parameters.get("user"))
        for score in trace.get("scores") or []:
            if isinstance(score, dict):
                for key in ("sessionId", "userId", "authorUserId"):
                    self._add(score.get(key))
                self._learn_in(score.get("metadata"))

    def _learn_in(self, value: Any) -> None:
        """The ids a client keeps in a metadata or parameters value, at any depth, under the keys clients use."""
        stack = [value]
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                for key, child in item.items():
                    if not isinstance(key, str):
                        continue
                    if _id_family(key):
                        self._add(child)
                    elif re.sub(r"[^a-z]", "", key.lower()) in ID_PARENTS and isinstance(child, dict):
                        self._add(child.get("id"))
                    if isinstance(child, dict | list):
                        stack.append(child)
            elif isinstance(item, list):
                stack.extend(child for child in item if isinstance(child, dict | list))
