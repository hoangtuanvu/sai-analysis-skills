"""Personal data and secrets in traces: find, mask and count them. Previews and reports never carry a match.

Names can't be found by a pattern, so the skill's procedure keeps them out of reports; these patterns catch the
shaped things: e-mail addresses, phone numbers, long ID numbers and credentials. `shown` is what `show` prints of a
value, and the report of the text a revision replaces: a string masked beside its key, anything else its JSON dump
masked whole (masked_dump). mask_value masks a whole value string by string, hiding at least as much."""
from __future__ import annotations

import bisect
import json
import math
import re

# The characters of a bearer or basic credential's token: RFC 6750's b64token and the URL-safe characters a query string
# glued to it brings (&, =, %), so that the token is masked whole, up to whitespace, a quote, the end of a JSON string
# (or an escape in one) or any other character no token holds.
TOKEN = r"[A-Za-z0-9._~+/&=%-]"
# A PEM private key's whole block, an OpenPGP key's armor too, its BEGIN line through its END line, across lines (or
# JSON's \n escapes, or the strings of a value's dump, one line a string); where no END line follows, through the end of
# the text or of the JSON string it stands in (an unescaped quote, which a PEM body never holds), so that a key cut
# short shows none of its body, and takes nothing after its own string with it.
PRIVATE_KEY = (r"-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----"
               r'(?:[\s\S]*?-----END [A-Z ]*PRIVATE KEY(?: BLOCK)?-----|[^"\\]*(?:\\[\s\S][^"\\]*)*)')
SECRET_SHAPES = (
    r"\bsk-(?:lf-)?[A-Za-z0-9_-]{20,}",
    r"\bnvapi-[A-Za-z0-9_-]{20,}",
    r"\bghp_[A-Za-z0-9]{30,}",
    r"\bxox[abpr]-[A-Za-z0-9-]{10,}",
    r"\bAKIA[0-9A-Z]{16}\b",
    r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}",
    # An authorization scheme's name is in any case (RFC 7235): Bearer, bearer, BEARER.
    r"\b(?i:bearer)\s+" + TOKEN + "{16,}",
    # A basic credential is base64 (RFC 7617; its scheme in any case): of its standard alphabet, a multiple of four
    # characters, 12 or more, or 8 or more where "=" padding ends it, a capital or a digit after the first, so that prose
    # isn't one (Basic responsibilities, Basic OpenTelemetry setup); then the rest of its token, as a bearer's.
    r"\b(?i:basic)\s+(?=[A-Za-z0-9+/][a-z+/]*[A-Z0-9])"
    r"(?:(?:[A-Za-z0-9+/]{4})+(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)|(?:[A-Za-z0-9+/]{4}){3,})"
    r"(?![A-Za-z0-9+/])" + TOKEN + "*",
    PRIVATE_KEY,
    r"X-Amz-Signature=[0-9a-fA-F]{16,}",
    # A credential beside its key: the key's name starts and ends the key's word, whatever joins it to the rest of the key
    # (access_token, client_secret, db_password, OPENAI_API_KEY, AWS_SECRET_ACCESS_KEY). `\b` is no boundary between `_` and
    # a letter, so it never matched those; a letter or digit on either side (mytoken, tokens) is still not the name.
    r"(?i:(?<![A-Za-z0-9])(?:api[_-]?key|access[_-]?key|secret[_-]?key|private[_-]?key|secret|token|password|passwd)"
    r"(?![A-Za-z0-9]))[\"']?\s*[:=]\s*[\"'][^\"'\s]{8,}[\"']",
)
BLOCK = re.compile(PRIVATE_KEY)
# A JSON schema's keywords whose values are values of its property: a credential's (credential_key) are credentials.
CARRIED = ("default", "const", "enum", "examples")
PATTERNS: dict[str, re.Pattern] = {
    "secret": re.compile("|".join(SECRET_SHAPES)),
    "email": re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"),
    "phone": re.compile(r"(?<![\w+])(?:\+\d{1,3}(?:[ .-]?\d{2,4}){3,5}|0\d{2,3}[ .-]?\d{3}[ .-]?\d{3,4})(?![\w-])"),
    "long_number": re.compile(r"(?<![\w-])\d{9,12}(?![\w-])"),   # a UUID's last group touches a dash: not counted
}
KINDS = ("email", "phone", "long_number", "secret")
TOKENS = {"email": "<email>", "phone": "<phone>", "long_number": "<number>", "secret": "<secret>"}
LONE_SURROGATE = re.compile("[\ud800-\udfff]")


def _spans(text: str) -> list[tuple[int, int, str]]:
    """Non-overlapping matches; where two kinds overlap, the first in PATTERNS' order wins."""
    starts: list[int] = []
    spans: list[tuple[int, int, str]] = []
    for kind, pattern in PATTERNS.items():
        for match in pattern.finditer(text):
            start, end = match.span()
            at = bisect.bisect_right(starts, start)
            if (at and spans[at - 1][1] > start) or (at < len(spans) and spans[at][0] < end):
                continue
            starts.insert(at, start)
            spans.insert(at, (start, end, kind))
    return spans


def find(text: str) -> list[tuple[str, str]]:
    return [(kind, text[start:end]) for start, end, kind in _spans(text or "")]


def mask(text: str) -> str:
    if not text:
        return text
    out, cursor = [], 0
    for start, end, kind in _spans(text):
        out += [text[cursor:start], TOKENS[kind]]
        cursor = end
    out.append(text[cursor:])
    return "".join(out)


def _dumped(text: str) -> str:
    """`text` as a string of the JSON dump `show` prints of a value: json.dumps's escapes, and a lone surrogate as
    \\uXXXX, which json.dumps leaves as it is."""
    return LONE_SURROGATE.sub(lambda m: f"\\u{ord(m.group(0)):04x}", json.dumps(text, ensure_ascii=False))


def hidden_by_the_dump(text: str, key: str | None = None) -> bool:
    """Whether `text` is masked whole, as <secret>: in the dump `show` prints of a value, a credential's key and its
    value read as one credential (`"token": "…"`), and the closing quote ends a credential the text alone leaves open
    (`--password='abc…`). `key` is the mapping key the text sits under."""
    before = "" if key is None else f"{_dumped(key)}: "
    dumped = before + _dumped(text)
    return any(found.end() > len(before) and (found.start() < len(before) or found.end() == len(dumped))
               for found in PATTERNS["secret"].finditer(dumped))


def _number(value: int | float) -> str:
    """A number's text as JavaScript writes it, near enough for masking: a whole float without its ".0"."""
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e21:
        return str(int(value))
    return str(value)


def credential_key(key) -> bool:
    """Whether a mapping key names a credential: the dump `show` prints reads a plain value of eight characters beside
    it as one (`"token": "abcdefgh"`), so it reads a value of its JSON schema (CARRIED) as one too."""
    return isinstance(key, str) and hidden_by_the_dump("abcdefgh", key)


def _masked_keys(keys: list[str], hidden: set[int] | frozenset[int] = frozenset()) -> list[str]:
    """Each key masked, a credential's whole as <secret>, and so each of `hidden` (by its place), and the later of keys
    that come out alike named " (2)", " (3)", …, so that no value is lost."""
    taken: set[str] = set()
    last: dict[str, int] = {}
    names = []
    for i, key in enumerate(keys):
        name = base = TOKENS["secret"] if i in hidden or hidden_by_the_dump(key) else mask(key)
        if name in taken:
            copies = last.get(base, 1)
            while name in taken:
                copies += 1
                name = f"{base} ({copies})"
            last[base] = copies
        taken.add(name)
        names.append(name)
    return names


def mask_value(value, key: str | None = None):
    """A copy of `value` masked string by string, as a review's revisions are held to the text they replace: every
    string, mapping key and finite number as `mask` masks its text, keys that come out alike kept apart, and a string or
    a key the dump would show as a credential (hidden_by_the_dump) whole as <secret>. `key` is the mapping key `value`
    sits under, for a value walked out of a mapping (show.walk_keyed). Two readings of the dump reach past one string:
    a key that names a credential (credential_key) carries down to its JSON schema's values (CARRIED: its default,
    const, enum and examples, through lists), each masked as a value beside that key; and a private key split across
    strings (its BEGIN line in one, its END line in another) hides every string it touches, keys too, whole. The fixed
    cases in tests/fixtures/mask hold it to hide at least what `show` hides of the value (shown)."""
    return _masked(value, key, _split(value), (), None)


def _masked(value, key: str | None, split: set, at: tuple, carry: str | None):
    """mask_value at the place `at` of the value it masks: `split` holds the places of the strings a private key split
    across strings touches (_split), and `carry` is the credential whose schema values `value` is one of, if any."""
    if isinstance(value, str):
        return TOKENS["secret"] if (at, "value") in split or hidden_by_the_dump(value, key) else mask(value)
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int | float):
        if not math.isfinite(value):
            return value
        text = _number(value)
        shown = mask(text)
        return value if shown == text else shown
    if isinstance(value, list):
        return [_masked(item, carry, split, (*at, i), carry) for i, item in enumerate(value)]
    if isinstance(value, dict):
        keys = [str(name) for name in value]
        names = _masked_keys(keys, {i for i in range(len(keys)) if ((*at, i), "key") in split})
        under = key if carry is None and credential_key(key) else None
        masked = {}
        for i, (name, original, item) in enumerate(zip(names, keys, value.values(), strict=True)):
            values_of = under if under is not None and original in CARRIED else None
            masked[name] = _masked(item, values_of or original, split, (*at, i), values_of)
        return masked
    return value


def _laid_out(value, at: tuple = ()):
    """The pieces of a value's JSON dump in order, as `show` lays it out (near enough for a pattern read across its
    strings), each string with its place, (path, "key" or "value"), and the dump's own text with None."""
    if isinstance(value, str):
        yield _dumped(value), (at, "value")
    elif isinstance(value, dict):
        yield "{", None
        for i, (name, item) in enumerate(value.items()):
            yield ",\n" if i else "\n", None
            yield _dumped(str(name)), ((*at, i), "key")
            yield ": ", None
            yield from _laid_out(item, (*at, i))
        yield "\n}", None
    elif isinstance(value, list):
        yield "[", None
        for i, item in enumerate(value):
            yield ",\n" if i else "\n", None
            yield from _laid_out(item, (*at, i))
        yield "\n]", None
    else:
        yield json.dumps(value, default=str), None


def _split(value) -> set:
    """The places of the strings of `value` that a private key split across strings touches, as the dump `show` prints
    of it reads the block, from its BEGIN line in one string to its END line in another (BLOCK). A block within one
    string is that string's own, which `mask` masks."""
    if not isinstance(value, dict | list):
        return set()
    pieces: list[str] = []
    places: list[tuple[int, int, tuple]] = []
    length = 0
    for text, place in _laid_out(value):
        if place is not None:
            places.append((length, length + len(text), place))
        pieces.append(text)
        length += len(text)
    dumped = "".join(pieces)
    split: set = set()
    if "-----BEGIN" not in dumped:
        return split
    ends = [end for _, end, _ in places]
    for found in BLOCK.finditer(dumped):
        touched = []
        for start, _, place in places[bisect.bisect_right(ends, found.start()):]:
            if start >= found.end():
                break
            touched.append(place)
        if len(touched) > 1:
            split.update(touched)
    return split


def carried(value, key: str | None = None):
    """`value` as the dump `show` prints of it reads it, before it is masked: each value of a credential's JSON schema
    (see mask_value) that reads as a credential beside the credential's name in its place as <secret>, everything else
    as it is, for masked_dump to mask whole. `key` is the mapping key `value` sits under."""
    return _carried(value, key, None)


def _carried(value, key: str | None, carry: str | None):
    if isinstance(value, str):
        return TOKENS["secret"] if carry is not None and hidden_by_the_dump(value, carry) else value
    if isinstance(value, list):
        return [_carried(item, carry, carry) for item in value]
    if isinstance(value, dict):
        under = key if carry is None and credential_key(key) else None
        return {name: _carried(item, under, under) if under is not None and str(name) in CARRIED
                else _carried(item, str(name), None) for name, item in value.items()}
    return value


def masked_dump(value, key: str | None = None) -> str:
    """What `show` prints of a value that isn't text, before it cuts it: its JSON dump, indented by one, with its
    credentials' schema values hidden in place (carried), masked whole, so that what `mask` finds across its strings (a
    credential's key and its value, a private key one line a string) is masked as one. `key` is the mapping key `value`
    sits under."""
    return mask(json.dumps(carried(value, key), ensure_ascii=False, indent=1, default=str))


def shown(value, key: str | None = None) -> str:
    """What `show` prints of a value, before it cuts it, and what the report shows of the text a revision replaces: a
    string masked as the dump of the mapping it sits in reads it, beside its key (mask_value), anything else its masked
    dump (masked_dump)."""
    return mask_value(value, key) if isinstance(value, str) else masked_dump(value, key)


def find_name(name: str) -> list[tuple[str, str]]:
    """`find` in a file's or a folder's name read as its words: `_` joins words there, where `find` reads it as part of
    one, so a value joined to a word by it (session_0912345678) is found on its own."""
    return find(name.replace("_", " "))


def mask_name(name: str) -> str:
    """A file's or a folder's name, or a path, masked where find_name finds a value in it, the rest as it is."""
    out, cursor = [], 0
    for start, end, kind in _spans(name.replace("_", " ")):
        out += [name[cursor:start], TOKENS[kind]]
        cursor = end
    out.append(name[cursor:])
    return "".join(out)


def strings(value):
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            yield item
        elif isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, list | tuple):
            stack.extend(item)


def scan(obj) -> dict[str, int]:
    """How many distinct values of each kind a JSON value holds (a trace repeats one address in many spans)."""
    seen: dict[str, set[str]] = {kind: set() for kind in KINDS}
    done: set[str] = set()
    for text in strings(obj):
        if text in done:
            continue
        done.add(text)
        for kind, value in find(text):
            seen[kind].add(value)
    return {kind: len(values) for kind, values in seen.items()}
