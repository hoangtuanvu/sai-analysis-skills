"""Masking: find the personal data and credentials in a text, replace each with a token, and count them.

A Masker runs its detectors in order over a text. A match that overlaps one kept before it, a protected span (an amount
of money, say) or an allowed phrase (a place's name) is skipped, so the first detector to claim a span wins, as in
sai-trace-review's privacy module. A detector masks only its `group`, which keeps the keyword in front of a number
("CCCD: <id>"). The hide list (names the agent saw, which it lists in privacy.yaml) is matched first, as whole words,
ignoring case, in each entry's own spelling and its unaccented one; protected and allowed spans never shield it.

Every pack reads the text twice when it escapes letters: once as written, which keeps a secret whole with its escapes,
then, when what is left still escapes letters, with them written out: JSON's escapes (however many times the text was
encoded: a client writes a tool call's arguments so), a URL's percent-escapes and HTML's entities. An address whose
letters are escaped otherwise slips past every detector. A protected span shields only a match that lies wholly in it,
so a name or an address that holds a province's name is masked. A pack may `prepare` the text: the Vietnamese pack
reads NFC, with invisible format characters made spaces. The generic pack doesn't, so that, escapes aside, it masks
exactly as sai-trace-review does.
"""
from __future__ import annotations

import bisect
import html
import re
import urllib.parse
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .calls import unescape
from .fold import strip_marks
from .privacy import strings

ESCAPES = re.compile(r"\\+(?=u[0-9a-fA-F]{4})")      # the backslashes before an escaped letter: more than one when the
                                                     # text was encoded twice (a JSON string holding JSON)
PERCENT = re.compile(r"\S*%[0-9A-Fa-f]{2}\S*")       # a word holding a percent-escape: a URL's query, as a rule
PLUS = re.compile(r"(?<=[^\W\d_])\+(?=[^\W\d_])")    # a + between letters, which a URL's query writes for a space
ENTITY = re.compile(r"&(?:#[0-9]{1,7}|#[xX][0-9A-Fa-f]{1,6}|[A-Za-z][A-Za-z0-9]{1,31});")
JOIN = re.compile(r"[\s\-‐-―]+")                     # spaces and dashes between two places of one name


def _letters(text: str) -> str:
    """The text with the letters it escapes written as letters: JSON's escapes (however many times encoded), a URL's
    percent-escapes and HTML's entities."""
    if ESCAPES.search(text):
        text = unescape(ESCAPES.sub(r"\\", text))
    if "%" in text:
        text = PERCENT.sub(lambda m: PLUS.sub(" ", urllib.parse.unquote(m.group(0))), text)
    if "&" in text:
        text = ENTITY.sub(lambda m: html.unescape(m.group(0)), text)
    return text

TOKENS: dict[str, str] = {
    "email": "<email>", "phone": "<phone>", "long_number": "<number>", "secret": "<secret>", "id": "<id>",
    "account": "<account>", "plate": "<plate>", "name": "<name>", "address": "<address>", "hidden": "<name>",
}
MASK_TOKEN = re.compile("|".join(re.escape(token) for token in sorted(set(TOKENS.values()))))

# The keys whose values are ids, not text: the engine's own (a candidate's, a session's, a cluster's, a hash), an
# export's trace and observation ids, the corpus map's ids, a source's, and the case ids that drafts name. A plate or a
# phone pattern can match an id by chance (about 3 in 100 hex ids look like a plate), and a masked id can't be passed
# back, so ids are never masked or scanned: masking applies to text.
IDENTIFIERS = frozenset({"id", "case_id", "case_sha", "cluster_id", "from", "candidate", "source", "trace",
                         "observation", "session", "corpus_id", "inherits", "variant_of", "derived_from", "dup_of",
                         "near_of", "sheet_id"})
WRITTEN = frozenset({"args", "result", "rubric", "checks"})   # below these, an "id" is text: what an agent sent or
CUT = "…[cut: {n} characters in all]"                         # got, or a rubric item or check a person named


def cut(text: str, most: int | None) -> str:
    """The text, cut at `most` characters when longer, the cut marked with how long it was."""
    return text if most is None or len(text) <= most else text[:most] + CUT.format(n=len(text))


def _ids(value: object) -> bool:
    """An id, or a list of them: what a key under IDENTIFIERS holds (anything else under one is read as text)."""
    return isinstance(value, str) or isinstance(value, list) and all(isinstance(item, str) for item in value)


def is_identifier(key: object, value: object, written: bool) -> bool:
    """Whether a field holds an engine id, never masked or scanned: a key under IDENTIFIERS holding an id or a list of
    them, outside a tool call's arguments or result and a rubric item's or check's (`written`)."""
    return not written and key in IDENTIFIERS and _ids(value)


def mask_fields(value: object, masker: "Masker", most: int | None = None, *, written: bool = False) -> object:
    """A JSON value with every text in it masked, the engine's ids kept as they are (is_identifier), and, with `most`,
    each text longer than that cut there, the cut marked."""
    if isinstance(value, str):
        return cut(masker.mask(value), most)
    if isinstance(value, dict):
        return {key: item if is_identifier(key, item, written) else
                mask_fields(item, masker, most, written=written or key in WRITTEN) for key, item in value.items()}
    if isinstance(value, list):
        return [mask_fields(item, masker, most, written=written) for item in value]
    return value


@dataclass(frozen=True)
class Detector:
    kind: str                      # a key of TOKENS
    pattern: re.Pattern[str]
    group: int | str = 0           # the part masked; text around it in the match (a keyword) is kept


def _phrases(phrases: Sequence[str]) -> re.Pattern[str] | None:
    """One pattern for any of `phrases`, each a whole phrase (not inside a longer word), in any case, the longest first.
    A lookahead on the phrases' first letters lets the scan pass every other position at once."""
    words = sorted({p for p in phrases if p}, key=len, reverse=True)
    if not words:
        return None
    firsts = sorted({ch for word in words for ch in (word[0].lower(), word[0].upper())})
    return re.compile(rf"(?=[{re.escape(''.join(firsts))}])(?<!\w)(?:{'|'.join(map(re.escape, words))})(?!\w)",
                      re.IGNORECASE)


class Masker:
    def __init__(self, detectors: Sequence[Detector], *, protect: Sequence[re.Pattern[str]] = (),
                 allow: Sequence[str] = (), hide: Sequence[str] = (),
                 prepare: Callable[[str], str] | None = None) -> None:
        self.detectors = tuple(detectors)
        allowed = _phrases([phrase.strip() for phrase in allow if phrase and phrase.strip()])
        self.protect = tuple(protect) + ((allowed,) if allowed else ())
        entries = {entry.strip() for entry in hide if isinstance(entry, str) and entry.strip()}
        hidden = _phrases([spelling for entry in entries for spelling in (entry, strip_marks(entry))])
        self.hidden = (hidden,) if hidden else ()
        self.prepare = prepare

    def _pass(self, text: str) -> tuple[str, list[tuple[str, str]], str]:
        """One reading: the text as the detectors see it, the (kind, value) of each value found, and the text masked."""
        prepared = self.prepare(text) if self.prepare is not None else text
        found, out, cursor = [], [], 0
        for start, end, kind in self._spans(prepared):
            found.append((kind, prepared[start:end]))
            out += [prepared[cursor:start], TOKENS[kind]]
            cursor = end
        out.append(prepared[cursor:])
        return prepared, found, "".join(out)

    def _read(self, text: str | None) -> tuple[str, list[tuple[str, str]], str]:
        """The first reading, of the text as written, keeps a secret whole with its escapes; when what is left escapes
        letters, a second reading writes them out and masks again."""
        prepared, found, masked = self._pass(text or "")
        letters = _letters(masked)
        if letters != masked:
            _, more, masked = self._pass(letters)
            found = found + more
        return prepared, found, masked

    def _spans(self, text: str) -> list[tuple[int, int, str]]:
        guarded: list[tuple[int, int]] = []          # the protected spans, merged where they overlap or only spaces and
        for start, end in sorted(match.span() for pattern in self.protect for match in pattern.finditer(text)):
            if guarded and (start <= guarded[-1][1] or JOIN.fullmatch(text, guarded[-1][1], start)):   # dashes part them
                guarded[-1] = (guarded[-1][0], max(end, guarded[-1][1]))
            else:
                guarded.append((start, end))
        guard_starts = [start for start, _ in guarded]
        starts: list[int] = []
        spans: list[tuple[int, int, str]] = []

        def taken(start: int, end: int) -> bool:
            at = bisect.bisect_right(starts, start)
            return bool((at and spans[at - 1][1] > start) or (at < len(spans) and spans[at][0] < end))

        def shielded(start: int, end: int) -> bool:
            """The whole match lies in one protected span: a name or an address that only holds a place is masked."""
            at = bisect.bisect_right(guard_starts, start)
            return bool(at and guarded[at - 1][1] >= end)

        def keep(start: int, end: int, kind: str) -> None:
            at = bisect.bisect_right(starts, start)
            starts.insert(at, start)
            spans.insert(at, (start, end, kind))

        for pattern in self.hidden:
            for match in pattern.finditer(text):
                if not taken(*match.span()):
                    keep(*match.span(), "hidden")
        for detector in self.detectors:
            for match in detector.pattern.finditer(text):
                start, end = match.span(detector.group)
                if start < end and not taken(start, end) and not shielded(*match.span()):
                    keep(start, end, detector.kind)
        return spans

    def find(self, text: str | None) -> list[tuple[str, str]]:
        """(kind, value) for each value found, in text order within each reading."""
        return self._read(text)[1]

    def mask(self, text: str | None) -> str:
        return self._read(text)[2]

    def clean(self, text: str | None) -> bool:
        """Nothing found, and no mask token in it already: text that can be used word for word."""
        prepared, found, _ = self._read(text)
        return not found and not MASK_TOKEN.search(prepared)

    def scan(self, value: object) -> dict[str, int]:
        """How many distinct values of each kind found, over every string in a JSON value (kinds with none left out)."""
        seen: dict[str, set[str]] = {}
        for text in set(strings(value)):
            for kind, found in self.find(text):
                seen.setdefault(kind, set()).add(found)
        return {kind: len(values) for kind, values in sorted(seen.items())}
