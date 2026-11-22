"""The vn-legal pack: for agents that answer from Vietnamese law.

It masks Vietnamese personal data while keeping amounts of money and place names (detect.py). It reads evidence as
provision references, `<document number>[#<path>][@YYYY-MM-DD]` (refs.py). It finds the numbered citations a text makes
("điểm a khoản 2 Điều 5 Nghị định số 15/2099/NĐ-CP"). And it folds a text with its document numbers in canonical form,
so "5/2099/ND-CP" and "05/2099/NĐ-CP" are one number.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

from ...fold import fold, strip_marks
from ...masking import Masker
from ...rules import Problem, problem
from .. import Ref, RefError, as_date, split_pin
from ..generic import SKELETON as _GENERIC_SKELETON
from .data import _LOWER_EXTRA
from .detect import ALLOW, DETECTORS, PROTECT, prepare
from .negatives import EXPECTED
from .refs import SEARCH_PATTERN, DocumentId, IdError, ProvisionPath, _canonical, canonicalize, find_document_numbers
from .refs import normalize_text

_GRAMMAR = "write a canonical document number, then #path (d5.k2.a), then @YYYY-MM-DD"
_CYRILLIC = str.maketrans("аеорсухіАВЕКМНОРСТХ", "aeopcyxiABEKMHOPCTX")
_MARKED = frozenset(_LOWER_EXTRA + _LOWER_EXTRA.upper())
_WORDS = re.compile(r"[^\W\d_]+")
_CITATION = re.compile(
    r"(?:điểm\s+(?P<point>[a-zđ])\s*,?\s*)?"
    r"(?:khoản\s+(?P<clause>[0-9]+[a-z]?)\s*,?\s*)?"
    r"(?:điều\s+(?P<article>[0-9]+[a-z]?)\s*,?\s*(?:của\s+)?)?"
    r"(?:(?:bộ luật|luật|nghị định|nghị quyết|thông tư liên tịch|thông tư|quyết định|pháp lệnh|chỉ thị|lệnh"
    r"|hiến pháp)\s+)?(?:số\s+)?" + SEARCH_PATTERN,
    re.IGNORECASE)


NEGATIVES = tuple(EXPECTED)          # fake_doc, held_ascii, held_unheld, repealed_doc, not_yet_in_force, form_number
SKELETON = _GENERIC_SKELETON.replace(
    "users:\n",
    "as_of: TODO             # the date the law is judged at, YYYY-MM-DD\n"
    "as_of_mode: now         # now: judged again as the law changes; fixed: judged at as_of for good\nusers:\n", 1
).replace("  reported: []\n", "  reported: [unaccented]\n", 1)


class VnLegalPack:
    id = "vn-legal"
    version = "1"
    timezone = "Asia/Ho_Chi_Minh"
    needs_as_of = True

    def case_problems(self, case, where: str, plan) -> list[Problem]:
        """as_of (the case's, else the plan's), pins after it, the same provision both required and forbidden, and the
        negative kinds."""
        problems: list[Problem] = []
        negative = case.get("negative")
        if negative is not None and negative not in NEGATIVES:
            problems.append(problem("SCH-bad-value", where, f"negative: one of {', '.join(NEGATIVES)}"))
        given = case.get("as_of")
        as_of = as_date(given)
        if given is not None and as_of is None:
            problems.append(problem("SCH-bad-value", where, "as_of: a date, YYYY-MM-DD"))
        if given is None:
            as_of = plan.as_of if plan is not None else None
            if as_of is None:
                problems.append(problem("VN-as-of-missing", where))
        expected = case.get("expected")
        evidence = expected.get("evidence") if isinstance(expected, dict) else None
        if not isinstance(evidence, dict):
            return problems
        parsed: dict[str, list[Ref]] = {}
        for role in ("required", "acceptable", "forbidden"):
            parsed[role] = []
            for ref in evidence.get(role) or [] if isinstance(evidence.get(role) or [], list) else []:
                try:
                    parsed[role].append(self.parse_ref(ref))
                except RefError:
                    pass                                   # the model reports it
        claimed = parsed["required"] + parsed["acceptable"]
        for ref in claimed:
            if as_of is not None and ref.pin is not None and ref.pin > as_of:
                problems.append(problem("VN-pin-after-as-of", where, f"{ref} took effect after as_of {as_of}"))
        for forbidden in parsed["forbidden"]:
            for ref in claimed:
                if (ref.doc, ref.path) == (forbidden.doc, forbidden.path) and forbidden.pin in (None, ref.pin):
                    problems.append(problem("VN-required-forbidden-overlap", where, f"{ref} is also forbidden"))
        return problems

    def plan_skeleton(self) -> str:
        return SKELETON

    def masker(self, hide: Sequence[str] = ()) -> Masker:
        return Masker(DETECTORS, protect=PROTECT, allow=ALLOW, hide=hide, prepare=prepare)

    def fold(self, text: str) -> str:
        text = normalize_text(text or "")
        out, at = [], 0
        for match in find_document_numbers(text):
            out += [text[at:match.start], match.canonical]
            at = match.end
        out.append(text[at:])
        return fold("".join(out).translate(_CYRILLIC))

    def unaccented(self, text: str) -> bool:
        """Typed without Vietnamese marks: three words or more, and no marked letter or đ."""
        return len(_WORDS.findall(text or "")) >= 3 and not any(ch in _MARKED for ch in text)

    def unaccent(self, text: str) -> str:
        """`text` as typed without Vietnamese marks: the marks dropped and đ written d, case and punctuation kept."""
        return strip_marks(text)

    def parse_ref(self, ref: str) -> Ref:
        if not isinstance(ref, str) or not ref.strip():
            raise RefError(f"an empty reference: {_GRAMMAR}", "VN-ref-grammar")
        body, pin = split_pin(ref, "VN-ref-grammar")
        doc, hashed, path = body.partition("#")
        try:
            if hashed:
                ProvisionPath.parse(path)
        except IdError:
            raise RefError(f"{ref} has no provision path a law has (d5, d5.k2, d5.k2.a, pl1.d3): {_GRAMMAR}",
                           "VN-ref-grammar") from None
        canonical = canonicalize(doc)
        try:
            DocumentId.parse(doc)
        except IdError:
            if canonical is None:
                raise RefError(f"{ref} isn't a provision reference: {_GRAMMAR}", "VN-ref-grammar") from None
        if canonical is not None and canonical != doc:
            written = canonical + (f"#{path}" if hashed else "") + (f"@{pin.isoformat()}" if pin else "")
            raise RefError(f"{ref} isn't canonical: write {written}", "VN-not-canonical")
        return Ref(doc, path if hashed else None, pin)

    def refs_in_text(self, text: str) -> list[str]:
        """The numbered citations in `text`, canonical, each once, in text order: a document alone, or with the Điều,
        Khoản and Điểm said right before it."""
        found: list[str] = []
        for match in _CITATION.finditer(normalize_text(text or "")):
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
            try:
                path = str(ProvisionPath.parse(".".join(parts))) if parts else ""
            except IdError:
                path = ""
            ref = f"{doc}#{path}" if path else doc
            if ref not in found:
                found.append(ref)
        return found

    def cluster_key(self, ref: str) -> str:
        """The article a reference belongs to (its annex and Điều), or its document when it names no article."""
        body = ref.partition("@")[0]
        doc, hashed, path = body.partition("#")
        if not hashed:
            return doc
        try:
            parsed = ProvisionPath.parse(path)
        except IdError:
            return body
        parts = ([f"pl{parsed.annex}"] if parsed.annex is not None else []) + \
            ([f"d{parsed.article}"] if parsed.article is not None else [])
        return f"{doc}#{'.'.join(parts)}" if parts else doc


PACK = VnLegalPack()
