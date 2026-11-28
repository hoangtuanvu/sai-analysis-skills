"""Personal data by its shape, beyond e-mail addresses and phone numbers, and by the key it sits beside.

The shapes: a Vietnamese licence plate (30A-123.45, 29-B1 123.45), a passport number (a letter and seven or eight digits), an
IPv4 or IPv6 address, a MAC address, a pair of coordinates, a date of birth beside its label (`ngày sinh: 15/08/1990`), an
address after its label, and a phone number said in words ("không chín một hai ba bốn năm sáu bảy tám"). Each is found by a
bounded pattern, and a text that only looks a little like one (a version, a time, `a::b`, `127.0.0.1`, a ratio of two
decimals) is left as it is.

The keys: a value beside a key that names personal data is personal whatever its shape (`customer_name`, `ho_ten`, `address`,
`dob`, `phone`, `cccd`, `passport`): `personal_key` says which kind. A plain `name` is a person's where it sits in a message
(a participant's `name`, beside `role`) or among personal keys, and a tool's name or a product's nowhere else.

This module imports nothing from the engine."""
from __future__ import annotations

import bisect
import re
import unicodedata
from collections.abc import Mapping
from functools import lru_cache

# ---- by shape -------------------------------------------------------------------------------------------------------------

_PLATE = re.compile(
    r"(?<![A-Za-z0-9])(?:\d{2}[A-Z]{1,2}[- ]?\d{3}[. \-]?\d{2}|\d{2}[A-Z]{1,2}[- ]\d{4,5}"
    r"|\d{2}[- ]?[A-Z]\d[- ]?\d{3}[. \-]?\d{2}|\d{2}[A-Z]\d[- ]?\d{5})(?![A-Za-z0-9])")
_PASSPORT = re.compile(r"(?<![A-Za-z0-9])[A-Z]\d{7,8}(?![A-Za-z0-9])")
_IPV4 = re.compile(r"(?<![\w.])(?<!==)(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
                   r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![\w.])")
_IPV6_FULL = re.compile(r"(?<![0-9A-Za-z:])(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}(?![0-9A-Za-z:])")
_IPV6_SHORT = re.compile(r"(?<![0-9A-Za-z:])(?:[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{1,4}){0,6})?::"
                         r"(?:[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{1,4}){0,6})?(?![0-9A-Za-z:])")
_ID = re.compile(r"(?<![0-9A-Za-z])(?:[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
                 r"|(?=[0-9]*[a-fA-F])[0-9a-fA-F]{16,})(?![0-9A-Za-z])")
_VERSION = re.compile(r"(?i)(?:version|ver|release|build|python|node|numpy|v)\s{0,3}$")
_MAC = re.compile(r"(?<![0-9A-Za-z:\-])(?:[0-9A-Fa-f]{2}[:\-]){5}[0-9A-Fa-f]{2}(?![0-9A-Za-z:\-])")
_GPS = re.compile(r"(?<![\d.])-?(?:[0-8]?\d|90)\.\d{4,}\s{0,3}[,;]\s{0,3}-?(?:1[0-7]\d|\d{1,2})\.\d{4,}(?![\d.])")
_BORN = re.compile(r"(?i)(?:\bdob\b|\bd\.o\.b\b|date of birth|birth ?date|birthday|\bborn(?: on)?\b|ngày sinh|ngay sinh"
                   r"|sinh ngày|sinh năm|sinh nam)[ \t]{0,3}[:=\-]?[ \t]{0,3}"
                   r"(?P<d>\d{1,4}[/\-.]\d{1,2}[/\-.]\d{1,4}|\d{1,2}[ /]+(?:[A-Za-z]{3,9})[ ,/]+\d{4}|(?<!\d)\d{4}(?!\d))")
_ADDRESS = re.compile(r"(?i)(?<![\w.])(?:address|địa chỉ|dia chi|ship(?:ping)? to|deliver(?:y)? to)"
                      r"[\"']?[ \t]{0,3}[:=][ \t]{0,3}"
                      r"(?:\"(?P<q>[^\"\r\n]{3,160})\"|'(?P<s>[^'\r\n]{3,160})'|(?P<v>[^\r\n]{3,160}))")
_SHIP = re.compile(r"(?i)(?<![\w.])(?:ship(?:ping)? to|deliver(?:y)? to|send(?:ing)? to)[ \t]{1,3}(?P<w>\d[^\r\n]{2,160})")
_NEXT = re.compile(r"[;|]|\s[\w.\-]{1,30}=")             # where an address in a line of pairs ends: the next pair
_CODE = re.compile(r"[\[\]{}<>]")                          # an address has none; code that holds the word has
_DIGIT_WORDS = frozenset({
    "zero", "oh", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "không", "khong", "một", "mot", "hai", "ba", "bốn", "bon", "tư", "năm", "nam", "sáu", "sau", "bảy", "bay", "tám", "tam",
    "chín", "chin"})
_WORD = re.compile(r"[^\W\d_]+|\d")
MIN_DIGIT_WORDS = 8                              # a phone number said in words: nothing shorter is read as one


def _digit_words(text: str) -> list[tuple[int, int]]:
    """Runs of eight or more digit words and digits with at least one word among them (`không chín 1 hai ba bốn năm sáu
    bảy 8`): a phone number said aloud. A run of digits alone is the number finder's."""
    spans: list[tuple[int, int]] = []
    run: list[tuple[int, int]] = []
    words = 0
    previous_end = -1

    def flush() -> None:
        if len(run) >= MIN_DIGIT_WORDS and words:
            spans.append((run[0][0], run[-1][1]))

    for found in _WORD.finditer(text):
        word = found.group().lower()
        glued = not word.isdigit() and ((found.start() > 0 and text[found.start() - 1].isalnum())
                                        or (found.end() < len(text) and text[found.end()].isalnum()))
        if (word in _DIGIT_WORDS or word.isdigit()) and not glued:
            if run and text[previous_end:found.start()].strip(" \t,.-") != "":
                flush()
                run, words = [], 0
            run.append(found.span())
            words += 0 if word.isdigit() else 1
            previous_end = found.end()
        else:
            flush()
            run, words, previous_end = [], 0, -1
    flush()
    return spans


def _ipv6(text: str) -> list[tuple[int, int]]:
    spans = [found.span() for found in _IPV6_FULL.finditer(text)]
    for found in _IPV6_SHORT.finditer(text):
        token = found.group()
        if token in ("::", "::1") or len(token.replace(":", "")) < 3 or not any(ch.isdigit() for ch in token):
            continue
        spans.append(found.span())
    return spans


def _plain_ip(token: str) -> bool:
    return token in ("0.0.0.0", "255.255.255.255") or token.startswith("127.")


def _addresses(text: str) -> list[tuple[int, int]]:
    """What stands after a label of an address (`Address: 12 Láng Hạ, Hà Nội`, `ship to 12 Láng Hạ`), where it is written
    like one: a number or a comma in it, and no bracket (`address: str) -> bool:` and `address = a[2:]` are code)."""
    spans = []
    for found in [*_ADDRESS.finditer(text), *_SHIP.finditer(text)]:
        group = next(name for name in ("q", "s", "v", "w") if found.groupdict().get(name) is not None)
        start, value = found.start(group), found.group(group)
        if group in ("v", "w"):
            end = _NEXT.search(value)
            value = value[:end.start()] if end else value
        value = value.rstrip()
        if len(value) >= 3 and _CODE.search(value) is None and any(ch.isdigit() or ch == "," for ch in value):
            spans.append((start, start + len(value)))
    return spans


def _not_ids(text: str, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """`spans` without those inside an id (a UUID, a long hexadecimal run: letters and digits that only look like a
    plate)."""
    ids = [found.span() for found in _ID.finditer(text)]
    if not ids:
        return spans
    starts = [a for a, _ in ids]
    kept = []
    for a, b in spans:
        at = bisect.bisect_right(starts, a) - 1
        if at < 0 or b > ids[at][1]:
            kept.append((a, b))
    return kept


def scan(text: str) -> list[tuple[int, int]]:
    """The (start, end) of each personal shape in `text`."""
    spans: list[tuple[int, int]] = []
    if any(ch.isdigit() for ch in text):
        shapes = [found.span() for found in _PLATE.finditer(text)]
        shapes += [found.span() for found in _PASSPORT.finditer(text)]
        shapes += [found.span() for found in _MAC.finditer(text)]
        shapes += [found.span() for found in _GPS.finditer(text)]
        shapes += [found.span() for found in _IPV4.finditer(text)
                   if not _plain_ip(found.group()) and not _VERSION.search(text[max(0, found.start() - 12):found.start()])]
        if ":" in text:
            shapes += _ipv6(text)
        spans += _not_ids(text, shapes)
        for found in _BORN.finditer(text):
            spans.append(found.span("d"))
    spans += _addresses(text)
    spans += _digit_words(text)
    return spans


# ---- by key -----------------------------------------------------------------------------------------------------------

_NAMES = frozenset({"fullname", "firstname", "lastname", "givenname", "familyname", "surname", "customername", "clientname",
                    "username", "displayname", "contactname", "recipientname", "sendername", "patientname", "hoten",
                    "hovaten", "tenkhachhang", "nguoinhan", "nguoigui", "legalname", "maidenname", "nickname"})
_OTHER = frozenset({"address", "streetaddress", "homeaddress", "shippingaddress", "billingaddress", "mailingaddress",
                    "diachi", "dob", "dateofbirth", "birthdate", "birthday", "ngaysinh", "namsinh", "phone", "phonenumber",
                    "mobile", "mobilenumber", "telephone", "tel", "sdt", "msisdn", "dienthoai", "sodienthoai", "email",
                    "emailaddress", "mail", "cccd", "cmnd", "passport", "passportnumber", "passportno", "ssn", "nationalid",
                    "idnumber", "taxid", "taxcode", "mst", "masothue", "bhxh", "licenseplate", "plate", "bienso", "iban",
                    "cardnumber", "accountnumber", "bankaccount", "stk", "ipaddress", "gps", "latlng"})
_SIBLINGS = _OTHER | {"age", "gender", "sex", "nationality"}


@lru_cache(maxsize=8192)
def _letters(key: str) -> str:
    folded = unicodedata.normalize("NFKD", key)
    folded = "".join(ch for ch in folded if unicodedata.category(ch) != "Mn").casefold().replace("đ", "d")
    return "".join(ch for ch in folded if "a" <= ch <= "z")


def personal_key(key: str, mapping: Mapping | None = None) -> str | None:
    """"name" where `key` names a person (customer_name, ho_ten, a participant's `name`), "pii" where it names other personal
    data (address, dob, phone, cccd, passport…), None otherwise. A plain `name` is a person's only where the mapping is a
    message (it has a `role`) or holds personal keys."""
    letters = _letters(key)
    if letters in _NAMES:
        return "name"
    if letters in _OTHER:
        return "pii"
    if letters == "name" and mapping is not None:
        if any(isinstance(other, str) and other.lower() == "role" for other in mapping):
            return "name"
        if any(isinstance(other, str) and other != key and _letters(other) in _SIBLINGS for other in mapping):
            return "name"
    return None
