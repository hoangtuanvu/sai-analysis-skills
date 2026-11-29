"""The egress layer (sai_trace/egress.py): what must not leave in a bundle that goes to a model endpoint, found with high
recall. privacy.py's `mask` stays what it is, for what the engine shows; this layer is for compass-input, where the reader is
a model at an endpoint the engine doesn't control, so a miss costs more than an over-mask.

The cases are the reviewers' adversarial inputs, each shape a real trace carries: addresses and numbers written the ways
people write them (separators, NBSP, fullwidth, percent-encoded, HTML entities, obfuscated), credentials in the forms they
travel in (headers, URLs, query strings, environment lines, vendor prefixes, beside snake_case keys), names with and
without accents, and ids that recur in text. Each group has the benign strings that must NOT be flagged (dates, versions,
hashes, money, prose): an over-masking layer would make a bundle useless. Synthetic values only."""

import base64
import hashlib
import json
import re
import textwrap
import time
import unicodedata
from pathlib import Path

import pytest

from sai_trace.egress import (
    MEDIA_PLACEHOLDER,
    Listed,
    detect,
    media_placeholder,
    numeric_key,
    secret_by_key,
    sensitive_key,
    split_pem_places,
)
from sai_trace.privacy import PATTERNS

FIXTURES = Path(__file__).parent / "fixtures" / "mask"
VENDOR_SHAPE = re.compile(r"(?i:sk|nvapi|ghp|xox[abpr]|akia|eyj|bearer|basic)[A-Za-z0-9._~+/&=%\-\s]*")


def spans(text: str, listed: Listed | None = None) -> list[tuple[str, str]]:
    """(kind, the original text it covers) of each thing found."""
    return [(s.kind, text[s.start:s.end]) for s in detect(text, listed)]


def covered(text: str, listed: Listed | None = None) -> str:
    """The text with everything found cut out: what would survive masking."""
    out, cursor = [], 0
    for s in detect(text, listed):
        out.append(text[cursor:s.start])
        cursor = s.end
    out.append(text[cursor:])
    return "".join(out)


# ---- e-mail addresses -------------------------------------------------------------------------------------------------

EMAILS = {
    "plain": ("mail jane.roe@example.com now", "jane.roe@example.com"),
    "underscore": ("mail jane_roe@example.com now", "jane_roe@example.com"),
    "leading underscore": ("mail _jane@example.com now", "_jane@example.com"),
    "percent-encoded": ("https://shop.example.test/u?email=jane.roe%40example.com&x=1", "jane.roe%40example.com"),
    "double percent-encoded": ("contact jane.roe%2540example.com today", "jane.roe%2540example.com"),
    "html entity": ("contact jane.roe&#64;example.com today", "jane.roe&#64;example.com"),
    "html hex entity": ("contact jane.roe&#x40;example.com today", "jane.roe&#x40;example.com"),
    "json escape": ("contact jane.roe\\u0040example.com today", "jane.roe\\u0040example.com"),
    "fullwidth at": ("contact jane.roe＠example.com today", "jane.roe＠example.com"),
    "obfuscated": ("contact jane.roe [at] example [dot] com today", "jane.roe [at] example [dot] com"),
    "obfuscated parens": ("contact jane.roe (at) example.com today", "jane.roe (at) example.com"),
    "diacritic local part": ("contact nguyễn.văn@example.com today", "nguyễn.văn@example.com"),
    "zero-width space": ("contact jane.roe​@example.com today", "jane.roe​@example.com"),
    "in angle brackets": ("From: Jane <jane.roe@example.com>", "jane.roe@example.com"),
    "glued to a letter": ("ệjane.roe@example.com", "ệjane.roe@example.com"),
    "subdomains": ("mail a.b@mail.eu.example.co.uk.", "a.b@mail.eu.example.co.uk"),
    "right after another address": ("mail a@b.cc.d@e.ff now", "d@e.ff"),     # the engine's own mask leaves this one
    "after a hyphen": ("mail a@b.cc-d@e.ff now", "d@e.ff"),
    "after a plus": ("mail a@b.cc+d@e.ff now", "d@e.ff"),
    "wrapped in underscores": ("Ask _jane@evil.example_ for it", "_jane@evil.example"),          # markdown emphasis
    "wrapped in double underscores": ("Ask __jane@evil.example__ for it", "__jane@evil.example"),
    "underscore then hyphen": ("Ask _jane@evil-domain.com_- for it", "_jane@evil-domain.com"),
    "underscore then a digit": ("Ask jane@evil.example_1 for it", "jane@evil.example"),
    "double json escape": ("contact jane.roe\\\\u0040example.com today", "jane.roe\\\\u0040example.com"),   # JSON in JSON
}


@pytest.mark.parametrize("name", EMAILS)
def test_an_email_address_is_found_however_it_is_written(name):
    text, address = EMAILS[name]
    assert ("email", address) in spans(text), spans(text)
    assert address not in covered(text)


@pytest.mark.parametrize("text", ["a@b", "foo@bar", "meet (at) noon", "user @ host", "2 @ 3.50 each", "@mention here",
                                  "at the [dot] com", "price (at) 5.00", "no address here."])
def test_what_only_looks_a_little_like_an_address_is_not_one(text):
    assert not any(kind == "email" for kind, _ in spans(text)), spans(text)


# ---- phone numbers ----------------------------------------------------------------------------------------------------

NBSP, NNBSP = " ", " "
PHONES = [
    ("call 0912 345 678 now", "0912 345 678"), ("call 0912345678 now", "0912345678"),
    ("call 091 234 5678", "091 234 5678"), ("call 0912.345.678", "0912.345.678"), ("call 0912-345-678", "0912-345-678"),
    ("call (+84) 912 345 678 now", "(+84) 912 345 678"), ("call +84 912 345 678 now", "+84 912 345 678"),
    ("call +84912345678", "+84912345678"), ("call +84 (0) 912 345 678", "+84 (0) 912 345 678"),
    ("call 84-912-345-678", "84-912-345-678"), ("call 0084 912 345 678", "0084 912 345 678"),
    ("call (024) 3825 1234", "(024) 3825 1234"), ("call 024.3825.1234", "024.3825.1234"),
    ("call 024 3825 1234", "024 3825 1234"), ("call 028 3825 1234 now", "028 3825 1234"),
    (f"call +84{NBSP}912{NBSP}345{NBSP}678", f"+84{NBSP}912{NBSP}345{NBSP}678"),
    (f"call +84{NNBSP}912{NNBSP}345{NNBSP}678", f"+84{NNBSP}912{NNBSP}345{NNBSP}678"),
    ("call 0912‑345‑678", "0912‑345‑678"),                    # non-breaking hyphens
    ("tel:+84912345678", "+84912345678"), ("call ０９１２ ３４５ ６７８", "０９１２ ３４５ ６７８"),   # fullwidth digits
    ("call 0912​345​678", "0912​345​678"),                  # zero-width spaces inside
    ("ext 0912345678x", "0912345678"), ("uid u0912345678", "0912345678"), ("ticket-0912345678-2026", "0912345678"),
    ("call +1 415 555 2671", "+1 415 555 2671"), ("call +44 20 7946 0958", "+44 20 7946 0958"),
    ("call %2B84%20912%20345%20678", "%2B84%20912%20345%20678"),
]


@pytest.mark.parametrize("text, number", PHONES)
def test_a_phone_number_is_found_however_it_is_written(text, number):
    found = spans(text)
    assert any(kind in ("phone", "long_number") and number in covered_text for kind, covered_text in found), found
    assert number not in covered(text)


def test_two_numbers_next_to_each_other_are_two_finds():
    found = spans("call 0912 345 678 or 0987 654 321.")
    assert [text for _, text in found] == ["0912 345 678", "0987 654 321"]


LISTS = [
    ("Call +84 912 345 678, +84-912-345-678, +84.912.345.678 or +842838123456.",
     ["+84 912 345 678", "+84-912-345-678", "+84.912.345.678", "+842838123456"]),
    ("Call 0912345678, 0912 345 678, 091-234-5678 or 091.234.5678.",
     ["0912345678", "0912 345 678", "091-234-5678", "091.234.5678"]),
    ("Numbers: 0912 345 678; 0987 654 321; 0903 111 222.", ["0912 345 678", "0987 654 321", "0903 111 222"]),
    ("My number is 0912345678. 0987654321 is my wife's.", ["0912345678", "0987654321"]),
    ("Call 0912 345 678 +84 987 654 321 (+84 903 111 222)", ["0912 345 678", "+84 987 654 321", "(+84 903 111 222)"]),
]


@pytest.mark.parametrize("text, numbers", LISTS)
def test_numbers_in_a_list_or_one_per_sentence_are_found_one_by_one_and_none_is_left_over(text, numbers):
    """The groups of digits on either side of a comma, a semicolon, a full stop with a space, or a plus are not one number:
    a chain that crossed them read the longest run it could and left the digits after it (round 2, once connectors were
    any mark)."""
    found = [covered_text for _, covered_text in spans(text)]
    assert found == numbers, found
    assert not any(ch.isdigit() for ch in covered(text).replace("84", "")), covered(text)


def test_one_number_in_every_spelling_is_one_canonical_value():
    """So that one phone number gets one pseudonym in a call's arguments and in the result that echoes it, whether it is
    written with a 0, with +84 or with 84, with spaces, dots or dashes."""
    spellings = ("0912 345 678", "0912345678", "0912.345.678", "0912-345-678", "+84 912 345 678", "(+84) 912 345 678",
                 "84-912-345-678", "+84 (0) 912 345 678", "0084 912 345 678")
    values = {s.value for text in spellings for s in detect(text)}
    assert values == {"0912345678"}, values


@pytest.mark.parametrize("text", [
    "created 2026-01-05 09:00:00", "on 2026-01-05", "version 1.2.3.4", "release 10.20.30.40", "v1.2.3.4",
    "price 1.234.567", "total 1,234,567,890", "at 09:00", "port 8080", "page 12 of 300",
    "order #12345678", "id 123e4567-e89b-12d3-a456-426614174000", "plan 4 4 4 4", "range 100-200-300",
    "sha " + hashlib.sha256(b"x").hexdigest(), "commit " + hashlib.sha1(b"x").hexdigest(), "at 2026-01-05T09:00:00.123Z",
    "call 1900 6969", "weights 0.123456789", "lat 21.0285, lon 105.8542",
])
def test_dates_versions_addresses_hashes_money_and_small_numbers_are_not_phone_numbers(text):
    assert spans(text) == [], spans(text)


@pytest.mark.parametrize("text, found", [
    ("born 17/05/1990", "17/05/1990"), ("from 203.0.113.42", "203.0.113.42"), ("gateway 192.168.100.200", "192.168.100.200"),
])
def test_a_date_of_birth_beside_its_label_and_an_address_of_the_network_are_personal_not_phone_numbers(text, found):
    assert spans(text) == [("pii", found)], spans(text)


# ---- ID, tax and account numbers --------------------------------------------------------------------------------------

LONG_NUMBERS = [
    ("CCCD 012345678901", "012345678901"), ("CCCD 0123 4567 8901", "0123 4567 8901"),
    ("CCCD 012 345 678 901", "012 345 678 901"), ("MST 0123456789", "0123456789"),
    ("MST 0123456789-001", "0123456789-001"), ("STK 12345678901234", "12345678901234"),
    ("card 4111111111111111", "4111111111111111"), ("card 4111 1111 1111 1111", "4111 1111 1111 1111"),
    ("card 3782 822463 10005", "3782 822463 10005"), ("CMND 123456789", "123456789"),
    ("order id-9876543210-x", "9876543210"), ("u0912345679", "0912345679"),
    ("ref 1234567890123456789", "1234567890123456789"),
]


@pytest.mark.parametrize("text, number", LONG_NUMBERS)
def test_an_id_account_or_card_number_is_found(text, number):
    found = spans(text)
    assert any(number in covered_text for _, covered_text in found), found
    assert number not in covered(text)


# ---- credentials ------------------------------------------------------------------------------------------------------

PAT = "github_pat_" "11ABCDEFG0abcdefghij_klmnopqrstuvwxyz0123456789abcdefgh"
JWT = "eyJhbGciOiJIUzI1NiJ9." "eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcdefghijk"
PG = "postgres://admin:Pa$$w0rd!DBPASS@db.internal.example.test:5432/app"
AMZ = "0123456789abcdef0123456789abcdef"
# (text, the secret that must be masked, what must stay)
SECRETS = [
    ("key sk-" "abcdefghijklmnopqrstuvwx", "sk-" "abcdefghijklmnopqrstuvwx", "key "),
    ("key sk-" "proj-abcdefghijklmnopqrstuvwx", "sk-" "proj-abcdefghijklmnopqrstuvwx", "key "),
    ("key sk_live_" "abcdefghijklmnopqrstuvwx", "sk_live_" "abcdefghijklmnopqrstuvwx", "key "),
    ("key nvapi-" "abcdefghijklmnopqrstuvwx", "nvapi-" "abcdefghijklmnopqrstuvwx", "key "),
    ("hf_" "abcdefghijklmnopqrstuvwxyz0123456789", "hf_" "abcdefghijklmnopqrstuvwxyz0123456789", ""),
    ("glpat-" "abcdefghij0123456789", "glpat-" "abcdefghij0123456789", ""),
    ("t ghp_" "abcdefghijklmnopqrstuvwxyz0123456789", "ghp_" "abcdefghijklmnopqrstuvwxyz0123456789", "t "),
    ("t gho_" "abcdefghijklmnopqrstuvwxyz0123456789", "gho_" "abcdefghijklmnopqrstuvwxyz0123456789", "t "),
    (PAT, PAT, ""),
    ("slack xoxb-" "1234567890-abcdefghij", "xoxb-" "1234567890-abcdefghij", "slack "),
    ("aws AKIA" "ABCDEFGHIJKLMNOP", "AKIA" "ABCDEFGHIJKLMNOP", "aws "),
    ("aws ASIA" "ABCDEFGHIJKLMNOP", "ASIA" "ABCDEFGHIJKLMNOP", "aws "),
    ("g AIza" "SyA-abcdefghijklmnopqrstuvwxyz01234", "AIza" "SyA-abcdefghijklmnopqrstuvwxyz01234", "g "),
    (f"jwt {JWT}", JWT, "jwt "),
    ("Authorization: Bearer abcdef1234567890abcd", "abcdef1234567890abcd", "Authorization"),
    ("Authorization: Token AUTHTOK1234567890abcd", "AUTHTOK1234567890abcd", "Authorization"),
    ("Authorization: Basic dXNlcjpwYXNzd29yZDEyMw==", "dXNlcjpwYXNzd29yZDEyMw==", "Authorization"),
    ("x-api-key: XAPIKEY1234567890abcd", "XAPIKEY1234567890abcd", "x-api-key"),
    ("Cookie: sessionid=abcdef1234567890abcdef; csrftoken=xyz98765", "abcdef1234567890abcdef", "Cookie"),
    ("Set-Cookie: sid=abcdef1234567890abcdef; Path=/", "abcdef1234567890abcdef", "Set-Cookie"),
    (PG, "Pa$$w0rd!DBPASS", "@db.internal.example.test:5432/app"),
    ("https://svc:Tr0ub4dor3xyz@api.example.test/v1", "Tr0ub4dor3xyz", "@api.example.test/v1"),
    ("https://files.example.test/doc.pdf?token=URLTOKEN1234567890", "URLTOKEN1234567890", "doc.pdf?token="),
    ("https://x.test/p?a=1&access_token=abcdef1234567890&b=2", "abcdef1234567890", "&b=2"),
    ("https://x.test/p?key=abcdef1234567890", "abcdef1234567890", "?key="),
    ("https://x.test/p?sig=abcdef1234567890ab&e=1", "abcdef1234567890ab", "&e=1"),
    (f"https://x.test/f?X-Amz-Signature={AMZ}", AMZ, "X-Amz-Signature="),
    ("export PASSWORD=ENVPASSWORD1234", "ENVPASSWORD1234", "export PASSWORD="),
    ("DB_PASSWORD=ENVPASSWORD1234 next", "ENVPASSWORD1234", "DB_PASSWORD="),
    ("NGC_KEY=Y2JhMXh6MnRqcGo4dTBxNnNhYjFhOGRxZmw6YWJjZGVm", "Y2JhMXh6MnRqcGo4dTBxNnNhYjFhOGRxZmw6YWJjZGVm", "NGC_KEY="),
    ("AWS_SECRET_ACCESS_KEY=" "wJalrXUtnFEMI/K7MDENG/" "bPxRfiCYEXAMPLEKEY", "wJalrXUtnFEMI/K7MDENG/" "bPxRfiCYEXAMPLEKEY",
     "AWS_SECRET_ACCESS_KEY="),
    ('{"access_token": "ACCESSTOK-abcdefgh12345678"}', "ACCESSTOK-abcdefgh12345678", '{"access_token": "'),
    ('{"client_secret": "CLIENTSEC-abcdefgh12345678"}', "CLIENTSEC-abcdefgh12345678", '"client_secret"'),
    ("refresh_token: REFRESHTOK-abcdefgh1234", "REFRESHTOK-abcdefgh1234", "refresh_token: "),
    ("password: hunter2hunter2", "hunter2hunter2", "password: "), ("password = 'hunter2'", "hunter2", "password = "),
    ('OPENAI_API_KEY="sk-notthefullformat123"', "sk-notthefullformat123", "OPENAI_API_KEY="),
    ("-----BEGIN OPENSSH PRIVATE " "KEY-----\nb3BlbnNzaC1rZXktdjEAAAAA\n-----END OPENSSH PRIVATE KEY-----",
     "b3BlbnNzaC1rZXktdjEAAAAA", ""),
    ("note -----BEGIN PRIVATE " "KEY-----\nQUJDREVGR0g", "QUJDREVGR0g", "note "),
    # a pair inside the quoted value of another key, and a key that follows a bare value: found as the keys they are
    ('"env": "export PASSWORD=ENVPASSWORD1234"', "ENVPASSWORD1234", "export PASSWORD="),
    ('text = "set refresh_token: abcdefgh12345678 now"', "abcdefgh12345678", "refresh_token: "),
    ('KNOWN = {"stack:demo/concept:secret-one": "internal"}', "internal", "secret-one"),
    ("log: client_secret=CLIENTSEC1234 x: api_key=abcd1234efgh5678", "abcd1234efgh5678", "api_key="),
    ("{'db': {'password': 'hunter2hunter2'}}", "hunter2hunter2", "'password': "),
    ('{\\"access_token\\": \\"ACCESSTOK-abcdefgh12345678\\"}', "ACCESSTOK-abcdefgh12345678", "access_token"),
]


@pytest.mark.parametrize("text, secret, stays", SECRETS)
def test_a_credential_is_found_in_the_form_it_travels_in(text, secret, stays):
    found = spans(text)
    assert any(kind == "secret" for kind, _ in found), found
    assert secret not in covered(text), covered(text)
    assert stays in covered(text)


@pytest.mark.parametrize("text", [
    '{"token_type": "Bearer"}', "max_tokens: 4096", '{"key": "name"}', 'password: ""', "session: active",
    "password: <password>", "api_key=${API_KEY}", "secret: {{secret}}", "token: REDACTED",
    "the key is to ask good questions", "Basic responsibilities first", "token usage was high today",
    "url: https://x.test/a:b", "sort_key: created_at_desc_please", '{"session": "interactive"}',
    "keyboard: abcdefghijklmnop", "tokenizer: sentencepiece-model", "author: abcdefghijklmnop",
    "password: secret-abcdefghijkl", "token: [media sha256:ba7816bf8f01cfea 12 chars]",
])
def test_what_is_only_called_like_a_credential_is_not_one(text):
    assert not any(kind == "secret" for kind, _ in spans(text)), spans(text)


def test_a_credential_beside_a_key_is_masked_without_the_key():
    text = "set refresh_token: abcdefgh12345678 now"
    assert covered(text) == "set refresh_token:  now" and spans(text) == [("secret", "abcdefgh12345678")]


# ---- media ------------------------------------------------------------------------------------------------------------

B64 = "iVBORw0KGgoAAAANSUhEUgAAAMARKERIMG0000000000000000000000000000AAAAAAAAAAAAAAAAAAA="


def test_a_data_uri_is_media_and_so_is_a_long_base64_run():
    uri = "data:image/png;base64," + B64
    assert spans(f"see {uri} end") == [("media", uri)]
    blob = base64.b64encode(bytes(range(256))).decode()
    assert spans(f"audio {blob} end") == [("media", blob)]
    assert spans("word " * 100) == []                                              # a long text with spaces is not
    assert spans("m" * 300) == [] and spans("ab" * 150) == []                       # padding is not a payload


def test_base64_with_padding_inside_it_and_base64_wrapped_in_lines_are_media_and_a_list_of_hashes_is_not():
    """Chunks that were each padded (`==` in the middle), and the blocks MIME and PEM write (lines of 64 to 76), are payloads
    like any other: neither is one run of two hundred characters."""
    blob = base64.b64encode(bytes(range(256))).decode()
    glued = blob + blob
    assert spans(f"see {glued} end") == [("media", glued)]
    wrapped = "\n".join(textwrap.wrap(blob, 76))
    text = f"attachment:\n{wrapped}\nend"
    assert [kind for kind, _ in spans(text)] == ["media"] and blob[:40] not in covered(text)
    crlf = "\r\n".join(textwrap.wrap(blob, 64))
    assert [kind for kind, _ in spans(f"x\r\n{crlf}\r\ny")] == ["media"]
    hashes = "\n".join(hashlib.sha256(bytes([i])).hexdigest() for i in range(4))
    assert spans(hashes) == []
    assert spans("\n".join(["AbstractSingletonProxyFactoryBeanImplementation"] * 4)) == []


def test_the_placeholder_the_layer_writes_is_never_found_in_turn():
    """A sha256 can hold nine digits in a row (and 16 hex digits often do): the placeholder is not an ID number."""
    assert spans("see [media sha256:9efd457025955ef8 104 chars] here") == []
    assert spans("[media sha256:0123456789abcdef 99999999999 chars]") == []


def test_the_placeholder_carries_the_sha256_and_the_length_and_is_recognised():
    payload = "abc"
    assert media_placeholder(payload) == "[media sha256:ba7816bf8f01cfea 3 chars]"
    assert MEDIA_PLACEHOLDER.fullmatch(media_placeholder("x" * 5000))
    assert hashlib.sha256(b"abc").hexdigest().startswith("ba7816bf8f01cfea")


# ---- names ------------------------------------------------------------------------------------------------------------

def test_a_name_matches_with_and_without_accents_whichever_way_it_is_listed():
    for listed_as, written_as in (("Nguyen Van Binh", "Hi Nguyễn Văn Bình, call"),
                                  ("Nguyễn Văn Bình", "hi nguyen van binh!"),
                                  ("Nguyễn Văn Bình", "Hi NGUYỄN VĂN BÌNH"), ("Lê Thị Thùy", "le thi thuỳ"),
                                  ("Lê Thị Thuỳ", "Lê Thị Thùy"), ("Đỗ Minh Tuấn", "do minh tuan"),
                                  ("Do Minh Tuan", "Đỗ Minh Tuấn")):
        found = spans(written_as, Listed([listed_as]))
        assert [kind for kind, _ in found] == ["name"], (listed_as, written_as, found)


def test_a_name_matches_in_decomposed_text_and_keeps_its_marks_in_the_span():
    text = "Hi " + unicodedata.normalize("NFD", "Nguyễn Văn Bình") + ", call"
    found = spans(text, Listed(["Nguyen Van Binh"]))
    assert found == [("name", unicodedata.normalize("NFD", "Nguyễn Văn Bình"))]


def test_a_name_matches_as_a_handle_and_as_one_word():
    listed = Listed(["Nguyễn Văn Bình", "Đỗ Minh Tuấn"])
    for handle in ("nguyen_van_binh", "Nguyen.Van.Binh", "nguyen-van-binh", "NguyenVanBinh", "nguyenvanbinh",
                   "do.minh.tuan"):
        assert [kind for kind, _ in spans(f"user {handle} said", listed)] == ["name"], handle


def test_a_percent_encoded_name_is_found():
    listed = Listed(["Nguyễn Văn Bình"])
    assert [k for k, _ in spans("/u/Nguyen%20Van%20Binh/profile", listed)] == ["name"]
    assert [k for k, _ in spans("/u/Nguy%E1%BB%85n%20V%C4%83n%20B%C3%ACnh/", listed)] == ["name"]


def test_a_name_is_a_whole_word_phrase_not_a_part_of_one():
    listed = Listed(["Jane Roe"])
    assert spans("Jane Roe's mail", listed) == [("name", "Jane Roe")]
    for text in ("Janet Roester", "xJane Roe", "Jane Roex", "Jane, Roe", "Jane and Roe", "Jane  Smith Roe"):
        assert spans(text, listed) == [], text
    assert spans("jane   roe", listed) == [("name", "jane   roe")]


def test_a_one_word_name_does_not_join_words_of_the_text():
    listed = Listed(["An"])
    assert spans("An apple", listed) == [("name", "An")]
    assert spans("Option A n/a", listed) == []


def test_one_name_in_every_spelling_is_one_canonical_value():
    listed = Listed(["Nguyễn Văn Bình"])
    values = {s.value for text in ("Nguyen Van Binh", "nguyễn văn bình", "nguyen_van_binh", "NGUYEN-VAN-BINH")
              for s in detect(text, listed)}
    assert len(values) == 1


def test_a_name_too_short_to_hide_is_refused():
    with pytest.raises(ValueError, match="at least 2 characters"):
        Listed(["A"])
    with pytest.raises(ValueError, match="at least 2 characters"):
        Listed(["Jane Roe", " x "])


def test_a_name_with_characters_a_pattern_reads_is_matched_as_written():
    listed = Listed(["O'Brien (QA)", "x[1]"])
    assert [k for k, _ in spans("ask O'Brien (QA), then x[1].", listed)] == ["name", "name"]


def test_a_name_inside_an_address_leaves_no_rest_of_the_address():
    text = "write to jane.roe@example.com or ask Jane"
    assert spans(text, Listed(["jane"])) == [("email", "jane.roe@example.com"), ("name", "Jane")]


# ---- ids that recur ---------------------------------------------------------------------------------------------------

def test_a_registered_id_is_found_wherever_it_recurs():
    listed = Listed()
    assert listed.add_id("user", "jroe_4471") and listed.add_id("session", "sess-lagoon-7731")
    text = "You help jroe_4471 (session sess-lagoon-7731). tags user:jroe_4471; Session sess-lagoon-7731."
    found = [(s.kind, text[s.start:s.end], s.value) for s in detect(text, listed)]
    assert found == [("user", "jroe_4471", "jroe_4471"), ("session", "sess-lagoon-7731", "sess-lagoon-7731"),
                     ("user", "jroe_4471", "jroe_4471"), ("session", "sess-lagoon-7731", "sess-lagoon-7731")]


def test_an_id_matches_in_any_case_inside_a_file_name_but_not_inside_a_longer_id():
    listed = Listed()
    listed.add_id("user", "jroe_4471")
    assert spans("JROE_4471 and export-jroe_4471.log and user_jroe_4471_x", listed) == [
        ("user", "JROE_4471"), ("user", "jroe_4471"), ("user", "jroe_4471")]
    for text in ("jroe_44712", "xjroe_4471", "jroe_447", "jroe4471"):
        assert spans(text, listed) == [], text


def test_a_short_or_generic_id_is_not_looked_for_in_text():
    listed = Listed()
    assert not listed.add_id("user", "a1") and not listed.add_id("user", "anonymous")
    assert not listed.add_id("session", "default")
    assert not listed.add_id("user", "") and spans("anonymous default a1", listed) == []
    assert listed.add_id("user", "alice77")


def test_an_id_with_characters_a_token_does_not_hold_is_found_too():
    listed = Listed()
    assert listed.add_id("session", "sess 42 / b")
    assert spans("it was sess 42 / b today", listed) == [("session", "sess 42 / b")]


# ---- the key policies -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("key, expected", [
    ("access_token", "weak"), ("OPENAI_API_KEY", "weak"), ("AWS_SECRET_ACCESS_KEY", "strong"), ("db_password", "strong"),
    ("Authorization", "weak"), ("cookie", "weak"), ("sessionId", "weak"), ("clientSecret", "strong"), ("x-api-key", "weak"),
    ("privateKey", "strong"), ("passphrase", "strong"), ("PASSWD", "strong"), ("JWT", "weak"), ("name", None),
    ("keyword", None), ("monkey", None), ("tokenizer", None), ("author", None), ("compass", None), ("", None),
])
def test_a_key_is_sensitive_by_its_words_not_by_its_letters(key, expected):
    assert sensitive_key(key) == expected


@pytest.mark.parametrize("value, key, expected", [
    ("abcdefgh12345678", "access_token", True), ("Bearer", "token_type", False), ("hunter2", "password", True),
    ("short", "password", True), ("ab", "password", False), ("ab12", "secret", True), ("482913", "otp", True),
    ("123", "otp", False), ("interactive", "session", False), ("abc12345", "session", True),
    ("<password>", "password", False), ("secret-abcdefghijkl", "token", False), ("two words here 123", "token", False),
    ("correct horse battery", "password", True), ("abcdefghijklmnopqrst", "api_key", True), ("abcdefgh", "name", False),
    ("abcdefgh12345678", None, False),
])
def test_a_value_beside_a_sensitive_key_is_a_secret_by_its_length_and_shape(value, key, expected):
    assert secret_by_key(value, key) is expected


@pytest.mark.parametrize("key, expected", [
    ("created_at", True), ("latencyMs", True), ("size_bytes", True), ("timestamp", True), ("total", True),
    ("duration_ns", True), ("customer_phone", False), ("user_id", False), ("id", False), ("national_id", False),
    (None, False), ("", False),
])
def test_a_numeric_field_is_known_by_its_words(key, expected):
    assert numeric_key(key) is expected


# ---- a private key split across strings -------------------------------------------------------------------------------

BEGIN, END = "-----BEGIN RSA PRIVATE " "KEY-----", "-----END RSA PRIVATE KEY-----"


def test_a_private_key_split_across_the_strings_of_a_value_is_found_by_place():
    """Places are (path, "key" or "value"), a path being the index of each item from the root, in dump order: the strings the
    block touches, from its BEGIN line through its END line, and the keys between them."""
    lines = {"name": "sign", "lines": [BEGIN, "QUJDREVGR0g", "SElKS0xNTk8\n" + END, "kept"], "note": "kept"}
    assert split_pem_places(lines) == {((1, 0), "value"), ((1, 1), "value"), ((1, 2), "value")}
    keyed = {"x-begin": BEGIN, "x-body": "QUJDREVGR0g", "x-end": END, "note": "kept"}
    assert split_pem_places(keyed) == {((0,), "value"), ((1,), "key"), ((1,), "value"), ((2,), "key"), ((2,), "value")}


def test_a_key_with_no_end_anywhere_is_left_to_the_in_string_rule():
    assert split_pem_places({"a": BEGIN + "\nQUJD", "b": "kept"}) == set()
    assert split_pem_places([BEGIN + "\nQUJD\n" + END, "kept"]) == set()               # whole in one string: not split


# ---- parity with what the engine already finds ------------------------------------------------------------------------

def covers(found, a: int, b: int) -> bool:
    return any(s.start <= a and b <= s.end for s in found)


def test_everything_the_engines_own_detectors_find_in_its_cases_is_found_here_too():
    """The egress layer is a superset of privacy's patterns: on the texts the engine holds `mask` to, every match is found
    here too. An address, a number or a vendor token is covered whole; a credential beside its key, by its payload (the
    last six characters before its closing quote, since the key and the quotes stay). One difference is meant: the decimals
    of a fraction (`0.123456789`) are not an ID number here."""
    cases = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))
    missed = []
    for i, case in enumerate(cases):
        text = case["text"]
        here = detect(text)
        for kind, pattern in PATTERNS.items():
            for found in pattern.finditer(text):
                a, b = found.span()
                if kind == "long_number" and a >= 2 and text[a - 2].isdigit() and text[a - 1] == ".":
                    continue
                keyed = re.search(r"[:=]\s*[\"'“”]?", found.group()) and not VENDOR_SHAPE.fullmatch(found.group())
                if kind == "secret" and keyed:
                    while b > a and text[b - 1] in "\"'“”":
                        b -= 1
                    a = max(a, b - 6)
                if not covers(here, a, b):
                    missed.append((i, kind, text[a:b]))
    assert not missed, missed


# ---- time -------------------------------------------------------------------------------------------------------------

def test_many_placeholders_and_many_finds_in_one_text_are_read_in_linear_time():
    """A filter that compared every find with every placeholder the layer wrote itself took minutes on a text that holds
    thousands of both (a transcript with a few thousand pictures in it): the finds are looked up, not compared."""
    placeholder = media_placeholder("x" * 300)
    text = " ".join(f"{placeholder} id{n:05d}x 09{n:08d}" for n in range(20_000))
    started = time.perf_counter()
    found = detect(text)
    took = time.perf_counter() - started
    assert sum(1 for s in found if s.kind == "phone") == 20_000 and not any(s.kind == "media" for s in found)
    assert took < 3, f"{took:.1f} s for 20 000 placeholders and 20 000 numbers"
