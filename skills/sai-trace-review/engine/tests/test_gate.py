"""The gate (sai_trace/gate.py): a second, independent look at the finished text of a bundle, by code that shares nothing
with the masker (no pattern, no helper, no import). The masker is built for recall, so it over-masks; the gate is built for
precision, so a refusal means something: it refuses what a reader would call personal data in a bundle that is about to go
to a model endpoint, and nothing else. Both reviewers broke a gate that was the masker's own detectors run again: the same
blind spot passed twice.

Each group has what the gate must find (every shape a trace carries it in) and, apart, what it must not (dates, versions,
hashes, ids, money, the masker's own tokens): a gate that refused benign traces would be switched off. Synthetic values
only."""

import ast
import base64
import hashlib
import json
import re
import textwrap
from pathlib import Path

import pytest

from sai_trace.gate import Finding, Gate, summarize

SOURCE = Path(__file__).resolve().parents[1] / "sai_trace" / "gate.py"
NBSP, NNBSP = " ", " "
B64 = base64.b64encode(bytes(range(256))).decode()
B64_LONG = B64 + B64


def body(text, **fields) -> dict:
    return {"id": "t-1", "name": "n", "input": text, **fields}


def kinds(findings) -> set[str]:
    return {f.kind for f in findings}


def seen(text, **kwargs) -> set[str]:
    return kinds(Gate(**kwargs).trace(body(text)))


# ---- what it must find: e-mail addresses ---------------------------------------------------------------------------------

EMAILS = {
    "plain": "write to jane.roe@example.com today",
    "glued to a letter": "ệjane.roe@example.com",
    "percent-encoded": "u?email=jane.roe%40example.com&x=1",
    "double percent-encoded": "jane.roe%2540example.com",
    "html entity": "jane.roe&#64;example.com",
    "html hex entity": "jane.roe&#x40;example.com",
    "json escape": "jane.roe\\u0040example.com",
    "fullwidth at": "jane.roe＠example.com",
    "spelled out": "jane.roe [at] example [dot] com",
    "spelled out in parentheses": "jane.roe (at) example.com",
    "right after another address": "a@b.cc.d@e.ff",
    "double json escape": "jane.roe\\\\u0040example.com",
    "wrapped in underscores": "Ask _jane@evil.example_ for it",
    "zero-width space": "jane.roe​@example.com",
}


@pytest.mark.parametrize("name", EMAILS)
def test_an_email_address_is_found_however_it_is_written(name):
    assert seen(EMAILS[name]) == {"email"}


# ---- numbers: phones, ID, tax, account and card numbers ------------------------------------------------------------------

NUMBERS = {
    "mobile": "0912345678", "mobile in groups": "0912 345 678", "mobile with dots": "0912.345.678",
    "mobile with hyphens": "0912-345-678", "mobile 3-3-4": "091 234 5678",
    "country code": "+84 912 345 678", "country code parenthesized": "(+84) 912 345 678",
    "country code with the zero kept": "+84 (0) 912 345 678", "country code, hyphens": "84-912-345-678",
    "country code 0084": "0084 912 345 678", "country code, no separators": "+84912345678",
    "landline in parentheses": "(024) 3825 1234", "landline with dots": "024.3825.1234",
    "no-break spaces": f"+84{NBSP}912{NBSP}345{NBSP}678", "narrow no-break spaces": f"+84{NNBSP}912{NNBSP}345{NNBSP}678",
    "non-breaking hyphens": "0912‑345‑678", "fullwidth digits": "０９１２ ３４５ ６７８",
    "arabic-indic digits": "٠٩١٢٣٤٥٦٧٨", "citizen id": "0123 4567 8901", "citizen id, no separators": "012345678901",
    "tax code": "0123456789-001", "card": "4111 1111 1111 1111", "card with hyphens": "4111-1111-1111-1111",
    "account": "12345678901234", "epoch seconds": "1767603600", "nine digits": "123456789",
    "in a sentence": "Please call me on 0912 345 678 after five.", "glued to a letter": "u0912345679",
    "between hyphens": "lead-0912345678-v2", "percent-encoded": "tel%3A%2B84%20912%20345%20678",
}


@pytest.mark.parametrize("name", NUMBERS)
def test_a_phone_id_account_or_card_number_is_found_however_it_is_written(name):
    assert seen(NUMBERS[name]) == {"number"}


# ---- credentials ------------------------------------------------------------------------------------------------------

JWT = "eyJhbGciOiJIUzI1NiJ9." + "eyJzdWIiOiIxMjM0NTY3ODkwIn0." + "abcdefghijklmnop"
SECRETS = {
    "bearer": "Authorization: Bearer abcdef0123456789abcdef0123",
    "token scheme": "Authorization: Token AUTHTOK1234567890abcd",
    "basic": "Authorization: Basic dXNlcjpwYXNzd29yZDEyMzQ1",
    "x-api-key": "x-api-key: XAPIKEY1234567890abcd",
    "cookie": "Cookie: sessionid=abcd1234efgh5678; csrftoken=zzzzzzzz1111",
    "openai-style": "key is sk-" + "a1b2c3d4e5f6g7h8i9j0k1l2",
    "nvidia": "nvapi-" + "A1b2C3d4E5f6G7h8I9j0K1l2",
    "hugging face": "hf_" + "abcdefghijklmnopqrstuvwxyz0123",
    "gitlab": "glpat-" + "abcdefghij0123456789",
    "github": "ghp_" + "abcdefghijklmnopqrstuvwxyz0123456789",
    "github fine-grained": "github_pat_" + "abcdefghijklmnopqrstuvwxyz0123456789",
    "slack": "xoxb-" + "1234567890-abcdefghij",
    "aws": "AKIA" + "ABCDEFGHIJKLMNOP",
    "jwt": JWT,
    "private key": "-----BEGIN PRIVATE " "KEY-----\nMIIBVgIBADANBgkq\n-----END PRIVATE KEY-----",
    "url userinfo": "postgres://admin:Pa55word1234@db.example.test:5432/app",
    "query token": "https://files.example.test/doc.pdf?token=URLTOKEN1234567890",
    "query key": "https://api.example.test/v1?x=1&key=abcd1234efgh5678",
    "query signature": "https://s3.example.test/o?X-Amz-Signature=abcdef0123456789abcdef",
    "environment line": "export PASSWORD=ENVPASSWORD1234",
    "environment line, quoted": "API_KEY='abcd1234efgh5678'",
    "yaml line": "client_secret: CLIENTSEC-abcdefgh12345678",
    "json text": '{"access_token": "ACCESSTOK-abcdefgh12345678"}',
}


@pytest.mark.parametrize("name", SECRETS)
def test_a_credential_is_found_in_the_form_it_travels_in(name):
    assert "secret" in seen(SECRETS[name]), name


@pytest.mark.parametrize("key, value", [
    ("password", "hunter2hunter2"), ("passwd", "hunter2"), ("client_secret", "CLIENTSEC-abcdefgh12345678"),
    ("access_token", "ACCESSTOK-abcdefgh12345678"), ("refresh_token", "REFRESHTOK-abcdefgh1234"),
    ("api_key", "abcd1234efgh5678ijkl"), ("apiKey", "abcd1234efgh5678ijkl"), ("x-api-key", "abcd1234efgh5678ijkl"),
    ("Authorization", "Bearer abcdef0123456789abcdef"), ("cookie", "sid=abcd1234efgh5678; theme=dark"),
    ("ToKeN", "abcd1234efgh5678ijkl"), ("private_key", "MIIEvQIBADANBgkqhkiG9w0B"), ("session", "abcd1234efgh5678ijkl"),
])
def test_a_value_beside_a_credential_key_is_found_whatever_the_key_is_spelled_like(key, value):
    assert kinds(Gate().trace(body("x", metadata={key: value}))) == {"secret"}


@pytest.mark.parametrize("levels", [1, 5, 12])
def test_a_credential_in_json_inside_json_is_found_however_deep_it_is(levels):
    """Each level of JSON in a JSON string doubles its backslashes, so what size allows is the limit; the gate has no cap of
    its own below that (the reviewers' export hid a password under five levels, and a four-level reader never saw it)."""
    deep: object = {"password": "hunter2hunter2-ZZPW5LEVEL"}
    for _ in range(levels):
        deep = json.dumps(deep)
    assert kinds(Gate().trace(body(deep))) == {"secret"}


def test_json_nested_in_json_beyond_what_the_gate_reads_is_a_refusal_of_its_own(monkeypatch):
    monkeypatch.setattr("sai_trace.gate.MAX_LEVELS", 3)
    deep: object = {"password": "x"}
    for _ in range(6):
        deep = json.dumps(deep)
    assert kinds(Gate().trace(body(deep))) == {"unreadable"}


# ---- media ------------------------------------------------------------------------------------------------------------

WRAPPED = "attachment:\n" + "\n".join(textwrap.wrap(B64, 76)) + "\nend"
HASHES = "\n".join(hashlib.sha256(bytes([i])).hexdigest() for i in range(4))


@pytest.mark.parametrize("text", ["data:image/png;base64," + B64, f"see {B64_LONG} here", WRAPPED,
                                  WRAPPED.replace("\n", "\r\n"), "data:audio/wav;base64,UklGRiQAAABXQVZFZm10IBAAAAAB"])
def test_media_is_found_as_a_data_uri_a_bare_base64_run_and_a_block_of_wrapped_lines(text):
    assert "media" in seen(text)


def test_a_list_of_hashes_is_not_media():
    assert seen(HASHES) == set()


# ---- names and ids ----------------------------------------------------------------------------------------------------

NAME = "Orla Vandermeer"


@pytest.mark.parametrize("text", [
    "ask Orla Vandermeer", "ask orla vandermeer", "ask ORLA  VANDERMEER", "ask Órla Vandermeer", "ask Orla_Vandermeer",
    "ask orla-vandermeer", "ask OrlaVandermeer", "ask orla.vandermeer", "ask Orla%20Vandermeer", "ask Orla​Vandermeer",
    "ask Orla Vandermeer's", "ask Orla Vandermeer.", "ask Orla Vandermeer", "ask Ｏｒｌａ Vandermeer"])
def test_a_listed_name_is_found_whatever_its_case_accents_and_separators(text):
    assert seen(text, names=[NAME]) == {"name"}


@pytest.mark.parametrize("text", ["ask Orlando Vandermeer", "ask Orla Vandermeers", "Orla", "Vandermeer", "orla, vandermeer",
                                  "xorlavandermeer", "orlavandermeerx"])
def test_a_listed_name_is_a_whole_phrase_not_a_part_of_a_longer_word(text):
    assert seen(text, names=[NAME]) == set()


def test_a_name_is_found_where_a_trace_keeps_structure_and_in_keys():
    gate = Gate(names=[NAME])
    assert kinds(gate.trace(body("x", name="chat with Orla Vandermeer"))) == {"name"}
    assert kinds(gate.trace(body("x", tags=["customer:Orla Vandermeer"]))) == {"name"}
    assert kinds(gate.trace(body("x", metadata={"Orla Vandermeer": 1}))) == {"name"}
    assert kinds(gate.trace(body(json.dumps({"k": [json.dumps({"who": "Orla Vandermeer"})]})))) == {"name"}


def test_a_name_with_characters_a_pattern_reads_is_matched_as_written():
    gate = Gate(names=["O'Brien (QA)", "A+B Ltd."])
    assert kinds(gate.trace(body("ask O'Brien (QA) about it"))) == {"name"}
    assert kinds(gate.trace(body("A+B Ltd. wrote"))) == {"name"}
    assert kinds(gate.trace(body("A+B Ltdx wrote"))) == set()


def raw_with_ids() -> dict:
    return {"id": "t-raw", "userId": "jroe_4471", "sessionId": "sess-lagoon-7731",
            "metadata": {"user.id": "meta-user-5512", "nested": {"enduser.id": "end-user-9930"},
                         "session.id": "sess-meta-0042"},
            "observations": [{"id": "o", "userId": "obs-user-1177", "sessionId": "obs-sess-2288",
                              "modelParameters": {"user": "param-user-6601"},
                              "metadata": {"langfuse.user.id": "lf-user-3344"}}],
            "scores": [{"id": "s", "sessionId": "score-sess-8855", "authorUserId": "author-user-7766"}]}


@pytest.mark.parametrize("raw_id", ["jroe_4471", "sess-lagoon-7731", "meta-user-5512", "end-user-9930", "sess-meta-0042",
                                    "obs-user-1177", "obs-sess-2288", "param-user-6601", "lf-user-3344", "score-sess-8855",
                                    "author-user-7766"])
def test_an_id_the_raw_trace_carries_is_found_wherever_it_recurs(raw_id):
    gate = Gate(raw=[raw_with_ids()])
    assert kinds(gate.trace(body(f"please call {raw_id} back"))) == {"id"}
    assert kinds(gate.trace(body("x", tags=[f"user:{raw_id.upper()}"]))) == {"id"}
    assert kinds(gate.trace(body("x", metadata={"note": f"by {raw_id}."}))) == {"id"}


@pytest.mark.parametrize("text", ["xjroe_4471", "jroe_44712", "jroe", "4471", "anonymous"])
def test_an_id_is_a_whole_token_and_a_generic_or_short_one_is_not_looked_for(text):
    raw = {"id": "t", "userId": "jroe_4471", "sessionId": "anonymous", "observations": [{"id": "o", "userId": "ab"}]}
    assert seen(text, raw=[raw]) == set()


# ---- what it must not find --------------------------------------------------------------------------------------------

BENIGN = [
    "2026-11-20", "2026-11-20 10:00:00", "2026-11-20T10:00:00.123456789+07:00", "2026/11/20 10:00", "10:00:00.123456",
    "v1.2.3", "version 2026.11.20", "see section 3.2.1 and 4.5.6.7", "1.5 and 0.123456789012", "pi is 3.141592653589793",
    "192.168.100.200", "203.0.113.45", "2024 2025 2026", "1 2 3 4 5 6 7 8 9", "10 11 12 13 14", "page 3 of 12",
    "price 12.500.000.000 VND", "12.500.000 đồng", "1,234,567,890 items", "12 500 000 000",
    "3f2a9c10-1234-5678-9abc-def012345678", "0123456789abcdef", "0123456789abcdef0123456789abcdef",
    "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
    "call_" + "Ab3dE5gH7jK9mN1pQ3sT5vW7", "https://example.test/a/b?x=1&y=2", "user-abcdefghijkl", "session-abcdefghijkl",
    "<email>", "<phone>", "<number>", "<secret>", "<name>", "secret-abcdefghijkl@db.example.test:5432/app",
    "[media sha256:0123456789abcdef 123456 chars]", "authorization: required", "basic understanding of the topic",
    "the token limit is 4096", "set the key to a short value", "the password is required", "a@b", "meet (at) noon",
    "2 @ 3.50 each", "@mention here", "model gpt-4o-2024-08-06", "sha 1234567890ab", "ISBN-like 12-34",
    "tool_use_id toolu_01A09q90qw90lq917835lq9", "Hello, how can I help you today?", "x" * 5000,
    "range 100-200-300", "order #12345678", "plan 4 4 4 4", "-----END RSA PRIVATE KEY-----", "-----BEGIN PUBLIC KEY-----",
    "-----BEGIN rsa PRIVATE KEY-----", 'PRIVATE_KEY = r"-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----"',
    'if "data:" in low and ";base64," in low:', "image/png;base64, is how a data URI reads", "?sig={leftover}",
    "url?token=${TOKEN} and ?key=%(key)s", 'logging.info("password=%s", masked)',
]


@pytest.mark.parametrize("text", BENIGN)
def test_benign_text_is_not_flagged(text):
    assert seen(text, names=[NAME]) == set(), text


@pytest.mark.parametrize("key, value", [
    ("timestamp", 1767603600123), ("size_bytes", 987654321012), ("created_at", 1767603600), ("total_tokens", 123456789),
    ("maximum", 1234567890), ("exclusiveMaximum", 1234567890), ("maxLength", 1234567890), ("minimum", -1234567890),
    ("latency", 3.2), ("cost", 0.000012345678), ("count", 12), ("flag", True), ("nothing", None),
    ("token_type", "bearer"), ("api_key_name", "key"), ("session", "session-abcdefghijkl"), ("password", "<secret>"),
    ("api_key", "secret-abcdefghijkl"), ("authorization", "<secret>"), ("keywords", "alpha beta gamma"),
    ("author", "somebody-with-a-long-name-1"), ("monkey", "abcd1234efgh5678ijkl"), ("tokenizer", "abcd1234efgh5678ijkl")])
def test_a_number_that_is_a_measure_and_a_value_that_is_not_a_credential_are_not_flagged(key, value):
    assert Gate().trace(body("x", metadata={key: value})) == []


def test_numbers_beside_measure_keys_and_in_model_parameters_are_the_clients_own():
    gate = Gate()
    assert gate.trace(body("x", modelParameters={"seed": 1234567890}, usageDetails={"input": 123456789})) == []
    assert kinds(gate.trace(body("x", metadata={"customer_phone": 84912345678}))) == {"number"}
    assert kinds(gate.trace(body("x", metadata={"nested": {"cccd": 79123456789}}))) == {"number"}
    assert kinds(gate.trace(body("x", input=[912345678, 5]))) == {"number"}


# ---- where, and no value ----------------------------------------------------------------------------------------------

def test_a_finding_names_the_field_and_never_a_value_or_a_key_a_person_chose():
    raw = {"id": "t", "metadata": {"Dara Whitlock": "call 0912 345 678"},
           "observations": [{"id": "o1", "input": "fine"}, {"id": "o2", "output": "mail jane.roe@example.com"}],
           "scores": [{"id": "s", "comment": "Orla Vandermeer was rude"}]}
    found = Gate(names=[NAME]).trace(raw)
    assert {(f.kind, f.where) for f in found} == {("number", "metadata"), ("email", "observations[1].output"),
                                                  ("name", "scores[0].comment")}
    assert all(isinstance(f, Finding) and set(vars(f)) == {"kind", "where"} for f in found)


def test_a_summary_counts_by_kind_and_lists_the_places_without_a_value():
    found = Gate(names=[NAME]).trace(body("0912 345 678 and jane.roe@example.com", name="Orla Vandermeer"))
    text = summarize(found)
    assert text == "email ×1, name ×1, number ×1 (in input, name)"
    assert summarize([]) == ""


# ---- the text of a file and a JSON value ------------------------------------------------------------------------------

def test_a_text_and_any_json_value_are_read_by_the_same_rules():
    gate = Gate(names=[NAME])
    assert kinds(gate.text("Agent of Orla Vandermeer, reach 0912 345 678", "ETHOS.md")) == {"name", "number"}
    assert gate.text("A helpful agent that books tables.", "ETHOS.md") == []
    assert {f.where for f in gate.text("0912 345 678", "ETHOS.md")} == {"ETHOS.md"}
    assert kinds(gate.value({"index": [{"label": "call-0912345678"}]}, "manifest")) == {"number"}
    assert gate.value({"traces": 3, "engine": "0.1.0"}, "manifest") == []


# ---- robustness ----------------------------------------------------------------------------------------------------------

def test_a_trace_nested_thousands_of_levels_deep_is_a_finding_not_a_crash():
    deep: object = "x"
    for _ in range(5000):
        deep = [deep]
    assert kinds(Gate().trace(body(deep))) == {"unreadable"}


def test_a_large_benign_trace_is_read_whole():
    text = "The quick brown fox jumps over the lazy dog. " * 40_000
    assert Gate(names=[NAME]).trace(body(text, output=[text, text])) == []


# ---- independence -----------------------------------------------------------------------------------------------------

def test_the_gate_imports_nothing_from_the_masker_or_the_engines_detectors():
    """What makes it a second look: none of the egress layer, the masker or privacy.py is imported, so no pattern, helper or
    list is shared, and a mistake in one is not a mistake in both."""
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.add(("." * node.level) + (node.module or ""))
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
    shared = {name for name in imported if re.search(r"egress|privacy|compass_mask|redact|mask", name)}
    assert shared == set(), shared
