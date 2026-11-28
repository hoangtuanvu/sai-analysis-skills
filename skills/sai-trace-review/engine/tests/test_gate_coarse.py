"""The gate's coarse spec (the round-2 review, MEDIUM 2): both reviewers broke a gate that knew what the masker knew, and
the masker and the gate were still written from one list of ideas, so what one did not think of the other did not either.

The gate now carries a spec of its own, coarser than the masker's and not built from its lists: a number is nine digits or
more once the marks between its groups are stripped, whatever the marks are; an address is an `@` between word characters and
a dotted domain, written any way a reader can still read; a token is a run of 32 characters or more that no one would type;
a value beside a word for a secret is refused unless it is a mask token or plainly not a credential. The gate refuses these
only where the masker has left them, so each rule below is a form the masker's finer rules may not name.

What the coarse spec must not refuse is as much a test as what it must (a gate that refused benign traces would be switched
off): dates, times, sums, versions, hashes, UUIDs, identifiers, paths, the masker's own tokens. Synthetic values only."""

import ast
import base64
import re
from pathlib import Path

import pytest

from sai_trace import compass_mask, credentials, egress, gate, personal, privacy
from sai_trace.gate import Gate

SOURCE = Path(gate.__file__)


def body(text, **fields) -> dict:
    return {"id": "t-1", "name": "n", "input": text, **fields}


def kinds(findings) -> set[str]:
    return {f.kind for f in findings}


def seen(text, **kwargs) -> set[str]:
    return kinds(Gate(**kwargs).trace(body(text)))


TOKEN = base64.urlsafe_b64encode(bytes(range(7, 40))).decode()[:43]
MIXED = "Zx3Kq9LmP2vR7tYb5NcW8dFg1HjS4aXe0QuIo6Ml"

# ---- numbers: nine digits once the marks between the groups are stripped -------------------------------------------

NUMBERS = {
    "slashes": "Call 0912/345/678 now", "underscores": "Call 0912_345_678 now", "pipes": "Call 0912|345|678 now",
    "colons": "Call 0912:345:678 now", "semicolons": "Call 0912;345;678 now", "commas": "Call 0912,345,678 now",
    "bold": "Call 0912 **345** 678 now", "middle dots": "Call 0912·345·678", "spaced hyphens": "Call 0912 - 345 - 678",
    "card, slashes": "Card 4111/1111/1111/1111", "card, underscores": "Card 4111_1111_1111_1111",
    "citizen id, dots": "CCCD 0791.2345.6789", "nine digits, leading zero": "CMND 025-348-137",
    "nine digits in a bracket": "id [123456789]", "four groups": "ref 1234/5678/9012", "in a table": "| id | 0912345678 |",
    "after a letter": "ID:0912345678", "spaced out, a Vietnamese number": "so 0 9 1 2 3 4 5 6 7 8",
}


@pytest.mark.parametrize("name", NUMBERS)
def test_a_run_of_nine_digits_or_more_is_a_number_whatever_stands_between_its_groups(name):
    assert seen(NUMBERS[name]) == {"number"}, name


NOT_NUMBERS = [
    "2026-11-20", "2026-11-20 10:00:00", "2026-11-20T10:00:00.123456789+07:00", "20/11/2026 10:15", "10:00:00.123456",
    "at 10:15:30 on 2026-11-28", "1,234,567.89", "1.234.567,89", "price 12.500.000.000 VND", "12 500 000 000",
    "12, 345, 678, 901", "scores: 12, 345, 678, 901 and 4 5 6", "ratio 16:9:4", "version 10.20.30.40.50",
    "0.7.0 - 2026-10-06",
    "range 100-200-300", "plan 4 4 4 4", "1 2 3 4 5 6 7 8 9", "10 11 12 13 14", "2024 2025 2026", "pi 3.141592653589793",
    "Order 12 345 678 shipped; section 3.2.1; page 4/5.", "ids 5, 12, 77, 103, 98, 4411", "sha 1234567890ab",
    "3f2a9c10-1234-5678-9abc-def012345678", "0123456789abcdef0123456789abcdef", "see 12345678 and 87654321.",
    "lat 21.0285, lon 105.8542", "HH:MM 10:15, 11:20, 12:45, 13:50",
    # code that holds digits among marks: character classes and counts, found in the repo's own files
    '_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")', '_VN = re.compile(r"(?:0084|84|0)[2-9][0-9]{8,9}")',
    "if sum(view.count(d) for d in '0123456789ab') < 9:", "range(10_000_000, 100_000_000)",
]


@pytest.mark.parametrize("text", NOT_NUMBERS)
def test_dates_times_sums_versions_lists_and_ids_are_not_numbers(text):
    assert seen(text) == set(), text


# ---- addresses: an @ between word characters and a dotted domain ---------------------------------------------------

EMAILS = {
    "spaced": "mail jane . roe @ example . com please", "spaced at": "mail jane.roe @ example.com please",
    "atext": "mail jane!roe@example.com", "quoted local part": 'mail "jane roe"@example.com',
    "tag": "jane+news@sub.example.co.uk",
    "underscore": "jane_roe@example.org", "digits only": "12345@example.com", "slash": "jane/roe@example.com",
    "in a url": "https://u:p@example.test/", "ssh": "git@github.example.com:org/repo.git",
}


@pytest.mark.parametrize("name", EMAILS)
def test_an_at_between_word_characters_and_a_dotted_domain_is_an_address(name):
    assert "email" in seen(EMAILS[name]), name


NOT_EMAILS = ["a@b", "meet (at) noon", "2 @ 3.50 each", "price @ 3.50", "@mention here", "see @property.setter in the docs",
              "npm i pkg@1.2.3", "user@host:~$ ls", "email me @ noon", "a @ b", "x@y", "@dataclass", "@app.route('/')",
              "version@2026.11.20", "ping @ 10.0.0.1"]


@pytest.mark.parametrize("text", NOT_EMAILS)
def test_an_at_that_is_not_between_a_name_and_a_domain_is_not_an_address(text):
    assert seen(text) == set(), text


# ---- tokens: a run no one would type -------------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    f"here {MIXED} done", TOKEN, f"id {TOKEN}", "chatcmpl-9aB3dE5gH7jK9mN1pQ3sT5vW7yZ4xCa",
    "sha384-oqVuAfXRKap7fdgcCY5uykM6+R9GqQ8K/uxy9rx7HNQlGYl1kPzQho1wx4JwY8wC", "pa-ihuGJ5V4ES3m3hQe7nJc2WkL9pXz8YtR6aNb",
    "a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6q7",
])
def test_a_long_token_no_one_would_type_is_a_secret_wherever_it_stands(text):
    assert seen(text) == {"secret"}, text


@pytest.mark.parametrize("text", [
    "3f786850e387550fdab836ed7e6dc881de23001b", "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
    "b3de08f9-ec98-4704-8692-ba0357079670", "B3DE08F9-EC98-4704-8692-BA0357079670", "b3de08f9ec9847048692ba0357079670",
    "order-fulfilment-service-deployment-2026", "Content-Security-Policy-Report-Only-2026",
    "getUserProfileByIdAndTenantIdFromTheDatabase42", "/usr/lib/python3.12/site-packages/numpy/core/_multiarray_umath.so",
    "usr/local/lib/python312/site-packages/numpy/core/numeric", "https://example.test/a/b/c/d/e/f/g/h/i/j?x=1&y=2",
    "toolu_01A09q90qw90lq917835lq9", "msg_01XFDUDYJgAACzvnptvVoYEL", "x" * 400,
    "the quick brown fox jumps over the lazy dog " * 8,
    "tool_use_id=toolu_01A09q90qw90lq917835lq9", "kubernetes-deployment-controller-manager-7d9f8b6c5",
    # a UUID in a URL, a path or a query (the first draft of the token rule refused all 202 benign traces over these)
    "https://api.example.test/v1/items/b3de08f9-ec98-4704-8692-ba0357079670?page=2&sort=name-asc",
    'OUTPUT = "/sessions/1f3e333d-3d47-4704-b1fa-e5cae20819b2/outputs/memo.docx"',
    '{"id": "b3de08f9-ec98-4704-8692-ba0357079670", "url": "/api/v1/users/B3DE08F9-EC98-4704-8692-BA0357079670/items"}',
    "/projects/6adb82532147f736e294b4ef/uploads/report.docx",
    # model names and slugs: many short pieces
    "url: https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16",
    "nvidia/Llama-3.1-Nemotron-70B-Instruct-HF-2026", "Qwen2.5-VL-72B-Instruct-AWQ-int4-2026-01-12",
])
def test_a_hash_an_id_a_path_an_identifier_and_prose_are_not_tokens(text):
    assert seen(text) == set(), text


# ---- a value beside a word for a secret ----------------------------------------------------------------------------

@pytest.mark.parametrize("key, value", [
    ("password", "abc12"), ("pwd", "Xy9!"), ("passphrase", "correct-horse"), ("secret", "s3cr3t"), ("pass", "hunter2"),
    ("credentials", "bob:hunter2"), ("token", "abcd1234efgh"), ("api_key", "abcd1234efgh"), ("auth", "abcd1234efgh"),
    ("otp", "482913"), ("pin", "4821"), ("cvv", "123"), ("passcode", "90210"), ("Password", "P@ssw0rd"),
    ("db_password", "tiger99"), ("userPassword", "Tr0ub4dor"),
])
def test_a_value_beside_a_key_for_a_secret_is_refused_unless_it_is_plainly_not_one(key, value):
    assert kinds(Gate().trace(body("x", metadata={key: value}))) == {"secret"}, (key, value)


@pytest.mark.parametrize("key, value", [("password", 123456), ("pin", 4821), ("otp", 482913), ("passcode", 90210)])
def test_a_number_beside_a_key_for_a_secret_is_a_secret(key, value):
    assert "secret" in kinds(Gate().trace(body("x", metadata={key: value})))


def test_a_count_beside_a_key_named_secret_is_a_count():
    """The manifest counts what it masked by kind, and one kind is `secret`: 300 beside it is no password (the first draft of
    the rule refused the manifest of 300 traces)."""
    assert Gate().value({"masking": {"email": 300, "secret": 300, "phone": 12345}}, "the manifest") == []


@pytest.mark.parametrize("key, value", [
    ("password", ""), ("password", "required"), ("password", "<secret>"), ("password", "secret-abcdefghijkl"),
    ("password", "none"), ("password", "test"), ("password", "user"), ("password_length", 12), ("password_hint", "your pet"),
    ("token_type", "bearer"), ("tokenizer", "cl100k_base"), ("max_tokens", 4096), ("token", "ab"), ("tokens", 120),
    ("session", "active"), ("key", "name"), ("keywords", "alpha beta"), ("pin", "pin"), ("otp", "sent"), ("auth", "oauth2"),
    ("monkey", "abcd1234efgh"), ("author", "somebody-1234"), ("sort_key", "name-asc"), ("cache_key", "users:all"),
])
def test_a_value_that_is_a_placeholder_a_word_a_measure_or_a_mask_is_not_refused(key, value):
    assert Gate().trace(body("x", metadata={key: value})) == [], (key, value)


@pytest.mark.parametrize("text, refused", [
    ("password: abc12", True), ("pwd=Xy9!", True), ("login with password hunter2 now", False),
    ("the password: must be at least eight characters", False), ("password: invalid, try again", False),
    ("set PASSWORD=Tr0ub4dor now", True), ("secret: s3cr3t!", True), ("token: abcd1234efgh", True), ("auth: oauth2", False),
    ("(`--password='abc` completed by the closing quote)", False), ("input: {mode: replay, session: s-0123456789ab}", False),
    ("session: s-0123456789abcdef", True),
])
def test_a_label_and_value_in_text_are_read_the_same_way(text, refused):
    assert (seen(text) == {"secret"}) is refused, text


# ---- the gate and the masker share no constant ---------------------------------------------------------------------

def constants(module) -> dict:
    return {name: value for name, value in vars(module).items()
            if not name.startswith("__")
            and isinstance(value, frozenset | set | tuple | list | dict | str | int | re.Pattern)}


def same(a, b) -> bool:
    if isinstance(a, re.Pattern) and isinstance(b, re.Pattern):
        return a.pattern == b.pattern and a.flags == b.flags
    if type(a) is not type(b) or isinstance(a, bool):
        return False
    if isinstance(a, str):
        return len(a) >= 8 and a == b
    if isinstance(a, int):
        return abs(a) >= 16 and a == b
    return len(a) >= 2 and a == b


def test_the_gate_shares_no_constant_with_the_masker_or_the_finder():
    """No list, pattern, limit or sentence of the gate equals one of the egress layer, the credentials and personal rules,
    the masker or privacy.py, by value: a constant that was copied (or written twice from one idea) is a blind spot twice."""
    ours = constants(gate)
    shared = [f"gate.{mine} == {module.__name__.split('.')[-1]}.{theirs}"
              for module in (egress, credentials, personal, compass_mask, privacy)
              for theirs, other in constants(module).items()
              for mine, value in ours.items() if same(value, other)]
    assert shared == [], shared


def test_the_gate_imports_nothing_of_the_masker_side_and_uses_no_name_from_it():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    names = {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    names |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    assert not [n for n in names if re.search(r"egress|credentials|personal|compass_mask|privacy|redact", n)], names


# ---- how deep the gate reads ---------------------------------------------------------------------------------------

def test_the_gate_peels_more_layers_of_encoding_than_the_masker_does():
    """Seven layers of percent-encoding on an address: the masker stops at six and the gate goes on, so a trace the masker
    could not read to its end is refused, not passed."""
    text = "mail jane.roe@example.com"
    for _ in range(7):
        text = text.replace("%", "%25").replace("@", "%40")
    assert "email" in seen(text)
    assert gate.DECODE_ROUNDS > egress.MAX_ROUNDS
