"""The policy that decides what NeMo Relay may publish: canaries it must remove, ids it must leave, flags it reads strictly.

The policy is applied by the real Relay engine (tests/relay_probe.py), because a regex that passes in Python can be
refused by Relay's (no lookaround) or behave differently there. Strip is the default whenever Relay is on; recording
the content takes an explicit LEGAL_RELAY_CONTENT=1, and even then credentials are redacted.
"""

from __future__ import annotations

import logging

import pytest

from legal_harness import flags, relay
from legal_harness.relay import content_enabled, relay_config, relay_enabled
from relay_probe import survival_table, through_relay

# --- flags ------------------------------------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def fresh_warnings():
    flags._WARNED.clear()
    yield
    flags._WARNED.clear()


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "True", "yes", "YES", "on", "ON", " 1 ", "\ton\n"])
def test_a_flag_is_on_for_1_true_yes_or_on_in_any_case(value):
    assert relay_enabled({"LEGAL_RELAY": value}) and content_enabled({"LEGAL_RELAY_CONTENT": value})


@pytest.mark.parametrize("value", ["", "  ", "0", "false", "FALSE", "no", "off", "Off"])
def test_a_flag_is_off_for_0_false_no_off_or_nothing_without_a_warning(value, caplog):
    with caplog.at_level(logging.WARNING, logger="legal_harness.flags"):
        assert not relay_enabled({"LEGAL_RELAY": value}) and not content_enabled({"LEGAL_RELAY_CONTENT": value})
    assert caplog.records == []


def test_a_flag_that_is_not_set_is_off():
    assert not relay_enabled({}) and not content_enabled({})


@pytest.mark.parametrize("value", ["2", "enable", "y", "t", "tru", "yes please", "on1", "-1", "enabled", "си"])
def test_any_other_value_is_off_and_one_warning_a_variable_names_it(value, caplog):
    with caplog.at_level(logging.WARNING, logger="legal_harness.flags"):
        assert not relay_enabled({"LEGAL_RELAY": value})
        assert not relay_enabled({"LEGAL_RELAY": value}), "asked again: still one warning"
        assert not content_enabled({"LEGAL_RELAY_CONTENT": value})
    warnings = [r.getMessage() for r in caplog.records]
    assert len(warnings) == 2
    assert warnings[0].startswith("LEGAL_RELAY ") and warnings[1].startswith("LEGAL_RELAY_CONTENT ")
    assert all("off" in w for w in warnings), "it says what it did: read the value as off"


def test_the_warning_never_prints_the_value_it_could_not_read(caplog):
    with caplog.at_level(logging.WARNING, logger="legal_harness.flags"):
        relay_enabled({"LEGAL_RELAY": "s3cret-value-9f2"})
    assert len(caplog.records) == 1
    assert "s3cret-value-9f2" not in caplog.text and "LEGAL_RELAY" in caplog.text


def test_content_is_off_by_default_so_strip_is_on_whenever_relay_is(caplog):
    for env in (
        {"LEGAL_RELAY": "1"},
        {"LEGAL_RELAY": "1", "LEGAL_RELAY_CONTENT": "no"},
        {"LEGAL_RELAY": "1", "LEGAL_RELAY_CONTENT": "maybe"},
    ):
        assert relay_enabled(env) and not content_enabled(env)


def test_the_old_strip_flag_is_not_read_and_says_so_once(caplog):
    with caplog.at_level(logging.WARNING, logger="legal_harness.flags"):
        for _ in range(2):
            found = relay.settings({"LEGAL_RELAY": "1", "LEGAL_RELAY_STRIP": "0"})
            assert found == relay.Settings(enabled=True, content=False), "STRIP=0 must not turn the policy off"
    [warning] = [r.getMessage() for r in caplog.records]
    assert "LEGAL_RELAY_STRIP" in warning and "LEGAL_RELAY_CONTENT" in warning


def test_settings_reads_both_flags():
    assert relay.settings({}) == relay.Settings(enabled=False, content=False)
    assert relay.settings({"LEGAL_RELAY": "1", "LEGAL_RELAY_CONTENT": "1"}) == relay.Settings(enabled=True, content=True)


# --- what the policy removes ------------------------------------------------------------------------------------------

# (a shape, a sample, what must not be left of it)
CANARIES = [
    ("an email address", "someone@example.com", "someone"),
    ("a bare phone number", "0912345678", "0912345678"),
    ("a bare phone number, international", "+84912345678", "84912345678"),
    ("a bare phone number, no leading zero", "912345678", "912345678"),
    ("a landline, bare", "02438251234", "02438251234"),
    ("a national id", "001099012345", "001099012345"),
    ("a phone number, dotted groups", "0912.345.678", "912.345"),
    ("a phone number, dashed groups", "090-123-4567", "123-4567"),
    ("a phone number, country code and dashes", "+84-912-345-678", "912-345"),
    ("a phone number, country code and dots", "84.90.123.4567", "123.4567"),
    ("a phone number, 3-4-4 groups", "090-1234-5678", "1234-5678"),
    ("a landline, area code in parentheses", "(024)3825-1234", "3825-1234"),
    ("a landline, dashed", "024-3825-1234", "3825-1234"),
    ("a card number", "4111111111111111", "4111111111111111"),
    ("a card number, dashed", "4111-1111-1111-1111", "1111-1111"),
    ("an IPv4 address", "10.20.30.40", "10.20.30.40"),
    ("an IPv6 address", "2001:db8:85a3::8a2e:370:7334", "8a2e"),
    ("a short API key", "sk-abcdefghijklmnop", "abcdefghijklmnop"),
    ("an NVIDIA API key", "nvapi-" + "Ab1_" * 10, "Ab1_Ab1_"),
    ("a GitHub token", "ghp_" + "a1B2" * 9, "a1B2a1B2"),
    ("an AWS access key id", "AKIA" "ABCDEFGHIJKLMNOP", "ABCDEFGHIJKLMNOP"),
    ("an AWS secret access key", "wJalrXUtnFEMI/K7MDENG/" "bPxRfiCYEXAMPLEKEY", "wJalrXUtnFEMI"),
    ("a Google API key", "AIza" + "SyA1234567890abcdefghijklmnopqrstuvwxyz"[:35], "A1234567890"),
    ("a short JWT", "eyJhbGciOi.eyJzdWIiOi.c2lnbmF0dXJl", "c2lnbmF0dXJl"),
    ("a token in a URL's query", "https://h.example/x?token=abc123", "abc123"),
    ("an api key in a URL's query", "https://h.example/x?a=1&api_key=abc123", "abc123"),
    ("a signature in a URL's query", "https://h.example/x?sig=abc123", "abc123"),
    ("a password in a URL's query", "https://h.example/?password=hunter2", "hunter2"),
    ("credentials in a URL's userinfo", "https://user:pw0rd@h.example/p", "pw0rd"),
    ("CJK text", "你好世界", "你好"),
    ("a Vietnamese word", "Việt", "Việt"),
    ("an emoji", "😀", "😀"),
    ("prose", "hello world", "hello"),
    ("a sentence with a tab", "a\tb", "a"),
    ("a compact JSON result of check_validity", '{"ref":"31/2099/QH99","as_of":"2099-06-01","status":"in_force","version":"2099-04-01"}', "in_force"),
    ("a long token", "a" * 49, "aaaaaaaaaa"),
    ("a phone number inside compact JSON", '{"phone":"0912345678"}', "0912345678"),
]


@pytest.fixture(scope="module")
def stripped() -> dict[str, str]:
    samples = [sample for _, sample, _ in CANARIES]
    return dict(zip(samples, through_relay(samples), strict=True))


@pytest.mark.parametrize(("shape", "sample", "secret"), CANARIES, ids=[c[0] for c in CANARIES])
def test_strip_leaves_no_trace_of_a_canary(shape, sample, secret, stripped):
    assert secret not in stripped[sample], f"{shape}: {sample!r} became {stripped[sample]!r}"


def test_a_whole_string_rule_replaces_the_string_and_a_pattern_only_what_it_matched(stripped):
    assert stripped["hello world"] == "[REDACTED]"
    assert stripped["a" * 49] == "[REDACTED]"
    assert stripped["0912345678"] == "[REDACTED]"
    assert stripped["https://h.example/x?token=abc123"].startswith("https://h.example/x")


# --- what it leaves ---------------------------------------------------------------------------------------------------

SURVIVORS = [
    "1b4e28ba-2fa1-4d3b-a3fc-2b0e8f4e6d1a",
    "0190a5d2-7e4c-7a1b-8c3d-5e6f7a8b9c0d",
    "2099-06-01",
    "2099-06-01T12:34:56Z",
    "2099-06-01T07:00:00.123456+07:00",
    "call_Xy12AbCdEfGhIjKlMnOpQrSt",
    "call_1",
    "toolu_01A09q90qw90lq917835lq9",
    "chatcmpl-tool-4f8a2b1c9d3e5f6a7b8c9d0e1f2a3b4c",
    "lc_1b4e28ba-2fa1-4d3b-a3fc-2b0e8f4e6d1a",
    "run-1b4e28ba-2fa1-4d3b-a3fc-2b0e8f4e6d1a-0",
    "4bf92f3577b34da6a3ce929d0e0e4736",
    "00f067aa0ba902b7",
    "a1b2c3d4e5f6",
    "qa-land-0001__AbC12xY",
    "get_provision",
    "search_law",
    "legal-assistant",
    "general-purpose",
    "user",
    "assistant",
    "tool",
    "stop",
    "openai:gpt-4o-mini",
    "gpt-4o-mini-2024-07-18",
    "31/2099/QH99",
    "31/2099/QH99#d7.k1",
    "05/2090/QH90#d7",
    "doc-luat-31-2099-qh99",
    "0.11.2",
    "ATIF-v1.8",
    "[REDACTED]",
]


@pytest.fixture(scope="module")
def survivors() -> dict[str, str]:
    return dict(zip(SURVIVORS, through_relay(SURVIVORS), strict=True))


@pytest.mark.parametrize("identifier", SURVIVORS)
def test_strip_leaves_an_identifier_a_trace_is_read_by(identifier, survivors):
    assert survivors[identifier] == identifier


# --- what the policy cannot see, pinned: a number is not a string, and a digit run against a letter is no run -----------------
# These pass today, on purpose: they hold the README's account of what survives to what the real engine does. A change that
# makes one of them fail is a change to the policy, and to that account.


def test_a_number_in_json_is_not_a_string_and_the_policy_never_scans_it():
    """`{"customer_id": 912345678}` as an int is published as it is (28 hits in a real ATOF file): ids go to tools as strings."""
    numbers = [912345678, 0, 912345678901234, {"customer_id": 912345678, "k": 2}, [912345678, 84912345678]]
    assert through_relay(numbers) == numbers
    assert through_relay(["912345678"]) == ["[REDACTED]"], "the same id as a string is redacted"


@pytest.mark.parametrize(
    "identifier",
    ["KH0123456789", "user_0912345678", "ID0123456789X", "0912345678abc", "a_0912345678", "acct_001099012345_v2"],
)
def test_a_run_of_nine_digits_that_touches_a_letter_or_an_underscore_is_no_run_to_the_digit_rule(identifier):
    """The rule is `\\b\\d{9,}\\b`, and a word boundary is not between a letter, a digit or an underscore and a digit."""
    assert through_relay([identifier]) == [identifier]


@pytest.mark.parametrize(
    ("identifier", "secret"),
    [
        ("KH-0123456789", "0123456789"),
        ("user:0912345678", "0912345678"),
        ("id=0912345678", "0912345678"),
        ("0912345678.", "0912345678"),
        ("(0912345678)", "0912345678"),
        ("/0912345678", "0912345678"),
    ],
)
def test_the_same_run_set_apart_by_a_character_that_is_not_a_word_character_is_redacted(identifier, secret):
    [out] = through_relay([identifier])
    assert secret not in out and "[REDACTED]" in out


# --- the false-positive table -----------------------------------------------------------------------------------------

# Percent of a family's samples left exactly as they were, at least. Random UUIDs and git shas carry a run of twelve
# decimal digits now and then (0.35% of the time), which cannot be told from a national id: that is the 1%.
SURVIVAL_AT_LEAST = {
    "UUID v4": 99.0,
    "UUID v7 (session ids)": 99.0,
    "ISO date": 100.0,
    "ISO timestamp, Z": 100.0,
    "ISO timestamp, offset and fraction": 100.0,
    "OpenAI tool-call id": 100.0,
    "Anthropic tool-use id": 100.0,
    "chat completion id": 100.0,
    "LangChain block id (lc_ + UUID)": 99.0,
    "LangChain message id (run-UUID-0)": 99.0,
    "trace id (32 hex)": 100.0,
    "span id (16 hex)": 99.5,
    "short git sha (7 to 12 hex)": 99.0,
    "Harbor trial name": 100.0,
    "provision id (ASCII act number)": 100.0,
    "version, 3 parts": 100.0,
    "model name": 100.0,
}
# Redacted on purpose, and by which rule: a table that said "survives" for these would mislead.
REDACTED_ON_PURPOSE = {
    "sha-1 (40 hex)": "the AWS secret key detector: any 40-character token has that shape",
    "sha-256 (64 hex)": "the 49-character rule",
    "provision id (with Đ)": "the non-ASCII rule",
    "version, 4 parts": "the IPv4 detector",
    "epoch seconds (10 digits)": "the digit-run rule",
    "epoch milliseconds (13 digits)": "the digit-run rule",
}


@pytest.fixture(scope="module")
def survival() -> dict[str, float]:
    return survival_table()


@pytest.mark.parametrize(("family", "at_least"), sorted(SURVIVAL_AT_LEAST.items()))
def test_identifiers_survive_the_strip_policy(family, at_least, survival):
    assert survival[family] >= at_least, f"{family}: {survival[family]:.1f}% survive, expected {at_least}% or more"


@pytest.mark.parametrize("family", sorted(REDACTED_ON_PURPOSE))
def test_what_the_policy_redacts_on_purpose_it_redacts_whole(family, survival):
    assert survival[family] == 0.0, f"{family}: {REDACTED_ON_PURPOSE[family]}"


def test_every_family_is_either_held_or_redacted_on_purpose(survival):
    assert set(survival) == set(SURVIVAL_AT_LEAST) | set(REDACTED_ON_PURPOSE)


# --- content mode -----------------------------------------------------------------------------------------------------


def test_content_mode_keeps_the_prose_and_the_personal_data_a_team_asked_to_record():
    kept = ["hello world", "someone@example.com", "0912345678", "你好世界", "Thời hạn cấp đổi sổ đỏ", "10.20.30.40"]
    assert through_relay(kept, content=True) == kept


@pytest.mark.parametrize(
    "secret",
    [
        "sk-abcdefghijklmnop",
        "nvapi-" + "Ab1_" * 10,
        "ghp_" + "a1B2" * 9,
        "AKIA" "ABCDEFGHIJKLMNOP",
        "AIza" + "SyA1234567890abcdefghijklmnopqrstuvwxyz"[:35],
        "eyJhbGciOi.eyJzdWIiOi.c2lnbmF0dXJl",
        "https://h.example/x?token=abc123",
        "https://user:pw0rd@h.example/p",
    ],
)
def test_content_mode_still_redacts_credentials(secret):
    [out] = through_relay([secret], content=True)
    assert out != secret
    for part in ("abcdefghijklmnop", "Ab1_Ab1_", "a1B2a1B2", "ABCDEFGHIJKLMNOP", "A1234567890", "c2lnbmF0dXJl", "abc123", "pw0rd"):
        assert part not in out


def test_content_mode_keeps_the_identifiers_too():
    assert through_relay(SURVIVORS, content=True) == SURVIVORS


# --- the config -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("content", [False, True])
def test_the_config_always_carries_a_pii_redaction_component(content, tmp_path):
    config = relay_config(tmp_path, agent_name="a", model_name="m", content=content)
    kinds = [c["kind"] for c in config["components"]]
    assert sorted(kinds) == ["observability", "pii_redaction"]


def test_strip_has_the_whole_string_rules_and_content_does_not(tmp_path):
    def patterns(content):
        config = relay_config(tmp_path, agent_name="a", model_name="m", content=content)
        [pii] = [c for c in config["components"] if c["kind"] == "pii_redaction"]
        return [p["builtin"].get("pattern") for p in pii["config"]["profiles"]]

    assert relay.PROSE in patterns(False) and relay.LONG in patterns(False)
    assert relay.PROSE not in patterns(True) and relay.LONG not in patterns(True)


def test_no_pattern_uses_lookaround_which_relays_regex_engine_refuses():
    for pattern in relay.ALL_PATTERNS:
        assert "(?=" not in pattern and "(?!" not in pattern and "(?<=" not in pattern and "(?<!" not in pattern, pattern


def test_the_builtin_phone_detector_is_not_used_it_redacts_dates_and_a_third_of_uuids(tmp_path):
    config = relay_config(tmp_path, agent_name="a", model_name="m", content=False)
    [pii] = [c for c in config["components"] if c["kind"] == "pii_redaction"]
    assert "phone" not in [p["builtin"].get("detector") for p in pii["config"]["profiles"]]
