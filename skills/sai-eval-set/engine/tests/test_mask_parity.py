"""Masking, held to fixed cases. fixtures/mask/cases.json holds what `mask` answers for each text: the text masked, then
each label to hide replaced, as the report's hider does. Change a pattern and a case fails until the case follows, so no
change to masking goes unseen.

fixtures/mask/structured.json holds the same for structured values: what must not show of a value once it is masked,
and what must still. `show` masks the dumped JSON text, where a credential's key and its value are one string to the
key/value shape; privacy.mask_value, which masks a value string by string for the text a revision replaces, is held to
hide at least as much. Its bare-string cases (a value that is one string, as `show` is given a string field) are
deliberately stricter than `show`: see test_structured_cases_hold_for_the_engines_masking_of_the_dump.

No file here holds a provider-shaped credential whole, so that GitHub's push protection has nothing to block
(scripts/check_provider_literals.py holds the repository to it, and tests/test_no_provider_literals.py runs it): the
fixtures write one character of a prefix as a JSON escape (`sk\\u002d...`, `-----BEGIN RSA PRIVATE\\u0020KEY-----`), which
json.loads reads back as the same text, and this file writes a PEM header as two adjacent literals."""

import json
from collections.abc import Callable
import re
from pathlib import Path

from sai_evalset.privacy import PATTERNS, SECRET_SHAPES, TOKENS, find, mask

# The report's hider, inlined from sai-trace-review's anatomy.py: this engine has no report.
HIDDEN_LABEL = "{hidden}"


def hider(labels: set[str]) -> Callable[[str], str]:
    """Replaces every hidden label, as a whole word (not inside a longer word or number), with {hidden}: a tool's
    server in mcp__<server>__<tool>, a segment of a folder pattern or a place, or a label inside prose."""
    words = sorted({label for label in labels if isinstance(label, str) and label}, key=len, reverse=True)
    pattern = re.compile("|".join(rf"(?<![A-Za-z0-9]){re.escape(word)}(?![A-Za-z0-9])" for word in words)) \
        if words else None

    def hide(text):
        return pattern.sub(HIDDEN_LABEL, text) if pattern and isinstance(text, str) else text

    return hide


FIXTURES = Path(__file__).parent / "fixtures" / "mask"
CASES = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))
STRUCTURED = json.loads((FIXTURES / "structured.json").read_text(encoding="utf-8"))


def test_mask_cases():
    wrong = [{"case": i, "text": case["text"], "engine": got, "file": case["masked"]}
             for i, case in enumerate(CASES) if (got := hider(set(case["hide"]))(mask(case["text"]))) != case["masked"]]
    assert not wrong, wrong


# A private key's body, synthetic: base64 of plain words, never a real key.
KEY_BODY = ("U3ludGhldGljIGtleSBib2R5LCBsaW5lIG9uZS4gTm90IGEgcmVhbCBrZXku",
            "U3ludGhldGljIGtleSBib2R5LCBsaW5lIHR3by4gTm90IGEgcmVhbCBrZXku")


def test_mask_hides_a_private_keys_whole_block():
    """A PEM private key is masked from its BEGIN line through its END line, across lines, whatever their line ends:
    none of its body, nor its END line, survives in a text, in the JSON `show` prints of a value that holds one, or
    masked string by string. A key with no END line after it is cut short, and the rest of the text is masked."""
    from sai_evalset.privacy import mask_value

    key = "-----BEGIN RSA PRIVATE " "KEY-----\n" + "\n".join(KEY_BODY) + "\n-----END RSA PRIVATE KEY-----"
    assert mask(f"The key:\n{key}\nThe rest.") == "The key:\n<secret>\nThe rest."
    assert mask(key.replace("\n", "\r\n")) == "<secret>"
    assert mask(f"two: {key} and {key}") == "two: <secret> and <secret>"
    shown = mask(json.dumps({"private_key": key, "note": "kept"}, ensure_ascii=False, indent=1))
    assert not any(line in shown for line in KEY_BODY) and "END RSA" not in shown and '"note": "kept"' in shown
    assert mask_value({"private_key": key, "note": "kept"}) == {"private_key": "<secret>", "note": "kept"}
    assert mask("Cut short: -----BEGIN PRIVATE " "KEY-----\n" + KEY_BODY[0]) == "Cut short: <secret>"


def test_a_private_key_split_across_strings_is_masked_as_one_block():
    """A key's lines may each be a string of their own: a list's items, or a mapping's values side by side. `show`
    masks the dump it prints of the value as one text (privacy.shown), so the block is masked from its BEGIN line to
    its END line whatever lies between; mask_value hides every string the block touches, keys and all, so it hides no
    less. What stands outside the block still shows."""
    from sai_evalset.privacy import mask_value, shown

    begin, end = "-----BEGIN RSA PRIVATE " "KEY-----", "-----END RSA PRIVATE KEY-----"
    for value in ({"name": "sign", "examples": [begin, *KEY_BODY, end], "note": "kept"},
                  {"name": "sign", "x-begin": begin, "x-body": KEY_BODY[0], "x-more": KEY_BODY[1], "x-end": end,
                   "note": "kept"},
                  [["sign", begin], [KEY_BODY[0]], {"tail": KEY_BODY[1] + "\n" + end}, "kept"]):
        for text in (shown(value), json.dumps(mask_value(value), ensure_ascii=False)):
            assert not any(line in text for line in KEY_BODY) and "END RSA" not in text, text
            assert "sign" in text and "kept" in text, text


def test_a_private_key_cut_short_ends_with_its_string():
    """A key cut short (no END line) is masked through the end of its text, or of the JSON string it stands in: a PEM
    body never holds a quote, so the dump's closing quote ends it, and neither the strings after it are masked with it
    nor the string before the key is masked whole."""
    from sai_evalset.privacy import hidden_by_the_dump, mask_value, shown

    cut = "Rule one.\nRule one.\n-----BEGIN PRIVATE " "KEY-----\n" + KEY_BODY[0]
    assert mask(cut) == "Rule one.\nRule one.\n<secret>"
    assert not hidden_by_the_dump(cut) and mask_value(cut) == "Rule one.\nRule one.\n<secret>"
    assert shown({"prompt": cut, "note": "kept"}) == '{\n "prompt": "Rule one.\\nRule one.\\n<secret>",\n "note": "kept"\n}'
    assert mask_value({"prompt": cut, "note": "kept"}) == {"prompt": "Rule one.\nRule one.\n<secret>", "note": "kept"}
    # In a text that isn't JSON, the key runs to the end, past any escape, and up to a quote the text holds after it.
    assert mask('-----BEGIN PRIVATE ' 'KEY-----\nAB\\"CD') == "<secret>"
    assert mask('-----BEGIN PRIVATE ' 'KEY-----\nABCD" and on') == '<secret>" and on'


def test_an_openpgp_private_key_block_is_masked_whole():
    """An OpenPGP private key's armor is masked as a PEM key is, its BEGIN line through its END line."""
    block = "-----BEGIN PGP PRIVATE " "KEY BLOCK-----\n\n" + "\n".join(KEY_BODY) + "\n-----END PGP PRIVATE KEY BLOCK-----"
    assert mask(f"The key:\n{block}\nThe rest.") == "The key:\n<secret>\nThe rest."
    assert mask("-----BEGIN PGP PUBLIC KEY BLOCK-----\nkept") == "-----BEGIN PGP PUBLIC KEY BLOCK-----\nkept"


SCHEMA = {"type": "object", "properties": {
    "password": {"type": "string", "description": "The account's password.", "default": "correct-horse-battery-staple",
                 "examples": ["FAKEEXAMPLEPASS01", ["FAKENESTEDPASS001"]], "enum": ["FAKEENUMPASS0001"],
                 "const": "FAKECONSTPASS0001"},
    "api_key": {"type": "string", "default": "plain-credential-value-77"},
    "X-Api-Key": {"type": "string", "examples": [{"note": "an example object"}]},
    "mode": {"type": "string", "default": "plain-mode-value", "enum": ["fast-and-cheap"]},
    "token_type": {"type": "string", "default": "plain-token-type"},
    "secret": {"type": "string", "default": "pass word 123"}}}
HIDDEN = ("correct-horse-battery-staple", "FAKEEXAMPLEPASS01", "FAKENESTEDPASS001", "FAKEENUMPASS0001",
          "FAKECONSTPASS0001", "plain-credential-value-77")
KEPT = ("The account's password.", "an example object", "plain-mode-value", "fast-and-cheap", "plain-token-type",
        "pass word 123")


def test_a_credentials_schema_values_are_masked_as_its_values():
    """A JSON schema's property named for a credential (password, api_key, …: privacy.credential_key) carries its name
    down to its values: its default, const, enum and examples, through lists, are each masked as a value beside that
    name, in mask_value, in what `show` prints, and in the key `show --path` masks a string beside. Its description is
    prose, an object among its examples has keys of its own, and a property named otherwise (mode, token_type) is
    none of this."""
    from sai_evalset.privacy import mask_value, shown

    for text in (shown(SCHEMA), json.dumps(mask_value(SCHEMA), ensure_ascii=False), shown(SCHEMA["properties"])):
        assert not [value for value in HIDDEN if value in text], text
        assert all(value in text for value in KEPT), text
    password = SCHEMA["properties"]["password"]
    assert shown(password, "password").count("<secret>") == 5 and shown(password, "mode").count("<secret>") == 0
    assert shown("plain-credential-value-77", "api_key") == "<secret>"


def _overlap(text: str) -> bool:
    spans = [(m.start(), m.end(), kind) for kind, pattern in PATTERNS.items() for m in pattern.finditer(text)]
    return any(a[2] != b[2] and a[0] < b[1] and b[0] < a[1] for a in spans for b in spans)


def test_the_cases_exercise_every_shape_and_kind():
    """A shape, a kind or an overlap that no case has could change unseen: none is left out."""
    assert len(CASES) >= 20
    secrets = [found for case in CASES for kind, found in find(case["text"]) if kind == "secret"]
    for shape in SECRET_SHAPES:
        assert any(re.fullmatch(shape, found) for found in secrets), shape
    for kind, token in TOKENS.items():
        assert any(token in case["masked"] for case in CASES), kind
    assert any(_overlap(case["text"]) for case in CASES)
    assert any(case["hide"] for case in CASES) and any(not case["hide"] for case in CASES)


def _structured_faults(case: dict) -> list[str]:
    """What is wrong with a case, for what `show` prints of its value (privacy.shown)."""
    from sai_evalset.privacy import shown as printed

    dumped = json.dumps(case["value"], ensure_ascii=False, indent=1)
    shown = printed(case["value"])
    listed = case["mustNotContain"] + case.get("mustContain", [])
    faults = [f"{text!r} is not in the value, so it proves nothing" for text in listed if text not in dumped]
    faults += [f"the engine shows {text!r}" for text in case["mustNotContain"] if text in shown]
    faults += [f"the engine hides {text!r}" for text in case.get("mustContain", []) if text not in shown]
    return faults


def test_structured_cases_hold_for_the_engines_masking_of_the_dump():
    """Each case is a value, what must not show once it is masked, and what must still show. Here they hold for what
    `show` prints of the value (privacy.shown): for an object or a list, its JSON dump, its credentials' schema values
    hidden in place, masked whole, so that what `mask` finds across its strings (a private key's lines) is masked as one;
    for a bare string, the string masked as mask_value masks it, where the dump's closing quote completes a credential
    cut short (`--password='abc...`). mask_value has to hide at least what `show` hides."""
    wrong = {i: faults for i, case in enumerate(STRUCTURED) if (faults := _structured_faults(case))}
    assert not wrong, wrong


def test_the_structured_cases_have_every_word_of_the_key_value_shape():
    """The words the shape knows, as a key beside a value, each have a case; so do values it leaves alone."""
    assert len(STRUCTURED) >= 10
    dumped = " ".join(json.dumps(case["value"], ensure_ascii=False).lower() for case in STRUCTURED)
    for word in ("password", "token", "secret", "api_key", "api-key", "apikey", "x-api-key"):
        assert f'"{word}"' in dumped, word
    assert any(case.get("mustContain") for case in STRUCTURED)


def test_the_structured_cases_have_strings_with_no_key_beside_them():
    """The dump closes an array element, or a string on its own, with a quote too: both kinds of string have cases."""
    assert any(isinstance(case["value"], str) for case in STRUCTURED)
    assert any(isinstance(case["value"], list) for case in STRUCTURED)


def test_mask_value_hides_what_the_structured_cases_hide():
    """privacy.mask_value, which masks a value string by string as the report shows the text a revision replaces,
    answers the structured cases, read in its dump: what must not show, and what must still. A revision's text is held
    to it (revisions.py), so a credential masked beside its key, `"token": "…"`, can't reach a suggestion as an address
    carried over from the span."""
    from sai_evalset.privacy import mask_value

    wrong = []
    for i, case in enumerate(STRUCTURED):
        dumped = json.dumps(case["value"], ensure_ascii=False)
        shown = json.dumps(mask_value(case["value"]), ensure_ascii=False)
        wrong += [(i, "shows", text) for text in case["mustNotContain"] if text not in dumped or text in shown]
        wrong += [(i, "hides", text) for text in case.get("mustContain", []) if text not in dumped or text not in shown]
    assert not wrong, wrong


def test_mask_value_hides_a_string_whole_beside_its_key_or_cut_short_by_its_quote():
    """hidden_by_the_dump: the dump `show` prints reads a credential's key and its value as one credential, and its
    closing quote ends a credential the text alone leaves open; a string walked out of a mapping is read beside its
    key."""
    from sai_evalset.privacy import hidden_by_the_dump, mask_value

    hook = "https://hooks.example.com/T0/B0/abcdefgh"
    assert hidden_by_the_dump(hook, "token") and not hidden_by_the_dump(hook) and not hidden_by_the_dump(hook, "url")
    assert mask_value(hook, "token") == "<secret>" and mask_value(hook) == hook
    assert hidden_by_the_dump("run.sh --password='abcdefgh12") and not hidden_by_the_dump("run.sh --password='abc")
    assert mask_value({"api_key": "abcdefghij", "note": "mail person@example.com"}) == {
        "api_key": "<secret>", "note": "mail <email>"}
    assert mask_value({"a@example.com": 1, "<email>": 2, "b@example.com": 3}) == {
        "<email>": 1, "<email> (2)": 2, "<email> (3)": 3}
    assert mask_value([123456789, 123456789.0, 1234567890.5, 42, 1.5, True, None]) == [
        "<number>", "<number>", "<number>.5", 42, 1.5, True, None]
