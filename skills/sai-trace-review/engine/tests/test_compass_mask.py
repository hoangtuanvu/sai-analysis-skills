"""The field-aware masker behind `compass-input` (sai_trace/compass_mask.py): a Langfuse trace body masked so that NeMo
Compass can still read it and a configured model sees no personal data.

Whole-body `privacy.mask_value` breaks a Compass input four ways (spike S1): floats with 9 to 12 fractional digits
become strings; session ids that differ by a phone-shaped number collapse to one id, so Compass merges the sessions; an
input stored as a JSON string with a credential in it becomes invalid JSON, so its tool definitions are lost; and the
`<number>`-style tokens in tool arguments match Compass's placeholder rule, so failed calls raise false findings. Each has
a test here, with the other rules of the design: what is never masked, what is, and how ids are pseudonymized. Synthetic
traces only (compass_data.py)."""

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pytest

from sai_trace.compass_mask import Masker
from sai_trace.gate import Gate
from sai_trace.privacy import find, mask_value, scan
from tests.compass_data import (
    EMAIL,
    OTHER_EMAIL,
    OTHER_ORDER,
    OTHER_PHONE,
    ORDER,
    PASSWORD,
    PHONE,
    PLACEHOLDER,
    SECRET,
    TOKEN,
    TOOLS,
    edge_trace,
    leaves,
    strip_descriptions,
)

KEY = bytes(range(32))
FIXTURES = Path(__file__).parent / "fixtures" / "mask"
TOKEN_SHAPE = re.compile(r"(?:session|user|email|phone|number|secret|name|file)-[a-z]{12,54}")


def masked(trace: dict, **kwargs) -> dict:
    return Masker(KEY, **kwargs).trace(trace)


def observation(trace: dict, ident: str) -> dict:
    return next(o for o in trace["observations"] if o["id"] == ident)


def arguments(call: dict) -> dict:
    return json.loads(call["function"]["arguments"])


# ---- the four ways whole-body masking breaks a Compass input -----------------------------------------------------------

def test_whole_body_mask_value_breaks_a_compass_input_four_ways():
    """The evidence for a masker of its own: mask_value on the whole body turns a float into a string, merges two
    sessions, breaks an input that is a JSON string, and writes the `<number>` token Compass reads as a placeholder."""
    raw = edge_trace()
    whole = mask_value(raw)
    assert isinstance(whole["latency"], float) is False                     # 2.123456789: nine fractional digits
    assert mask_value("session-0912345678") == mask_value("session-0912345679")   # two sessions, one id
    broken = observation(whole, "gen2-0001")["input"]
    with pytest.raises(ValueError):
        json.loads(broken)
    assert PLACEHOLDER.fullmatch(mask_value(ORDER))                         # "<number>"


def test_numbers_stay_numbers_whatever_their_digits():
    """Every numeric field survives with its value and its type: latency, cost, token counts, model parameters, usage and
    cost details, whatever the digits (a float with 12 fractional digits, an int of 10 digits as a seed)."""
    raw = edge_trace()
    out = masked(raw)
    assert out["latency"] == 2.123456789 and isinstance(out["latency"], float)
    assert out["totalCost"] == raw["totalCost"]
    gen = observation(out, "gen1-0001")
    before = observation(raw, "gen1-0001")
    for field in ("latency", "timeToFirstToken", "calculatedTotalCost", "promptTokens", "completionTokens",
                  "totalTokens", "usageDetails", "costDetails", "modelParameters"):
        assert gen[field] == before[field], field
    assert gen["timeToFirstToken"] == 0.123456789012 and isinstance(gen["timeToFirstToken"], float)
    assert gen["costDetails"]["input"] == 0.000012345678
    assert gen["modelParameters"]["seed"] == 1234567890 and isinstance(gen["modelParameters"]["seed"], int)
    assert isinstance(gen["usageDetails"]["input_cache_read"], int)


def test_distinct_sessions_stay_distinct_and_equal_ones_stay_equal():
    """sessionIds that differ only by a phone-shaped number map to different strings (a merge would hide a whole
    conversation from Compass), the same id maps to the same string in every trace, and no raw digit run survives."""
    one = Masker(KEY).trace(edge_trace("edge-0001", "session-0912345678"))
    two = Masker(KEY).trace(edge_trace("edge-0002", "session-0987654321"))
    again = Masker(KEY).trace(edge_trace("edge-0003", "session-0912345678"))
    assert one["sessionId"] != two["sessionId"] and one["sessionId"] == again["sessionId"]
    assert isinstance(one["sessionId"], str) and not (one["sessionId"].startswith("<") and one["sessionId"].endswith(">"))
    assert TOKEN_SHAPE.fullmatch(one["sessionId"])
    text = json.dumps([one, two, again])
    assert "0912345678" not in text and "0987654321" not in text


def test_the_same_masker_gives_one_id_to_one_session_across_traces_and_keeps_the_rest_apart():
    masker = Masker(KEY)
    ids = [masker.trace(edge_trace(f"edge-{n:04d}", f"session-09{n % 3:02d}345678"))["sessionId"] for n in range(9)]
    assert len(set(ids)) == 3 and ids[0] == ids[3] == ids[6] and ids[1] == ids[4] and ids[2] == ids[5]
    assert masker.ids()["session"] == 3


def test_an_input_stored_as_a_json_string_stays_valid_json_with_its_tools():
    """A model call whose input Langfuse stored as a JSON string is decoded, its strings masked, and written back as JSON:
    still a string, still holding the messages and every tool definition Compass reads, the credential hidden."""
    raw = edge_trace()
    text = observation(masked(raw), "gen2-0001")["input"]
    assert isinstance(text, str) and PASSWORD not in text
    parsed = json.loads(text)
    assert parsed["password"] == "<secret>" and parsed["messages"][0]["content"].count("<") == 2
    assert [t.get("function", t).get("name") for t in parsed["tools"]] == ["lookup_order", "send_note"]
    assert strip_descriptions(parsed["tools"][0])["function"]["parameters"]["required"] == ["order_id"]
    assert EMAIL not in text and PHONE not in text


def test_tool_arguments_carry_no_token_compass_reads_as_a_placeholder():
    """The `<email>` / `<number>` tokens match Compass's PLACEHOLDER rule: on a failed call they raise an "unresolved
    placeholder" finding. A value detected in tool arguments gets a token that does not match it, in the call the model
    made (a JSON string) and in the TOOL observation's input alike."""
    out = masked(edge_trace())
    call = observation(out, "gen1-0001")["output"]["tool_calls"][0]
    from_call, from_tool = arguments(call), observation(out, "tool1-0001")["input"]
    assert from_call == from_tool                                           # one value, one token, in both
    for leaf in (from_call["order_id"], from_call["contact"]):
        assert TOKEN_SHAPE.fullmatch(leaf) and not PLACEHOLDER.fullmatch(leaf)
    assert from_call["order_id"].startswith("number-") and from_call["contact"].startswith("email-")
    assert ORDER not in json.dumps(out) and EMAIL not in json.dumps(out)


def test_distinct_values_in_arguments_get_distinct_tokens_so_calls_stay_distinguishable():
    """Compass counts a call repeated with the same arguments as a repeated failure: two calls that differed by an order
    number must still differ once masked."""
    masker = Masker(KEY)
    first = masker.trace(edge_trace("edge-0001", order=ORDER))
    second = masker.trace(edge_trace("edge-0002", order=OTHER_ORDER))
    one, two = (observation(t, f"tool1-000{n}")["input"] for n, t in ((1, first), (2, second)))
    assert one["order_id"] != two["order_id"] and one["contact"] == two["contact"]


def test_a_placeholder_the_agent_wrote_is_left_for_compass_to_find():
    """`<order_id>` as a tool argument is the agent's own unresolved placeholder, the very thing Compass looks for: it holds
    no personal data, so masking keeps it."""
    raw = edge_trace()
    observation(raw, "tool1-0001")["input"] = {"order_id": "<order_id>", "note": "{{customer}}"}
    out = masked(raw)
    assert observation(out, "tool1-0001")["input"] == {"order_id": "<order_id>", "note": "{{customer}}"}


# ---- what is never masked ---------------------------------------------------------------------------------------------

def test_structure_fields_are_left_as_they_were():
    """Ids, traceId, parentObservationId, type, name, times, level, model, environment, tags, a message's role, a tool
    call's id and name, a tool message's tool_call_id and a score's name and value are never masked."""
    raw = edge_trace()
    raw["tags"] = ["prod", "v2"]
    raw["environment"] = "default"
    raw["scores"] = [{"id": "score-1", "traceId": raw["id"], "name": "helpfulness", "value": 0.8, "dataType": "NUMERIC",
                      "source": "API", "timestamp": raw["timestamp"], "createdAt": raw["timestamp"],
                      "updatedAt": raw["timestamp"], "environment": "default", "comment": f"call {PHONE} about it"}]
    gen = observation(raw, "gen1-0001")
    gen["input"]["messages"].append({"role": "tool", "tool_call_id": "call_1", "content": "ok"})
    for o in raw["observations"]:
        o["traceId"], o["environment"] = raw["id"], "default"
    out = masked(raw)
    for field in ("id", "name", "timestamp", "tags", "environment", "public"):
        assert out[field] == raw[field], field
    for before, after in zip(raw["observations"], out["observations"], strict=True):
        for field in ("id", "traceId", "parentObservationId", "type", "name", "startTime", "endTime", "level", "model",
                      "environment"):
            assert after[field] == before[field], (before["id"], field)
    messages = observation(out, "gen1-0001")["input"]["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "tool"] and messages[2]["tool_call_id"] == "call_1"
    call = observation(out, "gen1-0001")["output"]["tool_calls"][0]
    assert call["id"] == "call_1" and call["type"] == "function" and call["function"]["name"] == "lookup_order"
    score = out["scores"][0]
    assert (score["name"], score["value"], score["id"]) == ("helpfulness", 0.8, "score-1")
    assert PHONE not in json.dumps(score) and "<phone>" in score["comment"]


def test_a_tool_schema_keeps_its_structure_and_loses_only_its_prose():
    """names, parameter types, properties, required and enum survive exactly, numbers in the schema (a `maximum` of ten
    digits) stay numbers; the descriptions are masked as text, and a credential-named property's default and enum are
    masked as the credential they carry."""
    out = masked(edge_trace())
    tools = observation(out, "gen1-0001")["input"]["tools"]
    got, want = strip_descriptions(tools), strip_descriptions(json.loads(json.dumps(TOOLS)))
    for tree in (got, want):
        for key in ("default", "enum"):
            tree[0]["function"]["parameters"]["properties"]["api_key"].pop(key)
    assert got == want
    props = tools[0]["function"]["parameters"]["properties"]
    assert props["limit"]["maximum"] == 1234567890 and props["mode"]["enum"] == ["fast", "full"]
    assert props["order_id"]["description"] == "Order number, as the customer gave it"
    assert OTHER_EMAIL not in json.dumps(tools) and "<email>" in tools[0]["function"]["description"]
    assert TOKEN not in json.dumps(tools)


def test_json_encoded_tool_definitions_are_masked_and_still_decode():
    raw = edge_trace()
    gen = observation(raw, "gen1-0001")
    gen["input"]["tools"] = [json.dumps(TOOLS[0]), json.dumps(TOOLS[1])]
    out = observation(masked(raw), "gen1-0001")["input"]["tools"]
    assert all(isinstance(t, str) for t in out)
    first = json.loads(out[0])
    assert first["function"]["name"] == "lookup_order" and OTHER_EMAIL not in out[0]
    assert out[1] == json.dumps(TOOLS[1])                                   # nothing to mask: the same bytes


# ---- what is masked ---------------------------------------------------------------------------------------------------

def test_message_content_tool_output_status_metadata_and_comments_are_masked_as_text():
    raw = edge_trace()
    observation(raw, "tool1-0001")["metadata"] = {"note": f"mail {EMAIL}", "count": 5, "nested": {"phone": PHONE}}
    out = masked(raw)
    gen = observation(out, "gen1-0001")
    assert gen["input"]["messages"][1]["content"] == "Call me on <phone> or mail <email>"
    tool = observation(out, "tool1-0001")
    assert tool["output"] == {"error": "not found; customer phone <phone>"}
    assert tool["statusMessage"] == "Order <number> not found"
    assert tool["metadata"] == {"note": "mail <email>", "count": 5, "nested": {"phone": "<phone>"}}
    assert out["input"]["messages"][0]["content"] == "Call me on <phone> or mail <email>"
    assert observation(out, "root-0001")["input"]["messages"][0]["content"] == "Call me on <phone> or mail <email>"


def test_a_secret_is_masked_whole_in_text_and_beside_its_key():
    raw = edge_trace(user_text=f"my key is {SECRET}")
    observation(raw, "tool1-0001")["output"] = {"password": PASSWORD, "note": "kept"}
    out = masked(raw)
    text = json.dumps(out)
    assert SECRET not in text and PASSWORD not in text
    assert observation(out, "tool1-0001")["output"] == {"password": "<secret>", "note": "kept"}


def test_json_encoded_strings_are_decoded_masked_and_written_back_as_json():
    """In a message, a tool result or an argument: a string that is a JSON object or list has its leaves masked and is
    written back as JSON (still valid, still a string). One with nothing to mask keeps its exact bytes, and a JSON string
    inside a JSON string is masked too."""
    plain = '{"a":1,"b":[true,null]}'
    nested = json.dumps({"inner": json.dumps({"mail": EMAIL, "n": 3}), "list": [PHONE]})
    raw = edge_trace()
    tool = observation(raw, "tool1-0001")
    tool["output"] = json.dumps({"rows": [{"email": EMAIL}], "total": 1})
    observation(raw, "gen1-0001")["input"]["messages"][1]["content"] = nested
    observation(raw, "root-0001")["output"] = plain
    out = masked(raw)
    assert json.loads(observation(out, "tool1-0001")["output"]) == {"rows": [{"email": "<email>"}], "total": 1}
    content = observation(out, "gen1-0001")["input"]["messages"][1]["content"]
    decoded = json.loads(content)
    assert json.loads(decoded["inner"]) == {"mail": "<email>", "n": 3} and decoded["list"] == ["<phone>"]
    assert observation(out, "root-0001")["output"] == plain


def test_a_string_that_only_looks_like_json_is_text():
    raw = edge_trace(user_text="{not json: " + EMAIL)
    out = masked(raw)
    assert observation(out, "gen1-0001")["input"]["messages"][1]["content"] == "{not json: <email>"


def test_dict_keys_that_are_personal_data_are_pseudonymized_without_losing_a_value():
    out = Masker(KEY).content({EMAIL: 1, OTHER_EMAIL: 2, "plain": 3})
    assert sorted(out.values()) == [1, 2, 3] and "plain" in out
    assert all(TOKEN_SHAPE.fullmatch(k) for k in out if k != "plain")
    assert EMAIL not in json.dumps(out) and OTHER_EMAIL not in json.dumps(out)


def test_long_integers_in_content_become_integers_of_eight_digits_unless_the_key_is_a_measure():
    """An integer of nine digits or more (a phone number, an ID, an account) is replaced by an integer, so a schema that says
    `integer` still fits, of eight digits: below what any detector reads as a number, and keyed, so one number is one
    integer. An integer beside a key that names a time, a size, a count or a cost is a quantity, and stays."""
    masker = Masker(KEY)
    out = masker.content({"id_number": 123456789012, "phone": 912345678, "same": 123456789012, "other": 123456789013,
                          "count": 12345678, "huge": 1234567890123, "flag": True, "ratio": 1234567890.5, "neg": -123456789,
                          "created_at": 1767603600123, "size_bytes": 987654321012, "items": [912345678, 5]})
    for field in ("id_number", "phone", "huge", "neg"):
        assert isinstance(out[field], int) and len(str(abs(out[field]))) == 8, field
    assert out["neg"] < 0 and out["same"] == out["id_number"] and out["other"] != out["id_number"]
    assert out["items"] == [out["phone"], 5]
    assert (out["count"], out["flag"], out["ratio"]) == (12345678, True, 1234567890.5)
    assert (out["created_at"], out["size_bytes"]) == (1767603600123, 987654321012)
    # same, other, huge, neg and one in `items` are long numbers; id_number and phone name personal data: counted as that
    assert (masker.masked["long_number"], masker.masked["pii"]) == (5, 2)


def test_session_and_user_ids_in_metadata_follow_the_trace_pseudonyms():
    """LangChain's Langfuse handler copies the session and user into every observation's metadata: they must not keep
    the raw value, and they must equal the trace's own pseudonym of the same id."""
    raw = edge_trace("edge-0001", "session-alpha", user_id="user-alpha")
    observation(raw, "gen1-0001")["metadata"] = {"langfuse_session_id": "session-alpha", "langfuse_user_id": "user-alpha",
                                                  "session_id": "session-alpha", "ls_provider": "synthetic"}
    out = masked(raw)
    meta = observation(out, "gen1-0001")["metadata"]
    assert meta["langfuse_session_id"] == meta["session_id"] == out["sessionId"]
    assert meta["langfuse_user_id"] == out["userId"] and meta["ls_provider"] == "synthetic"


def test_the_masked_trace_holds_no_personal_data_the_engine_can_find():
    raw = edge_trace(user_text=f"{PHONE} / {OTHER_PHONE} / {EMAIL} / {ORDER} / {SECRET}")
    out = masked(raw)
    found = {leaf: scan(leaf) for leaf in leaves(out) if any(scan(leaf).values())}
    assert not found, found


def test_the_text_mode_hides_everything_the_engines_own_mask_hides_on_its_cases():
    """The masker is a superset of `mask`: on the texts the engine holds `mask` to, nothing it finds survives the masker's
    text mode (the decimals of a fraction, meant to stay, aside)."""
    cases = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))
    masker = Masker(KEY)
    left = []
    for i, case in enumerate(cases):
        if case["hide"]:
            continue
        out = masker.text(case["text"])
        for kind, value in find(case["text"]):
            parts = [value]
            if kind == "secret" and not re.fullmatch(r"[A-Za-z0-9+/=_.\-]+", value):
                parts = [t for t in re.findall(r"[A-Za-z0-9+/=_.\-]{10,}", value) if any(c.isdigit() for c in t)]
            if kind == "long_number" and "." + value in case["text"]:
                continue
            left += [(i, kind, part) for part in parts if part in out and f"-{part}" not in case["text"]]
    assert not left, left


def test_credentials_in_the_structured_cases_are_hidden():
    """The engine's structured cases, a credential beside its key in a value (a private key split across the value's
    strings among them), hold for the masker's own walk: nothing that must not show does. What the engine leaves visible
    (`mustContain`: a `token_type` of seventeen capitals) is not held: the masker hides every value beside a key that has
    token, secret, key, pass, auth, cookie or session in its words, as the egress layer reads them."""
    cases = json.loads((FIXTURES / "structured.json").read_text(encoding="utf-8"))
    wrong = []
    for i, case in enumerate(cases):
        shown = json.dumps(Masker(KEY).content(case["value"]), ensure_ascii=False)
        wrong += [(i, "shows", text) for text in case["mustNotContain"] if text in shown]
    assert not wrong, wrong


def test_a_private_key_split_across_the_blocks_of_a_message_is_hidden_wherever_it_is():
    """Lines of a key in separate content blocks, or arguments, or a tool's output list: each block it touches is hidden,
    in the text style and in the pseudonym style of arguments; what stands beside the key is kept."""
    body = ("U3ludGhldGljIGtleSBib2R5LCBsaW5lIG9uZS4gTm90IGEgcmVhbCBrZXku",
            "U3ludGhldGljIGtleSBib2R5LCBsaW5lIHR3by4gTm90IGEgcmVhbCBrZXku")
    blocks = [{"type": "text", "text": "-----BEGIN RSA PRIVATE " "KEY-----"}, {"type": "text", "text": body[0]},
              {"type": "text", "text": body[1] + "\n-----END RSA PRIVATE KEY-----"}, {"type": "text", "text": "kept"}]
    raw = edge_trace()
    observation(raw, "gen1-0001")["input"]["messages"][1]["content"] = blocks
    observation(raw, "tool1-0001")["input"] = {"lines": [b["text"] for b in blocks]}
    observation(raw, "tool1-0001")["output"] = {"lines": [b["text"] for b in blocks]}
    text = json.dumps(masked(raw))
    assert not any(part in text for part in (*body, "END RSA", "BEGIN RSA"))
    out = masked(raw)
    assert observation(out, "gen1-0001")["input"]["messages"][1]["content"][-1] == {"type": "text", "text": "kept"}
    assert observation(out, "tool1-0001")["output"]["lines"][-1] == "kept"
    assert observation(out, "tool1-0001")["input"]["lines"][-1] == "kept"
    assert observation(out, "tool1-0001")["input"]["lines"][0].startswith("secret-")


# ---- pseudonyms -------------------------------------------------------------------------------------------------------

def test_a_pseudonym_is_keyed_consistent_and_distinct_for_distinct_inputs():
    one, other = Masker(KEY), Masker(bytes(reversed(KEY)))
    a = one.trace(edge_trace("edge-0001", "session-alpha", user_id="user-alpha"))
    b = one.trace(edge_trace("edge-0002", "session-bravo", user_id="user-bravo"))
    assert a["sessionId"] != b["sessionId"] and a["userId"] != b["userId"] and a["sessionId"] != a["userId"]
    assert a["sessionId"] == Masker(KEY).trace(edge_trace("edge-0009", "session-alpha"))["sessionId"]   # keyed: same key
    assert a["sessionId"] != other.trace(edge_trace("edge-0001", "session-alpha"))["sessionId"]         # other key, other id
    assert "alpha" not in json.dumps(a) and TOKEN_SHAPE.fullmatch(a["userId"])


def test_a_random_key_by_default_so_two_bundles_do_not_agree():
    a = Masker().trace(edge_trace(session="session-alpha"))["sessionId"]
    b = Masker().trace(edge_trace(session="session-alpha"))["sessionId"]
    assert a != b and TOKEN_SHAPE.fullmatch(a) and TOKEN_SHAPE.fullmatch(b)


def test_pseudonyms_stay_distinct_even_when_their_digests_collide():
    """Distinct inputs give distinct ids whatever the digest length: with a one-digit digest (16 values) 300 inputs still
    get 300 different ids, the digest lengthened for the later ones."""
    masker = Masker(KEY, digits=1)
    ids = [masker.trace(edge_trace(f"edge-{n:04d}", f"session-{n}"))["sessionId"] for n in range(300)]
    assert len(set(ids)) == 300 and all(re.fullmatch(r"session-[a-z]+", i) for i in ids)


def test_a_missing_or_empty_session_stays_missing_so_traces_do_not_merge():
    """Compass reads a trace without a session as a conversation of its own: an empty or absent sessionId is left as it
    is, never given a pseudonym that would put every such trace in one conversation."""
    masker = Masker(KEY)
    empty = masker.trace(edge_trace(session=""))
    missing = masker.trace(edge_trace("edge-0002", session=None, user_id=None))
    assert empty["sessionId"] == "" and "sessionId" not in missing and "userId" not in missing
    assert masker.ids() == {"session": 0, "user": 1, "id": 0}


def test_an_id_that_is_personal_data_is_pseudonymized_wherever_it_is_used():
    """A tool call id (and the tool message that answers it), an observation id and a parent id with a phone number in them
    are replaced, the same way everywhere, so Compass still links call, result and parent; ordinary ids are untouched."""
    raw = edge_trace()
    raw["id"] = "trace-0912345678"
    call = observation(raw, "gen1-0001")["output"]["tool_calls"][0]
    call["id"] = "call_0987654321"
    raw["observations"].append({"id": "obs-0912345678", "parentObservationId": "root-0001", "type": "SPAN", "name": "extra",
                                "startTime": raw["observations"][0]["startTime"]})
    raw["observations"][2]["parentObservationId"] = "obs-0912345678"
    observation(raw, "gen1-0001")["input"]["messages"].append({"role": "tool", "tool_call_id": "call_0987654321",
                                                                "content": "ok"})
    out = masked(raw)
    assert out["id"] != "trace-0912345678" and "0912345678" not in json.dumps(out) and "0987654321" not in json.dumps(out)
    gen = observation(out, "gen1-0001")
    assert gen["output"]["tool_calls"][0]["id"] == gen["input"]["messages"][-1]["tool_call_id"] != "call_0987654321"
    extra = next(o for o in out["observations"] if o["name"] == "extra")
    assert out["observations"][2]["parentObservationId"] == extra["id"] and extra["id"] != "obs-0912345678"
    assert out["observations"][0]["id"] == "root-0001" and gen["id"] == "gen1-0001"


# ---- names ------------------------------------------------------------------------------------------------------------

def test_hidden_names_are_masked_as_whole_words_in_any_case_and_without_accents():
    masker = Masker(KEY, hide=["Jane Roe", "Nguyễn Văn An"])
    text = masker.text("Jane Roe and jane  roe, JANE ROE; Janet Roester; nguyen van an; Nguyễn Văn An; Nguyễn Văn Anh")
    assert text == "<name> and <name>, <name>; Janet Roester; <name>; <name>; Nguyễn Văn Anh"
    decomposed = unicodedata.normalize("NFD", "Nguyễn Văn An")
    assert masker.text(f"hi {decomposed}!") == "hi <name>!"
    assert masker.masked["name"] == 6


def test_a_hidden_name_is_masked_in_text_and_in_structure_as_one_token():
    """A name a person listed is masked wherever a string is: in text, and in a tool's name, its properties and its call's
    arguments too, where the same name gets the same token, so what Compass matches against each other still matches."""
    raw = edge_trace(user_text="Hello, I am Jane Roe")
    out = masked(raw, hide=["Jane Roe", "lookup_order", "order_id"])
    assert observation(out, "gen1-0001")["input"]["messages"][1]["content"] == "Hello, I am <name>"
    gen = observation(out, "gen1-0001")
    definition = gen["input"]["tools"][0]["function"]
    call = gen["output"]["tool_calls"][0]
    named = [k for k in definition["parameters"]["properties"] if TOKEN_SHAPE.fullmatch(k)]
    assert TOKEN_SHAPE.fullmatch(definition["name"]) and call["function"]["name"] == definition["name"]
    assert observation(out, "tool1-0001")["name"] == definition["name"]
    assert len(named) == 1 and named[0] in definition["parameters"]["required"] and named[0] in arguments(call)
    assert "lookup_order" not in json.dumps(out) and "order_id" not in json.dumps(out)


def test_a_hidden_name_in_tool_arguments_gets_a_token_that_is_not_a_placeholder():
    raw = edge_trace()
    observation(raw, "tool1-0001")["input"] = {"customer": "Jane Roe", "note": "ask Jane Roe or John Doe"}
    out = masked(raw, hide=["Jane Roe", "John Doe"])
    args = observation(out, "tool1-0001")["input"]
    assert TOKEN_SHAPE.fullmatch(args["customer"]) and args["customer"].startswith("name-")
    assert not PLACEHOLDER.fullmatch(args["customer"])
    first, second = re.fullmatch(r"ask (name-[a-z]+) or (name-[a-z]+)", args["note"]).groups()
    assert first == args["customer"] and second != first                    # one name, one token; two names, two


def test_a_hidden_name_inside_an_address_leaves_no_rest_of_the_address():
    """The address is masked as an address and covers the name, so the part of it outside the name doesn't show."""
    masker = Masker(KEY, hide=["jane"])
    assert masker.text("write to jane.roe@example.com, or ask Jane") == "write to <email>, or ask <name>"
    assert masker.masked == Counter({"email": 1, "name": 1})


def test_a_short_name_to_hide_is_refused():
    with pytest.raises(ValueError, match="at least 2 characters"):
        Masker(KEY, hide=["A"])


# ---- counts -----------------------------------------------------------------------------------------------------------

def test_the_masker_counts_each_kind_it_replaced_and_each_id_it_pseudonymized():
    masker = Masker(KEY, hide=["Jane Roe"])
    masker.trace(edge_trace(user_text=f"Jane Roe: {PHONE}, {EMAIL}, {SECRET}"))
    counts = masker.masked
    assert set(counts) >= {"email", "phone", "long_number", "secret", "name"}
    assert counts["name"] >= 1 and counts["phone"] >= 1 and counts["secret"] >= 1 and counts["email"] >= 1
    assert counts["long_number"] >= 1                                       # the order number, in the status message
    assert masker.ids() == {"session": 1, "user": 1, "id": 0}


def test_counting_does_not_depend_on_the_memo():
    """The same text seen again is counted again: the memo of results never drops a count."""
    masker = Masker(KEY)
    for _ in range(3):
        masker.text(f"mail {EMAIL}")
    assert masker.masked["email"] == 3


# ---- robustness -------------------------------------------------------------------------------------------------------

def test_a_trace_with_unexpected_shapes_is_masked_not_crashed():
    raw = edge_trace()
    raw["metadata"] = "just a string " + EMAIL
    raw["scores"] = "not a list"
    raw["tags"] = "prod"
    observation(raw, "tool1-0001")["input"] = f"plain {EMAIL}"
    observation(raw, "tool1-0001")["output"] = [1, "x", None, {"k": EMAIL}]
    observation(raw, "gen1-0001")["input"] = None
    observation(raw, "root-0001")["metadata"] = None
    out = masked(raw)
    assert EMAIL not in json.dumps(out)


def test_an_unknown_field_is_content_and_is_masked():
    raw = edge_trace()
    raw["customField"] = {"owner": EMAIL}
    observation(raw, "gen1-0001")["extra"] = f"call {PHONE}"
    out = masked(raw)
    assert out["customField"] == {"owner": "<email>"} and observation(out, "gen1-0001")["extra"] == "call <phone>"


def test_a_value_nested_too_deep_is_refused_not_left_unmasked():
    deep: object = EMAIL
    for _ in range(400):
        deep = [deep]
    raw = edge_trace()
    observation(raw, "tool1-0001")["output"] = deep
    with pytest.raises(ValueError, match="nested"):
        masked(raw)


def test_masking_does_not_change_the_trace_it_is_given():
    raw = edge_trace()
    before = json.dumps(raw)
    masked(raw)
    assert json.dumps(raw) == before


def test_a_repeated_prompt_is_masked_each_time_it_appears_and_counted_each_time():
    """Tool descriptions and system prompts repeat in every call of a trace; the masker remembers what it did to a text,
    and still counts it each time."""
    masker = Masker(KEY)
    prompt = ("You are a careful assistant. " * 100) + EMAIL
    raws = [edge_trace(f"edge-{n:04d}", user_text=prompt) for n in range(40)]
    outs = [masker.trace(r) for r in raws]
    assert all(EMAIL not in json.dumps(o) for o in outs)
    assert masker.masked["email"] >= 40


# ---- the gate after masking -------------------------------------------------------------------------------------------

def test_the_gate_finds_nothing_in_a_masked_trace_and_what_a_raw_one_holds():
    """A last look at what is written, by code that shares nothing with the masker (gate.py): nothing is left in a masked
    trace; a raw one shows what it holds."""
    raw = edge_trace(user_text=f"{PHONE} / {EMAIL} / {SECRET}")
    gate = Gate(raw=[raw])
    assert gate.trace(Masker(KEY).trace(raw)) == []
    assert {f.kind for f in gate.trace(raw)} >= {"email", "number", "secret"}


def test_the_gate_does_not_read_the_tokens_the_masker_writes_as_personal_data():
    """A credential's token beside its key in a JSON string (`"password": "<secret>"`) reads as a credential to a key and
    value reader; the masker's own tokens are not findings."""
    out = Masker(KEY).trace(edge_trace())
    assert '"password": "<secret>"' in observation(out, "gen2-0001")["input"]
    assert Gate().trace(out) == []


def test_memory_is_bounded_by_characters_not_by_the_number_of_texts():
    """Prompts repeat, so the masker remembers what it did to a text; it never holds more than a fixed number of characters
    of them, and a text it did not remember is read again with the same result."""
    masker = Masker(KEY, memo_chars=2_000)
    texts = [f"{'x' * 300} {n} mail {EMAIL}" for n in range(30)]
    first = [masker.text(t) for t in texts]
    assert masker.remembered() <= 2_000
    assert [masker.text(t) for t in texts] == first and masker.masked["email"] == 60


def test_a_time_or_an_enum_that_is_not_one_is_masked_like_content():
    """Times, types and levels are left as they are only where they are what they claim: a time that matches the export's
    forms, a plain word. A malformed export that puts personal data there has it masked, and the gate sees nothing left."""
    raw = edge_trace()
    gen = observation(raw, "gen1-0001")
    gen["endTime"], gen["type"], gen["level"] = f"call {PHONE}", EMAIL, "0987654321 x"
    raw["scores"] = [{"id": "s", "traceId": raw["id"], "name": "n", "value": 1, "dataType": OTHER_EMAIL,
                      "source": "API", "createdAt": f"at {PHONE}"}]
    masker = Masker(KEY)
    out = masker.trace(raw)
    text = json.dumps(out)
    assert not any(secret in text for secret in (PHONE, EMAIL, OTHER_EMAIL, "0987654321"))
    assert Gate().trace(out) == []


def test_a_nanosecond_time_with_an_offset_is_a_time_and_not_an_id_number():
    """`2026-01-05T09:00:00.123456789+07:00` holds nine digits that the ID-number pattern would read: a time that matches the
    export's forms is never masked, and never a finding of the gate."""
    raw = edge_trace()
    gen = observation(raw, "gen1-0001")
    gen["startTime"] = gen["endTime"] = "2026-01-05T09:00:00.123456789+07:00"
    masker = Masker(KEY)
    out = masker.trace(raw)
    assert observation(out, "gen1-0001")["startTime"] == "2026-01-05T09:00:00.123456789+07:00"
    assert Gate().trace(out) == []


def test_a_field_that_is_only_called_like_structure_is_content_and_gets_the_name_list():
    """Only what Compass matches on is structure (role, type, the ids that link a call to its result): a free-text field a
    tool wrote that happens to be called `object` or `finish_reason` is content, so a hidden name in it is masked."""
    out = Masker(KEY, hide=["Jane Roe"]).content({"object": "invoice for Jane Roe", "finish_reason": "Jane Roe asked",
                                                    "role": "user"})
    assert out == {"object": "invoice for <name>", "finish_reason": "<name> asked", "role": "user"}


def test_numbers_in_metadata_are_never_replaced_whatever_their_digits():
    """Metadata is strings-only masking: a duration in nanoseconds or a count of ten digits is the client's own number."""
    raw = edge_trace()
    observation(raw, "gen1-0001")["metadata"] = {"duration_ns": 1234567890, "nested": {"bytes": 987654321012}, "ok": True}
    out = masked(raw)
    assert observation(out, "gen1-0001")["metadata"] == {"duration_ns": 1234567890, "nested": {"bytes": 987654321012},
                                                          "ok": True}


def test_a_name_with_characters_a_pattern_reads_is_matched_as_written():
    masker = Masker(KEY, hide=["O'Brien (QA)", "A+B Ltd.", "x[1]"])
    assert masker.text("ask O'Brien (QA), then A+B Ltd. about x[1].") == "ask <name>, then <name>. about <name>."
    assert masker.text("A+B Ltdx and AB Ltd.") == "A+B Ltdx and <name>."      # its words joined are the name too


