"""Personal data the first finders did not see (the round-2 review, MEDIUM 5 to 7 and LOW 8): a phone number written with
any connector (`0912/345/678`, `0912_345_678`), with a default-ignorable character in it (a combining grapheme joiner, a
variation selector, a keycap), as words ("không chín một hai..."), as a whole float (`912345678.0`); an address written as
words; a licence plate, a passport number, an IP address, a MAC address, a pair of coordinates, a date of birth beside its
label; a value beside a key that names personal data whatever its shape (`customer_name`, `ho_ten`, `address`, `dob`); a
base64 string that decodes to something personal; and the names of fields the engine does not know.

Each form is a test, from the reviewer's probes; so is each text that looks a little like one and must come out as it went
in.
Synthetic values only."""

import base64
import json

import pytest

from sai_trace.compass_mask import Masker
from sai_trace.gate import Gate
from tests.compass_data import tiny

KEY = bytes(range(32))
NBSP = " "


def masked(content) -> str:
    raw = tiny("trace-0001", "s1")
    raw["observations"][1]["input"] = {"messages": [{"role": "tool", "tool_call_id": "c1", "name": "t", "content": content}]}
    out = Masker(KEY).trace(raw)
    return json.dumps(out["observations"][1]["input"], ensure_ascii=False)


# ---- in text ------------------------------------------------------------------------------------------------------------

B64_EMAIL = base64.b64encode(b"jane.roe@example.com").decode()
B64_JSON = base64.b64encode(json.dumps({"email": "jane.roe@example.com", "phone": "0912345678"}).encode()).decode()
B64_URL = base64.urlsafe_b64encode(b'{"password":"S3cr3tPa55w0rd","email":"jane.roe@example.com"}').decode().rstrip("=")

TEXT = {
    "phone with slashes": ("Call 0912/345/678 now", ("345/678",)),
    "phone with underscores": ("Call 0912_345_678 now", ("345_678",)),
    "phone with commas": ("Call 0912,345,678 now", ("345,678",)),
    "phone with colons": ("Call 0912:345:678 now", ("345:678",)),
    "phone with pipes": ("Call 0912|345|678 now", ("345|678",)),
    "phone with semicolons": ("Call 0912;345;678 now", ("345;678",)),
    "phone in bold": ("Call 0912 **345** 678 now", ("345",)),
    "citizen id with dots": ("CCCD 0791.2345.6789", ("2345.6789",)),
    "card with dots": ("Card 4111.1111.1111.1111", ("1111.1111",)),
    "card with slashes": ("Card 4111/1111/1111/1111", ("1111/1111",)),
    "phone with a combining grapheme joiner": ("Call 0912͏345͏678 now", ("345",)),
    "phone with a variation selector": ("Call 0912️345️678 now", ("345",)),
    "phone with a hangul filler": ("Call 0912ㅤ345ㅤ678 now", ("345",)),
    "phone with a mongolian selector": ("Call 0912᠋345᠋678 now", ("345",)),
    "phone as keycaps": ("SĐT: 0️⃣9️⃣1️⃣2️⃣3️⃣4️⃣5️⃣6️⃣7️"
                         "⃣8️⃣", ("3️", "3⃣")),
    "phone in Vietnamese words": ("Số của tôi là không chín một hai ba bốn năm sáu bảy tám", ("ba bốn năm", "không chín")),
    "phone in English words": ("Call zero nine one two three four five six seven eight", ("three four five",)),
    "phone in mixed words and digits": ("Call 0 chín 1 hai 3 4 năm 6 bảy 8", ("chín 1 hai",)),
    "a car plate": ("Xe biển số 30A-123.45 của anh", ("30A-123.45", "123.45")),
    "a car plate, other series": ("Xe 51F-678.90 đậu ở cổng", ("51F-678.90",)),
    "a motorbike plate": ("Xe máy 29-B1 123.45", ("29-B1 123.45",)),
    "a motorbike plate with a number": ("Biển số 59X1-12345", ("59X1-12345",)),
    "a passport": ("Hộ chiếu số C1234567", ("C1234567",)),
    "a passport of eight digits": ("Passport B12345678", ("B12345678",)),
    "an IPv4 address": ("Client IP 203.0.113.77 logged", ("203.0.113.77",)),
    "an IPv6 address": ("Client IP 2001:db8:85a3::8a2e:370:7334", ("2001:db8:85a3",)),
    "an IPv6 address in full": ("from 2001:0db8:85a3:0000:0000:8a2e:0370:7334 today", ("2001:0db8",)),
    "a MAC address": ("MAC 00:1A:2B:3C:4D:5E", ("00:1A:2B:3C:4D:5E",)),
    "coordinates": ("Location 21.028511, 105.804817", ("21.028511", "105.804817")),
    "a date of birth": ("Ngày sinh: 15/08/1990", ("15/08/1990",)),
    "a date of birth, ISO": ("DOB 1990-08-15", ("1990-08-15",)),
    "a date of birth in English": ("Date of birth: 15 Aug 1990 (born 15.08.1990)", ("15.08.1990",)),
    "a year of birth": ("sinh năm 1990 tại Hà Nội", ("1990",)),
    "an address after its label": ("Địa chỉ: số 12 ngõ 34 đường Láng Hạ, phường Thành Công", ("Láng Hạ", "ngõ 34")),
    "an address in English": ("Address: 221B Baker Street, Hanoi 100000", ("221B Baker",)),
    "an address in a log line": ("order 17 address=12 Lang Ha, Ba Dinh, HN status=ok", ("Lang Ha",)),
    "an address in quotes": ('log "address": "12 Lang Ha, Ba Dinh", "status": "ok"', ("Lang Ha",)),
    "an address to deliver to": ("Deliver to: Tower B, 5 Pham Hung, Hanoi", ("Tower B", "Pham Hung")),
    "an e-mail with a combining accent in the local part": ("mail jan\u0301e.roe@example.com", ("jan",)),
    "an e-mail with an enclosing mark in the local part": ("mail jan\u20ddne.roe@example.com", ("jan",)),
    "an address after ship to, no colon": ("Ship to 221B Baker Street, Hanoi 100000", ("221B Baker",)),
    "an address after deliver to, no colon": ("please deliver to 5 Pham Hung, Hanoi", ("Pham Hung",)),
    "an e-mail with at and dot as words": ("mail jane.roe at example dot com please", ("jane.roe",)),
    "an e-mail with [@]": ("mail jane.roe [@] example.com", ("jane.roe",)),
    "an e-mail with an ideographic dot": ("mail jane.roe＠example。com", ("jane.roe",)),
    "an e-mail with a halfwidth dot": ("mail jane.roe@example｡com", ("jane.roe",)),
    "an e-mail with a hex escape": ("mail jane.roe\\x40example.com", ("jane.roe",)),
    "an e-mail percent-encoded four times": ("mail jane.roe%25252540example.com", ("jane.roe",)),
    "an e-mail with entities four times": ("mail jane.roe&amp;amp;amp;#64;example.com", ("jane.roe",)),
    "an e-mail in base64": (f"mail {B64_EMAIL}", (B64_EMAIL[:12],)),
    "JSON in base64": (f"payload {B64_JSON}", (B64_JSON[:12],)),
    "JSON in base64url, no padding": (f"data: {B64_URL}", (B64_URL[:16],)),
    "an e-mail address, one more round of escapes": ("mail jane.roe%2525252540example.com", ("jane.roe",)),
}


@pytest.mark.parametrize("name", TEXT)
def test_personal_data_is_masked_in_the_form_it_is_written(name):
    text, markers = TEXT[name]
    shown = masked(text)
    for marker in markers:
        assert marker not in shown, (marker, shown)


PLAIN = [
    "Version 1.2.3 of numpy==1.26.4 was released on 2026-11-20 at 10:00:00.", "Visit https://x.test for the docs.",
    "std::string and a::b are C++ names; ::1 is the loopback address.", "127.0.0.1 and 0.0.0.0 are not clients.",
    "Meet at noon dot or look at the dot com bubble.", "Order 12 345 678 shipped; section 3.2.1; page 4/5.",
    "The ratio was 21.0285 to 105.8048 (units).", "Ticket TKT-2026-1234 and PO B1234 were closed.",
    "The date was 15/08/1990 in the report.", "The temperature is 21.028511 degrees and 105.804817 pascals.",
    "Rows 30 A-1 and 29 B 12.", "zero nine one two three four five", "one two three four five six seven",
    "sinh nhật vui vẻ", "địa chỉ email", "address book", "the address is stored in the table",
    # code that holds the word: a type annotation, an assignment, an unpacking, a pattern, a format string
    "def url_ish(address: str) -> bool:", 'address = "https://" + address[2:]', "text, address = P28_REPROS[repro]",
    r'ADDRESS = re.compile(rf"(?i:\bs[ốo])\s+{_NUMBER},?\s+{_STREET}(?:\s+{_SYLLABLE}){{1,6}}")',
    'err(place, f"{DECODED}an address: {message}")', "an address: www.evil.example isn't a postal one",
    "ship to the warehouse", "deliver to customers in the north", "address: Optional[str] = None",
    "self.address = address  # the endpoint", "delivery_to: dict[str, str] = {}",
]


@pytest.mark.parametrize("text", PLAIN)
def test_what_only_looks_a_little_like_personal_data_comes_out_as_it_went_in(text):
    assert Masker(KEY).text(text) == text


# ---- in structure ---------------------------------------------------------------------------------------------------------

def test_a_whole_float_that_is_a_phone_or_an_id_is_masked_unless_its_key_is_a_measure():
    out = Masker(KEY).content({"phone": 912345678.0, "msisdn": 8.4912345678e10, "cccd": 79123456789.0,
                               "other_id": 912345678.0, "latency": 912345678.0, "frac": 912345678.5,
                               "timestamp": 1767603600.123, "ratio": 0.5, "big": 1e300})
    for field in ("phone", "msisdn", "cccd", "other_id"):
        assert isinstance(out[field], int) and len(str(out[field])) == 8, (field, out[field])
    assert (out["latency"], out["frac"], out["timestamp"], out["ratio"], out["big"]) == (
        912345678.0, 912345678.5, 1767603600.123, 0.5, 1e300)               # a measure, or a number with a fraction


@pytest.mark.parametrize("key, value", [
    ("dob", 19900515), ("passport", 12345678), ("cccd", 79123456), ("phone", 912345678.5), ("tel", 84912345678),
    ("customer_name", 4455), ("address", 12), ("gps", [21.0285, 105.8542]), ("ssn", [123456789, 5]),
])
def test_a_number_beside_a_key_that_names_personal_data_is_masked_whatever_its_size(key, value):
    """`"dob": 19900515` is eight digits, below what a number is read as; beside its key it is a date of birth."""
    out = Masker(KEY).content({key: value})[key]
    numbers = out if isinstance(out, list) else [out]
    assert all(isinstance(n, int) and len(str(abs(n))) == 8 for n in numbers), out
    assert out != value


def trace_with(**fields) -> dict:
    raw = tiny("trace-0001", "s1")
    for key, value in fields.items():
        raw["observations"][1][key] = value
    return raw


@pytest.mark.parametrize("where, value", [
    ("usageDetails", {"msisdn": 84912345678}), ("costDetails", {"acct": 123456789012}),
    ("modelParameters", {"metadata": {"msisdn": 84912345678}}), ("metadata", {"phones": [84912345678, 84912345679]}),
])
def test_a_long_integer_is_masked_in_the_fields_that_keep_numbers_too(where, value):
    out = Masker(KEY).trace(trace_with(**{where: value}))
    assert not any(str(n) in json.dumps(out) for n in (84912345678, 84912345679, 123456789012))
    assert Gate(raw=[trace_with(**{where: value})]).trace(out) == []


def test_numbers_that_are_measures_stay_where_they_were_kept():
    raw = trace_with(usageDetails={"input": 120, "output": 40, "total": 160},
                     modelParameters={"seed": 1234567890, "max_tokens": 4096})
    out = Masker(KEY).trace(raw)["observations"][1]
    assert out["usageDetails"] == {"input": 120, "output": 40, "total": 160}
    assert out["modelParameters"] == {"seed": 1234567890, "max_tokens": 4096}


PERSONAL_KEYS = {
    "customer_name": "Nguyễn Văn Bình", "full_name": "Trần Thị Mai", "first_name": "Mai", "last_name": "Trần",
    "ho_ten": "Lê Văn Cường", "họ_tên": "Lê Văn Cường", "address": "số 12 ngõ 34 Láng Hạ, Ba Đình, Hà Nội",
    "dia_chi": "12 Láng Hạ, Ba Đình, Hà Nội", "dob": "1990-08-15", "ngay_sinh": "15/08/1990", "birth_date": "1990-08-15",
    "phone": "ext 4455 after nine", "email": "contact via the portal", "cccd": "chưa cấp", "passport": "đang xin cấp",
    "shippingAddress": "Tower B, Hanoi", "dateOfBirth": "15 August", "emailAddress": "see account", "mobile": "work phone",
}


@pytest.mark.parametrize("key", PERSONAL_KEYS)
def test_a_value_beside_a_key_that_names_personal_data_is_masked_whatever_its_shape(key):
    value = PERSONAL_KEYS[key]
    shown = masked(json.dumps({key: value}))
    assert value not in shown, shown
    assert value not in json.dumps(Masker(KEY).content({key: value}), ensure_ascii=False)
    assert key in json.dumps(Masker(KEY).content({key: value}), ensure_ascii=False)         # the key is Compass's to read


def test_a_nested_record_under_such_a_key_is_masked_whole():
    out = Masker(KEY).content({"address": {"street": "12 Láng Hạ", "city": "Hà Nội"}, "dob": ["15", "08", "1990"]})
    assert "Láng" not in json.dumps(out, ensure_ascii=False) and "1990" not in json.dumps(out)
    assert set(out["address"]) == {"street", "city"}


def test_a_name_is_masked_where_it_is_a_message_s_participant_or_sits_among_personal_data_and_nowhere_else():
    masker = Masker(KEY)
    assert masker.content({"role": "user", "name": "Jane_Roe", "content": "hi"})["name"] != "Jane_Roe"
    assert masker.content({"name": "Jane Roe", "email": "x", "phone": "y"})["name"] != "Jane Roe"
    assert masker.content({"name": "get_weather", "arguments": {"city": "Hanoi"}}) == {"name": "get_weather",
                                                                                         "arguments": {"city": "Hanoi"}}
    assert masker.content({"name": "Hanoi", "population": 8})["name"] == "Hanoi"


def test_in_tool_arguments_the_value_beside_a_personal_key_is_a_pseudonym_the_same_call_to_call():
    masker = Masker(KEY)
    one = masker.content({"customer_name": "Nguyễn Văn Bình"})
    again = Masker(KEY).content({"customer_name": "Nguyễn Văn Bình"})
    assert one == again and "Bình" not in json.dumps(one, ensure_ascii=False)


# ---- the names of fields the engine does not know ---------------------------------------------------------------------

def test_the_names_of_fields_the_engine_does_not_know_are_masked_and_the_gate_reads_them():
    raw = tiny("trace-0001", "s1")
    raw["Customer jane.roe@example.com callback 0912345002"] = "an unknown top-level field"
    raw["observations"][1]["jane.roe@example.com"] = "x"
    raw["scores"] = [{"id": "s1", "traceId": "trace-0001", "name": "csat", "value": 1.0, "dataType": "NUMERIC",
                      "source": "API", "0912345678": "x", "timestamp": "2026-11-20T10:00:00.000Z",
                      "createdAt": "2026-11-20T10:00:00.000Z", "updatedAt": "2026-11-20T10:00:00.000Z",
                      "environment": "default"}]
    out = Masker(KEY).trace(raw)
    text = json.dumps(out)
    assert "jane.roe" not in text and "0912345002" not in text and "0912345678" not in text
    assert Gate(raw=[raw]).trace(out) == []
    assert [f.kind for f in Gate().trace(raw)] and {"email", "number"} <= {f.kind for f in Gate().trace(raw)}


def test_a_hidden_name_in_the_name_of_an_unknown_field_is_masked():
    raw = tiny("trace-0001", "s1")
    raw["Ottoline Brandvold"] = "x"
    out = Masker(KEY, hide=["Ottoline Brandvold"]).trace(raw)
    assert "Ottoline" not in json.dumps(out)
