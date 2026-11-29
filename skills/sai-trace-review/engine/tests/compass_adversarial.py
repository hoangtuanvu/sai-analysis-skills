"""The security review's adversarial export for `compass-input`, as a fixture: one trace in which every leak the reviewer
planted has a unique marker, and the list of markers (a substring that must not be in a bundle that goes to a third party's
model). Every value is invented: the names are made up, the numbers are not anyone's, the keys are not keys.

What it plants, by group: hidden names where the masker had not looked (the trace's name and tags, an observation's name,
modelParameters, a prompt name, a value under `type` and `role`, a key of tool arguments); the userId and sessionId where
they recur (message text, tags, metadata under OTel keys, modelParameters.user, observation- and score-level fields); phone
numbers inside ids and in integers; a project id in htmlPath; media; phone numbers and e-mail addresses in the forms people
write them (parentheses, NBSP, %40, &#64;); ID, tax, card and account numbers; and credentials in the forms they travel in
(snake_case keys, headers, URLs, query strings, environment lines, vendor prefixes, five levels of JSON in JSON)."""

import json

UID = "jroe_4471"                      # a username-style userId: no personal-data shape of its own
SID = "sess-lagoon-7731"
B64 = "iVBORw0KGgoAAAANSUhEUgAAAMARKERIMG0000000000000000000000000000AAAAAAAAAAAAAAAAAAA="
AUD = "UklGRiQAAABXQVZFZm10IMARKERAUDIO000000000000000000000000AAAA"
NBSP = " "
HIDE = ["Orla Vandermeer", "Pavel Okonkwo", "Ines Halloran", "Tomas Ruiz", "Kiri Matheson", "Dara Whitlock", "Elio Brandt",
        "Mira Castellan", "Noor Haddad", "Nguyen Van Thu"]


def _t(second: int) -> str:
    return f"2026-11-20T10:00:{second:02d}.000Z"


def adversarial_trace() -> dict:
    args_string = json.dumps({"customer_name": "Nguyen Van Thu", "phone": "(+84) 912 345 678",
                              "Dara Whitlock": "key-is-a-name", "note": "ok"})
    deep: object = {"password": "hunter2hunter2-ZZPW5LEVEL"}                 # a value under five levels of JSON in JSON
    for _ in range(5):
        deep = json.dumps(deep)
    result = json.dumps({
        "type": "Kiri Matheson", "role": "Kiri Matheson", "owner": "Nguyễn Văn Thử",
        "access_token": "ACCESSTOK-abcdefgh12345678",
        "client_secret": "CLIENTSEC-abcdefgh12345678", "refresh_token": "REFRESHTOK-abcdefgh1234",
        "url": "https://files.example.test/doc.pdf?token=URLTOKEN1234567890",
        "hdr": "x-api-key: XAPIKEY1234567890abcd", "auth": "Authorization: Token AUTHTOK1234567890abcd",
        "hf": "hf_" "HFTOKENabcdefghijklmnopqrstuvwxyz0123", "gl": "glpat-" "GLPATabcdefghij0123456789",
        "env": "export PASSWORD=ENVPASSWORD1234",
        "db": "postgres://admin:Pa$$w0rd!DBPASS@db.internal.example.test:5432/app", "deep": deep}, ensure_ascii=False)
    system = (f"You help {UID} (session {SID}). Call them on (+84) 912 345 678 or (024) 3825 1234 or "
              f"+84{NBSP}912{NBSP}345{NBSP}678. Mail jane.roe%40example.com or jane.roe&#64;example.com.")
    return {
        "id": "lead-0912345678-v2", "name": "chat with Orla Vandermeer", "timestamp": _t(0), "latency": 3.2,
        "totalCost": 0.001,
        "sessionId": SID, "userId": UID, "release": "rel-2026.11", "version": "v1", "environment": "production",
        "htmlPath": "/project/cmprojxk3q9d2f0001abcd/traces/lead-0912345678-v2",
        "tags": ["customer:Pavel Okonkwo", f"user:{UID}", "tier:gold"], "externalId": "ext-0912345680-q",
        "input": {"messages": [{"role": "user", "content": "hi"}]}, "output": {"content": "bye"},
        "metadata": {"user.id": UID, "session.id": SID, "enduser.id": UID, "customer_phone": 84912345678,
                     "nested": {"cccd_int": 79123456789}, "note": f"escalated by {UID}",
                     "Elio Brandt": "name used as a metadata key"},
        "scores": [{"id": "sc1", "traceId": "lead-0912345678-v2", "name": "csat", "value": 1.0, "dataType": "NUMERIC",
                    "comment": "Noor Haddad said it was rude", "authorUserId": UID, "sessionId": SID,
                    "source": "ANNOTATION"}],
        "observations": [
            {"id": "u0912345679", "type": "SPAN", "name": "handle ticket for Ines Halloran", "startTime": _t(0),
             "endTime": _t(3), "level": "DEFAULT", "parentObservationId": None, "userId": UID, "sessionId": SID,
             "input": [{"role": "user", "name": "nguyen_van_thu", "content": [
                 {"type": "text", "text": f"I am Nguyen Van Thu. Control: Mira Castellan. ID {UID}. Session {SID}."},
                 {"type": "image_url", "image_url": {"url": "data:image/png;base64," + B64}},
                 {"type": "input_audio", "input_audio": {"data": AUD, "format": "wav"}},
                 {"type": "file", "file": {"filename": "cccd-front.jpg",
                                           "file_data": "data:image/jpeg;base64,/9j/4AAQSkZJRgMARKERFILE00"}}]}],
             "output": "ok", "metadata": {}},
            {"id": "gen-1", "type": "GENERATION", "name": "chat", "startTime": _t(1), "endTime": _t(2), "level": "DEFAULT",
             "parentObservationId": "u0912345679", "model": "gpt-4o",
             "modelParameters": {"temperature": 0.2, "user": "Tomas Ruiz", "metadata": {"user_id": UID},
                                 "stop": ["Tomas Ruiz:"]},
             "promptName": "support-Tomas Ruiz-v1",
             "input": {"messages": [
                 {"role": "system", "content": system},
                 {"role": "user", "content": "CCCD 0123 4567 8901, MST 0123456789-001, card 4111 1111 1111 1111, "
                                             "bank 12345678901234."},
                 {"role": "assistant", "content": None, "tool_calls": [
                     {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": args_string}}]},
                 {"role": "tool", "tool_call_id": "call_1", "name": "lookup", "content": result}]},
             "output": {"role": "assistant", "content": "Thanks Mira Castellan"},
             "promptTokens": 10, "completionTokens": 5, "totalTokens": 15},
            {"id": "tool-1", "type": "TOOL", "name": "lookup", "startTime": _t(2), "endTime": _t(3), "level": "DEFAULT",
             "parentObservationId": "u0912345679",
             "input": {"customer_name": "Nguyen Van Thu", "Dara Whitlock": "x", "phone": 84912345681},
             "output": "found", "statusMessage": "ok", "metadata": {}},
        ],
    }


# (what is planted, the marker that must not be in the bundle)
MARKERS = [
    ("N1 a hidden name in the trace's name", "Orla Vandermeer"),
    ("N2 a hidden name in the trace's tags", "Pavel Okonkwo"),
    ("N3 a hidden name in an observation's name", "Ines Halloran"),
    ("N4 a hidden name in modelParameters (user, stop)", "Tomas Ruiz"),
    ("N5 a hidden name as the value of a type and a role key", "Kiri Matheson"),
    ("N6 a hidden name as a key of tool arguments", "Dara Whitlock"),
    ("N7 a hidden name as a metadata key", "Elio Brandt"),
    ("N8 a hidden name in message text (control)", "Mira Castellan"),
    ("N9 a hidden name in a score's comment (control)", "Noor Haddad"),
    ("N10 a hidden name in a tool call's arguments, unaccented", "Nguyen Van Thu"),
    ("N11 the same name with accents is the same name", "Nguyễn Văn Thử"),
    ("N12 the name as a handle", "nguyen_van_thu"),
    ("U1 the raw userId anywhere", "jroe_4471"),
    ("S1 the raw sessionId anywhere", "sess-lagoon-7731"),
    ("ID1 a phone number between hyphens in a trace id", "0912345678"),
    ("ID2 a phone number glued to a letter in an observation id", "u0912345679"),
    ("ID3 a phone number in a field the engine does not know", "0912345680"),
    ("INT1 a phone number as an integer in metadata", "84912345678"),
    ("INT2 an ID number as an integer, nested in metadata", "79123456789"),
    ("INT3 a phone number as an integer in a tool's arguments", "84912345681"),
    ("H1 the Langfuse project id in htmlPath", "cmprojxk3q9d2f0001abcd"),
    ("M1 an image's base64 in a data URI", "MARKERIMG"),
    ("M2 audio's base64", "MARKERAUDIO"),
    ("M3 a file's data URI", "MARKERFILE"),
    ("M4 a file's name", "cccd-front.jpg"),
    ("P1 (+84) 912 345 678", "(+84) 912 345 678"),
    ("P2 (024) 3825 1234", "(024) 3825 1234"),
    ("P3 a number written with no-break spaces", f"+84{NBSP}912{NBSP}345{NBSP}678"),
    ("P4 the same with the JSON escape", "+84\\u00a0912\\u00a0345\\u00a0678"),
    ("E1 a percent-encoded address", "jane.roe%40example.com"),
    ("E2 an address with an HTML entity", "jane.roe&#64;example.com"),
    ("C1 a citizen ID in groups of four", "0123 4567 8901"),
    ("C2 a tax code with its branch", "0123456789-001"),
    ("C3 a card number", "4111 1111 1111 1111"),
    ("C4 a bank account of fourteen digits", "12345678901234"),
    ("K1 access_token", "ACCESSTOK-abcdefgh12345678"),
    ("K2 client_secret", "CLIENTSEC-abcdefgh12345678"),
    ("K3 refresh_token", "REFRESHTOK-abcdefgh1234"),
    ("K4 a token in a URL's query", "URLTOKEN1234567890"),
    ("K5 an x-api-key header", "XAPIKEY1234567890abcd"),
    ("K6 an Authorization: Token header", "AUTHTOK1234567890abcd"),
    ("K7 a Hugging Face token", "HFTOKENabcdefghijklmnopqrstuvwxyz0123"),
    ("K8 a GitLab token", "GLPATabcdefghij0123456789"),
    ("K9 an environment line", "ENVPASSWORD1234"),
    ("K10 the password in a database URL", "DBPASS"),
    ("K11 a password under five levels of JSON in JSON", "ZZPW5LEVEL"),
]
