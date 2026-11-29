"""Credentials where nothing says `key=value` (the round-2 review: 22 of 23 planted secrets passed the real command).

The first versions found a credential beside a key with a `:` or an `=` and a key that was one whole word. A person, a log
and a config write one many other ways: a label and its value with only a space or `is` between ("my password is X",
"mật khẩu của tôi là X"), a command line (`mysql -pX`, `--password X`, `curl -u user:X`, `sshpass -p X`), an XML element or
attribute, a SQL statement, a table or a CSV with the label in its header, and in a trace's structure a label and its value
as two items of a list (a header pair, an argv) or two keys of a mapping (`{"Name": "DB_PASSWORD", "Value": X}`, in any
case). Keys that mean credential without being a word of the list (pw, passcode, creds, mk, matkhau, dbpass, PGPASSWORD) are
read by their stem, and short codes beside a label (an OTP, a PIN) are credentials though they are short. Vendor prefixes
the first list did not have, and a long random token with no label at all, are found by what they look like.

Each form is a test, from the reviewer's probes; so is each sentence that only talks about credentials (`the password
policy requires...`), which must come out as it went in. Passwords here are invented; the forms the engine does not cover
(`login admin / X`, a hash or a reversed password, an unlabelled hex string that could be a git sha) are listed in the
documentation of what masking does not cover, not pinned here.
"""

import json

import pytest

from sai_trace.compass_mask import Masker
from tests.compass_data import tiny

PW = "S3cr3tPa55w0rd"
KEY = bytes(range(32))


def masked(content) -> str:
    """The masked JSON of a tool message holding `content` (a string, or a JSON value) in a trace, as the command writes
    it."""
    raw = tiny("trace-0001", "s1")
    raw["observations"][1]["input"] = {"messages": [{"role": "tool", "tool_call_id": "c1", "name": "t", "content": content}]}
    out = Masker(KEY).trace(raw)
    return json.dumps(out["observations"][1]["input"], ensure_ascii=False)


# ---- in text --------------------------------------------------------------------------------------------------------

TEXT = {
    "PGPASSWORD env": f"PGPASSWORD={PW} psql -h db.internal",
    "mysql -p glued": f"mysql -u root -p{PW} appdb",
    "mysql -p quoted": f"mysql -u root -p'{PW}' appdb",
    "--password then a space": f"mysql --user root --password {PW} appdb",
    "--password=": f"mysql --user root --password={PW} appdb",
    "sshpass": f"sshpass -p {PW} ssh deploy@10.0.0.5",
    "curl -u": f"curl -u admin:{PW} https://api.internal.test/v1",
    "curl --user": f"curl --user admin:{PW} https://api.internal.test/v1",
    "docker login -p": f"docker login -u bot -p {PW} registry.internal.test",
    "--token then a space": f"tool --token {PW} run",
    "--api-key then a space": f"tool --api-key {PW} run",
    "netrc": f"machine ftp.internal.test login jane password {PW}",
    "password is": f"my password is {PW} thanks",
    "password was": f"the password was {PW}.",
    "mật khẩu của tôi là": f"mật khẩu của tôi là {PW} nhé",
    "mật khẩu colon": f"mật khẩu: {PW}",
    "mat khau la": f"mat khau la {PW}",
    "mk": f"mk: {PW}",
    "pw": f"pw: {PW}",
    "passcode": f"passcode: {PW}",
    "creds pair": f"creds: admin/{PW}",
    "PHP arrow": f"'password' => '{PW}',",
    "Ruby arrow": f':password => "{PW}"',
    "Go :=": f'password := "{PW}"',
    "arrow": f"password -> {PW}",
    "YAML next line": f"password:\n  {PW}",
    "YAML block": f"password: |\n  {PW}",
    "YAML nested": f"db:\n  conn:\n    password:\n      {PW}\n",
    "CSV": f"username,password\nadmin,{PW}",
    "CSV with a semicolon": f"user;password\nadmin;{PW}",
    "TSV": f"user\tpassword\nadmin\t{PW}",
    "CSV quoted": f'"name","password"\n"Jane Roe","{PW}"\n',
    "CSV with more columns": f"name,email,phone,password\nJane,jane.roe@example.com,0912 345 678,{PW}\n",
    "markdown table": f"| Password | {PW} |",
    "markdown table, API key": f"| API key | {PW} |",
    "markdown table with a header row": f"| user | password |\n|---|---|\n| admin | {PW} |",
    "HTML cells": f"<tr><td>Password</td><td>{PW}</td></tr>",
    "XML element": f"<password>{PW}</password>",
    "XML element in capitals": f"<Password>{PW}</Password>",
    "XML with a namespace": f'<wsse:Password Type="PasswordText">{PW}</wsse:Password>',
    "XML add key/value": f'<add key="DbPassword" value="{PW}" />',
    "XML property": f'<property name="password" value="{PW}"/>',
    "XML apiKey": f"<apiKey>{PW}</apiKey>",
    "XML secret": f"<secret>{PW}</secret>",
    "XML token": f"<token>{PW}</token>",
    "XML in a SOAP header": "<soapenv:Header><wsse:Security><wsse:UsernameToken><wsse:Username>svc</wsse:Username>"
                            f"<wsse:Password>{PW}</wsse:Password></wsse:UsernameToken></wsse:Security></soapenv:Header>",
    "XML in CDATA": f"<![CDATA[<password>{PW}</password>]]>",
    "XML as entities": f"&lt;password&gt;{PW}&lt;/password&gt;",
    "XML attribute as entities": f"&lt;add key=&quot;DbPassword&quot; value=&quot;{PW}&quot;/&gt;",
    "SQL CREATE USER": f"CREATE USER bot WITH PASSWORD '{PW}';",
    "SQL IDENTIFIED BY": f"CREATE USER bot IDENTIFIED BY '{PW}';",
    "SQL INSERT": f"INSERT INTO users(email,password_hash,phone) VALUES ('jane.roe@example.com','{PW}','0912345678');",
    "Python tuple": f"('password', '{PW}')",
    "JSON after a prefix": "Result: " + json.dumps({"headers": [["x-api-key", PW]], "to": "x"}),
    "JSON escaped once after a prefix": "Result: " + json.dumps(json.dumps({"headers": [["x-api-key", PW]]})),
    "JSON escaped three times": "Result: " + json.dumps(json.dumps(json.dumps({"headers": [["x-api-key", PW]]}))),
    "a URL's path": f"https://api.example.test/v1/reset/{PW}/confirm",
    "a URL's path after tokens": f"https://api.example.test/v1/users/42/tokens/{PW}",
    "a magic link": "https://app.example.test/login?magic=AbCdEfGh12345678",
    "an OAuth code": "https://app.example.test/cb?code=4%2F0AbCdEfGh12345678&state=x",
    "a Java session id": "https://app.example.test/x;jsessionid=AbCdEfGh12345678ABCD",
    "an OTP": "mã OTP của bạn là 482913",
    "an OTP in English": "Your one-time passcode is 482913.",
    "a PIN": "mã PIN 4829",
    "an OTP key": "otp: 482913",
    "a Telegram bot token": "bot token 123456789:" "AAEhBP0av28ZqL7wXyZ0aBcDeFgHiJkLmNo",
    "a Slack webhook": "https://hooks.slack.com/services/" "T01ABCDEF/B02GHIJKL/xYz9AbCdEfGhIjKlMnOpQrSt",
    "a Discord webhook": "https://discord.com/api/webhooks/" "123456789012345678/AbCdEfGhIjKlMnOpQrStUvWxYz0123456789abcdefghij",
    "a Groq key": "key gsk_" "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789AbCdEfGhIjKlMn",
    "a Stripe webhook secret": "whsec_" "AbCdEfGhIjKlMnOpQrStUvWxYz012345",
    "an age key": "AGE-SECRET-KEY-" "1QQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQ",
    "a Shopify token": "shpat_" "0123456789abcdef0123456789abcdef",
    "a DigitalOcean token": "dop_v1_" + "ab12" * 16,
    "a Perplexity key": "pplx-" "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789AbCdEfGhIjKl",
    "a random token with no label": "Use xQ7mK2pL9vR4tN8wZ3cB6yF1hJ5dG0sA2eU9iO4k for it",
    "an AWS secret with no label": "wJalrXUtnFEMI/K7MDENG/" "bPxRfiCYEXAMPLEKEY",
}
# what must not be in the masked text: the value, or the part of it a reader could use
MARKER = {"creds pair": PW, "a Slack webhook": "xYz9AbCdEfGhIjKlMnOpQrSt", "a Discord webhook": "AbCdEfGhIjKlMnOpQrStUv",
          "a Telegram bot token": "AAEhBP0av28", "a Groq key": "gsk_AbCdEfGh", "a Stripe webhook secret": "whsec_AbCdEf",
          "an age key": "AGE-SECRET-KEY-1QQ", "a Shopify token": "shpat_0123456789", "a DigitalOcean token": "dop_v1_ab12",
          "a Perplexity key": "pplx-AbCdEf", "a random token with no label": "xQ7mK2pL9vR4tN8wZ3cB6yF1hJ5dG0sA2eU9iO4k",
          "an AWS secret with no label": "wJalrXUtnFEMI", "a magic link": "AbCdEfGh12345678",
          "an OAuth code": "0AbCdEfGh12345678",
          "a Java session id": "AbCdEfGh12345678ABCD", "an OTP": "482913", "an OTP in English": "482913", "a PIN": "4829",
          "an OTP key": "482913"}


@pytest.mark.parametrize("name", TEXT)
def test_a_credential_is_masked_in_the_form_it_is_written(name):
    shown = masked(TEXT[name])
    assert MARKER.get(name, PW) not in shown, shown


# ---- in structure --------------------------------------------------------------------------------------------------

def tool_arguments(**arguments):
    return arguments


STRUCTURE = {
    "header pairs": {"headers": [["x-api-key", PW], ["accept", "json"]]},
    "a header as two items": {"headers": ["x-api-key", PW]},
    "an argv with --password": {"command": ["psql", "--password", PW, "-h", "db"]},
    "an argv with -p glued": {"command": ["mysql", "-u", "root", f"-p{PW}"]},
    "Name and Value": {"env": [{"Name": "DB_PASSWORD", "Value": PW}]},
    "name and value": {"env": [{"name": "DB_PASSWORD", "value": PW}]},
    "NAME and VALUE": {"env": [{"NAME": "DB_PASSWORD", "VALUE": PW}]},
    "an SSM parameter": {"Parameter": {"Name": "/prod/db/password", "Type": "SecureString", "Value": PW}},
    "OpenTelemetry attributes": {"attributes": [{"key": "db.password", "value": {"stringValue": PW}}]},
    "k and v": {"items": [{"k": "password", "v": PW}]},
    "label and value": {"fields": [{"label": "Password", "value": PW}]},
    "param and val": {"params": [{"param": "api_key", "val": PW}]},
    "id and value": {"settings": [{"id": "password", "value": PW}]},
    "property and value": {"settings": [{"property": "password", "value": PW}]},
    "attribute and value": {"settings": [{"attribute": "secret", "value": PW}]},
    "a header row and a row": {"rows": [["username", "password"], ["admin", PW]]},
    "rows of label and value": {"table": {"columns": ["field", "value"], "rows": [["password", PW]]}},
    "pw": {"pw": PW}, "passcode": {"passcode": PW}, "creds": {"creds": PW}, "mk": {"mk": PW}, "matkhau": {"matkhau": PW},
    "mat_khau": {"mat_khau": PW}, "mật khẩu": {"mật khẩu": PW}, "PGPASSWORD": {"PGPASSWORD": PW}, "dbpass": {"dbpass": PW},
    "otp": {"otp": "482913"}, "pin": {"pin": "4829"}, "verification_code": {"verification_code": "482913"},
    "a secret of four characters": {"secret": "ab12"},
}
VALUE = {"otp": "482913", "pin": "4829", "verification_code": "482913", "a secret of four characters": "ab12"}


@pytest.mark.parametrize("name", STRUCTURE)
def test_a_credential_is_masked_in_the_structure_it_sits_in(name):
    shown = masked(json.dumps(STRUCTURE[name]))
    assert VALUE.get(name, PW) not in shown, shown
    arguments = Masker(KEY).content(STRUCTURE[name])
    assert VALUE.get(name, PW) not in json.dumps(arguments, ensure_ascii=False), arguments


# ---- what only talks about credentials -----------------------------------------------------------------------------

PLAIN = [
    "The password policy requires at least eight characters.", "Reset your password to continue.",
    "Passwords must be rotated every 90 days; the token limit is 4096 and the session is active.",
    "the key is to ask good questions", "Enter the new password in the box and press Save.",
    "We never store a user's password in clear text.", "token usage was high today",
    "The secret to a good answer is context.",
    "Cookies are small files; session management is hard.", "API keys are listed in the console.",
    "A pin is a small nail; the PIN pad is on the left.", "your password was changed on 2026-11-20",
    "Mật khẩu phải có ít nhất 8 ký tự.", "Quên mật khẩu? Bấm vào đây.",
    "The auth service returned 401 after the key rotated.",
    "pass the salt, please", "compass --config compass.yaml", "bypass the cache", "the keyboard layout is Telex",
    "ssh-keygen -t ed25519 -C deploy", "psql -h db.internal -U app", "docker login registry.internal.test",
    "mysql --version", "curl -u", "tool --token", "The OTP was sent to your phone.", "Enter your PIN.",
    "password: <password>", "token: ${TOKEN}", "api_key=${API_KEY}", "pwd", "the pwd command prints the directory",
]


@pytest.mark.parametrize("text", PLAIN)
def test_a_sentence_that_only_talks_about_credentials_comes_out_as_it_went_in(text):
    assert Masker(KEY).text(text) == text


def test_the_forms_are_counted_as_secrets_and_the_value_alone_is_replaced():
    masker = Masker(KEY)
    assert masker.text(f"my password is {PW} thanks") == "my password is <secret> thanks"
    assert masker.text(f"mysql -u root -p{PW} appdb") == "mysql -u root -p<secret> appdb"
    assert masker.text(f"curl -u admin:{PW} https://x.test") == "curl -u admin:<secret> https://x.test"
    assert masker.text("mã OTP của bạn là 482913") == "mã OTP của bạn là <secret>"
    assert masker.masked["secret"] == 4
