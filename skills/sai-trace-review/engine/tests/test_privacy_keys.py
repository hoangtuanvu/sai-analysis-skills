"""A credential beside a compound key. privacy's key-and-value shape anchored the key's name with `\\b`, which is no
boundary between `_` and a letter, so `access_token`, `client_secret`, `db_password`, `OPENAI_API_KEY` and
`AWS_SECRET_ACCESS_KEY`, the names credentials really go by, never matched: a tool result with `"access_token": "…"` passed
`mask`, `show` and every report. The name now has to start and end the key's word (a letter or digit on neither side),
whatever joins it to the rest of the key, and the keywords of the two-part names (access_key, secret_key, private_key) are
keywords too. Synthetic values."""

import pytest

from sai_trace.privacy import credential_key, find, hidden_by_the_dump, mask, mask_value

VALUE = "abcdefgh12345678"
COMPOUND = ["access_token", "client_secret", "refresh_token", "db_password", "OPENAI_API_KEY", "AWS_SECRET_ACCESS_KEY",
            "x-api-key", "SECRET_KEY", "private_key", "auth-token", "my_token", "ANTHROPIC_API_KEY", "github_password",
            "DB_PASSWD", "id_token", "NGC_API_KEY"]
ONLY_CONTAINS = ["token_type", "tokens", "max_tokens", "mytoken", "secretary", "passwords", "token_url", "api_key_name",
                 "keyboard", "secrets_manager", "password_hint"]


@pytest.mark.parametrize("key", COMPOUND)
def test_a_value_beside_a_compound_credential_key_is_found_and_masked(key):
    for text in (f'{{"{key}": "{VALUE}"}}', f'{key}="{VALUE}"', f"{key}: '{VALUE}'", f"export {key}='{VALUE}'"):
        assert any(kind == "secret" for kind, _ in find(text)), text
        assert VALUE not in mask(text), text
    assert credential_key(key) and hidden_by_the_dump(VALUE, key)
    assert mask_value({key: VALUE}) == {key: "<secret>"}


@pytest.mark.parametrize("key", ONLY_CONTAINS)
def test_a_name_that_only_contains_a_keyword_is_not_a_credential_key(key):
    text = f'{{"{key}": "{VALUE}"}}'
    assert not find(text) and mask(text) == text
    assert not credential_key(key) and mask_value({key: VALUE}) == {key: VALUE}


def test_a_keyword_must_end_the_name_where_it_is_followed_by_the_value():
    assert find('{"token_type": "abcdefgh12345678"}') == []
    assert find('{"token": "abcdefgh12345678"}') != []
