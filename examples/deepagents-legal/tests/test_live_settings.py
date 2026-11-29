"""The live runner's one settings file: the .env it reads by itself, what it accepts and what it refuses.

The key in that file is a secret. Nothing the runner prints, raises or writes may hold it, whether the file is right, wrong
or missing, and a refusal names the file and the line and never the value of a line.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

import legal_agent_data as data
from live.errors import Refusal
from live.secret import Secret
from live.settings import (
    DEFAULT_BASE_URL,
    DEFAULT_CONCURRENCY,
    DEFAULT_MODEL,
    KEY_NAME,
    KNOWN,
    default_env_file,
    load_settings,
    parse_env,
    require_key,
)

KEY = "nvapi-" "TEST-not-a-real-key-0123456789abcdef"
REPO = data.EXAMPLE.parents[1]


def env_file(tmp_path: Path, text: str, mode: int = 0o600) -> Path:
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    path.chmod(mode)
    return path


def refusal(path: Path, tmp_path: Path) -> str:
    with pytest.raises(Refusal) as refused:
        load_settings(path, home=tmp_path)
    return str(refused.value)


# --- the defaults, and the file that holds the one line a run needs ----------------------------------------------------------


def test_with_no_file_every_setting_has_its_default_and_there_is_no_key(tmp_path):
    settings = load_settings(tmp_path / "absent.env", home=tmp_path)
    assert settings.api_key is None
    assert settings.model == DEFAULT_MODEL == "nvidia/nemotron-3.5-super-vl-120b-a12b"
    assert settings.base_url == DEFAULT_BASE_URL == "https://integrate.api.nvidia.com/v1"
    assert settings.concurrency == DEFAULT_CONCURRENCY == 2
    assert settings.run_dir == tmp_path / ".cache" / "sai-analysis-skills" / "deepagents-legal" / "live"
    assert settings.harbor_bin is None
    assert settings.host == "integrate.api.nvidia.com"
    assert settings.warnings == ()


def test_the_one_setup_line_is_the_key_and_the_rest_keeps_its_defaults(tmp_path):
    settings = load_settings(env_file(tmp_path, f"{KEY_NAME}={KEY}\n"), home=tmp_path)
    assert settings.api_key is not None and settings.api_key.reveal() == KEY
    assert (settings.model, settings.base_url, settings.concurrency) == (DEFAULT_MODEL, DEFAULT_BASE_URL, DEFAULT_CONCURRENCY)


def test_every_setting_can_be_set(tmp_path):
    text = (
        f"{KEY_NAME}={KEY}\nMODEL=acme/model-1\nBASE_URL=http://host.docker.internal:8123/v1\nCONCURRENCY=5\n"
        "RUN_DIR=~/runs/one\nHARBOR_BIN=~/bin/harbor\n"
    )
    settings = load_settings(env_file(tmp_path, text), home=tmp_path)
    assert settings.model == "acme/model-1"
    assert settings.base_url == "http://host.docker.internal:8123/v1"
    assert settings.host == "host.docker.internal"
    assert settings.concurrency == 5
    assert settings.run_dir == tmp_path / "runs" / "one"
    assert settings.harbor_bin == tmp_path / "bin" / "harbor"


@pytest.mark.parametrize(
    "line",
    [
        f"{KEY_NAME}={KEY}",
        f'{KEY_NAME}="{KEY}"',
        f"{KEY_NAME}='{KEY}'",
        f"export {KEY_NAME}={KEY}",
        f"{KEY_NAME} = {KEY}",
        f"  {KEY_NAME}={KEY}   ",
        f"{KEY_NAME}={KEY} # my own key, budget-capped",
    ],
)
def test_the_usual_ways_to_write_a_line_all_give_the_key(line, tmp_path):
    settings = load_settings(env_file(tmp_path, f"# a comment\n\n{line}\n"), home=tmp_path)
    assert settings.api_key is not None and settings.api_key.reveal() == KEY


def test_a_file_with_windows_line_endings_reads_the_same(tmp_path):
    path = tmp_path / ".env"
    path.write_bytes(f"{KEY_NAME}={KEY}\r\nCONCURRENCY=3\r\n".encode())
    path.chmod(0o600)
    settings = load_settings(path, home=tmp_path)
    assert settings.api_key is not None and settings.api_key.reveal() == KEY and settings.concurrency == 3


def test_a_hash_inside_a_value_is_not_a_comment_but_one_after_a_space_is(tmp_path):
    settings = load_settings(env_file(tmp_path, "RUN_DIR=/tmp/runs#1 # a comment\n"), home=tmp_path)
    assert settings.run_dir == Path("/tmp/runs#1")


def test_a_quoted_value_keeps_its_spaces(tmp_path):
    settings = load_settings(env_file(tmp_path, 'RUN_DIR="/tmp/my runs/one"\n'), home=tmp_path)
    assert settings.run_dir == Path("/tmp/my runs/one")


def test_parse_env_is_what_load_settings_reads(tmp_path):
    values = parse_env(f"{KEY_NAME}={KEY}\nCONCURRENCY=4\n", tmp_path / ".env")
    assert values == {KEY_NAME: KEY, "CONCURRENCY": "4"}


# --- a missing key: refused where it is needed, naming the file and never a value ----------------------------------------------


def test_a_run_without_a_file_is_refused_naming_the_file_and_the_line_to_write(tmp_path):
    settings = load_settings(tmp_path / "absent.env", home=tmp_path)
    with pytest.raises(Refusal) as refused:
        require_key(settings)
    message = str(refused.value)
    assert str(tmp_path / "absent.env") in message and f"{KEY_NAME}=" in message and ".env.example" in message


def test_a_file_with_no_key_line_is_refused_naming_the_file(tmp_path):
    path = env_file(tmp_path, "CONCURRENCY=3\n")
    with pytest.raises(Refusal) as refused:
        require_key(load_settings(path, home=tmp_path))
    assert str(path) in str(refused.value) and KEY_NAME in str(refused.value)


def test_a_key_line_left_empty_is_refused_as_empty(tmp_path):
    path = env_file(tmp_path, f"{KEY_NAME}=\n")
    with pytest.raises(Refusal) as refused:
        require_key(load_settings(path, home=tmp_path))
    assert "empty" in str(refused.value) and str(path) in str(refused.value)


def test_a_key_that_is_there_is_returned_as_a_secret(tmp_path):
    secret = require_key(load_settings(env_file(tmp_path, f"{KEY_NAME}={KEY}\n"), home=tmp_path))
    assert isinstance(secret, Secret) and secret.reveal() == KEY


def test_a_key_with_a_space_or_a_control_character_is_refused_without_printing_it(tmp_path):
    for bad in (f"{KEY} extra", KEY[:10] + "\x01" + KEY[10:], "k3y"):
        path = env_file(tmp_path, f'{KEY_NAME}="{bad}"\n')
        message = refusal(path, tmp_path)
        assert KEY_NAME in message and str(path) in message and bad not in message and KEY not in message


# --- what a refusal never holds ---------------------------------------------------------------------------------------------


def test_an_unknown_setting_is_refused_by_name_and_line_and_never_by_value(tmp_path):
    path = env_file(tmp_path, f"# first\nNVIDA_API_KEY={KEY}\n")
    message = refusal(path, tmp_path)
    assert "NVIDA_API_KEY" in message and "line 2" in message and str(path) in message
    assert KEY not in message
    assert all(name in message for name in KNOWN), "it lists the settings that exist"


def test_an_unknown_name_that_looks_like_a_pasted_key_is_not_echoed(tmp_path):
    """A base64 key that ends in = reads as NAME= with an empty value: its body must not come back in the refusal."""
    pasted = "AbC123def456ghi789jkl012mno345pqr678stu"
    message = refusal(env_file(tmp_path, f"{pasted}==\n"), tmp_path)
    assert "line 1" in message and pasted not in message


@pytest.mark.parametrize("text", [f"{KEY}\n", f"{KEY_NAME} {KEY}\n", f"=={KEY}\n", f"{KEY_NAME}:{KEY}\n"])
def test_a_line_that_is_not_a_setting_is_refused_without_echoing_the_line(text, tmp_path):
    """A user who pastes the bare key into the file must not see it again in a refusal."""
    path = env_file(tmp_path, text)
    message = refusal(path, tmp_path)
    assert "line 1" in message and str(path) in message and KEY not in message


def test_a_setting_written_twice_is_refused_naming_both_lines(tmp_path):
    message = refusal(env_file(tmp_path, f"{KEY_NAME}={KEY}\nMODEL=a\n{KEY_NAME}={KEY}\n"), tmp_path)
    assert KEY_NAME in message and "line 1" in message and "line 3" in message and KEY not in message


@pytest.mark.parametrize("value", ["0", "-1", "abc", "2.5", "65", ""])
def test_a_concurrency_that_is_not_a_whole_number_from_1_to_64_is_refused(value, tmp_path):
    path = env_file(tmp_path, f"CONCURRENCY={value}\n")
    message = refusal(path, tmp_path)
    assert "CONCURRENCY" in message and str(path) in message


@pytest.mark.parametrize("value", ["1", "2", "8", "64"])
def test_a_concurrency_from_1_to_64_is_accepted(value, tmp_path):
    assert load_settings(env_file(tmp_path, f"CONCURRENCY={value}\n"), home=tmp_path).concurrency == int(value)


@pytest.mark.parametrize(
    "value",
    [
        "models.example.test/v1",
        "ftp://models.example.test/v1",
        "https:///v1",
        f"https://user:{KEY}@models.example.test/v1",
        f"https://models.example.test/v1?api_key={KEY}",
        "https://models.example.test/v1#frag",
    ],
)
def test_a_base_url_that_is_not_a_plain_http_url_with_a_host_is_refused_and_never_printed(value, tmp_path):
    message = refusal(env_file(tmp_path, f"BASE_URL={value}\n"), tmp_path)
    assert "BASE_URL" in message and KEY not in message and value not in message


@pytest.mark.parametrize("value", ["http://models.example.test/v1", "http://203.0.113.7:8000/v1", "http://10.0.0.5/v1", "http://[2001:db8::1]/v1"])
def test_an_http_endpoint_that_is_not_on_this_machine_is_refused_since_it_sends_the_key_in_clear_text(value, tmp_path):
    message = refusal(env_file(tmp_path, f"BASE_URL={value}\n"), tmp_path)
    assert "BASE_URL" in message and "https" in message and "clear text" in message and value not in message


@pytest.mark.parametrize(
    "value",
    ["https://models.example.test/v1", "http://localhost:8000/v1", "http://127.0.0.1:8000/v1", "http://127.1.2.3/v1", "http://[::1]:8000/v1",
     "http://host.docker.internal:8123/v1", "http://LOCALHOST/v1"],
)
def test_https_and_an_address_on_this_machine_are_accepted(value, tmp_path):
    """A local model, or a script on the host that a container reaches as host.docker.internal: nothing crosses a network."""
    assert load_settings(env_file(tmp_path, f"BASE_URL={value}\n"), home=tmp_path).base_url == value


@pytest.mark.parametrize("value", ["has space", "acme model", "../escape", ""])
def test_a_model_that_is_not_a_model_id_is_refused(value, tmp_path):
    assert "MODEL" in refusal(env_file(tmp_path, f'MODEL="{value}"\n'), tmp_path)


def test_a_run_dir_has_to_be_absolute_or_start_with_a_tilde(tmp_path):
    message = refusal(env_file(tmp_path, "RUN_DIR=runs/one\n"), tmp_path)
    assert "RUN_DIR" in message and "absolute" in message


# --- the key never prints ----------------------------------------------------------------------------------------------------


def test_nothing_that_prints_a_settings_object_or_its_key_shows_the_key(tmp_path):
    settings = load_settings(env_file(tmp_path, f"{KEY_NAME}={KEY}\n"), home=tmp_path)
    assert settings.api_key is not None
    for shown in (repr(settings), str(settings), f"{settings}", f"{settings!r}", repr(settings.api_key), str(settings.api_key),
                  f"{settings.api_key}", f"{settings.api_key!s}", f"{settings.api_key!r}", f"{settings.api_key:>40}"):
        assert KEY not in shown


def test_a_secret_is_not_pickled_and_redacts_itself_from_text():
    secret = Secret(KEY)
    import pickle

    with pytest.raises(TypeError):
        pickle.dumps(secret)
    assert secret.redact(f"before {KEY} after") == "before *** after"
    assert secret.redact("nothing here") == "nothing here"
    assert Secret("").redact("text") == "text", "an empty secret redacts nothing (and does not insert *** between every letter)"


def test_the_key_comes_from_the_file_only_never_from_the_shell(tmp_path, monkeypatch):
    monkeypatch.setenv(KEY_NAME, "nvapi-" "from-the-shell-0123456789")
    settings = load_settings(env_file(tmp_path, "CONCURRENCY=3\n"), home=tmp_path)
    assert settings.api_key is None


def test_settings_are_not_read_from_the_shell_either(tmp_path, monkeypatch):
    monkeypatch.setenv("CONCURRENCY", "9")
    monkeypatch.setenv("MODEL", "from/the-shell")
    settings = load_settings(tmp_path / "absent.env", home=tmp_path)
    assert (settings.concurrency, settings.model) == (DEFAULT_CONCURRENCY, DEFAULT_MODEL)


@pytest.mark.skipif(os.name != "posix", reason="file modes are POSIX")
@pytest.mark.parametrize("mode", [0o644, 0o640, 0o604, 0o664, 0o666, 0o660, 0o744])
def test_a_settings_file_that_holds_the_key_and_others_can_read_is_refused_with_the_chmod_to_run(tmp_path, mode):
    """A key in a file the other users of the machine can read is a key they can read. A warning that the next command scrolls past
    is no guard: every step refuses until the file is private. (`cp .env.example .env` makes a file of mode 644.)"""
    path = env_file(tmp_path, f"{KEY_NAME}={KEY}\n", mode=mode)
    message = refusal(path, tmp_path)
    assert f"chmod 600 {path}" in message and str(path) in message and KEY not in message
    assert "can be read by other users" in message


@pytest.mark.skipif(os.name != "posix", reason="file modes are POSIX")
@pytest.mark.parametrize("mode", [0o600, 0o400, 0o700, 0o500])
def test_a_settings_file_only_its_owner_can_read_is_accepted_whatever_else_its_mode_says(tmp_path, mode):
    settings = load_settings(env_file(tmp_path, f"{KEY_NAME}={KEY}\n", mode=mode), home=tmp_path)
    assert settings.api_key is not None and settings.warnings == ()


@pytest.mark.skipif(os.name != "posix", reason="file modes are POSIX")
@pytest.mark.parametrize("text", ["", f"{KEY_NAME}=\n", "CONCURRENCY=3\n"], ids=["empty", "key line empty", "no key line"])
def test_a_settings_file_with_no_key_that_others_can_read_is_not_refused_but_is_warned_about(tmp_path, text):
    """There is nothing in it to read yet: the warning is for the edit that puts the key in."""
    path = env_file(tmp_path, text, mode=0o644)
    settings = load_settings(path, home=tmp_path)
    [warning] = settings.warnings
    assert settings.api_key is None and f"chmod 600 {path}" in warning and KEY not in warning


@pytest.mark.skipif(os.name != "posix", reason="file modes are POSIX")
def test_a_link_to_a_settings_file_is_judged_by_the_file_it_leads_to(tmp_path):
    real = tmp_path / "real" / "live.env"
    real.parent.mkdir()
    real.write_text(f"{KEY_NAME}={KEY}\n")
    real.chmod(0o644)
    link = tmp_path / "link.env"
    link.symlink_to(real)
    assert "chmod 600" in refusal(link, tmp_path)
    real.chmod(0o600)
    assert load_settings(link, home=tmp_path).api_key is not None


# --- where the file is -------------------------------------------------------------------------------------------------------


def test_the_settings_file_is_env_beside_the_readme_unless_live_env_file_names_another(tmp_path, monkeypatch):
    monkeypatch.delenv("LIVE_ENV_FILE")
    assert default_env_file() == data.EXAMPLE / ".env"
    monkeypatch.setenv("LIVE_ENV_FILE", str(tmp_path / "elsewhere.env"))
    assert default_env_file() == tmp_path / "elsewhere.env"


def test_load_settings_with_no_path_reads_the_file_the_runner_would(tmp_path, monkeypatch):
    path = env_file(tmp_path, "CONCURRENCY=7\n")
    monkeypatch.setenv("LIVE_ENV_FILE", str(path))
    assert load_settings(home=tmp_path).concurrency == 7


# --- .env.example and the repository's ignore rules -------------------------------------------------------------------------


def test_env_example_parses_leaves_the_key_empty_and_shows_every_setting():
    text = (data.EXAMPLE / ".env.example").read_text(encoding="utf-8")
    values = parse_env(text, data.EXAMPLE / ".env.example")
    assert values.get(KEY_NAME) == "", "the key line is there and empty, so that a copy with no edit is refused as empty"
    for name in KNOWN:
        assert name in text, f"{name} is a setting the runner reads, and the example shows it"
    assert DEFAULT_MODEL in text and DEFAULT_BASE_URL in text


def test_env_example_says_to_install_it_private_since_a_key_in_a_readable_file_is_refused():
    text = " ".join((data.EXAMPLE / ".env.example").read_text(encoding="utf-8").split())
    assert "install -m 600 .env.example .env" in text and "refused" in text


def test_env_example_says_the_key_is_readable_in_the_process_list_while_a_trial_runs():
    text = " ".join((data.EXAMPLE / ".env.example").read_text(encoding="utf-8").split())
    assert "process list" in text and "a machine only you use" in text


def test_a_copy_of_env_example_with_the_key_filled_in_is_a_valid_settings_file(tmp_path):
    example = (data.EXAMPLE / ".env.example").read_text(encoding="utf-8")
    text = re.sub(rf"^{KEY_NAME}=$", f"{KEY_NAME}={KEY}", example, count=1, flags=re.MULTILINE)
    assert KEY in text, "the example has the key line to fill in"
    settings = load_settings(env_file(tmp_path, text), home=tmp_path)
    assert settings.api_key is not None and settings.api_key.reveal() == KEY


def git_ignores(path: str) -> bool:
    done = subprocess.run(["git", "check-ignore", "-q", path], cwd=REPO, capture_output=True)
    assert done.returncode in (0, 1), done.stderr
    return done.returncode == 0


def test_git_ignores_the_settings_file_and_its_variants_but_not_the_example():
    for name in (".env", ".env.local", "live.env"):
        assert git_ignores(f"examples/deepagents-legal/{name}"), name
    assert not git_ignores("examples/deepagents-legal/.env.example")
