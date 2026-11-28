"""`compass-input` fails closed: where a guard can't tell, it refuses, and where a destination isn't chosen, the bundle can't
reach one. Each case was a way for a masked bundle, or the traces it comes from, to go somewhere unchosen:

- a git guard that said "fine" when git couldn't answer, so a bundle landed in a work tree (git missing, slow, or refusing
  with exit 128, as it does for a folder of another owner);
- a compass.yaml that named no model and no endpoint, so Compass fell back to an OPENAI_API_KEY or ANTHROPIC_API_KEY in the
  environment and to its default endpoint;
- a --code-base that handed Compass a folder to read unmasked (it skips only .env, .pem and .key files, and ignores
  .gitignore), so the raw export or a --hide-file inside it could be read by the model's file tools;
- a deeply nested export that ended in a traceback and exit 1, and a tool list whose items were not masked.

Synthetic traces only."""

import shlex
import subprocess
from pathlib import Path
from urllib.parse import urlparse

import pytest

from sai_trace.compass_input import API_BASE_PLACEHOLDER, MODEL_PLACEHOLDER, build
from sai_trace.compass_mask import Masker
from sai_trace.review import ReviewError
from tests.compass_data import tiny, write_json
from tests.test_compass_input import KEY, NOW, cli, config

GIT_THAT_FAILS = "#!/bin/sh\nexit 128\n"
GIT_IN_A_WORK_TREE_THAT_CANNOT_IGNORE = """#!/bin/sh
case "$*" in
  *rev-parse*) echo true; exit 0;;
  *check-ignore*) exit 128;;
esac
exit 0
"""
GIT_THAT_SAYS_NO_WORK_TREE = "#!/bin/sh\necho false\nexit 0\n"


def fake_git(folder: Path, script: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    git = folder / "git"
    git.write_text(script)
    git.chmod(0o755)
    return folder


@pytest.fixture
def one(tmp_path) -> list[Path]:
    return [write_json(tmp_path / "in", "a.json", tiny("trace-0001", "s1"))]


@pytest.fixture
def repo(tmp_path) -> Path:
    """A folder git would call a work tree: a .git folder is there. Git itself is never run to make it."""
    folder = tmp_path / "repo"
    (folder / ".git").mkdir(parents=True)
    return folder


# ---- the git guard ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("script", [GIT_THAT_FAILS, GIT_IN_A_WORK_TREE_THAT_CANNOT_IGNORE, GIT_THAT_SAYS_NO_WORK_TREE])
def test_a_git_that_cannot_answer_inside_a_work_tree_refuses_the_folder(one, tmp_path, repo, monkeypatch, script):
    """Exit 128 (a repository of another owner, "dubious ownership"), a check-ignore that fails, a "false" from rev-parse:
    none is a yes, so the bundle is not written into the work tree."""
    monkeypatch.setenv("PATH", str(fake_git(tmp_path / "bin", script)))
    with pytest.raises(ReviewError, match="could not say"):
        build(one, repo / "bundle", key=KEY, now=NOW)
    assert not (repo / "bundle").exists()


def test_git_missing_from_the_path_inside_a_work_tree_refuses_the_folder(one, tmp_path, repo, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "no-bin-here"))
    with pytest.raises(ReviewError, match="could not say"):
        build(one, repo / "bundle", key=KEY, now=NOW)
    assert not (repo / "bundle").exists()


def test_a_git_that_times_out_inside_a_work_tree_refuses_the_folder(one, repo, monkeypatch):
    def slow(*args, **kwargs):
        raise subprocess.TimeoutExpired("git", 20)

    monkeypatch.setattr("sai_trace.compass_input.subprocess.run", slow)
    with pytest.raises(ReviewError, match="could not say"):
        build(one, repo / "bundle", key=KEY, now=NOW)


def test_a_worktrees_dot_git_file_makes_it_a_work_tree_too(one, tmp_path, monkeypatch):
    """A linked worktree has a .git FILE (gitdir: …), not a folder."""
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / ".git").write_text("gitdir: /elsewhere/.git/worktrees/linked\n")
    monkeypatch.setenv("PATH", str(fake_git(tmp_path / "bin", GIT_THAT_FAILS)))
    with pytest.raises(ReviewError, match="could not say"):
        build(one, linked / "deep" / "er" / "bundle", key=KEY, now=NOW)


def test_where_no_work_tree_is_above_a_git_that_is_missing_is_no_reason_to_refuse(one, tmp_path, monkeypatch):
    """Failing closed is for where a repository is: a folder with none above it, and no git, is the ordinary case."""
    monkeypatch.setenv("PATH", str(tmp_path / "no-bin-here"))
    out = tmp_path / "plain" / "bundle"
    build(one, out, key=KEY, now=NOW)
    assert (out / "traces.jsonl").is_file()


# ---- the destination --------------------------------------------------------------------------------------------------

def test_the_config_names_a_model_and_an_endpoint_that_cannot_work_until_they_are_replaced(one, tmp_path):
    """Compass reads `model` and `api_base` from the YAML before any environment variable, and an endpoint that is not set
    falls back to OPENAI_API_KEY, ANTHROPIC_API_KEY and its default model. Both are written, as placeholders that fail
    closed: `.invalid` never resolves (RFC 6761), so a key in the shell can't send the data anywhere."""
    out = tmp_path / "bundle"
    build(one, out, key=KEY, now=NOW)
    cfg = config(out)
    assert cfg["model"] == MODEL_PLACEHOLDER and cfg["api_base"] == API_BASE_PLACEHOLDER
    host = urlparse(cfg["api_base"]).hostname
    assert host is not None and host.endswith(".invalid") and cfg["api_base"].startswith("https://")
    assert "/" not in cfg["model"] and not cfg["model"].startswith(("openai", "anthropic", "azure", "gpt", "claude"))
    text = (out / "compass.yaml").read_text(encoding="utf-8")
    assert "replace" in text.lower() and text.count("api_base") >= 2          # said in the header, and set


# ---- --code-base ------------------------------------------------------------------------------------------------------

def test_code_base_is_not_an_option_of_compass_input(one, tmp_path):
    """Compass reads the folder `code_base` names unmasked (it skips only .env, .pem and .key, and ignores .gitignore), so a
    raw export, a --hide-file or any data inside it could be opened by the model's own file tools. The option is gone."""
    done = cli("compass-input", *one, "--out", tmp_path / "bundle", "--code-base", tmp_path)
    assert done.returncode == 2 and "unrecognized arguments" in done.stderr and not (tmp_path / "bundle").exists()
    with pytest.raises(TypeError):
        build(one, tmp_path / "other", code_base=tmp_path, key=KEY, now=NOW)       # type: ignore[call-arg]
    out = tmp_path / "plain"
    build(one, out, key=KEY, now=NOW)
    assert "code_base" not in config(out)


def test_the_header_says_what_code_base_would_do(one, tmp_path):
    out = tmp_path / "bundle"
    build(one, out, key=KEY, now=NOW)
    flat = " ".join((out / "compass.yaml").read_text(encoding="utf-8").replace("#", " ").split())
    assert "code_base" in flat and "unmasked" in flat and "holds no data" in flat
    assert ".env" in flat and ".gitignore" in flat


# ---- the commands -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("flags", [["--trace", "a"], ["--hide", "Jane Roe"], ["--ethos", "ethos.md"],
                                   ["--hide-file", "names.txt"]])
def test_check_alone_refuses_the_flags_that_belong_to_building(one, tmp_path, flags):
    """`--check --out <bundle>` checks a bundle already made; a flag that shapes a bundle would be ignored without a word,
    and a --hide the user trusted to mask a name would mask nothing."""
    out = tmp_path / "bundle"
    build(one, out, key=KEY, now=NOW)
    done = cli("compass-input", "--out", out, "--check", *flags)
    assert done.returncode == 2 and "build" in done.stderr and flags[0] in done.stderr
    assert done.stdout == ""


def test_the_next_hint_quotes_a_path_with_spaces(one, tmp_path):
    out = tmp_path / "my bundle"
    done = cli("compass-input", *one, "--out", out)
    assert done.returncode == 0, done.stderr
    assert f"cd {shlex.quote(str(out))}," in done.stdout


@pytest.mark.parametrize("depth", [450, 300_000])
def test_an_export_nested_too_deep_is_refused_with_exit_2_and_no_traceback(tmp_path, depth):
    """json.loads gives up with a RecursionError at a depth that depends on the Python (about 1000 for 3.11); the masker
    stops at 200. Neither is a crash: a refusal that says what to do."""
    path = tmp_path / "deep.json"
    path.write_text('{"id":"t-1","timestamp":"2026-01-05T09:00:00Z","observations":[{"id":"o-1","type":"SPAN","name":"root",'
                    '"startTime":"2026-01-05T09:00:00Z","output":' + "[" * depth + '"x"' + "]" * depth + "}]}")
    done = cli("compass-input", path, "--out", tmp_path / "bundle")
    assert done.returncode == 2 and "Traceback" not in done.stderr and "nested" in done.stderr
    assert not (tmp_path / "bundle").exists()


# ---- the masker -------------------------------------------------------------------------------------------------------

def test_an_item_of_a_tool_list_that_is_not_a_definition_is_masked_not_kept():
    """`tools` holds definitions, and a harness may put anything in it: a list, a string, a number. What is not a definition
    is content, and masked as content."""
    out = Masker(KEY).content({"tools": [["jane.roe@example.com"], "jane.roe@example.com", 5, None,
                                          {"description": "mail jane.roe@example.com"}]})
    assert "jane.roe@example.com" not in str(out) and out["tools"][2:4] == [5, None]
