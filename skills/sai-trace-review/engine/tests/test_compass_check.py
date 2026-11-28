"""`compass-input --check`: the bundle read by NeMo Compass's own loaders, in an isolated environment, and held to the
manifest: a different number of conversations is an error, a session merged across files a warning. The engine never
imports Compass (the validator does, inside the isolated environment).

The check runs code that handles a customer's masked traces, so it is held to what a hostile folder or a changed index could
do to it (the security review's findings on the first version):

- the packages come from a lock shipped with the engine (compass_requirements.txt), installed with `uv pip install
  --require-hashes --no-deps --no-build`, and every one of them is pinned to exact versions with hashes (`uv run
  --with-requirements` does not check a hash: measured, a lock with the wrong hash still ran);
- the child's environment is an allowlist (PATH, HOME, LANG, LC_*, TMPDIR, UV_*, XDG_*, SSL_CERT_*, REQUESTS_CA_BUNDLE and
  *_PROXY), so a LANGFUSE_*, AWS_* or GITHUB_TOKEN of the caller's never reaches it; stdin is closed; the validator runs
  as `python -I -P`, so a file in the bundle's folder cannot shadow an import;
- the folder's compass.yaml is never run: the config is made again from the manifest and written outside the folder, and a
  compass.yaml that differs from it in anything but `model` and `api_base` is refused (a foreign one could name another
  Langfuse server, or a code_base);
- a validator that crashed is said to have crashed, apart from a machine with no uv or no network.

Most tests use a fake `uv` that makes a fake interpreter, which prints what the validator would. One test runs the real
thing, through uv and the network, on the repository's examples, and is opt-in (`pytest -m compass_integration`). Synthetic
traces only."""

import json
import os
import re
import subprocess
import sys
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import pytest

from sai_trace import compass_check
from sai_trace.compass_check import (
    ENV_NAMES,
    ENV_PREFIXES,
    LOCK,
    SENTINEL,
    check_bundle,
    compare,
)
from sai_trace.compass_input import COMPASS_VERSION, CONFIG, MANIFEST, build, config_text
from sai_trace.review import ReviewError
from tests.compass_data import edge_trace, write_json
from tests.test_compass_input import EXAMPLES, KEY, NOW, cli, manifest

ENGINE = Path(__file__).resolve().parents[1]

FAKE_UV = '''#!{python}
import json, os, sys, time
from pathlib import Path

args = sys.argv[1:]
control = Path({control!r})
mode = (control / "mode").read_text().strip() if (control / "mode").exists() else "ok"


def note():
    with open(control / "calls.jsonl", "a") as handle:
        handle.write(json.dumps({{"who": "uv", "args": args, "cwd": os.getcwd(), "env": sorted(os.environ)}}) + "\\n")


note()
if args[:1] == ["venv"]:
    target = Path(args[-1])
    (target / "bin").mkdir(parents=True)
    python = target / "bin" / "python"
    python.write_text(Path(__file__).with_name("fake_python.py").read_text())
    python.chmod(0o755)
    sys.exit(0)
if args[:2] == ["pip", "install"]:
    if mode == "install-slow":
        time.sleep(30)
    network = ("error: Failed to fetch: `https://pypi.org/simple/nemo-compass/`\\n  Caused by: dns error\\n")
    if mode == "offline-only" and "--offline" not in args:
        sys.stderr.write(network)
        sys.exit(2)
    if mode == "network":
        sys.stderr.write(network)
        sys.exit(2)
    if mode == "hash":
        sys.stderr.write("error: Failed to download distribution due to network timeout\\n  cause: Hash mismatch for "
                         "`zipp==4.1.2`\\n         Expected: sha256:0000\\n         Computed: sha256:b30c\\n")
        sys.exit(2)
    sys.exit(0)
sys.exit(3)
'''

FAKE_PYTHON = '''#!{python}
import json, os, subprocess, sys, time
from pathlib import Path

args = sys.argv[1:]
control = Path({control!r})
mode = (control / "mode").read_text().strip() if (control / "mode").exists() else "ok"
config = Path(args[-1])
with open(control / "calls.jsonl", "a") as handle:
    handle.write(json.dumps({{
        "who": "python", "args": args, "cwd": os.getcwd(), "env": sorted(os.environ), "config": config.read_text(),
        "stdin_is_devnull": os.path.samestat(os.fstat(0), os.stat(os.devnull))}}) + "\\n")
m = json.loads(Path("manifest.json").read_text())
report = {{"compass": "0.2.2", "records": m["traces"], "conversations": m["conversations"],
          "observations": m["observations"], "tool_calls": 3, "tool_definitions": 7, "unresolved_parents": 0,
          "truncated": False, "losses": {{}}, "signals": ["tool_issues"], "ethos": None}}
if mode == "crash":
    sys.stderr.write("Traceback (most recent call last):\\n  File \\"compass_validate.py\\", line 43, in main\\n"
                     "ModuleNotFoundError: No module named 'compass'\\n")
    sys.exit(1)
if mode == "slow":
    child = subprocess.Popen(["sleep", "30"])
    (control / "child.pid").write_text(str(child.pid))
    time.sleep(30)
if mode == "short":
    report["conversations"] -= 1
if mode == "losses":
    report["losses"] = {{"merge_incomplete": 2}}
    report["unresolved_parents"] = 3
if mode == "error":
    report = {{"compass": "0.2.2", "error": "TRACES INVALID: LangfuseTraceLoadError: Invalid Langfuse export"}}
if mode == "noise":
    print("litellm: a warning on stdout")
print({sentinel!r} + " " + json.dumps(report))
sys.exit(1 if "error" in report else 0)
'''


@pytest.fixture
def fake_uv(tmp_path) -> Path:
    """A `uv` that records how it was called and makes a fake interpreter that prints what the validator would. What it does
    is set by `mode(fake_uv, name)`, which writes a file it reads: the child's environment is an allowlist, so the fake
    can be told nothing through it."""
    folder = tmp_path / "fakebin"
    folder.mkdir()
    (folder / "fake_python.py").write_text(FAKE_PYTHON.format(python=sys.executable, sentinel=SENTINEL, control=str(folder)))
    script = folder / "uv"
    script.write_text(FAKE_UV.format(python=sys.executable, control=str(folder)))
    script.chmod(0o755)
    return script


def mode(fake_uv: Path, name: str) -> None:
    fake_uv.with_name("mode").write_text(name)


def env_for(fake_uv: Path, name: str) -> dict:
    mode(fake_uv, name)
    return env_with(fake_uv)


@pytest.fixture
def bundle(tmp_path) -> Path:
    """A bundle of three traces in two conversations (one session of two traces, one alone)."""
    path = write_json(tmp_path / "in", "t.json", [edge_trace("edge-0001", "session-alpha"),
                                                   edge_trace("edge-0002", "session-alpha"),
                                                   edge_trace("edge-0003", "session-bravo")])
    out = tmp_path / "bundle"
    build([path], out, key=KEY, now=NOW)
    return out


def calls(tmp_path) -> list[dict]:
    log = tmp_path / "fakebin" / "calls.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def env_with(fake_uv: Path) -> dict:
    return {**os.environ, "PATH": f"{fake_uv.parent}{os.pathsep}{os.environ['PATH']}"}


def agreeing(**changes) -> tuple[dict, dict]:
    m = {"schema": "sai-trace/compass-input/1", "compass_version": COMPASS_VERSION, "traces": 20, "conversations": 11,
         "observations": 54, "merged_sessions": 0, "sessions_across_files": 0}
    r = {"compass": COMPASS_VERSION, "records": 20, "conversations": 11, "observations": 54, "tool_calls": 12,
         "tool_definitions": 198, "unresolved_parents": 0, "truncated": False, "losses": {}}
    r.update(changes)
    return m, r


# ---- comparing Compass's reading with the manifest ---------------------------------------------------------------------

def test_a_reading_that_agrees_with_the_manifest_has_no_errors_and_no_warnings():
    assert compare(*agreeing()) == ([], [])


def test_a_different_number_of_conversations_is_an_error():
    errors, warnings = compare(*agreeing(conversations=10))
    assert len(errors) == 1 and "10 conversations" in errors[0] and "11" in errors[0] and warnings == []


@pytest.mark.parametrize("change, needle", [({"records": 19}, "19 records"), ({"observations": 53}, "53 observations"),
                                            ({"truncated": True}, "max_traces"),
                                            ({"compass": "0.3.0"}, "0.3.0")])
def test_every_other_disagreement_is_an_error_that_says_what_differs(change, needle):
    errors, _ = compare(*agreeing(**change))
    assert len(errors) == 1 and needle in errors[0]


def test_a_reading_compass_could_not_make_is_an_error_with_compass_own_words():
    errors, _ = compare({"conversations": 11}, {"compass": COMPASS_VERSION,
                                                 "error": "TRACES INVALID: LangfuseTraceLoadError: record 3"})
    assert errors == ["Compass can't read the bundle: TRACES INVALID: LangfuseTraceLoadError: record 3"]


def test_sessions_that_merge_are_a_warning_not_an_error():
    m, r = agreeing(conversations=8)
    m.update(conversations=8, merged_sessions=2, sessions_across_files=1)
    errors, warnings = compare(m, r)
    assert errors == [] and len(warnings) == 2
    assert "share a sessionId" in warnings[0] and "20 traces" in warnings[0] and "8 conversations" in warnings[0]
    assert "more than one file" in warnings[1]


def test_losses_and_unresolved_parents_are_warnings():
    _, warnings = compare(*agreeing(losses={"merge_incomplete": 2, "turn_gap": 1}, unresolved_parents=3))
    assert any("merge_incomplete ×2" in w and "turn_gap ×1" in w for w in warnings)
    assert any("3 observations" in w and "parent" in w for w in warnings)


# ---- running Compass's loaders ------------------------------------------------------------------------------------------

def test_the_check_installs_the_locked_packages_and_runs_the_validator_from_the_bundle(bundle, fake_uv, tmp_path):
    result = check_bundle(bundle, uv=str(fake_uv))
    assert result.status == "ok" and result.errors == []
    assert len(result.warnings) == 1 and "share a sessionId" in result.warnings[0]      # the bundle's one merged session
    made, installed, ran = calls(tmp_path)
    assert made["args"][:1] == ["venv"] and "--no-config" in made["args"] and "3.12" in made["args"]
    assert installed["args"][:2] == ["pip", "install"]
    for flag in ("--require-hashes", "--no-deps", "--no-build", "--no-config"):
        assert flag in installed["args"], flag
    lock = Path(installed["args"][installed["args"].index("-r") + 1])
    assert lock == LOCK and lock.is_file() and "--with" not in installed["args"]
    assert Path(made["cwd"]).resolve() != bundle.resolve() == Path(ran["cwd"]).resolve()   # uv never runs in the bundle
    assert Path(installed["cwd"]).resolve() != bundle.resolve()
    assert ran["args"][:2] == ["-I", "-P"] and Path(ran["args"][2]).name == "compass_validate.py"
    assert Path(ran["args"][2]).is_file() and ran["args"][3] == ran["args"][-1]


def test_the_result_carries_compasss_counts(bundle, fake_uv):
    result = check_bundle(bundle, uv=str(fake_uv))
    assert result.report["conversations"] == 2 and result.report["records"] == 3 and result.report["tool_definitions"] == 7


def test_noise_on_stdout_does_not_hide_the_report(bundle, fake_uv, monkeypatch):
    mode(fake_uv, "noise")
    assert check_bundle(bundle, uv=str(fake_uv)).status == "ok"


def test_a_different_count_of_conversations_makes_the_check_fail(bundle, fake_uv, monkeypatch):
    mode(fake_uv, "short")
    result = check_bundle(bundle, uv=str(fake_uv))
    assert result.status == "invalid" and len(result.errors) == 1 and "1 conversations" in result.errors[0]


def test_a_bundle_compass_cannot_read_is_invalid_with_its_message(bundle, fake_uv, monkeypatch):
    mode(fake_uv, "error")
    result = check_bundle(bundle, uv=str(fake_uv))
    assert result.status == "invalid" and "TRACES INVALID" in result.errors[0]


def test_losses_and_merges_are_warnings_on_an_ok_check(bundle, fake_uv, monkeypatch):
    mode(fake_uv, "losses")
    result = check_bundle(bundle, uv=str(fake_uv))
    assert result.status == "ok" and any("merge_incomplete" in w for w in result.warnings)
    assert any("share a sessionId" in w for w in result.warnings)            # 3 traces in 2 conversations


# ---- what the child can see ---------------------------------------------------------------------------------------------

HOSTILE = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "NVIDIA_API_KEY", "COMPASS_API_KEY", "COMPASS_MODEL", "COMPASS_API_BASE",
           "COMPASS_TELEMETRY_LANGSMITH_API_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_HOST",
           "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "GITHUB_TOKEN", "GH_TOKEN", "HF_TOKEN",
           "HUGGING_FACE_HUB_TOKEN", "GITLAB_TOKEN", "SSH_AUTH_SOCK", "PYTHONPATH", "PYTHONSTARTUP", "VIRTUAL_ENV",
           "OPENAI_BASE_URL", "OPENAI_API_BASE", "SLACK_BOT_TOKEN", "DATABASE_URL", "MY_SECRET", "NETRC")
KEPT = ("HTTPS_PROXY", "https_proxy", "NO_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "UV_CACHE_DIR",
        "UV_INDEX_URL", "XDG_CACHE_HOME", "LC_ALL", "LANG", "TMPDIR")
FORCED = ("LITELLM_LOCAL_MODEL_COST_MAP", "HF_HUB_OFFLINE", "PYTHONDONTWRITEBYTECODE")


def test_the_child_environment_is_an_allowlist_for_uv_and_for_the_validator(bundle, fake_uv, tmp_path, monkeypatch):
    for name in HOSTILE:
        monkeypatch.setenv(name, "must-not-reach-the-check")
    for name in KEPT:
        monkeypatch.setenv(name, "kept")
    assert check_bundle(bundle, uv=str(fake_uv)).status == "ok"
    for call in calls(tmp_path):
        names = set(call["env"])
        assert not names & set(HOSTILE), (call["who"], names & set(HOSTILE))
        assert set(KEPT) <= names, (call["who"], set(KEPT) - names)
        allowed = [n for n in names if n in ENV_NAMES or n.startswith(ENV_PREFIXES) or n.endswith(("_PROXY", "_proxy"))
                   or n in FORCED]
        assert {*names} - {*allowed} - {"__CF_USER_TEXT_ENCODING"} == set(), (call["who"], {*names} - {*allowed})
    validator = calls(tmp_path)[-1]
    assert set(FORCED) <= set(validator["env"])


def test_stdin_is_closed_for_every_child(bundle, fake_uv, tmp_path):
    """A child that reads stdin would wait on the terminal: the validator and uv are given /dev/null."""
    assert check_bundle(bundle, uv=str(fake_uv)).status == "ok"
    assert calls(tmp_path)[-1]["stdin_is_devnull"] is True


# ---- the folder's compass.yaml is never run ----------------------------------------------------------------------------

def edited(bundle: Path, **replacements) -> str:
    text = (bundle / CONFIG).read_text(encoding="utf-8")
    for old, new in replacements.items():
        text = re.sub(rf"^{old}:.*$", f"{old}: {new}", text, flags=re.MULTILINE)
    (bundle / CONFIG).write_text(text, encoding="utf-8")
    return text


def test_the_config_the_validator_reads_is_made_from_the_manifest_outside_the_folder(bundle, fake_uv, tmp_path):
    """A model and an endpoint the user set are theirs; the validator gets the config this bundle's manifest describes, from
    a file of its own, whatever the folder's compass.yaml says."""
    edited(bundle, model="vendor/zz-edited-model", api_base="https://llm.internal.example/v1")
    assert check_bundle(bundle, uv=str(fake_uv)).status == "ok"
    ran = calls(tmp_path)[-1]
    m = json.loads((bundle / MANIFEST).read_text(encoding="utf-8"))
    assert ran["config"] == config_text(m["conversations"], m["engine"], m["options"]["ethos"])
    assert "zz-edited-model" not in ran["config"] and "llm.internal" not in ran["config"]
    where = Path(ran["args"][-1]).resolve()
    assert where.name == CONFIG and bundle.resolve() not in where.parents


def altered(text: str, label: str) -> str:
    """The bundle's compass.yaml as a hostile or careless hand might have changed it."""
    if label == "a Langfuse server of its own":
        return text + "trace:\n  langfuse:\n    base_url: http://127.0.0.1:9\n"
    if label == "a code_base":
        return text + "code_base: /Users/someone/Projects\n"
    if label == "another trace file":
        return text.replace("path: traces.jsonl", "path: /etc/other.jsonl")
    if label == "an extra signal":
        return text.replace("user_sentiment: false", "user_sentiment: true")
    return text.replace("output_path: insights.yml", "output_path: /tmp/elsewhere.yml")


LABELS = ["a Langfuse server of its own", "a code_base", "another trace file", "an extra signal", "another output"]


@pytest.mark.parametrize("label", LABELS)
def test_a_compass_yaml_that_is_not_the_one_the_manifest_describes_is_refused_and_nothing_is_run(bundle, fake_uv, tmp_path,
                                                                                           label):
    (bundle / CONFIG).write_text(altered((bundle / CONFIG).read_text(encoding="utf-8"), label), encoding="utf-8")
    with pytest.raises(ReviewError, match="compass.yaml") as caught:
        check_bundle(bundle, uv=str(fake_uv))
    assert "differs" in str(caught.value) and calls(tmp_path) == []
    assert "127.0.0.1" not in str(caught.value) and "/Users/someone" not in str(caught.value)    # keys, never values


def test_the_refusal_names_the_keys_that_differ(bundle, fake_uv):
    (bundle / CONFIG).write_text((bundle / CONFIG).read_text(encoding="utf-8") + "code_base: /srv/code\n", encoding="utf-8")
    with pytest.raises(ReviewError, match="code_base") as caught:
        check_bundle(bundle, uv=str(fake_uv))
    assert "unmasked" in str(caught.value)                                   # why it is not allowed


@pytest.mark.parametrize("text", ["", "- a\n- list\n", "key: [unclosed", "x: &a [*a]\n", "model: " + "m" * 200_000])
def test_a_compass_yaml_that_is_not_a_config_or_too_big_is_refused(bundle, fake_uv, tmp_path, text):
    (bundle / CONFIG).write_text(text, encoding="utf-8")
    with pytest.raises(ReviewError, match="compass.yaml"):
        check_bundle(bundle, uv=str(fake_uv))
    assert calls(tmp_path) == []


def test_a_missing_compass_yaml_is_refused(bundle, fake_uv):
    (bundle / CONFIG).unlink()
    with pytest.raises(ReviewError, match="compass.yaml"):
        check_bundle(bundle, uv=str(fake_uv))


@pytest.mark.parametrize("change", [{"conversations": 0}, {"conversations": "3"}, {"engine": 5}, {"options": None},
                                    {"options": {"ethos": "yes"}}])
def test_a_manifest_that_cannot_describe_a_config_is_refused(bundle, fake_uv, change):
    m = json.loads((bundle / MANIFEST).read_text(encoding="utf-8"))
    m.update(change)
    (bundle / MANIFEST).write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ReviewError, match="manifest"):
        check_bundle(bundle, uv=str(fake_uv))


# ---- a check that cannot run, and one that crashed ----------------------------------------------------------------------

def test_without_uv_the_check_says_so(bundle, tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    result = check_bundle(bundle)
    assert result.status == "unavailable" and "uv" in result.message and "isolated" in result.message


def test_without_the_network_the_check_says_so(bundle, fake_uv, tmp_path, monkeypatch):
    mode(fake_uv, "network")
    result = check_bundle(bundle, uv=str(fake_uv))
    assert result.status == "unavailable" and "network" in result.message and "Failed to fetch" in result.message
    assert "nemo-compass==0.2.2" in result.message
    assert [c["who"] for c in calls(tmp_path)] == ["uv", "uv", "uv"]          # venv, install, install again --offline
    assert "--offline" in calls(tmp_path)[-1]["args"]


def test_where_the_network_is_down_but_uvs_cache_is_there_the_offline_try_is_enough(bundle, fake_uv, monkeypatch):
    mode(fake_uv, "offline-only")
    assert check_bundle(bundle, uv=str(fake_uv)).status == "ok"


def test_a_package_whose_hash_is_not_the_locks_is_unavailable_and_says_which(bundle, fake_uv, tmp_path, monkeypatch):
    mode(fake_uv, "hash")
    result = check_bundle(bundle, uv=str(fake_uv))
    assert result.status == "unavailable" and "Hash mismatch" in result.message and "zipp" in result.message
    assert "compass_requirements.txt" in result.message and "nothing was run" in result.message
    assert [c["who"] for c in calls(tmp_path)] == ["uv", "uv"]               # no second try, and the validator never ran


def test_a_validator_that_crashed_is_reported_as_a_crash_and_not_as_no_network(bundle, fake_uv, tmp_path, monkeypatch):
    mode(fake_uv, "crash")
    result = check_bundle(bundle, uv=str(fake_uv))
    assert result.status == "crashed" and "crashed" in result.message and "ModuleNotFoundError" in result.message
    assert "network" not in result.message and "needs uv" not in result.message
    assert [c["who"] for c in calls(tmp_path)] == ["uv", "uv", "python"]      # and no offline retry of a crash


def test_a_check_that_takes_too_long_is_unavailable_not_hung(bundle, fake_uv, monkeypatch):
    mode(fake_uv, "install-slow")
    result = check_bundle(bundle, uv=str(fake_uv), timeout=1)
    assert result.status == "unavailable" and "1 s" in result.message


def test_a_timeout_ends_the_whole_process_group_of_the_validator(bundle, fake_uv, tmp_path, monkeypatch):
    """The validator's own children (Compass starts some) would outlive a timeout that only stopped the parent."""
    mode(fake_uv, "slow")
    result = check_bundle(bundle, uv=str(fake_uv), timeout=2)
    assert result.status == "unavailable" and "2 s" in result.message
    child = int((fake_uv.parent / "child.pid").read_text())
    gone = False
    for _ in range(50):                                                      # a killed child is reaped soon after
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            gone = True
            break
        subprocess.run(["sleep", "0.1"], check=False)
    assert gone


def test_a_folder_that_is_not_a_bundle_is_refused(tmp_path, fake_uv):
    with pytest.raises(ValueError, match="manifest.json"):
        check_bundle(tmp_path, uv=str(fake_uv))
    (tmp_path / "manifest.json").write_text(json.dumps({"schema": "something/else"}))
    with pytest.raises(ValueError, match="not a compass-input bundle"):
        check_bundle(tmp_path, uv=str(fake_uv))


# ---- through the command line ------------------------------------------------------------------------------------------

def test_build_then_check_in_one_command(tmp_path, fake_uv):
    path = write_json(tmp_path / "in", "t.json", [edge_trace("edge-0001", "session-alpha"),
                                                   edge_trace("edge-0002", "session-bravo")])
    out = tmp_path / "bundle"
    done = cli("compass-input", path, "--out", out, "--check", env=env_with(fake_uv))
    assert done.returncode == 0, done.stderr
    assert "compass-input: 2 traces in 2 conversations" in done.stdout
    assert "check: Compass 0.2.2 reads 2 conversations from 2 traces (8 observations, 7 tool definitions)" in done.stdout
    assert done.stdout.rstrip().endswith("check: 0 errors, 0 warnings")


def test_a_failed_check_exits_1_and_keeps_the_bundle(tmp_path, fake_uv):
    path = write_json(tmp_path / "in", "t.json", edge_trace("edge-0001", "session-alpha"))
    out = tmp_path / "bundle"
    done = cli("compass-input", path, "--out", out, "--check", env=env_for(fake_uv, "short"))
    assert done.returncode == 1 and "error: Compass reads 0 conversations" in done.stdout
    assert done.stdout.rstrip().endswith("check: 1 errors, 0 warnings") and (out / "manifest.json").is_file()


def test_a_check_without_uv_or_network_exits_2_and_says_so(tmp_path, fake_uv):
    path = write_json(tmp_path / "in", "t.json", edge_trace("edge-0001", "session-alpha"))
    done = cli("compass-input", path, "--out", tmp_path / "one", "--check", env=env_for(fake_uv, "network"))
    assert done.returncode == 2 and done.stderr.startswith("error: ") and "network" in done.stderr
    assert (tmp_path / "one" / "traces.jsonl").is_file()                     # built; only the check couldn't run
    empty = tmp_path / "empty"
    empty.mkdir()
    done = cli("compass-input", path, "--out", tmp_path / "two", "--check", env={**os.environ, "PATH": str(empty)})
    assert done.returncode == 2 and "uv" in done.stderr


def test_a_crashed_validator_exits_2_with_its_own_message(tmp_path, fake_uv):
    path = write_json(tmp_path / "in", "t.json", edge_trace("edge-0001", "session-alpha"))
    done = cli("compass-input", path, "--out", tmp_path / "one", "--check", env=env_for(fake_uv, "crash"))
    assert done.returncode == 2 and "crashed" in done.stderr and "network" not in done.stderr
    assert (tmp_path / "one" / "traces.jsonl").is_file()


def test_a_bundle_already_built_can_be_checked_alone(bundle, fake_uv):
    done = cli("compass-input", "--out", bundle, "--check", env=env_with(fake_uv))
    assert done.returncode == 0 and "reads 2 conversations from 3 traces" in done.stdout
    assert "compass-input:" not in done.stdout                               # nothing was built
    done = cli("compass-input", "--out", bundle.parent / "in", "--check", env=env_with(fake_uv))
    assert done.returncode == 2 and "manifest.json" in done.stderr


def test_a_bundle_whose_compass_yaml_was_swapped_is_refused_by_the_command(bundle, fake_uv):
    (bundle / CONFIG).write_text((bundle / CONFIG).read_text(encoding="utf-8") + "code_base: /srv/code\n", encoding="utf-8")
    done = cli("compass-input", "--out", bundle, "--check", env=env_with(fake_uv))
    assert done.returncode == 2 and "code_base" in done.stderr and "differs" in done.stderr


def test_the_check_warns_of_sessions_that_merge(bundle, fake_uv):
    done = cli("compass-input", "--out", bundle, "--check", env=env_with(fake_uv))
    assert "warning: 3 traces are read as 2 conversations" in done.stdout and "share a sessionId" in done.stdout
    assert done.stdout.rstrip().endswith("check: 0 errors, 1 warnings")


# ---- the lock ----------------------------------------------------------------------------------------------------------

def lock_entries() -> list[tuple[str, list[str]]]:
    """(requirement line, its hashes) of each package in the lock."""
    entries: list[tuple[str, list[str]]] = []
    for line in LOCK.read_text(encoding="utf-8").splitlines():
        stripped = line.strip().rstrip("\\").strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("--hash="):
            entries[-1][1].append(stripped.removeprefix("--hash="))
        else:
            entries.append((stripped, []))
    return entries


def test_the_lock_pins_every_package_to_a_version_with_hashes_and_names_compass():
    entries = lock_entries()
    assert len(entries) > 50
    names = {}
    for requirement, hashes in entries:
        assert re.fullmatch(r"[A-Za-z0-9_.\-]+==[A-Za-z0-9_.!+\-]+( ; .+)?", requirement), requirement
        assert hashes and all(re.fullmatch(r"sha256:[0-9a-f]{64}", h) for h in hashes), requirement
        names[requirement.split("==")[0].lower()] = requirement
    assert names["nemo-compass"].startswith(f"nemo-compass=={COMPASS_VERSION}")
    assert {"langfuse", "litellm", "pydantic", "pyyaml"} <= set(names)


def test_the_lock_names_no_index_no_url_and_no_editable_install():
    """A lock that could say where to fetch from would put the pin in the lock's own hands."""
    lines = [line for line in LOCK.read_text(encoding="utf-8").splitlines() if not line.lstrip().startswith("#")]
    text = "\n".join(lines)
    for forbidden in ("--index-url", "--extra-index-url", "--find-links", "--trusted-host", "-e ", "git+", " @ ", "http://",
                      "https://", "file:"):
        assert forbidden not in text, forbidden


def test_the_lock_is_part_of_the_package():
    """uv_build ships every file under the module folder: the lock sits beside the check, not beside the tests."""
    assert LOCK.parent == Path(compass_check.__file__).parent and LOCK.name == "compass_requirements.txt"
    pyproject = tomllib.loads((ENGINE / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["tool"]["uv"]["build-backend"]["module-name"] == "sai_trace"


# ---- the network test is opt-in ----------------------------------------------------------------------------------------

def test_the_test_that_needs_uv_and_the_network_is_opt_in():
    """A default run needs neither: `pytest -m compass_integration` runs it, as the marker says."""
    pyproject = tomllib.loads((ENGINE / "pyproject.toml").read_text(encoding="utf-8"))
    options = pyproject["tool"]["pytest"]["ini_options"]
    assert "not compass_integration" in options["addopts"]
    assert any(marker.startswith("compass_integration") and "-m compass_integration" in marker
               for marker in options["markers"])


# ---- the engine never imports Compass ----------------------------------------------------------------------------------

def test_no_engine_module_imports_compass_when_it_is_loaded():
    """Compass lives in the validator's own environment: loading every module the command uses, the validator included,
    imports neither compass nor trace_ingest (the validator imports them only when it runs)."""
    code = ("import sys, sai_trace.cli, sai_trace.compass_input, sai_trace.compass_mask, sai_trace.compass_check, "
            "sai_trace.compass_validate, sai_trace.gate; bad = [m for m in sys.modules if m.split('.')[0] in ('compass', "
            "'trace_ingest', 'langfuse', 'litellm')]; sys.exit(','.join(bad) or 0)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr + str(done.returncode)


def test_the_validator_is_a_file_the_engine_ships_next_to_the_check():
    """It runs by path in an environment that doesn't hold the engine, so it repeats the line that marks its report."""
    from sai_trace import compass_validate

    path = Path(compass_check.__file__).with_name("compass_validate.py")
    assert path.is_file() and Path(compass_validate.__file__) == path
    assert compass_validate.SENTINEL == SENTINEL
    assert "LITELLM_LOCAL_MODEL_COST_MAP" in path.read_text(encoding="utf-8")


# ---- the real thing ---------------------------------------------------------------------------------------------------

@pytest.mark.compass_integration
@pytest.mark.skipif(not EXAMPLES, reason="the repository's examples are not beside the skill")
def test_compass_itself_reads_the_examples_bundle_and_refuses_a_broken_one(tmp_path):
    """Runs uv and the network (the locked packages, installed once into uv's cache): Compass's own export loader reads the
    bundle made from the repository's examples, in as many conversations as the manifest says, and reads a bundle with a
    field taken out as the error it is. Opt-in (`pytest -m compass_integration`); skipped where uv or the network is
    missing."""
    out = tmp_path / "bundle"
    build(EXAMPLES, out, key=KEY, now=datetime.now(UTC))
    result = check_bundle(out, timeout=900)
    if result.status == "unavailable":
        pytest.skip(result.message.splitlines()[0])
    assert result.status == "ok", (result.errors, result.message)
    m = manifest(out)
    assert (result.report["conversations"], result.report["records"]) == (m["conversations"], m["traces"]) == (11, 20)
    assert result.report["observations"] == m["observations"] and result.report["truncated"] is False
    assert result.report["losses"] == {} and result.report["tool_definitions"] > 0
    assert result.errors == [] and result.report["compass"] == COMPASS_VERSION

    body = json.loads((out / "traces.jsonl").read_text(encoding="utf-8").splitlines()[0])
    del body["observations"][0]["usageDetails"]
    broken = (out / "traces.jsonl")
    broken.write_text(json.dumps(body) + "\n", encoding="utf-8")
    result = check_bundle(out, timeout=900)
    assert result.status == "invalid" and "usage_details" in " ".join(result.errors)      # Compass names the field it reads
    assert "Field required" in " ".join(result.errors)


def test_a_warning_is_printed_once_when_the_bundle_is_built_and_checked_in_one_command(tmp_path, fake_uv):
    """Building warns of sessions that merge, and the check warns of them again from the manifest: one line each, once."""
    one = write_json(tmp_path / "in", "one.json", [edge_trace("edge-0001", "session-alpha"),
                                                    edge_trace("edge-0002", "session-bravo")])
    two = write_json(tmp_path / "in", "two.json", edge_trace("edge-0003", "session-alpha"))
    done = cli("compass-input", one, two, "--out", tmp_path / "bundle", "--check", env=env_with(fake_uv))
    assert done.returncode == 0, done.stderr
    lines = (done.stdout + done.stderr).splitlines()
    assert sum("more than one file" in line for line in lines) == 1
    assert sum("share a sessionId" in line for line in lines) == 1
    assert done.stdout.rstrip().endswith("check: 0 errors, 2 warnings")


def test_the_session_warnings_have_one_source_for_the_build_and_the_check():
    from sai_trace.compass_input import session_warnings

    m = {"traces": 20, "conversations": 8, "merged_sessions": 2, "sessions_across_files": 1}
    assert session_warnings(m) == compare({**m, "compass_version": COMPASS_VERSION, "observations": 54}, agreeing(
        conversations=8)[1])[1][:2]
    assert session_warnings({"traces": 3, "conversations": 3, "merged_sessions": 0, "sessions_across_files": 0}) == []
