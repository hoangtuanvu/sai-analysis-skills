"""traces: the scored dev trajectories of a Harbor job made into input for NeMo Compass 0.2.2 (a research preview).

The engine never imports Compass: it stages the trajectories (one a line, the tools lifted, one-step-or-more only) and the
rewards, and a helper that ships in the engine converts them inside `uv run --python 3.12 --with nemo-compass==0.2.2`, with
Compass's own ATIF loader and models, in an environment that holds only what uv and a network need. These tests run that whole
path with a stub uv and a fake trace_ingest; tests/test_traces_integration.py runs it for real when asked."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pytest
import yaml
from sai_loop import traces as traces_module
from sai_loop.harbor import read_job
from sai_loop.refusals import REFUSALS

from tests.compass_fakes import install_stub_uv, set_helper_env, set_mode, stub_call, stub_calls
from tests.harbor_jobs import SECRET, write_job
from tests.helpers import read_json, sha256_of, write

OK = {"reward": 1, "cites_policy": 1, "answers_question": 1}
LOW = {"reward": 0, "cites_policy": 0, "answers_question": 0}
HALF = {"reward": 0.5, "cites_policy": 1, "answers_question": 0}
TELEMETRY = "COMPASS_TELEMETRY_LANGSMITH_API_KEY"

# dev-001: a relay trajectory beside a longer plain one, and a plain one; dev-002: a plain one, a void, one without a
# trajectory, one with zero steps
SPECS = [
    {"task": "dev-001", "attempt": 1, "rewards": OK, "turns": 4, "relay": {"turns": 2}},
    {"task": "dev-001", "attempt": 2, "rewards": HALF, "turns": 3, "tool_calls": 2},
    {"task": "dev-002", "attempt": 1, "rewards": LOW, "turns": 2},
    {"task": "dev-002", "attempt": 2, "rewards": None, "exception": "ApiRateLimitError", "atif": "final"},
    {"task": "dev-002", "attempt": 3, "rewards": OK, "atif": "none"},
    {"task": "dev-002", "attempt": 4, "rewards": OK, "atif": "empty"},
]
KEPT = 3                                    # the trials Compass gets: the first three


@pytest.fixture
def stub(tmp_path, monkeypatch):
    monkeypatch.delenv(TELEMETRY, raising=False)
    return install_stub_uv(tmp_path, monkeypatch)


def job_of(tmp_path, specs=SPECS, name="dev-job", **over):
    return write_job(tmp_path / "job", specs, name=name, **over)


def traces(loop, job, out, *extra):
    """`sai-loop traces` as the person who has cleared the endpoint runs it. A test of a refusal calls `loop` itself."""
    return loop("traces", job, f"--out={out}", "--endpoint-cleared", *extra)


def trial_names(job):
    return sorted(trial.folder.name for trial in read_job(job).trials)


# what it writes

def test_the_scored_trajectories_become_canonical_lines_with_their_rewards(loop, run, tmp_path, stub):
    job = job_of(tmp_path)
    out = tmp_path / "bundle"
    done = traces(loop, job, out, f"--run={run}")
    assert done.code == 0, done.err
    lines = [json.loads(line) for line in (out / "traces.jsonl").read_text(encoding="utf-8").splitlines()]
    names = trial_names(job)
    assert [line["id"] for line in lines] == names[:KEPT]
    assert [line["case_id"] for line in lines] == ["dev-001", "dev-001", "dev-002"]
    assert lines[0]["evaluator_results"] == OK and lines[1]["evaluator_results"] == HALF and lines[2]["evaluator_results"] == LOW
    assert lines[0]["steps"] == 3                                        # the relay file, not the longer plain one
    assert lines[1]["steps"] == 4
    assert all(line["schema_version"] == "3" for line in lines)
    assert "wrote traces.jsonl, compass.yaml and manifest.json" in done.out and f"{KEPT} trajectories" in done.out


def test_the_manifest_says_what_went_in_and_what_stayed_out(loop, run, tmp_path, stub):
    job = job_of(tmp_path)
    out = tmp_path / "bundle"
    traces(loop, job, out, f"--run={run}")
    manifest = read_json(out / "manifest.json")
    names = trial_names(job)
    assert manifest["schema"] == "sai-loop/traces/1" and manifest["split"] == "dev" and manifest["traces"] == KEPT
    assert manifest["scored"] == KEPT and manifest["warnings"] == [] and manifest["endpoint_cleared"] is True
    assert manifest["run"] == str(run) and "dev_checked" not in manifest
    assert manifest["job"] == {"name": "dev-job", "trials": 6}
    assert manifest["compass"]["requested"] == "0.2.2" and manifest["compass"]["python"] == "3.12"
    assert [(e["trial"], e["task"], e["source"], e["steps"], e["reward"], e["line"]) for e in manifest["entries"]] == [
        (names[0], "dev-001", "relay", 3, 1.0, 1), (names[1], "dev-001", "trajectory", 4, 0.5, 2),
        (names[2], "dev-002", "trajectory", 3, 0.0, 3)]
    assert {(e["trial"], e["reason"]) for e in manifest["excluded"]} == {
        (names[3], "void"), (names[4], "no trajectory"), (names[5], "no steps")}
    assert next(e for e in manifest["excluded"] if e["reason"] == "void")["detail"] == "ApiRateLimitError"
    assert SECRET not in json.dumps(manifest)


def test_compass_yaml_is_compass_own_config(loop, run, tmp_path, stub):
    out = tmp_path / "bundle"
    traces(loop, job_of(tmp_path), out, f"--run={run}")
    config = yaml.safe_load((out / "compass.yaml").read_text(encoding="utf-8"))
    assert config == {"output_path": "insights.yml", "max_tokens": 16384, "model": "set-an-approved-model",
                      "api_base": "https://set-an-approved-endpoint.invalid/v1",
                      "trace": {"filesystem": {"path": "traces.jsonl"}},
                      "compass_signals": {"user_sentiment": False}, "ethos_path": "ETHOS.md"}


def test_a_run_always_has_an_ethos_so_a_bundle_always_has_one(loop, tmp_path, stub, world):
    out = tmp_path / "bundle"
    run = tmp_path / "runs" / "e"
    assert loop(*world.init_argv(run)).code == 0
    assert traces(loop, job_of(tmp_path), out, f"--run={run}").code == 0
    config = yaml.safe_load((out / "compass.yaml").read_text(encoding="utf-8"))
    assert config["ethos_path"] == "ETHOS.md" and (out / "ETHOS.md").read_bytes() == world.ethos.read_bytes()
    assert read_json(out / "manifest.json")["ethos"] == {"sha256": sha256_of(world.ethos)}


def test_an_ethos_is_copied_and_hashed(loop, run, tmp_path, stub):
    ethos = write(tmp_path / "MY-ETHOS.md", "The agent answers from the policy documents only.\n")
    out = tmp_path / "bundle"
    traces(loop, job_of(tmp_path), out, f"--ethos={ethos}", f"--run={run}")
    assert (out / "ETHOS.md").read_text(encoding="utf-8") == ethos.read_text(encoding="utf-8")
    assert read_json(out / "manifest.json")["ethos"] == {"sha256": sha256_of(ethos)}
    assert yaml.safe_load((out / "compass.yaml").read_text(encoding="utf-8"))["ethos_path"] == "ETHOS.md"


def test_the_runs_ethos_is_the_default_and_an_explicit_one_replaces_it(loop, run, tmp_path, stub, world):
    job = job_of(tmp_path)
    out = tmp_path / "a"
    traces(loop, job, out, f"--run={run}")
    assert read_json(out / "manifest.json")["ethos"] == {"sha256": sha256_of(world.ethos)}
    other = write(tmp_path / "other.md", "A different ethos.\n")
    out2 = tmp_path / "b"
    traces(loop, job, out2, f"--run={run}", f"--ethos={other}")
    assert (out2 / "ETHOS.md").read_text(encoding="utf-8") == "A different ethos.\n"


def test_an_ethos_that_is_not_a_file_is_refused(loop, run, tmp_path, stub):
    done = traces(loop, job_of(tmp_path), tmp_path / "bundle", f"--ethos={tmp_path / 'nowhere.md'}", f"--run={run}")
    assert done.code == 2 and done.key == "bad-input" and "--ethos" in done.err and not (tmp_path / "bundle").exists()


def test_the_header_says_what_reaches_the_model_and_where_telemetry_goes(loop, run, tmp_path, stub):
    out = tmp_path / "bundle"
    traces(loop, job_of(tmp_path), out, f"--run={run}")
    text = (out / "compass.yaml").read_text(encoding="utf-8")
    head = " ".join(line.removeprefix("#").strip() for line in text.splitlines() if line.startswith("#"))
    for part in ("compass --config compass.yaml", "THE CONTROL IS THE ENDPOINT", "does no redaction", "NOT MASKED",
                 "sai-loop did not mask", "COMPASS_API_KEY", "fail closed", "OPENAI_API_KEY", ".env",
                 "COMPASS_TELEMETRY_LANGSMITH_API_KEY", "LangSmith", "user_sentiment", "code_base"):
        assert part in head, part


def test_what_lane_b_says_too_is_said_in_its_words():
    """sai-trace-review's compass-input says the same things in the header of its compass.yaml, in the same words (checked where it
    is installed beside this skill, or at SAI_COMPASS_INPUT_SOURCE)."""
    other = Path(os.environ.get("SAI_COMPASS_INPUT_SOURCE", Path(__file__).resolve().parents[3] / "sai-trace-review" / "engine"
                                 / "sai_trace" / "compass_input.py"))
    if not other.is_file():
        pytest.skip("sai-trace-review's compass_input.py is not beside this skill")

    def paragraph(text: str, starts: str) -> str:
        """The `# ` comment paragraph that starts with `starts`, as one line of words."""
        found, on = [], False
        for line in text.splitlines():
            body = line[1:].strip() if line.startswith("#") else None
            if not on and body is not None and body.startswith(starts):
                on = True
            if on:
                if not body:
                    break
                found.append(body)
        return " ".join(" ".join(found).split())

    theirs, mine = other.read_text(encoding="utf-8"), traces_module.HEADER
    assert paragraph(mine, "TELEMETRY AND SENTIMENT") == paragraph(theirs, "TELEMETRY AND SENTIMENT") != ""
    assert paragraph(mine, "CODE:").split("no option for it.", 1)[1] == paragraph(theirs, "CODE:").split("no option for it.", 1)[1]
    assert " ".join(traces_module.PLACEHOLDERS_FAIL_CLOSED.split()) in paragraph(theirs, "THE CONTROL IS THE ENDPOINT")
    assert " ".join(traces_module.PLACEHOLDERS_FAIL_CLOSED.split()) in paragraph(mine, "THE CONTROL IS THE ENDPOINT")
    assert f'MODEL_PLACEHOLDER = "{traces_module.MODEL_PLACEHOLDER}"' in theirs
    assert f'API_BASE_PLACEHOLDER = "{traces_module.API_BASE_PLACEHOLDER}"' in theirs
    assert "COMPASS_TELEMETRY_LANGSMITH_API_KEY" in theirs and traces_module.TELEMETRY_VAR in theirs


# the conversion runs apart

def test_compass_goes_into_a_throwaway_venv_hash_checked_and_the_helper_runs_isolated_in_it(loop, run, tmp_path, stub):
    out = tmp_path / "bundle"
    assert traces(loop, job_of(tmp_path), out, f"--run={run}").code == 0
    venv_call, install = stub_calls(stub)
    venv = Path(venv_call["argv"][-1])
    assert venv_call["argv"][:-1] == ["--no-config", "venv", "--python", "3.12"] and venv.name == "venv"
    assert install["argv"][:3] == ["--no-config", "pip", "install"]
    assert install["argv"][install["argv"].index("--python") + 1] == str(venv / "bin" / "python")
    assert {"--require-hashes", "--no-deps", "--no-build"} <= set(install["argv"])
    assert Path(install["argv"][install["argv"].index("-r") + 1]) == traces_module.REQUIREMENTS and traces_module.REQUIREMENTS.is_file()
    helper = stub_call(stub)
    argv = helper["argv"]
    assert argv[:2] == ["-I", "-P"] and Path(argv[2]) == traces_module.HELPER and Path(argv[2]).is_file()
    assert {"--input", "--scores", "--out", "--report"} <= set(argv)
    for call in (venv_call, install, helper):
        assert call["stdin_tty"] is False
        assert Path(call["cwd"]) not in (out, tmp_path / "job", run) and "sai-loop-traces" in call["cwd"]
        assert not Path(call["cwd"]).exists()                                   # its staging folder is gone
    assert not venv.exists()


def test_the_shipped_lock_pins_compass_and_everything_it_needs_by_hash():
    text = traces_module.REQUIREMENTS.read_text(encoding="utf-8")
    blocks = [block for block in re.split(r"\n(?=[A-Za-z0-9][A-Za-z0-9._-]*==)", text) if re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*==", block)]
    assert len(blocks) >= 80
    names = {block.split("==")[0].lower() for block in blocks}
    assert "nemo-compass==" + traces_module.COMPASS_VERSION in [block.split(" ")[0] for block in blocks]
    assert {"pydantic", "litellm"} & names
    for block in blocks:
        assert re.match(r"[A-Za-z0-9._-]+==[0-9][^\s\\]*", block) and len(re.findall(r"--hash=sha256:[0-9a-f]{64}", block)) >= 1, block[:40]
    assert "--index-url" not in text and "git+" not in text
    for line in text.splitlines():                                     # nothing but requirements, their hashes and comments: uv refuses the file
        assert (not line.strip() or line.lstrip().startswith("#")
                or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*==[^\s\\]+( ; [^\\]+?)?( \\)?", line)
                or re.fullmatch(r"    --hash=sha256:[0-9a-f]{64}( \\)?", line)), line
    assert f"nemo-compass=={traces_module.COMPASS_VERSION}" in text.splitlines()[5]               # the command that remakes it


def test_the_helper_gets_only_the_environment_uv_and_a_network_need(loop, run, tmp_path, stub, monkeypatch):
    allowed = {"HOME": "/home/x", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "TMPDIR": str(tmp_path), "UV_CACHE_DIR": "/c",
               "XDG_CACHE_HOME": "/x", "SSL_CERT_FILE": "/ssl", "SSL_CERT_DIR": "/ssld", "REQUESTS_CA_BUNDLE": "/ca",
               "HTTPS_PROXY": "http://p", "no_proxy": "localhost", "ALL_PROXY": "http://q"}
    denied = {"AWS_SECRET_ACCESS_KEY": "s", "AWS_PROFILE": "p", "GITHUB_TOKEN": "g", "HF_TOKEN": "h", "OPENAI_API_KEY": "o",
              "ANTHROPIC_API_KEY": "a", "LANGFUSE_SECRET_KEY": "l", "COMPASS_API_KEY": "c", "COMPASS_MODEL": "m",
              TELEMETRY: "sk-lsv2-SENTINEL", "PYTHONPATH": "/evil", "SAI_DEBUG": "1", "MY_SECRET_THING": "x", "COOKIE": "c"}
    for name, value in {**allowed, **denied}.items():
        monkeypatch.setenv(name, value)
    assert traces(loop, job_of(tmp_path), tmp_path / "bundle", f"--run={run}").code == 0
    for seen in (*(call["env"] for call in stub_calls(stub)), stub_call(stub)["env"]):          # uv venv, uv pip install, the helper
        assert not set(denied) & set(seen), set(denied) & set(seen)
        assert all(seen.get(name) == value for name, value in allowed.items())
        extra = {name for name in set(seen) - set(allowed) if not name.startswith("UV_")}
        # PATH is the parent's, our constants are ours, and the system adds a few of its own to any process it starts
        assert extra <= {"PATH", "LITELLM_LOCAL_MODEL_COST_MAP", "HF_HUB_OFFLINE", "PYTHONNOUSERSITE", "PYTHONDONTWRITEBYTECODE",
                         "__PYVENV_LAUNCHER__", "LC_CTYPE", "__CF_USER_TEXT_ENCODING"}, extra


def test_the_environment_function_is_the_allowlist(monkeypatch):
    environ = {"PATH": "/bin", "HOME": "/h", "LANG": "C", "LC_CTYPE": "C", "UV_INDEX_URL": "u", "XDG_DATA_HOME": "x",
               "SSL_CERT_FILE": "s", "REQUESTS_CA_BUNDLE": "r", "HTTP_PROXY": "p", "no_proxy": "n", "AWS_REGION": "x",
               "GITHUB_TOKEN": "t", "HF_TOKEN": "t", "OPENAI_API_KEY": "k", "LANGFUSE_HOST": "h", "COMPASS_X": "c",
               "PROXY_NOT": "x", "MY_PROXYISH": "x", "TMPDIR": "/t"}
    given = traces_module.helper_environment(environ)
    assert set(given) == {"PATH", "HOME", "LANG", "LC_CTYPE", "UV_INDEX_URL", "XDG_DATA_HOME", "SSL_CERT_FILE",
                          "REQUESTS_CA_BUNDLE", "HTTP_PROXY", "no_proxy", "TMPDIR", "LITELLM_LOCAL_MODEL_COST_MAP",
                          "HF_HUB_OFFLINE", "PYTHONNOUSERSITE", "PYTHONDONTWRITEBYTECODE"}


# the telemetry variable

def test_the_langsmith_telemetry_variable_is_warned_about_loudly(loop, run, tmp_path, stub, monkeypatch):
    monkeypatch.setenv(TELEMETRY, "sk-lsv2-SENTINEL")
    out = tmp_path / "bundle"
    done = traces(loop, job_of(tmp_path), out, f"--run={run}")
    assert done.code == 0
    assert "WARNING" in done.err and TELEMETRY in done.err and "LangSmith" in done.err and "unset" in done.err
    manifest = read_json(out / "manifest.json")
    assert len(manifest["warnings"]) == 1 and TELEMETRY in manifest["warnings"][0] and "LangSmith" in manifest["warnings"][0]
    everything = done.out + done.err + json.dumps(manifest) + (out / "compass.yaml").read_text(encoding="utf-8")
    assert "SENTINEL" not in everything and TELEMETRY not in stub_call(stub)["env"]
    assert not any(TELEMETRY in call["env"] for call in stub_calls(stub))


def test_no_warning_where_the_variable_is_not_set(loop, run, tmp_path, stub):
    out = tmp_path / "bundle"
    done = traces(loop, job_of(tmp_path), out, f"--run={run}")
    assert TELEMETRY not in done.err and "WARNING" not in done.err and read_json(out / "manifest.json")["warnings"] == []


def test_an_empty_variable_is_not_a_key(loop, run, tmp_path, stub, monkeypatch):
    monkeypatch.setenv(TELEMETRY, "")
    assert "WARNING" not in traces(loop, job_of(tmp_path), tmp_path / "bundle", f"--run={run}").err


# the two words traces needs: the run, and that the endpoint is cleared

def test_without_a_run_it_is_refused_and_nothing_is_written(loop, tmp_path, stub):
    out = tmp_path / "bundle"
    done = loop("traces", job_of(tmp_path), f"--out={out}", "--endpoint-cleared")
    assert done.code == 2 and done.key == "traces-needs-run" and done.out == ""
    for part in ("--run", "dev tasks", "experimenter", "test or holdout"):
        assert part in done.err, part
    assert not out.exists() and not stub["log"].exists()


def test_without_the_endpoint_word_it_is_refused_and_nothing_is_written(loop, run, tmp_path, stub):
    out = tmp_path / "bundle"
    done = loop("traces", job_of(tmp_path), f"--out={out}", f"--run={run}")
    assert done.code == 2 and done.key == "endpoint-not-cleared" and done.out == ""
    for part in ("--endpoint-cleared", "does not mask", "The control is the endpoint", "UNMASKED", "a model you host yourselves",
                 "compass.yaml's model and api_base", "without it nothing is written"):
        assert part in done.err, part
    assert not out.exists() and not stub["log"].exists()


def test_both_words_are_asked_for_before_anything_is_read(loop, run, tmp_path, stub):
    gone = tmp_path / "nowhere"
    assert loop("traces", gone, f"--out={tmp_path / 'bundle'}", "--endpoint-cleared").key == "traces-needs-run"
    assert loop("traces", gone, f"--out={tmp_path / 'bundle'}", f"--run={run}").key == "endpoint-not-cleared"
    assert loop("traces", gone, f"--out={tmp_path / 'bundle'}").key == "traces-needs-run"


def test_the_library_refuses_without_the_word_too(run, tmp_path, stub):
    """A caller that is not the command line gets the same refusal: the word is part of the call."""
    from sai_loop.refusals import Refusal
    from sai_loop.workspace import Run
    with pytest.raises(Refusal) as caught:
        traces_module.build_traces(job_of(tmp_path), tmp_path / "bundle", run=Run.open(run), ethos=None, endpoint_cleared=False)
    assert caught.value.key == "endpoint-not-cleared" and not (tmp_path / "bundle").exists() and not stub["log"].exists()


def test_the_endpoint_word_is_recorded_in_the_manifest(loop, run, tmp_path, stub):
    out = tmp_path / "bundle"
    assert traces(loop, job_of(tmp_path), out, f"--run={run}").code == 0
    assert read_json(out / "manifest.json")["endpoint_cleared"] is True


def test_the_refusal_is_said_in_the_words_sai_trace_reviews_compass_input_uses(tmp_path):
    """Both lanes tell the person the same thing about the endpoint (checked where sai-trace-review's compass_input.py is beside this
    skill, or at SAI_COMPASS_INPUT_SOURCE): its ENDPOINT_RULE and this refusal share their sentences, bar what each is of."""
    other = Path(os.environ.get("SAI_COMPASS_INPUT_SOURCE", Path(__file__).resolve().parents[3] / "sai-trace-review" / "engine"
                                 / "sai_trace" / "compass_input.py"))
    if not other.is_file():
        pytest.skip("sai-trace-review's compass_input.py is not beside this skill")
    import ast
    env: dict[str, str] = {}

    def value(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name) and node.id in env:
            return env[node.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, right = value(node.left), value(node.right)
            return None if left is None or right is None else left + right
        return None

    for node in ast.parse(other.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            found = value(node.value)
            if found is not None:
                env[node.targets[0].id] = found
    theirs = " ".join(env["ENDPOINT_RULE"].split())
    mine = " ".join(REFUSALS["endpoint-not-cleared"].split())
    shared = ("The control is the endpoint: run Compass only against a model and an endpoint (compass.yaml's model and api_base) "
              "that your organisation has cleared for these traces UNMASKED, for example a model you host yourselves.",
              "Pass --endpoint-cleared only once the endpoint is cleared; without it nothing is written.")
    for sentence in shared:
        assert sentence in theirs, sentence
        assert sentence.replace("these traces", "these trajectories") in mine, sentence


# dev only

def test_a_job_of_another_split_is_refused_where_the_run_can_tell(loop, run, tmp_path, stub):
    job = job_of(tmp_path, [{"task": "dev-001", "rewards": OK}, {"task": "test-001", "rewards": OK}])
    done = traces(loop, job, tmp_path / "bundle", f"--run={run}")
    assert done.code == 2 and done.key == "bad-input" and "outside the dev split" in done.err and "1 of the test split" in done.err
    assert not (tmp_path / "bundle").exists() and not stub["log"].exists()


def test_a_trial_the_run_does_not_know_is_refused(loop, run, tmp_path, stub):
    job = job_of(tmp_path, [{"task": "stranger-1", "rewards": OK}])
    done = traces(loop, job, tmp_path / "bundle", f"--run={run}")
    assert done.code == 2 and "the run doesn't know" in done.err


@pytest.mark.parametrize("task,what", [("test-001", "of the test split"), ("hold-001", "of the holdout split"),
                                        ("stranger-1", "the run doesn't know")])
@pytest.mark.parametrize("beside_a_dev_task", [False, True])
def test_a_job_whose_tasks_are_not_all_the_runs_dev_tasks_never_reaches_compass(loop, run, tmp_path, stub, task, what,
                                                                                  beside_a_dev_task):
    """Compass's insights reach the experimenter, who sees the dev tasks and nothing else: a trajectory of a test or holdout task in
    a bundle would put a judged task in front of it. The whole job is refused, nothing is staged, and uv never runs."""
    specs = ([{"task": "dev-001", "rewards": OK}] if beside_a_dev_task else []) + [{"task": task, "rewards": OK}]
    out = tmp_path / "bundle"
    done = traces(loop, job_of(tmp_path, specs), out, f"--run={run}")
    assert done.code == 2 and done.key == "bad-input" and "outside the dev split" in done.err and what in done.err
    assert not out.exists() and not stub["log"].exists() and done.out == ""


def test_the_split_is_dev_only(loop, run, tmp_path, stub):
    for split in ("test", "holdout", "val"):
        assert traces(loop, job_of(tmp_path), tmp_path / "bundle", f"--split={split}", f"--run={run}").code == 2
    assert traces(loop, job_of(tmp_path), tmp_path / "bundle", "--split=dev", f"--run={run}").code == 0


def test_a_run_with_the_job_named_by_a_case_id_matches(loop, run, tmp_path, stub):
    job = job_of(tmp_path, [{"task": "x", "dir_prefix": "case-dev-001", "task_path": "tasks/zz", "task_name": "q",
                             "rewards": OK}])
    out = tmp_path / "bundle"
    assert traces(loop, job, out, f"--run={run}").code == 0
    assert read_json(out / "manifest.json")["entries"][0]["task"] == "dev-001"


# which trajectory

def test_a_relay_file_with_more_steps_wins_among_relay_files(tmp_path):
    job = write_job(tmp_path / "job", [{"task": "dev-001", "rewards": OK, "atif": "none",
                                        "relay": {"files": 3, "turns": 2}}])
    chosen = traces_module.choose_trajectory(read_job(job).trials[0])
    assert chosen.source == "relay" and len(chosen.trajectory["steps"]) == 5 and chosen.reason is None


def test_an_unreadable_relay_file_falls_back_to_the_plain_trajectory(tmp_path):
    job = write_job(tmp_path / "job", [{"task": "dev-001", "rewards": OK, "turns": 2, "relay": {"bad": True}}])
    chosen = traces_module.choose_trajectory(read_job(job).trials[0])
    assert chosen.source == "trajectory" and chosen.reason is None


@pytest.mark.parametrize("atif,reason", [("none", "no trajectory"), ("bad", "unreadable"), ("empty", "no steps")])
def test_a_trial_with_nothing_usable_says_why(tmp_path, atif, reason):
    job = write_job(tmp_path / "job", [{"task": "dev-001", "rewards": OK, "atif": atif}])
    chosen = traces_module.choose_trajectory(read_job(job).trials[0])
    assert chosen.trajectory is None and chosen.reason == reason


def test_the_tools_are_lifted_from_the_user_steps_request():
    request = {"messages": [], "tools": [{"name": "search_policy", "parameters": {}}]}
    trajectory = {"agent": {"name": "a"}, "steps": [{"step_id": 1, "source": "user", "message": "q",
                                                      "extra": {"llm_request": request}}]}
    assert traces_module.lift_tools(trajectory)["agent"]["tool_definitions"] == request["tools"]


def test_tools_already_declared_are_kept_and_subagents_are_lifted_too():
    declared = {"agent": {"tool_definitions": [{"name": "mine"}]}, "steps": [
        {"step_id": 1, "source": "user", "message": "q", "extra": {"llm_request": {"tools": [{"name": "theirs"}]}}}]}
    assert traces_module.lift_tools(declared)["agent"]["tool_definitions"] == [{"name": "mine"}]
    child = {"agent": {"name": "child"}, "steps": [{"step_id": 1, "source": "user", "message": "q",
                                                     "extra": {"llm_request": {"tools": [{"name": "sub"}]}}}]}
    parent = {"agent": {"name": "p"}, "steps": [{"step_id": 1, "source": "user", "message": "q"}],
              "subagent_trajectories": [child]}
    assert traces_module.lift_tools(parent)["subagent_trajectories"][0]["agent"]["tool_definitions"] == [{"name": "sub"}]
    assert "tool_definitions" not in parent["agent"]


@pytest.mark.parametrize("steps", [[], [{"step_id": 1, "source": "user", "message": "q"}],
                                   [{"step_id": 1, "source": "user", "message": "q", "extra": {"llm_request": "text"}}],
                                   [{"step_id": 1, "source": "user", "message": "q", "extra": {"llm_request": {"tools": "x"}}}]])
def test_without_tools_in_a_request_nothing_is_lifted(steps):
    assert "tool_definitions" not in traces_module.lift_tools({"agent": {"name": "a"}, "steps": steps})["agent"]


def test_a_line_is_one_line_whatever_the_text_holds():
    text = "two\nlines, a separator   and   and \x85 and a tab\t"
    line = traces_module.staged_line({"steps": [{"message": text}], "agent": {"name": "a"}})
    assert "\n" not in line and " " not in line and " " not in line and "\x85" not in line
    assert line.splitlines() == [line] and json.loads(line)["steps"][0]["message"] == text


def test_the_trial_name_becomes_the_trajectory_id_and_the_old_one_is_kept(tmp_path, loop, run, stub):
    job = write_job(tmp_path / "job", [{"task": "dev-001", "rewards": OK, "relay": {"turns": 2}}])
    out = tmp_path / "bundle"
    traces(loop, job, out, f"--run={run}")
    (line,) = (out / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(line)["id"] == read_job(job).trials[0].folder.name


# when the conversion can't run, or fails

def test_without_uv_it_says_so_and_writes_nothing(loop, run, tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    done = traces(loop, job_of(tmp_path), tmp_path / "bundle", f"--run={run}")
    assert done.code == 2 and done.key == "compass-unavailable" and "uv isn't installed" in done.err
    assert not (tmp_path / "bundle").exists()


def test_without_a_network_uv_says_what_it_could_not_fetch(loop, run, tmp_path, stub):
    set_mode(stub, "uv-fails")
    done = traces(loop, job_of(tmp_path), tmp_path / "bundle", f"--run={run}")
    assert done.code == 2 and done.key == "compass-unavailable" and "network is unreachable" in done.err
    assert "uv or the network" in done.err and not (tmp_path / "bundle").exists()


def test_an_install_that_hangs_is_stopped_and_said_to_be_the_network(loop, run, tmp_path, stub, monkeypatch):
    monkeypatch.setattr(traces_module, "INSTALL_TIMEOUT", 1)
    set_mode(stub, "hang")
    done = traces(loop, job_of(tmp_path), tmp_path / "bundle", f"--run={run}")
    assert done.code == 2 and done.key == "compass-unavailable" and "uv venv timed out after 1 s" in done.err
    assert not (tmp_path / "bundle").exists()


def test_an_install_that_fails_is_unavailable_and_nothing_is_run(loop, run, tmp_path, stub):
    set_mode(stub, "pip-fails")
    done = traces(loop, job_of(tmp_path), tmp_path / "bundle", f"--run={run}")
    assert done.code == 2 and done.key == "compass-unavailable" and "network is unreachable" in done.err
    assert not (tmp_path / "bundle").exists() and not stub["helper"].exists()           # the helper never ran


def test_a_package_that_is_not_the_pinned_one_is_refused_by_uv_and_said(loop, run, tmp_path, stub):
    set_mode(stub, "hash-mismatch")
    done = traces(loop, job_of(tmp_path), tmp_path / "bundle", f"--run={run}")
    assert done.code == 2 and done.key == "compass-unavailable" and "does not match any of the expected hashes" in done.err
    assert not (tmp_path / "bundle").exists() and not stub["helper"].exists() and len(stub_calls(stub)) == 2


def test_the_dev_tasks_must_be_the_ones_the_run_froze(loop, run, world, tmp_path, stub):
    write(world.dev / "dev-001" / "instruction.md", "A task that was changed after the run was made.\n")
    done = traces(loop, job_of(tmp_path), tmp_path / "bundle", f"--run={run}")
    assert done.code == 2 and done.key == "frozen-changed" and "tasks.dev" in done.err
    assert not (tmp_path / "bundle").exists() and not stub["log"].exists()


def test_a_helper_that_crashes_is_not_taken_for_a_missing_network(loop, run, tmp_path, stub):
    set_helper_env(stub, FAKE_CRASH="raise")
    done = traces(loop, job_of(tmp_path), tmp_path / "bundle", f"--run={run}")
    assert done.code == 2 and done.key == "compass-helper-failed" and "RuntimeError" in done.err
    assert "SECRET-TASK-CONTENT" not in done.err + done.out and "uv or the network" not in done.err
    assert not (tmp_path / "bundle").exists()


def test_a_helper_that_is_killed_says_it_stopped_without_finishing(loop, run, tmp_path, stub):
    set_helper_env(stub, FAKE_CRASH="exit")
    done = traces(loop, job_of(tmp_path), tmp_path / "bundle", f"--run={run}")
    assert done.code == 2 and done.key == "compass-helper-failed" and "stopped without finishing" in done.err
    assert "exit 9" in done.err and not (tmp_path / "bundle").exists()


def test_a_trajectory_compass_rejects_is_left_out_and_said(loop, run, tmp_path, stub):
    specs = [{"task": "dev-001", "attempt": 1, "rewards": OK}, {"task": "dev-001", "attempt": 2, "rewards": OK, "atif": "badschema"}]
    out = tmp_path / "bundle"
    done = traces(loop, job_of(tmp_path, specs), out, f"--run={run}")
    assert done.code == 0 and "1 trajectory" in done.out
    manifest = read_json(out / "manifest.json")
    assert manifest["traces"] == 1 and manifest["excluded"][0]["reason"] == "rejected"
    assert manifest["excluded"][0]["detail"] == "ATIFTraceLoadError" and SECRET not in json.dumps(manifest)


def test_where_compass_rejects_every_trajectory_nothing_is_written(loop, run, tmp_path, stub):
    job = job_of(tmp_path, [{"task": "dev-001", "rewards": OK, "atif": "badschema"}])
    done = traces(loop, job, tmp_path / "bundle", f"--run={run}")
    assert done.code == 2 and done.key == "bad-input" and "no trajectory" in done.err and not (tmp_path / "bundle").exists()


def test_a_job_with_no_trajectory_to_give_is_refused_before_uv_runs(loop, run, tmp_path, stub):
    job = job_of(tmp_path, [{"task": "dev-001", "rewards": OK, "atif": "none"}])
    done = traces(loop, job, tmp_path / "bundle", f"--run={run}")
    assert done.code == 2 and done.key == "bad-input" and not stub["log"].exists()


# where it writes

def test_a_folder_that_is_not_empty_is_refused(loop, run, tmp_path, stub):
    write(tmp_path / "bundle" / "a.txt", "x")
    done = traces(loop, job_of(tmp_path), tmp_path / "bundle", f"--run={run}")
    assert done.code == 2 and done.key == "folder-not-empty" and not stub["log"].exists()


def test_a_folder_git_would_track_is_refused(loop, run, tmp_path, stub):
    import subprocess
    subprocess.run(["git", "init", "-q", str(tmp_path / "repo")], check=True)
    done = traces(loop, job_of(tmp_path), tmp_path / "repo" / "bundle", f"--run={run}")
    assert done.code == 2 and done.key == "folder-tracked" and not (tmp_path / "repo" / "bundle").exists()


def test_a_git_that_cannot_answer_refuses_closed(loop, run, tmp_path, stub, monkeypatch):
    from tests.test_git_closed import repo, stub_git
    stub_git(tmp_path, monkeypatch, "exit 128")
    done = traces(loop, job_of(tmp_path), repo(tmp_path) / "bundle", f"--run={run}")
    assert done.code == 2 and done.key == "git-unknown"


def test_an_empty_existing_folder_is_used(loop, run, tmp_path, stub):
    (tmp_path / "bundle").mkdir()
    assert traces(loop, job_of(tmp_path), tmp_path / "bundle", f"--run={run}").code == 0
    assert (tmp_path / "bundle" / "traces.jsonl").is_file()


def test_a_folder_that_is_not_a_harbor_job_is_refused(loop, run, tmp_path, stub):
    done = traces(loop, tmp_path / "nowhere", tmp_path / "bundle", f"--run={run}")
    assert done.code == 2 and done.key == "bad-input" and "Harbor job" in done.err


def test_a_run_that_is_not_one_is_refused(loop, tmp_path, stub):
    done = traces(loop, job_of(tmp_path), tmp_path / "bundle", f"--run={tmp_path}")
    assert done.code == 2 and done.key == "not-a-run"


# compass is the helper's, never the engine's

def test_the_engine_never_imports_compass(loop, run, tmp_path, stub):
    assert traces(loop, job_of(tmp_path), tmp_path / "bundle", f"--run={run}").code == 0
    assert not [name for name in sys.modules if name.split(".")[0] in ("trace_ingest", "compass")]
    engine = Path(traces_module.__file__).parent
    offenders = []
    for path in engine.rglob("*.py"):
        if path.parent.name == "helpers":
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.lstrip().startswith(("import trace_ingest", "from trace_ingest", "import compass", "from compass")):
                offenders.append(f"{path.name}:{number}")
    assert not offenders, offenders


def test_nothing_of_a_trajectorys_text_is_printed(loop, run, tmp_path, stub):
    done = traces(loop, job_of(tmp_path), tmp_path / "bundle", f"--run={run}")
    assert SECRET not in done.out + done.err


# the corners

def test_a_subagent_that_is_not_an_object_is_left_alone():
    parent = {"agent": {"name": "p"}, "steps": [], "subagent_trajectories": ["not an object", 3]}
    assert traces_module.lift_tools(parent) == parent


def test_a_lone_surrogate_is_written_escaped():
    line = traces_module.staged_line({"steps": [{"message": "a\ud800b and \u00e9"}]})
    assert line.isascii() and "\n" not in line and json.loads(line)["steps"][0]["message"] == "a\ud800b and \u00e9"


@pytest.mark.parametrize("atif,reason", [("nan", "unreadable"), ("list", "unreadable")])
def test_a_trajectory_that_cannot_be_staged_is_left_out(loop, run, tmp_path, stub, atif, reason):
    specs = [{"task": "dev-001", "attempt": 1, "rewards": OK}, {"task": "dev-001", "attempt": 2, "rewards": OK, "atif": atif}]
    out = tmp_path / "bundle"
    done = traces(loop, job_of(tmp_path, specs), out, f"--run={run}")
    assert done.code == 0, done.err
    assert [item["reason"] for item in read_json(out / "manifest.json")["excluded"]] == [reason]


def test_a_uv_that_cannot_be_run_is_said(loop, run, tmp_path, monkeypatch):
    folder = tmp_path / "bad-uv"
    folder.mkdir()
    (folder / "uv").write_text("#!/nonexistent/interpreter\n", encoding="utf-8")
    (folder / "uv").chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    done = traces(loop, job_of(tmp_path), tmp_path / "bundle", f"--run={run}")
    assert done.code == 2 and done.key == "compass-unavailable" and "uv can't be run" in done.err


def test_a_helper_that_hangs_once_it_has_started_is_a_helper_failure(loop, run, tmp_path, stub, monkeypatch):
    monkeypatch.setattr(traces_module, "HELPER_TIMEOUT", 2)
    set_helper_env(stub, FAKE_CRASH="sleep")
    done = traces(loop, job_of(tmp_path), tmp_path / "bundle", f"--run={run}")
    assert done.code == 2 and done.key == "compass-helper-failed" and "timed out after 2 s" in done.err
    assert not (tmp_path / "bundle").exists()


def test_an_ethos_the_run_froze_that_is_gone_is_a_frozen_change(loop, run, tmp_path, stub, world):
    world.ethos.unlink()
    done = traces(loop, job_of(tmp_path), tmp_path / "bundle", f"--run={run}")
    assert done.code == 2 and done.key == "frozen-changed" and "ethos" in done.err


@pytest.mark.parametrize("content,problem", [(b"\xff\xfe\x00", "isn't UTF-8"), (b"  \n", "is empty")])
def test_an_ethos_compass_would_refuse_is_refused(loop, run, tmp_path, stub, content, problem):
    ethos = tmp_path / "E.md"
    ethos.write_bytes(content)
    done = traces(loop, job_of(tmp_path), tmp_path / "bundle", f"--ethos={ethos}", f"--run={run}")
    assert done.code == 2 and done.key == "bad-input" and problem in done.err and not (tmp_path / "bundle").exists()


def test_a_failure_while_writing_leaves_no_folder_behind(loop, run, tmp_path, stub, monkeypatch):
    real = traces_module.atomic_write

    def failing(path, text):
        if Path(path).name == "manifest.json":
            raise OSError("disk full")
        real(path, text)
    monkeypatch.setattr(traces_module, "atomic_write", failing)
    done = traces(loop, job_of(tmp_path), tmp_path / "bundle", f"--run={run}")
    assert done.code == 2 and "disk full" in done.err and not (tmp_path / "bundle").exists()


def test_a_reward_that_is_not_a_finite_number_leaves_the_manifest_strict_json(loop, run, tmp_path, stub):
    specs = [{"task": "dev-001", "attempt": 1, "rewards": {"reward": float("nan"), "cites_policy": 1}},
             {"task": "dev-001", "attempt": 2, "rewards": {"reward": float("inf")}},
             {"task": "dev-001", "attempt": 3, "rewards": OK}]
    out = tmp_path / "bundle"
    done = traces(loop, job_of(tmp_path, specs), out, f"--run={run}")
    assert done.code == 0, done.err

    def refuse(constant):
        raise ValueError(f"{constant} is not JSON")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"), parse_constant=refuse)
    assert [item["reward"] for item in manifest["entries"]] == [None, None, 1.0]
