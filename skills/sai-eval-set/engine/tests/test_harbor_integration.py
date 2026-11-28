"""The real Harbor on the legal-agent example: the walkthrough's gated release, its test split exported as Harbor tasks,
linted by `harbor lint`, then run with the oracle agent (every task must reward 1) and the nop agent (every task must
reward 0), each task in its own containers, the verifier in its own image apart from the agent.

It runs only where Harbor 0.27 and Docker are both there: SAI_HARBOR_BIN names the harbor executable (else the one on the
PATH), and SAI_HARBOR=off skips it. It needs python:3.12-slim, which Docker pulls once. Telemetry is switched off for the
runs (Harbor's PostHog is on by default). Nothing here is a customer's: the laws are made up (…/2099).
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.test_example_flow import ENV, walkthrough
from tests.traces import cli

IMAGE = "python:3.12-slim"
HARBOR = os.environ.get("SAI_HARBOR_BIN") or shutil.which("harbor")


def docker_is_up():
    if shutil.which("docker") is None:
        return False
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=30, check=False).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


pytestmark = pytest.mark.skipif(
    os.environ.get("SAI_HARBOR") == "off" or not HARBOR or not Path(HARBOR).exists() or not docker_is_up(),
    reason="needs Harbor (SAI_HARBOR_BIN, or harbor on the PATH) and a running Docker; SAI_HARBOR=off skips it")


def harbor(*args, timeout=1500):
    run = subprocess.run([HARBOR, *map(str, args)], capture_output=True, text=True, timeout=timeout, check=False,
                         env={**os.environ, "HARBOR_TELEMETRY": "0"})
    return run


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    """The example's set, gated by the walkthrough, and its test split exported as Harbor tasks."""
    root = tmp_path_factory.mktemp("harbor-flow")
    flow = walkthrough(root)
    ws = flow["ws"]
    run = cli("export", ws, "--format", "harbor", "--image", IMAGE, env=ENV, cwd=root)
    assert run.returncode == 0, run.stderr
    folder = ws / "release" / "v1" / "harbor" / "default"
    return {"root": root, "tasks": folder / "tasks", "suite": json.loads((folder / "suite.json").read_text(encoding="utf-8")),
            "out": run.stdout}


def trials(jobs, name):
    """Each trial's reward dict, by case id, and the trials that raised."""
    rewards, errors = {}, []
    for path in sorted((jobs / name).glob("*/result.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        case_id = result["task_name"].split("/")[-1]
        if result.get("exception_info"):
            errors.append((case_id, result["exception_info"]))
        rewards[case_id] = (result.get("verifier_result") or {}).get("rewards")
    return rewards, errors


def test_the_exported_tasks_pass_harbors_own_lint(suite):
    tasks = sorted(path for path in suite["tasks"].iterdir() if path.is_dir())
    assert len(tasks) == len(suite["suite"]["cases"]) >= 10
    run = harbor("lint", "--json", *tasks)
    assert run.returncode == 0 and json.loads(run.stdout or "[]") == [], run.stdout + run.stderr


def test_the_oracle_rewards_one_on_every_task_and_nop_rewards_zero(suite, tmp_path):
    cases = [case["case_id"] for case in suite["suite"]["cases"]]
    jobs = tmp_path / "jobs"
    for agent in ("oracle", "nop"):
        run = harbor("run", "-p", suite["tasks"], "-a", agent, "-n", "4", "-o", jobs, "--job-name", agent, "-y")
        assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    oracle, oracle_errors = trials(jobs, "oracle")
    nop, nop_errors = trials(jobs, "nop")
    assert not oracle_errors and not nop_errors, (oracle_errors, nop_errors)
    assert sorted(oracle) == sorted(nop) == sorted(cases)
    gating = {case["case_id"]: case["gating"] for case in suite["suite"]["cases"]}
    diagnostic = {case["case_id"]: case["diagnostic"] for case in suite["suite"]["cases"]}
    for case_id in cases:
        assert oracle[case_id]["reward"] == 1, (case_id, oracle[case_id])
        assert all(oracle[case_id][key] == 1 for key in gating[case_id]), (case_id, oracle[case_id])
        assert all(oracle[case_id][key] == 1 for key in diagnostic[case_id]), (case_id, oracle[case_id])   # it reads what it cites
        assert oracle[case_id]["behavior_judged"] == 0
        assert nop[case_id]["reward"] == 0 and nop[case_id]["answer_present"] == 0, (case_id, nop[case_id])
        assert not set(diagnostic[case_id]) & set(nop[case_id])                                              # no log, no diagnostic
    assert any(diagnostic.values()), "the example has evidence tools and required references"
    report = json.loads(next((jobs / "oracle").glob("*/verifier/report.json")).read_text(encoding="utf-8"))
    assert report["schema"] == "sai-evalset/harbor-report/1" and report["rewards"]["reward"] == 1
    print(f"harbor: {len(cases)} tasks, oracle 1 on {sum(oracle[c]['reward'] == 1 for c in cases)}, "
          f"nop 0 on {sum(nop[c]['reward'] == 0 for c in cases)}")
