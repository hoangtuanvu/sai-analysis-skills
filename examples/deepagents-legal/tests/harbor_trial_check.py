"""Run one whole local Harbor trial of the example: its task image, its agent folder, its MCP world and a verifier.

Not a pytest test (it needs Harbor and Docker, and builds the image): a check for whoever wires the live run. With
Harbor installed (0.27.0 was used):

    uv run python tests/harbor_trial_check.py /path/to/harbor

It writes a task into a temp folder (this example's environment/, mcp.toml's server, a verifier that reads the artifact
contract), starts a scripted OpenAI-compatible endpoint on the host (no real model, no real key), and runs
`harbor run -a langgraph --ak project_path=agent --ak skip_install=true --base-url http://host.docker.internal:<port>/v1`.
Harbor builds the image, uploads the agent folder, starts the world on stdio, runs the graph and a separate verifier.
Exits 0 when the trial's reward is 1 and both artifacts came back.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parent
sys.path.insert(0, str(HERE))

from fake_openai import FakeOpenAI, tool_call  # noqa: E402

ANSWER = "Theo khoản 1 Điều 7 Luật 31/2099/QH99, không quá 15 ngày làm việc."
# What the verifier reads: the artifact contract, the only part of the agent's container a separate verifier sees.
TEST_SH = """#!/bin/sh
set -u
mkdir -p /logs/verifier
answer=0; calls=0
if [ -s /logs/artifacts/final-answer.txt ] && grep -q "15" /logs/artifacts/final-answer.txt; then answer=1; fi
if [ -s /logs/artifacts/tool-calls.jsonl ] && grep -q get_provision /logs/artifacts/tool-calls.jsonl; then calls=1; fi
reward=0; if [ "$answer" = 1 ] && [ "$calls" = 1 ]; then reward=1; fi
printf '{"reward": %s, "answer_present": %s, "tool_called": %s}\\n' "$reward" "$answer" "$calls" > /logs/verifier/reward.json
"""
# The environment a trial's process gets: what Harbor and Docker need, and nothing of the caller's secrets.
KEEP = ("PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR", "DOCKER_HOST", "DOCKER_CONFIG", "DOCKER_CONTEXT", "XDG_RUNTIME_DIR")


def write_task(folder: Path) -> None:
    shutil.copytree(EXAMPLE / "environment", folder / "environment", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".venv"))
    [server] = tomllib.loads((EXAMPLE / "mcp.toml").read_text())["environment"]["mcp_servers"]
    (folder / "instruction.md").write_text("Thời hạn cấp đổi sổ đỏ là bao lâu?\n", encoding="utf-8")
    (folder / "tests").mkdir()
    (folder / "tests" / "test.sh").write_text(TEST_SH, encoding="utf-8")
    (folder / "tests" / "test.sh").chmod(0o755)
    (folder / "task.toml").write_text(
        f"""schema_version = "1.4"

[task]
name = "check/legal-trial"
description = "One legal question, answered by the example's agent through its MCP world."

[agent]
timeout_sec = 300.0
network_mode = "public"

[verifier]
timeout_sec = 60.0
environment_mode = "separate"
network_mode = "no-network"

[environment]
network_mode = "public"
build_timeout_sec = 1200.0
cpus = 2
memory_mb = 2048

[[environment.mcp_servers]]
name = "{server['name']}"
transport = "{server['transport']}"
command = "{server['command']}"
args = {json.dumps(server['args'])}
""",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("harbor", type=Path, help="the harbor executable")
    parser.add_argument("--agent", type=Path, default=EXAMPLE / "agent", help="the agent folder (default: agent/)")
    args = parser.parse_args()

    work = Path(tempfile.mkdtemp(prefix="harbor-trial-"))
    task = work / "task"
    task.mkdir()
    write_task(task)
    script = [
        {"content": None, "tool_calls": [tool_call("search_law", {"query": "thời hạn cấp đổi sổ đỏ", "k": 3}, "call_1")]},
        {"content": None, "tool_calls": [tool_call("get_provision", {"provision_id": "31/2099/QH99#d7.k1"}, "call_2")]},
        {"content": ANSWER},
    ]
    with FakeOpenAI(*script, host="0.0.0.0") as endpoint:  # noqa: S104 - the container reaches the host through Docker
        port = endpoint.server.server_address[1]
        env = {k: os.environ[k] for k in KEEP if k in os.environ}
        env.update({"HARBOR_TELEMETRY": "0", "OPENAI_API_KEY": "sk-test-not-a-real-key"})
        command = [
            str(args.harbor), "run", "-p", str(task), "-a", "langgraph",
            "--ak", f"project_path={args.agent}", "--ak", "skip_install=true",
            "-m", "openai/fake-model", "--base-url", f"http://host.docker.internal:{port}/v1",
            "-o", str(work / "jobs"), "--job-name", "trial", "-y",
        ]  # fmt: skip
        done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=1800)

    problems = []
    if done.returncode != 0:
        problems.append(f"harbor exited {done.returncode}: {(done.stdout + done.stderr)[-800:]}")
    results = [json.loads(p.read_text()) for p in (work / "jobs" / "trial").glob("*__*/result.json")]
    rewards = [(r.get("verifier_result") or {}).get("rewards") for r in results]
    if len(results) != 1 or not rewards[0] or rewards[0].get("reward") != 1:
        problems.append(f"the trial's rewards are {rewards}, exception {[r.get('exception_info') for r in results]}")
    artifacts = {p.name for p in (work / "jobs" / "trial").rglob("artifacts/logs/artifacts/*")}
    if not {"final-answer.txt", "tool-calls.jsonl"} <= artifacts:
        problems.append(f"the artifacts that came back: {sorted(artifacts)}")
    if len(endpoint.requests) != len(script):
        problems.append(f"{len(endpoint.requests)} model requests, expected {len(script)}")
    if problems:
        print("FAILED (files in " + str(work) + "):\n- " + "\n- ".join(problems))
        return 1
    print(f"ok: a whole Harbor trial ran {args.agent} in the example's image: reward 1, both artifacts; files in {work}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
