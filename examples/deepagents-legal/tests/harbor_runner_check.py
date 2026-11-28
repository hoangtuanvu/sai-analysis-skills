"""Run Harbor's own langgraph runner on the shipped agent/ folder against a scripted endpoint, and check what it leaves.

Not a pytest test (Harbor is not a dependency of this example): a check for whoever integrates the live run. It needs
Harbor's `harbor/agents/installed/langgraph_runner.py`, from a Harbor checkout or install:

    uv run python tests/harbor_runner_check.py /path/to/harbor/agents/installed/langgraph_runner.py

The runner loads agent/graph.py through langgraph.json, builds the graph from the config Harbor would pass, invokes it
with the instruction, and writes result.json, langgraph.txt and summary.json. The model is a script on localhost, so no
key and no real model are needed. Exits 0 when the runner succeeded and the harness left the artifact contract.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parent
sys.path.insert(0, str(HERE))

from fake_openai import FakeOpenAI, tool_call  # noqa: E402

ANSWER = "Theo khoản 1 Điều 7 Luật 31/2099/QH99, không quá 15 ngày làm việc."


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runner", type=Path, help="Harbor's langgraph_runner.py")
    parser.add_argument("--agent", type=Path, default=EXAMPLE / "agent", help="the agent folder (default: agent/)")
    args = parser.parse_args()

    work = Path(tempfile.mkdtemp(prefix="harbor-runner-"))
    # Harbor uploads the runner alone to /installed-agent/: next to Harbor's own langgraph.py it would shadow the package.
    runner = work / "installed-agent" / "langgraph_runner.py"
    runner.parent.mkdir()
    runner.write_text(args.runner.read_text(encoding="utf-8"), encoding="utf-8")
    (work / "instruction.txt").write_text("Thời hạn cấp đổi sổ đỏ là bao lâu?\n", encoding="utf-8")
    artifacts = work / "artifacts"

    script = [
        {"content": None, "tool_calls": [tool_call("search_law", {"query": "thời hạn cấp đổi sổ đỏ", "k": 3}, "call_1")]},
        {"content": None, "tool_calls": [tool_call("get_provision", {"provision_id": "31/2099/QH99#d7.k1"}, "call_2")]},
        {"content": ANSWER},
    ]
    with FakeOpenAI(*script) as endpoint:
        world = {
            "name": "legal-world",
            "transport": "stdio",
            "url": None,
            "command": sys.executable,
            "args": ["-m", "legal_world", "--corpus", str(EXAMPLE / "environment" / "world" / "corpus")],
        }
        command = [
            sys.executable, str(runner),
            "--project-dir", str(args.agent),
            "--graph", "agent", "--graph-path", "./graph.py:make_graph",
            "--instruction-file", str(work / "instruction.txt"),
            "--result-path", str(work / "result.json"),
            "--output-path", str(work / "langgraph.txt"),
            "--summary-path", str(work / "summary.json"),
            "--model", "openai:fake-model",
            "--model-kwargs-json", json.dumps({"base_url": endpoint.base_url}),
            "--configurable-json", json.dumps({"mcp_servers": [world]}),
        ]  # fmt: skip
        # What a process needs, and none of the caller's secrets: the whole environment would carry any key in it.
        env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR") if k in os.environ}
        env.update({"OPENAI_API_KEY": "sk-test-not-a-real-key", "SAI_ARTIFACTS_DIR": str(artifacts)})
        done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=300)

    problems = []
    if done.returncode != 0:
        problems.append(f"the runner exited {done.returncode}: {done.stderr[-800:]}")
    if len(endpoint.requests) != len(script):
        problems.append(f"{len(endpoint.requests)} model requests, expected {len(script)}")
    answer = work / "langgraph.txt"
    if not answer.exists() or answer.read_text(encoding="utf-8") != ANSWER:
        problems.append("langgraph.txt is not the final answer")
    final = artifacts / "final-answer.txt"
    if not final.exists() or final.read_text(encoding="utf-8") != ANSWER:
        problems.append("final-answer.txt is missing or is not the final answer")
    calls_file = artifacts / "tool-calls.jsonl"
    calls = [json.loads(line) for line in calls_file.read_text(encoding="utf-8").splitlines()] if calls_file.exists() else []
    if [c.get("name") for c in calls] != ["search_law", "get_provision"]:
        problems.append(f"tool-calls.jsonl holds {[c.get('name') for c in calls]}")
    if problems:
        print("FAILED:\n- " + "\n- ".join(problems))
        return 1
    print(f"ok: Harbor's runner ran {args.agent}: {len(calls)} tool calls, final answer written; files in {work}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
