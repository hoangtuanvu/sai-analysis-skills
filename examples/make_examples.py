"""Writes examples/traces/: synthetic Langfuse trace exports of two made-up agents, built in code by the engine's own
test helpers. Nothing here comes from a real trace; the people in them (jane.doe@example.com, "Jane Roe") are
placeholders that exercise the engine's privacy checks. Run from the repo root:

    uv run --project skills/sai-trace-review/engine python examples/make_examples.py

- cafe-guide.json: a café-guide assistant whose harness raises most of the digest's flags (escaped tool results, a cut
  tool result, a repeated prompt line, a long tool list, a public link, an error kept in the history);
- cafe-guide-clean.json: the same assistant on a turn that raises none;
- memo-agent.json: two turns of a drafting agent (MCP servers, skills, a shell and a sandbox), one export holding both
  traces, labelled memo-agent#1 and memo-agent#2.

It also writes examples/legal-agent/, the sai-eval-set example: a made-up legal assistant's traces (one session, more
turns, and a file-reading harness one trace a file), a question set as CSV and XLSX, the team's status table and corpus
map, the plan and cases an agent would write, fill_sheets.py to play the experts, and walkthrough.md, every command
from init to export (its README says what each file is).
"""
import json
import subprocess
import sys
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1] / "skills" / "sai-trace-review" / "engine"
sys.path.insert(0, str(ENGINE))

from tests.traces import agent_session_trace, agent_trace, build_trace, clean_rows, flagged_rows  # noqa: E402

OUT = Path(__file__).resolve().parent / "traces"


def own_ids(trace: dict, prefix: str) -> dict:
    """The trace with its observation ids made its own, as in a real export: the test helpers reuse ids across traces."""
    for observation in trace["observations"]:
        observation["id"] = f"{prefix}-{observation['id']}"
        if observation.get("parentObservationId"):
            observation["parentObservationId"] = f"{prefix}-{observation['parentObservationId']}"
    return trace


EXPORTS = {
    "cafe-guide": own_ids(build_trace(flagged_rows()), "cg"),
    "cafe-guide-clean": own_ids(build_trace(clean_rows(), trace_id="trace-clean-001", totalCost=0.002,
                                            service="cafe-agent", output={"output": "Three cafés nearby."}), "cc"),
    "memo-agent": [own_ids(agent_trace(), "m1"), own_ids(agent_session_trace(), "m2")],
}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name, export in EXPORTS.items():
        path = OUT / f"{name}.json"
        path.write_text(json.dumps(export, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(path)
    # legal-agent/: the sai-eval-set example, made by that engine's own test helpers in an interpreter of its own (both
    # engines name their test package `tests`).
    engine = Path(__file__).resolve().parents[1] / "skills" / "sai-eval-set" / "engine"
    legal = Path(__file__).resolve().parent / "legal-agent"
    subprocess.run(["uv", "run", "--frozen", "--project", str(engine), "python", "-m", "tests.examples", str(legal)],
                   cwd=engine, check=True)
    print(legal)


if __name__ == "__main__":
    main()
