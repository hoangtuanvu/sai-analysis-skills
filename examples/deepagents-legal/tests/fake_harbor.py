"""A stand-in for Harbor and Docker, for the tests that run the runner's controls and compare path on the two REAL engines.

`FakeHarbor` is a process runner (live.proc.Runner). Everything the runner starts for real, `sai-evalset` and `sai-loop` through uv,
is started for real. `harbor run` writes the job folder a real one writes, in the layout of Harbor 0.27.0 (the sai-loop engine's own
synthetic writer, skills/sai-harness-loop/engine/tests/harbor_jobs.py, which was read from real jobs), and `docker info` answers
"Docker Desktop". A policy says which tasks each agent passes, so that a test shapes the controls (the oracle passes every task, Echo
two of them...). The Docker end-to-end test (test_live_e2e.py) runs the same steps through real Harbor; this stand-in is what lets the
keep rule's gate on the controls be checked in seconds, with a real `sai-loop controls` and a real `sai-loop compare`.

Harbor imports `sai_controls` from PYTHONPATH into its own process, so an agent named module:Class is refused here, as Harbor would
refuse it, unless PYTHONPATH holds a folder with that module in it: a runner that forgot the verified copy fails the step.
"""

from __future__ import annotations

import argparse
import importlib.util
import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from live.proc import Result, run_process
from live.rules import LEFT_OUT

HARBOR = "/fake/bin/harbor"
REPO = Path(__file__).resolve().parents[3]
JOB_WRITER = REPO / "skills" / "sai-harness-loop" / "engine" / "tests" / "harbor_jobs.py"

Passes = Callable[[Sequence[str]], set[str]]  # the tasks of a split (sorted names) an agent passes

# What each agent scores on a split's tasks, shaped as the real example's: the oracle solves all, nop and Abstain none, and the two
# agents that are fooled by two weak cases (Echo: a question that names its article; CiteAll: a spray of citations) pass two tasks
# each, 11 % of 18. The agent under study passes a third of them, as a model might.
POLICY: dict[str, Passes] = {
    "oracle": lambda tasks: set(tasks),
    "nop": lambda tasks: set(),
    "sai_controls:Abstain": lambda tasks: set(),
    "sai_controls:Echo": lambda tasks: set(tasks[:2]),
    "sai_controls:CiteAll": lambda tasks: set(tasks[2:4]),
    "langgraph": lambda tasks: {task for index, task in enumerate(tasks) if index % 3 == 0},
}


def _job_writer():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("sai_loop_harbor_jobs", JOB_WRITER)
    assert spec is not None and spec.loader is not None, f"{JOB_WRITER} is the sai-loop engine's test writer of synthetic jobs"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _parse(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("command")
    parser.add_argument("-p", dest="tasks", required=True)
    parser.add_argument("-a", dest="agent", required=True)
    parser.add_argument("-k", dest="attempts", type=int, required=True)
    parser.add_argument("-o", dest="jobs", required=True)
    parser.add_argument("--job-name", required=True)
    parser.add_argument("-n", dest="concurrency")
    parser.add_argument("-m", dest="model")
    parser.add_argument("--base-url")
    parser.add_argument("--api-key-name")
    parser.add_argument("--ak", action="append", default=[])
    parser.add_argument("-y", action="store_true")
    return parser.parse_args(list(argv))


class FakeHarbor:
    """The runner's process runner, with Harbor and Docker faked and every other process real."""

    def __init__(self, policy: Mapping[str, Passes] | None = None) -> None:
        self.policy = {**POLICY, **(policy or {})}
        self.jobs: list[tuple[str, Path, dict[str, str]]] = []  # (agent, job folder, the environment Harbor was given)

    def __call__(self, argv: Sequence[str], *, env: Mapping[str, str], cwd: Path, capture: bool = False, umask: int = 0o077) -> Result:
        if argv[0] == HARBOR and len(argv) > 1 and argv[1] == "run":
            return self.run(argv[1:], dict(env))
        if list(argv[:2]) == ["docker", "info"]:
            return Result(0, "Docker Desktop\n", "")
        return run_process(argv, env=env, cwd=cwd, capture=capture, umask=umask)

    def run(self, argv: Sequence[str], env: dict[str, str]) -> Result:
        args = _parse(argv)
        if ":" in args.agent:  # module:Class, imported by Harbor from PYTHONPATH
            module = args.agent.split(":", 1)[0]
            on_path = [Path(folder) / f"{module}.py" for folder in env.get("PYTHONPATH", "").split(":") if folder]
            if not any(path.is_file() for path in on_path):
                return Result(1, "", f"ModuleNotFoundError: No module named {module!r} (it is not on PYTHONPATH)\n")
        if args.agent not in self.policy:
            return Result(1, "", f"invalid agent name {args.agent!r}\n")
        tasks = sorted(path.name for path in Path(args.tasks).iterdir() if path.is_dir())
        passes = self.policy[args.agent](tasks)
        trials = [
            {"task": task, "attempt": attempt, "rewards": {"reward": 1.0 if task in passes else 0.0, "answer_present": 1},
             "tokens": (100, 0, 10), "turns": 3, "tool_calls": 2, "duration_s": 5.0}
            for task in tasks for attempt in range(1, args.attempts + 1)
        ]  # fmt: skip
        project = next((Path(kv.split("=", 1)[1]) for kv in args.ak if kv.startswith("project_path=")), None)
        options = {"kwargs": {"project_path": str(project), "skip_install": True}} if project is not None else None
        folder = Path(args.jobs) / args.job_name
        writer = _job_writer()
        writer.write_job(folder, trials, name=args.job_name, agent=args.agent, model=args.model, base_url=args.base_url, options=options)
        if project is not None:  # Harbor's langgraph agent stages a copy of the project in every trial, without what it leaves out
            for trial in sorted(path for path in folder.iterdir() if path.is_dir() and "__" in path.name):
                shutil.copytree(project, trial / "agent" / "langgraph_project",
                                ignore=shutil.ignore_patterns(*LEFT_OUT, ".env.*"), dirs_exist_ok=True)
        self.jobs.append((args.agent, folder, env))
        return Result(0)
