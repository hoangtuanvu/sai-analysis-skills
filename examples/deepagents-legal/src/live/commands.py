"""The argv and the environment of every process the runner starts. Nothing here starts one.

The key travels one way. It is in the environment of the Harbor process under a private name, LIVE_MODEL_API_KEY, and Harbor is told
to read it by that name (`--api-key-name`): it puts the value into the agent's container as OPENAI_API_KEY, where the model client
reads it, and nowhere else. The name is private on purpose. Harbor's langgraph agent forwards NVIDIA_API_KEY, ANTHROPIC_API_KEY,
LANGSMITH_API_KEY and a dozen more by name from its own environment into the container, so a key held under one of those names would be
in the container twice.

The key is in no argument of any process the runner starts, nor of Harbor's own command line, and in none of the files Harbor writes.
It is not hidden from the host's process list: Harbor starts each command in the container as `docker compose exec -e
OPENAI_API_KEY=<key> ...` (environments/docker/docker.py, Harbor 0.27.0), so while a trial runs anyone who can read this machine's
process list can read the key. That is Harbor's, and nothing here can keep it out of `ps`: run on a machine only you use, and rotate
the key after a run on a shared one.

Harbor gets a short environment of its own. A candidate's middleware.py runs in the agent's container with the key in reach, so the
caller's other keys must not be in Harbor's environment to be forwarded there. The two engines get the caller's environment, since they
start nothing that reads a model key and need whatever uv needs of a proxy or an index.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from .secret import Secret

TODAY = "2099-06-01"  # the walkthrough's date: the made-up laws are numbered 2099, and the engine's own today would put them in the future
HARBOR_KEY_NAME = "LIVE_MODEL_API_KEY"  # what Harbor is told to read the key from: a name its langgraph agent does not forward
# What Harbor and Docker need of the caller's environment (Docker Desktop finds its socket through HOME and the docker context).
HARBOR_ENV_KEEP = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "TERM", "DOCKER_HOST", "DOCKER_CONFIG",
                   "DOCKER_CONTEXT", "XDG_RUNTIME_DIR")


def _uv_run(uv: str, engine: Path) -> list[str]:
    return [uv, "run", "--frozen", "--project", str(engine)]


def evalset(uv: str, engine: Path, *args: str) -> list[str]:
    return [*_uv_run(uv, engine), "sai-evalset", *args]


def loop(uv: str, engine: Path, *args: str) -> list[str]:
    return [*_uv_run(uv, engine), "sai-loop", *args]


def evalset_python(uv: str, engine: Path, script: str, *args: str) -> list[str]:
    """A script run in the eval-set engine's environment (examples/legal-agent/fill_sheets.py needs its openpyxl)."""
    return [*_uv_run(uv, engine), "python", script, *args]


def engine_env(base: Mapping[str, str], *, today: bool = False) -> dict[str, str]:
    """The caller's environment for an engine: not the active virtualenv (uv warns when it is another project's), Harbor's telemetry
    off, no bytecode written (the export copies the task environment's folder as it finds it), and, for the eval-set engine, the
    walkthrough's date."""
    env = {name: value for name, value in base.items() if name != "VIRTUAL_ENV"}
    env["HARBOR_TELEMETRY"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if today:
        env["SAI_TODAY"] = TODAY
    return env


def harbor_env(base: Mapping[str, str], key: Secret | None, *, pythonpath: Path | None = None) -> dict[str, str]:
    """Harbor's environment: what it and Docker need of the caller's, telemetry off (Harbor's is on by default), the key under its
    a private name where a model is called (the one place the key leaves its Secret), and, for an agent Harbor imports as module:Class, the
    folder that module is in. The caller's own PYTHONPATH is never passed."""
    env = {name: base[name] for name in HARBOR_ENV_KEEP if name in base}
    env["HARBOR_TELEMETRY"] = "0"
    if key is not None:
        env[HARBOR_KEY_NAME] = key.reveal()
    if pythonpath is not None:
        env["PYTHONPATH"] = str(pythonpath)
    return env


def harbor_agent(harbor: str, *, tasks: Path, agent: Path, model: str, base_url: str, attempts: int, concurrency: int, jobs: Path,
                 job_name: str) -> list[str]:
    """Harbor's langgraph agent on a split's tasks: the agent folder is the project (the image already holds the runtime, so Harbor
    installs nothing), the model is an OpenAI-compatible one, and the key is read from the variable named."""
    return [
        harbor, "run", "-p", str(tasks), "-a", "langgraph",
        "--ak", f"project_path={agent}", "--ak", "skip_install=true",
        "-m", f"openai/{model}", "--base-url", base_url, "--api-key-name", HARBOR_KEY_NAME,
        "-k", str(attempts), "-n", str(concurrency), "-o", str(jobs), "--job-name", job_name, "-y",
    ]  # fmt: skip


def harbor_resume(harbor: str, job: Path) -> list[str]:
    """Continue a stopped job: Harbor runs the trials it has not finished and keeps the ones it has. The key is read, by the name the
    job's config.json holds, from the environment, as when the job began."""
    return [harbor, "job", "resume", "-p", str(job)]


def harbor_control(harbor: str, *, tasks: Path, arm: str, concurrency: int, jobs: Path, job_name: str) -> list[str]:
    """Harbor's oracle (solves every task from its reference) or nop (does nothing): one attempt, and no model."""
    return [harbor, "run", "-p", str(tasks), "-a", arm, "-k", "1", "-n", str(concurrency), "-o", str(jobs), "--job-name", job_name, "-y"]


def export_args(split: str, *, eval_set: Path, environment: Path, mcp: Path, host: str, name: str) -> list[str]:
    """`sai-evalset export` of one split as Harbor tasks: this example's world and MCP server, and an agent container that reaches
    the model endpoint's host and nothing else. Only the holdout's export says it may leave its custody."""
    return [
        "export", str(eval_set), "--format", "harbor", "--split", split, *(["--holdout"] if split == "holdout" else []),
        "--environment", str(environment), "--mcp", str(mcp), "--agent-network", "allowlist", "--allowed-host", host, "--name", name,
    ]  # fmt: skip


# The share of the judged test tasks a control that uses no model may pass before `sai-loop controls` calls the suite gameable, sealed
# with the other rules by `init` (the engine's default is 0.10). For THIS example it is 0.15, for a reason that is known before any
# measurement: two questions name their article, so Echo, which repeats the question, passes 2 of the 18 test tasks, and a spray of
# ten citations satisfies the evidence checks of two cases, so CiteAll passes 2 of 18. Each is 11 %, over 10 % and under 15 %; a
# third weak case (3 of 18, 17 %) would still make the suite gameable. It is a rule fixed before any measurement, sealed where nothing
# moves it afterwards, and not a waiver: no failed run is excused by it. Hardening those two cases is the experts' follow-up (a new
# run, since the tasks of a run never change); on an eval set of your own, leave the engine's default.
CONTROLS_FLOOR = 0.15


def init_args(loop: Path, *, suites: Mapping[str, Path], tasks: Mapping[str, Path], agent: Path, ethos: Path) -> list[str]:
    """`sai-loop init`: freezes each split's suite and tasks, the baseline agent and the ethos, and seals this example's controls floor."""
    return [
        "init", str(loop), *(arg for path in suites.values() for arg in ("--suite", str(path))),
        *(arg for split, path in tasks.items() for arg in ("--tasks", f"{split}={path}")),
        "--agent", str(agent), "--ethos", str(ethos),
        "--controls-floor", f"{CONTROLS_FLOOR:g}",
    ]  # fmt: skip
