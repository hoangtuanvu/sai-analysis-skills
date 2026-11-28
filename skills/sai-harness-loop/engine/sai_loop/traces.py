"""traces: the scored dev trajectories of a Harbor job made into input for NeMo Compass 0.2.2 (a research preview).

This is the blueprint's step "Compass on the baseline's development trajectories, joined to their scores". For each trial that was
graded it takes the agent's trajectory, preferring the NeMo Relay ATIF the harness wrote under artifacts/relay/atif/ (the one with
the most steps) to agent/trajectory.json, and stages it as Compass's ATIF loader wants it: one trajectory a line, the model's tools
lifted from the user step's extra.llm_request.tools (Relay records them only there), a trajectory with no step left out (Compass
rejects it), the trial's name as its trajectory id. A trial the infrastructure lost (void) is not given to Compass, which would
judge it.

The conversion itself runs apart. Compass goes into a throwaway environment, hash-checked, and a helper that ships in the engine
(helpers/compass_atif.py) is run in it:

    uv venv --python 3.12 <staging>/venv
    uv pip install --require-hashes --no-deps --no-build -r compass_requirements.txt
    <staging>/venv/bin/python -I -P <helper> …

(compass_requirements.txt pins nemo-compass==0.2.2 and everything it needs, with the sha256 of every file the index publishes for
each: a changed index or mirror cannot put other code into the conversion; `uv run --with` does not check a hash.) Each step runs
in a staging folder, with stdin closed, a timeout, and an environment that holds only what uv and a network need (an allowlist,
never the parent's minus a denylist: no AWS_*, GITHUB_TOKEN, HF_TOKEN, *_API_KEY, LANGFUSE_*, COMPASS_*). It loads each trajectory
with Compass's ATIF loader, sets the verifier's rewards as evaluator results and the task as the case, and writes canonical lines
with Compass's own models, so the bundle stays on Compass's schema as that schema changes; the engine never imports Compass.
That uv or the network is unavailable is told apart from a helper that crashed.

    <folder>/traces.jsonl    one canonical trace a line, its id the trial's name
    <folder>/compass.yaml    Compass's config: output_path, max_tokens, trace.filesystem.path, ethos_path when given, user_sentiment
                             off; its header says what reaches the model and where Compass's telemetry goes
    <folder>/manifest.json   what was done (below)
    <folder>/ETHOS.md        the ETHOS file, when one is given (or the run's)

Compass sends the trajectories and the ethos to the model it is configured with and redacts nothing, and these trajectories are
not masked: they hold the dev tasks' text and the agent's answers. So only on --endpoint-cleared (the person's word that the model
and endpoint are cleared for them unmasked, as sai-trace-review's compass-input asks), only dev trajectories (--split takes dev
alone, and --run is required: a trial of another split, or of a task the run doesn't know, refuses the whole job, since Compass's
insights reach the experimenter, who must not see a judged task), only into a new or empty folder git would not track, and a
warning where COMPASS_TELEMETRY_LANGSMITH_API_KEY is set, since Compass would export its model calls, which hold them, to
LangSmith. Exit codes (cli.py): 0 done, 2 refused: a failed conversion writes nothing.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from . import __version__
from .frozen import require_frozen
from .harbor import HarborTrial, read_job, void_reason
from .refusals import Refusal
from .suite import place_trials
from .workspace import Run, atomic_write, git_tracked, now_iso

SCHEMA = "sai-loop/traces/1"
COMPASS_VERSION = "0.2.2"
PYTHON = "3.12"
MAX_TOKENS = 16384
HELPER_TIMEOUT = 900                                     # the conversion
INSTALL_TIMEOUT = 900                                    # each step of the install: the first run downloads Compass and its dependencies
HELPER = Path(__file__).parent / "helpers" / "compass_atif.py"
REQUIREMENTS = Path(__file__).parent / "compass_requirements.txt"
TRACES, CONFIG, MANIFEST, ETHOS = "traces.jsonl", "compass.yaml", "manifest.json", "ETHOS.md"
TELEMETRY_VAR = "COMPASS_TELEMETRY_LANGSMITH_API_KEY"

# What the helper's environment holds: nothing but these (the parent's other variables, secrets above all, never reach it).
ENV_NAMES = ("PATH", "HOME", "LANG", "TMPDIR", "REQUESTS_CA_BUNDLE")
ENV_PREFIXES = ("LC_", "UV_", "XDG_", "SSL_CERT_")
ENV_SUFFIXES = ("_PROXY",)                                    # either case: HTTPS_PROXY, no_proxy
ENV_CONSTANTS = {"LITELLM_LOCAL_MODEL_COST_MAP": "True", "HF_HUB_OFFLINE": "1", "PYTHONNOUSERSITE": "1",
                 "PYTHONDONTWRITEBYTECODE": "1"}

# What the header of compass.yaml says is in the words sai-trace-review's compass-input says it in, where it says the same (a test holds
# the two to each other): the control is the endpoint, Compass redacts nothing, a telemetry variable sends model calls to LangSmith.
MODEL_PLACEHOLDER = "set-an-approved-model"
API_BASE_PLACEHOLDER = "https://set-an-approved-endpoint.invalid/v1"      # `.invalid` never resolves (RFC 6761)
PLACEHOLDERS_FAIL_CLOSED = ("Both lines are placeholders that fail closed: replace each. They are written here because Compass "
                            "otherwise falls back to OPENAI_API_BASE, OPENAI_API_KEY and ANTHROPIC_API_KEY, to a default model, "
                            "and reads a .env file in the working directory or above it: an ambient key could send the data to an "
                            "endpoint your policy has not cleared.")
THE_CONTROL = """\
# THE CONTROL IS THE ENDPOINT. Compass sends the trajectory text in {traces}, and ETHOS.md when it is set, to the inference
# model named by `model` at `api_base` below, and does no redaction of its own. Run it only against a model and an endpoint
# that your organisation's policy has cleared for these trajectories (for example a model you host yourselves), and set
# COMPASS_API_KEY to that endpoint's key. Both lines are placeholders that fail closed: replace each. They are written
# here because Compass otherwise falls back to OPENAI_API_BASE, OPENAI_API_KEY and ANTHROPIC_API_KEY, to a default model,
# and reads a .env file in the working directory or above it: an ambient key could send the data to an endpoint your
# policy has not cleared.
"""
NOT_MASKED = """\
# NOT MASKED: sai-loop did not mask these trajectories. They are the agent's own runs on the dev tasks, with the verifier's
# rewards attached, so they hold the tasks' text and the agent's answers, and whatever else the agent saw or said.
"""
TELEMETRY_PARAGRAPH = """\
# TELEMETRY AND SENTIMENT: Compass can also export what it does, model calls included, to LangSmith when
# COMPASS_TELEMETRY_LANGSMITH_API_KEY is set: leave it unset unless your policy allows that destination for this data
# too. The user_sentiment signal is off below: turned on, it sends the users' messages to an embedding endpoint.
"""
CODE_PARAGRAPH = """\
# CODE: `code_base` is not set, and traces has no option for it. If you set it yourself, Compass reads the files of
# that folder unmasked (it skips only .env, .pem and .key files, and ignores .gitignore) and may send parts of them to the
# model: point it only at a folder that holds no data.
"""
HEADER = f"""\
# Written by sai-loop traces (sai-loop {{engine}}) for NeMo Compass {COMPASS_VERSION}, a research preview.
# Run it from this folder:   compass --config compass.yaml   (paths here resolve from the working directory)
#
{THE_CONTROL}#
{NOT_MASKED}#
{TELEMETRY_PARAGRAPH}#
{CODE_PARAGRAPH}"""
TELEMETRY_WARNING = (f"{TELEMETRY_VAR} is set in this environment. Compass exports what it does, its model calls included, to "
                     "LangSmith when that variable is set, and those model calls hold the trajectories in "
                     f"{TRACES} and the ethos: unset it before you run Compass unless your policy allows that destination for this "
                     "data too. sai-loop does not pass it to the conversion.")


@dataclass(frozen=True)
class Chosen:
    """The trajectory chosen for a trial, or why there is none."""
    trajectory: dict | None
    source: str | None                                      # relay | trajectory
    reason: str | None                                      # no trajectory | unreadable | no steps


@dataclass(frozen=True)
class Report:
    out: Path
    job: str
    traces: int
    scored: int
    excluded: dict[str, int]
    warnings: list[str]


def helper_environment(environ: dict[str, str]) -> dict[str, str]:
    """The environment of the conversion: the variables on the allowlist, and our own constants. Nothing else is passed."""
    kept = {name: value for name, value in environ.items()
            if name in ENV_NAMES or name.startswith(ENV_PREFIXES) or name.upper().endswith(ENV_SUFFIXES)}
    return {**kept, **ENV_CONSTANTS}


def telemetry_warning(environ: dict[str, str]) -> str | None:
    return TELEMETRY_WARNING if environ.get(TELEMETRY_VAR) else None


def compass_yaml(*, ethos: bool) -> str:
    lines = [HEADER.format(engine=__version__, traces=TRACES).rstrip("\n"), "output_path: insights.yml",
             f"max_tokens: {MAX_TOKENS}",
             f"model: {MODEL_PLACEHOLDER}   # replace: the model your policy allows for this data",
             f"api_base: {API_BASE_PLACEHOLDER}   # replace: its endpoint; this one never resolves",
             "trace:", "  filesystem:", f"    path: {TRACES}", "compass_signals:",
             "  user_sentiment: false   # true sends the users' messages to an embedding endpoint (Qwen3-Embedding-8B)"]
    if ethos:
        lines.append(f"ethos_path: {ETHOS}")
    return "\n".join(lines) + "\n"


def lift_tools(trajectory: dict) -> dict:
    """agent.tool_definitions from the first recorded request's tools, in this and each embedded trajectory: Relay records the
    model's tools only per step (extra.llm_request.tools), and Compass takes them from agent.tool_definitions."""
    agent = trajectory.get("agent")
    if isinstance(agent, dict) and "tool_definitions" not in agent:
        for step in trajectory.get("steps") or []:
            request = ((step.get("extra") or {}).get("llm_request") or {}) if isinstance(step, dict) else {}
            tools = request.get("tools") if isinstance(request, dict) else None
            if isinstance(tools, list):
                agent["tool_definitions"] = tools
                break
    for child in trajectory.get("subagent_trajectories") or []:
        if isinstance(child, dict):
            lift_tools(child)
    return trajectory


def staged_line(trajectory: dict) -> str:
    """One trajectory as one line. Compass splits a file with str.splitlines, which breaks at U+2028, U+2029 and U+0085 as well as
    at a newline, so those are written as escapes; a lone surrogate, which UTF-8 can't hold, is written escaped with the rest of
    the line's non-ASCII. ValueError where it holds a NaN."""
    text = json.dumps(trajectory, ensure_ascii=False, allow_nan=False)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        text = json.dumps(trajectory, ensure_ascii=True, allow_nan=False)
    return text.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029").replace("\x85", "\\u0085")


def _read_trajectory(path: Path) -> tuple[dict | None, str | None]:
    """(a trajectory, None), or (None, why): unreadable, or no steps."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, "unreadable"
    if not isinstance(data, dict) or not isinstance(data.get("steps"), list):
        return None, "unreadable"
    return (data, None) if data["steps"] else (None, "no steps")


def choose_trajectory(trial: HarborTrial) -> Chosen:
    """A NeMo Relay ATIF under artifacts/relay/atif/ (the one with most steps) if the harness ran Relay, else
    agent/trajectory.json."""
    problems: set[str] = set()
    relay_files = sorted((trial.folder / "artifacts" / "relay" / "atif").glob("*.json"))
    best: dict | None = None
    for path in relay_files:
        data, why = _read_trajectory(path)
        if data is None:
            problems.add(why or "unreadable")
        elif best is None or len(data["steps"]) > len(best["steps"]):
            best = data
    if best is not None:
        return Chosen(best, "relay", None)
    plain = trial.folder / "agent" / "trajectory.json"
    if plain.is_file():
        data, why = _read_trajectory(plain)
        if data is not None:
            return Chosen(data, "trajectory", None)
        problems.add(why or "unreadable")
    return Chosen(None, None, "unreadable" if "unreadable" in problems else "no steps" if problems else "no trajectory")


def _finite(value: object) -> float | None:
    """A reward as a number for the manifest, which is strict JSON: None where it isn't a finite one (a verifier bug is not ours to fix)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _last_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1][:200] if lines else ""


def _step(command: list[str], scratch: Path, timeout: float, what: str) -> subprocess.CompletedProcess:
    """One step of the install, in the allowlisted environment, with stdin closed and a timeout; Refusal (compass-unavailable) where
    uv can't be run, takes too long or fails: its last line is shown, which is uv's own."""
    try:
        done = subprocess.run(command, cwd=scratch, env=helper_environment(dict(os.environ)), stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        raise Refusal("compass-unavailable", why=f"{what} timed out after {timeout:g} s before the conversion started") from None
    except OSError:
        raise Refusal("compass-unavailable", why="uv can't be run") from None
    if done.returncode != 0:
        raise Refusal("compass-unavailable", why=_last_line(done.stderr) or f"{what} exited {done.returncode}")
    return done


def _run_helper(uv: str, scratch: Path, staged: Path, scores: Path, out: Path, report: Path) -> dict:
    """Install Compass into a throwaway environment, hash-checked, run the helper in it and return its report; Refusal where uv or the
    network is unavailable, or a package is not the one pinned (compass-unavailable), and where the helper itself failed
    (compass-helper-failed).

        uv venv --python 3.12 <scratch>/venv
        uv pip install --require-hashes --no-deps --no-build -r compass_requirements.txt
        <scratch>/venv/bin/python -I -P helpers/compass_atif.py --input … --scores … --out … --report …

    `uv pip install --require-hashes` refuses a package whose hash is not pinned; `uv run --with` was measured not to check one, so a
    lock that is not enforced would be only a list. `--no-deps` and `--no-build` mean nothing is resolved or built on the way."""
    venv = scratch / "venv"
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    _step([uv, "--no-config", "venv", "--python", PYTHON, str(venv)], scratch, INSTALL_TIMEOUT, "uv venv")
    _step([uv, "--no-config", "pip", "install", "--python", str(python), "--require-hashes", "--no-deps", "--no-build", "-r",
           str(REQUIREMENTS)], scratch, INSTALL_TIMEOUT, "the install of Compass")
    command = [str(python), "-I", "-P", str(HELPER), "--input", str(staged), "--scores", str(scores), "--out", str(out),
               "--report", str(report)]

    def stage() -> dict | None:
        try:
            return json.loads(report.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    try:
        done = subprocess.run(command, cwd=scratch, env=helper_environment(dict(os.environ)), stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=HELPER_TIMEOUT, check=False)
    except subprocess.TimeoutExpired:
        raise Refusal("compass-helper-failed", why=f"it timed out after {HELPER_TIMEOUT:g} s") from None
    except OSError:
        raise Refusal("compass-helper-failed", why="its Python can't be run") from None
    found = stage()
    if found is None:                                       # the install was checked and done: a helper with no report did not start
        raise Refusal("compass-helper-failed", why=f"it did not start (exit {done.returncode})")
    if found.get("stage") == "failed":
        raise Refusal("compass-helper-failed", why=f"it stopped on {found.get('error', 'an error')}")
    if found.get("stage") != "done" or done.returncode != 0:
        raise Refusal("compass-helper-failed", why=f"it stopped without finishing (exit {done.returncode})")
    return found


def build_traces(job_folder: Path, out: Path, *, run: Run, ethos: Path | None, endpoint_cleared: bool) -> Report:
    """Make the Compass input of a Harbor job in `out`; Refusal where anything can't be done, in which case nothing is written.
    The job's trials must all be of the run's dev tasks, and the endpoint Compass will run against must be one the person said is
    cleared for these unmasked trajectories."""
    if not endpoint_cleared:
        raise Refusal("endpoint-not-cleared")
    require_frozen(run)                                     # the dev tasks it names are the ones the run froze, and the rules are sealed
    out = Path(os.path.abspath(out))
    if ethos is not None and not Path(ethos).is_file():
        raise Refusal("bad-input", name="--ethos", problem=f"{ethos} isn't a file: give the ETHOS.md the agent is held to")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise Refusal("folder-not-empty", path=out)
    if git_tracked(out):
        raise Refusal("folder-tracked", path=out)
    job = read_job(job_folder)
    names: dict[str, str] = {}
    for task, trials in place_trials(run, job, "dev").items():
        names.update({trial.folder.name: task for trial in trials})
    if ethos is None and run.rules.ethos is not None:
        ethos = Path(run.rules.ethos.path)
        if not ethos.is_file():
            raise Refusal("frozen-changed", what=f"ethos (nothing at {ethos})")
    ethos_text = None
    if ethos is not None:
        try:
            ethos_text = Path(ethos).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            raise Refusal("bad-input", name="--ethos", problem=f"{ethos} isn't UTF-8 text: Compass reads the ETHOS file as UTF-8") from None
        if not ethos_text.strip():
            raise Refusal("bad-input", name="--ethos", problem=f"{ethos} is empty: Compass refuses an empty ETHOS file, so write the agent's "
                                                              "purpose and requirements in it")
    staged, scores, excluded, sources = [], {}, [], {}
    for trial in job.trials:
        name = trial.folder.name
        reason = void_reason(trial)
        if reason:
            excluded.append({"trial": name, "reason": "void", "detail": reason})
            continue
        chosen = choose_trajectory(trial)
        if chosen.trajectory is None:
            excluded.append({"trial": name, "reason": chosen.reason, "detail": None})
            continue
        trajectory = lift_tools(chosen.trajectory)
        if trajectory.get("trajectory_id") not in (None, name) and isinstance(trajectory.get("extra", {}), dict):
            trajectory.setdefault("extra", {})["source_trajectory_id"] = trajectory["trajectory_id"]   # the trial's name is the id here
        trajectory["trajectory_id"] = name
        try:
            line = staged_line(trajectory)
        except ValueError:
            excluded.append({"trial": name, "reason": "unreadable", "detail": None})
            continue
        task = names.get(name) or name.rsplit("__", 1)[0]
        rewards = dict(trial.rewards or {})
        reward = rewards.get("reward")
        staged.append(line)
        scores[name] = {"case_id": task, "evaluator_results": rewards}
        sources[name] = {"task": task, "source": chosen.source, "reward": _finite(reward)}
    if not staged:
        raise Refusal("bad-input", name=str(job.folder), problem="holds no trial with a trajectory to give Compass: a graded trial "
                                                                 "needs agent/trajectory.json, or a NeMo Relay ATIF under "
                                                                 "artifacts/relay/atif/, with at least one step")
    uv = shutil.which("uv", path=os.environ.get("PATH"))
    if uv is None:
        raise Refusal("compass-unavailable", why="uv isn't installed")
    warnings = [warning for warning in (telemetry_warning(dict(os.environ)),) if warning]
    with tempfile.TemporaryDirectory(prefix="sai-loop-traces-") as scratch_name:
        scratch = Path(scratch_name)
        (scratch / "atif.jsonl").write_text("".join(line + "\n" for line in staged), encoding="utf-8")
        (scratch / "scores.json").write_text(json.dumps(scores), encoding="utf-8")
        found = _run_helper(uv, scratch, scratch / "atif.jsonl", scratch / "scores.json", scratch / TRACES, scratch / "report.json")
        for item in found["rejected"]:
            excluded.append({"trial": item["id"], "reason": "rejected", "detail": item["error"]})
        if not found["entries"]:
            types = ", ".join(sorted({item["error"] for item in found["rejected"]})) or "none"
            raise Refusal("bad-input", name=str(job.folder), problem=f"has no trajectory Compass accepts: its loader rejected "
                                                                     f"{len(found['rejected'])} ({types}): nothing was written")
        entries = [{"trial": item["id"], "task": sources[item["id"]]["task"], "source": sources[item["id"]]["source"],
                    "steps": item["steps"], "reward": sources[item["id"]]["reward"], "line": number}
                   for number, item in enumerate(found["entries"], 1)]
        scored = sum(bool(item["evaluators"]) for item in found["entries"])
        manifest = {"schema": SCHEMA, "engine": __version__, "created": now_iso(), "split": "dev",
                    "job": {"name": job.name, "trials": len(job.trials)}, "run": str(run.root), "endpoint_cleared": True,
                    "compass": {"requested": COMPASS_VERSION, "python": PYTHON, "loaded": found["compass_version"]},
                    "traces": len(entries), "scored": scored, "entries": entries,
                    "excluded": sorted(excluded, key=lambda item: item["trial"]),
                    "ethos": {"sha256": hashlib.sha256(ethos_text.encode("utf-8")).hexdigest()} if ethos_text is not None else None,
                    "warnings": warnings}
        created = not out.exists()
        try:
            out.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(scratch / TRACES, out / TRACES)
            atomic_write(out / CONFIG, compass_yaml(ethos=ethos_text is not None))
            if ethos_text is not None:
                atomic_write(out / ETHOS, ethos_text)
            atomic_write(out / MANIFEST, json.dumps(manifest, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
        except BaseException:
            if created:
                shutil.rmtree(out, ignore_errors=True)
            raise
    counts: dict[str, int] = {}
    for item in excluded:
        counts[item["reason"]] = counts.get(item["reason"], 0) + 1
    return Report(out, job.name, len(entries), scored, counts, warnings)
