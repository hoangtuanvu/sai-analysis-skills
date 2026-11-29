"""The Harbor adapter: a job folder (Harbor 0.27.0) read into what the loop needs, numbers and names and never content.

    <job>/result.json          n_total_trials (what the job was to run), and its progress
    <job>/config.json          job_name; agents[0]: name, model_name and base_url (host and port only: a URL may carry a key)
    <job>/lock.json            harbor.version
    <job>/<taskdir>__<id>/     one folder for each trial:
        result.json            Harbor's TrialResult: task_name, task_id.path, verifier_result.rewards, exception_info
                               (the type is read, never the message), reward_valid, started_at, finished_at,
                               agent_execution, agent_result's token counts
        agent/trajectory.json  ATIF-v1.8 (the numbers only: final_metrics, each step's source, tool calls and metrics)
        agent/langgraph_project/   the copy of the agent's project Harbor's langgraph agent staged for the trial: the agent AS RUN
        (result.json's id and task_checksum name the trial and the task's content as Harbor hashed it)

Nothing else of a trial is opened: not a task's text, a message, a tool result, a verifier's output or a log.

A trial is void (lost to the infrastructure, so not counted and re-run) when it has no grade, when Harbor says its reward isn't
valid, or when it recorded an exception that isn't the agent's own. Harbor's error policy (harbor/models/trial/error_policy.py,
0.27.0) names the agent's own: for an agent's timeout, crash, context-window, output-limit and refusal errors it keeps the reward
valid and does not retry, since these are the agent failing the task. Every other type is void here, and that is stricter than
Harbor: for a type its table does not list (UNKNOWN_ERROR_POLICY) Harbor retries and keeps the reward valid, so it would be
scored. This engine will not count, for or against a candidate, a failure nobody can name, which may be the infrastructure's: the
trial waits to be re-run, and no verdict follows until it is. The void reason is the exception's type, never its message.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .hashing import file_sha256
from .refusals import Refusal
from .summary import MAX_LABEL

# The agent failing its task: the types Harbor's error policy gives a valid reward and no retry (0.27.0). A type it does not list
# is not here: Harbor scores it, this engine voids it.
AGENT_OWN = frozenset({"NonZeroAgentExitCodeError", "AgentTimeoutError", "ContextWindowExceededError",
                       "OutputTokenExceededError", "ContextLengthExceededError", "OutputLengthExceededError",
                       "AgentSafetyRefusalError", "ContentPolicyViolationError"})
TRIAL_MARK = "__"


@dataclass(frozen=True)
class HarborTrial:
    folder: Path
    names: tuple[str, ...]                          # what the trial's task may be called, the most specific first
    started: datetime | None
    rewards: dict | None
    reward_valid: bool | None
    exception: str | None
    agent_seconds: float | None
    total_seconds: float | None
    agent_tokens: tuple[int | None, int | None, int | None]
    trial_id: str | None = None                     # result.json's id: one for each trial Harbor ran
    task_digest: str | None = None                  # result.json's task_checksum: the task's content as Harbor hashed it
    project: Path | None = None                     # agent/langgraph_project, where the trial holds the agent as run


@dataclass(frozen=True)
class HarborJob:
    folder: Path
    name: str
    expected: int | None                            # n_total_trials: what the job was to run
    trials: tuple[HarborTrial, ...]                 # the trials with a result that can be read
    unfinished: int                                 # trial folders with no result.json
    unreadable: int                                 # trial folders whose result.json can't be read
    runner: dict | None = None                      # {harbor, agent, model, base_url, agent_kwargs?, import_path?}: what config.json and lock.json say


def _json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def _time(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _seconds(start: object, end: object) -> float | None:
    first, last = _time(start), _time(end)
    if first is None or last is None or (first.tzinfo is None) != (last.tzinfo is None):
        return None
    seconds = (last - first).total_seconds()
    return seconds if seconds >= 0 else None


def _count(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _trial(folder: Path, data: dict) -> HarborTrial:
    task_id = data.get("task_id") if isinstance(data.get("task_id"), dict) else {}
    task_name = data.get("task_name") if isinstance(data.get("task_name"), str) else ""
    path = task_id.get("path")
    names = [folder.name.rsplit(TRIAL_MARK, 1)[0], Path(path).name if isinstance(path, str) else "", task_id.get("name"),
             task_name, task_name.rsplit("/", 1)[-1]]
    verifier = data.get("verifier_result")
    rewards = verifier.get("rewards") if isinstance(verifier, dict) else None
    execution = data.get("agent_execution") if isinstance(data.get("agent_execution"), dict) else {}
    result = data.get("agent_result") if isinstance(data.get("agent_result"), dict) else {}
    exception = data.get("exception_info")
    kind = exception.get("exception_type") if isinstance(exception, dict) else None
    return HarborTrial(
        folder=folder, names=tuple(dict.fromkeys(name for name in names if isinstance(name, str) and name)),
        started=_time(data.get("started_at")), rewards=rewards if isinstance(rewards, dict) and rewards else None,
        reward_valid=data.get("reward_valid") if isinstance(data.get("reward_valid"), bool) else None,
        exception=re.sub(r"[^\w.-]", "?", kind)[:MAX_LABEL] if isinstance(kind, str) and kind else None,
        agent_seconds=_seconds(execution.get("started_at"), execution.get("finished_at")),
        total_seconds=_seconds(data.get("started_at"), data.get("finished_at")),
        agent_tokens=(_count(result.get("n_input_tokens")), _count(result.get("n_cache_tokens")),
                      _count(result.get("n_output_tokens"))),
        trial_id=_line(data.get("id")), task_digest=_line(data.get("task_checksum")),
        project=folder / "agent" / "langgraph_project" if (folder / "agent" / "langgraph_project").is_dir() else None)


def _line(value: object) -> str | None:
    """A short plain string of a result, or None: what a ledger records, never a message."""
    return value if isinstance(value, str) and 0 < len(value) <= 200 and value.isprintable() else None


_ENDPOINT = re.compile(r"(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*)://(?:[^@/?#]*@)?(?P<host>[^/:?#@]+)(?::(?P<port>\d{1,5}))?(?:[/?#]|$)")


def _endpoint(value: object) -> str | None:
    """A base URL as scheme, host and port: its path, query and any userinfo (a key may sit there) are never kept."""
    found = _ENDPOINT.match(value.strip()) if isinstance(value, str) else None
    if found is None:
        return None
    port = f":{found['port']}" if found["port"] else ""
    return f"{found['scheme'].lower()}://{found['host'].lower()}{port}"[:200]


MAX_OPTIONS = 20


def _option_names(kwargs: object) -> list[str]:
    """The names of an agent's kwargs, sorted, and never a value: a value may be a key, a path or a sentence. Kwargs that are no
    object, and a name that is no plain line, read as `?`, so that an option is never lost from the record."""
    if not kwargs:
        return []
    if not isinstance(kwargs, dict):
        return ["?"]
    return sorted({(_line(name) if isinstance(name, str) else None) or "?" for name in kwargs})[:MAX_OPTIONS]


def _runner(folder: Path) -> dict:
    """What the job's config.json and lock.json say of how it ran: Harbor's version, the agent's name, its model and endpoint, and,
    where it has them, the names of the agent's kwargs (never their values) and its import path. Harbor imports the class of
    `import_path` when one is set, whatever the name says, and an option such as `pool` changes what a control replies: neither
    reads back as the plain agent the name says, so both are kept."""
    try:
        config = _json(folder / "config.json")
    except (OSError, ValueError):
        config = None
    try:
        lock = _json(folder / "lock.json")
    except (OSError, ValueError):
        lock = None
    agents = config.get("agents") if isinstance(config, dict) else None
    agent = agents[0] if isinstance(agents, list) and agents and isinstance(agents[0], dict) else {}
    harbor = lock.get("harbor") if isinstance(lock, dict) and isinstance(lock.get("harbor"), dict) else {}
    runner = {"harbor": _line(harbor.get("version")), "agent": _line(agent.get("name")), "model": _line(agent.get("model_name")),
              "base_url": _endpoint(agent.get("base_url"))}
    if names := _option_names(agent.get("kwargs")):
        runner["agent_kwargs"] = names
    if agent.get("import_path"):
        runner["import_path"] = _line(agent["import_path"]) or "?"
    return runner


def job_fingerprint(job: HarborJob) -> str:
    """A hash of what a summary was made from: the job's result.json, config.json and lock.json, and each trial's result.json,
    trajectory and verifier reward, by file: so a job edited after it was summarised no longer matches its ledger entry."""
    lines = []
    for base, names in ((job.folder, ("result.json", "config.json", "lock.json")),
                        *((trial.folder, ("result.json", "agent/trajectory.json", "verifier/reward.json")) for trial in job.trials)):
        for name in names:
            if (base / name).is_file():
                lines.append(f"{(base / name).relative_to(job.folder).as_posix()}\t{file_sha256(base / name)}\n")
    return hashlib.sha256("".join(sorted(lines)).encode("utf-8")).hexdigest()


def read_job(folder: Path) -> HarborJob:
    """A Harbor job folder; Refusal where it isn't one. A trial whose result can't be read is counted, never guessed at."""
    folder = Path(folder)
    try:
        result = _json(folder / "result.json")
    except (OSError, ValueError):
        result = None
    if not isinstance(result, dict):
        raise Refusal("bad-input", name=str(folder), problem="isn't a Harbor job folder: its result.json is missing or isn't a "
                                                             "JSON object (a job folder holds result.json, config.json and a "
                                                             "folder for each trial)")
    try:
        configured = _json(folder / "config.json").get("job_name")
    except (OSError, ValueError, AttributeError):
        configured = None
    trials, unfinished, unreadable = [], 0, 0
    for entry in sorted(folder.iterdir()):
        if not entry.is_dir() or TRIAL_MARK not in entry.name:
            continue
        if not (entry / "result.json").is_file():
            unfinished += 1
            continue
        try:
            data = _json(entry / "result.json")
        except (OSError, ValueError):
            data = None
        if isinstance(data, dict):
            trials.append(_trial(entry, data))
        else:
            unreadable += 1
    name = configured if isinstance(configured, str) and configured.strip() and len(configured) <= MAX_LABEL else folder.name
    return HarborJob(folder, name, _count(result.get("n_total_trials")), tuple(trials), unfinished, unreadable, _runner(folder))


def void_reason(trial: HarborTrial) -> str | None:
    """Why the infrastructure, not the agent, lost this trial, or None."""
    if trial.exception is not None and trial.exception not in AGENT_OWN:
        return trial.exception
    if not trial.rewards or "reward" not in trial.rewards:
        return "no grade"
    if trial.reward_valid is False:
        return "reward not valid"
    return None


def check_passed(value: object) -> bool:
    """A reward key other than `reward` is a check: it passed when it is 1."""
    return value is True or (isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 1)


def reward_of(trial: HarborTrial) -> float:
    """The verifier's reward, a number from 0 to 1; Refusal where it is anything else (a verifier bug is never void)."""
    value = (trial.rewards or {}).get("reward")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise Refusal("bad-input", name=trial.folder.name,
                      problem=f"has the reward {str(value)[:40]!r}, which isn't a number from 0 to 1: fix the verifier or the "
                              "job's result before summarising")
    return float(value)


def trajectory_numbers(trial: HarborTrial) -> dict | None:
    """tokens (input, cached, output), tool_calls and turns from agent/trajectory.json, or None where it can't be read.

    Tokens are final_metrics', else the sum of the agent steps' metrics. A turn is an agent step that made a model call
    (llm_call_count 0 is a deterministic dispatch); a tool call is a call a step records."""
    try:
        data = _json(trial.folder / "agent" / "trajectory.json")
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("steps"), list):
        return None
    steps = [step for step in data["steps"] if isinstance(step, dict) and step.get("source") == "agent"]
    final = data.get("final_metrics") if isinstance(data.get("final_metrics"), dict) else {}
    tokens = tuple(_count(final.get(key)) for key in ("total_prompt_tokens", "total_cached_tokens",
                                                      "total_completion_tokens"))
    if not any(value is not None for value in tokens):
        metrics = [step["metrics"] for step in steps if isinstance(step.get("metrics"), dict)]
        tokens = tuple(sum(_count(m.get(key)) or 0 for m in metrics) if any(_count(m.get(key)) is not None for m in metrics)
                       else None for key in ("prompt_tokens", "cached_tokens", "completion_tokens"))
    return {"tokens": tokens, "turns": sum(step.get("llm_call_count") != 0 for step in steps),
            "tool_calls": sum(len(step["tool_calls"]) for step in steps if isinstance(step.get("tool_calls"), list))}
