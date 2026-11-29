"""Synthetic Harbor 0.27.0 job folders for the tests, in the layout a real job has (read from real jobs; nothing of them is kept).

    <job>/{result.json, config.json, lock.json}
    <job>/<taskdir>__<id>/{result.json, config.json, agent/trajectory.json, verifier/{reward.json,test-stdout.txt},
                           artifacts/manifest.json}

result.json of a trial is Harbor's TrialResult (task_name, trial_name, task_id, agent_info, agent_result,
verifier_result.rewards, exception_info, the timings, reward_valid); the trajectory is ATIF-v1.8. Every message, log and
verifier output holds SECRET: no output of the engine may hold it, since it reads numbers and names and never content.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

START = datetime(2099, 6, 1, 12, 0, 0, tzinfo=UTC)
SECRET = "SECRET-TASK-CONTENT"

# Harbor's own table of the exceptions that leave a reward valid (harbor/models/trial/error_policy.py, 0.27.0)
VALID_REWARD = {"NonZeroAgentExitCodeError", "AgentTimeoutError", "ContextWindowExceededError", "OutputTokenExceededError",
                "ContextLengthExceededError", "OutputLengthExceededError", "AgentSafetyRefusalError",
                "ContentPolicyViolationError"}


def iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"


def _write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def trajectory(turns: int, tool_calls: int, tokens: tuple | None, *, final: bool = True, per_step: bool = False,
               deterministic: int = 0) -> dict:
    """An ATIF-v1.8 trajectory: a user step, `turns` agent steps that share `tool_calls` calls, `deterministic` agent steps
    that made no model call (they are not turns). Tokens go in final_metrics, or (per_step) on each agent step."""
    steps = [{"step_id": 1, "source": "user", "message": f"Task text. {SECRET}"}]
    calls = [tool_calls // turns + (1 if index < tool_calls % turns else 0) for index in range(turns)] if turns else []
    for index in range(turns):
        step = {"step_id": len(steps) + 1, "source": "agent", "message": f"Answer {index}. {SECRET}", "llm_call_count": 1}
        if calls[index]:
            step["tool_calls"] = [{"tool_call_id": f"call-{index}-{k}", "function_name": "search_policy",
                                   "arguments": {"query": SECRET}} for k in range(calls[index])]
            step["observation"] = {"results": [{"source_call_id": f"call-{index}-{k}", "content": SECRET}
                                               for k in range(calls[index])]}
        if tokens and per_step:
            share = [value // turns + (1 if index < value % turns else 0) for value in tokens]
            step["metrics"] = {"prompt_tokens": share[0], "cached_tokens": share[1], "completion_tokens": share[2]}
        steps.append(step)
    for _ in range(deterministic):
        steps.append({"step_id": len(steps) + 1, "source": "agent", "message": "dispatch", "llm_call_count": 0})
    data = {"schema_version": "ATIF-v1.8", "agent": {"name": "langgraph", "version": "1.2.24", "model_name": "synthetic-model"},
            "steps": steps}
    if tokens and final and not per_step:
        data["final_metrics"] = {"total_prompt_tokens": tokens[0], "total_cached_tokens": tokens[1],
                                 "total_completion_tokens": tokens[2], "total_steps": len(steps)}
    return data


def relay_trajectory(turns: int = 2, *, tools: bool = True, trajectory_id: str = "01a21dc7-0000-7000-8000-000000000001") -> dict:
    """A trajectory as NeMo Relay writes one under artifacts/relay/atif/: the model's tools only on the user step's
    extra.llm_request, a run-scoped session_id, relay's own extra, and `turns` agent steps."""
    request = {"messages": [{"role": "user", "content": f"Task text. {SECRET}"}], "model": "synthetic-model"}
    if tools:
        request["tools"] = [{"name": "search_policy", "description": "Search the shop's policy folder.",
                             "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}]
    steps = [{"step_id": 1, "source": "user", "message": f"Task text. {SECRET}", "extra": {"llm_request": request}}]
    for index in range(turns):
        steps.append({"step_id": len(steps) + 1, "source": "agent", "message": f"Answer {index}. {SECRET}", "llm_call_count": 1,
                      "model_name": "synthetic-model", "metrics": {"prompt_tokens": 100, "completion_tokens": 20},
                      "tool_calls": [{"tool_call_id": f"call-{index}", "function_name": "search_policy",
                                      "arguments": {"query": SECRET}}],
                      "observation": {"results": [{"source_call_id": f"call-{index}", "content": SECRET}]}})
    return {"schema_version": "ATIF-v1.8", "session_id": "01a21dc7-0000-7000-8000-0000000000aa",
            "trajectory_id": trajectory_id, "agent": {"name": "synthetic-agent", "version": "1", "model_name": "synthetic-model"},
            "extra": {"nemo_relay": {"session_instance_id": "01a21dc7-0000-7000-8000-0000000000bb"}},
            "final_metrics": {"total_prompt_tokens": 100 * turns, "total_completion_tokens": 20 * turns, "total_steps": len(steps)},
            "steps": steps}


def write_trial(job: Path, spec: dict) -> Path:
    task, attempt = spec["task"], spec.get("attempt", 1)
    name = f"{spec.get('dir_prefix', task)}__{spec.get('id', f'{task[-3:]}{attempt}Zq')}"
    folder = job / name
    rewards, exception = spec.get("rewards"), spec.get("exception")
    started = START + timedelta(seconds=spec.get("offset", 600 * attempt + int(spec.get("shift", 0))))
    duration = spec.get("duration_s")
    agent_start = started + timedelta(seconds=5)
    valid = spec.get("reward_valid")
    if valid is None:
        valid = bool(rewards) and (exception is None or exception in VALID_REWARD)
    result = {
        "schema_version": 1, "id": spec.get("trial_id", str(uuid.uuid5(uuid.NAMESPACE_URL, f"{job.name}/{name}"))),
        "task_name": spec.get("task_name", f"synthetic/{task}"),
        "trial_name": name, "trial_uri": f"file:///synthetic/jobs/{job.name}/{name}",
        "task_id": {"path": spec.get("task_path", f"tasks/{task}")},
        "source": None, "task_checksum": spec.get("task_checksum", hashlib.sha256(f"task:{task}".encode()).hexdigest()),
        "agent_info": {"name": "langgraph", "version": "1.2.24", "model_info": {"name": "synthetic-model", "provider": "openai"}},
        "agent_result": {"n_input_tokens": (spec.get("agent_tokens") or (None, None, None))[0],
                         "n_cache_tokens": (spec.get("agent_tokens") or (None, None, None))[1],
                         "n_output_tokens": (spec.get("agent_tokens") or (None, None, None))[2], "cost_usd": None},
        "verifier_result": None if rewards is None else {"rewards": rewards},
        "verifier_environment_mode": "separate",
        "exception_info": None if exception is None else {
            "exception_type": exception, "exception_message": f"{SECRET} {exception}", "exception_traceback": SECRET,
            "occurred_at": iso(started)},
        "started_at": iso(started), "finished_at": iso(started + timedelta(seconds=60)),
        "environment_setup": {"started_at": iso(started), "finished_at": iso(agent_start)},
        "agent_setup": {"started_at": iso(agent_start), "finished_at": iso(agent_start)},
        "agent_execution": None if duration is None else {"started_at": iso(agent_start),
                                                          "finished_at": iso(agent_start + timedelta(seconds=duration))},
        "verifier": {"started_at": iso(started + timedelta(seconds=40)), "finished_at": iso(started + timedelta(seconds=60))},
        "step_results": None, "reward_valid": valid}
    if spec.get("write_result", True):
        _write(folder / "result.json", result)
    _write(folder / "config.json", {"schema_version": 1, "trial_name": name})
    if rewards is not None:
        _write(folder / "verifier" / "reward.json", rewards)
    (folder / "verifier").mkdir(parents=True, exist_ok=True)
    (folder / "verifier" / "test-stdout.txt").write_text(f"checks ran. {SECRET}\n", encoding="utf-8")
    kind = spec.get("atif", "final")
    if kind in ("final", "steps"):
        _write(folder / "agent" / "trajectory.json", trajectory(
            spec.get("turns", 2), spec.get("tool_calls", 1), spec.get("tokens"), per_step=kind == "steps",
            deterministic=spec.get("deterministic", 0)))
    elif kind == "badschema":
        _write(folder / "agent" / "trajectory.json", {"schema_version": "ATIF-v9", "agent": {"name": "langgraph", "version": "1"},
                                                       "steps": [{"step_id": 1, "source": "user", "message": SECRET}]})
    elif kind == "nan":
        (folder / "agent").mkdir(parents=True, exist_ok=True)
        (folder / "agent" / "trajectory.json").write_text(
            '{"schema_version": "ATIF-v1.8", "agent": {"name": "a", "version": "1"}, "steps": [{"step_id": 1, "source": "user", '
            '"message": "q", "extra": {"x": NaN}}]}', encoding="utf-8")
    elif kind == "list":
        (folder / "agent").mkdir(parents=True, exist_ok=True)
        (folder / "agent" / "trajectory.json").write_text("[1, 2]", encoding="utf-8")
    elif kind == "empty":
        _write(folder / "agent" / "trajectory.json", {"schema_version": "ATIF-v1.8",
                                                       "agent": {"name": "langgraph", "version": "1"}, "steps": []})
    elif kind == "bad":
        (folder / "agent").mkdir(parents=True, exist_ok=True)
        (folder / "agent" / "trajectory.json").write_text("{not json " + SECRET, encoding="utf-8")
    relay = spec.get("relay")
    if relay:
        for index in range(relay.get("files", 1)):
            target = folder / "artifacts" / "relay" / "atif" / f"trajectory-{index:02}.json"
            if relay.get("bad"):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("{not json " + SECRET, encoding="utf-8")
            else:
                _write(target, relay_trajectory(relay.get("turns", 2) + index, tools=relay.get("tools", True),
                                                trajectory_id=f"01a21dc7-0000-7000-8000-{index:012}"))
    (folder / "agent").mkdir(parents=True, exist_ok=True)
    (folder / "agent" / "run.log").write_text(f"the agent log. {SECRET}\n", encoding="utf-8")
    project = spec.get("project")
    if project is not None:                      # the copy of the agent's project Harbor's langgraph agent stages in each trial
        for relative, text in project.items():
            (folder / "agent" / "langgraph_project" / relative).parent.mkdir(parents=True, exist_ok=True)
            (folder / "agent" / "langgraph_project" / relative).write_text(text, encoding="utf-8")
    _write(folder / "artifacts" / "manifest.json", [])
    return folder


MODEL = "synthetic-model"
BASE_URL = "http://models.example:8000/v1"


def write_job(folder: Path, trials: list[dict], *, name: str = "synthetic-job", n_total: int | None = None,
              finished: bool = True, model: str = MODEL, base_url: str = BASE_URL, project: dict | None = None,
              harbor: str = "0.27.0", agent: str = "langgraph", options: dict | None = None) -> Path:
    """A Harbor job folder holding the trials the specs describe (each a dict: task, attempt, rewards, exception, tokens,
    turns, tool_calls, duration_s, atif, …; see write_trial). `project` is the agent's files (a relative path to its text) that
    every trial holds as the copy Harbor's langgraph agent staged; a spec's own `project` replaces it. `options` are more keys of
    the agent's entry in config.json (`kwargs`, `import_path`, `env` …)."""
    folder.mkdir(parents=True, exist_ok=True)
    total = len(trials) if n_total is None else n_total
    _write(folder / "result.json", {
        "schema_version": 1, "id": "00000000-0000-0000-0000-000000000001", "started_at": iso(START),
        "updated_at": iso(START + timedelta(hours=1)), "finished_at": iso(START + timedelta(hours=1)) if finished else None,
        "n_total_trials": total, "stats": {"n_completed_trials": len(trials), "n_errored_trials": 0, "evals": {}}})
    _write(folder / "config.json", {"schema_version": 1, "job_name": name, "n_attempts": 2,
                                    "agents": [{"name": agent, "model_name": model, "base_url": base_url, **(options or {})}]})
    _write(folder / "lock.json", {"schema_version": 3, "harbor": {"version": harbor, "is_editable": False}, "trials": []})
    (folder / "job.log").write_text(f"the job log. {SECRET}\n", encoding="utf-8")
    for spec in trials:
        write_trial(folder, {"project": project, **spec} if project is not None else spec)
    return folder


def specs_from_summary(summary: dict) -> list[dict]:
    """Trial specs whose Harbor files summarise back to the trials of a summary dict (a void trial becomes an exception named
    by its void_reason with spaces removed)."""
    specs = []
    for trial in summary["trials"]:
        tokens = trial["tokens"]
        rewards = None
        if trial["reward"] is not None:
            rewards = {"reward": trial["reward"], **{name: 1 if ok else 0 for name, ok in trial["checks"].items()}}
        specs.append({
            "task": trial["task"], "attempt": trial["attempt"], "rewards": rewards,
            "exception": trial["void_reason"].replace(" ", "") if trial["void"] else None,
            "tokens": (tokens["input"], tokens["cached"], tokens["output"]),
            "turns": trial["turns"], "tool_calls": trial["tool_calls"], "duration_s": trial["duration_s"]})
    return specs


def job_from_summary(folder: Path, summary: dict, *, name: str = "synthetic-job", **job) -> Path:
    return write_job(folder, specs_from_summary(summary), name=name, **job)


def stage_project(job: Path, agent: Path) -> Path:
    """Give every trial of a job the copy of `agent` that Harbor's langgraph agent stages (without the names it leaves out)."""
    from sai_loop.hashing import HARBOR_LEFT_OUT
    for trial in sorted(path for path in job.iterdir() if path.is_dir() and "__" in path.name):
        shutil.copytree(agent, trial / "agent" / "langgraph_project", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns(*HARBOR_LEFT_OUT, ".env.*"))
    return job


def copy_job(source: Path, target: Path) -> Path:
    shutil.copytree(source, target)
    return target
