"""Where a summary came from, and whether it may be compared: what `summarize` records in the ledger and `compare` and `final` hold
a summary to.

`summarize` reads a Harbor job and records, for the summary it writes: the job's fingerprint, the agent folder AS RUN (Harbor's
langgraph agent stages a copy of the project in every trial, agent/langgraph_project, and that copy is hashed, the same way for
every trial, and held to the folder the person named), the runner's model and endpoint and Harbor's version, the content hash
Harbor made of each task, and the coverage of every task of the split by every attempt the rules registered. `compare` accepts a
summary only if it is in the ledger, unchanged, with the agent hash of the folder it is compared against, and refuses two that
ran different tasks or, unless the lever is the model, different models.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

from . import ledger
from .hashing import file_sha256, tree_sha256_as_run
from .harbor import HarborTrial
from .refusals import Refusal
from .summary import Summary
from .workspace import Run


def coverage(attempts: int, tasks: Iterable[str], placed: Mapping[str, list]) -> dict:
    """Every task of the split by every registered attempt: what is there, what is missing, and what is more than registered."""
    tasks = sorted(tasks)
    return {"expected": len(tasks) * attempts, "tasks": len(tasks), "attempts": attempts,
            "trials": sum(len(trials) for trials in placed.values()),
            "missing": [[task, attempt] for task in tasks for attempt in range(len(placed.get(task, ())) + 1, attempts + 1)],
            "extra": {task: len(trials) for task, trials in sorted(placed.items()) if len(trials) > attempts}}


def agent_as_run(trials: list[HarborTrial], named: Path | None) -> dict:
    """The tree hash of the agent the trials ran: the copy of the project each holds, hashed as Harbor stages it, which must be one
    hash and, where a folder is named, that folder's. Without copies it is the named folder's, and says so; without either, null."""
    held = [trial for trial in trials if trial.project is not None]
    if held and len(held) != len(trials):
        raise Refusal("job-mixed-agents", what=f"{len(held)} of its {len(trials)} trials hold the copy of the project Harbor "
                                                "staged, and the others hold none")
    hashes = {tree_sha256_as_run(trial.project) for trial in held}
    if len(hashes) > 1:
        raise Refusal("job-mixed-agents", what=f"its trials ran {len(hashes)} different versions of the project")
    folder = tree_sha256_as_run(named) if named is not None else None
    if hashes:
        as_run = hashes.pop()
        if folder is not None and folder != as_run:
            raise Refusal("job-agent-differs", path=str(named), claimed=folder[:12], actual=as_run[:12])
        return {"tree_sha256": as_run, "source": "as-run", "trials": len(held)}
    return {"tree_sha256": folder, "source": "named" if folder else None, "trials": 0}


def task_digests(placed: Mapping[str, list[HarborTrial]]) -> dict[str, str | None]:
    """Each task's content hash as Harbor made it, one for every trial of the task: a task that ran as two versions is refused."""
    found: dict[str, str | None] = {}
    for task, trials in sorted(placed.items()):
        seen = {trial.task_digest for trial in trials if trial.task_digest}
        if len(seen) > 1:
            raise Refusal("job-mixed-tasks", task=task)
        found[task] = seen.pop() if seen else None
    return found


def register(run: Run, path: Path, summary: Summary, *, fingerprint: str | None, job_path: str | None, agent: dict,
             runner: dict | None, digests: Mapping[str, str | None], coverage_: dict, override: str | None) -> dict:
    """Write the summary's entry in the ledger: its hash and where it came from."""
    return ledger.append(
        run, "summary", file=Path(path).name, summary_sha256=file_sha256(path), split=summary.split, arm=summary.arm,
        job=summary.job, job_path=job_path, job_fingerprint=fingerprint, suite_sha256=summary.suite_sha256, agent=agent,
        runner=runner or {}, task_digests=dict(digests), coverage=coverage_, attempts_override=override)


def gate(run: Run, path: Path, folder: Path, shown: str) -> dict:
    """The ledger entry of a summary that may be compared against the agent in `folder`; Refusal where it was not written by
    `summarize` for this run or has changed since, where it doesn't say which agent was measured, or where that is not the
    folder's."""
    name = Path(path).name
    try:
        entry = ledger.summary_entry(run, file_sha256(path))
    except (OSError, ValueError):
        entry = None
    if entry is None:
        raise Refusal("summary-unregistered", name=name)
    claimed = (entry.get("agent") or {}).get("tree_sha256")
    if not claimed:
        raise Refusal("agent-unrecorded", name=name)
    actual = tree_sha256_as_run(folder)
    if claimed != actual:
        raise Refusal("summary-agent", name=name, claimed=claimed[:12], path=shown, actual=actual[:12])
    return entry


def cross_checks(base: dict, cand: dict, lever: str) -> list[str]:
    """What the two jobs' entries say of each other: Refusal where they ran different tasks or, unless the lever is the model,
    different models; the notes for the rest (another endpoint, another Harbor, an attempts override)."""
    differing = sorted(task for task in base["task_digests"].keys() & cand["task_digests"].keys()
                       if base["task_digests"][task] and cand["task_digests"][task]
                       and base["task_digests"][task] != cand["task_digests"][task])
    if differing:
        raise Refusal("tasks-differ", tasks=", ".join(differing[:5]) + (f" and {len(differing) - 5} more" if len(differing) > 5 else ""))
    notes = []
    for key, what in (("model", "model"), ("base_url", "endpoint"), ("harbor", "Harbor version"), ("agent", "Harbor agent")):
        one, other = base["runner"].get(key), cand["runner"].get(key)
        if one and other and one != other:
            if key == "model" and lever != "model":
                raise Refusal("runner-differs", what=what, baseline=one, candidate=other)
            notes.append(f"the two jobs ran with another {what} (baseline {one}, candidate {other})")
    for side, entry in (("baseline", base), ("candidate", cand)):
        if entry.get("attempts_override"):
            notes.append(f"the {side} summary was made with --attempts-override: {entry['attempts_override']}")
    return notes
