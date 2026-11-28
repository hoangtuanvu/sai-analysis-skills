"""summarize: a Harbor job folder made into the summary compare reads (sai-loop/summary/1).

The adapter (harbor.py) reads the job's numbers and names; this module says which of the run's tasks each trial is of, numbers
the attempts of a task by when they started, applies the void rule and counts what is missing, then hands the records to
`build_summary`, the one place that knows the contract: the job layout never goes further than here.

    task      the run's task that the trial's folder, its task path, its task name or a case id of the suite names; a trial of a
              task outside the split is refused (a job per split, so that nothing of another split is summarised by mistake)
    reward    the verifier's `reward`; every other reward key is a check that passed when it is 1
    void      the infrastructure lost it (harbor.void_reason); its reason is the exception's type
    tokens    the trajectory's final_metrics, else its steps', else the trial's own counts; zero everywhere means not reported
    duration  the agent's execution, else the whole trial
    missing   the larger of what the job expected and did not write, and what the run registered (attempts of each task of the
              split) and the job did not run: a job that covers part of the split can't pass as the whole of it

It then registers the summary in the run's ledger (provenance.py): the job's fingerprint, the agent as the job ran it, the runner's
model and endpoint, the content hash of each task and the coverage of every task by every attempt. A trial that Harbor ran once
is counted once (two folders holding one trial id are refused), and a task with more trials than rules.yaml registers is refused
unless --attempts-override gives a reason, which the ledger and every compare say.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from . import provenance
from .frozen import require_frozen
from .harbor import HarborTrial, check_passed, job_fingerprint, read_job, reward_of, trajectory_numbers, void_reason
from .refusals import Refusal
from .suite import place_trials, task_lookup, unjudged_tasks
from .summary import build_summary, parse_summary
from .workspace import Run, atomic_write, checked_reason

EARLIEST = datetime.min.replace(tzinfo=UTC)


@dataclass(frozen=True)
class Report:
    """What a summarised job held, for the command to say."""
    path: Path
    job: str
    arm: str
    split: str
    trials: int
    tasks: int
    void: Counter
    missing: int
    expected: int | None
    written: int
    attempts: int
    split_tasks: int
    job_missing: int
    design_missing: int
    unreadable: int
    no_trajectory: int
    unjudged: int
    agent_source: str | None = None                   # as-run | named | None: where the agent's hash in the ledger comes from
    override: str | None = None
    entry: int = 0                                    # the summary's entry in the ledger
    agent_hash: str | None = None


def _tokens(numbers: dict | None, trial: HarborTrial) -> dict:
    for triple in ((numbers or {}).get("tokens"), trial.agent_tokens):
        if triple and ((triple[0] or 0) > 0 or (triple[2] or 0) > 0):          # zero tokens is a harness that reports none
            return {"input": triple[0], "cached": triple[1], "output": triple[2]}
    return {"input": None, "cached": None, "output": None}


def _duplicates(trials) -> None:
    """Refuse a job in which one trial is in two folders (a copy of a folder is not another attempt)."""
    folders: dict[str, list[str]] = {}
    for trial in trials:
        if trial.trial_id:
            folders.setdefault(trial.trial_id, []).append(trial.folder.name)
    twice = sorted(names for names in folders.values() if len(names) > 1)
    if twice:
        raise Refusal("duplicate-trial", what=f"{twice[0][0]} and {twice[0][1]} are one trial (the same id)"
                                              + (f", and {len(twice) - 1} more pair{'s' if len(twice) > 2 else ''}" if len(twice) > 1 else ""))


def summarize_job(run: Run, job_folder: Path, *, split: str, arm: str, agent: Path | None, out: Path,
                  attempts_override: str | None = None) -> Report:
    rules = run.rules
    override = checked_reason(run, attempts_override, "--attempts-override")
    if split not in rules.tasks:
        raise Refusal("bad-input", name="--split", problem=f"{split} isn't one of this run's splits ({', '.join(rules.tasks)}): "
                                                           "make the run with --tasks for it, or name one it has")
    if agent is not None and not Path(agent).is_dir():
        raise Refusal("bad-input", name="--agent", problem=f"{agent} isn't a folder: give the agent folder that was measured")
    if Path(out).exists():
        raise Refusal("bad-input", name=str(out), problem="exists: choose a new file name, since a summary is evidence and is "
                                                          "never overwritten")
    require_frozen(run)                                # the tasks named, and the attempts registered, are the ones that were frozen
    job = read_job(job_folder)
    _duplicates(job.trials)
    lookup = task_lookup(run)
    placed = place_trials(run, job, split, lookup)
    attempts = rules.attempts[split]
    if override is None:
        for task, found in sorted(placed.items()):
            if len(found) > attempts:
                raise Refusal("attempts-not-registered", task=task, count=len(found), registered=attempts, split=split)
    as_run = provenance.agent_as_run([trial for found in placed.values() for trial in found], agent)
    digests = provenance.task_digests(placed)
    records, no_trajectory = [], 0
    for task, trials in sorted(placed.items()):
        for attempt, trial in enumerate(sorted(trials, key=lambda t: (t.started or EARLIEST, t.folder.name)), 1):
            reason = void_reason(trial)
            numbers = trajectory_numbers(trial)
            no_trajectory += numbers is None
            records.append({
                "task": task, "attempt": attempt, "trial": trial.folder.name, "void": reason is not None, "void_reason": reason,
                "reward": None if reason else reward_of(trial),
                "checks": {} if reason else {name: check_passed(value) for name, value in trial.rewards.items()
                                            if name != "reward"},
                "tokens": _tokens(numbers, trial), "tool_calls": numbers["tool_calls"] if numbers else None,
                "turns": numbers["turns"] if numbers else None,
                "duration_s": trial.agent_seconds if trial.agent_seconds is not None else trial.total_seconds})
    split_tasks = [task for task, (_, task_split) in lookup.items() if task_split == split and task == lookup[task][0]]
    job_missing = max(0, job.expected - len(job.trials)) if job.expected is not None else 0
    design_missing = sum(max(0, attempts - len(placed.get(task, ()))) for task in split_tasks)
    missing = max(job_missing, design_missing)
    data = build_summary(records, job=job.name, arm=arm, split=split, suite_sha256=rules.suite_sha256, missing=missing,
                         agent_tree_sha256=as_run["tree_sha256"])
    atomic_write(Path(out), json.dumps(data, indent=1, sort_keys=True) + "\n")
    try:
        entry = provenance.register(run, Path(out), parse_summary(data, "the summary"), fingerprint=job_fingerprint(job),
                            job_path=str(job.folder), agent=as_run, runner=job.runner, digests=digests,
                            coverage_=provenance.coverage(attempts, split_tasks, placed), override=override)
    except BaseException:                              # a summary the ledger doesn't hold counts for nothing, so none is left
        Path(out).unlink(missing_ok=True)
        raise
    return Report(Path(out), job.name, arm, split, len(records), len(placed), Counter(r["void_reason"] for r in records
                                                                                    if r["void"]),
                  missing, job.expected, len(job.trials), attempts, len(split_tasks), job_missing, design_missing,
                  job.unreadable, no_trajectory, len(unjudged_tasks(run, split, lookup) & set(placed)), as_run["source"], override, entry["n"], as_run["tree_sha256"])
