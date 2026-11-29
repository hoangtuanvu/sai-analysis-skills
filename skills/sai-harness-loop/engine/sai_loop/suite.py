"""What the run's suite says about its tasks: the names each has, and which of them no deterministic check judges.

A case of the Harbor export's suite (sai-evalset/harbor-suite/1) carries `behavior_unchecked: true` where the expected
behaviour (abstain, clarify, refuse, refer) has no typed check: a confident wrong reply passes it. Such a task is unjudged: it
may not decide a KEEP, and compare leaves it out of every count and says so.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from .harbor import HarborJob, HarborTrial
from .protect import read_suites, suite_cases, suite_groups
from .refusals import Refusal
from .tasks import task_ids
from .workspace import Run

UNCHECKED = "behavior_unchecked"


def task_lookup(run: Run) -> dict[str, tuple[str, str]]:
    """Every name a task has -> (its id, its split): the folder names of the run's tasks, and the names the suite gives them."""
    ids: dict[str, tuple[str, str]] = {}
    for split, entry in run.rules.tasks.items():
        folder = Path(entry.path)
        if not folder.is_dir():
            raise Refusal("frozen-changed", what=f"tasks.{split} (nothing at {folder})")
        ids.update({task: (task, split) for task in task_ids(folder)})
    found = dict(ids)
    for doc in read_suites(run.rules):
        for group in suite_groups(doc):
            canonical = next((name for name in sorted(group) if name in ids), None)
            if canonical is not None:
                for name in group:
                    found.setdefault(name, ids[canonical])
    return found


def unjudged_tasks(run: Run, split: str, lookup: dict[str, tuple[str, str]] | None = None) -> frozenset[str]:
    """The ids of the split's tasks whose suite case is flagged `behavior_unchecked: true` (only a true flag counts)."""
    lookup = task_lookup(run) if lookup is None else lookup
    flagged: set[str] = set()
    for doc in read_suites(run.rules):
        for names, case in suite_cases(doc):
            if case is not None and case.get(UNCHECKED) is True:
                flagged |= {lookup[name][0] for name in names if name in lookup and lookup[name][1] == split}
    return frozenset(flagged)


def judged_count(run: Run, split: str) -> int:
    """How many of the split's tasks some deterministic check judges: its tasks less those flagged unchecked. Refusal (frozen-changed,
    unreadable) where the tasks folder or a suite file the run froze can't be read: the count is the run's own or there is none, and
    never the number of tasks sealed at `init` in its place, which would state a power the run has not measured."""
    tasks = set(task_ids(Path(run.rules.tasks[split].path)))
    return len(tasks - unjudged_tasks(run, split))


def place_trials(run: Run, job: HarborJob, split: str, lookup: dict[str, tuple[str, str]] | None = None
                 ) -> dict[str, list[HarborTrial]]:
    """A job's trials by the run's task they are of; Refusal where one is of a task outside `split` (of another split, or one the
    run doesn't know), so that a job is run for each split and nothing of another split is read by mistake."""
    lookup = task_lookup(run) if lookup is None else lookup
    placed: dict[str, list[HarborTrial]] = defaultdict(list)
    outside: Counter = Counter()
    for trial in job.trials:
        found = next((lookup[name] for name in trial.names if name in lookup), None)
        if found is None:
            outside["the run doesn't know"] += 1
        elif found[1] != split:
            outside[f"of the {found[1]} split"] += 1
        else:
            placed[found[0]].append(trial)
    if outside:
        detail = ", ".join(f"{count} {what}" for what, count in outside.items())
        raise Refusal("bad-input", name=str(job.folder), problem=f"holds trials of tasks outside the {split} split ({detail}): "
                                                                 "run one job for each split, with only that split's tasks")
    return placed
