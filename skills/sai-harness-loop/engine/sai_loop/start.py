"""init: make a run's folder, freezing what the loop must never change.

Everything is checked before anything is written, so a refused init writes nothing. The folder must be new or empty and
out of git (a run holds the agent's prompts and the notes about its failures); the frozen folders and files are hashed
where they are, and kept where they are, which is why the run folder may not lie inside one of them.
"""
from __future__ import annotations

import json
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

from . import __version__
import re

from .hashing import file_sha256, manifest_text, sha256_text, symlinks_in, tree_entries
from .refusals import Refusal, readable
from .rules import (
    DEFAULT_ALPHA,
    DEFAULT_ATTEMPTS,
    DEFAULT_CONTROLS_FLOOR,
    DEFAULT_GAIN_ALPHA,
    HISTORY_FILE,
    MAX_ALPHA,
    MAX_CANDIDATES,
    MAX_ROUNDS,
    REQUIRED_SPLITS,
    RULES_FILE,
    SEAL_FILE,
    SPLITS,
    Item,
    Rules,
    TasksItem,
    check_controls_floor,
    check_gain_alpha,
    default_min_judged,
    dump_rules,
    seal_text,
)
from .ledger import LEDGER_FILE, genesis
from .tasks import expected_strings, task_ids
from .workspace import LOG_FILE, atomic_write, copy_agent, git_tracked, now_iso

LOG_HEADER = """\
# Run log

This file is the run's memory: the experimenter reads it so as not to repeat an idea that was dropped. The engine writes
every line, and none holds a task of a held-back split. `sai-loop log` adds a note.

"""


def _bad(name: str, problem: str) -> Refusal:
    return Refusal("bad-input", name=name, problem=problem)


def _within(path: Path, folder: Path) -> bool:
    """Whether `path` is `folder` or lies inside it."""
    return path == folder or folder in path.parents


def _check_budget(rounds: int, candidates: int, stop_after_no_keep: int) -> None:
    if not 1 <= rounds <= MAX_ROUNDS:
        raise _bad("--rounds", f"is {rounds}: give a number from 1 to {MAX_ROUNDS}")
    if not 1 <= candidates <= MAX_CANDIDATES:
        raise _bad("--candidates", f"is {candidates}: give a number from 1 to {MAX_CANDIDATES}, since the more "
                                   "candidates a round measures, the likelier one is kept by chance")
    if not 1 <= stop_after_no_keep <= MAX_ROUNDS:
        raise _bad("--stop-after-no-keep", f"is {stop_after_no_keep}: give a number from 1 to {MAX_ROUNDS}")


ETHOS_SECTIONS = (("Mission", r"mission"), ("Intended behavior", r"intended behaviou?rs?"),
                  ("Failure conditions", r"failure conditions?"), ("Change Scope", r"change scope"))
HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]*(?:\*\*|__)?(.*?)(?:\*\*|__)?[ \t]*:?[ \t]*#*[ \t]*$")


def _check_ethos(ethos: Path | None) -> None:
    """An ETHOS.md the run can be held to: it needs Mission, Intended behavior (or behaviour), Failure conditions and Change Scope
    sections, each with something under it. Compass judges traces against it, the tasks are written from it and the loop is frozen to
    it, so a run without one has nothing to be held to."""
    names = ", ".join(name for name, _ in ETHOS_SECTIONS)
    if ethos is None:
        raise _bad("--ethos", f"is needed: ETHOS.md says what the agent is for and how it should behave, and the run is held to it: "
                              f"write one with {names} sections (examples/deepagents-legal/ETHOS.md is a model)")
    if not ethos.is_file():
        raise _bad("--ethos", f"{ethos} isn't a file: give the ETHOS.md the run is held to")
    try:
        with readable(ethos):
            lines = ethos.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError:
        raise _bad("--ethos", f"{ethos.name} isn't UTF-8 text: Compass reads it as UTF-8") from None
    bodies: dict[str, int] = {}
    heading = None
    for line in lines:
        found = HEADING.match(line)
        if found:
            heading = next((name for name, pattern in ETHOS_SECTIONS if re.fullmatch(pattern, found.group(1).strip().lower())), None)
            if heading:
                bodies.setdefault(heading, 0)
        elif heading and line.strip():
            bodies[heading] += 1
    missing = [name for name, _ in ETHOS_SECTIONS if name not in bodies]
    if missing:
        raise _bad("--ethos", f"{ethos.name} has no {', '.join(missing)} section: an ETHOS.md has {names}, each a heading with "
                              "something under it")
    empty = [name for name, _ in ETHOS_SECTIONS if not bodies[name]]
    if empty:
        raise _bad("--ethos", f"{ethos.name} has nothing under {', '.join(empty)}: write what the section says, or the run has "
                              "nothing to be held to")


def _check_keep(alpha: float, min_judged: int | None, test_tasks: int) -> int:
    """The keep rule's two numbers: alpha, and the least number of judged tasks a compare needs (its default is 10, or half of
    the test tasks where there are fewer than 20); the minimum that is used."""
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 < alpha <= MAX_ALPHA:
        raise _bad("--alpha", f"is {alpha}: give a number above 0 and at most {MAX_ALPHA}, the level at which a drop in a task or a "
                              f"check blocks a KEEP ({DEFAULT_ALPHA} by default)")
    if min_judged is None:
        return default_min_judged(test_tasks)
    if isinstance(min_judged, bool) or not isinstance(min_judged, int) or not 1 <= min_judged <= test_tasks:
        raise _bad("--min-judged-tasks", f"is {min_judged}: give a whole number from 1 to the {test_tasks} test tasks, the "
                                         "judged tasks a compare needs before it gives a verdict")
    return min_judged


def _check_attempts(attempts: Mapping[str, int], splits: Mapping[str, Path]) -> dict[str, int]:
    for split, number in attempts.items():
        if split not in splits:
            raise _bad("--attempts", f"names {split}, which this run has no tasks for: drop it, or give --tasks "
                                     f"{split}=<folder>")
        if not isinstance(number, int) or isinstance(number, bool) or number < 1:
            raise _bad("--attempts", f"{split} is {number}: give a whole number of at least 1")
    return {split: attempts.get(split, DEFAULT_ATTEMPTS[split]) for split in splits}


def _check_suites(suites: Sequence[Path]) -> None:
    """Each file is one the export wrote, and none is given twice."""
    seen: set[str] = set()
    for suite in suites:
        real = os.path.realpath(suite)
        if real in seen:
            raise _bad("--suite", f"{suite.name} is given twice: give each suite file once")
        seen.add(real)
        _check_suite(suite)


def _check_suite(suite: Path) -> None:
    if not suite.is_file():
        raise _bad("--suite", f"{suite} isn't a file: give the suite.json your export wrote")
    try:
        with readable(suite):
            data = json.loads(suite.read_text(encoding="utf-8-sig"))
    except (ValueError, UnicodeDecodeError):
        raise _bad("--suite", f"{suite.name} isn't JSON: export the suite again") from None
    if not isinstance(data, dict):
        raise _bad("--suite", f"{suite.name} isn't a JSON object: references/contracts.md says what a suite holds")


def _check_tasks(splits: Mapping[str, Path]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for split, folder in splits.items():
        if not folder.is_dir() or not (ids := task_ids(folder)):
            raise Refusal("no-tasks", path=folder)
        links = symlinks_in(folder)                         # a link is hashed by its target, never followed: what is behind it may change
        if links:
            raise Refusal("symlink", path=folder, where=links[0])
        for task in ids:
            expected_strings(folder, task)                  # refuses a file that isn't JSON
        found[split] = ids
    names = list(splits)
    for number, first in enumerate(names):
        for second in names[number + 1:]:
            one, two = Path(os.path.realpath(splits[first])), Path(os.path.realpath(splits[second]))
            if _within(one, two) or _within(two, one):
                raise Refusal("split-overlap", what=f"the {first} and {second} folders are the same, or one is inside "
                                                    "the other")
            shared = sorted(set(found[first]) & set(found[second]))
            if shared:
                raise Refusal("split-overlap", what=f"the task {shared[0]} is in both {first} and {second}")
    return found


def _check_agent(agent: Path) -> None:
    if not agent.is_dir():
        raise _bad("--agent", f"{agent} isn't a folder: give the agent's folder (agent.yaml, skills/, …)")
    links = symlinks_in(agent)
    if links:
        raise Refusal("symlink", path=agent, where=links[0])


def init_run(run: Path, *, suite: Path | Sequence[Path], tasks: Mapping[str, Path], agent: Path, ethos: Path | None = None,
             rounds: int = 6, candidates: int = 2, stop_after_no_keep: int = 2,
             attempts: Mapping[str, int] | None = None, alpha: float = DEFAULT_ALPHA,
             min_judged_tasks: int | None = None, gain_alpha: float = DEFAULT_GAIN_ALPHA,
             controls_floor: float = DEFAULT_CONTROLS_FLOOR) -> Rules:
    """Make the run's folder; the Rules it wrote. `suite` is the suite.json of each export: one file, or one for each split."""
    run = Path(os.path.abspath(run))
    suites = [Path(os.path.abspath(item)) for item in ([suite] if isinstance(suite, (str, os.PathLike)) else suite)]
    agent = Path(os.path.abspath(agent))
    ethos = Path(os.path.abspath(ethos)) if ethos is not None else None
    splits = {split: Path(os.path.abspath(tasks[split])) for split in SPLITS if split in tasks}
    if any(split not in splits for split in REQUIRED_SPLITS) or set(tasks) - set(SPLITS):
        raise Refusal("bad-tasks", problem="lacks dev or test, or names a split that isn't one")
    _check_budget(rounds, candidates, stop_after_no_keep)
    attempts_by_split = _check_attempts(attempts or {}, splits)
    _check_suites(suites)
    _check_ethos(ethos)
    _check_agent(agent)
    ids = _check_tasks(splits)
    min_judged = _check_keep(alpha, min_judged_tasks, len(ids["test"]))
    gain = check_gain_alpha(gain_alpha)
    floor = check_controls_floor(controls_floor)
    for what, folder in (("the agent folder", agent), *((f"the {split} tasks", path) for split, path in splits.items())):
        if _within(Path(os.path.realpath(run)), Path(os.path.realpath(folder))):
            raise Refusal("run-inside", path=run, what=what)
    if run.exists() and (not run.is_dir() or any(run.iterdir())):
        raise Refusal("folder-not-empty", path=run)
    if git_tracked(run):
        raise Refusal("folder-tracked", path=run)

    agent_entries = tree_entries(agent)
    task_entries = {split: tree_entries(folder) for split, folder in splits.items()}
    created = not run.exists()
    try:
        run.mkdir(parents=True, exist_ok=True)
        copy_agent(agent, run / "round-0" / "agent")
        agent_record = manifest_text(agent_entries)
        if manifest_text(tree_entries(run / "round-0" / "agent")) != agent_record:
            raise _bad(str(agent), "changed while init copied it: stop what writes there, then run init again")
        atomic_write(run / "frozen" / "agent.tsv", agent_record)
        task_items: dict[str, TasksItem] = {}
        for split, folder in splits.items():
            record = manifest_text(task_entries[split])
            atomic_write(run / "frozen" / f"tasks-{split}.tsv", record)
            task_items[split] = TasksItem(str(folder), sha256_text(record), len(ids[split]))
        rules = Rules(
            created=now_iso(), engine=__version__,
            suites=tuple(Item(str(item), file_sha256(item)) for item in suites),
            ethos=Item(str(ethos), file_sha256(ethos)) if ethos is not None else None,
            agent=Item(str(agent), sha256_text(agent_record)), tasks=task_items,
            rounds=rounds, candidates=candidates, stop_after_no_keep=stop_after_no_keep, attempts=attempts_by_split,
            alpha=float(alpha), gain_alpha=gain, min_judged_tasks=min_judged, controls_floor=floor)
        seal = seal_text(rules)
        atomic_write(run / "frozen" / SEAL_FILE, seal)
        atomic_write(run / "frozen" / HISTORY_FILE, json.dumps(
            {"n": 0, "at": rules.created, "reason": "init", "before_sha256": None, "after_sha256": sha256_text(seal),
             "change_scope": {}, "surfaces": {}, "gain_alpha": {}}) + "\n")
        atomic_write(run / RULES_FILE, dump_rules(rules))
        atomic_write(run / LEDGER_FILE, genesis(rules.created, rules_sha256=sha256_text(seal), suite_sha256=rules.suite_sha256))
        attempts_text = ", ".join(f"{split} {number}" for split, number in attempts_by_split.items())
        atomic_write(run / LOG_FILE, LOG_HEADER + f"- {now_iso()} [round 0] init: {rounds} rounds, {candidates} "
                     f"candidates a round, stop after {stop_after_no_keep} rounds without a keep; attempts per task: "
                     f"{attempts_text}\n")
    except BaseException:
        if created:
            shutil.rmtree(run, ignore_errors=True)
        raise
    return rules
