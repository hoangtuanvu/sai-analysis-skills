"""Where a run's files are: one folder, RUN_DIR, with everything the live runner and the two engines make in it.

    <run>/eval-set/       the sai-eval-set workspace the walkthrough builds (set.json, plan.yaml, labels, release/vN/harbor/...)
    <run>/returned/       the sheets the made-up experts "returned" (examples/legal-agent/fill_sheets.py plays them)
    <run>/adjudicated/    the adjudicator's sheet
    <run>/loop/           the sai-loop run folder: rules.yaml, frozen/, round-N/, ledger.jsonl
    <run>/jobs/           Harbor's job folders: control-<oracle|nop>-<split> and <arm>-<split>
    <run>/summaries/      the summaries `sai-loop summarize` wrote: control-<oracle|nop>-<split>.json and <arm>-<split>.json
    <run>/prepare.log     what `prepare` ran and what the commands said
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .errors import Refusal

SPLITS = ("dev", "test", "holdout")


@dataclass(frozen=True)
class RunLayout:
    root: Path

    @property
    def eval_set(self) -> Path:
        return self.root / "eval-set"

    @property
    def returned(self) -> Path:
        return self.root / "returned"

    @property
    def adjudicated(self) -> Path:
        return self.root / "adjudicated"

    @property
    def loop(self) -> Path:
        return self.root / "loop"

    @property
    def jobs(self) -> Path:
        return self.root / "jobs"

    @property
    def summaries(self) -> Path:
        return self.root / "summaries"

    @property
    def prepare_log(self) -> Path:
        return self.root / "prepare.log"

    @property
    def rules_json(self) -> Path:
        """The sealed rules sai-loop init wrote (frozen/rules.json): the tasks' folders and the attempts of each split."""
        return self.loop / "frozen" / "rules.json"

    def require_prepared(self) -> None:
        if not self.rules_json.is_file() or not (self.loop / "rules.yaml").is_file():
            raise Refusal(f"no prepared run in {self.root}: run `python -m live prepare` first")



GIT_TIMEOUT = 20


class _GitCannotAnswer(Exception):
    """git did not answer: it timed out, cannot be run, or exited with an error."""


def _git(folder: Path, *args: str) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True, timeout=GIT_TIMEOUT, check=False)
    except subprocess.TimeoutExpired:
        raise _GitCannotAnswer(f"git timed out after {GIT_TIMEOUT} s") from None
    except OSError:
        raise _GitCannotAnswer("git is not installed or cannot be run") from None


def ensure_untracked(path: Path) -> None:
    """Refusal where git would track `path` (inside a work tree and not ignored): a run holds the agent's prompts and the notes on
    its failures. It fails closed: where a .git is at or above the path and git cannot answer, that is a refusal, never a yes."""
    path = Path(os.path.realpath(path))  # where the folder really is: a link cannot hide a work tree from git
    probe = path
    while not probe.exists():
        probe = probe.parent
    if not probe.is_dir():
        probe = probe.parent
    in_repository = any((folder / ".git").exists() for folder in (probe, *probe.parents))
    try:
        inside = _git(probe, "rev-parse", "--is-inside-work-tree")
        if inside.returncode != 0 or inside.stdout.strip() not in ("true", "false"):
            if in_repository:
                raise _GitCannotAnswer(f"git exited {inside.returncode}")
            return  # no repository above the path
        if inside.stdout.strip() != "true":
            return  # inside a .git folder itself, which is no work tree
        for form in (str(path), str(path) + os.sep):
            ignored = _git(probe, "check-ignore", "-q", form)
            if ignored.returncode not in (0, 1):
                raise _GitCannotAnswer(f"git exited {ignored.returncode}")
            if ignored.returncode == 0:
                return
    except _GitCannotAnswer as why:
        if in_repository:
            raise Refusal(f"cannot tell whether git would track {path} ({why}): a run folder must be outside any repository or ignored "
                          "by one, so choose another RUN_DIR") from None
        return
    raise Refusal(f"git would track {path}: a run holds the agent's prompts and the notes on its failures, so it belongs outside the "
                  "repository or in an ignored folder: set RUN_DIR in the settings file")


MARKER = ".live-run"  # prepare's first file in a run folder: the runner offers to delete only what it made


def is_a_run(root: Path) -> bool:
    """Whether a folder is a run of this runner: prepare marked it, or the loop in it has sealed its rules."""
    return (root / MARKER).is_file() or (root / "loop" / "frozen" / "rules.json").is_file()


def delete_advice(layout: RunLayout, path: Path) -> str:
    """"Delete it", with the command only for a path inside a run of this runner. RUN_DIR is a setting, and a setting can be wrong
    (RUN_DIR=~): the runner never hands out `rm -rf` for a folder it did not make."""
    root = Path(os.path.realpath(layout.root))
    inside = Path(os.path.realpath(path))
    if is_a_run(layout.root) and (inside == root or root in inside.parents):
        return f"delete it (rm -rf '{path}')"
    return "delete it yourself, after checking what is in it"


def ensure_new_run(layout: RunLayout) -> None:
    """Refusal where the run's folder has anything in it: prepare starts a new run (sai-loop init wants a new or empty folder too)."""
    root = layout.root
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        if is_a_run(root):
            raise Refusal(f"{root} holds a run already: prepare starts a new one. Set RUN_DIR in the settings file to another folder, "
                          f"or {delete_advice(layout, root)} to start again")
        raise Refusal(f"{root} is not empty and is not a run of this runner (it has no run marker), so it is left alone: set RUN_DIR in the "
                      "settings file to a folder that is new or empty")
