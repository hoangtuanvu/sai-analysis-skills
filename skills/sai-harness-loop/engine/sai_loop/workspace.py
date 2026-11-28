"""The run's folder: where each round's files are, atomic writes, the run's log, and the check that git won't track a run.

    <run>/rules.yaml           what the run fixed (rules.py)
    <run>/LOG.md               the run's memory, one line a step, which the experimenter reads
    <run>/frozen/              the manifests that hashes in rules.yaml were taken of
    <run>/round-N/agent/       the agent under study in round N; rounds are numbered from 0, which starts from the baseline,
                               and the last accept leaves the final agent in round-<rounds>/agent/
    <run>/round-N/candidates/<name>/{card.yaml,agent/,scan.json}
    <run>/round-N/compare-<name>.{json,md}, <run>/round-N/decision.json
    <run>/holdout.json         the holdout's single read
    <run>/frozen/rescope.pending.json   a rescope's journal: there only while a rescope is under way, or stopped part-way
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import unicodedata
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

from .hashing import file_sha256, ignored, sha256_text
from .protect import guard_texts
from .refusals import Refusal
from .rules import HISTORY_FILE, RULES_FILE, SEAL_FILE, Rules, load_rules

LOG_FILE = "LOG.md"
MAX_NOTE = 1000


def now_iso() -> str:
    """Now in UTC, as 2099-06-01T12:00:00Z; SAI_LOOP_NOW stands in for it in tests."""
    given = os.environ.get("SAI_LOOP_NOW")
    return given if given else datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write(path: Path, text: str) -> None:
    """Write `text` to `path` through a temp file in the same folder, then a rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def append_line(path: Path, line: str) -> None:
    """Append one line to a text file (LOG.md): the run's memory only grows."""
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


GIT_TIMEOUT = 20


class _GitCannotAnswer(Exception):
    """git did not answer: it timed out, can't be run, or exited with an error."""


def _git(folder: Path, *args: str) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True, timeout=GIT_TIMEOUT,
                              check=False)
    except subprocess.TimeoutExpired:
        raise _GitCannotAnswer(f"git timed out after {GIT_TIMEOUT:g} s") from None
    except OSError:
        raise _GitCannotAnswer("git isn't installed or can't be run") from None


def _said(done: subprocess.CompletedProcess) -> str:
    line = (done.stderr.strip().splitlines() or [""])[0][:100]
    return f"git exited {done.returncode}" + (f": {line}" if line else "")


def _answer(folder: Path, *args: str, ok: tuple[int, ...]) -> subprocess.CompletedProcess:
    """git's answer, which must exit with one of `ok`: any other exit (128 is git's fatal error, as for "dubious
    ownership") is no answer."""
    done = _git(folder, *args)
    if done.returncode not in ok:
        raise _GitCannotAnswer(_said(done))
    return done


def _repository_above(path: Path) -> bool:
    """Whether a .git (a folder, or the file of a worktree) is in `path` or a folder above it."""
    return any((folder / ".git").exists() for folder in (path, *path.parents))


def git_tracked(path: Path) -> bool:
    """Whether git would track `path`: inside a work tree and not ignored (as a file or as a folder). It fails closed: where
    a .git is at or above `path` and git can't answer, the answer is a refusal (git-unknown), never "no". Where no repository
    is above `path`, there is nothing to track it."""
    path = Path(os.path.abspath(path))
    probe = path
    while not probe.exists():
        probe = probe.parent
    if not probe.is_dir():
        probe = probe.parent
    in_repository = _repository_above(path)
    try:
        inside = _git(probe, "rev-parse", "--is-inside-work-tree")
        if inside.returncode != 0 or inside.stdout.strip() not in ("true", "false"):
            if in_repository:
                raise _GitCannotAnswer(_said(inside) if inside.returncode else "git didn't say whether this is a work tree")
            return False                                  # no repository: git said so
        if inside.stdout.strip() != "true":
            return False                                  # inside a .git folder itself, which is no work tree
        for form in (str(path), str(path) + os.sep):
            if _answer(probe, "check-ignore", "-q", form, ok=(0, 1)).returncode == 0:
                return False
        return True
    except _GitCannotAnswer as exc:
        if in_repository:
            raise Refusal("git-unknown", path=path, why=str(exc)) from None
        return False


# A rescope changes three files together: the rules, their seal and the seal's history. A process that stopped between two of them
# (a kill, a Ctrl-C, a full disk) would leave a seal that isn't the rules' own, which verify-frozen names as a change made by hand
# and nothing seals over: a run nobody could repair. So the step is journaled. Its journal, frozen/rescope.pending.json, is
# written whole (atomically) before any of the three files changes, and holds for each its new text and the sha256 of the text it
# replaces, with the line the step adds to LOG.md. The step then writes the files, the line, and takes the journal away. Opening
# a run (Run.open, which every command does) finishes a journal it finds, from what it holds, and refuses where a file is
# neither as the step found it nor as it leaves it, since someone changed it in between. The journal is the person's own step
# going on: it is no defence against one who can write into the run's folder, which is why the experimenter is kept out of it
# (`sai-loop brief`).
JOURNAL_FILE = "rescope.pending.json"
JOURNAL_SCHEMA = "sai-loop/journal/1"
JOURNALED = (RULES_FILE, f"frozen/{SEAL_FILE}", f"frozen/{HISTORY_FILE}")


def _stopped(why: str) -> Refusal:
    return Refusal("rescope-interrupted", why=why)


def _sha_or_none(path: Path) -> str | None:
    return file_sha256(path) if path.is_file() else None


def _read_journal(path: Path) -> dict:
    try:
        journal = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise _stopped("its journal can't be read") from None
    files = journal.get("files") if isinstance(journal, dict) else None
    sound = (isinstance(files, dict) and set(files) == set(JOURNALED) and journal.get("schema") == JOURNAL_SCHEMA
             and isinstance(journal.get("log"), str) and isinstance(journal.get("round"), int)
             and all(isinstance(item, dict) and isinstance(item.get("text"), str)
                     and isinstance(item.get("before_sha256"), str | None) for item in files.values()))
    if not sound:
        raise _stopped("its journal can't be read: it is not one sai-loop wrote")
    return journal


def finish_journal(root: Path, *, resumed: bool = True) -> None:
    """Carry out the journal a rescope left in `root`, if there is one: write each file that is still as the step found it,
    leave one that is as it leaves it, refuse one that is neither (nothing is written then), add the step's line to LOG.md
    where it isn't there, and take the journal away. `resumed` says the step had stopped, which LOG.md also says."""
    path = root / "frozen" / JOURNAL_FILE
    if not path.is_file():
        return
    journal = _read_journal(path)
    files = journal["files"]
    pending = []
    for relative in JOURNALED:
        current = _sha_or_none(root / relative)
        if current == sha256_text(files[relative]["text"]):
            continue
        if current != files[relative]["before_sha256"]:
            raise _stopped(f"{relative} is neither as the rescope found it nor as it leaves it")
        pending.append(relative)
    for relative in pending:
        atomic_write(root / relative, files[relative]["text"])
    log = root / LOG_FILE
    if journal["log"] not in (log.read_text(encoding="utf-8").splitlines() if log.is_file() else []):
        append_line(log, journal["log"])
    if resumed:
        append_line(log, f"- {now_iso()} [round {journal['round']}] rescope finished after it stopped part-way")
    path.unlink()


def copy_agent(source: Path, target: Path) -> None:
    """Copy an agent folder, leaving out what a hash leaves out; symlinks stay as links."""
    shutil.copytree(source, target, symlinks=True,
                    ignore=lambda _folder, names: [name for name in names if ignored(name)])


def check_text(text: object, what: str, most: int = MAX_NOTE) -> str:
    """A text the engine keeps, trimmed: one line of plain text, at most `most` characters."""
    if not isinstance(text, str) or not text.strip():
        raise Refusal("text", what=what, problem="is empty", most=most)
    value = text.strip()
    if any(unicodedata.category(ch)[0] == "C" for ch in value):
        raise Refusal("text", what=what, problem="isn't one line of plain text", most=most)
    if len(value) > most:
        raise Refusal("text", what=what, problem=f"is {len(value)} characters long", most=most)
    return value


MAX_REASON = 600
MAX_ROLE = 120


def checked_role(text: str | None) -> str | None:
    """The role of the person who took one of the person's steps (--by): one plain line, recorded in the record of the step.
    A role such as "agent owner", never a name; None where none was given."""
    return None if text is None else check_text(text, "--by", MAX_ROLE)


def required_role(text: str | None, why: str = "") -> str:
    """The role of the person who takes one of the person's steps (--by), which such a step needs: one plain line, recorded in the
    record of the step. A role such as "agent owner", never a name. A step without one is refused; `why` says when it is needed
    where that is not always ("with --again")."""
    if text is None:
        raise Refusal("bad-input", name="--by", problem=f"is needed{' ' + why if why else ''}: give the role of the person taking "
                                                         "this step, such as 'agent owner', which the record keeps (a role, never "
                                                         "a name)")
    return check_text(text, "--by", MAX_ROLE)


def checked_reason(run: "Run", text: str | None, what: str) -> str | None:
    """A reason a person gives for a step that needs one (--again, --early, --by-judgement): one plain line that holds nothing
    of a held-back task; None where none was given."""
    if text is None:
        return None
    reason = check_text(text, what, MAX_REASON)
    guard_texts(run.rules, {what: reason})
    return reason


class Run:
    """An opened run: its folder and its rules."""

    def __init__(self, root: Path, rules: Rules) -> None:
        self.root = root
        self.rules = rules

    @classmethod
    def open(cls, folder: Path) -> Run:
        root = Path(os.path.abspath(folder))
        finish_journal(root)                         # a rescope that stopped part-way is finished before anything reads the rules
        return cls(root, load_rules(root))

    def round_dir(self, number: int) -> Path:
        return self.root / f"round-{number}"

    def agent_dir(self, number: int) -> Path:
        return self.round_dir(number) / "agent"

    def candidate_dir(self, number: int, name: str) -> Path:
        return self.round_dir(number) / "candidates" / name

    def require_round(self, number: int, *, last: int | None = None) -> None:
        """Refuse a round the run doesn't have: rounds are numbered from 0 to rounds - 1 (`last` says otherwise)."""
        last = self.rules.rounds - 1 if last is None else last
        if not 0 <= number <= last:
            raise Refusal("bad-input", name="--round", problem=f"is {number}: this run has rounds 0 to {last}")

    def require_open(self, number: int) -> None:
        """Refuse work in a round that was closed: its files are the record of what was decided."""
        decision = self.decision(number)
        if decision is not None:
            raise Refusal("round-closed", round=number, outcome=decision.get("outcome", "decided"), following=number + 1)

    def decision(self, number: int) -> dict | None:
        """round-N/decision.json, which closes round N; None while the round is open."""
        path = self.round_dir(number) / "decision.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def final_report(self) -> dict | None:
        """final.json, the latest holdout report; None before one was written."""
        path = self.root / "final.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    @property
    def log_path(self) -> Path:
        return self.root / LOG_FILE

    def log_line(self, number: int, text: str) -> str:
        """A line of LOG.md: the time, the round and what happened."""
        return f"- {now_iso()} [round {number}] {text}"

    def log(self, number: int, text: str) -> None:
        """Append one line to LOG.md."""
        append_line(self.log_path, self.log_line(number, text))

    def change_together(self, files: Mapping[str, str], number: int, text: str) -> None:
        """Change the rules, their seal and its history as one step (a rescope), and say so in LOG.md: the step is journaled
        first, so that one that stops part-way is finished by the next command that opens the run."""
        if set(files) != set(JOURNALED):
            raise ValueError(f"a rescope changes {', '.join(JOURNALED)} and no other file")
        journal = {"schema": JOURNAL_SCHEMA, "round": number, "log": self.log_line(number, text),
                   "files": {relative: {"before_sha256": _sha_or_none(self.root / relative), "text": files[relative]}
                             for relative in JOURNALED}}
        atomic_write(self.root / "frozen" / JOURNAL_FILE, json.dumps(journal, indent=1) + "\n")
        finish_journal(self.root, resumed=False)
