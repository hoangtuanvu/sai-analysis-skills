"""verify-frozen: the anti-Goodhart boundary.

The tasks, their verifiers, the suite, the ethos and the baseline agent never change during a run, and neither does an agent
a round accepted. This module recomputes each hash rules.yaml (and each decision) holds, and names what changed: the item,
and for a folder the files, from the manifest kept in frozen/. It never shows a file's content.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from . import ledger
from .hashing import file_sha256, manifest_text, sha256_text, tree_entries
from .refusals import Refusal
from .rules import HISTORY_FILE, SEAL_FILE, sealed
from .workspace import Run

LISTED = 20


@dataclass(frozen=True)
class Frozen:
    """One thing a run froze: its name here, where it is, its hash, and (for a folder) the manifest it was hashed from."""
    item: str
    path: Path
    sha256: str
    record: Path | None = None


@dataclass
class Checked:
    item: str
    state: str                                  # ok | changed | missing
    files: list[str] = field(default_factory=list)
    note: str = ""
    path: str = ""

    def line(self) -> str:
        if self.state == "ok":
            return f"ok      {self.item}"
        what = f"{self.state} {self.item}"
        if self.state == "missing":
            return f"{what}: nothing at {self.path}"
        shown = self.files[:LISTED]
        if len(self.files) > LISTED:
            shown.append(f"and {len(self.files) - LISTED} more")
        detail = "; ".join(shown)
        return what + (f" ({self.note})" if self.note else "") + (f": {detail}" if detail else "")


def frozen_items(run: Run) -> list[Frozen]:
    """What the run froze, in the order verify-frozen lists it."""
    rules = run.rules
    items = [Frozen("suite" if len(rules.suites) == 1 else f"suite[{number}]", Path(entry.path), entry.sha256)
             for number, entry in enumerate(rules.suites, 1)]
    if rules.ethos is not None:
        items.append(Frozen("ethos", Path(rules.ethos.path), rules.ethos.sha256))
    for split, entry in rules.tasks.items():
        items.append(Frozen(f"tasks.{split}", Path(entry.path), entry.sha256, run.root / "frozen" / f"tasks-{split}.tsv"))
    items.append(Frozen("agent", run.agent_dir(0), rules.agent.sha256, run.root / "frozen" / "agent.tsv"))
    for number in range(rules.rounds):                       # a round's decision names the agent it carried on
        decision = run.decision(number)
        if decision and decision.get("next_agent_tree_sha256"):
            items.append(Frozen(f"round-{number + 1}.agent", run.agent_dir(number + 1),
                                decision["next_agent_tree_sha256"], run.root / "frozen" / f"round-{number + 1}-agent.tsv"))
    return items


def _diff(old: dict[str, str], new: dict[str, str]) -> list[str]:
    files = [f"modified {rel}" for rel in sorted(old.keys() & new.keys()) if old[rel] != new[rel]]
    files += [f"added {rel}" for rel in sorted(new.keys() - old.keys())]
    files += [f"removed {rel}" for rel in sorted(old.keys() - new.keys())]
    return files


def _parse_record(text: str) -> dict[str, str]:
    pairs = (line.split("\t") for line in text.splitlines() if line)
    return dict(pairs)


def _check_one(entry: Frozen) -> Checked:
    path = entry.path
    if not path.exists():
        return Checked(entry.item, "missing", path=str(path))
    if entry.record is None:
        return Checked(entry.item, "ok" if file_sha256(path) == entry.sha256 else "changed")
    entries = tree_entries(path)
    if sha256_text(manifest_text(entries)) == entry.sha256:
        return Checked(entry.item, "ok")
    record = entry.record.read_text(encoding="utf-8") if entry.record.is_file() else None
    if record is None or sha256_text(record) != entry.sha256:
        return Checked(entry.item, "changed", note=f"its record in frozen/{entry.record.name} is not what was frozen "
                                                   "either, so the files can't be named")
    return Checked(entry.item, "changed", files=_diff(_parse_record(record), dict(entries)))


def _dotted_diff(old: object, new: object, prefix: str = "") -> list[str]:
    """The names of the fields in which two documents differ: `attempts.test`, `keep_split`."""
    if isinstance(old, dict) and isinstance(new, dict):
        names: list[str] = []
        for key in sorted(old.keys() | new.keys()):
            names += _dotted_diff(old.get(key), new.get(key), f"{prefix}{key}.")
        return names
    return [] if old == new else [prefix.removesuffix(".")]


def read_history(run: Run) -> list[dict]:
    """frozen/rules-history.jsonl: one entry for each version of the rules. OSError where it is not there, ValueError where it
    can't be read."""
    lines = (run.root / "frozen" / HISTORY_FILE).read_text(encoding="utf-8").splitlines()
    entries = [json.loads(line) for line in lines if line.strip()]
    if not entries or not all(isinstance(entry, dict) for entry in entries):
        raise ValueError("no entries")
    return entries


def _history_problem(run: Run, sealed_sha: str) -> str | None:
    """What is wrong with the history, or None: each entry follows the one before, and the last is the seal."""
    name = f"frozen/{HISTORY_FILE}"
    try:
        entries = read_history(run)
    except OSError:
        return f"its history in {name} is not there"
    except ValueError:
        return f"its history in {name} can't be read"
    for number, entry in enumerate(entries):
        if entry.get("n") != number or entry.get("before_sha256") != (entries[number - 1].get("after_sha256") if number else None):
            return f"its history in {name} is broken at entry {number}"
    if entries[-1].get("after_sha256") != sealed_sha:
        return f"frozen/{SEAL_FILE} is not the one its history ends with: the rules were changed without `rescope`"
    return None


def _check_rules(run: Run) -> Checked:
    """rules.yaml is what init sealed, or what the last `rescope` did: the same as frozen/rules.json, which its history ends with."""
    record = run.root / "frozen" / SEAL_FILE
    try:
        text = record.read_text(encoding="utf-8")
        old = json.loads(text)
    except OSError:
        return Checked("rules", "changed", note=f"its record in frozen/{SEAL_FILE} is not there, so the fields can't be named")
    except ValueError:
        return Checked("rules", "changed", note=f"its record in frozen/{SEAL_FILE} can't be read, so the fields can't be named")
    new = json.loads(json.dumps(sealed(run.rules)))
    if old != new:
        return Checked("rules", "changed", files=_dotted_diff(old, new))
    problem = _history_problem(run, sha256_text(text))
    return Checked("rules", "changed", note=problem) if problem else Checked("rules", "ok")


def require_sealed_rules(run: Run) -> None:
    """Refuse where the rules were changed other than by `rescope`: a card, a measurement or a decision under rules nobody
    sealed can't be trusted. Cheap: it hashes nothing in the tasks."""
    if _check_rules(run).state != "ok":
        raise Refusal("frozen-changed", what="rules (changed)")


def _check_ledger(run: Run) -> Checked:
    """The ledger is there, is one chain, and holds every head a decision recorded (one cut short is found by that)."""
    problem = ledger.problem(run)
    if problem == "missing":
        return Checked("ledger", "missing", path=str(run.root / ledger.LEDGER_FILE))
    if problem is not None:
        return Checked("ledger", "changed", note=problem)
    known = ledger.hashes(run)
    for number in range(run.rules.rounds):
        decision = run.decision(number)
        if decision and decision.get("ledger_head_sha256") and decision["ledger_head_sha256"] not in known:
            return Checked("ledger", "changed", note=f"round {number}'s decision names a ledger head that is not in it: the ledger "
                                                     "was cut short")
    return Checked("ledger", "ok")


def check_frozen(run: Run) -> list[Checked]:
    """Every frozen item, checked."""
    return [_check_rules(run), *(_check_one(entry) for entry in frozen_items(run)), _check_ledger(run)]


def require_frozen(run: Run) -> None:
    """Refuse where anything frozen changed: the work after it can't be trusted."""
    broken = [checked for checked in check_frozen(run) if checked.state != "ok"]
    if broken:
        names = ", ".join(f"{checked.item} ({checked.state})" for checked in broken)
        raise Refusal("frozen-changed", what=names)
