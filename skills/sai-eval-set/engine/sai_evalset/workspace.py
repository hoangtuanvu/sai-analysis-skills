"""The workspace: one eval set's folder, and set.json, its record.

set.json pins every source the set was made from (its path, size and sha256 when it was added) and every file the engine
wrote (its sha256). So a source that changes, or an engine file someone edits, is caught rather than read. Every write is
atomic: a temp file in the same folder, then a rename. An eval set holds masked text from a team's own logs and question
sets, so init refuses a folder that git would track.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import unicodedata
from collections.abc import Collection, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import NamedTuple
from zoneinfo import ZoneInfo

from . import __version__
from .limits import MAX_LABEL
from .masking import Masker
from .model import Plan, load_yaml, validate_plan
from .packs import PACKS, Pack, get_pack
from .privacy import find
from .read import HashingReader
from .refusals import Refusal
from .rules import Problem

SET_FILE = "set.json"
SCHEMA = 1
PRIVACY_FILE = "privacy.yaml"
PRIVACY_TEXT = """\
# privacy.yaml: the names you saw in the sources (people, and places or companies that would identify someone).
# The engine masks every name listed here, accented or not, wherever it reads text. This file never leaves the set.
# substitutions: what you wrote in place of a masked value when you kept a user's words otherwise as they were, such
# as {from: "<name>", to: "ông A"}. build keeps such a message's origin log.
hide: []
substitutions: []
"""
_LINK = re.compile(r"https?://|www\.|\]\(|<[A-Za-z/!?][^<>]*>", re.IGNORECASE)


def today_for(pack: Pack) -> date:
    """Today in the pack's time zone; SAI_TODAY (YYYY-MM-DD) stands in for it in tests."""
    given = os.environ.get("SAI_TODAY")
    return date.fromisoformat(given) if given else datetime.now(ZoneInfo(pack.timezone)).date()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_write(path: Path, data: bytes, executable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_bytes(data)
    if executable:
        temp.chmod(0o755)
    os.replace(temp, path)


def dumps_json(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=1) + "\n").encode("utf-8")


def dumps_jsonl(records: Iterable[Mapping]) -> bytes:
    return "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records).encode("utf-8")


GIT_TIMEOUT = 20                 # seconds a call to git may take


class GitAnswer(NamedTuple):
    """What a call to git came to: its exit code and what it printed, or, where it never finished, no code and why."""
    code: int | None
    out: str = ""
    why: str | None = None


def _git(folder: Path, *args: str) -> GitAnswer:
    try:
        done = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True, timeout=GIT_TIMEOUT,
                              check=False)
    except subprocess.TimeoutExpired:
        return GitAnswer(None, why=f"it timed out after {GIT_TIMEOUT:g} seconds")
    except OSError:
        return GitAnswer(None, why="git isn't installed or can't be run")
    return GitAnswer(done.returncode, done.stdout)


def _repository_above(path: Path) -> bool:
    """Whether a .git (a folder, or the file a worktree or a submodule has) is at or above `path`, where `path` really is:
    a folder reached through a link lives where the link leads."""
    real = path.resolve()
    return any((folder / ".git").exists() for folder in (real, *real.parents))


def git_tracked(path: Path) -> bool:
    """Whether git would track `path`: inside a work tree, and not ignored (read as a file or as a folder).

    A git that cannot answer is not a no. Where a .git is at or above `path`, a timeout, a git that is missing or that
    exits with an error (128 is "dubious ownership" as well as "not a repository"), or one that answers in words this
    does not know, is a Refusal (git-unknown): a set holds masked user text, and a repository may be public. Where no
    .git is at or above `path`, it is not in a work tree, whatever git says."""
    path = Path(os.path.abspath(path))
    parent = path
    while not parent.exists():
        parent = parent.parent
    if not parent.is_dir():
        parent = parent.parent
    inside = _git(parent, "rev-parse", "--is-inside-work-tree")
    if inside.code != 0 or inside.out.strip() not in ("true", "false"):
        if not _repository_above(parent):
            return False
        why = inside.why or (f"it exited with {inside.code}" if inside.code != 0 else "it answered with something unexpected")
        raise Refusal("git-unknown", path=path, why=why)
    if inside.out.strip() == "false":
        return False
    for form in (str(path), str(path) + os.sep):
        ignored = _git(parent, "check-ignore", "-q", form)       # 0: ignored, 1: not ignored, anything else: an error
        if ignored.code == 0:
            return False
        if ignored.code != 1:
            raise Refusal("git-unknown", path=path, why=ignored.why or f"it exited with {ignored.code}")
    return True


def ensure_untracked(path: Path) -> None:
    """Refuse a folder git would track (folder-tracked) or cannot be asked about (git-unknown): what an engine writes
    there is masked text from a team's own logs and question sets."""
    if git_tracked(path):
        raise Refusal("folder-tracked", path=path)


def check_label(text: object, masker: Masker | None = None) -> str:
    """A set's label, trimmed: one line of plain text, at most MAX_LABEL characters, with nothing the credential
    patterns or the pack's masker find, and no link."""
    if not isinstance(text, str) or not text.strip():
        raise Refusal("label", problem="is empty", most=MAX_LABEL)
    label = text.strip()
    if any(unicodedata.category(ch)[0] == "C" or ch in "\n\r\v\f\x85  " for ch in label):
        raise Refusal("label", problem="isn't one line of plain text", most=MAX_LABEL)
    if len(label) > MAX_LABEL:
        raise Refusal("label", problem=f"is {len(label)} characters long", most=MAX_LABEL)
    if find(label) or (masker is not None and masker.find(label)):
        raise Refusal("label", problem="holds personal data or a credential", most=MAX_LABEL)
    if _LINK.search(label):
        raise Refusal("label", problem="holds a link or a tag", most=MAX_LABEL)
    return label


@dataclass
class Workspace:
    root: Path
    data: dict
    today: date = field(default_factory=date.today)

    @classmethod
    def create(cls, root: Path, *, pack: str, label: str, seed: int, today: date) -> Workspace:
        root = Path(os.path.abspath(root))
        try:
            chosen = get_pack(pack)
        except KeyError:
            raise Refusal("unknown-pack", pack=pack, packs=", ".join(PACKS)) from None
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise Refusal("folder-not-empty", path=root)
        found = chosen.masker().find(root.name.replace("_", " "))
        if found:
            raise Refusal("name-personal", what="the set's folder name", kinds=", ".join(sorted({k for k, _ in found})))
        label = check_label(label, chosen.masker())
        ensure_untracked(root)
        data = {"created": today.isoformat(), "derived": {}, "engine": __version__, "label": label,
                "pack": {"id": chosen.id, "version": chosen.version}, "schema": SCHEMA, "seed": seed,
                "set": root.name, "sources": []}
        workspace = cls(root, data, today)
        for sub in ("cases", "inputs"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        atomic_write(root / "plan.yaml", chosen.plan_skeleton().encode("utf-8"))
        atomic_write(root / PRIVACY_FILE, PRIVACY_TEXT.encode("utf-8"))
        workspace.save()
        return workspace

    @classmethod
    def open(cls, root: Path) -> Workspace:
        root = Path(os.path.abspath(root))
        path = root / SET_FILE
        if not path.is_file():
            raise Refusal("not-a-set", path=root)
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != SCHEMA:
            raise Refusal("set-schema", path=root, schema=data.get("schema"))
        workspace = cls(root, data)
        workspace.today = today_for(workspace.pack)
        return workspace

    @property
    def pack(self) -> Pack:
        return get_pack(self.data["pack"]["id"])

    def hide_digest(self) -> str:
        """A digest of the names privacy.yaml lists: mine and import read a source again when it changes."""
        names = sorted({name.strip() for name in self.hidden() if name.strip()})
        return hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()[:12]

    def hidden(self) -> list[str]:
        """The names privacy.yaml lists: a privacy.yaml the engine can't read is refused, never skipped."""
        path = self.root / PRIVACY_FILE
        if not path.is_file():
            return []
        data, problems = load_yaml(path, PRIVACY_FILE)
        hide = data.get("hide") if isinstance(data, Mapping) else None
        if problems or not isinstance(hide, list) or not all(isinstance(name, str) for name in hide):
            raise Refusal("bad-input", name=PRIVACY_FILE,
                          problem="hide is a list of names: fix it, so the engine can mask them")
        return hide

    def substitutions(self) -> list[tuple[str, str]]:
        """privacy.yaml's substitutions, as (from, to) pairs: what the agent wrote in place of a masked value. A
        privacy.yaml the engine can't read is refused, never skipped."""
        path = self.root / PRIVACY_FILE
        if not path.is_file():
            return []
        data, problems = load_yaml(path, PRIVACY_FILE)
        given = data.get("substitutions") if isinstance(data, Mapping) else None
        if given is None and isinstance(data, Mapping) and not problems:
            return []
        if problems or not isinstance(given, list) or not all(
                isinstance(pair, Mapping) and set(pair) == {"from", "to"} and isinstance(pair["from"], str)
                and pair["from"] and isinstance(pair["to"], str) for pair in given):
            raise Refusal("bad-input", name=PRIVACY_FILE,
                          problem="substitutions is a list of {from, to}: a masked value, and what you wrote for it")
        return [(pair["from"], pair["to"]) for pair in given]

    def masker(self) -> Masker:
        return self.pack.masker(hide=self.hidden())

    def plan(self) -> tuple[Plan | None, list[Problem]]:
        path = self.root / "plan.yaml"
        if not path.is_file():
            return validate_plan(None, pack=self.pack)
        data, problems = load_yaml(path, "plan.yaml")
        if data is None or problems:
            return None, problems
        return validate_plan(data, pack=self.pack)

    def lists(self) -> dict[str, list[str]]:
        path = self.root / "inputs" / "lists.yaml"
        if not path.is_file():
            return {}
        data, problems = load_yaml(path, "inputs/lists.yaml")
        if problems or not isinstance(data, Mapping):
            return {}
        return {str(name): [str(item) for item in items] for name, items in data.items() if isinstance(items, list)}

    def add_source(self, path: Path, *, kind: str, sha256: str, size: int,
                   extra: Mapping[str, object] | None = None) -> tuple[dict, bool]:
        """The source entry for `path`, added if new: (entry, whether it is new). The same path with other bytes is
        refused; with the same bytes, `extra` is merged into its entry."""
        path = Path(os.path.abspath(path))
        for entry in self.data["sources"]:
            if entry["path"] == str(path):
                if entry["sha256"] != sha256:
                    raise Refusal("source-changed", name=entry["name"], sid=entry["id"])
                entry.update(extra or {})
                return entry, False
        entry = {"id": f"S{len(self.data['sources']) + 1}", "kind": kind, "path": str(path), "name": path.name,
                 "sha256": sha256, "bytes": size, "added": self.today.isoformat(), **(extra or {})}
        self.data["sources"].append(entry)
        return entry, True

    def path_of(self, entry: Mapping) -> Path:
        """Where a source's bytes are: a team's input is pinned inside the set (inputs/…), so the set can move."""
        path = Path(entry["path"])
        return path if path.is_absolute() else self.root / path

    def pin_holds(self, entry: Mapping) -> bool:
        """Whether a source still holds the bytes it was pinned with (read in chunks; a missing file doesn't)."""
        sha = hashlib.sha256()
        try:
            with open(self.path_of(entry), "rb") as handle:
                while chunk := handle.read(1 << 20):
                    sha.update(chunk)
        except OSError:
            return False
        return sha.hexdigest() == entry["sha256"]

    def source(self, sid: str) -> dict:
        for entry in self.data["sources"]:
            if entry["id"] == sid:
                return entry
        raise KeyError(sid)

    def read_source(self, sid: str) -> bytes:
        """A source's bytes, which must be those it was pinned with."""
        entry = self.source(sid)
        try:
            data = self.path_of(entry).read_bytes()
        except OSError:
            raise Refusal("source-changed", name=entry["name"], sid=sid) from None
        if sha256_bytes(data) != entry["sha256"]:
            raise Refusal("source-changed", name=entry["name"], sid=sid)
        return data

    @contextmanager
    def stream_source(self, sid: str) -> Iterator[HashingReader]:
        """A source read as a stream, its sha256 checked against its pin when the reading ends: the engine never holds a
        whole trace export in memory."""
        entry = self.source(sid)
        try:
            handle = open(self.path_of(entry), "rb")      # noqa: SIM115 (closed below, after the hash is checked)
        except OSError:
            raise Refusal("source-changed", name=entry["name"], sid=sid) from None
        with handle:
            reader = HashingReader(handle)
            yield reader
            reader.drain()
        if reader.hexdigest() != entry["sha256"]:
            raise Refusal("source-changed", name=entry["name"], sid=sid)

    def write_derived(self, rel: str, data: bytes) -> None:
        atomic_write(self.root / rel, data)
        self.data["derived"][rel] = sha256_bytes(data)
        self.save()

    def write_derived_many(self, files: Mapping[str, bytes], executable: Collection[str] = ()) -> None:
        """write_derived for many files, the record saved once: a Harbor export writes thousands. The files named in
        `executable` are written executable (a Dockerfile that runs ./run.sh needs the bit the file had)."""
        try:
            for rel, data in files.items():
                atomic_write(self.root / rel, data, executable=rel in executable)
                self.data["derived"][rel] = sha256_bytes(data)
        finally:
            self.save()

    def changed_derived(self) -> list[str]:
        changed = []
        for rel, sha in sorted(self.data["derived"].items()):
            path = self.root / rel
            if not path.is_file() or sha256_bytes(path.read_bytes()) != sha:
                changed.append(rel)
        return changed

    def save(self) -> None:
        atomic_write(self.root / SET_FILE, dumps_json(self.data))
