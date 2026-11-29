"""controls-env: the code of the degenerate controls, checked against the frozen suite and copied to a folder of its own.

`harbor run -a sai_controls:Abstain` imports `sai_controls` from whatever folder is on PYTHONPATH, into Harbor's own process, which
has the user's environment, their keys and the Docker socket. The Harbor export wrote that folder (controls/: sai_controls.py and
pool.json) beside the test split's suite.json and put the sha256 of the two files in the suite; the run froze the suite.json. So
what the controls are is not what is on disk now, but what the frozen suite names. This reads the suite's bytes and the two files'
once, holds each to its frozen hash, and writes the bytes it hashed, and no others, into a new folder only its owner can enter:
PYTHONPATH points there, and a file changed since the export, or between the hash and the copy, never reaches Harbor.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .controls import AGENTS
from .frozen import require_frozen
from .refusals import Refusal
from .workspace import Run

FILES = {"sai_controls.py": "module_sha256", "pool.json": "pool_sha256"}     # each file, and the key of the suite that holds its hash
FOLDER = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")                           # a name, never a path
SHA256 = re.compile(r"[0-9a-f]{64}")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read(path: Path) -> bytes | None:
    """A regular file's bytes, or None where it is missing, is no regular file (a folder, a pipe that would wait for a writer) or
    can't be read."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOCTTY", 0))
    except OSError:
        return None
    try:
        with os.fdopen(fd, "rb") as handle:
            return handle.read() if stat.S_ISREG(os.fstat(handle.fileno()).st_mode) else None
    except OSError:
        return None


@dataclass(frozen=True)
class Verified:
    """The controls' two files as the frozen suite names them: their bytes, which suite said so, and where they were read."""
    suite: Path
    folder: Path
    files: dict[str, bytes]
    citations: int | None
    tasks: Path


def _suite_docs(run: Run) -> list[tuple[Path, object]]:
    """Each suite file of the run as JSON, read from bytes that hash to what the run froze (a file changed between the check of
    the frozen files and this read is a frozen file that changed)."""
    found = []
    for number, item in enumerate(run.rules.suites, 1):
        path = Path(item.path)
        data = _read(path)
        if data is None or sha256(data) != item.sha256:
            raise Refusal("frozen-changed", what=f"suite[{number}]" if len(run.rules.suites) > 1 else "suite")
        try:
            found.append((path, json.loads(data.decode("utf-8-sig"))))
        except ValueError:
            raise Refusal("frozen-changed", what=f"suite[{number}] (no longer JSON)") from None
    return found


def _entry(run: Run) -> tuple[Path, Mapping]:
    """(the test split's suite file, its `controls` entry): the entry as the Harbor export writes it, or a Refusal."""
    keep = run.rules.keep_split
    found = [(path, doc) for path, doc in _suite_docs(run) if isinstance(doc, Mapping) and doc.get("split") == keep]
    if not found:
        raise Refusal("controls-env-suite", problem=f"none of the run's suite files is the {keep} split's export (a suite.json with "
                                                    f'"split": "{keep}")')
    if len(found) > 1:
        raise Refusal("controls-env-suite", problem=f"{len(found)} of the run's suite files are the {keep} split's export, and one is "
                                                    "read")
    path, doc = found[0]
    entry = doc.get("controls")
    if entry is None:
        raise Refusal("controls-env-suite", problem=f"{path} lists no controls (a Harbor export of a current sai-evalset ships them)")
    folder = entry.get("folder") if isinstance(entry, Mapping) else None
    if not (isinstance(folder, str) and FOLDER.fullmatch(folder)
            and all(isinstance(entry.get(key), str) and SHA256.fullmatch(entry[key]) for key in FILES.values())):
        raise Refusal("controls-env-suite", problem=f"the controls entry of {path} is not what the Harbor export writes (a folder name "
                                                    "beside the suite, and the sha256 of sai_controls.py and of pool.json)")
    return path, entry


def verify(run: Run) -> Verified:
    """Read the two files of the test split's controls once and hold their bytes to the frozen suite's hashes. Refusal (frozen-changed,
    controls-env-suite, controls-code-changed) where anything is not as frozen; nothing is written."""
    require_frozen(run)
    suite, entry = _entry(run)
    folder = suite.parent / entry["folder"]
    held: dict[str, bytes] = {}
    problems = []
    for name, key in FILES.items():
        data = _read(folder / name)
        if data is None:
            problems.append(f"{name} is missing or is no regular file")
        elif sha256(data) != entry[key]:
            problems.append(f"{name} hashes to {sha256(data)[:12]} and the suite names {entry[key][:12]}")
        else:
            held[name] = data
    if problems:
        raise Refusal("controls-code-changed", what="; ".join(problems), where=str(folder))
    citations = entry.get("citations")
    return Verified(suite, folder, held, citations if isinstance(citations, int) and not isinstance(citations, bool) else None,
                    Path(run.rules.tasks[run.rules.keep_split].path))


def make_copy(verified: Verified, out: Path) -> Path:
    """Write the verified bytes into `out`, a folder that does not exist yet: it is made mode 0700, and each file is made new and
    read-only (0400). A Refusal (controls-env-out) where `out` exists, even as a link, or its parent does not; where a write fails
    the folder is taken away again."""
    out = Path(out)
    if os.path.lexists(out):
        raise Refusal("controls-env-out", path=str(out), problem="already exists")
    if not out.parent.is_dir():
        raise Refusal("controls-env-out", path=str(out), problem="is in a folder that does not exist")
    try:
        os.mkdir(out, 0o700)
    except OSError as exc:
        raise Refusal("controls-env-out", path=str(out), problem=f"can't be made ({(exc.strerror or 'refused').lower()})") from None
    try:
        os.chmod(out, 0o700)                                 # a strict umask may have taken more than group and others away
        for name, data in verified.files.items():
            fd = os.open(out / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o400)
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise
    return out


def report(verified: Verified, out: Path) -> list[str]:
    """What `controls-env` prints: what was verified, where the copy is, and the commands that use it."""
    where = Path(out).resolve()
    module, pool = (sha256(verified.files[name])[:12] for name in FILES)
    references = f", {verified.citations} references" if verified.citations is not None else ""
    command = (f"PYTHONPATH={where} HARBOR_TELEMETRY=0 harbor run -p {verified.tasks} -a {AGENTS['abstain']} -k 1 -o <jobs> "
               "--job-name abstain -y")
    return [f"verified against {verified.suite}, which the run froze:",
            f"  sai_controls.py  sha256 {module}",
            f"  pool.json        sha256 {pool}{references}",
            f"copied to {where} (mode 0700, the two files read-only): only these bytes are in it",
            "run the three agents from it, one attempt of each task (they use no model, so they answer the same every time):",
            f"  {command}",
            f"  and the same with -a {AGENTS['echo']} and -a {AGENTS['cite-all']}"]
