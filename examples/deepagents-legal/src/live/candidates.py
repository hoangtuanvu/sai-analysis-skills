"""A candidate's agent runs with the key only after `sai-loop scan-diff` found it clean, and only as scanned.

The README and the skill say a candidate gets a real key only after scan-diff and a person's read of its executable files: a
`middleware.py` runs inside the agent's process with the key in reach, and can rewrite what the verifier grades. `run --agent` used
to check neither. What `run` may run is now one of two things:

- the run's own agent, `<loop>/round-N/agent`: the engine froze round 0's, and a person accepted each later one (`verify-frozen` holds
  the first to its hash). It needs no scan.
- a candidate's, `<loop>/round-N/candidates/<name>/agent`, whose `scan.json` says clean for the very tree that is about to run: the
  scan records the sha256 of the candidate's tree, and this module computes the same hash (the engine's: a manifest of every file's
  path and sha256, sorted, hashed; tests/test_live_candidates.py holds it to the engine's answer, and to a real scan-diff).

Anything else (a folder outside the run, no scan, a dirty one, an edit since, a scan of another candidate) is refused before Harbor, the
key or Docker is touched. A person's read of the code cannot be checked here: the executable files the candidate adds or changes are
named, every time.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from . import commands
from .context import Context
from .errors import Refusal

IGNORED = frozenset({".DS_Store"})  # what the engine leaves out of every hash: only what a file manager leaves behind
CODE_SUFFIXES = frozenset({".py", ".sh", ".bash", ".zsh", ".js", ".mjs", ".cjs", ".ts", ".rb", ".pl"})
CODE_FOLDERS = frozenset({"middleware", "tools"})  # the levers' own code: middleware.py and middleware/**, tools/**
_CHUNK = 1 << 20


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _link_sha256(path: Path) -> str:
    return hashlib.sha256(b"symlink:" + os.readlink(path).encode("utf-8", "surrogateescape")).hexdigest()


def _cannot_list(error: OSError) -> None:
    raise Refusal(f"cannot list {error.filename}: {error.strerror}; the folder cannot be hashed, so it cannot be checked against its scan")


def tree_entries(folder: Path) -> list[tuple[str, str]]:
    """The (relative path, sha256) of every file under the folder, sorted: a link by its target and never followed, a name in NFC, and
    .DS_Store left out. A name with a control character is refused: a tab could write a line of the manifest of its own."""
    found: list[tuple[str, str]] = []
    for where, names, files in os.walk(folder, followlinks=False, onerror=_cannot_list):
        names[:] = [name for name in names if name not in IGNORED]
        files = [name for name in files if name not in IGNORED]
        for name in (*names, *files):
            if any(unicodedata.category(char)[0] == "C" for char in name):
                raise Refusal(f"{folder} holds a file name with a control character ({ascii(name)[:60]}), which cannot be hashed")
        for name in list(names):
            path = Path(where, name)
            if path.is_symlink():  # a link to a folder is one entry, and not descended into
                names.remove(name)
                found.append((_relative(folder, path), _link_sha256(path)))
        for name in files:
            path = Path(where, name)
            found.append((_relative(folder, path), _link_sha256(path) if path.is_symlink() else _file_sha256(path)))
    return sorted(found)


def _relative(folder: Path, path: Path) -> str:
    return unicodedata.normalize("NFC", Path(os.path.relpath(path, folder)).as_posix())


def tree_sha256(folder: Path) -> str:
    """The folder's tree hash, as sai-loop computes it (sai_loop/hashing.py): the sha256 of "path<TAB>sha256<newline>" for each file."""
    manifest = "".join(f"{relative}\t{sha}\n" for relative, sha in tree_entries(folder))
    return hashlib.sha256(manifest.encode("utf-8")).hexdigest()


def is_code(relative: str) -> bool:
    path = Path(relative)
    return path.suffix.lower() in CODE_SUFFIXES or path.parts[0] in CODE_FOLDERS


@dataclass(frozen=True)
class Cleared:
    """What a folder was cleared as: the executable files a person has to read, and (for a candidate) the tree that was checked."""

    folder: Path
    tree: str | None = None  # None for the run's own agent, which needs no scan
    executables: list[str] = field(default_factory=list)

    def check_unchanged(self) -> None:
        """Refusal where the candidate is not the tree its scan was checked against any more: asked just before Harbor starts, since
        a Docker check and a frozen check come between the first check and the start, and an edit in that time is no scan's."""
        if self.tree is not None and tree_sha256(self.folder) != self.tree:
            raise Refusal(f"{self.folder} changed while the run was being set up, after its scan was checked: nothing was started. Scan "
                          "it again, and run the step again")


def _where(ctx: Context, folder: Path) -> tuple[int, str | None]:
    """(round, candidate's name or None for the round's own agent) of a folder of the run. Refusal where it is not one: the folder is
    resolved first, so a link cannot make a folder outside the run look like one."""
    loop = Path(os.path.realpath(ctx.layout.loop))
    try:
        parts = Path(os.path.realpath(folder)).relative_to(loop).parts
    except ValueError:
        parts = ()
    round_ = re.fullmatch(r"round-(\d+)", parts[0]) if parts else None
    if round_ and parts[1:] == ("agent",):
        return int(round_.group(1)), None
    if round_ and len(parts) == 4 and parts[1] == "candidates" and parts[3] == "agent":
        return int(round_.group(1)), parts[2]
    raise Refusal(f"{folder} is not an agent folder of this run: `run` takes the run's own agent (<loop>/round-N/agent) or a candidate's "
                  f"(<loop>/round-N/candidates/<name>/agent, which `sai-loop card` makes), under {ctx.layout.loop}. Code the loop has not "
                  "scanned does not get the key")


def _scan_command(ctx: Context, round_: int, name: str) -> str:
    return shlex.join(commands.loop(ctx.uv, ctx.repo.loop_engine, "scan-diff", str(ctx.layout.loop), "--round", str(round_),
                                    "--candidate", name))


def _read_scan(ctx: Context, round_: int, name: str) -> dict:
    path = ctx.layout.loop / f"round-{round_}" / "candidates" / name / "scan.json"
    again = f"scan it with `{_scan_command(ctx, round_, name)}`"
    if not path.is_file():
        raise Refusal(f"candidate {name} (round {round_}) has not been scanned, and code that has not been scanned does not get the "
                      f"key: {again}, read its executable files, and run the step again")
    try:
        scan = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(scan, dict) or not isinstance(scan.get("candidate_tree_sha256"), str) or "clean" not in scan:
            raise ValueError
    except (OSError, ValueError):
        raise Refusal(f"{path} cannot be read as a scan: {again}") from None
    return scan


def executables_changed(ctx: Context, folder: Path, round_: int) -> list[str]:
    """The files that run as code in the agent's process which the candidate adds or changes against the round's agent."""
    before = dict(tree_entries(ctx.layout.loop / f"round-{round_}" / "agent"))
    return [relative for relative, sha in tree_entries(folder) if before.get(relative) != sha and is_code(relative)]


def require_scanned(ctx: Context, folder: Path) -> Cleared:
    """Refusal unless the folder is the run's own agent or a candidate with a clean scan of the tree that is about to run."""
    round_, name = _where(ctx, folder)
    if name is None:
        return Cleared(folder)
    scan = _read_scan(ctx, round_, name)
    if scan.get("candidate") != name or scan.get("round") != round_:
        raise Refusal(f"the scan.json beside candidate {name} (round {round_}) is the scan of another candidate ({scan.get('candidate')}, "
                      f"round {scan.get('round')}): scan it with `{_scan_command(ctx, round_, name)}`")
    tree = tree_sha256(folder)
    if scan["candidate_tree_sha256"] != tree:
        raise Refusal(f"candidate {name} changed since it was scanned: scan it again with `{_scan_command(ctx, round_, name)}`, read its "
                      "executable files, and run the step again")
    if scan.get("clean") is not True:
        found = scan.get("findings")
        how_many = f"{len(found)} findings" if isinstance(found, list) else "findings"
        raise Refusal(f"the scan of candidate {name} found {how_many}: fix them in the candidate, then scan it again with "
                      f"`{_scan_command(ctx, round_, name)}`")
    return Cleared(folder, tree, executables_changed(ctx, folder, round_))
