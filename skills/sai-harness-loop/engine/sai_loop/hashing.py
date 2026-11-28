"""The hashes a run freezes: a file's sha256, and a folder's tree hash.

The tree hash is the sha256 of a manifest: one line "relpath<TAB>sha256-of-file" for every file under the folder, sorted by
relpath, each line ending in a newline. Everything is hashed but .DS_Store, compiled files and version control included (a
compiled verifier replaced in a task's folder is a change), a symlink by its target and never followed, and names are
NFC-normalised so a hash travels between systems. A name with a control character (a tab, a line break, anything of Unicode's
C categories) is refused, since it could write a line of the manifest of its own and make two different folders hash alike.
Modes and times are not hashed. The manifest is the hash's preimage: a run keeps it, so that a changed folder can be named
file by file.
"""
from __future__ import annotations

import hashlib
import os
import unicodedata
from collections.abc import Callable, Iterable
from pathlib import Path

from .refusals import Refusal, readable, unreadable

CHUNK = 1 << 20
IGNORED_NAMES = frozenset({".DS_Store"})


def ignored(name: str) -> bool:
    """Whether a file or folder of this name is left out of a hash and out of a copy: only what a file manager leaves behind."""
    return name in IGNORED_NAMES


# What Harbor's langgraph agent leaves out when it stages a project into a trial (agents/installed/langgraph.py, Harbor 0.27.0:
# its _IGNORE_NAMES and ".env.*", at any depth). The agent AS RUN is the project without these names.
HARBOR_LEFT_OUT = frozenset({".env", ".git", ".hg", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", ".venv", "__pycache__",
                             "node_modules"})


def harbor_left_out(name: str) -> bool:
    return name in HARBOR_LEFT_OUT or name.startswith(".env.")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    """A file's sha256, read in chunks; a file the run may not read is a refusal (unreadable), not a raw error."""
    digest = hashlib.sha256()
    with readable(path), open(path, "rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _link_sha256(path: Path) -> str:
    return hashlib.sha256(b"symlink:" + os.readlink(path).encode("utf-8", "surrogateescape")).hexdigest()


def _walk(root: Path, skip: Callable[[str], bool] = ignored) -> Iterable[tuple[str, Path, bool]]:
    """(relpath, path, is_symlink) of every file and symlink under `root`, in no order; `skip` names what is left out."""
    def cannot_list(exc: OSError) -> None:
        """os.walk skips a folder it can't list, so the hash would be of less than the folder holds: refuse, as for a file."""
        if isinstance(exc, PermissionError):
            raise unreadable(exc.filename or root, exc)

    for folder, names, files in os.walk(root, followlinks=False, onerror=cannot_list):
        names[:] = [name for name in names if not skip(name)]
        for name in (*names, *(name for name in files if not skip(name))):
            if any(unicodedata.category(char)[0] == "C" for char in name):
                raise Refusal("path-control", where=str(root), name=ascii(name)[:60])
        for name in list(names):
            path = Path(folder, name)
            if path.is_symlink():                       # a link to a folder is one entry, and not descended into
                names.remove(name)
                yield _rel(root, path), path, True
        for name in files:
            if not skip(name):
                path = Path(folder, name)
                yield _rel(root, path), path, path.is_symlink()


def _rel(root: Path, path: Path) -> str:
    return unicodedata.normalize("NFC", Path(os.path.relpath(path, root)).as_posix())


def tree_entries(root: Path, skip: Callable[[str], bool] = ignored) -> list[tuple[str, str]]:
    """The (relpath, sha256) of every file under `root`, sorted by relpath."""
    return sorted((rel, _link_sha256(path) if link else file_sha256(path)) for rel, path, link in _walk(Path(root), skip))


def symlinks_in(root: Path) -> list[str]:
    """The relpaths of the symlinks under `root`, sorted."""
    return sorted(rel for rel, _, link in _walk(Path(root)) if link)


def manifest_text(entries: Iterable[tuple[str, str]]) -> str:
    return "".join(f"{rel}\t{sha}\n" for rel, sha in entries)


def tree_sha256(root: Path) -> str:
    return sha256_text(manifest_text(tree_entries(root)))


def tree_sha256_as_run(root: Path) -> str:
    """The tree hash of an agent folder as Harbor stages it for a trial: without the names Harbor leaves out. The same function
    hashes the folder and the copy a trial holds (agent/langgraph_project), so the two are equal where the job ran that folder."""
    return sha256_text(manifest_text(tree_entries(root, harbor_left_out)))


def frozen_sha256(path: Path) -> str:
    """What a run pins for a path: a file's sha256, a folder's tree hash."""
    path = Path(path)
    return file_sha256(path) if path.is_file() else tree_sha256(path)
