"""A split's tasks folder: Harbor-style task folders, each directly inside it with an instruction.md and, usually,
tests/expected.json. Beyond hashing the whole folder, the engine reads two files of each task, to know what a candidate
must not copy: the instruction and the strings of expected.json's values.
"""
from __future__ import annotations

import json
from pathlib import Path

from .refusals import Refusal, readable

INSTRUCTION = "instruction.md"
EXPECTED = Path("tests") / "expected.json"


def task_ids(folder: Path) -> list[str]:
    """The tasks in a folder: its direct subfolders that hold an instruction.md, sorted by name."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(entry.name for entry in folder.iterdir() if (entry / INSTRUCTION).is_file())


def read_instruction(folder: Path, task: str) -> str:
    path = Path(folder) / task / INSTRUCTION
    with readable(path):
        return path.read_text(encoding="utf-8", errors="replace")


def solution_texts(folder: Path, task: str, most: int = 2_000_000) -> list[str]:
    """The text of each file under a task's solution/ (the reference answer: final-answer.txt, and the script that writes it):
    files that are not UTF-8 text, or are over `most` bytes, are not read."""
    root = Path(folder) / task / "solution"
    found = []
    for path in sorted(root.rglob("*")) if root.is_dir() else []:
        if path.is_file() and not path.is_symlink() and path.stat().st_size <= most:
            try:
                with readable(path):
                    found.append(path.read_text(encoding="utf-8"))
            except UnicodeDecodeError:
                continue
    return found


def _strings(value: object):
    """Every string among the values of a JSON document (its keys are not read), in order."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def expected_strings(folder: Path, task: str) -> list[str]:
    """The strings among tests/expected.json's values; none if the task has no such file. A file that isn't JSON is
    refused: its strings would go unprotected."""
    path = Path(folder) / task / EXPECTED
    if not path.is_file():
        return []
    try:
        with readable(path):
            data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (ValueError, UnicodeDecodeError):
        raise Refusal("bad-input", name=f"{task}/{EXPECTED.as_posix()}",
                      problem="isn't JSON: fix the file in the tasks folder, since the engine reads its values to "
                              "know what a candidate must not copy") from None
    return list(_strings(data))
