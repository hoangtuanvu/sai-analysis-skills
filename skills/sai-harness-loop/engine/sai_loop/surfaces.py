"""Which lever a file belongs to: the surfaces of each lever, as rules.yaml lists them.

A surface is a path pattern ("skills/**": `*` stays inside a folder, `**` crosses folders, `?` is one character) or, for a
YAML file read key by key, "file#key" ("agent.yaml#system_prompt") with "file#*" for every key no other lever names.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from functools import lru_cache

# A label, not behaviour: any candidate may change it, so that each candidate's traces carry its own name.
IDENTITY_KEYS = {"agent.yaml": frozenset({"name"})}


@lru_cache(maxsize=512)
def _compile(pattern: str) -> re.Pattern[str]:
    out: list[str] = []
    i = 0
    while i < len(pattern):
        char = pattern[i]
        if char == "*" and pattern[i:i + 2] == "**":
            if pattern[i:i + 3] == "**/":
                out.append("(?:.*/)?")
                i += 3
                continue
            out.append(".*")
            i += 2
            continue
        out.append("[^/]*" if char == "*" else "[^/]" if char == "?" else re.escape(char))
        i += 1
    return re.compile("".join(out) + r"\Z")


def glob_match(pattern: str, relpath: str) -> bool:
    return _compile(pattern).match(relpath) is not None


class Surfaces:
    """The surfaces of the levers, read once from a run's rules."""

    def __init__(self, surfaces: Mapping[str, list[str]]) -> None:
        self._files: list[tuple[str, str]] = []
        self._keys: dict[str, dict[str, set[str]]] = {}
        for lever, patterns in surfaces.items():
            for pattern in patterns:
                path, sep, key = pattern.partition("#")
                if sep:
                    self._keys.setdefault(path, {}).setdefault(key, set()).add(lever)
                else:
                    self._files.append((lever, pattern))

    def keyed(self, relpath: str) -> bool:
        """Whether a file is read key by key."""
        return relpath in self._keys

    def file_levers(self, relpath: str) -> set[str]:
        """The levers whose path patterns match a file; none for a file read key by key."""
        if self.keyed(relpath):
            return set()
        return {lever for lever, pattern in self._files if glob_match(pattern, relpath)}

    def key_levers(self, relpath: str, key: str) -> set[str]:
        """The levers a top-level key of a keyed file belongs to: those that name it, else those that take every key."""
        keys = self._keys.get(relpath, {})
        return set(keys.get(key) or keys.get("*") or ())
