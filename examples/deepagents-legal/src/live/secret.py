"""A value that never prints: the model key.

The runner holds the key in a Secret from the moment it reads the settings file, and takes it out in exactly one place, the
environment of the Harbor process (commands.harbor_env). `str`, `repr` and `format` give a mask, so a key that reaches a log
line, an error message or an f-string by accident is a row of stars, and a Secret cannot be pickled.
"""

from __future__ import annotations

import base64
import os
import re
import urllib.parse
from pathlib import Path
from typing import NoReturn

MASK = "***"


class Secret:
    __slots__ = ("_value",)

    def __init__(self, value: str) -> None:
        self._value = value

    def reveal(self) -> str:
        """The value itself: for the one environment variable it travels in, and nowhere else."""
        return self._value

    def redact(self, text: str) -> str:
        """`text` with every occurrence of the value replaced by the mask (an empty secret redacts nothing)."""
        return text.replace(self._value, MASK) if self._value else text

    def __repr__(self) -> str:
        return f"Secret({MASK})"

    def __str__(self) -> str:
        return MASK

    def __format__(self, spec: str) -> str:
        return MASK

    def __reduce__(self) -> NoReturn:
        raise TypeError("a Secret is never pickled or copied: it would leave the process as text")



CHUNK = 1024 * 1024
MIN_NEEDLE = 8  # a shape shorter than this would match by chance


def forms(secret: Secret) -> list[bytes]:
    """The shapes a key takes in a file that a plain search would miss, besides the key itself.

    URL-encoded (a request line, a logged URL), with the escapes in capitals or lower case; and base64, in the standard alphabet and
    the URL-safe one (a Basic Authorization header, a blob in a trajectory). Base64 turns three bytes into four characters, so the
    characters a key makes depend on where in the blob it starts and, at its end, on what follows it. For each of the three starts
    the needle is what the key alone decides: it begins after the characters that still hold a byte of what came before (none, two,
    three) and stops before the last, partial group (none, one, two characters of it)."""
    value = secret.reveal()
    if not value:
        return []
    raw = value.encode("utf-8")
    found = {raw}
    quoted = urllib.parse.quote(value, safe="")
    found |= {quoted.encode(), re.sub(r"%[0-9A-F]{2}", lambda escape: escape.group().lower(), quoted).encode()}
    for encode in (base64.b64encode, base64.urlsafe_b64encode):
        for before in (0, 1, 2):
            text = encode(b"\x00" * before + raw).decode("ascii")
            total = before + len(raw)
            start, end = (0, 2, 3)[before], 4 * (total // 3) + (0, 1, 2)[total % 3]
            if end - start >= MIN_NEEDLE:
                found.add(text[start:end].encode("ascii"))
    return sorted(found, key=len)


def _holds(path: Path, needles: list[bytes]) -> bool:
    """Whether a file holds any of the byte strings, read a megabyte at a time with the end of one read kept for the start of the next."""
    keep = max(len(needle) for needle in needles) - 1
    kept = b""
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            data = kept + chunk
            if any(needle in data for needle in needles):
                return True
            kept = data[-keep:] if keep else b""
    return False


def files_holding(root: Path, secret: Secret) -> list[Path]:
    """The files under `root` that hold the secret, as bytes, whatever the file is (a log, a JSON, a trajectory, a binary), as it is,
    URL-encoded or in base64 (`forms`). A link is not followed, so a scan of a run never reads outside it. The safety net for a key that
    reached a file by a way nothing expected: a provider that echoes a key in an error, a log line, a trajectory."""
    needles = forms(secret)
    if not needles:
        return []
    found: list[Path] = []
    for folder, _, names in os.walk(root, followlinks=False):
        for name in sorted(names):
            path = Path(folder) / name
            if path.is_symlink() or not path.is_file():
                continue
            try:
                if _holds(path, needles):
                    found.append(path)
            except OSError:
                continue  # a file that cannot be read is not one the key can be read from
    return sorted(found)
