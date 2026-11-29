"""Telling the user something on the interrupt path, and nowhere that can cost more than the telling.

A terminal that has gone away (a closed window, a dropped ssh) fails every write to it with EIO. On the path that stops Harbor, a
`print` that raises there is worse than a message nobody reads: it ends the stop half way, and a Harbor that was never signalled goes
on launching trials with the key (a security review's probe, on a pty whose master was closed). So whatever is said there is said
after the work, through here, and a write that fails is dropped.
"""

from __future__ import annotations

import contextlib
import sys


def tell(text: str) -> None:
    """`text` on stderr, or nowhere if stderr cannot take it."""
    with contextlib.suppress(OSError, ValueError):
        print(text, file=sys.stderr, flush=True)
