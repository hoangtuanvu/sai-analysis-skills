"""One exception for everything the runner refuses to do: its message is what the user reads, and the exit code is 2."""

from __future__ import annotations


class Refusal(Exception):
    """A setting, a file or a state that the runner will not go on with. The message says what to do instead."""
