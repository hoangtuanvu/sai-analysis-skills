"""One error for everything about how a run was set up, so a caller can tell it from the model failing."""

from __future__ import annotations

from pydantic import ValidationError


class HarnessError(Exception):
    """A run that cannot start: the agent folder, the tools or the model are not what the harness needs."""


def describe_error(error: BaseException) -> str:
    """What went wrong, by type and by field and never by value: a pydantic or an HTTP error can print the value it
    rejected or the URL it called, and that value can be a key. Groups are described by what they hold."""
    if isinstance(error, ValidationError):
        details = error.errors(include_url=False, include_context=False, include_input=False)
        fields = sorted({".".join(str(part) for part in found["loc"]) for found in details})
        return f"{type(error).__name__} on {', '.join(fields) or 'its input'}"
    if isinstance(error, BaseExceptionGroup):
        return "; ".join(describe_error(inner) for inner in error.exceptions)
    if isinstance(error, OSError) and error.strerror:
        return f"{type(error).__name__}: {error.strerror}"  # the reason the system gives, without the path
    return type(error).__name__
