"""Boolean environment flags, read strictly: a typo must not quietly turn a safety off or something private on."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping

log = logging.getLogger(__name__)

ON = frozenset({"1", "true", "yes", "on"})
OFF = frozenset({"", "0", "false", "no", "off"})
_WARNED: set[str] = set()


def warn_once(key: str, message: str) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        log.warning(message)


def flag(name: str, env: Mapping[str, str] | None = None) -> bool:
    """A boolean environment variable: 1, true, yes or on is on; 0, false, no, off or nothing is off; any other value is
    off, with one warning that names the variable (never the value, which could be anything)."""
    raw = (os.environ if env is None else env).get(name)
    if raw is None:
        return False
    value = raw.strip().lower()
    if value in ON:
        return True
    if value not in OFF:
        warn_once(name, f"{name} is not 1, true, yes, on, 0, false, no or off: it is read as off")
    return False
