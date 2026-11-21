"""Text helpers excerpted from sai-trace-review's conversation.py: the timestamp a harness puts before a user's
message (STAMP), the shape of a failed tool result (TOOL_ERROR), the readable text of an input or output (text_of)
and a one-line masked preview."""
from __future__ import annotations

import json
import re

from .privacy import mask

PREVIEW = 160
STAMP = re.compile(r"\[((?:[A-Z][a-z]{2} )?\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}[^\]]{0,24})\]\s*")
TOOL_ERROR = re.compile(r"^\s*error\b|status_code:\s*[45]\d\d|Traceback \(most recent call last\)|\"isError\":\s*true",
                        re.IGNORECASE)


def preview(text: str) -> str:
    """One line, masked, at most PREVIEW characters."""
    flat = mask(" ".join((text or "").split()))
    return flat if len(flat) <= PREVIEW else flat[: PREVIEW - 1] + "…"


def text_of(value) -> str:
    """The readable text in an input or output: the first `content` string, else the value as JSON. The digest reads
    an observation's text through this (its previews and a TOOL span's `chars_out`), and so do the checks."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("content", "text", "user_query", "input", "output"):
            inner = value.get(key)
            if isinstance(inner, str):
                return inner
            if isinstance(inner, dict):
                found = text_of(inner)
                if found:
                    return found
    return "" if value is None else json.dumps(value, ensure_ascii=False, default=str)
