"""Reading trace exports.

A .json file is read whole: one trace, a list of them, or the API's {"data": [...]}. A .jsonl file is read one trace per
line, so a large export never sits in memory. A line that isn't a trace is skipped and counted; a .json file that can't
be read is refused, with what to export instead. HashingReader computes a file's sha256 while it is read, so a source is
pinned, or checked against its pin, in the same pass that reads it.
"""
from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import BinaryIO

from .limits import MAX_JSON_MB
from .load import TraceFormatError, load_bytes
from .refusals import Refusal


@dataclass
class ReadStats:
    traces: int = 0
    skipped: Counter = field(default_factory=Counter)


class HashingReader:
    """A binary file read through, its sha256 kept up to what was read (drain reads the rest)."""

    def __init__(self, stream: BinaryIO) -> None:
        self._stream = stream
        self._sha = hashlib.sha256()
        self.size = 0

    def _seen(self, data: bytes) -> bytes:
        self._sha.update(data)
        self.size += len(data)
        return data

    def read(self, size: int = -1) -> bytes:
        return self._seen(self._stream.read(size))

    def readline(self) -> bytes:
        return self._seen(self._stream.readline())

    def __iter__(self) -> Iterator[bytes]:
        return iter(self.readline, b"")

    def drain(self) -> None:
        while self.read(1 << 20):
            pass

    def hexdigest(self) -> str:
        return self._sha.hexdigest()


def iter_traces(name: str, stream, stats: ReadStats, *, max_json_mb: int = MAX_JSON_MB) -> Iterator[dict]:
    """The traces of the export `name`, read from `stream`."""
    if name.lower().endswith(".jsonl"):
        for n, line in enumerate(iter(stream.readline, b""), 1):
            if not line.strip():
                continue
            try:
                traces = load_bytes(line, f"{name} line {n}")
            except TraceFormatError:
                stats.skipped["bad-line"] += 1
                continue
            for trace in traces:
                stats.traces += 1
                yield trace
        return
    cap = max_json_mb * 1024 * 1024
    data = stream.read(cap + 1)
    if len(data) > cap:
        raise Refusal("json-too-large", name=name, max_mb=max_json_mb)
    try:
        traces = load_bytes(data, name)
    except TraceFormatError as exc:
        raise Refusal("trace-format", message=str(exc)) from None
    for trace in traces:
        stats.traces += 1
        yield trace
