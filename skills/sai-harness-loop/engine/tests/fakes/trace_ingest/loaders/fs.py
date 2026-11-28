from __future__ import annotations

import json
from pathlib import Path


class FSDataLoader:
    """The canonical JSONL filesystem loader: every line a trace with an id and schema version 3."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def load(self) -> list[dict]:
        traces = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                data = json.loads(line)
                if not data.get("id") or data.get("schema_version") != "3":
                    raise ValueError("not a canonical trace")
                traces.append(data)
        return traces
