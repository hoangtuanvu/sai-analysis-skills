from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path


class ATIFTraceLoadError(ValueError):
    """An ATIF JSONL corpus cannot be normalized unambiguously."""


@dataclass(frozen=True)
class ATIFTraceConfig:
    path: Path


@dataclass
class FakeSpan:
    id: str
    source_url: str | None = None
    children: list = field(default_factory=list)

    def dump(self) -> dict:
        data = {"id": self.id, "children": [child.dump() for child in self.children]}
        if self.source_url is not None:
            data["source_url"] = self.source_url
        return data


@dataclass
class FakeTrace:
    id: str
    case_id: str | None = None
    evaluator_results: dict = field(default_factory=dict)
    steps: int = 0
    source_url: str | None = None
    root_spans: list = field(default_factory=list)

    def model_copy(self, update: dict | None = None) -> FakeTrace:
        return replace(self, **(update or {}))

    def model_dump_json(self) -> str:
        data = {"id": self.id, "schema_version": "3", "root_spans": [span.dump() for span in self.root_spans], "aggregate": {},
                "evaluator_results": self.evaluator_results, "steps": self.steps}
        if self.case_id is not None:
            data["case_id"] = self.case_id
        if self.source_url is not None:
            data["source_url"] = self.source_url
        return json.dumps(data, separators=(",", ":"))


class ATIFTraceLoader:
    def __init__(self, config: ATIFTraceConfig) -> None:
        self.config = config

    def load(self) -> list[FakeTrace]:
        crash = os.environ.get("FAKE_CRASH")
        if crash == "exit":
            os._exit(9)
        if crash == "sleep":
            import time
            time.sleep(30)
        if crash == "raise":
            raise RuntimeError("the loader choked on: SECRET-TASK-CONTENT")
        traces = []
        for line in Path(self.config.path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            data = json.loads(line)
            if "REJECT-ME" in line or not data.get("steps") or not str(data.get("schema_version", "")).startswith("ATIF-v1."):
                raise ATIFTraceLoadError("the trajectory can't be normalized")
            where = f"file://{self.config.path}#L1"          # as Compass's loader does: a link to the file it read, here a temp one
            traces.append(FakeTrace(data.get("trajectory_id") or "atif-" + hashlib.sha256(line.encode()).hexdigest()[:16],
                                    steps=len(data["steps"]), source_url=where,
                                    root_spans=[FakeSpan("agent", where, [FakeSpan("agent/step/1", where)])]))
            if crash == "two":
                traces.append(FakeTrace("an-extra-trace", steps=1))
        return traces
