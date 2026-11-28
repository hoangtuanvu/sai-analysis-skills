"""Convert staged ATIF trajectories into NeMo Compass's canonical JSONL, with Compass's own loader and models.

    uv run --no-project --python 3.12 --with nemo-compass==0.2.2 python -P compass_atif.py \
        --input atif.jsonl --scores scores.json --out traces.jsonl --report report.json

This is the only code that touches Compass, and `sai-loop traces` runs it apart from itself, in an environment that holds only
what uv and a network need. The conversion stays on Compass's own schema (a research preview that changes) by using Compass's
own models: each line of --input is one trajectory (ATIF, tools lifted, its trajectory_id the trial's name); it is loaded with
Compass's ATIF loader, given the case it belongs to and the verifier's rewards as evaluator results, and written as a canonical
trace; the file is then read back with Compass's filesystem loader.

The report says how far it got by stage ("started" at once, then "done" or "failed") and what was rejected, by exception type:
never by message, since a message may quote a trajectory. A trajectory Compass's loader rejects is left out and reported; any
other error stops the conversion, and is reported by its type alone.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
import tempfile
from pathlib import Path


def _report(path: str, data: dict) -> None:
    Path(path).write_text(json.dumps(data), encoding="utf-8")


def _tool_calls(trajectory: dict) -> int:
    return sum(len(step.get("tool_calls") or []) for step in trajectory.get("steps") or [] if isinstance(step, dict))


def _drop_source_links(trace) -> None:
    """Compass's loader links the trace and each of its spans to the file it read, which here is a temporary one: drop the links.
    The filesystem loader sets its own, to the bundle's traces.jsonl and its line, when Compass reads the bundle."""
    if hasattr(trace, "source_url"):
        trace.source_url = None
    pending = list(getattr(trace, "root_spans", None) or [])
    while pending:
        span = pending.pop()
        if hasattr(span, "source_url"):
            span.source_url = None
        pending.extend(getattr(span, "children", None) or [])


def _compass_version() -> str:
    try:
        return importlib.metadata.version("nemo-compass")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def convert(input_path: str, scores_path: str, out_path: str) -> dict:
    """Convert every line of `input_path`; the report of what was done."""
    from trace_ingest.loaders.atif import ATIFTraceConfig, ATIFTraceLoader, ATIFTraceLoadError
    from trace_ingest.loaders.fs import FSDataLoader

    scores = json.loads(Path(scores_path).read_text(encoding="utf-8"))
    entries, rejected, lines = [], [], []
    with tempfile.TemporaryDirectory(prefix="sai-loop-atif-") as scratch:
        one = Path(scratch) / "one.jsonl"
        for number, raw in enumerate(Path(input_path).read_text(encoding="utf-8").splitlines(), 1):
            if not raw.strip():
                continue
            trajectory = json.loads(raw)
            ident = trajectory.get("trajectory_id") or f"line-{number}"
            one.write_text(raw + "\n", encoding="utf-8")
            try:
                loaded = list(ATIFTraceLoader(ATIFTraceConfig(path=one)).load())
            except ATIFTraceLoadError as error:
                rejected.append({"id": ident, "error": type(error).__name__})
                continue
            if len(loaded) != 1:
                rejected.append({"id": ident, "error": "UnexpectedTraceCount"})
                continue
            score = scores.get(loaded[0].id) or scores.get(ident) or {}
            update = {"evaluator_results": dict(score.get("evaluator_results") or {})}
            if score.get("case_id"):
                update["case_id"] = score["case_id"]
            trace = loaded[0].model_copy(update=update)
            _drop_source_links(trace)
            # Compass splits a file with str.splitlines, which also breaks at these three: written as escapes, they stay one line
            lines.append(trace.model_dump_json().replace("\u2028", "\\u2028").replace("\u2029", "\\u2029").replace("\x85", "\\u0085"))
            entries.append({"id": trace.id, "steps": len(trajectory.get("steps") or []), "tool_calls": _tool_calls(trajectory),
                            "evaluators": sorted(update["evaluator_results"])})
    Path(out_path).write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    validated = len(list(FSDataLoader(Path(out_path)).load())) if lines else 0
    if validated != len(lines):
        raise ValueError("Compass read back another number of traces than were written")
    return {"stage": "done", "compass_version": _compass_version(), "traces": len(lines), "validated": validated,
            "entries": entries, "rejected": rejected}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    for name in ("input", "scores", "out", "report"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args(argv)
    _report(args.report, {"stage": "started"})
    try:
        done = convert(args.input, args.scores, args.out)
    except Exception as error:                      # its message may quote a trajectory: the type alone is kept
        _report(args.report, {"stage": "failed", "error": type(error).__name__})
        print(f"the conversion failed: {type(error).__name__}", file=sys.stderr)
        return 1
    _report(args.report, done)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
