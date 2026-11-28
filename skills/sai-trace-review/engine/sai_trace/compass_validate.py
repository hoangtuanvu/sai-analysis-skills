"""The validator `sai-trace compass-input --check` runs inside an isolated environment that holds NeMo Compass:

    python compass_validate.py compass.yaml          (from the bundle's folder: Compass's paths resolve from there)

It reads the config and loads the traces with Compass's own CLI functions (`get_config`, and the loader it selects), as
`compass --config compass.yaml` would before it calls a model, and prints one line, `COMPASS-INPUT-REPORT {json}`, which
the engine holds to the bundle's manifest: the version, the records, conversations and observations it read, the tool
definitions and calls it found, the losses it notes, and an `error` where it could not read the bundle. It checks the
environment of no model, calls none and sends nothing.

This file imports Compass, so the engine never imports it: Compass is imported inside `main`, which only the isolated
environment runs. It repeats the line that marks its report (SENTINEL, as compass_check.py has it) because it runs by path,
without the engine beside it. Exit code: 0 where Compass read the bundle, 1 where it did not."""
from __future__ import annotations

import json
import os
import sys

SENTINEL = "COMPASS-INPUT-REPORT"
LIMIT = 2000                                   # characters of an error: enough to name the record and the field


def _emit(report: dict) -> int:
    print(f"{SENTINEL} {json.dumps(report, default=str)}")
    return 1 if "error" in report else 0


def _spans(trace):
    pending = list(trace.root_spans)
    while pending:
        span = pending.pop()
        yield span
        pending.extend(span.children)


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if len(arguments) != 1:
        return _emit({"error": "usage: compass_validate.py <compass.yaml>"})
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")         # litellm is imported by Compass's config: no fetch
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from compass.cli.main import SetupError, _configured_trace_loader, get_config
    from compass.version import __version__
    from trace_ingest.models import UNSET

    report: dict = {"compass": __version__}
    try:
        config = get_config(["--config", arguments[0]])
    except SetupError as error:
        return _emit({**report, "error": f"CONFIG INVALID: {error}"[:LIMIT]})
    report["signals"] = [name for name, value in config.compass_signals if value is not None]
    report["ethos"] = None if config.ethos_path is None else str(config.ethos_path)
    loader = _configured_trace_loader(config.trace)
    try:
        snapshot = loader.load()
    except Exception as error:                  # the loaders raise their own error types
        return _emit({**report, "error": f"TRACES INVALID: {type(error).__name__}: {error}"[:LIMIT]})
    description = loader.describe()
    losses: dict[str, int] = {}
    definitions = 0
    for trace in snapshot:
        for loss in trace.losses:
            code = loss.code if isinstance(loss.code, str) else str(loss.code)       # a JSON key is text
            losses[code] = losses.get(code, 0) + 1
        for span in _spans(trace):
            if span.tool_definitions is not UNSET:
                definitions += len(span.tool_definitions)
    return _emit({**report, "records": description.get("export_trace_count"),
                  "conversations": description.get("trace_count"),
                  "observations": description.get("observation_count"), "tool_calls": description.get("call_count"),
                  "tool_definitions": definitions, "unresolved_parents": description.get("unresolved_parent_count"),
                  "truncated": bool(description.get("truncated")), "losses": losses})


if __name__ == "__main__":
    raise SystemExit(main())
