"""traces, for real: uv installs nemo-compass==0.2.2 into an isolated Python 3.12, and Compass's own loaders and config parser read
what the engine wrote. It needs uv, a network (or a warm uv cache) and a minute, so it runs only when asked:

    SAI_COMPASS_IT=1 uv run --frozen pytest -q tests/test_traces_integration.py

and is skipped otherwise."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import textwrap

import pytest

from tests.harbor_jobs import write_job
from tests.helpers import read_json

pytestmark = pytest.mark.skipif(os.environ.get("SAI_COMPASS_IT") != "1" or shutil.which("uv") is None,
                                reason="needs SAI_COMPASS_IT=1, uv and a network (it installs nemo-compass==0.2.2)")

OK = {"reward": 1, "cites_policy": 1, "answers_question": 1}
LOW = {"reward": 0, "cites_policy": 0, "answers_question": 0}

CHECK = textwrap.dedent('''
    """Load what `sai-loop traces` wrote exactly as Compass would: its config parser, its loader selection, its loaders."""
    import json, os, sys
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    from compass.cli.main import SetupError, _configured_trace_loader, get_config
    from trace_ingest.loaders.fs import FSDataLoader
    try:
        config = get_config(["--config", "compass.yaml"])
    except SetupError as error:
        print("CONFIG INVALID", str(error)[:300]); sys.exit(2)
    loader = _configured_trace_loader(config.trace)
    snapshot = loader.load()
    traces = list(snapshot)
    print("CONFIG OK loader=%s ethos=%s" % (type(loader).__name__, config.ethos_path))
    print("TRACES OK", json.dumps(loader.describe(), default=str))
    out = {"traces": len(traces), "ids": sorted(t.id for t in traces), "case_ids": sorted(t.case_id or "" for t in traces),
           "evaluators": {t.id: t.evaluator_results for t in traces},
           "tool_definitions": {t.id: sum(len(s.tool_definitions) for s in t.root_spans if s.tool_definitions is not None and not isinstance(s.tool_definitions, type(None)) and hasattr(s.tool_definitions, "__len__")) for t in traces}}
    print("SUMMARY", json.dumps(out, default=str))
    ''')


def test_compass_reads_what_traces_wrote(loop, run, tmp_path):
    job = write_job(tmp_path / "job", [
        {"task": "dev-001", "attempt": 1, "rewards": OK, "relay": {"turns": 2}, "turns": 2},
        {"task": "dev-001", "attempt": 2, "rewards": LOW, "turns": 3, "tool_calls": 2},
        {"task": "dev-002", "attempt": 1, "rewards": OK, "atif": "none", "relay": {"turns": 1, "tools": False}}], name="dev-job")
    out = tmp_path / "bundle"
    done = loop("traces", job, f"--out={out}", "--endpoint-cleared", f"--run={run}")
    assert done.code == 0, done.err
    manifest = read_json(out / "manifest.json")
    assert manifest["traces"] == 3 and manifest["compass"]["loaded"] not in (None, "unknown")
    checked = subprocess.run(
        ["uv", "run", "--no-project", "--python", "3.12", "--with", "nemo-compass==0.2.2", "python", "-P", "-c", CHECK],
        cwd=out, capture_output=True, text=True, timeout=900, check=False)
    assert checked.returncode == 0, checked.stdout[-1500:] + checked.stderr[-1500:]
    written = (out / "traces.jsonl").read_text(encoding="utf-8")
    assert "sai-loop-atif" not in written and "file://" not in written        # no link to the helper's temporary file
    assert "CONFIG OK loader=" in checked.stdout and "TRACES OK" in checked.stdout
    summary = json.loads(next(line for line in checked.stdout.splitlines() if line.startswith("SUMMARY ")).removeprefix("SUMMARY "))
    assert summary["traces"] == 3 and summary["case_ids"] == ["dev-001", "dev-001", "dev-002"]
    assert sorted(json.dumps(v, sort_keys=True) for v in summary["evaluators"].values()) == sorted(
        json.dumps(v, sort_keys=True) for v in (OK, LOW, OK))
