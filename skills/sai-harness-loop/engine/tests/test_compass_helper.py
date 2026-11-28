"""The conversion helper that ships in the engine and runs inside `uv run --with nemo-compass==0.2.2`: it loads each staged
trajectory with Compass's ATIF loader, sets the evaluator results and the case, writes canonical lines, reads them back with
Compass's filesystem loader, and reports by stage (started, done, failed), by type, and never by message, since a message may quote
a trajectory. Here it runs against the fake trace_ingest; tests/test_traces_integration.py runs it against Compass."""
from __future__ import annotations

import ast
import json
import subprocess
import sys

import pytest
from sai_loop import traces as traces_module

from tests.compass_fakes import FAKES

HELPER = traces_module.HELPER


@pytest.fixture
def fake_compass(monkeypatch):
    monkeypatch.syspath_prepend(str(FAKES))
    yield
    for name in [name for name in sys.modules if name.split(".")[0] == "trace_ingest"]:
        del sys.modules[name]


def trajectory(tid, steps=2, schema="ATIF-v1.8", **extra):
    return {"schema_version": schema, "trajectory_id": tid, "agent": {"name": "a"},
            "steps": [{"step_id": n + 1, "source": "agent" if n else "user", "message": "SECRET-TASK-CONTENT",
                       **({"tool_calls": [{"tool_call_id": f"c{n}", "function_name": "f", "arguments": {}}]} if n else {})}
                      for n in range(steps)], **extra}


def staged(tmp_path, items, scores):
    (tmp_path / "in.jsonl").write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
    (tmp_path / "scores.json").write_text(json.dumps(scores), encoding="utf-8")
    return ["--input", str(tmp_path / "in.jsonl"), "--scores", str(tmp_path / "scores.json"), "--out",
            str(tmp_path / "out.jsonl"), "--report", str(tmp_path / "report.json")]


def helper_main():
    import importlib.util
    spec = importlib.util.spec_from_file_location("compass_atif_under_test", HELPER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def report(tmp_path):
    return json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))


def test_every_line_is_converted_with_its_case_and_its_scores(tmp_path, fake_compass):
    argv = staged(tmp_path, [trajectory("t1", 3), trajectory("t2", 2)],
                  {"t1": {"case_id": "dev-001", "evaluator_results": {"reward": 1, "cites_policy": 1}},
                   "t2": {"case_id": "dev-002", "evaluator_results": {"reward": 0}}})
    assert helper_main().main(argv) == 0
    lines = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(line["id"], line["case_id"], line["evaluator_results"]) for line in lines] == [
        ("t1", "dev-001", {"reward": 1, "cites_policy": 1}), ("t2", "dev-002", {"reward": 0})]
    done = report(tmp_path)
    assert done["stage"] == "done" and done["traces"] == 2 and done["validated"] == 2 and done["rejected"] == []
    assert done["entries"] == [{"id": "t1", "steps": 3, "tool_calls": 2, "evaluators": ["cites_policy", "reward"]},
                               {"id": "t2", "steps": 2, "tool_calls": 1, "evaluators": ["reward"]}]
    assert done["compass_version"] == "unknown"


def test_a_line_compass_rejects_is_reported_by_its_type(tmp_path, fake_compass):
    argv = staged(tmp_path, [trajectory("t1"), trajectory("t2", schema="ATIF-v9"), trajectory("t3")],
                  {key: {"case_id": "c", "evaluator_results": {"reward": 1}} for key in ("t1", "t2", "t3")})
    assert helper_main().main(argv) == 0
    done = report(tmp_path)
    assert [entry["id"] for entry in done["entries"]] == ["t1", "t3"]
    assert done["rejected"] == [{"id": "t2", "error": "ATIFTraceLoadError"}]
    assert "SECRET-TASK-CONTENT" not in json.dumps(done)
    assert len((tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_the_temporary_file_the_loader_read_never_leaks_into_the_canonical_lines(tmp_path, fake_compass):
    """Compass's loader links each trace and span to the file it read, which here is a temporary one: those links are dropped (the
    filesystem loader sets its own, to traces.jsonl, when Compass reads the bundle)."""
    argv = staged(tmp_path, [trajectory("t1", 3)], {"t1": {"case_id": "c", "evaluator_results": {"reward": 1}}})
    assert helper_main().main(argv) == 0
    text = (tmp_path / "out.jsonl").read_text(encoding="utf-8")
    assert "sai-loop-atif" not in text and "file://" not in text and "source_url" not in text
    assert json.loads(text)["root_spans"][0]["children"][0]["id"] == "agent/step/1"


def test_a_line_with_no_scores_is_converted_without_evaluator_results(tmp_path, fake_compass):
    argv = staged(tmp_path, [trajectory("t1")], {})
    assert helper_main().main(argv) == 0
    (line,) = [json.loads(row) for row in (tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()]
    assert line["evaluator_results"] == {} and "case_id" not in line


def test_an_unexpected_error_is_reported_by_its_type_and_never_by_its_message(tmp_path, fake_compass, monkeypatch, capsys):
    monkeypatch.setenv("FAKE_CRASH", "raise")
    argv = staged(tmp_path, [trajectory("t1")], {"t1": {"case_id": "c", "evaluator_results": {}}})
    assert helper_main().main(argv) == 1
    done = report(tmp_path)
    assert done == {"stage": "failed", "error": "RuntimeError"}
    streams = capsys.readouterr()
    assert "SECRET-TASK-CONTENT" not in streams.out + streams.err and "RuntimeError" in streams.err


def test_the_output_is_read_back_with_compass_own_loader(tmp_path, fake_compass, monkeypatch):
    argv = staged(tmp_path, [trajectory("t1")], {"t1": {"case_id": "c", "evaluator_results": {}}})

    def broken(self):
        raise ValueError("not a canonical trace: SECRET-TASK-CONTENT")
    helper = helper_main()
    import trace_ingest.loaders.fs as fs
    monkeypatch.setattr(fs.FSDataLoader, "load", broken)
    assert helper.main(argv) == 1 and report(tmp_path) == {"stage": "failed", "error": "ValueError"}


def run_as_uv_does(tmp_path, crash):
    import os
    argv = staged(tmp_path, [trajectory("t1")], {"t1": {"case_id": "c", "evaluator_results": {}}})
    env = {**os.environ, "PYTHONPATH": str(FAKES), "FAKE_CRASH": crash}
    return subprocess.run([sys.executable, "-P", str(HELPER), *argv], env=env, capture_output=True, text=True, check=False)


def test_the_report_says_started_before_anything_is_loaded(tmp_path):
    done = run_as_uv_does(tmp_path, "exit")
    assert done.returncode == 9 and report(tmp_path) == {"stage": "started"}


def test_run_as_uv_runs_it_converts_and_exits_zero(tmp_path):
    done = run_as_uv_does(tmp_path, "")
    assert done.returncode == 0 and report(tmp_path)["stage"] == "done" and "SECRET-TASK-CONTENT" not in done.stdout + done.stderr


def test_the_helper_is_standalone_and_imports_compass_only_when_it_runs():
    tree = ast.parse(HELPER.read_text(encoding="utf-8"))
    top = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    names = {alias.name.split(".")[0] for node in top if isinstance(node, ast.Import) for alias in node.names}
    names |= {node.module.split(".")[0] for node in top if isinstance(node, ast.ImportFrom) and node.module}
    assert not names & {"trace_ingest", "compass", "sai_loop"}, names
    assert all(node.level == 0 for node in top if isinstance(node, ast.ImportFrom))
    assert "trace_ingest" in HELPER.read_text(encoding="utf-8")


def test_blank_lines_are_skipped_and_a_second_trace_for_a_line_is_rejected(tmp_path, fake_compass, monkeypatch):
    argv = staged(tmp_path, [trajectory("t1")], {"t1": {"case_id": "c", "evaluator_results": {}}})
    (tmp_path / "in.jsonl").write_text("\n" + (tmp_path / "in.jsonl").read_text(encoding="utf-8") + "\n   \n", encoding="utf-8")
    assert helper_main().main(argv) == 0 and report(tmp_path)["traces"] == 1
    monkeypatch.setenv("FAKE_CRASH", "two")
    assert helper_main().main(argv) == 0
    done = report(tmp_path)
    assert done["rejected"] == [{"id": "t1", "error": "UnexpectedTraceCount"}] and done["entries"] == []


def test_a_read_back_that_counts_differently_is_a_failure(tmp_path, fake_compass, monkeypatch):
    argv = staged(tmp_path, [trajectory("t1")], {"t1": {"case_id": "c", "evaluator_results": {}}})
    helper = helper_main()
    import trace_ingest.loaders.fs as fs
    monkeypatch.setattr(fs.FSDataLoader, "load", lambda self: [])
    assert helper.main(argv) == 1 and report(tmp_path) == {"stage": "failed", "error": "ValueError"}
