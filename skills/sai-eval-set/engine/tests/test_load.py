"""Loading Langfuse exports into a layered span tree: the loader tests of sai-trace-review's test_tree.py."""

import json

import pytest
from sai_evalset.load import TraceFormatError, load_file, normalize

from tests.traces import build_trace, harness_rows


def test_load_accepts_dict_list_and_data_wrapper(tmp_path, harness_trace):
    one = tmp_path / "one.json"
    one.write_text(json.dumps(harness_trace))
    many = tmp_path / "many.json"
    many.write_text(json.dumps([harness_trace, harness_trace]))
    wrapped = tmp_path / "wrapped.json"
    wrapped.write_text(json.dumps({"data": [harness_trace, harness_trace]}))
    assert [len(load_file(p)) for p in (one, many, wrapped)] == [1, 2, 2]


def test_load_rejects_id_only_observations(tmp_path):
    bad = tmp_path / "ids.json"
    bad.write_text(json.dumps({"id": "t", "observations": ["obs-1", "obs-2"]}))
    with pytest.raises(TraceFormatError, match="observations"):
        load_file(bad)
    empty = tmp_path / "none.json"
    empty.write_text(json.dumps({"id": "t"}))
    with pytest.raises(TraceFormatError, match="observations"):
        load_file(empty)


def test_layers(harness_trace):
    trace = normalize(harness_trace, "t1", "t1.json")
    layer = {n.id: n.layer for n in trace.nodes}
    assert layer["graph-chain-001"] == "graph"
    assert layer["mw-before-0001"] == layer["mw-after-00001"] == layer["mw-agent-00001"] == "middleware"
    assert layer["model-chain-001"] == layer["model-chain-002"] == "model"
    assert layer["gen-wrap-00001"] == layer["gen-client-0001"] == "llm"
    assert layer["tools-chain-001"] == "tools"
    assert layer["tool-search-001"] == "tool"
    assert layer["code-span-0001"] == layer["send-span-0001"] == layer["root-span-0001"] == "harness"


def test_rows_fixture_is_well_formed():
    ids = [r[0] for r in harness_rows()]
    assert len(ids) == len(set(ids))


def test_naive_timestamps_count_as_utc():
    raw = build_trace([("root-span-0001", None, "SPAN", "root", 0.0, 2.0, {}),
                       ("child-span-001", "root-span-0001", "SPAN", "child", 0.5, 1.5, {})])
    raw["observations"][1]["startTime"] = raw["observations"][1]["startTime"].replace("Z", "")
    trace = normalize(raw, "t", "t.json")
    assert trace.by_id["child-span-001"].dur == pytest.approx(1.0, abs=0.001)
