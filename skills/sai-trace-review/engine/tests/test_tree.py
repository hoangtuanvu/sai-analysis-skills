"""Loading Langfuse exports into a layered span tree, and where a turn's time goes."""

import json

import pytest
from sai_trace.load import TraceFormatError, load_file, normalize
from sai_trace.timing import BUCKETS, breakdown, gaps, self_times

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


def test_self_times_and_gap(harness_trace):
    trace = normalize(harness_trace, "t1", "t1.json")
    selfs = self_times(trace)
    assert selfs["gen-client-0001"] == pytest.approx(1.47, abs=0.001)
    found = [g for g in gaps(trace) if g["node"] == "agent-span-0001"]
    assert found and found[0]["start"] == pytest.approx(0.15, abs=0.001)
    assert found[0]["dur"] == pytest.approx(0.85, abs=0.01)


def test_breakdown_sums_to_total(harness_trace):
    trace = normalize(harness_trace, "t1", "t1.json")
    parts = breakdown(trace)
    assert parts["total"] == pytest.approx(5.0, abs=0.001)
    assert abs(sum(parts[b] for b in BUCKETS) - parts["total"]) < 0.001
    assert parts["model"] == pytest.approx(2.89, abs=0.02)
    assert parts["tools"] == pytest.approx(0.48, abs=0.01)
    assert parts["untraced"] >= 0.85


def test_tolerates_missing_fields():
    rows = [
        ("root-span-0001", None, "SPAN", "root", 0.0, 2.0, {}),
        ("open-span-0001", "root-span-0001", "SPAN", "never-closed", 0.5, None, {"usageDetails": None}),
        ("model-chain-001", "root-span-0001", "CHAIN", "model", 1.0, 1.5,
         {"metadata": json.dumps({"langgraph_node": "model"}), "input": None}),
        ("odd-meta-00001", "root-span-0001", "SPAN", "odd", 1.6, 1.7, {"metadata": "not json at all"}),
    ]
    trace = normalize(build_trace(rows), "t", "t.json")
    assert trace.by_id["open-span-0001"].dur == 0
    assert trace.by_id["model-chain-001"].layer == "model"
    assert trace.by_id["odd-meta-00001"].meta == {}
    assert abs(sum(breakdown(trace)[b] for b in BUCKETS) - breakdown(trace)["total"]) < 0.001


def test_parallel_children_and_skew():
    rows = [
        ("root-span-0001", None, "SPAN", "root", 2.4, 3.2, {}),
        ("tools-chain-001", "root-span-0001", "CHAIN", "tools", 2.5, 3.1, {"metadata": {"langgraph_node": "tools"}}),
        ("tool-a-0000001", "tools-chain-001", "TOOL", "search", 2.5, 3.0, {}),
        ("tool-b-0000001", "tools-chain-001", "TOOL", "fetch", 2.6, 3.2, {}),
    ]
    trace = normalize(build_trace(rows), "t", "t.json")
    parts = breakdown(trace)
    assert parts["tools"] == pytest.approx(0.6, abs=0.001)
    assert all(v >= 0 for v in self_times(trace).values())
    assert abs(sum(parts[b] for b in BUCKETS) - parts["total"]) < 0.001


def test_rows_fixture_is_well_formed():
    ids = [r[0] for r in harness_rows()]
    assert len(ids) == len(set(ids))


def test_a_leaf_span_is_harness_work_not_untraced():
    rows = [("root-span-0001", None, "SPAN", "root", 0.0, 1.0, {}),
            ("send-span-0001", "root-span-0001", "SPAN", "send_message", 0.2, 0.8, {})]
    trace = normalize(build_trace(rows), "t", "t.json")
    assert [g["node"] for g in gaps(trace)] == ["root-span-0001", "root-span-0001"]
    parts = breakdown(trace)
    assert parts["harness"] == pytest.approx(0.6, abs=0.001)
    assert parts["untraced"] == pytest.approx(0.4, abs=0.001)


def test_a_typed_harness_without_a_graph_is_harness():
    rows = [("agent-root-0001", None, "AGENT", "agent", 0.0, 10.0, {}),
            ("chat-gen-00001", "agent-root-0001", "GENERATION", "chat", 2.0, 5.0, {}),
            ("chain-model-01", "agent-root-0001", "CHAIN", "model", 6.0, 6.5, {})]
    trace = normalize(build_trace(rows), "t", "t.json")
    layers = {n.id: n.layer for n in trace.nodes}
    assert layers == {"agent-root-0001": "harness", "chat-gen-00001": "llm", "chain-model-01": "harness"}
    parts = breakdown(trace)
    assert parts["model"] == pytest.approx(3.0, abs=0.001)
    assert parts["untraced"] == pytest.approx(6.5, abs=0.001)
    assert parts["framework"] == 0


def test_naive_timestamps_count_as_utc():
    raw = build_trace([("root-span-0001", None, "SPAN", "root", 0.0, 2.0, {}),
                       ("child-span-001", "root-span-0001", "SPAN", "child", 0.5, 1.5, {})])
    raw["observations"][1]["startTime"] = raw["observations"][1]["startTime"].replace("Z", "")
    trace = normalize(raw, "t", "t.json")
    assert trace.by_id["child-span-001"].dur == pytest.approx(1.0, abs=0.001)
