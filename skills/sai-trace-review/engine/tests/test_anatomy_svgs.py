"""The anatomy's pictures: how work moves (a map), every turn at a glance (strips), one turn step by step."""

import re

from sai_trace.anatomy import configurations
from sai_trace.anatomy_svgs import flow_svg, sequence_svg, strips_svg
from sai_trace.digest import digest_trace
from sai_trace.load import normalize
from sai_trace.tokens import get_tokenizer

from tests.traces import (
    agent_session_trace,
    agent_trace,
    other_agent_trace,
)

CALL = {"tool": "x", "source": "other", "server": None, "place": "other", "action": "other", "folder": None,
        "folders": [], "programs": [], "scripts": [], "skill": None, "out_chars": 0, "result_chars": 5,
        "escaped": False, "evicted": False, "evicted_to": None, "read_back": False, "truncated": False, "cut": 0,
        "error": False, "dur_s": None}


def digests() -> list[dict]:
    return [digest_trace(normalize(raw, label, f"{label}.json"), get_tokenizer("chars"))
            for label, raw in (("agent", agent_trace()), ("session", agent_session_trace()),
                               ("other", other_agent_trace()))]


def first_agent() -> dict:
    return configurations(digests())[0]


def boxes(svg: str) -> dict[str, float]:
    return {place: float(x) for place, x in re.findall(
        r'<g class="place" data-place="([^"]+)"><title>[^<]*</title><rect class="[^"]*" x="([\d.]+)"', svg)}


def edge(svg: str, place: str) -> str:
    return re.search(rf'<path class="edge[^"]*" data-edge="{re.escape(place)}"[^>]*>', svg).group(0)


def test_flow_map_places_and_connectors():
    svg = flow_svg(first_agent(), "vendor/model-x", {"mcp:kb": "knowledge · Searches the store."}, {}, "flow-1")
    places = boxes(svg)
    assert {"mcp:kb", "mcp:web", "skills", "shell", "client", "planning", "files:/tmp"} <= set(places)
    centre = float(re.search(r'<g class="model"><title>[^<]*</title><rect class="[^"]*" x="([\d.]+)"', svg).group(1))
    assert places["mcp:kb"] < centre < places["files:/tmp"]
    assert places["skills"] < centre < places["shell"]
    assert "3 calls" in svg and "knowledge · Searches the store." in svg
    assert "marker-end" in edge(svg, "mcp:kb") and "marker-start" not in edge(svg, "mcp:kb")      # results come in
    assert "marker-end" in edge(svg, "planning") and "marker-start" not in edge(svg, "planning")  # the plan goes out
    assert "marker-end" in edge(svg, "shell") and "marker-start" in edge(svg, "shell")            # runs go both ways
    assert "moved to a file" in svg and "read back" in svg
    assert "2 calls · 1 error" in svg                                                             # the failed edit
    assert re.search(r'data-place="mcp:web"><title>[^<]*</title><rect class="box idle"', svg) and "never called" in svg


def test_flow_map_badge_links():
    svg = flow_svg(first_agent(), "vendor/model-x", {}, {"mcp:kb": "F1", "mcp:web": "F2"}, "flow-1")
    assert '<a href="#F1">' in svg and 'class="box flagged"' in svg
    assert '<a href="#F2">' not in svg                    # web was never called: no badge on an idle box


def test_strips_chips_and_legend():
    turns = digests()[0]["agent"]["turns"]
    rows = [{"label": f"agent · turn {t['index']}", "steps": [s["calls"] for s in t["steps"]]} for t in turns]
    svg = strips_svg(rows)
    calls = sum(len(s["calls"]) for t in turns for s in t["steps"])
    answers = sum(1 for t in turns for s in t["steps"] if not s["calls"])
    assert svg.count('class="chip ') == calls + answers
    assert 'class="chip answer"' in svg and 'class="chip s2 err"' in svg and "✗" in svg
    for label in ("MCP servers", "Sandbox: files and shell", "Skills", "Client", "Other tools"):
        assert label in svg
    assert svg.count("<title>") > calls


def test_sequence_collapses_and_caps():
    turn = digests()[0]["agent"]["turns"][0]
    svg = sequence_svg(turn, "Drafting the memo", "seq-1")
    assert "×5" in svg and "build.py" in svg and "Jane" not in svg
    assert re.search(r'<text class="lbl"[^>]*>execute build\.py ×5 → [^<]*back</text>', svg)
    assert svg.count('<g class="call') == sum(len(s["calls"]) for s in turn["steps"]) - 4
    many = {"index": 9, "key": "k",
            "steps": [{"n": i + 1, "calls": [dict(CALL, tool=f"tool_{i}")], "text_chars": 0} for i in range(70)]}
    svg = sequence_svg(many, "Many calls", "seq-2")
    assert svg.count('<g class="call') == 45 and "… 25 more calls" in svg
    assert float(re.search(r'viewBox="0 0 \d+ (\d+)"', svg).group(1)) <= 1300      # one printed page


def test_svgs_escape_labels():
    call = dict(CALL, tool="<b>", source="files", place="files:/tmp/{name}", folder="/tmp/{name}", action="read")
    turn = {"index": 1, "key": "k", "steps": [{"n": 1, "calls": [call], "text_chars": 0}]}
    svg = sequence_svg(turn, "t", "seq-3") + strips_svg([{"label": "<i>", "steps": [[call]]}])
    assert "<b>" not in svg and "&lt;b&gt;" in svg and "{name}" in svg and "<i>" not in svg


def test_flow_map_wraps_long_model_names():
    svg = flow_svg(first_agent(), "deepseek-ai/DeepSeek-V4-Flash", {}, {}, "flow-1")
    model = re.search(r'<g class="model">.*?</g>', svg).group(0)
    assert "DeepSeek-V4-Flash" in model and "…" not in model
