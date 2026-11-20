"""The summary files `report` writes beside report.html, pinned: summary.md (the review as a doc), summary.json (the same as
data) and suggestions.json (the follow-up), with the analysis.yaml they come from. They're kept in fixtures/summary-files,
so a change to what the engine writes there fails this test until it is meant. After a deliberate change:
UPDATE_SUMMARY_FILES=1 uv run pytest tests/test_summary_files.py, then review the diff of the fixtures."""

import copy
import json
import os
from pathlib import Path

from tests.traces import LABEL, VALID, cli, rewrite_stacks, write_analysis

KEPT = Path(__file__).parent / "fixtures" / "summary-files"
FILES = ("analysis.yaml", "summary.md", "summary.json", "suggestions.json")
GENERATED = "2026-10-30T02:15:00+00:00"          # the digest's day, which summary.md carries: the same on any day


def kept_analysis() -> dict:
    """A customer review with every part the summary files carry: a documentation link, a recommendation that names a
    stack and one that says none fits, and an action with an owner and a date."""
    data = copy.deepcopy(VALID)
    data["recommendations"][0]["nvidia"] = [{"url": "https://docs.nvidia.com/nim/x", "title": "NIM docs", "why": "fits"}]
    data["recommendations"].append({
        "id": "R2", "title": "Keep the shared prompt prefix cacheable", "priority": "next", "effort": "M",
        "addresses": ["F1"], "steps": ["Keep the system prompt and the tool list first, in a fixed order."],
        "expected": "More of each prompt is read from the cache.",
        "stack": [{"id": "synthetic-serving", "how": "Serves each call from the prefix it already holds."}]})
    data["suggestions"] = [
        {"id": "S1", "kind": "action", "text": "Share R1 with their team.", "reason": "It fixes the biggest cost.",
         "addresses": ["R1"], "owner": "Vu", "due": "2026-11-06"},
    ]
    return data


def test_the_summary_files_are_as_kept(tmp_path, flagged_trace):
    source = tmp_path / "exports" / "flagged.json"
    source.parent.mkdir()
    source.write_text(json.dumps(flagged_trace))
    review = tmp_path / "review"
    done = cli("digest", source, "--out", review, "--label", LABEL, "--tokenizer", "chars")
    assert done.returncode == 0, done.stderr
    rewrite_stacks(review)                       # the synthetic catalog: these files don't change when the shipped one does
    digest = review / "digest.json"
    digest.write_text(json.dumps({**json.loads(digest.read_text()), "generated": GENERATED}))
    write_analysis(review, kept_analysis())
    done = cli("report", review)
    assert done.returncode == 0, done.stdout + done.stderr
    if os.environ.get("UPDATE_SUMMARY_FILES") == "1":    # only 1 rewrites the files: 0, false and an empty value don't
        KEPT.mkdir(exist_ok=True)
        for name in FILES:
            (KEPT / name).write_bytes((review / name).read_bytes())
    for name in FILES:
        assert (KEPT / name).is_file(), f"no fixtures/summary-files/{name}: run with UPDATE_SUMMARY_FILES=1"
        assert (review / name).read_bytes() == (KEPT / name).read_bytes(), (
            f"{name} isn't what was kept: if the change is meant, run with UPDATE_SUMMARY_FILES=1 and review the diff")
