"""The report: script-free HTML with the reconstructed lanes, timelines and context bars, filled from the digest."""

import copy
import hashlib
import json
import os
import re
import xml.etree.ElementTree as ET

import pytest
from markupsafe import escape
from sai_trace.report import (
    _agent_context,
    _params,
    _turn_label,
    _visible_text,
    render,
    to_pdf,
)
from sai_trace.stacks import load_catalog
from sai_trace.stacks import snapshot as catalog_snapshot
from sai_trace.svgs import lanes_svg

from tests.traces import (
    AGENT_VALID,
    FINDING_F2,
    STACKS,
    VALID,
    build_trace,
    clean_rows,
    cli,
    fake_resolve,
    make_agent_run,
    make_review_run,
    make_run,
    rewrite_stacks,
    stack_rec,
    write_analysis,
)

SECTIONS = ("summary", "harness", "time", "context", "findings", "recommendations", "questions", "appendix")


def describe(ref: str) -> str | None:
    return {"stack:demo/concept:public-one": "Public demo concept"}.get(ref)


@pytest.fixture
def run(tmp_path, flagged_trace):
    run = make_run(tmp_path, {"flagged": flagged_trace})
    write_analysis(run, VALID)
    return run


def rendered(run) -> str:
    return render(run, resolve=fake_resolve, describe=describe).read_text()


def test_report_sections_and_svgs(run):
    html = rendered(run)
    for section in SECTIONS:
        assert f'id="{section}"' in html, section
    assert html.count("<svg") >= 4
    assert 'id="F1"' in html and 'id="R1"' in html
    assert "Public demo concept" in html
    assert "in one trace" in html                      # the model-calls tile names the busiest trace too


def test_report_is_script_free_and_masked(run, tmp_path):
    html = rendered(run)
    assert "<script" not in html.lower()
    assert not re.search(r"""(?:src|srcset)\s*=\s*["']?https?://""", html)
    assert "<link" not in html.lower()
    assert "person@example.com" not in html and "0912345678" not in html
    assert str(tmp_path) not in html


def test_placeholders_are_filled(run):
    html = rendered(run)
    assert "5.0 s" in html and "{{" not in html


def test_lanes_mark_findings_and_loops():
    svg = lanes_svg(VALID["harness"]["lanes"], {"F1": {"severity": "high"}})
    assert 'href="#F1"' in svg and "⚠ F1" in svg and "loop" in svg
    ET.fromstring(svg)


def test_labels_are_escaped():
    label = 'A < B & "C" — Thủ tục'
    svg = lanes_svg([{"name": label, "steps": [{"label": 'x < y & "z"', "note": "Thủ tục <b>bold</b>"}]}], {})
    texts = " ".join("".join(node.itertext()) for node in ET.fromstring(svg).iter())
    assert 'A < B & "C"' in texts and "Thủ tục <b>bold</b>" in texts
    assert "<b>" not in svg


def test_render_refuses_on_check_errors(run):
    data = copy.deepcopy(VALID)
    data["recommendations"][0]["addresses"] = ["F9"]
    write_analysis(run, data)
    with pytest.raises(ValueError, match="check"):
        render(run, resolve=fake_resolve, describe=describe)
    assert not (run / "report.html").exists()


def test_render_checks_the_very_bytes_it_renders(run, monkeypatch):
    """render reads analysis.yaml once, checks those bytes and renders them: an edit made to the file after the check
    (here, the moment check returns) reaches neither the page nor the summary files, whose hash names the bytes
    checked. The edit would fail the check: it names a person, and addresses a finding there isn't."""
    from sai_trace import report

    checked_bytes = (run / "analysis.yaml").read_bytes()
    real_check = report.check

    def check_then_edit(*args, **kwargs):
        problems = real_check(*args, **kwargs)
        edited = copy.deepcopy(VALID)
        edited["title"] = "Unchecked title by Jane Roe"
        edited["recommendations"][0]["addresses"] = ["F9"]
        write_analysis(run, edited)
        return problems

    monkeypatch.setattr(report, "check", check_then_edit)
    page = render(run, resolve=fake_resolve, describe=describe, review_id="run", batch_label="Synthetic",
                  people=["Jane Roe"]).read_text()
    assert "Unchecked title" not in page and VALID["title"] in page
    assert (run / "analysis.yaml").read_bytes() != checked_bytes                      # the file was edited, after all
    summary = json.loads((run / "summary.json").read_text())
    assert summary["analysisSha256"] == hashlib.sha256(checked_bytes).hexdigest()
    assert "Unchecked title" not in (run / "summary.md").read_text()


def test_pdf_without_chrome(run, tmp_path, monkeypatch, flagged_trace):
    monkeypatch.setenv("SAI_CHROME", str(tmp_path / "no-chrome-here"))
    html = render(run, resolve=fake_resolve, describe=describe)
    assert to_pdf(html) is None and not html.with_suffix(".pdf").exists()
    review = make_review_run(tmp_path / "cli", {"flagged": flagged_trace})
    data = copy.deepcopy(VALID)
    data["recommendations"][0].pop("nvidia")
    write_analysis(review.review_dir, data)
    env = {**os.environ, "SAI_CHROME": str(tmp_path / "no-chrome-here")}
    done = cli("report", review.review_dir, "--pdf", env=env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "PDF skipped" in done.stderr and (review.review_dir / "report.html").is_file()


def test_the_header_names_the_audience_only_when_it_isnt_the_customer(run):
    """A review of this kit is for the customer, which goes without saying; an internal one says so."""
    assert "for: customer" not in rendered(run)
    data = copy.deepcopy(VALID)
    data["audience"], data["level"] = "internal", "internal"
    write_analysis(run, data)
    assert "level: internal · for: internal" in rendered(run)


def test_title_and_lanes_are_filled(run):
    data = copy.deepcopy(VALID)
    data["title"] = "Review of a {{traces[0].timing.total|s}} turn"
    data["harness"]["lanes"][0]["steps"][0]["note"] = "takes {{traces[0].timing.total|s}}"
    write_analysis(run, data)
    html = render(run, resolve=fake_resolve, describe=describe).read_text()
    assert "{{" not in html and "Review of a 5.0 s turn" in html and "takes 5.0 s" in html


def test_render_refuses_personal_data_from_the_digest(run):
    digest = json.loads((run / "digest.json").read_text())
    digest["traces"][0]["file"] = "person@example.com.json"
    (run / "digest.json").write_text(json.dumps(digest))
    with pytest.raises(ValueError, match="personal data"):
        render(run, resolve=fake_resolve, describe=describe)
    assert not (run / "report.html").exists()


def test_a_failed_print_leaves_no_old_pdf(run, tmp_path):
    html = render(run, resolve=fake_resolve, describe=describe)
    stale = html.with_suffix(".pdf")
    stale.write_bytes(b"%PDF-1.4 old")
    chrome = tmp_path / "fake-chrome"
    chrome.write_text("#!/bin/sh\nexit 1\n")
    chrome.chmod(0o755)
    assert to_pdf(html, chrome=str(chrome)) is None and not stale.exists()


OUTPUTS = ("report.html", "summary.md", "summary.json", "suggestions.json")


def outputs(run) -> dict[str, bytes]:
    return {name: (run / name).read_bytes() for name in OUTPUTS}


def test_a_failed_write_leaves_the_previous_outputs_whole(run, monkeypatch):
    """Item 9: render encodes every output before it writes any, then writes each to a file of its own beside it and
    moves it into place: an output that can't be encoded (half of a character, past a check that missed it), a folder
    that can't be written, or a move that fails part way leaves no output empty or cut, and no file left over."""
    from sai_trace import report

    def rendering():
        return render(run, resolve=fake_resolve, describe=describe, review_id="run", batch_label="Synthetic")

    rendering()
    before, listing = outputs(run), sorted(path.name for path in run.iterdir())
    monkeypatch.setattr(report, "check", lambda *args, **kwargs: [])
    data = copy.deepcopy(VALID)
    data["title"] = "Synthetic harness review \ud83d"
    write_analysis(run, data)
    with pytest.raises(ValueError, match="lone surrogate"):
        rendering()
    assert outputs(run) == before and sorted(path.name for path in run.iterdir()) == listing
    monkeypatch.undo()
    data["title"] = "A second title"
    write_analysis(run, data)
    run.chmod(0o555)                                                    # a folder that can't be written
    try:
        with pytest.raises(OSError):
            rendering()
    finally:
        run.chmod(0o755)
    assert outputs(run) == before and sorted(path.name for path in run.iterdir()) == listing
    moved: list[str] = []
    real_replace = os.replace

    def fails_second(source, target):
        moved.append(os.path.basename(target))
        if len(moved) == 2:
            raise OSError("no space left on the device")
        real_replace(source, target)

    monkeypatch.setattr(os, "replace", fails_second)
    with pytest.raises(OSError, match="no space"):
        rendering()
    monkeypatch.undo()
    after = outputs(run)
    assert moved[:2] == ["report.html", "summary.md"] and sorted(path.name for path in run.iterdir()) == listing
    assert b"A second title" in after["report.html"]                       # moved into place, whole
    assert {name: after[name] for name in OUTPUTS[1:]} == {name: before[name] for name in OUTPUTS[1:]}


# ---- an estimate is shown as one ---------------------------------------------------------------------------------

def composed(prompt: int, overhead: int, reliable: bool, scale: float | None = 1.0) -> dict:
    """A model call as the tiles read it: its measured prompt and its composition, an estimate where not reliable."""
    return {"prompt_tokens": prompt, "composition": {"system": 100, "tool_schemas": 0, "conversation": 0,
                                                     "tool_results": 0, "escape_overhead": overhead, "scale": scale,
                                                     "reliable": reliable, "method": "chars estimate"}}


def escape_tile(*calls: dict):
    from sai_trace.report import _tiles

    found = [tile for tile in _tiles({"aggregate": {}, "traces": [{"llm_calls": list(calls), "flags": []}]})
             if tile[0] == "Escape overhead, largest"]
    return found[0][1:] if found else None


def test_the_escape_overhead_tile_takes_only_measured_calls():
    """Item 4: the largest escape overhead is a measure only on a call whose composition is reliable; where no call
    with escapes has one, the tile says "–" and that the overhead is only an estimate, never an estimate as a
    measure."""
    assert escape_tile(composed(1000, 100, True), composed(1000, 490, False)) == ("10%", "of one call's prompt tokens")
    value, note = escape_tile(composed(1000, 0, True), composed(1000, 490, False, 10.1), composed(500, 50, False, None))
    assert value == "–" and "estimate" in note, note
    assert escape_tile(composed(1000, 0, True), composed(1000, 0, False)) is None


def test_the_composition_table_and_figure_mark_an_estimate(run, tmp_path, harness_trace):
    """Item 4: where a call's composition is an estimate, the report says so wherever it shows it: the table marks its
    parts ~, and its total where it wasn't scaled to a measured prompt, beside a scale marked ⚠ (`not scaled` where
    there is none), and the figure's parts read ~ and an estimate. A reliable call's row is as it was."""
    from sai_trace.report import _tables
    from sai_trace.svgs import composition_svg

    digest = json.loads((run / "digest.json").read_text())
    reliable = _tables(digest)["parts"][1]                         # the flagged trace's second call: reliable
    assert not any(cell.startswith("~") for cell in reliable) and not reliable[-1].endswith("⚠"), reliable
    (tmp_path / "harness").mkdir()
    harness = make_run(tmp_path / "harness", {"harness": harness_trace})
    digest = json.loads((harness / "digest.json").read_text())
    digest["traces"][0]["llm_calls"][0]["composition"]["scale"] = None
    rows = _tables(digest)["parts"]
    for row, scaled in zip(rows, (False, True), strict=True):
        parts, total, scale = row[1:-2], row[-2], row[-1]
        assert all(cell.startswith("~") for cell in parts if cell != "0"), row
        assert total.startswith("~") != scaled and scale.endswith("⚠"), row
    assert rows[0][-1] == "not scaled ⚠" and rows[1][-1] == "10.14 ⚠"
    calls = [(f"call {i}", call) for i, call in enumerate(digest["traces"][0]["llm_calls"], 1)]
    titles = re.findall(r"<title>([^<]*)</title>", composition_svg(calls))
    assert titles and all(" ~" in title and "an estimate" in title for title in titles if " · " in title), titles


def test_a_report_of_estimates_only_says_so_in_its_tile(tmp_path, harness_trace):
    """The harness trace's calls are both estimates: the tile shows none as measured."""
    (tmp_path / "harness").mkdir()
    harness = make_run(tmp_path / "harness", {"harness": harness_trace})
    data = copy.deepcopy(VALID)
    data["findings"][0]["evidence"] = [{"trace": "harness", "flag": "escaped-tool-results"}]
    data["findings"][0]["detail"] = "About {{traces[0].llm_calls[1].composition.escape_overhead|int}} escape tokens."
    write_analysis(harness, data)
    text = re.sub(r"\s+", " ", _visible_text(render(harness, resolve=fake_resolve, describe=describe).read_text()))
    tile = text[text.index("Escape overhead, largest"):][:120]
    assert tile.startswith("Escape overhead, largest – ") and "%" not in tile.split("High-severity")[0], tile


def test_an_evidence_metric_that_is_an_estimate_is_shown_as_one(tmp_path, harness_trace, run):
    """A finding's evidence shows the value of the metric it cites: where that is an estimate (a part of an unreliable
    composition, or the escape overhead the flag takes from one), the value is marked ~ and said to be one."""
    (tmp_path / "harness").mkdir()
    harness = make_run(tmp_path / "harness", {"harness": harness_trace})
    cited = "traces[0].llm_calls[1].composition.escape_overhead"
    data = copy.deepcopy(VALID)
    data["findings"][0]["evidence"] = [{"trace": "harness", "flag": "escaped-tool-results"},
                                       {"trace": "harness", "observation": "gen-client-0002", "metric": cited},
                                       {"trace": "harness", "metric": "traces[0].flags[0].metrics.max_overhead_tokens"},
                                       {"trace": "harness", "metric": "traces[0].llm_calls[1].prompt_tokens"}]
    write_analysis(harness, data)
    text = re.sub(r"\s+", " ", _visible_text(render(harness, resolve=fake_resolve, describe=describe).read_text()))
    assert f"{cited} = ~5,058, an estimate" in text
    assert "traces[0].flags[0].metrics.max_overhead_tokens = ~5,058, an estimate" in text
    assert "traces[0].llm_calls[1].prompt_tokens = 10,400" in text and "10,400, an estimate" not in text
    data = copy.deepcopy(VALID)                                     # the flagged trace's second call is reliable
    data["findings"][0]["evidence"].append({"trace": "flagged", "metric": cited})
    write_analysis(run, data)
    page = re.sub(r"\s+", " ", _visible_text(rendered(run)))
    assert f"{cited} = 500" in page and "an estimate" not in page.split(f"{cited} = 500")[1][:20]


# ---- inside the agent -------------------------------------------------------------------------------------------

@pytest.fixture
def agent_run(tmp_path):
    return make_agent_run(tmp_path)


def test_report_has_the_agent_section(agent_run):
    page = rendered(agent_run)
    assert 'id="agent"' in page and "Inside the agent" in page
    assert page.index('id="harness"') < page.index('id="agent"') < page.index('id="time"')
    assert page.count('class="chart flow"') == 2 and page.count('class="chart strips"') == 1
    assert page.count('class="chart sequence"') == 1 and "Drafting the memo" in page
    assert "Searches the document store." in page and "Memo bot" in page and "Scan bot" in page
    assert "mcp__ocr__read" in page and "mcp__web__search" in page        # what the second agent adds and lacks
    assert "Results move through the sandbox" in page and "how the MCP servers are connected" in page
    assert 'href="#F1"' in page and 'href="#F2"' in page                     # badges on kb and the shell
    assert "{{" not in page and "6 shell calls" in page
    assert "search (kb)" in page and "search (web)" in page             # MCP tools name their server


def test_overrides_move_tools(agent_run):
    page = rendered(agent_run)
    assert 'data-place="platform"' in page and 'data-place="other"' not in page


def test_hidden_labels(agent_run):
    data = copy.deepcopy(AGENT_VALID)
    data["agent"]["hide"] = ["report-writer", "build.py", "uploads"]
    write_analysis(agent_run, data)
    page = rendered(agent_run)
    assert "{hidden}" in page and "/projects/{id}/{hidden}" in page
    for label in ("report-writer", "build.py", "uploads"):
        assert label not in page, label


def test_report_keeps_personal_labels_out(agent_run):
    page = rendered(agent_run)
    for held in ("jane.doe@example.com", "Jane Roe", "fix_jane", "sandbox.internal.example.com", "memo.docx",
                 "payload.json", "Bad Name With Spaces"):
        assert held not in page, held


def test_report_without_an_agent_block(run):
    page = rendered(run)
    assert 'id="agent"' in page and "Every turn at a glance" in page and "{{" not in page


def test_report_without_tools_has_no_agent_blocks(tmp_path):
    from sai_trace.digest import build

    raw = build_trace(clean_rows(), trace_id="trace-clean-001")
    path = tmp_path / "clean.json"
    path.write_text(json.dumps(raw))
    assert _agent_context(build([path], tokenizer="chars"), {}, {}) is None


def test_params_and_turn_labels():
    assert _params(["q"]) == "q" and _params(["a*", "b", "c"]) == "a*, b, c"
    assert _params(["a", "b*", "c", "d", "e"]) == "b*, +4 more" and _params([]) == ""
    assert _turn_label("t", {"index": 3, "steps": [{}]}) == "t · turn 3 · 1 step"
    assert _turn_label("t", {"index": 1, "steps": [{}, {}]}) == "t · turn 1 · 2 steps"



def test_hidden_labels_are_hidden_everywhere(agent_run):
    data = copy.deepcopy(AGENT_VALID)
    data["agent"]["hide"] = ["kb", "execute", "/projects/{id}/uploads"]
    data["summary"].append("The execute tool reads /projects/{id}/uploads before kb answers.")
    write_analysis(agent_run, data)
    text = _visible_text(rendered(agent_run))
    for label in ("kb", "execute"):
        assert not re.search(rf"(?<![A-Za-z0-9]){label}(?![A-Za-z0-9])", text), label
    assert "/projects/{id}/uploads" not in text and "search ({hidden})" in text


def test_roles_and_names_are_filled(agent_run):
    data = copy.deepcopy(AGENT_VALID)
    data["agent"]["servers"][0]["role"] = "Answered {{trace:agent.agent.servers.kb.calls|int}} searches."
    data["agent"]["names"]["agent-1"] = "Memo bot ({{trace:agent.agent.shell.calls|int}} shell runs)"
    write_analysis(agent_run, data)
    page = rendered(agent_run)
    assert "{{" not in page and "Answered 2 searches." in page and "Memo bot (6 shell runs)" in page


# ---- the NVIDIA stack ------------------------------------------------------------------------------------------------

HANDOFF = "handoff to the data and model owners"
KEPT = object()                                  # the digest's snapshot as `digest` wrote it: the shipped catalog's
ENTRY = {entry["id"]: entry for entry in STACKS["entries"]}


def link(url: str, text: str) -> str:
    """An outside link as the report writes it: in a tab of its own, which keeps the opener out."""
    return f'<a href="{url}" target="_blank" rel="noopener noreferrer">{text}</a>'


def flat(markup: str) -> str:
    """What a reader sees of some markup, on one line: its text, with no space before the punctuation that follows a
    tag."""
    return re.sub(r" ([:;,.])", r"\1", " ".join(_visible_text(markup).split()))


def part(page: str, pattern: str) -> str:
    return re.search(pattern, page, re.DOTALL).group(0)


def stack_section(page: str) -> str:
    return part(page, r'<section id="nvidia-stack">.*?</section>')


def article(page: str, rec_id: str) -> str:
    return part(page, rf'<article class="rec" id="{rec_id}">.*?</article>')


def row_of(section: str, name: str) -> str:
    """The table row of the stack with this name."""
    return re.search(rf"<tr>(?:(?!</tr>).)*?<strong>{re.escape(name)}</strong>.*?</tr>", section, re.DOTALL).group(0)


def stack_review(tmp_path, flagged_trace, *recs, snapshot=STACKS, **changes):
    """A review of the flagged trace whose digest keeps `snapshot` (the synthetic catalog; None leaves it out, as in a
    digest made before the catalog; KEPT leaves what `digest` wrote), with these recommendations and a second finding,
    F2, for them to address, and `changes` to the analysis's top-level fields."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    run = make_run(tmp_path, {"flagged": flagged_trace})
    if snapshot is not KEPT:
        rewrite_stacks(run, snapshot)
    data = copy.deepcopy(VALID)
    data["findings"].append(copy.deepcopy(FINDING_F2))
    data["recommendations"] = list(recs)
    data.update(changes)
    write_analysis(run, data)
    return run


def test_each_recommendation_shows_its_stack(tmp_path, flagged_trace):
    """Under its steps, a recommendation names the stack that carries its fix: "NVIDIA stack: <name> <label> — <how>",
    the name linked to the stack's documentation in a tab of its own, and the label (NVIDIA's own) only where the
    product has one. A recommendation no stack fits shows no such line: the section after them says so."""
    pointed = stack_rec(1, "synthetic-serving", "synthetic-router")
    pointed["nvidia"] = [{"ref": "stack:demo/concept:public-one", "why": "an example"}]       # a resolved ref stays
    run = stack_review(tmp_path, flagged_trace, pointed, stack_rec(2, "synthetic-cache", addresses=("F2",)),
                       stack_rec(3, addresses=("F2",)))
    page = rendered(run)
    first, second, third = (article(page, f"R{number}") for number in (1, 2, 3))
    assert link(ENTRY["synthetic-serving"]["doc"], "Synthetic Serving") in first
    assert link(ENTRY["synthetic-router"]["doc"], "Synthetic Router") in first
    assert link(ENTRY["synthetic-cache"]["doc"], "Synthetic Cache") in second
    assert flat(first).count("NVIDIA stack: ") == 2
    assert "NVIDIA stack: Synthetic Serving — synthetic-serving carries the fix of R1." in flat(first)   # GA: no label
    assert "NVIDIA stack: Synthetic Router preview — synthetic-router carries the fix of R1." in flat(first)
    assert "NVIDIA stack: Synthetic Cache beta — synthetic-cache carries the fix of R2." in flat(second)
    assert "NVIDIA stack" not in third
    # Under the steps and what is expected, ahead of the NVIDIA pointers, which stay for depth.
    assert first.index("The effect of R1") < first.index("NVIDIA stack:") < first.index("NVIDIA: Public demo concept")
    assert "{{" not in page


def test_the_stack_section_lists_fits_and_no_fits(tmp_path, flagged_trace):
    """Review Focus 5: after the recommendations, one row per stack that fits, in the order they first name it: the
    stack, the recommendations and findings it carries, the expected effect, and its documentation. A recommendation
    with no stack fit is never a row: it is listed under "No stack fit:" with its reason."""
    why = "The fix is the order of the agent's own prompt sections."
    run = stack_review(tmp_path, flagged_trace, stack_rec(1, "synthetic-serving", "synthetic-router"),
                       stack_rec(2, "synthetic-router", "synthetic-cache", addresses=("F2",)),
                       stack_rec(3, addresses=("F1", "F2"), why=why))
    page = rendered(run)
    assert page.index('id="recommendations"') < page.index('id="nvidia-stack"') < page.index('id="questions"')
    section = stack_section(page)
    assert "<h2>NVIDIA stack for this agent</h2>" in section
    assert re.findall(r"<strong>(Synthetic \w+)</strong>", section) == [
        "Synthetic Serving", "Synthetic Router", "Synthetic Cache"]
    serving, router, cache = (row_of(section, name) for name in ("Synthetic Serving", "Synthetic Router",
                                                                  "Synthetic Cache"))
    # What it carries: each recommendation with its title and the findings it addresses, and its expected effect.
    assert "R1 Fix number 1" in flat(serving) and "F1" in flat(serving) and "R2" not in flat(serving)
    assert "The effect of R1 shows in the next review." in flat(serving)
    assert "R1 Fix number 1" in flat(router) and "R2 Fix number 2" in flat(router)       # one row for both
    assert "F1" in flat(router) and "F2" in flat(router)
    assert "R1: The effect of R1 shows in the next review." in flat(router)
    assert "R2: The effect of R2 shows in the next review." in flat(router)
    assert "R1" not in flat(cache) and "R2 Fix number 2" in flat(cache) and "F2" in flat(cache)
    for row, name in ((serving, "synthetic-serving"), (router, "synthetic-router"), (cache, "synthetic-cache")):
        assert link(ENTRY[name]["doc"], ENTRY[name]["doc_title"]) in row          # its documentation, by its title
    assert 'href="#R1"' in serving and 'href="#F1"' in serving                    # to the recommendation and finding
    # The recommendation no stack fits is no row, and says why.
    assert all("R3" not in flat(row) for row in (serving, router, cache))
    assert f"No stack fit: R3 — {why}" in flat(section)
    # Each outside link opens in a tab of its own.
    for href, rest in re.findall(r'<a href="(https://[^"]*)"([^>]*)>', section):
        assert rest == ' target="_blank" rel="noopener noreferrer"', href


def test_a_review_where_every_stack_fits_lists_no_gaps_and_one_where_none_fits_lists_no_rows(tmp_path, flagged_trace):
    fits = stack_review(tmp_path / "fits", flagged_trace, stack_rec(1, "synthetic-serving"))
    section = stack_section(rendered(fits))
    assert "No stack fit" not in section and "<table" in section
    none = stack_review(tmp_path / "none", flagged_trace, stack_rec(1), stack_rec(2, addresses=("F2",)))
    section = stack_section(rendered(none))
    assert "<table" not in section and "No stack fit: R1 — " in flat(section) and "; R2 — " in flat(section)
    assert flat(section).endswith("NVIDIA stack catalog, reviewed 2026-10-15")          # it still says what it weighed


def test_the_section_shows_the_catalog_date(tmp_path, flagged_trace):
    """Review Focus 4: a catalog goes stale, so the page says how old the one it used is: the date the digest's snapshot
    records, which is the catalog the review was made with, not the one the engine ships now."""
    run = stack_review(tmp_path / "synthetic", flagged_trace, stack_rec(1, "synthetic-serving"))
    text = flat(stack_section(rendered(run)))
    assert text.endswith("NVIDIA stack catalog, reviewed 2026-10-15") and "2026-11-02" not in text
    catalog = load_catalog()
    run = stack_review(tmp_path / "shipped", flagged_trace, stack_rec(1, catalog.entries[0].id), snapshot=KEPT)
    assert flat(stack_section(rendered(run))).endswith(f"NVIDIA stack catalog, reviewed {catalog.reviewed}")


def test_a_data_model_stack_is_a_handoff_only_internally(tmp_path, flagged_trace):
    """Review Focus 3: model and data work belongs to other people, so an internal report frames a data-model stack's
    row as a handoff to its owners; a customer report shows no such framing and names no one."""
    recs = [stack_rec(1, "synthetic-serving", "synthetic-tuner")]
    internal = stack_section(rendered(stack_review(tmp_path / "internal", flagged_trace, *recs, audience="internal",
                                                   level="internal")))
    assert flat(row_of(internal, "Synthetic Tuner")).count(HANDOFF) == 1
    assert HANDOFF not in flat(row_of(internal, "Synthetic Serving"))      # an application stack is the user's own
    customer = stack_section(rendered(stack_review(tmp_path / "customer", flagged_trace, *recs)))
    assert "Synthetic Tuner" in customer and "owner" not in flat(customer) and "handoff" not in flat(customer).lower()


def test_a_label_shows_for_every_maturity_but_ga_and_unlabeled(tmp_path, flagged_trace):
    """NVIDIA's own label, where it gives one: preview, beta, early-access, deprecated. A GA product shows none, and
    neither does a product with no label: the report doesn't guess one."""
    run = stack_review(tmp_path, flagged_trace,
                       stack_rec(1, "synthetic-serving", "synthetic-guard"),
                       stack_rec(2, "synthetic-router", "synthetic-cache", addresses=("F2",)),
                       stack_rec(3, "synthetic-voice", "synthetic-legacy", addresses=("F2",)))
    page = rendered(run)
    section = stack_section(page)
    for name, label in (("Synthetic Router", "preview"), ("Synthetic Cache", "beta"),
                        ("Synthetic Voice", "early-access"), ("Synthetic Legacy", "deprecated")):
        assert f'<strong>{name}</strong> <span class="tag">{label}</span>' in row_of(section, name), name
        assert f"NVIDIA stack: {name} {label} — " in flat(page), name
    for name in ("Synthetic Serving", "Synthetic Guard"):
        assert re.search(rf"<strong>{name}</strong>(?! <span class=\"tag\">)", row_of(section, name)), name
    assert "unlabeled" not in page and '<span class="tag">ga</span>' not in page
    # A page on github.com/NVIDIA-AI-Blueprints is a documentation link like any other.
    assert link(ENTRY["synthetic-guard"]["doc"], ENTRY["synthetic-guard"]["doc_title"]) in row_of(
        section, "Synthetic Guard")


def test_a_report_of_a_digest_made_before_the_catalog_is_unchanged(tmp_path, flagged_trace):
    """Review Focus 1: a digest with no catalog snapshot gives no section, no stack line and no catalog date, with or
    without a stack fit in the analysis: there is nothing to hold it to, so nothing shows."""
    plain = copy.deepcopy(stack_rec(1))
    plain.pop("stack"), plain.pop("stack_why")
    for number, rec in enumerate((plain, stack_rec(1, "synthetic-serving"), stack_rec(1)), 1):
        run = stack_review(tmp_path / str(number), flagged_trace, rec, snapshot=None)
        page = rendered(run)
        assert 'id="nvidia-stack"' not in page and "NVIDIA stack" not in page and "stack catalog" not in page
        assert 'id="recommendations"' in page and 'id="R1"' in page
        assert '</section>\n\n<section id="questions">' in page          # one blank line after the recommendations, as before


def test_the_gate_holds_a_stacks_documentation_link(tmp_path, flagged_trace):
    """The link a stack carries comes from the digest, so the render's gate holds it, as it holds every link: a
    snapshot whose documentation is not NVIDIA's makes no report."""
    off = copy.deepcopy(STACKS)
    off["entries"][0]["doc"] = "https://example.com/serving"
    run = stack_review(tmp_path, flagged_trace, stack_rec(1, "synthetic-serving"), snapshot=off)
    with pytest.raises(ValueError, match=r"would show or link https://example\.com/serving"):
        rendered(run)
    assert not (run / "report.html").exists()


def test_a_stacks_text_is_filled_and_escaped_like_the_rest(tmp_path, flagged_trace):
    rec = stack_rec(1, "synthetic-serving")
    rec["stack"][0]["how"] = "Cuts the {{traces[0].timing.total|s}} turn with <b>`cache`</b> reuse."
    none = stack_rec(2, addresses=("F2",), why="Nothing changes the {{traces[0].timing.total|s}} wait.")
    page = rendered(stack_review(tmp_path, flagged_trace, rec, none))
    assert "Cuts the 5.0 s turn with &lt;b&gt;<code>cache</code>&lt;/b&gt; reuse." in article(page, "R1")
    assert "No stack fit: R2 — Nothing changes the 5.0 s wait." in flat(stack_section(page))
    assert "{{" not in page and "<b>" not in page


def test_hidden_labels_are_hidden_in_the_stack_text(tmp_path, flagged_trace):
    """A label the review hides is hidden wherever the page shows it, the stack lines and the section included."""
    rec = stack_rec(1, "synthetic-serving")
    rec["stack"][0]["how"] = "Serves the lookup results from a cache."
    none = stack_rec(2, addresses=("F2",), why="Nothing replaces the lookup tool's own wording.")
    page = rendered(stack_review(tmp_path, flagged_trace, rec, none, agent={"hide": ["lookup"]}))
    assert not re.search(r"(?<![A-Za-z0-9])lookup(?![A-Za-z0-9])", flat(page))
    assert "Serves the {hidden} results from a cache." in flat(article(page, "R1"))
    assert "No stack fit: R2 — Nothing replaces the {hidden} tool's own wording." in flat(stack_section(page))


@pytest.mark.parametrize("audience, level", [("customer", "public"), ("internal", "internal")])
def test_every_stack_of_the_shipped_catalog_renders(tmp_path, flagged_trace, audience, level):
    """The catalog's own text (names, documentation titles and links) passes the render's gates: personal data and
    addresses. In an internal report, each data-model stack is a handoff, and in a customer one none is."""
    catalog = load_catalog()
    entries = {item["id"]: item for item in catalog_snapshot(catalog)["entries"]}
    run = stack_review(tmp_path, flagged_trace, *(stack_rec(number, entry.id)
                                                  for number, entry in enumerate(catalog.entries, 1)),
                       snapshot=KEPT, audience=audience, level=level)
    section = stack_section(rendered(run))
    for item in entries.values():
        row = row_of(section, str(escape(item["name"])))
        assert link(item["doc"], str(escape(item["doc_title"]))) in row, item["id"]
    handoffs = sum(entry.owner == "data-model" for entry in catalog.entries)
    assert flat(section).count(HANDOFF) == (handoffs if audience == "internal" else 0) and handoffs
