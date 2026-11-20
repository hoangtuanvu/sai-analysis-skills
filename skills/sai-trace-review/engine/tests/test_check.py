"""Checking an analysis against its digest."""

import copy
import json
from pathlib import Path

import pytest
import yaml
from sai_trace.check import check, fill

from tests.traces import (
    AGENT_VALID,
    REFERENCES,
    VALID,
    build_trace,
    cli,
    fake_resolve,
    make_agent_run,
    make_review_run,
    make_run,
    write_analysis,
)


def errors(run: Path) -> list:
    return [p for p in check(run, fake_resolve) if p.level == "error"]


@pytest.fixture
def run(tmp_path, flagged_trace) -> Path:
    run = make_run(tmp_path, {"flagged": flagged_trace})
    write_analysis(run, VALID)
    return run


def test_valid_analysis_passes(run):
    problems = check(run, fake_resolve)
    assert [p for p in problems if p.level == "error"] == []
    assert [p for p in problems if p.level == "warning"] == []


def test_check_holds_the_analysis_it_is_given_to_the_digest(run):
    """Given analysis.yaml's bytes, as a caller that renders them read them, check holds those to the digest and never
    reads the file: render checks exactly what it renders."""
    valid = (run / "analysis.yaml").read_bytes()
    data = yaml.safe_load(valid)
    data["recommendations"][0]["addresses"] = ["F9"]
    wrong = yaml.safe_dump(data, allow_unicode=True, sort_keys=False).encode("utf-8")
    assert any("F9" in p.message for p in check(run, fake_resolve, analysis_bytes=wrong) if p.level == "error")
    assert errors(run) == []                                        # the file still holds the valid one
    (run / "analysis.yaml").unlink()
    assert [p for p in check(run, fake_resolve, analysis_bytes=valid) if p.level == "error"] == []
    [unreadable] = check(run, fake_resolve, analysis_bytes=b"title: \xff\xfe not UTF-8\n")
    assert unreadable.level == "error" and unreadable.where == "analysis.yaml" and "not readable" in unreadable.message


def test_unresolved_evidence(run):
    data = copy.deepcopy(VALID)
    data["findings"][0]["evidence"] += [{"observation": "nosuchobs1"}, {"flag": "not-a-flag"},
                                        {"metric": "traces[0].timing.nope"}]
    write_analysis(run, data)
    found = errors(run)
    assert len(found) == 3 and all("F1" in p.where for p in found)


def test_ambiguous_prefix_is_an_error(tmp_path):
    def small(obs_id):
        return build_trace([(obs_id, None, "SPAN", "turn", 0.0, 1.0, {})], trace_id=f"trace-{obs_id}")
    run = make_run(tmp_path, {"a": small("shared-0001"), "b": small("shared-0002")})
    data = copy.deepcopy(VALID)
    data["findings"][0]["evidence"] = [{"observation": "shared"}]
    data["summary"] = ["Two small traces."]
    write_analysis(run, data)
    message = " ".join(p.message for p in errors(run) if "ambiguous" in p.message)
    assert "shared-0001" in message and "shared-0002" in message


def test_unknown_addresses_and_lane_finding(run):
    data = copy.deepcopy(VALID)
    data["recommendations"][0]["addresses"] = ["F1", "F9"]
    data["harness"]["lanes"][0]["steps"][0]["finding"] = "F8"
    write_analysis(run, data)
    found = errors(run)
    assert len(found) == 2
    assert {"F9", "F8"} == {word for p in found for word in ("F9", "F8") if word in p.message}


def test_nvidia_refs_respect_level(run):
    data = copy.deepcopy(VALID)
    data["recommendations"][0]["nvidia"] = [{"ref": "stack:demo/concept:secret-one", "why": "internal note"}]
    write_analysis(run, data)
    assert any("internal" in p.message for p in errors(run))
    data["level"], data["audience"] = "internal", "internal"
    write_analysis(run, data)
    assert errors(run) == []
    data["recommendations"][0]["nvidia"] = [{"ref": "stack:demo/concept:nope", "why": "missing"}]
    write_analysis(run, data)
    assert any("stack:demo/concept:nope" in p.message for p in errors(run))


def test_pii_in_analysis_is_an_error(run):
    data = copy.deepcopy(VALID)
    data["findings"][0]["detail"] = "The memory holds person@example.com."
    write_analysis(run, data)
    found = errors(run)
    assert len(found) == 1 and "email" in found[0].message
    assert "person@example.com" not in found[0].message


def test_warnings(run):
    data = copy.deepcopy(VALID)
    data["findings"][0]["evidence"] = data["findings"][0]["evidence"][:-1]          # pii-in-trace no longer cited
    data["findings"].append({"id": "F2", "title": "Slow turn", "dimension": "latency", "severity": "low",
                             "confidence": "likely", "detail": "The turn took 11.1 s.",
                             "evidence": [{"trace": "flagged", "flag": "untraced-gap"}]})
    write_analysis(run, data)
    problems = check(run, fake_resolve)
    assert [p for p in problems if p.level == "error"] == []
    warnings = [p for p in problems if p.level == "warning"]
    assert len(warnings) == 3, warnings
    joined = " ".join(p.where + " " + p.message for p in warnings)
    assert "F2" in joined and "pii-in-trace" in joined and "11.1 s" in joined


def test_placeholders(run):
    digest = json.loads((run / "digest.json").read_text())
    assert fill("{{traces[0].llm_calls[0].cache_ratio|pct}}", digest) == "99.0%"
    assert fill("took {{traces[0].timing.total|s}}", digest) == "took 5.0 s"
    data = copy.deepcopy(VALID)
    data["summary"] = ["{{traces[0].nope}}", "{{traces[0].timing.total|furlongs}}"]
    write_analysis(run, data)
    assert len(errors(run)) == 2


ESTIMATED = "fills in an estimate"


def estimates(run: Path) -> list[tuple[str, str]]:
    """(where, placeholder) for each placeholder check says fills in an estimate unmarked: a warning, never an error."""
    problems = check(run, fake_resolve)
    assert not [p for p in problems if p.level == "error" and ESTIMATED in p.message]
    return sorted((p.where, p.message.split()[1]) for p in problems if p.level == "warning" and ESTIMATED in p.message)


def test_a_placeholder_that_fills_in_an_estimate_is_marked_as_one(tmp_path, harness_trace, flagged_trace):
    """Item 4: a model call's prompt composition is an estimate where its recorded input doesn't explain its measured
    prompt (calls.composition: not `reliable`), and so is the escape overhead the escaped-tool-results flag takes from
    the call it measures. A placeholder that fills in either reads as measured unless it is marked as an estimate where
    it stands (~, about): check warns. A measured value (a prompt's tokens, the scale) and a reliable call's parts
    need no mark."""
    (tmp_path / "harness").mkdir()
    (tmp_path / "flagged").mkdir()
    harness = make_run(tmp_path / "harness", {"flagged": harness_trace})
    data = copy.deepcopy(VALID)
    data["findings"][0]["evidence"] = [{"trace": "flagged", "flag": "escaped-tool-results"}]
    data["findings"][0]["detail"] = (
        "The second call carries {{traces[0].llm_calls[1].composition.escape_overhead|int}} escape tokens, "
        "{{traces[0].flags[0].metrics.max_overhead_share|pct}} of its prompt; its system prompt is "
        "{{trace:flagged.llm_calls[0].composition.system|int}} tokens.")
    data["summary"] = [
        "Escapes cost about {{traces[0].llm_calls[1].composition.escape_overhead|int}} prompt tokens, "
        "~{{traces[0].flags[0].metrics.max_overhead_tokens|int}} in one call (≈ {{traces[0].flags[0].metrics."
        "max_overhead_share|pct}}).",
        "Its prompt is {{traces[0].llm_calls[1].prompt_tokens|int}} tokens, scaled "
        "×{{traces[0].llm_calls[1].composition.scale}}."]
    write_analysis(harness, data)
    assert estimates(harness) == [
        ("F1.detail", "{{trace:flagged.llm_calls[0].composition.system|int}}"),
        ("F1.detail", "{{traces[0].flags[0].metrics.max_overhead_share|pct}}"),
        ("F1.detail", "{{traces[0].llm_calls[1].composition.escape_overhead|int}}")]
    # The flagged trace's second call is reliable: its parts, and the flag measured on it, are measures.
    flagged = make_run(tmp_path / "flagged", {"flagged": flagged_trace})
    data["findings"][0]["evidence"] = VALID["findings"][0]["evidence"]
    write_analysis(flagged, data)
    assert estimates(flagged) == [("F1.detail", "{{trace:flagged.llm_calls[0].composition.system|int}}")]


def test_a_lone_surrogate_in_any_string_is_refused(run):
    """Item 9: YAML reads an escape such as \\ud83d as half of a character, a lone surrogate, which no page can be
    written with: check refuses one in any string of the analysis, a key's included, saying where, so report writes
    nothing."""
    from sai_trace.report import render

    data = copy.deepcopy(VALID)
    data["findings"][0]["title"] = "Tool results are sent escaped \ud83d"
    data["questions"] = ["Which client \udc00 serialises tool results?"]
    data["harness"]["lanes"][0]["steps"][0]["note"] = {"rewrites \ud800 paths": "x"}
    write_analysis(run, data)
    found = [(p.where, p.message) for p in errors(run) if "surrogate" in p.message]
    assert sorted(where for where, _ in found) == ["F1.title", "harness.lanes[0].steps[0].note", "questions[0]"], found
    assert all(any(code in message for code in ("\\ud83d", "\\udc00", "\\ud800")) for _, message in found), found
    with pytest.raises(ValueError, match="check errors"):
        render(run, fake_resolve)
    assert not (run / "report.html").exists()


def test_customer_audience_caps_level(run):
    data = copy.deepcopy(VALID)
    data["level"] = "internal"
    write_analysis(run, data)
    assert any("customer report" in p.message for p in errors(run))


def test_cli_check_exit_codes(tmp_path, flagged_trace):
    review = make_review_run(tmp_path, {"flagged": flagged_trace})
    data = copy.deepcopy(VALID)
    data["recommendations"][0].pop("nvidia")
    write_analysis(review.review_dir, data)
    ok = cli("check", review.review_dir)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    data["recommendations"][0]["addresses"] = ["F7"]
    write_analysis(review.review_dir, data)
    bad = cli("check", review.review_dir)
    assert bad.returncode == 1 and "F7" in bad.stdout


def test_a_marked_range_is_marked_to_its_end(run):
    data = copy.deepcopy(VALID)
    data["recommendations"][0]["expected"] = "Each call costs ~1.2–2.1 s; the turn takes about 5-6 s and ≈30 to 40 tokens."
    write_analysis(run, data)
    assert [p for p in check(run, fake_resolve) if p.level == "warning"] == []


def test_text_that_yaml_read_as_a_mapping_is_an_error(run):
    data = copy.deepcopy(VALID)
    data["harness"]["unknowns"] = [{"The turn that failed with an error": "its trace isn't here."}]
    data["recommendations"][0]["steps"] = ["Fine.", {"Step two": "a colon made this a mapping"}]
    write_analysis(run, data)
    found = errors(run)
    assert len(found) == 2 and all("quote" in p.message for p in found)


def test_a_placeholder_that_resolves_to_personal_data_is_an_error(run):
    digest = json.loads((run / "digest.json").read_text())
    digest["traces"][0]["name"] = "person@example.com"
    (run / "digest.json").write_text(json.dumps(digest))
    data = copy.deepcopy(VALID)
    data["summary"] = ["Trace {{traces[0].name}}."]
    write_analysis(run, data)
    found = errors(run)
    assert len(found) == 1 and "email" in found[0].message and "person@example.com" not in found[0].message


def test_bad_shapes_are_errors_not_crashes(run):
    data = copy.deepcopy(VALID)
    data["findings"].append("just a sentence")
    data["recommendations"][0]["addresses"] = {"F1": "a mapping"}
    data["harness"]["lanes"][1]["steps"][0]["finding"] = ["F1"]
    data["harness"]["components"] = ["a sentence"]
    data["findings"][0]["evidence"].append({"flag": ["escaped-tool-results"]})
    write_analysis(run, data)
    found = errors(run)
    assert len(found) >= 5


# ---- the agent block --------------------------------------------------------------------------------------------

@pytest.fixture
def agent_run(tmp_path) -> Path:
    return make_agent_run(tmp_path)


def with_agent(run: Path, **change) -> list:
    data = copy.deepcopy(AGENT_VALID)
    data["agent"].update(change)
    write_analysis(run, data)
    return errors(run)


def test_valid_agent_block_passes(agent_run):
    assert errors(agent_run) == []
    assert with_agent(agent_run, hide=["report-writer", "/tmp", "build.py"]) == []
    assert with_agent(agent_run, marks={"platform": "F2"}) == []        # a place the sources override creates


@pytest.mark.parametrize("change, message", [
    ({"names": {"agent-9": "x"}}, "no configuration agent-9"),
    ({"servers": [{"name": "nope", "kind": "knowledge", "role": "r"}]}, "no MCP server 'nope'"),
    ({"servers": [{"name": "kb", "kind": "magic", "role": "r"}]}, "kind must be one of"),
    ({"servers": [{"name": "kb", "kind": "web", "role": "r", "finding": "F9"}]}, "F9, which isn't a finding"),
    ({"sources": {"make_link": "mcp"}}, "can't move a tool to mcp"),
    ({"sources": {"make_link": "cloud"}}, "source must be one of"),
    ({"sources": {"nope": "platform"}}, "no tool 'nope'"),
    ({"sequences": [{"trace": "agent", "turn": 9}]}, "no turn 9"),
    ({"sequences": [{"trace": "nobody", "turn": 1}]}, "no trace 'nobody'"),
    ({"sequences": [{"trace": "agent", "turn": 1}] * 4}, "at most 3"),
    ({"marks": {"files:/nowhere": "F1"}}, "no place 'files:/nowhere'"),
    ({"marks": {"shell": "F9"}}, "F9, which isn't a finding"),
    ({"notes": {"vibes": "x"}}, "notes key must be one of"),
    ({"hide": ["not-a-label"]}, "isn't a label in the digest"),
    ({"summary": {"a": "b"}}, "expected text, found a mapping"),
    ({"unknowns": [{"a": "b"}]}, "expected text, found a mapping"),
])
def test_agent_block_errors(agent_run, change, message):
    found = with_agent(agent_run, **change)
    assert any(message in p.message for p in found), [p.message for p in found]


def test_agent_block_must_be_a_mapping(agent_run):
    data = copy.deepcopy(AGENT_VALID)
    data["agent"] = ["servers", "kb"]
    write_analysis(agent_run, data)
    assert any(p.where == "agent" and "mapping" in p.message for p in errors(agent_run))


def test_unlabelled_server_warns(agent_run):
    with_agent(agent_run, servers=[AGENT_VALID["agent"]["servers"][0]])
    warnings = [p.message for p in check(agent_run, fake_resolve) if p.level == "warning"]
    assert any("web" in m and "kind" in m for m in warnings) and any("ocr" in m for m in warnings)


def test_agent_text_is_scanned(agent_run):
    found = with_agent(agent_run, notes={"tools": "Write to someone@example.com about it."})
    assert any("email" in p.message for p in found)


def test_analysis_reference_example_checks(agent_run):
    import re

    import yaml

    text = (REFERENCES / "analysis.md").read_text()
    block = next(b for b in re.findall(r"```yaml\n(.*?)```", text, re.DOTALL) if b.startswith("agent:"))
    data = copy.deepcopy(AGENT_VALID)
    data["agent"] = yaml.safe_load(block)["agent"]
    write_analysis(agent_run, data)
    assert errors(agent_run) == []



def test_scalar_hide_and_unknowns_are_errors(agent_run):
    messages = [p.message for p in with_agent(agent_run, hide="report-writer", unknowns="how servers connect")]
    assert any("hide must be a list" in m for m in messages) and any("unknowns must be a list" in m for m in messages)


def test_list_valued_findings_are_errors_not_crashes(agent_run):
    found = with_agent(agent_run, marks={"shell": ["F1", "F2"]},
                       servers=[{"name": "kb", "kind": "web", "role": "r", "finding": ["F1"]}])
    assert sum("one finding id" in p.message for p in found) == 2


def test_customer_report_names_none_of_the_people_given(run):
    """A customer report leaves out the people a library call names: who owns what at NVIDIA, and the customer's own
    contacts. An owner goes in a suggestion. A one-word name is too common to look for."""
    data = copy.deepcopy(VALID)
    data["recommendations"][0]["title"] = "Hand the fine-tuning to Synthetic  Owner Name"
    data["suggestions"] = [{"id": "S1", "kind": "action", "text": "Share R1 with the fine-tuning owner.", "reason": "R1.",
                            "addresses": ["R1"], "owner": "Synthetic Owner Name"}]
    write_analysis(run, data)
    people = ["Synthetic Owner Name", "An"]
    found = [p for p in check(run, fake_resolve, audience="customer", people=people) if p.level == "error"]
    assert [p.where for p in found] == ["R1.title"]
    assert "the people a customer report leaves out" in found[0].message and "Synthetic" not in found[0].message
    # An internal report may name them.
    data["audience"] = "internal"
    write_analysis(run, data)
    assert [p for p in check(run, fake_resolve, audience="internal", people=people) if p.level == "error"] == []
