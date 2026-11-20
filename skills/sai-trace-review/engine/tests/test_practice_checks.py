"""The best-practice checks' framework (practice_checks/__init__.py): the registry, a rule scoped to a platform judged
only where a trace shows that platform, the results across a review's traces, and what the digest records and digest.md
lists. The checks of each surface are tested beside it (test_practice_tools.py, test_practice_results.py). Synthetic
traces only."""

import dataclasses
import json
import os

import pytest
from sai_trace.digest import build, digest_trace, render_md
from sai_trace.load import normalize
from sai_trace.practice_checks import (CANDIDATES, CHECKS, STATUSES, STRICT_ENV, aggregate, applies, platform_of,
                                       run_checks, scope_reason)
from sai_trace.practices import Rulebook, snapshot
from sai_trace.tokens import get_tokenizer

from tests.practice_traces import (ANTHROPIC_SEARCH, CLAUDE, MEASURED, PROSE, ROOT, RULEBOOK, RULES, SEARCH,
                                   STATUS_WORDS, THREE, agent_loop, assert_points_at_the_trace, checked, digested, gen,
                                   history, practice, tokens, write_traces)
from tests.traces import agent_trace, build_trace, cli, tool


def test_every_td_and_tr_rule_has_a_check():
    measured = {rule.test for rule in RULEBOOK.rules if rule.kind != "judgment" and rule.surface in ("TD", "TR")}
    assert len(measured) == 10                     # TD-11 is judged (P17)
    assert measured == {name for name in CHECKS if name.startswith(("td_", "tr_"))}


def test_every_mechanical_rule_has_a_check():
    measured = [rule.test for rule in RULEBOOK.rules if rule.kind != "judgment"]
    assert len(measured) == len(set(measured))                         # each rule its own check
    assert set(measured) == set(CHECKS)


def test_the_lineage_is_read_once_per_trace_and_left_out_of_the_digest(monkeypatch):
    """The checks that compare one agent's calls share one reading of them per trace (_lineage), which the digest
    doesn't keep."""
    from sai_trace import practice_checks

    reads, real = [], practice_checks._requests
    monkeypatch.setattr(practice_checks, "_requests", lambda trace, t: reads.append(1) or real(trace, t))
    _, t = digested(*agent_loop({"usage": tokens(12000, 0)}, {"usage": tokens(14000, 13000)}, {"call": None}))
    assert len(reads) == 1
    assert json.loads(json.dumps(t)) == t


def test_run_checks_gives_every_measured_rule_a_result_in_the_rulebooks_order():
    trace, t = digested(gen(1, tools=[SEARCH], messages=history(("search", {"q": "a"}, "Three cafés."))))
    results = run_checks(trace, t, RULEBOOK)
    assert results == t["practices"]
    assert [r["id"] for r in results] == MEASURED
    for result in results:
        assert set(result) == {"id", "status", "measured", "evidence"} and result["status"] in STATUSES
        assert isinstance(result["measured"]["summary"], str) and result["measured"]["summary"]
        assert result["status"] != "gap" or result["evidence"]
    assert json.loads(json.dumps(results)) == results


def test_a_rule_whose_check_is_not_written_is_not_seen():
    trace, t = digested(gen(1, tools=[SEARCH]))
    rulebook = Rulebook(RULEBOOK.version, (dataclasses.replace(RULES["TD-01"], test="td_not_written_yet"),))
    assert run_checks(trace, t, rulebook) == [{"id": "TD-01", "status": "not-seen", "evidence": [], "measured": {
        "summary": "not measured: the engine has no check td_not_written_yet yet"}}]


def test_thresholds_come_from_the_rule():
    pair = digested(gen(1, tools=[tool(f"tool_{i}", {"q": {"type": "string", "description": "What."}},
                                       description=THREE) for i in range(5)]))
    assert practice(pair[1], "TD-05")["status"] == "met"
    assert checked(pair, "TD-05", tools=5)["status"] == "gap"
    assert practice(pair[1], "TD-01")["status"] == "met"
    assert checked(pair, "TD-01", sentences=4)["status"] == "gap"
    big = digested(gen(1, tools=[SEARCH], messages=history(("search", {}, PROSE * 600))))
    assert checked(big, "TR-01", tokens=5000)["status"] == "gap"


def test_applies_only_where_a_trace_shows_the_platform():
    def reason(scope: str, *rows) -> str | None:
        trace, t = digested(*rows)
        found = applies(dataclasses.replace(RULES["TD-01"], scope=scope), trace, t)
        assert found == scope_reason(scope, t)
        return found

    plain = gen(1, tools=[SEARCH], model=None)                         # no model named, OpenAI's shape
    assert reason("all", plain) is None
    assert reason("Claude API", gen(1, model=CLAUDE)) is None
    assert reason("Claude API", gen(1, model="us.anthropic.claude-3-5-sonnet-20241022-v2:0")) is None
    assert reason("Claude API", gen(1, tools=[ANTHROPIC_SEARCH], model=None)) is None
    assert reason("Claude API", plain) == (
        "no Claude model, nor Anthropic-shaped tools on a call that names no model in this trace")
    assert reason("OpenAI API", plain) is None
    assert reason("OpenAI API", gen(1, model="gpt-4o", tools=[ANTHROPIC_SEARCH])) is None
    assert reason("OpenAI API", gen(1, model="o3-mini")) is None
    assert reason("OpenAI API", gen(1, model=CLAUDE, tools=[ANTHROPIC_SEARCH])) == (
        "no OpenAI model, nor OpenAI-shaped tools on a call that names no model in this trace")
    assert reason("MCP", gen(1, tools=[tool("mcp__kb__search")])) is None
    declared = ("agent-span-0001", "root-span-0001", "SPAN", "execute_agent_task", 0.1, 50.0,
                {"input": {"selected_tools": [{"kind": "mcp", "server": "kb", "tool": "lookup"}]}})
    assert reason("MCP", declared, gen(1, tools=[tool("lookup")])) is None    # the harness's spans say it's MCP
    assert reason("MCP", declared, gen(1, tools=[SEARCH])) is None            # even before the tool is offered
    assert reason("MCP", plain) == "no MCP tool or server in this trace"
    assert reason("Agent Skills", plain) == "no skill offered or loaded in this trace"
    assert reason("everywhere", plain) == "the engine can't tell where everywhere applies"


def test_a_platform_is_told_by_the_model_before_the_shape_of_its_tools():
    """A model the trace names decides its platform: gpt-oss, or any model of another vendor or none the engine knows,
    offered OpenAI-shaped tools isn't on OpenAI's API, nor is a non-Claude model offered Anthropic-shaped tools on
    Claude's. Only a call that names no model is told by its tools' shape."""
    def reason(scope: str, *rows) -> str | None:
        return scope_reason(scope, digested(*rows)[1])

    for model in ("openai/gpt-oss-120b", "gpt-oss-20b", "meta/llama-3.1-70b-instruct", "vendor/model-x"):
        assert reason("OpenAI API", gen(1, model=model, tools=[SEARCH])) is not None, model
        assert reason("Claude API", gen(1, model=model, tools=[ANTHROPIC_SEARCH])) is not None, model
    unnamed = gen(2, model=None, tools=[SEARCH])                       # this call is told by its tools' shape
    assert reason("OpenAI API", gen(1, model="gpt-oss-120b", tools=[SEARCH]), unnamed) is None
    _, t = digested(gen(1, model="gpt-oss-120b", tools=[SEARCH]), gen(2, model="gpt-4o", tools=[SEARCH]))
    assert scope_reason("OpenAI API", t) is None                       # the gpt-4o call is OpenAI's
    assert practice(digested(gen(1, model="gpt-oss-120b", tools=[SEARCH]))[1], "MC-06")["measured"]["summary"] == (
        "not applicable: no OpenAI model, nor OpenAI-shaped tools on a call that names no model in this trace")


def test_applies_finds_skills_and_mcp_servers_in_the_agent():
    trace = normalize(agent_trace(), "agent", "agent.json")
    t = digest_trace(trace, get_tokenizer("chars"))
    for scope in ("all", "MCP", "Agent Skills"):
        assert applies(dataclasses.replace(RULES["TD-01"], scope=scope), trace, t) is None, scope
    # vendor/model-x is a model the trace names, on no platform the engine knows: its OpenAI-shaped tools don't say
    # it is on OpenAI's API.
    assert applies(dataclasses.replace(RULES["TD-01"], scope="OpenAI API"), trace, t) is not None


def test_names_from_a_trace_are_masked_and_no_text_is_kept():
    secret = tool("jane.doe@example.com", {"q": {"type": "string"}}, description="Hidden-description-marker.")
    steps = history(("lookup", {"q": "x"}, "Error: 0912345678 Secret-result-marker\nTraceback (most recent call "
                                           "last):\n  File \"x.py\", line 1"))
    _, t = digested(gen(1, model=CLAUDE, tools=[secret], messages=steps))
    assert practice(t, "TD-08")["status"] == "gap" and practice(t, "TR-06")["status"] == "gap"
    text = json.dumps(t["practices"])
    assert "jane.doe@example.com" not in text and "<email>" in text
    for kept in ("Hidden-description-marker", "Secret-result-marker", "0912345678", "Traceback"):
        assert kept not in text


def test_a_trace_without_tools_skills_or_system_prompt_is_not_seen():
    _, t = digested(gen(1))
    assert {r["id"]: r["status"] for r in t["practices"]} == dict.fromkeys(MEASURED, "not-seen")


def test_a_trace_without_skills_or_a_system_prompt_leaves_their_rules_not_seen():
    """Review Focus 2 for the surfaces the trace lacks: an agent that calls tools, step after step, with no skill and
    no system prompt, leaves every skill and system-prompt rule not seen, whatever else it shows."""
    rows = agent_loop({"usage": tokens(12000, 0)}, {"usage": tokens(14000, 2000)}, {"call": None}, system=None)
    _, t = digested(*rows)
    statuses = {r["id"]: r["status"] for r in t["practices"]}
    assert {rule_id: status for rule_id, status in statuses.items() if rule_id[:2] in ("SK", "SP")} == {
        rule_id: "not-seen" for rule_id in MEASURED if rule_id[:2] in ("SK", "SP")}
    assert statuses["CX-02"] == "gap"                                # what it does show is still measured
    skills = [r for r in t["practices"] if r["id"].startswith("SK-")]
    assert {r["measured"]["summary"] for r in skills} == {"not applicable: no skill offered or loaded in this trace"}


def test_every_new_check_keeps_to_the_result_contract_on_the_shared_traces(flagged_trace, harness_trace):
    """Each check gives a known status, a summary, and evidence `show` can follow, on traces built for other tests."""
    for raw in (flagged_trace, harness_trace, agent_trace()):
        trace = normalize(raw, "t", "t.json")
        t = digest_trace(trace, get_tokenizer("chars"))
        for result in t["practices"]:
            assert result["status"] in STATUSES and result["measured"]["summary"]
            if result["evidence"]:
                assert_points_at_the_trace(trace, result)


def test_checks_start_from_the_flags_that_measure_their_rule():
    steps = history(("search", {}, "alpha\n\n[... truncated: 1234 more characters]"), ("lookup", {}, "Error: 500"),
                    ("read_doc", {}, PROSE * 2500))
    trace, t = digested(gen(1, tools=[SEARCH], messages=steps))
    unflagged = {**t, "flags": []}
    for rule_id in ("TR-01", "TR-02", "TR-06"):
        assert checked((trace, t), rule_id)["status"] == "gap", rule_id
        assert checked((trace, unflagged), rule_id)["status"] != "gap", rule_id


def test_aggregate_is_gap_if_any_trace_gaps():
    def trace(label: str, statuses: dict) -> dict:
        return {"label": label, "practices": [{"id": rule_id, "status": status, "measured": {"summary": "s"},
                                               "evidence": []} for rule_id, status in statuses.items()]}

    found = aggregate([trace("a", {"TD-01": "gap", "TD-02": "met", "TD-05": "not-seen"}),
                       trace("b", {"TD-01": "met", "TD-02": "not-seen", "TD-05": "not-seen"}),
                       {"label": "old"}], RULEBOOK)
    assert found["version"] == RULEBOOK.version and found["rules"] == snapshot(RULEBOOK)["rules"]
    assert [r["id"] for r in found["results"]] == MEASURED
    results = {r["id"]: r for r in found["results"]}
    assert results["TD-01"] == {"id": "TD-01", "status": "gap", "traces": {"a": "gap", "b": "met"}}
    assert results["TD-02"] == {"id": "TD-02", "status": "met", "traces": {"a": "met", "b": "not-seen"}}
    assert results["TD-05"] == {"id": "TD-05", "status": "not-seen", "traces": {"a": "not-seen", "b": "not-seen"}}
    assert results["TR-01"] == {"id": "TR-01", "status": "not-seen", "traces": {}}


def test_digest_records_results_and_the_rulebook_snapshot(tmp_path, flagged_trace):
    digest = build(write_traces(tmp_path, flagged=flagged_trace), tokenizer="chars")
    practices = digest["practices"]
    assert set(practices) == {"version", "rules", "results"}
    assert practices["version"] == RULEBOOK.version and practices["rules"] == snapshot(RULEBOOK)["rules"]
    assert [r["id"] for r in practices["results"]] == MEASURED
    trace = digest["traces"][0]
    assert [r["id"] for r in trace["practices"]] == MEASURED
    statuses = {r["id"]: r["status"] for r in trace["practices"]}
    # The flagged trace: 26 tools of one-sentence descriptions, a cut skill with no way to the rest, an error with a
    # message, and no Claude model.
    assert {key: statuses[key] for key in ("TD-01", "TD-05", "TR-02", "TR-06", "TD-08")} == {
        "TD-01": "gap", "TD-05": "gap", "TR-02": "gap", "TR-06": "met", "TD-08": "not-seen"}
    assert {r["id"]: r["traces"] for r in practices["results"]}["TR-02"] == {"flagged": "gap"}
    assert json.loads(json.dumps(digest)) == digest


def test_digest_md_lists_results_and_judgment_rules(tmp_path):
    asks = tool("act", {"note": {"type": "string", "description": "Explain your reasoning step by step."}},
                description=THREE)
    raw = build_trace([ROOT, gen(1, model=CLAUDE, tools=[tool("search", description="Search."), asks])])
    digest = build(write_traces(tmp_path, solo=raw), tokenizer="chars")
    md = render_md(digest)
    section = md.split("\n## Best practice checks\n", 1)[1].split("\n## ", 1)[0]
    checks, judged = section.split("\n### Judgment rules for the run\n")
    lines = checks.splitlines()
    for result in digest["traces"][0]["practices"]:
        line = [line for line in lines if line.startswith(f"- {result['id']} ")]
        first = result["evidence"][0] if result["status"] == "gap" else None
        pointer = f" (e.g. `{first['observation']}` {first['field']} {first['path']})" if first else ""
        assert line == [f"- {result['id']} {STATUS_WORDS[result['status']]}: {result['measured']['summary']}{pointer}"]
    assert "(e.g. `gen-0001` input tools[0])" in next(line for line in lines if line.startswith("- TD-01 "))
    for rule in RULEBOOK.rules:
        listed = [line for line in judged.splitlines() if line.startswith(f"- {rule.id} ")]
        if rule.kind == "mechanical":
            assert not listed, rule.id
            continue
        assert len(listed) == 1 and rule.title in listed[0] and rule.observe in listed[0], rule.id
    td11 = next(line for line in judged.splitlines() if line.startswith("- TD-11 "))
    assert "Candidates: `gen-0001` tools[1] act: note (description)" in td11
    sk = next(line for line in judged.splitlines() if line.startswith("- SK-02 "))
    assert "not in these traces: no skill offered or loaded" in sk
    assert "## Best practice checks" not in render_md({key: value for key, value in digest.items()
                                                       if key != "practices"})


def test_digest_md_names_the_traces_whose_results_differ(tmp_path):
    short = build_trace([ROOT, gen(1, tools=[tool("search", description="Search.")])], trace_id="trace-short-0001")
    full = build_trace([ROOT, gen(1, tools=[tool("search", description=THREE)])], trace_id="trace-full-0001")
    md = render_md(build(write_traces(tmp_path, short=short, full=full), tokenizer="chars"))
    line = next(line for line in md.splitlines() if line.startswith("- TD-01 "))
    assert line == ("- TD-01 gap: short: gap, 1 of 1 tool has a description under 3 sentences (e.g. `gen-0001` input "
                    "tools[0] in short) · full: met, the tool has a description of 3 sentences or more")
    same = next(line for line in md.splitlines() if line.startswith("- TD-05 "))
    assert same == "- TD-05 met: the model call offers 1 tool, fewer than 20"


def test_the_digest_command_prints_the_counts(tmp_path, flagged_trace):
    out = tmp_path / "review"
    done = cli("digest", *write_traces(tmp_path / "traces", flagged=flagged_trace), "--out", out, "--tokenizer", "chars")
    assert done.returncode == 0, done.stderr
    digest = json.loads((out / "digest.json").read_text())
    counts = {status: sum(r["status"] == status for r in digest["practices"]["results"]) for status in STATUSES}
    gaps = f"{counts['gap']} gap" + ("" if counts["gap"] == 1 else "s")
    assert (f"best practice (rulebook {RULEBOOK.version}): {gaps}, {counts['met']} met, "
            f"{counts['not-seen']} not seen") in done.stdout.splitlines()
    plain = build_trace([ROOT, gen(1, tools=[tool("fetch", description="Fetch.")])])
    said = cli("digest", *write_traces(tmp_path / "one", plain=plain), "--out", tmp_path / "one-review",
               "--tokenizer", "chars").stdout
    assert "): 1 gap, " in said                         # TD-01 alone


def test_run_checks_refuses_a_check_that_breaks_its_contract(monkeypatch):
    """A check that gives a status the rulebook doesn't know, or a gap that points nowhere, is a bug: run_checks raises
    rather than write it into a digest."""
    trace, t = digested(gen(1, tools=[SEARCH]))
    rulebook = Rulebook(RULEBOOK.version, (RULES["TD-01"],))
    for found in ({"status": "maybe", "measured": {"summary": "s"}, "evidence": []},
                  {"status": "gap", "measured": {"summary": "s"}, "evidence": []}):
        monkeypatch.setitem(CHECKS, "td_description_length", lambda trace, t, rule, found=found: found)
        with pytest.raises(ValueError, match="td_description_length gave TD-01"):
            run_checks(trace, t, rulebook)


# ---- M7: a check that raises costs its rule, not the review ---------------------------------------------------------

def _raises(trace, t, rule):
    raise KeyError("person@example.com")              # a message that quotes the trace: never repeated


def test_a_check_that_raises_costs_only_its_rule_outside_the_test_suite(tmp_path, monkeypatch, capsys, flagged_trace):
    """M7: in production (no STRICT_ENV), a check that raises on a trace's odd shape, or breaks its contract, leaves its
    rule not seen, "the engine couldn't measure this rule (<type>)", measures every other rule, and says on stderr
    which check raised and where, never the exception's message. The digest, and with it the review, goes on."""
    monkeypatch.delenv(STRICT_ENV, raising=False)
    monkeypatch.setitem(CHECKS, "td_description_length", _raises)
    trace, t = digested(gen(1, tools=[SEARCH]))
    results = run_checks(trace, t, RULEBOOK)
    assert [r["id"] for r in results] == MEASURED
    assert next(r for r in results if r["id"] == "TD-01") == {
        "id": "TD-01", "status": "not-seen", "evidence": [],
        "measured": {"summary": "the engine couldn't measure this rule (KeyError)"}}
    assert next(r for r in results if r["id"] == "TD-05")["status"] == "met"           # the rest are measured
    said = capsys.readouterr().err
    assert "td_description_length couldn't measure TD-01 on trace t: KeyError at test_practice_checks.py:" in said
    assert "person@example.com" not in said
    gapless = {"status": "gap", "measured": {"summary": "s"}, "evidence": []}            # a gap that points nowhere
    monkeypatch.setitem(CHECKS, "td_description_length", lambda trace, t, rule: gapless)
    assert next(r for r in run_checks(trace, t, RULEBOOK) if r["id"] == "TD-01")["measured"]["summary"] == (
        "the engine couldn't measure this rule (ValueError)")
    digest = build(write_traces(tmp_path, flagged=flagged_trace), tokenizer="chars")      # the whole digest is made
    assert {r["id"]: r["status"] for r in digest["practices"]["results"]}["TD-01"] == "not-seen"


def test_a_settle_across_traces_that_raises_leaves_its_rule_not_seen_outside_the_test_suite(tmp_path, monkeypatch,
                                                                                           capsys):
    """M7 for a rule settled across the review's traces (SP-05): a settle that raises leaves the rule not seen in each
    trace, as no trace's own result can be trusted half settled."""
    from sai_trace.practice_checks import ACROSS

    monkeypatch.delenv(STRICT_ENV, raising=False)
    monkeypatch.setitem(ACROSS, "sp_tool_guidance", lambda rule, traces: (_ for _ in ()).throw(TypeError("x")))
    unguided = build_trace([ROOT, gen(1, tools=[SEARCH, tool("fetch", description=THREE)], system="You find cafés.")])
    digest = build(write_traces(tmp_path, a=unguided, b=unguided), tokenizer="chars")
    for trace in digest["traces"]:
        assert practice(trace, "SP-05") == {"id": "SP-05", "status": "not-seen", "evidence": [], "measured": {
            "summary": "the engine couldn't measure this rule (TypeError)"}}
    assert "sp_tool_guidance couldn't measure SP-05 across the review's traces: TypeError" in capsys.readouterr().err


def test_a_candidate_lister_that_raises_costs_only_its_candidates_outside_the_test_suite(tmp_path, monkeypatch,
                                                                                        capsys):
    """M7 for digest.md: a judged rule's candidates (TD-11's) that can't be listed leave the rule's line without them,
    and digest.md, and with it the digest, is still written."""
    from sai_trace.digest import write

    monkeypatch.delenv(STRICT_ENV, raising=False)
    monkeypatch.setitem(CANDIDATES, "TD-11", lambda scope, traces: _raises(None, None, None))
    act = tool("act", {"reasoning": {"type": "string", "description": "Why you act."}}, description=THREE)
    digest = build(write_traces(tmp_path, solo=build_trace([ROOT, gen(1, model=CLAUDE, tools=[act])])),
                   tokenizer="chars")
    write(digest, tmp_path / "out")
    td11 = next(line for line in (tmp_path / "out" / "digest.md").read_text().splitlines() if line.startswith("- TD-11"))
    assert td11.endswith(RULES["TD-11"].observe)
    said = capsys.readouterr().err
    assert "couldn't list TD-11's candidates: KeyError" in said and "person@example.com" not in said


def test_a_check_that_raises_fails_the_test_suite(monkeypatch):
    """The test suite's conftest sets STRICT_ENV, so a check's bug raises there instead of hiding as not seen."""
    assert os.environ.get(STRICT_ENV) == "1"
    trace, t = digested(gen(1, tools=[SEARCH]))
    monkeypatch.setitem(CHECKS, "td_description_length", _raises)
    with pytest.raises(KeyError):
        run_checks(trace, t, RULEBOOK)


def test_open_weight_gpt_models_are_not_the_openai_api():
    """gpt-oss is open weights, served by many providers (NVIDIA NIM among them), so a trace of it isn't on OpenAI's
    API."""
    for model in ("gpt-oss-120b", "openai/gpt-oss-120b", "gpt-oss-20b"):
        assert platform_of(model) is None, model
    for model in ("gpt-4o", "openai/gpt-4.1-mini", "o3-mini", "ft:gpt-4o-mini:org::abc"):
        assert platform_of(model) == "OpenAI API", model
    assert platform_of(CLAUDE) == "Claude API"


def test_digest_md_lists_td_11_candidates_only_where_td_11_applies(tmp_path):
    """Ruling P17: the run judges TD-11, so digest.md lists its candidates: parameters named for reasoning, and
    descriptions that seem to ask for it, only from tools offered to a Claude model."""
    act = tool("act", {"reasoning": {"type": "string", "description": "Why you act."},
                       "note": {"type": "string", "description": "Explain your reasoning step by step."}},
               description=THREE)
    plan = tool("plan", {"thinking": {"type": "string", "description": "Your plan."}}, description=THREE)
    mixed = build_trace([ROOT, gen(1, model=CLAUDE, tools=[SEARCH, act]), gen(2, tools=[plan])])
    md = render_md(build(write_traces(tmp_path, mixed=mixed), tokenizer="chars"))
    td11 = next(line for line in md.splitlines() if line.startswith("- TD-11 "))
    assert td11.endswith(". Candidates: `gen-0001` tools[1] act: reasoning (name), note (description).")
    other = build_trace([ROOT, gen(1, tools=[act])])
    md = render_md(build(write_traces(tmp_path / "other", other=other), tokenizer="chars"))
    td11 = next(line for line in md.splitlines() if line.startswith("- TD-11 "))
    assert td11.endswith(f"{RULES['TD-11'].observe} (not in these traces: no Claude model, nor Anthropic-shaped tools "
                         "on a call that names no model)")


def test_a_judged_rules_candidates_come_only_from_traces_its_scope_applies_to():
    """CANDIDATES take the rule's scope: a scope a trace doesn't show (MCP here, for a trace with no MCP tool) gives
    none from it, whatever its tools."""
    act = tool("act", {"reasoning": {"type": "string", "description": "Why you act."}}, description=THREE)
    _, plain = digested(gen(1, model=CLAUDE, tools=[act]))
    _, mcp = digested(gen(1, model=CLAUDE, tools=[tool("mcp__kb__act", {"reasoning": {"type": "string"}})]))
    assert CANDIDATES["TD-11"]("Claude API", [plain]) == ["`gen-0001` tools[0] act: reasoning (name)"]
    assert CANDIDATES["TD-11"]("MCP", [plain]) == []
    assert CANDIDATES["TD-11"]("MCP", [plain, mcp]) == ["`gen-0001` tools[0] mcp__kb__act: reasoning (name)"]
