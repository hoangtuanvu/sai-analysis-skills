"""The best-practice checks of a trace's tool definitions (TD; practice_checks/tools.py). Each check is held to a
gap, a met and a not-seen case, and to the cases where it can't be sure, which are never a gap. Synthetic traces
only."""

import json

from sai_trace.practice_checks import CHECKS

from tests.practice_traces import (ANTHROPIC_SEARCH, CLAUDE, SEARCH, THREE, assert_points_at_the_trace, calling,
                                   digested, gen, practice)
from tests.traces import tool


def test_td_description_length_gap_met_and_not_seen():
    short = tool("search", description="Search the guide. Hidden-sentence-marker")
    full = tool("fetch", description=THREE)
    trace, t = digested(gen(1, tools=[full, short]))
    gap = practice(t, "TD-01")
    assert gap["status"] == "gap"
    assert gap["measured"] == {"summary": "1 of 2 tools has a description under 3 sentences", "tools": 2, "short": 1,
                               "fewest_sentences": 2}
    assert [(e["observation"], e["field"], e["path"]) for e in gap["evidence"]] == [("gen-0001", "input", "tools[1]")]
    assert gap["evidence"][0]["detail"] == "search: 2 sentences"
    assert "Hidden-sentence-marker" not in json.dumps(t["practices"])
    assert_points_at_the_trace(trace, gap)

    met = practice(digested(gen(1, tools=[full, tool("fetch_all", description=THREE)]))[1], "TD-01")
    assert met["status"] == "met"
    assert met["measured"]["summary"] == "all 2 tools have descriptions of 3 sentences or more"
    assert practice(digested(gen(1))[1], "TD-01")["status"] == "not-seen"                      # no tools offered
    builtin = {"type": "web_search_20250305", "name": "web_search"}
    unread = practice(digested(gen(1, tools=[builtin]))[1], "TD-01")                          # no shape it can read
    assert unread["status"] == "not-seen" and unread["evidence"] == []


def test_td_description_length_judges_a_tool_by_its_weaker_definition():
    weaker = tool("fetch", description="Fetch.")
    _, t = digested(gen(1, tools=[tool("fetch", description=THREE)]), gen(2, tools=[weaker]))
    gap = practice(t, "TD-01")
    assert gap["status"] == "gap" and gap["measured"]["tools"] == 1
    assert [(e["observation"], e["path"], e["detail"]) for e in gap["evidence"]] == [
        ("gen-0002", "tools[0]", "fetch: 1 sentence")]
    assert practice(digested(gen(1, tools=[tool("ping", description="")]))[1], "TD-01")["evidence"][0]["detail"] == (
        "ping: no description")


def test_td_parameter_clarity_gap_met_and_not_seen():
    vague = tool("lookup", {"user": {"type": "string", "description": "Who to look up."}, "q": {"type": "string"}},
                 description=THREE)
    trace, t = digested(gen(1, tools=[SEARCH, vague]))
    gap = practice(t, "TD-02")
    assert gap["status"] == "gap"
    assert gap["measured"] == {"summary": "1 of 3 parameters has no description; 1 is named user",
                               "tools": 2, "params": 3, "undescribed": 1, "vague_names": 1}
    assert [(e["path"], e["detail"]) for e in gap["evidence"]] == [
        ("tools[1]", "lookup: 1 of 2 parameters has no description; named user")]
    assert_points_at_the_trace(trace, gap)

    clear = tool("lookup", {"user_id": {"type": "string", "description": "Who to look up."}}, description=THREE)
    met = practice(digested(gen(1, tools=[SEARCH, clear]))[1], "TD-02")
    assert met["status"] == "met"
    assert met["measured"]["summary"] == "all 2 parameters have a description, and none is named user"
    optional = tool("lookup", {"when": {"anyOf": [{"type": "string", "description": "The day."}, {"type": "null"}]}},
                    description=THREE)
    assert practice(digested(gen(1, tools=[optional]))[1], "TD-02")["status"] == "met"    # described on a member
    bare = practice(digested(gen(1, tools=[tool("ping", description=THREE)]))[1], "TD-02")
    assert bare["status"] == "not-seen" and bare["measured"]["summary"] == "the tool offered takes no parameters"
    assert practice(digested(gen(1))[1], "TD-02")["status"] == "not-seen"


def test_td_parameter_clarity_names_only_its_sources_example():
    """I4: TD-02's one naming source says "instead of a parameter named user, try a parameter named user_id". No source
    names data or input, so a described parameter named either isn't a gap; one named user still is."""
    for name in ("data", "input", "DATA"):
        named = tool("lookup", {name: {"type": "string", "description": "What to look up."}}, description=THREE)
        found = practice(digested(gen(1, tools=[named]))[1], "TD-02")
        assert found["status"] == "met", name
        assert found["measured"]["summary"] == "the parameter has a description, and it is not named user", name
    user = tool("lookup", {"user": {"type": "string", "description": "Who to look up."}}, description=THREE)
    gap = practice(digested(gen(1, tools=[user]))[1], "TD-02")
    assert gap["status"] == "gap"
    assert gap["measured"]["summary"] == "1 of 1 parameter is named user"


def test_td_tool_count_gap_met_and_not_seen():
    many = [tool(f"tool_{i:02d}", description=THREE) for i in range(20)]
    trace, t = digested(gen(1, tools=many), gen(2, tools=many[:5]))
    gap = practice(t, "TD-05")
    assert gap["status"] == "gap"
    assert gap["measured"] == {"summary": "1 of 2 model calls offers 20 tools or more (up to 20)", "calls": 2,
                               "over": 1, "most_tools": 20, "deferred": 0}
    assert [(e["observation"], e["field"], e["path"], e["detail"]) for e in gap["evidence"]] == [
        ("gen-0001", "input", "tools", "20 tools offered")]
    assert_points_at_the_trace(trace, gap)

    met = practice(digested(gen(1, tools=many[:19]))[1], "TD-05")
    assert met["status"] == "met" and met["measured"]["summary"] == "the model call offers 19 tools, fewer than 20"
    two = practice(digested(gen(1, tools=many[:3]), gen(2, tools=many[:4]))[1], "TD-05")
    assert two["measured"]["summary"] == "every model call offers fewer than 20 tools (at most 4)"
    assert practice(digested(gen(1))[1], "TD-05")["status"] == "not-seen"


def test_td_tool_count_counts_tools_it_cannot_read():
    many = [tool(f"tool_{i:02d}", description=THREE) for i in range(20)]
    builtin = {"type": "web_search_20250305", "name": "web_search"}           # one tool, of the provider's own
    declared = {"function_declarations": [{"name": "a"}, {"name": "b"}]}       # a list of named tools
    assert practice(digested(gen(1, tools=[*many[:19], builtin]))[1], "TD-05")["status"] == "gap"
    assert practice(digested(gen(1, tools=[*many[:18], declared]))[1], "TD-05")["status"] == "gap"
    assert practice(digested(gen(1, tools=[*many[:17], declared]))[1], "TD-05")["status"] == "met"


def test_td_name_pattern_gap_met_and_not_seen():
    dotted = tool("web.search", description=THREE)
    trace, t = digested(gen(1, model=CLAUDE, tools=[dotted, tool("fetch-page", description=THREE)]))
    gap = practice(t, "TD-08")
    assert gap["status"] == "gap"
    assert gap["measured"] == {"summary": "1 of 2 tool names breaks the pattern ^[a-zA-Z0-9_-]{1,128}$", "tools": 2,
                               "bad_names": 1}
    assert [(e["path"], e["detail"]) for e in gap["evidence"]] == [
        ("tools[0]", "web.search: has characters other than letters, digits, _ and -")]
    assert_points_at_the_trace(trace, gap)

    long = tool("a" * 129, description=THREE)
    assert practice(digested(gen(1, model=CLAUDE, tools=[long]))[1], "TD-08")["evidence"][0]["detail"].endswith(
        ": longer than 128 characters")
    met = practice(digested(gen(1, model=CLAUDE, tools=[tool("web_search"), tool("fetch-page")]))[1], "TD-08")
    assert met["status"] == "met"
    assert met["measured"]["summary"] == "all 2 tool names match ^[a-zA-Z0-9_-]{1,128}$"
    elsewhere = practice(digested(gen(1, tools=[dotted]))[1], "TD-08")         # an OpenAI-shaped tool, no Claude model
    assert elsewhere == {"id": "TD-08", "status": "not-seen", "evidence": [],
                         "measured": {"summary": "not applicable: no Claude model, nor Anthropic-shaped tools on a "
                                                 "call that names no model in this trace"}}


def test_td_name_pattern_judges_only_the_tools_a_claude_model_was_offered():
    shaped = {**ANTHROPIC_SEARCH, "name": "web.search"}
    assert practice(digested(gen(1, tools=[shaped], model=None))[1], "TD-08")["status"] == "gap"   # no model named
    named = practice(digested(gen(1, tools=[shaped]))[1], "TD-08")          # a named model of no known platform
    assert named["status"] == "not-seen" and named["measured"]["summary"].startswith("not applicable: ")
    mixed = digested(gen(1, model=CLAUDE, tools=[tool("fetch")]), gen(2, tools=[tool("web.search")]))
    result = practice(mixed[1], "TD-08")
    assert result["status"] == "met" and result["measured"]["tools"] == 1       # web.search went to another model
    sub = digested(gen(1, model=CLAUDE), gen(2, tools=[tool("web.search")]))     # Claude was offered no tools
    assert practice(sub[1], "TD-08") == {
        "id": "TD-08", "status": "not-seen", "evidence": [],
        "measured": {"summary": "no tools offered to a Claude model in this trace"}}


def test_td_malformed_arguments_gap_met_and_not_seen():
    trace, t = digested(calling('{"q": "caf'))
    gap = practice(t, "TD-09")
    assert gap["status"] == "gap"
    assert gap["measured"] == {
        "summary": "1 of 1 tool call has arguments that don't parse as JSON or leave out a required parameter",
        "tool_calls": 1, "compared": 0, "unparsed": 1, "missing_required": 0}
    assert [(e["observation"], e["field"], e["path"], e["detail"]) for e in gap["evidence"]] == [
        ("gen-0001", "output", "tool_calls.0", "search: its arguments don't parse as JSON")]
    assert_points_at_the_trace(trace, gap)

    trace, t = digested(calling("{}"))
    missing = practice(t, "TD-09")
    assert missing["status"] == "gap" and missing["measured"]["missing_required"] == 1
    assert missing["evidence"][0]["detail"] == "search: leaves out the required q"
    met = practice(digested(calling('{"q": "café"}'))[1], "TD-09")
    assert met["status"] == "met"
    assert met["measured"]["summary"] == ("the tool call has arguments that parse and carry its required parameters "
                                          "(1 of 1 compared with a schema)")
    assert practice(digested(gen(1, tools=[SEARCH]))[1], "TD-09")["status"] == "not-seen"      # no tool call made


def test_td_malformed_arguments_claims_nothing_it_cannot_compare():
    assert practice(digested(calling({"q": "café"}))[1], "TD-09")["status"] == "met"        # arguments as a dict
    ping = tool("ping", description=THREE)
    assert practice(digested(calling("", name="ping", tools=(ping,)))[1], "TD-09")["status"] == "met"   # no arguments
    assert practice(digested(calling(""))[1], "TD-09")["status"] == "gap"                   # search needs its q
    unknown = practice(digested(calling('{"q": "x"}', name="lookup"))[1], "TD-09")          # no schema to compare
    assert unknown["status"] == "not-seen" and unknown["measured"]["compared"] == 0
    python = practice(digested(calling("{'q': 'café'}"))[1], "TD-09")                      # logged as a Python dict
    assert python["status"] == "not-seen" and python["measured"]["unparsed"] == 0
    twice = practice(digested(calling(json.dumps('{"q": "café"}')))[1], "TD-09")            # JSON inside a JSON string
    assert twice["status"] == "met"
    no_tools = practice(digested(calling('{"q": "x"}', tools=None))[1], "TD-09")
    assert no_tools["status"] == "not-seen"


def test_td_11_is_judged_by_the_run_not_measured():
    """Ruling P17: a parameter named reasoning that asks for a short justification is the rule's own advice, so a name
    can't decide TD-11. The engine measures nothing for it; digest.md lists its candidates for the run."""
    named = tool("act", {"reasoning": {"type": "string", "description": "Why you act."}}, description=THREE)
    _, t = digested(gen(1, model=CLAUDE, tools=[named]))
    assert "TD-11" not in {result["id"] for result in t["practices"]}
    assert "td_reasoning_parameter" not in CHECKS


def test_td_tool_count_leaves_out_deferred_tools():
    """A tool marked defer_loading isn't loaded at the start of a turn: a harness that defers most of its tools, as
    TD-05's own second clause advises, offers only the rest."""
    loaded = [tool(f"tool_{i:02d}", description=THREE) for i in range(3)]
    deferred = [{**tool(f"later_{i:02d}", description=THREE), "defer_loading": True} for i in range(10)]
    inside = [tool(f"inner_{i:02d}", description=THREE) for i in range(7)]
    for entry in inside:
        entry["function"]["defer_loading"] = True
    shaped = [{**ANTHROPIC_SEARCH, "name": f"anthropic_{i:02d}", "defer_loading": True} for i in range(10)]
    met = practice(digested(gen(1, tools=[*loaded, *deferred, *inside, *shaped]))[1], "TD-05")
    assert met["status"] == "met"
    assert met["measured"]["summary"] == "the model call offers 3 tools, fewer than 20 (27 more are deferred)"
    many = [tool(f"tool_{i:02d}", description=THREE) for i in range(20)]
    gap = practice(digested(gen(1, tools=[*many, *deferred]))[1], "TD-05")
    assert gap["status"] == "gap"                                      # 20 are still loaded
    assert gap["measured"]["summary"] == "1 of 1 model call offers 20 tools or more (up to 20, besides 10 deferred)"


def test_td_malformed_arguments_says_when_it_found_no_tool_calls_it_could_read():
    """No tool call in a form the check reads isn't proof that no tool was called: an Anthropic-native output's
    tool_use blocks, for one, aren't read."""
    native = {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "search", "input": {"q": "a"}}]}
    for rows in ((gen(1, tools=[SEARCH]),), (gen(1, tools=[SEARCH], output=native),)):
        found = practice(digested(*rows)[1], "TD-09")
        assert found["status"] == "not-seen"
        assert found["measured"]["summary"] == "found no tool calls it could read in this trace's model outputs"
