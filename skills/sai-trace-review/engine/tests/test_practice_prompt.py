"""The best-practice checks of a trace's system prompt (SP; practice_checks/prompt.py). Each check is held to a gap, a
met and a not-seen case, and to the cases where it can't be sure (a prompt too close to its length line, sections
marked in another common way, a tool named in other words or called in another trace, a time that isn't a
timestamp), which are never a gap. The system prompt is read as toolfacts.system_text reads it, Anthropic's top-level
system included. Synthetic traces only."""

import json

from sai_trace.digest import build

from tests.practice_traces import (PROSE, SEARCH, THREE, agent_loop, assert_points_at_the_trace, asking, checked,
                                   digested, gen, history, practice, write_traces)
from tests.traces import build_trace, tool

FETCH = tool("fetch_page", {"url": {"type": "string", "description": "Which page."}}, ("url",), description=THREE)
ROOT = ("root-span-0001", None, "SPAN", "turn", 0.0, 60.0, {})


# ---- SP-02: sections ------------------------------------------------------------------------------------------------

def test_sp_sections_gap_met_and_not_seen():
    long = "# Role\n" + PROSE * 280                          # at least 3,050 tokens, one header
    trace, t = digested(gen(1, system=long))
    gap = practice(t, "SP-02")
    assert gap["status"] == "gap"
    assert gap["measured"]["summary"] == ("1 of 1 system prompt is over 2,000 tokens with fewer than 3 sections (the "
                                          "longest: at least 3,050 tokens, 1 section)")
    assert [(e["observation"], e["field"], e["path"], e["detail"]) for e in gap["evidence"]] == [
        ("gen-0001", "input", "messages.0.content", "at least 3,050 tokens, 1 section (headers, XML-tagged sections "
                                                    "or labelled lines)")]
    assert_points_at_the_trace(trace, gap)

    parts = "".join(f"# Part {k}\n{PROSE * 100}\n" for k in range(3))
    met = practice(digested(gen(1, system=parts))[1], "SP-02")
    assert met["status"] == "met"
    assert met["measured"]["summary"] == "the system prompt has 3 sections or more, or is 2,000 tokens or fewer"
    short = practice(digested(gen(1, system="You find cafés."))[1], "SP-02")
    assert short["status"] == "met"
    assert practice(digested(gen(1))[1], "SP-02")["measured"]["summary"] == (
        "no model call in this trace sends a system prompt")
    close = practice(digested(gen(1, system="# Role\n" + PROSE * 130))[1], "SP-02")
    assert close["status"] == "not-seen"                     # about 2,318 tokens by estimate, at least 1,416
    pair = digested(gen(1, system="# Role\n" + PROSE * 280))
    assert checked(pair, "SP-02", tokens=2000, sections=1)["status"] == "met"          # the threshold is the rule's


def test_sp_sections_counts_sections_marked_in_any_common_way():
    body = PROSE * 100
    for marked in (f"<role>{body}</role>\n<rules>{body}</rules>\n<output>{body}</output>",
                   f"Role:\n{body}\nRules:\n{body}\nOutput:\n{body}",
                   f"**Role**\n{body}\n**Rules**\n{body}\n**Output**\n{body}",
                   f"ROLE\n{body}\nRULES\n{body}\nOUTPUT\n{body}",
                   f"Role\n====\n{body}\nRules\n----\n{body}\n## Output\n{body}"):
        assert practice(digested(gen(1, system=marked))[1], "SP-02")["status"] == "met", marked[:20]


def test_sp_sections_reads_anthropics_top_level_system():
    trace, t = digested(gen(1, top_system=[{"type": "text", "text": "# Role\n" + PROSE * 280}]))
    gap = practice(t, "SP-02")
    assert gap["status"] == "gap" and gap["evidence"][0]["path"] == "system"
    assert_points_at_the_trace(trace, gap)


# ---- SP-05: tool guidance -------------------------------------------------------------------------------------------

def test_sp_tool_guidance_gap_met_and_not_seen():
    trace, t = digested(gen(1, tools=[SEARCH, FETCH], system="You find cafés. Use search first."))
    gap = practice(t, "SP-05")
    assert gap["status"] == "gap"
    assert gap["measured"]["summary"] == ("1 of 2 tools offered is never named by the system prompt nor called in the "
                                          "review's traces")
    assert [(e["observation"], e["field"], e["path"], e["detail"]) for e in gap["evidence"]] == [
        ("gen-0001", "input", "tools[1]", "fetch_page: never named by the system prompt, never called")]
    assert_points_at_the_trace(trace, gap)

    named = practice(digested(gen(1, tools=[SEARCH, FETCH], system="Use search, then fetch_page."))[1], "SP-05")
    assert named["status"] == "met"
    assert named["measured"]["summary"] == "every tool offered is named by the system prompt or called (2 of 2 named)"
    called = digested(gen(1, tools=[SEARCH, FETCH], system="Use search first.",
                          messages=history(("fetch_page", {"url": "u"}, "A page."))))
    assert practice(called[1], "SP-05")["status"] == "met"
    assert practice(digested(gen(1, tools=[SEARCH, FETCH]))[1], "SP-05")["measured"]["summary"] == (
        "no model call that offers tools sends a system prompt in this trace")
    assert practice(digested(gen(1, system="Use search."))[1], "SP-05")["measured"]["summary"] == (
        "no model call in this trace offers tools")


def test_sp_tool_guidance_knows_a_tool_named_in_other_words():
    mcp = tool("mcp__kb__get_content", {"doc_id": {"type": "string", "description": "Which."}}, description=THREE)
    camel = tool("fetchPage", {"url": {"type": "string", "description": "Which."}}, description=THREE)
    deferred = {**tool("archive", description=THREE), "defer_loading": True}
    for system, tools in (("Use search, then Fetch Page to read one.", [SEARCH, FETCH]),
                          ("Use search, then get_content for a document.", [SEARCH, mcp]),
                          ("Use search, then fetch_page.", [SEARCH, camel]),
                          ("Use search.", [SEARCH, deferred])):
        assert practice(digested(gen(1, tools=tools, system=system))[1], "SP-05")["status"] == "met", system


def test_sp_tool_guidance_counts_a_call_in_any_trace_of_the_review(tmp_path):
    """SP-05's criterion is the review's: a tool another trace calls is no gap in the one that doesn't."""
    offered = dict(tools=[SEARCH, FETCH], system="You find cafés. Use search first.")
    idle = build_trace([ROOT, gen(1, **offered)], trace_id="trace-idle-0001")
    busy = build_trace([ROOT, gen(1, **offered, output=asking("fetch_page", {"url": "u"}, "c1"))],
                       trace_id="trace-busy-0001")
    digest = build(write_traces(tmp_path, idle=idle, busy=busy), tokenizer="chars")
    statuses = {t["label"]: practice(t, "SP-05") for t in digest["traces"]}
    assert statuses["idle"]["status"] == "met" and statuses["busy"]["status"] == "met"
    assert statuses["idle"]["measured"]["summary"] == ("every tool offered is named by the system prompt or called "
                                                       "(1 of 2 named, 1 more called in another of the review's "
                                                       "traces)")
    assert {r["id"]: r for r in digest["practices"]["results"]}["SP-05"]["status"] == "met"
    alone = build(write_traces(tmp_path / "alone", idle=idle), tokenizer="chars")
    assert practice(alone["traces"][0], "SP-05")["status"] == "gap"
    assert json.loads(json.dumps(digest)) == digest


# ---- SP-08: a timestamp at the start --------------------------------------------------------------------------------

def test_sp_timestamp_at_start_gap_met_and_not_seen():
    trace, t = digested(gen(1, system="Current date and time: 2026-01-05 09:00:13 UTC.\nYou find cafés."))
    gap = practice(t, "SP-08")
    assert gap["status"] == "gap"
    assert gap["measured"]["summary"] == ("1 of 1 system prompt has a timestamp in its first 1,000 characters (to the "
                                          "second)")
    assert [(e["observation"], e["field"], e["path"], e["detail"]) for e in gap["evidence"]] == [
        ("gen-0001", "input", "messages.0.content", "a timestamp to the second at character 24")]
    assert_points_at_the_trace(trace, gap)
    assert "2026-01-05" not in json.dumps(t["practices"])

    met = practice(digested(gen(1, system="Today is 2026-01-05. You find cafés."))[1], "SP-08")
    assert met["status"] == "met"
    assert met["measured"]["summary"] == "no system prompt has a timestamp in its first 1,000 characters"
    late = practice(digested(gen(1, system="You find cafés. " * 70 + "Now: 2026-01-05 09:00."))[1], "SP-08")
    assert late["status"] == "met"                           # 1,120 characters in
    assert practice(digested(gen(1))[1], "SP-08")["status"] == "not-seen"
    pair = digested(gen(1, system="Current date and time: 2026-01-05 09:00:13 UTC."))
    assert checked(pair, "SP-08", characters=10)["status"] == "met"                     # the threshold is the rule's


def test_sp_timestamp_at_start_knows_a_timestamp_from_other_times():
    for system in ("Quote John 3:16 when asked.", "Open 9:00 AM to 5:00 PM, Monday to Friday.",
                   "Frame each chart 16:9.", "The API is on localhost:8080.", "A call may last 01:30:00 at most.",
                   "Version 2.10:30 of the guide."):
        assert practice(digested(gen(1, system=system))[1], "SP-08")["status"] == "met", system
    for system in ("It is now 2:05:40 PM.", "Current date and time: Mon, Jan 5, 2026, 9:00 AM.",
                   "Today is Monday, 2026-01-05 09:00.",
                   "Now: 2026-01-05 09:00:13. You find cafés.", "The current timestamp: 1736067613.",
                   "Today's date is 2026-01-05 and the time is 09:00:13."):
        assert practice(digested(gen(1, system=system))[1], "SP-08")["status"] == "gap", system
    for system in ("[Mon 2026-01-05 09:00] You find cafés.", "Jan 5, 2026, 9:00 AM: start.",
                   "timestamp: 1736067613. You find cafés.", "Logs now look like 2024-01-15 10:30:22.",
                   "As of 2026-01-05 09:00, you find cafés."):
        assert practice(digested(gen(1, system=system))[1], "SP-08")["status"] == "not-seen", system
    native = digested(gen(1, top_system="Local time 14:05:09 ICT. You find cafés."))
    assert practice(native[1], "SP-08")["evidence"][0]["path"] == "system"


def test_sp_timestamp_at_start_needs_the_current_time_or_a_stamp_that_changes():
    """A date and time in a prompt may be static (a log's format, an example, opening hours, a release): it is a
    timestamp only where a label says it is the current time, or where it changes between calls of one agent."""
    for system in ("Log lines look like 2024-01-15 10:30:22.", "Dates are ISO, e.g. 2024-01-15T10:30:00Z.",
                   "The office is closed on 2026-12-25 from 09:00 to 17:00.",
                   "Version 4 was released 2025-11-03 at 14:00 UTC."):
        found = practice(digested(gen(1, system=system))[1], "SP-08")
        assert found["status"] == "not-seen", system
    assert found["measured"]["summary"] == ("1 system prompt has a date and time in its first 1,000 characters, but "
                                            "nothing says it is the current time, and it doesn't change from call to "
                                            "call in this trace")
    now = practice(digested(gen(1, system="Current time: 2026-11-01 09:14:03. You find cafés."))[1], "SP-08")
    assert now["status"] == "gap"
    changing = agent_loop({"system": "Log 2026-01-05 09:00:01. You find cafés."},
                          {"system": "Log 2026-01-05 09:00:03. You find cafés.", "call": None})
    trace, t = digested(*changing)
    gap = practice(t, "SP-08")
    assert gap["status"] == "gap"
    assert [(e["observation"], e["path"], e["detail"]) for e in gap["evidence"]] == [
        ("gen-0002", "messages.0.content", "a timestamp to the second at character 5, which changes after `gen-0001`")]
    assert_points_at_the_trace(trace, gap)


# ---- false gaps found in self-review --------------------------------------------------------------------------------

def test_sp_sections_counts_each_system_message_as_a_section():
    parts = [{"role": "system", "content": PROSE * 100} for _ in range(3)]
    assert practice(digested(gen(1, messages=[*parts, {"role": "user", "content": "hi"}]))[1], "SP-02")["status"] == (
        "met")
    blocks = [{"type": "text", "text": PROSE * 100} for _ in range(3)]
    assert practice(digested(gen(1, top_system=blocks))[1], "SP-02")["status"] == "met"


def test_sp_tool_guidance_knows_tools_named_by_their_server():
    tools = [tool(f"mcp__kb__{name}", {"q": {"type": "string", "description": "What."}}, description=THREE)
             for name in ("lookup", "get_content")]
    assert practice(digested(gen(1, tools=tools, system="Use the kb tools for documents."))[1], "SP-05")["status"] == (
        "met")


def test_sp_timestamp_at_start_counts_a_time_of_day_only_after_a_label_that_says_it_is_now():
    """Ruling P21: a time of day with no date is the time of the request only after current time, local time, present
    time, time now, the time is, it is now or right now; a change counts only for a dated stamp; "as of" isn't now.
    Opening hours, a deadline, a meeting or a slot aren't the time of the request."""
    for system in ("Open now: 9:00 AM - 5:00 PM.", "Opening hours today: 9:00-17:00.",
                   "The deadline is now 17:00 (it was 15:00).", "Note: the current 14:00 slot is reserved for VIPs.",
                   "Today: 9:00 standup", "Our standup is now 9:30 on weekdays.",
                   "Meetings: today 14:00, tomorrow 10:00.", "Current: 09:00",
                   "The knowledge base is as of 2025-10-01 00:00 UTC."):
        assert practice(digested(gen(1, system=system))[1], "SP-08")["status"] != "gap", system
    growing = agent_loop({"system": "Notes: none."}, {"system": "Notes: the user wants lunch at 12:30.", "call": None})
    assert practice(digested(*growing)[1], "SP-08")["status"] != "gap"           # a time added, not a stamp changed
    for system in ("Current date and time: 2026-11-01 09:14:03", "Current time: 09:14:03"):
        assert practice(digested(gen(1, system=system))[1], "SP-08")["status"] == "gap", system


def test_sp_timestamp_at_start_counts_a_time_to_the_minute_only_where_it_changes():
    """M5: a time of day with no date and no seconds may be static (opening hours after "local time:"), so a label
    that says now isn't enough: it is a timestamp only where it changes between consecutive calls of one agent. Where
    it doesn't, the rule is not seen."""
    for system in ("Office hours, local time: 9:00-17:00.", "It is now 2:05 PM.", "The time is 09:14 UTC",
                   "Today's date is 2026-01-05 and the time is 09:00."):
        found = practice(digested(gen(1, system=system))[1], "SP-08")
        assert found["status"] == "not-seen", system
    assert found["measured"]["summary"] == (
        "1 system prompt has a time of day after a label that says it is now in its first 1,000 characters, but only "
        "to the minute, and it doesn't change from call to call in this trace: it may be static, such as opening "
        "hours")
    both = practice(digested(gen(1, system="Logs look like 2024-01-15 10:30:22. Local time: 14:05."))[1], "SP-08")
    assert both["status"] == "not-seen" and both["measured"]["unclear"] == 1
    assert both["measured"]["summary"].startswith("1 system prompt has a date and time in its first 1,000 characters")
    assert "; 1 system prompt has a time of day after a label that says it is now" in both["measured"]["summary"]
    static = agent_loop({"system": "Office hours, local time: 9:00-17:00. You find cafés."},
                        {"system": "Office hours, local time: 9:00-17:00. You find cafés.", "call": None})
    assert practice(digested(*static)[1], "SP-08")["status"] == "not-seen"      # the same in each call
    changing = agent_loop({"system": "Local time: 14:05. You find cafés."},
                          {"system": "Local time: 14:06. You find cafés.", "call": None})
    trace, t = digested(*changing)
    gap = practice(t, "SP-08")
    assert gap["status"] == "gap"
    assert [(e["observation"], e["path"], e["detail"]) for e in gap["evidence"]] == [
        ("gen-0002", "messages.0.content", "a timestamp to the minute at character 13, which changes after `gen-0001`")]
    assert_points_at_the_trace(trace, gap)
