"""The best-practice checks of a trace's context (CX; practice_checks/context.py). Each check is held to a gap, a met
and a not-seen case, and to the cases where it can't be sure, which are never a gap. Calls are compared only within
one agent (ruling P11): a call follows an earlier one of the same generation name and model whose history it continues
and whose output it carries, so a sub-agent's calls between the main agent's, agents given the same input side by
side, and a call after a compaction aren't changes. Synthetic traces only."""

import pytest
from sai_trace.flags import LOW_CACHE_MIN_PROMPT, LOW_CACHE_RATIO

from tests.practice_traces import (PROSE, RULES, SEARCH, THREE, agent_loop, answer, asking,
                                   assert_points_at_the_trace, checked, digested, gen, history, practice, tokens,
                                   tool_span)
from tests.traces import tool

FETCH = tool("fetch_page", {"url": {"type": "string", "description": "Which page."}}, ("url",), description=THREE)
USER = {"role": "user", "content": "Find cafés near the station."}
FAILED = "Error: the search timed out."


def result(call_id: str, content: str) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def sub_agent(n: int, at: float, **kwargs) -> tuple:
    """A sub-agent's model call, run between the main agent's: the same generation name and model, another task."""
    return gen(n, at=at, system="You summarize notes.", tools=[FETCH], output=answer("Short."),
               messages=[{"role": "user", "content": "Summarize the notes."}], **kwargs)


# ---- CX-01: a stable prefix ----------------------------------------------------------------------------------------

def test_cx_stable_prefix_gap_met_and_not_seen():
    trace, t = digested(*agent_loop({"system": "You find cafés. Clock: 09:00:01."},
                                    {"system": "You find cafés. Clock: 09:00:03.", "call": None}))
    gap = practice(t, "CX-01")
    assert gap["status"] == "gap"
    assert gap["measured"]["summary"] == ("1 of 1 model call after an earlier call of the same agent changes its "
                                          "system prompt or reorders its tools")
    assert [(e["observation"], e["field"], e["path"], e["detail"]) for e in gap["evidence"]] == [
        ("gen-0002", "input", "messages.0.content", "after `gen-0001`: another system prompt")]
    assert_points_at_the_trace(trace, gap)
    trace, t = digested(*agent_loop({"tools": [SEARCH, FETCH]}, {"tools": [FETCH, SEARCH], "call": None}))
    reordered = practice(t, "CX-01")
    assert reordered["status"] == "gap"
    assert [(e["path"], e["detail"]) for e in reordered["evidence"]] == [
        ("tools", "after `gen-0001`: the same 2 tools in another order")]
    assert_points_at_the_trace(trace, reordered)

    met = practice(digested(*agent_loop({}, {}, {"call": None}))[1], "CX-01")
    assert met["status"] == "met"
    assert met["measured"]["summary"] == ("all 2 model calls after an earlier call of the same agent keep its system "
                                          "prompt and its tools' order")
    alone = practice(digested(gen(1, tools=[SEARCH], system="You find cafés."))[1], "CX-01")
    assert alone == {"id": "CX-01", "status": "not-seen", "evidence": [], "measured": {
        "summary": "no model call in this trace follows an earlier call of the same agent"}}


def test_cx_stable_prefix_compares_calls_only_within_one_agent():
    """Ruling P11: a sub-agent between the main agent's calls, agents given the same input side by side, a handoff to
    another agent (its system prompt and its tools both change), and a compaction (the history's first message
    changes) are not changes of one agent's prefix."""
    main = agent_loop({"at": 2.0}, {"call": None, "at": 8.0})
    between = practice(digested(*main, sub_agent(3, at=5.0))[1], "CX-01")
    assert between["status"] == "met" and "the model call after" in between["measured"]["summary"]
    side = [gen(1, system="You argue for.", messages=[USER], output=answer("Yes.")),
            gen(2, system="You argue against.", messages=[USER], output=answer("No."))]
    assert practice(digested(*side)[1], "CX-01")["status"] == "not-seen"
    handoff = agent_loop({}, {"system": "You book tables.", "tools": [FETCH], "call": None})
    assert practice(digested(*handoff)[1], "CX-01")["status"] == "not-seen"
    first = asking("search", {"q": "café"}, "c1")
    compacted = [gen(1, system="You find cafés.", tools=[SEARCH], messages=[USER], output=first),
                 gen(2, system="You find cafés, briefly.", tools=[SEARCH], output=answer(),
                     messages=[{"role": "user", "content": "Summary: the user wants cafés."}, first,
                               result("c1", "Lune.")])]
    assert practice(digested(*compacted)[1], "CX-01")["status"] == "not-seen"
    reminder = agent_loop({}, {"call": None})                   # a system message appended later isn't the prefix
    second = reminder[1][6]
    later = {**second, "input": {**second["input"], "messages": [*second["input"]["messages"],
                                                                 {"role": "system", "content": "Two steps left."}]}}
    appended = (reminder[0], (*reminder[1][:6], later))
    assert practice(digested(*appended)[1], "CX-01")["status"] == "met"


# ---- CX-02: the cache hit rate ------------------------------------------------------------------------------------

def test_cx_cache_hit_rate_gap_met_and_not_seen():
    trace, t = digested(*agent_loop({"usage": tokens(12000, 0)}, {"usage": tokens(14000, 2000), "call": None}))
    gap = practice(t, "CX-02")
    assert gap["status"] == "gap"
    assert gap["measured"]["summary"] == ("1 of 1 model call reading 10,000+ prompt tokens reads under 50% of them "
                                          "from the cache, after an earlier call of the same agent (the lowest: 14%)")
    assert [(e["observation"], e["field"], e["path"], e["detail"]) for e in gap["evidence"]] == [
        ("gen-0002", None, None, "14,000 prompt tokens, 14% from the cache, 2.0 s after `gen-0001`")]
    assert_points_at_the_trace(trace, gap)

    met = practice(digested(*agent_loop({"usage": tokens(12000, 0)},
                                        {"usage": tokens(14000, 13000), "call": None}))[1], "CX-02")
    assert met["status"] == "met"
    assert met["measured"]["summary"] == ("the model call reading 10,000+ prompt tokens reads 50% or more of them from "
                                          "the cache (the lowest: 93%); 1 more starts its agent's run with a cold "
                                          "cache")
    small = practice(digested(*agent_loop({"usage": tokens(800, 0)}, {"usage": tokens(900, 0), "call": None}))[1],
                     "CX-02")
    assert small["status"] == "met" and small["measured"]["summary"] == (
        "no model call reads 10,000 or more prompt tokens")
    bare = practice(digested(gen(1))[1], "CX-02")
    assert bare["status"] == "not-seen" and bare["measured"]["summary"] == (
        "no model call in this trace reports its prompt tokens")
    pair = digested(*agent_loop({"usage": tokens(12000, 0)}, {"usage": tokens(14000, 2000), "call": None}))
    assert checked(pair, "CX-02", prompt_tokens=20000, cached_percent=50)["status"] == "met"   # the rule's threshold


def test_cx_cache_hit_rate_claims_no_gap_where_no_cache_could_be_warm():
    """A call that starts its agent's run, one that follows its agent's last call by more than the cache's five
    minutes, and one whose usage doesn't report the cache at all can't show a design that misses the cache."""
    cold = practice(digested(gen(1, tools=[SEARCH], usage=tokens(12000, 0)))[1], "CX-02")
    assert cold["status"] == "not-seen"
    assert cold["measured"]["summary"] == ("1 model call reading 10,000+ prompt tokens reads under 50% of them from "
                                           "the cache, but no earlier call of its agent in the 5 minutes before it "
                                           "could have warmed the cache with 50% of its prompt")
    late = agent_loop({"usage": tokens(12000, 0), "at": 2.0}, {"usage": tokens(14000, 0), "at": 400.0, "call": None})
    assert practice(digested(*late)[1], "CX-02")["status"] == "not-seen"
    silent = agent_loop({"usage": tokens(12000, None)}, {"usage": tokens(14000, None), "call": None})
    unreported = practice(digested(*silent)[1], "CX-02")
    assert unreported["status"] == "not-seen"
    assert unreported["measured"]["summary"] == ("the model calls reading 10,000+ prompt tokens don't report what they "
                                                 "read from the cache")
    between = [*agent_loop({"usage": tokens(12000, 0), "at": 2.0}, {"usage": tokens(14000, 13000), "at": 8.0,
                                                                     "call": None}),
               sub_agent(3, at=5.0, usage=tokens(11000, 0))]            # the sub-agent's own first call is cold
    assert practice(digested(*between)[1], "CX-02")["status"] == "met"


# ---- CX-03: tool-set changes ---------------------------------------------------------------------------------------

def test_cx_tool_set_changes_gap_met_and_not_seen():
    trace, t = digested(*agent_loop({}, {"tools": [SEARCH, FETCH], "call": None}))
    gap = practice(t, "CX-03")
    assert gap["status"] == "gap"
    assert gap["measured"]["summary"] == ("1 of 1 model call after an earlier call of the same agent adds or removes "
                                          "tools")
    assert [(e["observation"], e["field"], e["path"], e["detail"]) for e in gap["evidence"]] == [
        ("gen-0002", "input", "tools", "after `gen-0001`: adds fetch_page")]
    assert_points_at_the_trace(trace, gap)
    removed = practice(digested(*agent_loop({"tools": [SEARCH, FETCH]}, {"call": None}))[1], "CX-03")
    assert removed["status"] == "gap" and removed["evidence"][0]["detail"] == "after `gen-0001`: removes fetch_page"

    met = practice(digested(*agent_loop({}, {}, {"call": None}))[1], "CX-03")
    assert met["status"] == "met"
    assert met["measured"]["summary"] == ("all 2 model calls after an earlier call of the same agent offer the same "
                                          "tools")
    assert practice(digested(gen(1, tools=[SEARCH]))[1], "CX-03")["status"] == "not-seen"


def test_cx_tool_set_changes_compares_calls_only_within_one_agent():
    main = agent_loop({"at": 2.0}, {"call": None, "at": 8.0})
    assert practice(digested(*main, sub_agent(3, at=5.0))[1], "CX-03")["status"] == "met"
    handoff = agent_loop({}, {"system": "You book tables.", "tools": [FETCH], "call": None})
    assert practice(digested(*handoff)[1], "CX-03")["status"] == "not-seen"
    final = agent_loop({}, {}, {"tools": None, "call": None})       # a last call offered no tools isn't compared
    assert practice(digested(*final)[1], "CX-03")["status"] == "met"


# ---- CX-06: errors kept ---------------------------------------------------------------------------------------------

OUT1, OUT2, OUT3 = (asking("search", {"q": "café"}, "c1"), asking("search", {"q": "cafe"}, "c2"),
                    asking("fetch_page", {"url": "u"}, "c3"))
OUTA, GOOD = asking("fetch_page", {"url": "u"}, "ca"), result("ca", "A page.")
BEFORE = [USER, OUTA, GOOD]                  # a result that didn't fail, which every later call keeps
SHARED = dict(system="You find cafés.", tools=[SEARCH, FETCH])


def failing(fourth: list[dict], *, fifth: list[dict] | None = None) -> list[tuple]:
    """An agent that reads a page, then searches and fails: call 3 holds the failure beside the page, and calls 4
    (and 5) hold `fourth` (`fifth`)."""
    rows = [gen(1, messages=[USER], output=OUTA, **SHARED),
            gen(2, messages=BEFORE, output=OUT1, **SHARED),
            gen(3, messages=[*BEFORE, OUT1, result("c1", FAILED)], output=OUT2, **SHARED),
            gen(4, messages=fourth, output=OUT3 if fifth else answer(), **SHARED)]
    if fifth:
        rows.append(gen(5, messages=fifth, output=answer(), **SHARED))
    return rows


KEPT = [*BEFORE, OUT1, result("c1", FAILED), OUT2, result("c2", "Lune.")]


def test_cx_errors_kept_gap_met_and_not_seen():
    trace, t = digested(*failing([*BEFORE, OUT2, result("c2", "Lune.")]))
    gap = practice(t, "CX-06")
    assert gap["status"] == "gap"
    assert gap["measured"]["summary"] == ("1 of 1 failed tool result drops out of the same agent's input within 3 "
                                          "model calls, with no compaction")
    assert [(e["observation"], e["field"], e["path"], e["detail"]) for e in gap["evidence"]] == [
        ("gen-0003", "input", "messages.5.content", "search's failed result is gone from `gen-0004`'s input")]
    assert_points_at_the_trace(trace, gap)

    met = practice(digested(*failing(KEPT))[1], "CX-06")
    assert met["status"] == "met"
    assert met["measured"]["summary"] == ("the failed tool result stays in the same agent's input in the calls that "
                                          "follow it (up to 3)")
    assert practice(digested(*agent_loop({}, {"call": None}))[1], "CX-06")["status"] == "not-seen"      # no failure
    last = failing([USER])[:3]                                   # the failure is in the agent's last call
    assert practice(digested(*last)[1], "CX-06")["measured"]["summary"] == (
        "no failed tool result with a call id is followed by a later call of the same agent")
    later = failing(KEPT, fifth=[*BEFORE, OUT2, result("c2", "Lune."), OUT3, result("c3", "A page.")])
    assert practice(digested(*later)[1], "CX-06")["status"] == "gap"                # gone by the 2nd call after it
    assert checked(digested(*later), "CX-06", calls=1)["status"] == "met"           # the threshold is the rule's


def test_cx_errors_kept_claims_no_gap_where_a_compaction_or_clearing_may_explain_it():
    compacted = failing([USER, OUT2, result("c2", "Lune.")])                       # the page's result went too
    assert practice(digested(*compacted)[1], "CX-06")["status"] == "not-seen"
    cleared = [*BEFORE, OUT1, result("c1", "[cleared]"), OUT2, result("c2", "Lune.")]
    assert practice(digested(*failing(cleared))[1], "CX-06")["status"] == "met"     # the result is still there
    page = result("c1", "Error handling in Python uses try and except.")
    document = [gen(1, messages=[USER], output=OUTA, **SHARED),
                gen(2, messages=BEFORE, output=OUT1, **SHARED),
                gen(3, messages=[*BEFORE, OUT1, page], output=OUT2, **SHARED),
                gen(4, messages=[*BEFORE, OUT2, result("c2", "Lune.")], output=answer(), **SHARED)]
    assert practice(digested(*document)[1], "CX-06")["status"] == "not-seen"       # a page about errors, not one


def test_cx_errors_kept_cannot_tell_a_drop_where_the_failure_was_the_only_result():
    """A chat harness that keeps only the text between turns drops every tool result, a failure among them: where the
    history held no result but the failed one, nothing shows the failure was singled out."""
    said = answer("The search failed; please try again.")
    rows = [gen(1, messages=[USER], output=OUT1, **SHARED),
            gen(2, messages=[USER, OUT1, result("c1", FAILED)], output=said, **SHARED),
            gen(3, messages=[USER, said, {"role": "user", "content": "Try again."}], output=answer(), **SHARED)]
    found = practice(digested(*rows)[1], "CX-06")
    assert found["status"] == "not-seen"
    assert found["measured"]["summary"] == ("1 failed tool result left the input, but no other result was there to "
                                            "tell a compaction from its removal")


# ---- CX-09: what sub-agents pass back --------------------------------------------------------------------------------

TASK = tool("task", {"description": {"type": "string", "description": "What to do."},
                     "subagent_type": {"type": "string", "description": "Which agent."}}, description=THREE)


def test_cx_subagent_return_size_gap_met_and_not_seen():
    trace, t = digested(gen(1, tools=[TASK], messages=history(("task", {"description": "d"}, PROSE * 400))))
    gap = practice(t, "CX-09")
    assert gap["status"] == "gap"
    assert gap["measured"]["summary"] == ("1 of 1 sub-agent result passed back is over 4,000 tokens (the largest: "
                                          "22,800 characters, at least 4,355 tokens)")
    assert [(e["observation"], e["field"], e["path"], e["detail"]) for e in gap["evidence"]] == [
        ("gen-0001", "input", "messages.2.content", "turn 1: task: 22,800 characters, at least 4,355 tokens")]
    assert_points_at_the_trace(trace, gap)

    met = practice(digested(gen(1, tools=[TASK], messages=history(("task", {}, "A short summary."))))[1], "CX-09")
    assert met["status"] == "met"
    assert met["measured"]["summary"] == ("the sub-agent result passed back is 4,000 tokens or fewer (the largest: "
                                          "about 5 tokens by estimate)")
    assert practice(digested(gen(1, tools=[SEARCH]))[1], "CX-09")["measured"]["summary"] == (
        "no sub-agent passes a result back in this trace")
    close = practice(digested(gen(1, tools=[TASK], messages=history(("task", {}, PROSE * 300))))[1], "CX-09")
    assert close["status"] == "not-seen"                  # about 5,344 tokens by estimate, at least 3,266


def test_cx_subagent_return_size_needs_to_see_a_sub_agent():
    """A tool named task is a sub-agent only where the trace shows one: a parameter for the agent to run, or model
    calls inside its TOOL span. A to-do list's task tool isn't."""
    todo = tool("task", {"title": {"type": "string", "description": "The task."}}, description=THREE)
    plain = digested(gen(1, tools=[todo], messages=history(("task", {"title": "t"}, PROSE * 400))))
    assert practice(plain[1], "CX-09")["status"] == "not-seen"
    span = ("tool-0001", "root-span-0001", "TOOL", "task", 3.2, 3.9,
            {"output": {"content": PROSE * 400, "status": "success", "tool_call_id": "c1"}})
    inner = gen(9, at=3.3, parent="tool-0001", messages=[{"role": "user", "content": "Research cafés."}])
    ran = digested(gen(1, tools=[todo], messages=history(("task", {"title": "t"}, PROSE * 400))), span, inner)
    assert practice(ran[1], "CX-09")["status"] == "gap"
    assert practice(digested(tool_span(1, "task", PROSE * 400))[1], "CX-09")["status"] == "not-seen"


# ---- false gaps found in self-review --------------------------------------------------------------------------------

def test_cx_cache_hit_rate_needs_the_call_to_have_had_half_its_prompt_to_reuse():
    """After a large tool result, most of a call's prompt is new: a cache-friendly agent still reads under half of it
    from the cache. Only a call whose earlier call of its agent sent at least half of its prompt is judged."""
    grown = agent_loop({"usage": tokens(3000, 0)}, {"usage": tokens(23000, 2900), "call": None})
    assert practice(digested(*grown)[1], "CX-02")["status"] == "not-seen"


def test_cx_errors_kept_follows_a_failed_result_by_its_text_too():
    """A framework that writes new call ids when it writes the history again hasn't dropped a failure it keeps."""
    renamed = [*BEFORE, asking("search", {"q": "café"}, "x1"), result("x1", FAILED), OUT2, result("c2", "Lune.")]
    assert practice(digested(*failing(renamed))[1], "CX-06")["status"] == "met"


def test_cx_errors_kept_follows_a_renamed_failure_past_the_call_that_renamed_it():
    """A failure kept under a new id is followed on by its text, and counted once."""
    renamed = [*BEFORE, asking("search", {"q": "café"}, "x1"), result("x1", FAILED), OUT2, result("c2", "Lune.")]
    kept = practice(digested(*failing(renamed, fifth=[*renamed, OUT3, result("c3", "A page.")]))[1], "CX-06")
    assert kept["status"] == "met" and kept["measured"]["failed"] == 1
    gone = practice(digested(*failing(renamed, fifth=[*BEFORE, OUT2, result("c2", "Lune."), OUT3,
                                                     result("c3", "A page.")]))[1], "CX-06")
    assert gone["status"] == "gap" and gone["measured"]["failed"] == 1


@pytest.mark.parametrize("key", ["cacheReadInputTokens", "prompt_cache_hit_tokens", "cache_hit_tokens"])
def test_cx_cache_hit_rate_leaves_a_cache_field_it_cannot_read_unreported(key):
    """Ruling P22: a cache field the digest doesn't read (usage_of counts keys holding cache_read or cached) leaves the
    call's cached tokens at 0: the call doesn't report the cache, and the rule is not seen, never a 0% gap."""
    def usage(prompt: int, cached: int) -> dict:
        return {"promptTokens": prompt, "completionTokens": 50,
                "usageDetails": {"input": prompt - cached, key: cached, "output": 50}}

    rows = agent_loop({"usage": usage(12000, 0), "at": 2.0}, {"usage": usage(14000, 12000), "at": 5.0, "call": None})
    found = practice(digested(*rows)[1], "CX-02")
    assert found["status"] == "not-seen"
    assert found["measured"]["summary"] == ("the model calls reading 10,000+ prompt tokens don't report what they read "
                                            "from the cache")


def test_cx_cache_hit_rate_judges_the_share_on_the_smallest_prompt_the_usage_allows():
    """Where a usage's input already holds the tokens read from the cache (an instrumentation that passes OpenAI's
    prompt_tokens as input, beside cache_read_input_tokens), the digest counts them twice in the prompt; CX-02 judges
    the share on the smallest prompt the numbers allow, and the digest's own numbers stay as they were."""
    def usage(prompt: int, cached: int) -> dict:
        return {"promptTokens": prompt, "completionTokens": 50,
                "usageDetails": {"input": prompt, "cache_read_input_tokens": cached, "output": 50}}

    rows = agent_loop({"usage": usage(12000, 0), "at": 2.0}, {"usage": usage(14000, 12000), "at": 5.0, "call": None})
    _, t = digested(*rows)
    assert t["llm_calls"][1]["prompt_tokens"] == 26000                    # usage_of's reading, unchanged
    found = practice(t, "CX-02")
    assert found["status"] == "met" and "(the lowest: 86%)" in found["measured"]["summary"]


def test_cx_cache_hit_rate_leaves_a_call_that_reports_only_cache_writes_unreported():
    def usage(prompt: int) -> dict:
        return {"promptTokens": prompt, "completionTokens": 50,
                "usageDetails": {"input": prompt, "cache_creation_input_tokens": prompt, "output": 50}}

    rows = agent_loop({"usage": usage(12000), "at": 2.0}, {"usage": usage(14000), "at": 5.0, "call": None})
    found = practice(digested(*rows)[1], "CX-02")
    assert found["status"] == "not-seen"
    assert found["measured"]["summary"] == ("the model calls reading 10,000+ prompt tokens don't report what they read "
                                            "from the cache")


def test_cx_cache_hit_rate_holds_the_low_cache_flags_numbers():
    """CX-02 is the low-cache flag's measure: the rule's numbers are the flag's."""
    assert RULES["CX-02"].threshold == {"prompt_tokens": LOW_CACHE_MIN_PROMPT, "cached_percent": LOW_CACHE_RATIO * 100}
