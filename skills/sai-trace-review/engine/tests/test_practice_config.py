"""The best-practice checks of a trace's model configuration (MC; practice_checks/config.py). Each check is held to a
gap, a met and a not-seen case, and to the cases where it can't be sure (thinking not logged, a sub-agent's own
settings, a model on another platform), which are never a gap. Synthetic traces only."""

import copy

from tests.practice_traces import (CLAUDE, SEARCH, THREE, agent_loop, assert_points_at_the_trace, digested, gen,
                                   practice)
from tests.traces import call, tool

THINKING = {"type": "enabled", "budget_tokens": 2000}
FT = "ft:gpt-4o-mini-2024-07-18:org::abc123"
FETCH = tool("fetch_page", {"url": {"type": "string", "description": "Which page."}}, ("url",), description=THREE)


def strict(entry: dict) -> dict:
    marked = copy.deepcopy(entry)
    marked["function"]["strict"] = True
    return marked


def calls_two(*names: str) -> dict:
    return {"role": "assistant", "content": "", "tool_calls": [call(name, {}, f"c{k}") for k, name in
                                                                enumerate(names, 1)]}


# ---- MC-05: tool_choice ---------------------------------------------------------------------------------------------

def test_mc_tool_choice_gap_met_and_not_seen():
    trace, t = digested(gen(1, model=CLAUDE, tools=[SEARCH], params={"tool_choice": {"type": "any"},
                                                                    "thinking": THINKING}))
    gap = practice(t, "MC-05")
    assert gap["status"] == "gap"
    assert gap["measured"]["summary"] == ("1 of 1 Claude model call forces a tool with thinking on, or changes "
                                          "tool_choice from the previous call of the same agent")
    assert [(e["observation"], e["field"], e["path"], e["detail"]) for e in gap["evidence"]] == [
        ("gen-0001", None, None, "forces a tool (any) with thinking on")]
    assert_points_at_the_trace(trace, gap)
    steps = ({"params": {"tool_choice": "auto"}}, {"params": {"tool_choice": "any"}, "call": None})
    changed = practice(digested(*agent_loop(*steps, model=CLAUDE))[1], "MC-05")
    assert changed["status"] == "gap"
    assert changed["evidence"][0]["detail"] == "after `gen-0001`: tool_choice any, where it was auto"

    met = practice(digested(*agent_loop({"params": {"tool_choice": "auto"}},
                                        {"params": {"tool_choice": "auto"}, "call": None}, model=CLAUDE))[1], "MC-05")
    assert met["status"] == "met"
    assert met["measured"]["summary"] == ("no Claude model call forces a tool with thinking on, or changes tool_choice "
                                          "from the previous call of the same agent (2 calls)")
    unset = practice(digested(gen(1, model=CLAUDE, tools=[SEARCH]))[1], "MC-05")
    assert unset["status"] == "not-seen"
    assert unset["measured"]["summary"] == "no Claude model call in this trace logs tool_choice"
    other = practice(digested(gen(1, tools=[SEARCH], params={"tool_choice": "required"}))[1], "MC-05")
    assert other["status"] == "not-seen" and other["measured"]["summary"].startswith("not applicable: no Claude model")


def test_mc_tool_choice_reads_the_request_and_settings_written_as_text():
    trace, t = digested(gen(1, model=CLAUDE, tools=[SEARCH], request={"tool_choice": {"type": "any"},
                                                                     "thinking": THINKING}))
    gap = practice(t, "MC-05")
    assert gap["status"] == "gap" and [(e["field"], e["path"]) for e in gap["evidence"]] == [("input", "tool_choice")]
    assert_points_at_the_trace(trace, gap)
    texts = {"tool_choice": '{"type": "tool", "name": "search"}', "thinking": '{"type": "enabled", "budget_tokens": 1}'}
    assert practice(digested(gen(1, model=CLAUDE, tools=[SEARCH], params=texts))[1], "MC-05")["status"] == "gap"


def test_mc_tool_choice_claims_nothing_it_cannot_see():
    forced = {"tool_choice": {"type": "tool", "name": "search"}}
    cases = [
        gen(1, model=CLAUDE, tools=[SEARCH], params=forced),                                     # thinking not logged
        gen(1, model=CLAUDE, tools=[SEARCH], params=forced | {"thinking": {"type": "disabled"}}),
    ]
    for row in cases:
        assert practice(digested(row)[1], "MC-05")["status"] == "met"
    unlogged = agent_loop({"params": {"tool_choice": "auto"}}, {"call": None}, model=CLAUDE)      # absent is auto
    assert practice(digested(*unlogged)[1], "MC-05")["status"] == "met"
    main = agent_loop({"params": {"tool_choice": "auto"}, "at": 2.0},
                      {"params": {"tool_choice": "auto"}, "call": None, "at": 8.0}, model=CLAUDE)
    sub = gen(3, at=5.0, model=CLAUDE, system="You summarize notes.", tools=[FETCH], params={"tool_choice": "any"},
              messages=[{"role": "user", "content": "Summarize the notes."}])
    assert practice(digested(*main, sub)[1], "MC-05")["status"] == "met"                 # a sub-agent's own setting
    mixed = [gen(1, model="gpt-4o", tools=[SEARCH], params={"tool_choice": "required"}),
             gen(2, model=CLAUDE, tools=[SEARCH], params={"tool_choice": "auto"})]
    assert practice(digested(*mixed)[1], "MC-05")["measured"]["summary"].endswith("(1 call)")


# ---- MC-06: parallel calls on fine-tuned models with strict tools -----------------------------------------------

def test_mc_parallel_strict_gap_met_and_not_seen():
    trace, t = digested(gen(1, model=FT, tools=[strict(SEARCH), strict(FETCH)],
                            output=calls_two("search", "fetch_page")))
    gap = practice(t, "MC-06")
    assert gap["status"] == "gap"
    assert gap["measured"]["summary"] == ("1 of 1 output of a fine-tuned model calls two or more tools marked strict "
                                          "(up to 2)")
    assert [(e["observation"], e["field"], e["path"], e["detail"]) for e in gap["evidence"]] == [
        ("gen-0001", "output", "tool_calls", "2 calls to tools marked strict in one output")]
    assert_points_at_the_trace(trace, gap)

    one = practice(digested(gen(1, model=FT, tools=[strict(SEARCH)], output=calls_two("search")))[1], "MC-06")
    assert one["status"] == "met"
    assert one["measured"]["summary"] == ("no output of a fine-tuned model calls more than one tool marked strict "
                                          "(1 output)")
    base = practice(digested(gen(1, model="gpt-4o", tools=[strict(SEARCH)]))[1], "MC-06")
    assert base["status"] == "not-seen"
    assert base["measured"]["summary"] == "no fine-tuned OpenAI model (an ft: model id) in this trace"
    loose = practice(digested(gen(1, model=FT, tools=[SEARCH, FETCH], output=calls_two("search", "fetch_page")))[1],
                     "MC-06")
    assert loose["status"] == "not-seen"
    assert loose["measured"]["summary"] == "no fine-tuned model in this trace is offered tools marked strict"


def test_mc_parallel_strict_counts_only_strict_tools_on_openais_models():
    mixed = practice(digested(gen(1, model=FT, tools=[strict(SEARCH), FETCH],
                                  output=calls_two("search", "fetch_page")))[1], "MC-06")
    assert mixed["status"] == "met"                           # one of the two calls is to a strict tool
    oss = practice(digested(gen(1, model="openai/gpt-oss-120b", tools=[strict(SEARCH), strict(FETCH)],
                                output=calls_two("search", "fetch_page")))[1], "MC-06")
    assert oss["status"] == "not-seen" and oss["measured"]["summary"].startswith("not applicable: no OpenAI model")


# ---- fix round 1 --------------------------------------------------------------------------------------------------

def test_mc_tool_choice_reads_only_a_tool_choice_it_understands():
    """A tool_choice written in a form the check can't read (a Python dict as text) is no forced tool; where no
    call's can be read, the rule is not seen, not met on no calls."""
    odd = {"tool_choice": "{'type': 'auto'}", "thinking": THINKING}
    found = practice(digested(gen(1, model=CLAUDE, tools=[SEARCH], params=odd))[1], "MC-05")
    assert found["status"] == "not-seen"
    assert found["measured"]["summary"] == "the tool_choice the Claude model calls log can't be read"
    steps = ({"params": {"tool_choice": "auto"}}, {"params": {"tool_choice": "{'type': 'auto'}"}, "call": None})
    mixed = practice(digested(*agent_loop(*steps, model=CLAUDE))[1], "MC-05")
    assert mixed["status"] == "met" and mixed["measured"]["summary"].endswith("(1 call)")
