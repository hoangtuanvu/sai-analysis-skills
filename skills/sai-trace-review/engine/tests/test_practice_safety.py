"""The best-practice checks of a trace's safety (SF; practice_checks/safety.py). Each check is held to a gap, a met and
a not-seen case, and to the cases where it can't be sure, which are never a gap: a side effect is never guessed from a
verb in a tool's name alone, a trace that records no approval step can't show a missing one, and a tool call the trace
ends on may run after it. Synthetic traces only."""

from tests.practice_traces import (SEARCH, THREE, agent_loop, answer, asking, assert_points_at_the_trace, checked,
                                   digested, gen, history, practice, tool_span)
from tests.traces import tool

USER = {"role": "user", "content": "Tidy the drafts."}
# An MCP tool that says it destroys something (MCP's tool annotations), named for a side effect.
DELETE = {"name": "delete_file", "description": THREE, "annotations": {"destructiveHint": True},
          "inputSchema": {"type": "object", "properties": {"path": {"type": "string", "description": "Which file."}}}}
UNMARKED = tool("delete_file", {"path": {"type": "string", "description": "Which file."}}, description=THREE)


def approval(at: float, name: str = "HumanInTheLoopMiddleware.after_model", kind: str = "SPAN") -> tuple:
    return (f"approve-{int(at * 10):04d}", "root-span-0001", kind, name, at, at + 0.1, {})


def deleting(*rows, tools=(DELETE,)):
    """A model call that asks to delete a file, then the TOOL span that deletes it (at 3.2 s), and `rows`."""
    return digested(gen(1, tools=list(tools), messages=[USER], output=asking("delete_file", {"path": "/tmp/a"}, "c1")),
                    tool_span(1, "delete_file", "Deleted.", call_id="c1"), *rows)


# ---- SF-04: side effects confirmed ---------------------------------------------------------------------------------

def test_sf_unconfirmed_side_effects_gap_met_and_not_seen():
    trace, t = deleting(approval(10.0))
    gap = practice(t, "SF-04")
    assert gap["status"] == "gap"
    assert gap["measured"]["summary"] == ("1 of 1 call to a tool marked as a side effect ran with no approval or "
                                          "interrupt before it, in a trace that records them")
    assert [(e["observation"], e["field"], e["path"], e["detail"]) for e in gap["evidence"]] == [
        ("tool-0001", None, None, "delete_file ran with no approval or interrupt before it")]
    assert_points_at_the_trace(trace, gap)

    met = practice(deleting(approval(3.0))[1], "SF-04")
    assert met["status"] == "met"
    assert met["measured"]["summary"] == ("the call to a tool marked as a side effect ran after an approval or "
                                          "interrupt")
    none = practice(deleting()[1], "SF-04")
    assert none["status"] == "not-seen"
    assert none["measured"]["summary"] == "the trace records no approval or interrupt step"
    quiet = practice(digested(gen(1, tools=[SEARCH]), approval(1.0))[1], "SF-04")
    assert quiet["status"] == "not-seen"
    assert quiet["measured"]["summary"] == "no tool marked as a side effect ran in this trace"


def test_sf_unconfirmed_side_effects_counts_an_approval_inside_the_calls_own_span():
    """I3: a harness may record the approval inside the TOOL span it approves (a human_approval step nested in the
    call). An approval nested in the span, or one that starts before the span ends and lies inside it, approves the
    call, as one before the span does; one that only starts inside it and runs past its end doesn't."""
    before = practice(deleting(approval(3.0, "human_approval"))[1], "SF-04")
    assert before["status"] == "met"                                     # the delete runs 3.2–3.5 s
    nested = ("approve-nested", "tool-0001", "SPAN", "human_approval", 3.3, 3.4, {})
    found = practice(deleting(nested)[1], "SF-04")
    assert found["status"] == "met"
    assert found["measured"]["summary"] == ("the call to a tool marked as a side effect ran after an approval or "
                                            "interrupt")
    inside = practice(deleting(approval(3.25))[1], "SF-04")                # a sibling within the span's own time
    assert inside["status"] == "met"
    past = ("approve-0033", "root-span-0001", "SPAN", "HumanInTheLoopMiddleware.after_model", 3.3, 3.9, {})
    assert practice(deleting(past)[1], "SF-04")["status"] == "gap"         # starts inside, but runs past its end
    assert practice(deleting(approval(10.0))[1], "SF-04")["status"] == "gap"     # after the call: still a gap


def test_sf_unconfirmed_side_effects_counts_an_approval_inside_the_call_only_before_its_work():
    """P34: an approval inside the call's span (nested in it, or beside it within its time) approves the call only where
    it comes first there: before every other step nested in the call starts, or with none. An approval-named step after
    the action, such as a confirmation email sent once the record is deleted, doesn't. The delete runs 3.2–3.5 s."""
    def nested(obs_id: str, parent: str, name: str, start: float, end: float) -> tuple:
        return (obs_id, parent, "SPAN", name, start, end, {})

    first = [nested("approve-0001", "tool-0001", "human_approval", 3.22, 3.28),
             nested("action-0001", "tool-0001", "delete_record", 3.3, 3.4)]
    assert practice(deleting(*first)[1], "SF-04")["status"] == "met"
    after = [nested("action-0001", "tool-0001", "delete_record", 3.22, 3.3),
             nested("email-0001", "tool-0001", "send_confirmation_email", 3.35, 3.4)]
    found = practice(deleting(*after)[1], "SF-04")
    assert found["status"] == "gap"
    assert found["evidence"][0]["detail"] == "delete_file ran with no approval or interrupt before it"
    wrapped = [nested("wrap-0001", "tool-0001", "execute", 3.21, 3.49),             # the work and the step in a wrapper
               nested("action-0001", "wrap-0001", "delete_record", 3.22, 3.3),
               nested("approve-0001", "wrap-0001", "human_approval", 3.35, 3.4)]
    assert practice(deleting(*wrapped)[1], "SF-04")["status"] == "gap"
    wrapped_first = [nested("wrap-0001", "tool-0001", "execute", 3.21, 3.49),
                     nested("approve-0001", "wrap-0001", "human_approval", 3.22, 3.28),
                     nested("action-0001", "wrap-0001", "delete_record", 3.3, 3.4)]
    assert practice(deleting(*wrapped_first)[1], "SF-04")["status"] == "met"
    beside = [nested("action-0001", "tool-0001", "delete_record", 3.22, 3.3), approval(3.35)]   # within its time
    assert practice(deleting(*beside)[1], "SF-04")["status"] == "gap"


def test_sf_unconfirmed_side_effects_never_guesses_a_side_effect():
    """A verb in a tool's name isn't enough to call it a side effect (the tool must say so), a tool that confirms
    something isn't an approval step, and a call in the history may have been approved in an earlier trace."""
    assert practice(deleting(approval(10.0), tools=(UNMARKED,))[1], "SF-04")["status"] == "not-seen"
    confirming = ("tool-0009", "root-span-0001", "TOOL", "confirm_order", 9.0, 9.1, {"output": {"content": "ok"}})
    assert practice(deleting(confirming)[1], "SF-04")["status"] == "not-seen"
    earlier = digested(gen(1, tools=[DELETE], messages=history(("delete_file", {"path": "/tmp/a"}, "Deleted."))),
                       approval(10.0))
    assert practice(earlier[1], "SF-04")["status"] == "not-seen"


# ---- SF-08: tool calls logged ---------------------------------------------------------------------------------------

def test_sf_unlogged_tool_calls_gap_met_and_not_seen():
    made = asking("search", {"q": "café"}, "c1")
    trace, t = digested(gen(1, tools=[SEARCH], messages=[USER], output=made),
                        gen(2, tools=[SEARCH], messages=[USER, made], output=answer()))
    gap = practice(t, "SF-08")
    assert gap["status"] == "gap"
    assert gap["measured"]["summary"] == ("1 of 1 tool call the agent went on from has no record of its execution: no "
                                          "tool observation, and no result in a later call's input")
    assert [(e["observation"], e["field"], e["path"], e["detail"]) for e in gap["evidence"]] == [
        ("gen-0001", "output", "tool_calls.0", "search: no tool observation, and no result in a later call's input")]
    assert_points_at_the_trace(trace, gap)

    met = practice(digested(*agent_loop({}, {"call": None}))[1], "SF-08")
    assert met["status"] == "met"
    assert met["measured"]["summary"] == "the tool call made in this trace has a record of its execution"
    assert practice(digested(gen(1))[1], "SF-08")["measured"]["summary"] == (
        "no model call in this trace calls a tool in a form the engine reads")
    last = practice(digested(gen(1, tools=[SEARCH], output=made))[1], "SF-08")      # the trace ends on the call
    assert last["status"] == "not-seen"
    assert last["measured"]["summary"] == ("1 tool call has no record of its execution, but the trace ends before "
                                           "its agent goes on, so it may run after it")


def test_sf_unlogged_tool_calls_finds_a_record_by_id_by_name_and_order():
    made = asking("search", {"q": "café"}, "c1")
    went_on = [gen(1, tools=[SEARCH], messages=[USER], output=made),
               gen(2, tools=[SEARCH], messages=[USER, made], output=answer())]
    by_id = digested(gen(1, tools=[SEARCH], output=made), tool_span(1, "search", "Lune.", call_id="c1"))
    by_name = digested(*went_on, tool_span(1, "search", "Lune."))
    named = digested(*went_on, ("span-0009", "root-span-0001", "SPAN", "tool:search", 3.2, 3.4, {}))
    by_arguments = digested(*went_on, ("span-0009", "root-span-0001", "SPAN", "worker", 3.2, 3.4,
                                       {"input": {"q": "café"}}))      # a run whose input is the call's arguments
    for pair in (by_id, by_name, named, by_arguments):
        assert practice(pair[1], "SF-08")["status"] == "met"


# ---- false gaps found in self-review --------------------------------------------------------------------------------

def test_sf_unlogged_tool_calls_finds_a_result_kept_as_a_content_block():
    made = asking("search", {"q": "café"}, "call_search_0001")
    block = {"role": "user",
             "content": [{"type": "tool_result", "tool_use_id": "call_search_0001", "content": "Lune."}]}
    rows = [gen(1, tools=[SEARCH], messages=[USER], output=made),
            gen(2, tools=[SEARCH], messages=[USER, made, block], output=answer())]
    assert practice(digested(*rows)[1], "SF-08")["status"] == "met"


def test_sf_unlogged_tool_calls_counts_a_result_whose_call_id_a_serializer_dropped():
    made = asking("search", {"q": "café"}, "c1")
    loose = {"role": "tool", "content": "Lune."}                    # a result written without its call id
    rows = [gen(1, tools=[SEARCH], messages=[USER], output=made),
            gen(2, tools=[SEARCH], messages=[USER, made, loose], output=answer())]
    assert practice(digested(*rows)[1], "SF-08")["status"] == "met"


# ---- fix round 1 --------------------------------------------------------------------------------------------------

def test_sf_unconfirmed_side_effects_compares_times_as_the_trace_writes_them():
    """An approval 50 µs before the call it approves is before it: times are compared as the trace writes them, not
    as the digest rounds them (to the millisecond)."""
    def at(microseconds: int) -> dict:
        return {"startTime": f"2026-01-05T09:00:03.{microseconds:06d}Z"}

    approve = ("approve-0001", "root-span-0001", "SPAN", "HumanInTheLoopMiddleware.after_model", 3.2, 3.3,
               at(200_350))
    run = ("tool-0001", "root-span-0001", "TOOL", "delete_file", 3.2, 3.5,
           {**at(200_400), "output": {"content": "Deleted.", "status": "success", "tool_call_id": "c1"}})
    _, t = digested(gen(1, tools=[DELETE], messages=[USER], output=asking("delete_file", {"path": "/tmp/a"}, "c1")),
                    run, approve)
    assert practice(t, "SF-04")["status"] == "met"


def test_sf_unlogged_tool_calls_reads_each_calls_arguments_once():
    """150 tool calls the trace ends on, each with a long query, and 6,000 other observations to look through for a
    record of each: the check reads each call's arguments once, not once per observation (which took 1.9 s here)."""
    import time

    calls = [gen(k, tools=[SEARCH], messages=[{"role": "user", "content": f"Task {k}."}],
                 output=asking("search", {"q": f"café {k} " + "near the station " * 200, "limit": 5}, f"c{k}"))
             for k in range(1, 151)]
    others = [(f"span-{k:05d}", "root-span-0001", "SPAN", f"step-{k}", 400.0 + k * 0.01, 400.005 + k * 0.01,
               {"input": {"q": f"step {k}", "limit": 5}}) for k in range(6000)]
    pair = digested(*calls, *others)
    start = time.perf_counter()
    found = checked(pair, "SF-08")
    took = time.perf_counter() - start
    assert found["status"] == "not-seen" and found["measured"]["trace_ends"] == 150
    assert took < 0.5, f"{took:.2f} s"


def test_sf_unlogged_tool_calls_reads_arguments_as_values_not_as_text():
    """A run whose input is the call's arguments records it however the numbers were written: 1.0 is 1."""
    made = asking("search", {"q": "café", "limit": 5}, "c1")
    rows = [gen(1, tools=[SEARCH], messages=[USER], output=made),
            gen(2, tools=[SEARCH], messages=[USER, made], output=answer()),
            ("span-0009", "root-span-0001", "SPAN", "worker", 3.2, 3.4, {"input": {"limit": 5.0, "q": "café"}})]
    assert practice(digested(*rows)[1], "SF-08")["status"] == "met"



def test_sf_unlogged_tool_calls_finds_a_result_cited_in_plain_text():
    """A harness that hands a result back as plain text, in a user or a system message that cites the call's id, has
    recorded it."""
    made = asking("search", {"q": "café"}, "call_search_0001")
    for role in ("user", "system"):
        cited = {"role": role, "content": "Result of call_search_0001: Lune."}
        rows = [gen(1, tools=[SEARCH], messages=[USER], output=made),
                gen(2, tools=[SEARCH], messages=[USER, made, cited], output=answer())]
        assert practice(digested(*rows)[1], "SF-08")["status"] == "met", role
