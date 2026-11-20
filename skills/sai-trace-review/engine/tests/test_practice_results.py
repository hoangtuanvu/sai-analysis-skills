"""The best-practice checks of a trace's tool results (TR; practice_checks/results.py). Each check is held to a
gap, a met and a not-seen case, and to the cases where it can't be sure (a size too close to its line, a result the
model may not have seen, a tool whose traceback is its output), which are never a gap. Synthetic traces only."""

import json

import pytest

from tests.practice_traces import (PROSE, SEARCH, THREE, assert_points_at_the_trace, checked, digested, gen, history,
                                   practice, tool_span)
from tests.traces import tool


UUIDS = ["3f2a9c1e-8b7d-4e6f-a1b2-c3d4e5f60718", "0b9e7d6c-5a4f-4321-8fed-cba987654321",
         "a1b2c3d4-e5f6-4789-90ab-cdef01234567"]


TRACEBACK = ('Error: the fetch failed.\nTraceback (most recent call last):\n  File "fetch.py", line 3, in get\n'
             "ValueError: bad url")


def test_tr_result_size_gap_met_and_not_seen():
    big = PROSE * 2500                  # 142,500 characters: at least 27,000 tokens
    trace, t = digested(gen(1, tools=[SEARCH], messages=history(("search", {"q": "a"}, big))))
    gap = practice(t, "TR-01")
    assert gap["status"] == "gap"
    assert gap["measured"]["summary"] == ("1 tool result is over 25,000 tokens (the largest: 142,500 characters, at "
                                          "least 27,222 tokens)")
    assert [(e["observation"], e["field"], e["path"], e["detail"]) for e in gap["evidence"]] == [
        ("gen-0001", "input", "messages.2.content", "turn 1: search: 142,500 characters, at least 27,222 tokens")]
    assert_points_at_the_trace(trace, gap)

    span = practice(digested(tool_span(1, "read_doc", big))[1], "TR-01")      # a TOOL span no history shows
    assert span["status"] == "not-seen"                                         # the model got: never a gap

    medium = practice(digested(gen(1, tools=[SEARCH], messages=history(("search", {}, PROSE * 600))))[1], "TR-01")
    assert medium["status"] == "met"
    assert medium["measured"]["summary"] == ("the largest tool result is 34,200 characters, about 10,688 tokens by "
                                             "estimate: under 25,000")
    small = practice(digested(gen(1, tools=[SEARCH], messages=history(("search", {}, "three cafés"))))[1], "TR-01")
    assert small["status"] == "met"
    assert small["measured"]["summary"] == ("the largest tool result is 11 characters, about 4 tokens by estimate: "
                                            "none reaches 20,000 characters")
    assert practice(digested(gen(1, tools=[SEARCH]))[1], "TR-01")["status"] == "not-seen"    # no tool results


def test_tr_result_size_too_close_to_tell_is_not_a_gap():
    close = practice(digested(gen(1, tools=[SEARCH], messages=history(("search", {}, PROSE * 1800))))[1], "TR-01")
    assert close["status"] == "not-seen"             # about 32,000 tokens by estimate, at least 19,600
    assert close["measured"]["summary"] == (
        "1 tool result may be over 25,000 tokens (the largest: 102,600 characters, about 32,062 tokens by estimate): "
        "too close to tell from its characters")
    spaced = " " * 150_000 + "x"                     # whitespace a tokenizer packs: 150,001 characters, few tokens
    assert practice(digested(gen(1, tools=[SEARCH], messages=history(("search", {}, spaced))))[1],
                    "TR-01")["status"] != "gap"


def test_tr_result_size_without_its_results_read_again_is_not_a_gap():
    """The large-tool-result flag counted a result the check can't read again: nothing is claimed, nothing raises."""
    trace, t = digested(gen(1, tools=[SEARCH], messages=history(("search", {}, PROSE * 2500))),
                        tool_span(2, "fetch", "A short page."))
    assert practice(t, "TR-01")["status"] == "gap"
    unpaired = {**t, "conversation": {**t["conversation"], "source_call": "gen-missing"}}
    assert checked((trace, unpaired), "TR-01")["status"] == "not-seen"


GAP_TR02 = ("1 of 1 cut tool result names no way to the rest: nothing beside its cut marker hints at one, and nothing "
            "anywhere names one explicitly (a paging or position parameter, a token or cursor, a call to make again)")
MET_TR02 = "the cut tool result names an explicit way to the rest beside its cut marker"
WEAK_TR02 = ("1 cut tool result hints at a way on beside its cut marker but names no explicit one, so the engine can't "
             "tell whether the rest can be reached")


def tr02(text: str) -> dict:
    """TR-02's result on one search result: `text`, as the model got it."""
    return practice(digested(gen(1, tools=[SEARCH], messages=history(("search", {}, text))))[1], "TR-02")


def test_tr_truncation_hint_gap_met_and_not_seen():
    cut = "alpha beta gamma\n\n[... truncated: 1234 more characters]"
    trace, t = digested(gen(1, tools=[SEARCH], messages=history(("search", {"q": "a"}, cut))))
    gap = practice(t, "TR-02")
    assert gap["status"] == "gap"
    assert gap["measured"] == {"summary": GAP_TR02, "cut": 1, "explicit": 0, "weak": 0, "far": 0, "unguided": 1}
    assert [(e["path"], e["detail"]) for e in gap["evidence"]] == [
        ("messages.2.content", "turn 1: search: cut 1,234 characters, and names no way to the rest")]
    assert_points_at_the_trace(trace, gap)

    for guided in (cut + " Ask again with offset=40 for the rest.", cut + " Call again with skip=40.",
                   cut + " Pass start=40 for more."):
        met = tr02(guided)
        assert met["status"] == "met", guided
    assert met["measured"]["summary"] == MET_TR02
    for hinted in (cut + " Full output at /tmp/out/search-1.txt", "Page 1 of 3.\n" + cut,
                   cut + " Use tail on the log for the end."):
        found = tr02(hinted)
        assert found["status"] == "not-seen", hinted
    assert found["measured"]["summary"] == WEAK_TR02
    whole = tr02("alpha")
    assert whole["status"] == "not-seen" and whole["measured"]["summary"] == "no tool result was cut in this trace"


def test_tr_bare_identifiers_gap_met_and_not_seen():
    bare = json.dumps({"hits": [{"id": u, "score": 0.9} for u in UUIDS]})
    trace, t = digested(gen(1, tools=[SEARCH], messages=history(("search", {"q": "a"}, bare))))
    gap = practice(t, "TR-03")
    assert gap["status"] == "gap"
    assert gap["measured"] == {"summary": "1 of 1 JSON tool result holds 3 or more objects with a UUID-like value and "
                                          "no name, title or label (up to 3)", "json_results": 1, "bare": 1,
                               "most_bare_objects": 3}
    assert [(e["path"], e["detail"]) for e in gap["evidence"]] == [
        ("messages.2.content", "turn 1: search: 3 objects with a UUID-like value and no name, title or label")]
    assert_points_at_the_trace(trace, gap)

    named = json.dumps([{"id": u, "title": "Café Lune"} for u in UUIDS])
    described = json.dumps([{"doc_id": u, "display_name": "Lune"} for u in UUIDS])
    filed = json.dumps([{"doc_id": u, "nickname": "Lune"} for u in UUIDS])          # any key holding a name counts
    linked = json.dumps([{"id": u, "url": f"https://example.com/{k}"} for k, u in enumerate(UUIDS)])
    two = json.dumps([{"id": u} for u in UUIDS[:2]])
    for text in (named, described, filed, linked, two):
        met = practice(digested(gen(1, tools=[SEARCH], messages=history(("search", {}, text))))[1], "TR-03")
        assert met["status"] == "met", text
    assert practice(digested(gen(1, tools=[SEARCH], messages=history(("search", {}, "Three cafés."))))[1],
                    "TR-03")["status"] == "not-seen"
    pair = digested(gen(1, tools=[SEARCH], messages=history(("search", {}, two))))
    assert checked(pair, "TR-03", objects=2)["status"] == "gap"        # the threshold is the rule's


def test_tr_verbosity_control_gap_met_and_not_seen():
    doc = tool("read_doc", {"doc_id": {"type": "string", "description": "Which document."}}, ("doc_id",),
               description=THREE)
    large = PROSE * 500                # 28,500 characters: at least 5,400 tokens
    reads = [("read_doc", {"doc_id": f"d{k}"}, large) for k in range(3)]
    trace, t = digested(gen(1, tools=[doc], messages=history(*reads)))
    gap = practice(t, "TR-04")
    assert gap["status"] == "gap"
    assert gap["measured"] == {"summary": "1 of 1 tool with results returns a median over 5,000 tokens and has no "
                                          "parameter for format, fields or limits", "tools": 1, "over": 1}
    assert [(e["observation"], e["path"], e["detail"]) for e in gap["evidence"]] == [
        ("gen-0001", "tools[0]", "read_doc: median 28,500 characters (at least 5,444 tokens) over 3 results")]
    assert_points_at_the_trace(trace, gap)

    limited = tool("read_doc", {"doc_id": {"type": "string", "description": "Which."},
                                "max_chars": {"type": "integer", "description": "How much."}}, description=THREE)
    met = practice(digested(gen(1, tools=[limited], messages=history(*reads)))[1], "TR-04")
    assert met["status"] == "met"
    assert met["measured"]["summary"] == ("of 1 tool with results, none returns a median over 5,000 tokens without a "
                                          "parameter for format, fields or limits")
    small = [("read_doc", {"doc_id": "d"}, "A short page.")]
    assert practice(digested(gen(1, tools=[doc], messages=history(*small)))[1], "TR-04")["status"] == "met"
    assert practice(digested(gen(1, tools=[doc]))[1], "TR-04")["status"] == "not-seen"            # no results
    unknown = practice(digested(gen(1, tools=[SEARCH], messages=history(*reads)))[1], "TR-04")    # read_doc's schema
    assert unknown["status"] == "not-seen"                                                       # isn't offered
    close = [("read_doc", {"doc_id": "d"}, PROSE * 350)]   # about 6,200 tokens by estimate, at least 3,800
    assert practice(digested(gen(1, tools=[doc], messages=history(*close)))[1], "TR-04")["status"] == "not-seen"


def test_tr_verbosity_control_counts_a_query_language_as_control():
    """A tool that takes a query in a query language (SQL and the like) can ask for fewer fields and rows itself."""
    large = PROSE * 500
    sql = tool("run_sql", {"query": {"type": "string", "description": "A SELECT statement."}}, description=THREE)
    reads = [("run_sql", {"query": f"select * from t{k}"}, large) for k in range(3)]
    assert practice(digested(gen(1, tools=[sql], messages=history(*reads)))[1], "TR-04")["status"] == "met"
    search = tool("search_docs", {"query": {"type": "string", "description": "What to find."}}, description=THREE)
    finds = [("search_docs", {"query": f"q{k}"}, large) for k in range(3)]
    assert practice(digested(gen(1, tools=[search], messages=history(*finds)))[1], "TR-04")["status"] == "gap"


def test_tr_actionable_errors_gap_met_and_not_seen():
    trace, t = digested(gen(1, tools=[SEARCH], messages=history(("fetch", {"url": "x"}, TRACEBACK),
                                                                ("lookup", {"q": "x"}, "Error: 500"))))
    gap = practice(t, "TR-06")
    assert gap["status"] == "gap"
    assert gap["measured"] == {"summary": "2 of 2 tool errors aren't actionable: 1 holds a stack trace, 1 is only an "
                                          "error code or status", "errors": 2, "stack_traces": 1, "bare_codes": 1}
    assert [(e["path"], e["detail"]) for e in gap["evidence"]] == [
        ("messages.2.content", "turn 1: fetch: holds a stack trace"),
        ("messages.4.content", "turn 1: lookup: the whole result is an error code or status (10 characters)")]
    assert_points_at_the_trace(trace, gap)

    frames = ("Error: lookup failed\n    at com.example.Lookup.run(Lookup.java:42)\n"
              "    at com.example.Main.main(Main.java:7)")
    assert practice(digested(gen(1, tools=[SEARCH], messages=history(("lookup", {}, frames))))[1],
                    "TR-06")["status"] == "gap"
    one_frame = "Error: no city named Atlantis.\n  at Lookup.run(Lookup.java:42)\nCall list_cities for the names."
    assert practice(digested(gen(1, tools=[SEARCH], messages=history(("lookup", {}, one_frame))))[1],
                    "TR-06")["status"] == "met"                     # one frame-like line isn't a stack trace
    helpful = "Error: no city named Atlantis; call list_cities for the names it knows."
    met = practice(digested(gen(1, tools=[SEARCH], messages=history(("lookup", {}, helpful))))[1], "TR-06")
    assert met["status"] == "met"
    assert met["measured"]["summary"] == "the tool error carries a message and no stack trace"
    fine = practice(digested(gen(1, tools=[SEARCH], messages=history(("lookup", {}, "Found it."))))[1], "TR-06")
    assert fine["status"] == "not-seen" and fine["measured"]["summary"] == "no tool returned an error in this trace"


def test_tr_actionable_errors_leaves_out_tools_whose_traceback_is_their_output():
    for name in ("execute", "run_python", "mcp__sentry__get_issue", "search_logs"):
        result = practice(digested(gen(1, tools=[SEARCH], messages=history((name, {}, TRACEBACK))))[1], "TR-06")
        assert result["status"] == "not-seen", name
    span = practice(digested(tool_span(1, "fetch", "Error: 503", error=True))[1], "TR-06")
    assert span["status"] == "not-seen"            # a TOOL span no history shows the model got: never a gap


def test_tr_actionable_errors_claims_a_stack_trace_only_from_a_tool_that_failed():
    """A traceback in a result is the tool's failure only where the result says it failed (an error label, an HTTP
    status, isError) or its span does; a document that starts with "Error" and quotes a traceback is data."""
    quoted = "Error handling in Python.\n" + TRACEBACK.split("\n", 1)[1]
    bare_traceback = TRACEBACK.split("\n", 1)[1]                       # starts with the traceback, no label
    for name, text in (("search", quoted), ("fetch", bare_traceback)):
        found = practice(digested(gen(1, tools=[SEARCH], messages=history((name, {}, text))))[1], "TR-06")
        assert found["status"] != "gap", text
    failed = digested(gen(1, tools=[SEARCH], messages=history(("fetch", {}, bare_traceback))),
                      tool_span(2, "fetch", bare_traceback, error=True, call_id="c1"))
    assert practice(failed[1], "TR-06")["status"] == "gap"               # its span says it failed
    status = "Error editing the page: status_code: 500\n" + TRACEBACK.split("\n", 1)[1]
    assert practice(digested(gen(1, tools=[SEARCH], messages=history(("edit_page", {}, status))))[1],
                    "TR-06")["status"] == "gap"


# ---- the words harnesses use (finding 2 and 3) --------------------------------------------------------------------

CUT = "alpha beta gamma\n\n[... truncated: 1234 more characters] "


@pytest.mark.parametrize("hint", [
    "Ask again with offset=40.", "Pass --offset 40.", "Next page: page=2.", "Use the cursor to continue.",
    "Pass next_page_token=abc for more.", "nextPageToken: abc", "Pass start_line=200 for more.", "Pass start=40.",
    "Raise `limit` for more.", "Pass limit=100.", "Call again with lines=100-200.", "Use a line range to read on.",
    "Call get_next_chunk() for the rest.", "Call it again to go on.", "Re-run with after=<last id>.",
    "Set from=50 for the next batch.", "Pass before=<first id> for older ones."])
def test_tr_truncation_hint_meets_an_explicit_way_on(hint):
    """P34: met only for an explicit way on beside the cut marker: a paging or position parameter set to a value (or
    an offset with its number), a token or cursor, a call to make again, a range, or a tool named for the next part."""
    found = tr02(CUT + hint)
    assert found["status"] == "met", hint
    assert found["measured"]["summary"] == MET_TR02


@pytest.mark.parametrize("hint", [
    # The reviewer's repros: each names a way on less explicitly, so neither met nor a gap.
    "Request page 2 for more.", "More results available (page 2).", "Set page to 2",
    "Specify a start line, e.g. start: 200.", "Output file: /tmp/out.txt", "Log at /var/tmp/abc.log",
    "Download the full file at https://files.example.com/out.txt", "Run the command with `| tail -n 50`",
    "Pass a larger limit", "Ask for the remaining sections.",
    # The loose phrasings, and ordinary words that only might mean a way on.
    "Use pagination to see more.", "Pass paginate=true.", "Use paging.", "Use the since parameter.",
    "Use the `head` argument.", "Narrow the query to see the rest.", "Refine your query for fewer results.",
    "Ask until=2026-01-01.", "Read the next chunk.", "12 rows remaining."])
def test_tr_truncation_hint_is_not_sure_of_a_way_on_it_doesnt_name_explicitly(hint):
    """P34: a weak hint beside the cut marker (the loose phrasings, and anything less explicit than a parameter, a token
    or a call) is not seen: the run judges it, as TR-02 is a both rule. It is never a gap."""
    found = tr02(CUT + hint)
    assert found["status"] == "not-seen", hint
    assert found["measured"]["summary"] == WEAK_TR02


@pytest.mark.parametrize("words", ["the oil refinery operations", "filtered by region", "Read more about the policy",
                                   "Get the full picture", "see /usr/local/bin"])
def test_tr_truncation_hint_takes_no_ordinary_words_for_an_explicit_way_on(words):
    """P34: words a result may hold for its own sake, right before the cut marker, never make a met."""
    found = tr02(f"Notes on {words} for the team.\n\n[... truncated: 1234 more characters]")
    assert found["status"] != "met", words


# ---- M4: a met says only what was measured ---------------------------------------------------------------------------

LONG = PROSE * 300                     # 17,100 characters of text that offers nothing


def test_tr_truncation_hint_reads_a_way_on_only_beside_the_cut_marker():
    """M4: a way to the rest is read beside the cut marker. A stray "from", "start" or "lines" over 200 characters up
    in a long result isn't one, so a result that offers nothing else is a gap."""
    stray = ("Results from the store, lines 1-40, starting after the index. " + LONG
             + "\n\n[... truncated: 4000 more characters]")
    found = tr02(stray)
    assert found["status"] == "gap"
    assert found["measured"]["summary"] == GAP_TR02
    met = tr02(LONG + "\n\n[... truncated: 4000 more characters] Call again with offset=17100.")
    assert met["status"] == "met"
    assert met["measured"]["summary"] == MET_TR02


def test_tr_truncation_hint_is_not_sure_of_a_way_on_far_from_the_marker():
    """An explicit way on only far from where the result was cut (at its top, say) may mean its own pages, not the rest
    the harness cut: neither met nor a gap."""
    top = "Showing 1-50; pass offset=50 for the next page.\n" + LONG + "\n\n[... truncated: 4000 more characters]"
    found = tr02(top)
    assert found["status"] == "not-seen"
    assert found["measured"] == {
        "summary": "1 cut tool result names an explicit way on only far from its cut marker, so the engine can't tell "
                   "whether the rest can be reached", "cut": 1, "explicit": 0, "weak": 0, "far": 1, "unguided": 0}


@pytest.mark.parametrize("params", [
    ("path", "start_line", "end_line"), ("path", "from", "to"), ("service", "since", "until"),
    ("table", "skip", "take"), ("feed", "before", "after"), ("path", "head"), ("path", "tail"), ("table", "rows"),
    ("doc_id", "window"), ("doc_id", "chunk")])
def test_tr_verbosity_control_knows_range_and_window_controls(params):
    reader = tool("read_any", {name: {"type": "string", "description": "A value."} for name in params},
                  description=THREE)
    reads = [("read_any", {}, PROSE * 500) for _ in range(3)]          # 28,500 characters each
    assert practice(digested(gen(1, tools=[reader], messages=history(*reads)))[1], "TR-04")["status"] == "met"


@pytest.mark.parametrize("free_form", ["options", "params"])
def test_tr_verbosity_control_is_not_sure_of_a_tool_with_free_form_options(free_form):
    searcher = tool("search_docs", {"query": {"type": "string", "description": "What to find."},
                                    free_form: {"type": "object", "description": "More settings."}}, description=THREE)
    reads = [("search_docs", {"query": "a"}, PROSE * 500) for _ in range(3)]
    found = practice(digested(gen(1, tools=[searcher], messages=history(*reads)))[1], "TR-04")
    assert found["status"] == "not-seen"


# ---- a result the model may not have seen (finding 4) ---------------------------------------------------------------

DOC = tool("read_doc", {"doc_id": {"type": "string", "description": "Which document."}}, description=THREE)
POINTER = ("Tool result too large, saved in the filesystem at /large_tool_results/read_doc_1; read it back with "
           "read_file when you need it.")


def test_a_span_the_history_holds_as_a_pointer_is_not_what_the_model_saw():
    """The history shows the model got a pointer to a file; a TOOL span without a call id holds the whole result. The
    span isn't counted as what the model saw, as it isn't when the span has the call id."""
    for call_id in (None, "c1"):
        rows = [gen(1, tools=[DOC], messages=history(("read_doc", {"doc_id": "d"}, POINTER))),
                tool_span(2, "read_doc", PROSE * 2500, call_id=call_id)]
        _, t = digested(*rows)
        for rule_id in ("TR-01", "TR-04"):
            assert practice(t, rule_id)["status"] == "met", (call_id, rule_id)


def test_a_tool_error_in_the_history_and_its_span_is_counted_once():
    rows = [gen(1, tools=[SEARCH], messages=history(("lookup", {}, "Error: 500"))),
            tool_span(2, "lookup", "Error: 500", error=True)]
    found = practice(digested(*rows)[1], "TR-06")
    assert found["status"] == "gap" and found["measured"]["errors"] == 1
    assert found["measured"]["summary"] == "1 of 1 tool error isn't actionable: 1 is only an error code or status"


def test_spans_pair_with_the_history_by_tool_and_the_rest_count_only_toward_not_seen():
    """Two TOOL spans of search without call ids, and one search result in the history: one span pairs with it, the
    other may be what the model saw or may not; a span with a call id in the history is that result."""
    rows = [gen(1, tools=[SEARCH], messages=history(("search", {"q": "a"}, "Three cafés."), ("fetch", {}, "A page."))),
            tool_span(2, "search", "Three cafés."), tool_span(3, "search", PROSE * 2500),
            tool_span(4, "fetch", "A page.", call_id="c2")]
    _, t = digested(*rows)
    size = practice(t, "TR-01")
    assert size["status"] == "not-seen" and "the trace doesn't show the model got" in size["measured"]["summary"]
    assert practice(t, "TR-04")["status"] != "gap"
    loose = [gen(1, tools=[SEARCH], messages=history(("search", {"q": "a"}, "Three cafés."))),
             tool_span(2, "lookup", "Error: 500", error=True)]                 # no lookup in the history to pair with
    assert practice(digested(*loose)[1], "TR-06")["status"] == "not-seen"


def test_a_span_paired_only_by_order_doesnt_say_a_result_failed():
    """A TOOL span without a call id that pairs with a history result only by order may be another call: its error
    status doesn't make a quoted traceback in that result a failure."""
    quoted = TRACEBACK.split("\n", 1)[1]                  # starts with the traceback, no error label
    rows = [gen(1, tools=[SEARCH], messages=history(("fetch", {}, quoted))),
            tool_span(2, "fetch", "Error: timed out", error=True)]
    assert practice(digested(*rows)[1], "TR-06")["status"] == "not-seen"
    same = [gen(1, tools=[SEARCH], messages=history(("fetch", {}, quoted))), tool_span(2, "fetch", quoted, error=True)]
    assert practice(digested(*same)[1], "TR-06")["status"] == "gap"      # equal text: the same call, and it failed


# ---- P19: a clock time isn't a stack frame --------------------------------------------------------------------------

def test_tr_actionable_errors_reads_a_javascript_frame_by_its_file_not_a_clock_time():
    clock = "Error: the job failed\nat 10:30:45\nat 10:31:02"
    assert practice(digested(gen(1, tools=[SEARCH], messages=history(("schedule_job", {}, clock))))[1],
                    "TR-06")["status"] == "met"
    js = ("Error: lookup failed\n    at lookup (/app/src/lookup.js:10:5)\n    at Object.<anonymous> "
          "(/app/src/main.js:3:1)")
    bare_paths = "Error: lookup failed\n    at /app/src/lookup.js:10:5\n    at /app/src/main.js:3:1"
    for text in (js, bare_paths):
        assert practice(digested(gen(1, tools=[SEARCH], messages=history(("lookup", {}, text))))[1],
                        "TR-06")["status"] == "gap", text


@pytest.mark.parametrize("shape", ["offset", "offset:", "next page", "next page:", "page", "call", "read", "saved"])
def test_tr_truncation_hint_reads_crafted_text_in_linear_time(shape):
    """P34: TR-02's patterns read a crafted result (a word, then 200,000 spaces) in well under a second each: two runs
    of spaces around an optional separator would take minutes."""
    import time

    from sai_trace.practice_checks.results import EXPLICIT, HINTED

    text = shape + " " * 200_000 + "x"
    started = time.perf_counter()
    EXPLICIT.search(text)
    HINTED.search(text)
    assert time.perf_counter() - started < 1.0
