"""The checks of a trace's tool results (TR): how large they are, whether a cut one says how to reach the rest, how
they name what they return, whether the agent can ask for less, and how they report failure. They read the results the
model got (`_tool_results`: the history the digest read, and the TOOL spans that pair with it), and start from the flags
that already measure what a rule needs. A TOOL span that pairs with no result in the history may not be what the model
got: where it would break a rule, the rule is not seen, never a gap. See the package's docstring for what every check
holds to."""
from __future__ import annotations

import json
import re
import statistics

from ..conversation import MARKER_WINDOW, TRUNCATED
from ..flags import LARGE_TOOL_RESULT_CHARS, plural
from ..load import Trace
from ..practices import Rule
from ..tokens import estimate
from . import (UNREADABLE, _all, _at_result, _at_tools, _flagged, _name, _not_seen, _offered, _result, _tool_results,
               _verb, _words, check, least_tokens)

UNSEEN = "the trace doesn't show the model got"          # of a TOOL span that pairs with no result in the history
# TR-02: a way to the rest of a cut result, in two tiers (P34), read beside the cut marker (WAY_ON_REACH characters
# before it, to the end of the result).
# - EXPLICIT names one: a paging or position parameter set to a value (offset=40, page=2, start=40, start_line=200,
#   from=, skip=, after=, before=, lines=, range=, limit=, cursor=) or an offset with its number, a token or a cursor
#   (next_page_token, nextPageToken, endCursor), a limit, offset or cursor named as code, a call to make again, a range
#   of lines, bytes, rows or pages, or a tool named for the next part (get_next_chunk, fetch_next_page). Beside the
#   marker it is met; only farther up (the tool's own pages, say), not seen.
# - HINTED only hints at one: the loose words (page, paging, offset, cursor, limit, range, start, from, after, lines,
#   head, tail, a filter, a narrower query, what remains…), the next page or chunk with no value, more or the rest to
#   read, a file path or a link. Beside the marker it is not seen, and the run judges it (TR-02 is a both rule);
#   elsewhere it says nothing. Ordinary words such as these can't make a met.
POSITION = (r"(?:offset|skip|from|start|start_?line|end_?line|lines?|line_?range|range|page|page_?(?:num(?:ber)?|index)"
            r"|cursor|after|before|limit|page_?token|next_?(?:page_?)?token)")
EXPLICIT = re.compile(
    rf"\b{POSITION}\s*=\s*[^\s=]|\boffset(?:\s*:)?\s*\d"
    r"|\bcursor\b|_cursor\b|(?-i:[a-z]Cursor)\b"
    r"|\b(?:next[\s_-]?page|page|next|continuation|resume)[\s_-]?token\b|\bnext[\s_-]?page\b\s*(?:(?:[=:]|is|to)\s*)?\d"
    r"|\bstart_?line\b|\bend_?line\b|`(?:limit|offset|cursor|page|start_line|page_token)`"
    r"|\bcall\s+(?:it\s+|this\s+tool\s+|the\s+tool\s+)?again\b"
    r"|\b(?:lines?|bytes?|rows?|pages?)[\s_-]?ranges?\b|\brange\s+of\s+(?:lines|rows|bytes|pages)\b"
    r"|\b(?:get|fetch|read|load|list)_?next_?[a-z]\w*|\b[a-z]\w*_next_[a-z]\w*", re.IGNORECASE)
HINTED = re.compile(
    r"\b(?:pages?|paginat\w*|paging|offset|cursor|limit|range|continu\w*|scroll\w*|skip|start\w*|tail|grep|head|lines?"
    r"|chunks?|after|before|since|until|from|narrow\w*|refine\w*|filter\w*|remaining|remainder)\b"
    r"|\bnext[\s_-]?(?:page|batch|chunk|token|link|part|section|set|results?)\b|\bmore\s+(?:results|items|rows|records"
    r"|entries|lines|pages|data)\b"
    r"|\b(?:read|see|view|get|fetch|load|show|retrieve|request|download|ask\s+for)\s+(?:the\s+)?(?:more|rest|remaining"
    r"|remainder|next|following|full|whole|entire|complete)\b|\b(?:re-?run|run\s+again|ask\s+again|request\s+again)\b"
    r"|https?://|(?:^|[\s\"'(=:])(?:~?/|\.{1,2}/|[A-Za-z]:\\)[^\s\"')]+", re.IGNORECASE)
WAY_ON_REACH = 200          # how far before the cut marker a way on may start, to the result's end
WAY_ON_OVERLAP = 80         # a phrase across that line is read on both sides of it
EXPLICIT_KINDS = "a paging or position parameter, a token or cursor, a call to make again"
# TR-03: an identifier, and the keys that give an object a meaningful name or address beside it (any key holding
# one of these).
UUID_LIKE = re.compile(r"[0-9a-f]{8}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{12}", re.IGNORECASE)
MEANINGFUL_KEY = re.compile(r"name|title|label|slug|summary|description|subject|caption|heading|text|content|display"
                            r"|email|url|uri|path|file|question|message", re.IGNORECASE)
JSON_MAX = 1_000_000                                     # a longer result isn't parsed: its objects aren't counted
WALK_MAX = 50_000                                        # values visited in one result, at most
# TR-04: the words of a parameter's name (snake_case, camelCase or kebab-case) that control what a tool returns: its
# format and fields, a limit, a page or a cursor, and a range of lines, rows or time, or a window or chunk of them.
CONTROL_WORDS = frozenset({
    "format", "verbose", "verbosity", "detail", "details", "detailed", "concise", "brief", "summary", "summarize",
    "field", "fields", "column", "columns", "select", "include", "exclude", "limit", "max", "maximum", "top", "k", "n",
    "count", "size", "page", "per", "offset", "cursor", "length", "truncate", "range", "filter", "filters", "mode",
    "level", "depth", "lines", "num", "preview",
    "start", "end", "line", "from", "to", "since", "until", "before", "after", "skip", "take", "head", "tail", "rows",
    "window", "chunk",
    "sql", "cypher", "graphql", "jq", "jsonpath", "xpath", "expression", "statement", "kql", "promql"})
# TR-04: a tool named for a query language takes its fields and limits in the query itself.
QUERY_TOOL_WORDS = frozenset({"sql", "query", "cypher", "graphql", "kql", "promql", "db", "database", "bigquery",
                              "postgres", "postgresql", "mysql", "sqlite", "snowflake", "duckdb"})
# TR-04: a parameter that may carry any setting (a free-form options object): the tool may take a limit in it, so it
# is never judged to have none.
FREE_FORM_WORDS = frozenset({"options", "opts", "params", "parameters", "kwargs", "args", "arguments", "settings",
                             "config", "configuration", "extra", "extras"})
# TR-06: a tool that runs code or reads logs, issues or traces returns a traceback as its output, not as its failure.
CODE_OR_LOG_WORDS = frozenset({
    "python", "py", "code", "exec", "execute", "executor", "repl", "jupyter", "notebook", "shell", "bash", "sh", "zsh",
    "terminal", "command", "cmd", "console", "sandbox", "interpreter", "script", "run", "eval", "log", "logs",
    "logging", "trace", "traces", "tracing", "issue", "issues", "sentry", "error", "errors", "exception", "exceptions",
    "debug", "incident", "incidents", "crash", "crashes", "stack", "stacktrace", "event", "events"})
TRACEBACK = "Traceback (most recent call last)"
GO_DUMP = re.compile(r"^goroutine \d+ \[[a-z ]+\]:", re.MULTILINE)
PY_FRAME = re.compile(r'File "[^"\n]*", line \d+')                     # Python
JVM_FRAME = re.compile(r"at [A-Za-z_$][\w$]*(?:\.[\w$<>]+)+\(")          # Java, C#: at a.b.c(
RUBY_FRAME = re.compile(r"from \S+:\d+:in ")                             # Ruby
TRACE_SCAN = 200_000                                     # a stack trace is looked for in a result's first characters
# TR-06: a result whose every word is one of these or a code (500, E1234, ERR_TIMEOUT) says nothing to act on.
BARE_WORDS = frozenset({"error", "err", "errors", "status", "status_code", "statuscode", "code", "error_code",
                        "errorcode", "http", "exception", "failed", "failure", "fatal", "iserror", "is_error", "true",
                        "false", "null", "none"})
CODE = re.compile(r"\d+|[A-Z][A-Z0-9_]{2,}|[A-Za-z]{1,4}\d+")
TOKEN = re.compile(r"\w+")
BARE_MAX = 120                                           # a longer result has room for a message: never called bare


def _them(count: int) -> str:
    return _verb(count, "it", "them")


@check
def tr_result_size(trace: Trace, t: dict, rule: Rule) -> dict:
    """TR-01: a tool result of more than `tokens` tokens is a gap. It starts from the large-tool-result flag: without
    it, no result reaches LARGE_TOOL_RESULT_CHARS characters. A large one the model got is over only when its fewest
    tokens are (see least_tokens); one whose estimate is over but whose fewest tokens aren't is too close to tell, and
    a TOOL span the history doesn't pair with may not be what the model got: either makes the rule not seen."""
    limit = rule.threshold["tokens"]
    results = _tool_results(trace, t)
    if results is None:
        return _not_seen(UNREADABLE)
    if not results:
        return _not_seen("no tool results in this trace")
    top = max(results, key=lambda r: r["chars"])
    numbers = {"results": len(results), "over": 0, "largest_chars": top["chars"]}
    if not _flagged(t, "large-tool-result"):
        return _result("met", f"the largest tool result is {top['chars']:,} characters, about "
                              f"{estimate(top['text']):,} tokens by estimate: none reaches "
                              f"{LARGE_TOOL_RESULT_CHARS:,} characters", **numbers)
    sized = [(r, least_tokens(r["text"]), estimate(r["text"])) for r in results
             if r["chars"] >= LARGE_TOOL_RESULT_CHARS]
    over = [(r, least) for r, least, _ in sized if r["sure"] and least > limit]
    numbers["over"] = len(over)
    if over:
        big, big_least = max(over, key=lambda pair: pair[0]["chars"])
        return _result(
            "gap", f"{plural(len(over), 'tool result')} {_verb(len(over), 'is', 'are')} over {limit:,} tokens (the "
                   f"largest: {big['chars']:,} characters, at least {big_least:,} tokens)",
            [_at_result(r, f"{r['chars']:,} characters, at least {least:,} tokens") for r, least in over], **numbers)
    close = [(r, guess) for r, _, guess in sized if guess > limit]
    if close:
        big, big_guess = max(close, key=lambda pair: pair[0]["chars"])
        unseen = sum(not r["sure"] for r, _ in close)
        why = (f"{UNSEEN} {_them(len(close))}" if unseen == len(close) else
               f"too close to tell from {_verb(len(close), 'its', 'their')} characters" if not unseen else
               f"too close to tell from their characters, or {UNSEEN} them")
        return _not_seen(f"{plural(len(close), 'tool result')} may be over {limit:,} tokens (the largest: "
                         f"{big['chars']:,} characters, about {big_guess:,} tokens by estimate): {why}", **numbers)
    return _result("met", f"the largest tool result is {top['chars']:,} characters, about {estimate(top['text']):,} "
                          f"tokens by estimate: under {limit:,}", **numbers)


def _marker_at(text: str) -> int:
    """Where a cut result's marker starts, as the truncated-tool-output flag finds it (in its last MARKER_WINDOW
    characters, read as their own text); the result's end where it can't be found again."""
    tail = len(text) - min(len(text), MARKER_WINDOW)
    found = TRUNCATED.search(text[tail:])
    return tail + found.start() if found else len(text)


@check
def tr_truncation_hint(trace: Trace, t: dict, rule: Rule) -> dict:
    """TR-02: a tool result the truncated-tool-output flag finds cut that names no way to the rest is a gap. Beside the
    cut marker (from WAY_ON_REACH characters before it to the result's end), an EXPLICIT way on is met, and one only
    HINTED at is not seen: the run judges it. An explicit way on only farther up (its own pages, say) may not reach
    what the harness cut: not seen. A cut result is one the history shows, so the model got it."""
    if not _flagged(t, "truncated-tool-output"):
        return _not_seen("no tool result was cut in this trace")
    results = _tool_results(trace, t)
    if results is None:
        return _not_seen(UNREADABLE)
    cut = [r for r in results if r["cut"] is not None]
    if not cut:
        return _not_seen("the cut tool results couldn't be read again")
    found: dict[str, list[dict]] = {"explicit": [], "weak": [], "far": [], "unguided": []}
    for r in cut:
        text = r["text"]
        line = max(0, _marker_at(text) - WAY_ON_REACH)
        if EXPLICIT.search(text, line):
            found["explicit"].append(r)
        elif HINTED.search(text, line):
            found["weak"].append(r)
        elif line and EXPLICIT.search(text, 0, min(len(text), line + WAY_ON_OVERLAP)):
            found["far"].append(r)
        else:
            found["unguided"].append(r)
    numbers = {"cut": len(cut), **{tier: len(found[tier]) for tier in found}}
    blind, weak, far = found["unguided"], found["weak"], found["far"]
    if blind:
        return _result(
            "gap", f"{len(blind):,} of {plural(len(cut), 'cut tool result')} {_verb(len(blind), 'names', 'name')} "
                   f"no way to the rest: nothing beside {_verb(len(blind), 'its', 'their')} cut marker hints at one, "
                   f"and nothing anywhere names one explicitly ({EXPLICIT_KINDS})",
            [_at_result(r, ("cut " + (f"{r['cut']:,} characters" if r["cut"] else "short"))
                        + ", and names no way to the rest") for r in blind], **numbers)
    unsure = [part for count, part in (
        (len(weak), f"{plural(len(weak), 'cut tool result')} {_verb(len(weak), 'hints', 'hint')} at a way on beside "
                    f"{_verb(len(weak), 'its', 'their')} cut marker but {_verb(len(weak), 'names', 'name')} no "
                    "explicit one"),
        (len(far), f"{plural(len(far), 'cut tool result')} {_verb(len(far), 'names', 'name')} an explicit way on only "
                   f"far from {_verb(len(far), 'its', 'their')} cut marker")) if count]
    if unsure:
        return _not_seen("; ".join(unsure) + ", so the engine can't tell whether the rest can be reached", **numbers)
    return _result("met", f"{_all(len(cut), 'cut tool result')} {_verb(len(cut), 'names', 'name')} an explicit way to "
                          f"the rest beside {_verb(len(cut), 'its', 'their')} cut marker", **numbers)


def _json(text: str) -> object:
    """A result's text as JSON, when it is an object or a list of no more than JSON_MAX characters; else None."""
    text = text.strip()
    if not text or text[0] not in "[{" or len(text) > JSON_MAX:
        return None
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict | list) else None


def _bare_objects(value: object) -> int:
    """How many objects in a JSON value carry a UUID-like value and no key that names them (MEANINGFUL_KEY), visiting
    at most WALK_MAX values, without recursion."""
    count = visited = 0
    stack = [value]
    while stack and visited < WALK_MAX:
        item = stack.pop()
        visited += 1
        if isinstance(item, dict):
            if (any(isinstance(v, str) and UUID_LIKE.fullmatch(v) for v in item.values())
                    and not any(MEANINGFUL_KEY.search(str(key)) for key in item)):
                count += 1
            stack.extend(v for v in item.values() if isinstance(v, dict | list))
        elif isinstance(item, list):
            stack.extend(v for v in item if isinstance(v, dict | list))
    return count


@check
def tr_bare_identifiers(trace: Trace, t: dict, rule: Rule) -> dict:
    """TR-03: a JSON tool result holding `objects` or more objects that carry a UUID-like value but no name, title or
    label field is a gap. Any key holding a name, title, label, slug, summary, description, subject, caption, heading,
    text, content, display or an address counts as one, so an object that has words beside its id is never counted. A
    TOOL span the history doesn't pair with that would be a gap makes the rule not seen."""
    least = rule.threshold["objects"]
    results = _tool_results(trace, t)
    if results is None:
        return _not_seen(UNREADABLE)
    read = [(r, value) for r in results if (value := _json(r["readable"])) is not None]
    if not read:
        return _not_seen("no tool result in this trace is JSON")
    counted = [(r, _bare_objects(value)) for r, value in read]
    bare = [(r, n) for r, n in counted if n >= least and r["sure"]]
    unseen = [(r, n) for r, n in counted if n >= least and not r["sure"]]
    most = max(n for _, n in counted)
    numbers = {"json_results": len(read), "bare": len(bare), "most_bare_objects": most}
    if bare:
        return _result(
            "gap", f"{len(bare):,} of {plural(len(read), 'JSON tool result')} {_verb(len(bare), 'holds', 'hold')} "
                   f"{least:,} or more objects with a UUID-like value and no name, title or label (up to "
                   f"{max(n for _, n in bare):,})",
            [_at_result(r, f"{n:,} objects with a UUID-like value and no name, title or label") for r, n in bare],
            **numbers)
    if unseen:
        return _not_seen(f"{plural(len(unseen), 'TOOL span')} {_verb(len(unseen), 'holds', 'hold')} {least:,} or more "
                         f"objects with a UUID-like value and no name, title or label, but {UNSEEN} "
                         f"{_them(len(unseen))}", **numbers)
    return _result("met", f"no JSON tool result holds {least:,} or more objects with a UUID-like value and no name, "
                          f"title or label ({plural(len(read), 'JSON tool result')} read)", **numbers)


def _controls(facts: dict) -> bool:
    """Whether a tool's parameters let the agent ask for less: one named for format, fields, limits or a range, or a
    tool named for a query language that takes any parameter (its query can select fields and rows)."""
    if facts["param_names"] and QUERY_TOOL_WORDS.intersection(_words(facts["name"])):
        return True
    return any(word in CONTROL_WORDS for name in facts["param_names"] for word in _words(name))


def _free_form(facts: dict) -> bool:
    """Whether a tool takes a parameter that may carry any setting (FREE_FORM_WORDS), a limit among them."""
    return any(word in FREE_FORM_WORDS for name in facts["param_names"] for word in _words(name))


@check
def tr_verbosity_control(trace: Trace, t: dict, rule: Rule) -> dict:
    """TR-04: a tool whose results have a median of more than `median_tokens` tokens, and whose parameters include none
    for verbosity, fields or limits, is a gap. Only a tool offered in a shape the engine reads is judged (its
    parameters must be seen), and any of its definitions with such a parameter counts. The median of the results the
    model got is over only when its fewest tokens are (see least_tokens). Not seen instead: a median over by estimate
    only, a tool that takes a free-form options parameter (it may hold a limit), and a median that is over only with
    TOOL spans the history doesn't pair with."""
    limit = rule.threshold["median_tokens"]
    results = _tool_results(trace, t)
    if results is None:
        return _not_seen(UNREADABLE)
    by_tool: dict[str, list[dict]] = {}
    for result in results:
        by_tool.setdefault(result["name"], []).append(result)
    if not by_tool:
        return _not_seen("no tool results in this trace")
    defined: dict[str, list[tuple[int, int, dict]]] = {}
    for s, i, facts in _offered(rule, t):
        defined.setdefault(facts["name"], []).append((s, i, facts))
    judged = [(name, found) for name, found in by_tool.items() if name in defined]
    if not judged:
        return _not_seen("no tool with results in this trace is offered in a shape the engine reads")
    over, unsure = [], {"close": 0, "free": 0, "unseen": 0}
    for name, found in judged:
        definitions = [facts for _, _, facts in defined[name]]
        if any(_controls(facts) for facts in definitions):
            continue
        if statistics.median(estimate(r["text"]) for r in found) <= limit:
            continue
        if any(_free_form(facts) for facts in definitions):
            unsure["free"] += 1
            continue
        seen = [r for r in found if r["sure"]]
        least = int(statistics.median(least_tokens(r["text"]) for r in seen)) if seen else 0
        if least > limit:
            over.append((name, seen, least))
        else:
            unsure["close" if seen and statistics.median(estimate(r["text"]) for r in seen) > limit else "unseen"] += 1
    numbers = {"tools": len(judged), "over": len(over)}
    if over:
        evidence = []
        for name, seen, least in over:
            s, i, _ = defined[name][0]
            chars = int(statistics.median(r["chars"] for r in seen))
            evidence.append(_at_tools(trace, t, s, f"{_name(name)}: median {chars:,} characters (at least {least:,} "
                                                   f"tokens) over {plural(len(seen), 'result')}", i))
        return _result("gap", f"{len(over):,} of {plural(len(judged), 'tool')} with results "
                              f"{_verb(len(over), 'returns', 'return')} a median over {limit:,} tokens and "
                              f"{_verb(len(over), 'has', 'have')} no parameter for format, fields or limits", evidence,
                       **numbers)
    if any(unsure.values()):
        parts = [part for count, part in (
            (unsure["close"], f"{unsure['close']:,} too close to tell from {_verb(unsure['close'], 'its', 'their')} "
                              "characters"),
            (unsure["free"], f"{unsure['free']:,} {_verb(unsure['free'], 'takes', 'take')} a free-form options "
                             "parameter that may hold a limit"),
            (unsure["unseen"], f"{unsure['unseen']:,} over only with TOOL spans {UNSEEN}")) if count]
        total = sum(unsure.values())
        return _not_seen(f"{plural(total, 'tool')} with no parameter for format, fields or limits may return a median "
                         f"over {limit:,} tokens, but the engine can't be sure: {'; '.join(parts)}", **numbers)
    return _result("met", f"of {plural(len(judged), 'tool')} with results, none returns a median over {limit:,} tokens "
                          "without a parameter for format, fields or limits", **numbers)


def _js_frame(line: str) -> bool:
    """A JavaScript frame: `at <where> (<file>:<line>:<column>)` or `at <file>:<line>:<column>`, where the file is a
    path or a file name (it holds a slash, a backslash or a dot, and no space). A clock time (`at 10:30:45`) isn't."""
    if not line.startswith("at "):
        return False
    place = line[line.rfind("(") + 1:-1] if line.endswith(")") and "(" in line else line[3:]
    head, _, column = place.rpartition(":")
    path, _, number = head.rpartition(":")
    return (column.isdigit() and number.isdigit() and any(mark in path for mark in "/\\.")
            and not any(c.isspace() for c in path))


def _frame(line: str) -> bool:
    return bool(PY_FRAME.match(line) or JVM_FRAME.match(line) or RUBY_FRAME.match(line)) or _js_frame(line)


def _stack_trace(text: str) -> bool:
    """Whether a result holds a stack trace: Python's traceback header or a Go dump, or two frames of one (Python,
    Java or C#, JavaScript, Ruby), in its first TRACE_SCAN characters."""
    text = text[:TRACE_SCAN]
    if TRACEBACK in text or GO_DUMP.search(text):
        return True
    frames = 0
    for line in text.splitlines():
        if _frame(line.strip()):
            frames += 1
            if frames >= 2:
                return True
    return False


def _bare_status(text: str) -> bool:
    """Whether a result's whole text is an error code or status: every word of it a status word or a code."""
    text = text.strip()
    if not text or len(text) > BARE_MAX:
        return False
    tokens = TOKEN.findall(text)
    return bool(tokens) and all(token.lower() in BARE_WORDS or CODE.fullmatch(token) for token in tokens)


@check
def tr_actionable_errors(trace: Trace, t: dict, rule: Rule) -> dict:
    """TR-06: a tool result that holds a stack trace, or whose whole text is an error code or status with no message,
    is a gap. It starts from the tool-errors flag and judges the errors it counts that have text, leaving out tools that
    run code or read logs, issues or traces (CODE_OR_LOG_WORDS), whose tracebacks are their output. A stack trace is
    claimed only in a result that surely failed (see FAILED); one that may be data is left out of the count. An error
    in a TOOL span the history doesn't pair with is counted once, and makes the rule not seen, never a gap."""
    if not _flagged(t, "tool-errors"):
        return _not_seen("no tool returned an error in this trace")
    results = _tool_results(trace, t)
    if results is None:
        return _not_seen(UNREADABLE)
    errors = [r for r in results if r["error"] and r["readable"].strip()]
    judged = [r for r in errors if not CODE_OR_LOG_WORDS.intersection(_words(r["name"]))]
    if not judged:
        return _not_seen("the tool errors in this trace come from tools that run code or read logs, whose tracebacks "
                         "are their output" if errors else "the tool errors in this trace have no text")
    said = []
    counted = traced = bare = unseen = 0
    for r in judged:
        if _stack_trace(r["readable"]):
            if not r["failed"]:
                continue                       # a traceback in a result that may be data: not counted either way
            found = "holds a stack trace"
        elif _bare_status(r["readable"]):
            found = f"the whole result is an error code or status ({len(r['readable'].strip()):,} characters)"
        else:
            found = None
        counted += 1
        if found and not r["sure"]:
            unseen += 1
        elif found:
            traced += found == "holds a stack trace"
            bare += found != "holds a stack trace"
            said.append(_at_result(r, found))
    numbers = {"errors": counted, "stack_traces": traced, "bare_codes": bare}
    if not counted:
        return _not_seen("the tool errors in this trace quote a traceback without saying the call failed, so they may "
                         "be data", **numbers)
    if said:
        parts = [part for count, part in ((traced, f"{traced:,} {_verb(traced, 'holds', 'hold')} a stack trace"),
                                          (bare, f"{bare:,} {_verb(bare, 'is', 'are')} only an error code or status"))
                 if count]
        not_actionable = _verb(len(said), "isn't", "aren't")
        return _result("gap", f"{len(said):,} of {plural(counted, 'tool error')} {not_actionable} actionable: "
                              f"{', '.join(parts)}", said, **numbers)
    if unseen:
        not_actionable = _verb(unseen, "isn't", "aren't")
        return _not_seen(f"{plural(unseen, 'tool error')} in TOOL spans {not_actionable} actionable, but {UNSEEN} "
                         f"{_them(unseen)}", **numbers)
    return _result("met", f"{_all(counted, 'tool error')} {_verb(counted, 'carries', 'carry')} a message and no stack "
                          "trace", **numbers)
