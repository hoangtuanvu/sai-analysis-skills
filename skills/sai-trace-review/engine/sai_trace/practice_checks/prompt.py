"""The checks of a trace's system prompt (SP): whether a long one is organized into sections, whether it names each
tool it offers, and whether a timestamp sits at its start. They read each distinct system prompt the model calls send
through toolfacts.system_text, the digest's one reading of it (Anthropic's top-level system included), and keep no text
of it: a check says how long a prompt is, how many sections it has, where a timestamp sits and how precise it is.

SP-05's criterion spans the review's traces ("that no model call in the review's traces calls"): a trace's result is
settled across the review once every trace is digested (see settle_tool_guidance). See the package's docstring for what
every check holds to."""
from __future__ import annotations

import bisect
import re

from ..calls import messages_of
from ..flags import EVIDENCE_MAX, plural
from ..load import Trace
from ..practices import Rule
from ..tokens import estimate
from ..toolfacts import system_text
from . import (_at_prompt, _at_request, _at_tools, _definitions, _ev, _lineage, _name, _not_seen, _prompts, _result,
               _system_path, _verb, _words, across_traces, check, least_tokens)
from .tools import _deferred

NO_PROMPT = "no model call in this trace sends a system prompt"
# SP-02: what marks a section, counted generously (a section missed is a gap claimed): a Markdown header (# or an
# underline), an element with its closing tag, and a line that is only a label (bold, ending in a colon, or in
# capitals).
ATX = re.compile(r"^[ \t]{0,3}#{1,6}[ \t]+\S", re.MULTILINE)
SETEXT = re.compile(r"^[ \t]{0,3}(?:=+|-{2,})[ \t]*$", re.MULTILINE)
XML_OPEN = re.compile(r"<([A-Za-z][\w.:-]{0,40})(?:\s[^<>\n]{0,200})?>")
XML_CLOSE = re.compile(r"</([A-Za-z][\w.:-]{0,40})\s*>")
BOLD_LINE = re.compile(r"^[ \t]*(?:\*\*|__)[^*_\n]{1,80}(?:\*\*|__):?[ \t]*$", re.MULTILINE)
LABEL_LINE = re.compile(r"^[ \t]*[A-Z][A-Za-z0-9 /&()'-]{0,50}:[ \t]*$", re.MULTILINE)
CAPS_LINE = re.compile(r"^[ \t]*[A-Z][A-Z0-9 /&()_'-]{2,60}:?[ \t]*$", re.MULTILINE)
# SP-08: a timestamp is a date and time, or a time of day, that is the time of the request (ruling P21). A date with a
# time after it (a few characters between), or seconds since 1970 called a timestamp, is a dated stamp; a time of day
# alone is an undated one. A dated stamp is the time of the request where a label that says now leads straight into it
# (STRONG_NOW or NOW, then only LEADS_IN), or where it changes between consecutive calls of one agent; an undated one
# only after a label that says the time is now (STRONG_NOW: current time, the time is, it is now…), as opening hours,
# a deadline, a slot or a meeting say a time without saying it is now. Even after such a label, an undated time to the
# minute may be static ("Office hours, local time: 9:00-17:00."): it is the time of the request only where it changes
# between consecutive calls of one agent (M5). A static dated stamp (a log's format, an example, a release), or a
# labelled time to the minute that doesn't change, leaves the rule not seen; an undated time with no such label isn't
# counted (John 3:16, 9:00 AM, 01:30:00). "As of" dates a fact, not the request. No ratio or port is a time.
TIME = r"(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?"
MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]{0,6}\.?"
DATE = (rf"(?:\d{{4}}-\d{{1,2}}-\d{{1,2}}|\d{{1,2}}/\d{{1,2}}/\d{{2,4}}|\d{{1,2}}\.\d{{1,2}}\.\d{{4}}"
        rf"|{MONTH}\s{{1,3}}\d{{1,2}}(?:st|nd|rd|th)?,?\s{{1,3}}\d{{4}}|\d{{1,2}}(?:st|nd|rd|th)?\s{{1,3}}{MONTH},?"
        rf"\s{{1,3}}\d{{4}})")
DATETIME = re.compile(rf"(?<![\w/.-]){DATE}(?:T|[^\d\n]{{1,12}})({TIME})(?![\d:])", re.IGNORECASE)
TIME_ALONE = re.compile(rf"(?<![\d:.])({TIME})(?![\d:])")
EPOCH = re.compile(r"\btimestamp\b[\s:=\"']{0,4}(\d{10}(?:\d{3})?)\b", re.IGNORECASE)
STRONG_NOW = re.compile(r"\b(?:current\s+(?:local\s+)?(?:date\s*(?:and|&|/)\s*)?time|(?:local|present)\s+time"
                        r"|current\s+(?:datetime|timestamp)|time\s+now|the\s+(?:current\s+)?(?:date\s+and\s+)?time\s+is"
                        r"|it\s+is\s+now|right\s+now)\b", re.IGNORECASE)
NOW = re.compile(r"\b(?:current(?:\s+(?:local\s+)?date)?|today(?:['’]s\s+date)?|now)\b", re.IGNORECASE)  # noqa: RUF001
# What may stand between such a label and its stamp: a colon or a dash, "is", a short note in brackets, a weekday.
LEADS_IN = re.compile(r"[\s:=,–-]*(?:(?:is|was)\s+)?(?:\([^()\n]{0,16}\)[\s:=,–-]*)?"  # noqa: RUF001
                      r"(?:(?:mon|tue|wed|thu|fri|sat|sun)[a-z]{0,6}\.?,?\s+)?", re.IGNORECASE)
LABEL_REACH = 80                                         # how far before its stamp a label may start


# ---- SP-02: sections -------------------------------------------------------------------------------------------------

def _sections(text: str) -> int:
    """How many sections a prompt marks: headers, closed XML-tagged elements and label lines (see ATX…CAPS_LINE)."""
    opened = {found.group(1).lower() for found in XML_OPEN.finditer(text)}
    closed = sum(found.group(1).lower() in opened for found in XML_CLOSE.finditer(text))
    return closed + sum(len(pattern.findall(text)) for pattern in (ATX, SETEXT, BOLD_LINE, LABEL_LINE, CAPS_LINE))


@check
def sp_sections(trace: Trace, t: dict, rule: Rule) -> dict:
    """SP-02: a system prompt of more than `tokens` tokens with fewer than `sections` sections is a gap. A prompt is
    over only when its fewest tokens are (least_tokens), under when its estimate is, and too close to tell between: not
    seen. Sections are counted generously: Markdown headers, XML-tagged sections, lines that are only a label, and,
    where a prompt is written in several, each system message or top-level system block."""
    most, fewest = int(rule.threshold["tokens"]), int(rule.threshold["sections"])
    prompts = _prompts(trace, t)
    if not prompts:
        return _not_seen(NO_PROMPT)
    over, close = [], 0
    for prompt in prompts:
        sections = _sections(prompt["text"]) + (prompt["parts"] if prompt["parts"] > 1 else 0)   # each message
        if sections >= fewest:
            continue
        least = least_tokens(prompt["text"])
        if least > most:
            over.append((prompt, least, sections))
        elif estimate(prompt["text"]) > most:
            close += 1
    numbers = {"prompts": len(prompts), "over": len(over)}
    if over:
        _, least, sections = max(over, key=lambda found: found[1])
        return _result(
            "gap", f"{len(over):,} of {plural(len(prompts), 'system prompt')} {_verb(len(over), 'is', 'are')} over "
                   f"{most:,} tokens with fewer than {fewest:,} sections (the longest: at least {least:,} tokens, "
                   f"{plural(sections, 'section')})",
            [_at_prompt(prompt, f"at least {least:,} tokens, {plural(sections, 'section')} (headers, XML-tagged "
                                "sections or labelled lines)") for prompt, least, sections in over], **numbers)
    if close:
        return _not_seen(f"{plural(close, 'system prompt')} with fewer than {fewest:,} sections may be over {most:,} "
                         "tokens: too close to tell from the characters", **numbers)
    if len(prompts) == 1:
        return _result("met", f"the system prompt has {fewest:,} sections or more, or is {most:,} tokens or fewer",
                       **numbers)
    return _result("met", f"all {len(prompts):,} system prompts have {fewest:,} sections or more, or are {most:,} "
                          "tokens or fewer", **numbers)


# ---- SP-05: tool guidance --------------------------------------------------------------------------------------------

def _spoken(prompts: list[dict]) -> str:
    """The trace's system prompts as their words, lower-case, camelCase and snake_case split: ` a b c `."""
    return f" {' '.join(word for prompt in prompts for word in _words(prompt['text']))} "


def _ways(name: str) -> list[str]:
    """How a prompt may name a tool: its name's words, its base name's (after mcp__<server>__, a dot or __), and an MCP
    tool's server's ("the kb tools")."""
    server, _, rest = name[5:].partition("__") if name.startswith("mcp__") else ("", "", name)
    base = re.split(r"__|\.", rest)[-1]
    ways = (" ".join(_words(name)), " ".join(_words(base)), " ".join(_words(server)))
    return [way for way in dict.fromkeys(ways) if way]


def _called(t: dict) -> set[str]:
    """The tools a trace shows called: by a model call's output, in the history, or by a TOOL observation."""
    return ({name for call in t.get("llm_calls") or [] for name in call.get("tool_calls_out") or []}
            | {row["name"] for row in (t.get("agent") or {}).get("tools") or [] if row.get("calls")}
            | {span["name"] for span in t.get("tool_spans") or []})


def _guidance(offered: int, named: int, called: int, elsewhere: int, unguided: list, evidence: list) -> dict:
    """SP-05's result from its counts: a gap for the tools `unguided` (pairs of tool set and place), each with its
    evidence; else met, saying how each tool was guided or called."""
    numbers = {"tools": offered, "named": named, "called": called, "elsewhere": elsewhere,
               "unguided_tools": len(unguided), "unguided": unguided}
    if unguided:
        return _result("gap", f"{len(unguided):,} of {plural(offered, 'tool')} offered "
                              f"{_verb(len(unguided), 'is', 'are')} never named by the system prompt nor called in the "
                              "review's traces", evidence, **numbers)
    parts = [f"{named:,} of {offered:,} named"] + ([f"{called:,} more called"] if called else []) + (
        [f"{elsewhere:,} more called in another of the review's traces"] if elsewhere else [])
    return _result("met", f"every tool offered is named by the system prompt or called ({', '.join(parts)})", **numbers)


@check
def sp_tool_guidance(trace: Trace, t: dict, rule: Rule) -> dict:
    """SP-05: a tool offered in input.tools that the system message never names, and that no model call in the
    review's traces calls, is a gap. A tool is named where its name's words, or its base name's, are words of any of
    the trace's system prompts (fetch_page, Fetch Page and fetchPage name the same tool); called where any call in the
    trace calls it (another trace's calls settle it across the review). A tool deferred to tool search, or in a shape
    the engine can't read, isn't judged; only calls that send a system prompt are."""
    d = _definitions(t)
    if not d.get("tool_sets"):
        return _not_seen("no model call in this trace offers tools")
    prompts = _prompts(trace, t)
    sets = {row["tool_set"] for row in d.get("calls") or [] if row.get("tool_set") is not None and row.get("system")}
    if not prompts or not sets:
        return _not_seen("no model call that offers tools sends a system prompt in this trace")
    tools: dict[str, tuple[int, int]] = {}
    for s in sorted(sets):
        node = trace.by_id.get(d["tool_sets"][s]["observations"][0])
        items = messages_of(node.raw.get("input"))[1] if node is not None else []
        for i, facts in enumerate(d["tool_sets"][s]["tools"]):
            if facts and not (i < len(items) and _deferred(items[i])):
                tools.setdefault(facts["name"], (s, i))
    if not tools:
        return _not_seen("no tool offered with a system prompt is in a shape the engine reads, or loaded at the start")
    spoken, called = _spoken(prompts), _called(t)
    named = [name for name in tools if any(f" {way} " in spoken for way in _ways(name))]
    used = [name for name in tools if name not in named and name in called]
    unguided = [name for name in tools if name not in named and name not in called]
    evidence = [_at_tools(trace, t, tools[name][0], f"{_name(name)}: never named by the system prompt, never called",
                          tools[name][1]) for name in unguided]
    return _guidance(len(tools), len(named), len(used), 0, [list(tools[name]) for name in unguided], evidence)


@across_traces("sp_tool_guidance")
def settle_tool_guidance(rule: Rule, traces: list[dict]) -> None:
    """SP-05 across the review: a tool a trace leaves unguided that another trace calls isn't a gap there. Each such
    tool leaves the trace's gap, and its count is said; a trace with none left is met."""
    called = set().union(*(_called(t) for t in traces))
    for t in traces:
        found = next((r for r in t.get("practices") or [] if r.get("id") == rule.id and r["status"] == "gap"), None)
        if found is None:
            continue
        measured, sets = found["measured"], _definitions(t).get("tool_sets") or []
        pairs = measured.get("unguided") or []
        names = [sets[s]["tools"][i]["name"] for s, i in pairs]
        keep = [k for k, name in enumerate(names) if name not in called]
        if len(keep) == len(pairs):
            continue
        evidence = [item for k, item in enumerate(found["evidence"]) if k in keep]
        evidence += [_ev(sets[pairs[k][0]]["observations"][0], f"{_name(names[k])}: never named by the system prompt, "
                                                              "never called")
                     for k in keep if k >= len(found["evidence"])][:max(0, EVIDENCE_MAX - len(evidence))]
        settled = _guidance(measured["tools"], measured["named"], measured["called"],
                            measured.get("elsewhere", 0) + len(pairs) - len(keep), [pairs[k] for k in keep], evidence)
        found.update(settled)


# ---- SP-08: a timestamp at the start ---------------------------------------------------------------------------------

def _stamps(head: str) -> list[tuple[int, int, bool, bool]]:
    """The stamps in a text, in order, each (where it starts, where it ends, whether it is to the second, whether it is
    dated): a date with a time after it (DATETIME), seconds since 1970 called a timestamp (EPOCH), and a time of day
    alone outside those (TIME_ALONE)."""
    found = [(m.start(), m.end(), m.group(1).count(":") == 2, True) for m in DATETIME.finditer(head)]
    found += [(m.start(1), m.end(1), True, True) for m in EPOCH.finditer(head)]
    spans: list[list[int]] = []                  # the dated stamps' spans, merged, for a time to be looked up in
    for start, end, *_ in sorted(found):
        if spans and start < spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], end)
        else:
            spans.append([start, end])
    starts = [start for start, _ in spans]

    def dated(at: int) -> bool:
        k = bisect.bisect_right(starts, at) - 1
        return k >= 0 and at < spans[k][1]

    found += [(m.start(1), m.end(1), m.group(1).count(":") == 2, False) for m in TIME_ALONE.finditer(head)
              if not dated(m.start(1))]
    return sorted(found)


def _labelled(head: str, start: int, dated: bool) -> bool:
    """Whether a label that says it is now leads straight into the stamp at `start` (then only LEADS_IN): one that says
    the time is now (STRONG_NOW) before any stamp, and also, before a dated one, today, now or the current date
    (NOW)."""
    reach = max(0, start - LABEL_REACH)
    return any(LEADS_IN.fullmatch(head, label.end(), start)
               for pattern in ((STRONG_NOW, NOW) if dated else (STRONG_NOW,))
               for label in pattern.finditer(head, reach, start))


def _followed(head: str) -> list[tuple[int, int, bool, bool]]:
    """The stamps in a prompt's start that a change between calls makes a timestamp: each dated one, and each time of
    day that a label that says it is now leads into (one to the minute is a timestamp only so: M5). A time of day with
    no such label isn't followed: a prompt that adds one ("lunch at 12:30") hasn't changed a timestamp."""
    return [stamp for stamp in _stamps(head) if stamp[3] or _labelled(head, stamp[0], False)]


def _changed(trace: Trace, t: dict, first: int) -> list[tuple[dict, dict, int, bool]]:
    """The stamps that change between consecutive calls of one agent (`_lineage`; the stamps `_followed` follows): for
    each later call whose system prompt's first `first` characters hold other stamps than the earlier call's, (that
    call, the earlier one, where its first changed stamp starts, whether it is to the second)."""
    lineage = _lineage(trace, t)
    if lineage is None:
        return []
    requests, pairs = lineage
    found = []
    for after, before in sorted(pairs.items()):
        heads = []
        for request in (requests[before], requests[after]):
            node = trace.by_id.get(request["observation"])
            heads.append(system_text(node.raw.get("input"))[:first] if node is not None else "")
        if not all(heads) or heads[0] == heads[1]:
            continue
        stamps = [_followed(head) for head in heads]
        said = [[head[start:end] for start, end, *_ in found_stamps] for head, found_stamps in zip(heads, stamps,
                                                                                                    strict=True)]
        moved = next((k for k, text in enumerate(said[1]) if k >= len(said[0]) or text != said[0][k]), None)
        if moved is not None:
            found.append((requests[after], requests[before], stamps[1][moved][0], stamps[1][moved][2]))
    return found


@check
def sp_timestamp_at_start(trace: Trace, t: dict, rule: Rule) -> dict:
    """SP-08: a system message with a time of day, a timestamp to the minute or second, in its first `characters`
    characters is a gap. It is a timestamp where it is the time of the request (ruling P21): a label that says now
    leads straight into a date and time, or into a time of day to the second (current time:, the time is…; see
    STRONG_NOW); or the stamp changes between consecutive calls of one agent. A time of day to the minute counts only
    by such a change, even after a label (M5): opening hours say "local time: 9:00" every call. A date and time, or a
    labelled time to the minute, that neither rule settles may be static, so the rule is not seen; a time with no label,
    a ratio or a port isn't one. A stamp lies wholly within those characters."""
    first = int(rule.threshold["characters"])
    prompts = _prompts(trace, t)
    if not prompts:
        return _not_seen(NO_PROMPT)
    marked, dated, minute, unclear = [], 0, 0, 0
    for prompt in prompts:
        head = prompt["text"][:first]
        stamps = _stamps(head)
        said = [(start, seconds, is_dated) for start, _, seconds, is_dated in stamps
                if _labelled(head, start, is_dated)]
        now = next(((start, seconds) for start, seconds, is_dated in said if is_dated or seconds), None)
        if now is not None:
            marked.append(_at_prompt(prompt, f"a timestamp {'to the second' if now[1] else 'to the minute'} at "
                                             f"character {now[0] + 1:,}"))
            continue
        has_date = any(is_dated for *_, is_dated in stamps)
        dated += has_date
        minute += bool(said)
        unclear += has_date or bool(said)
    changed = _changed(trace, t, first)
    marked += [_at_request(trace, after, f"a timestamp {'to the second' if seconds else 'to the minute'} at character "
                                         f"{start + 1:,}, which changes after `{before['observation']}`",
                           _system_path(trace, after["observation"])) for after, before, start, seconds in changed]
    numbers = {"prompts": len(prompts), "stamped": len(marked), "unclear": unclear}
    if marked:
        precise = "to the second" if any("to the second" in item["detail"] for item in marked) else "to the minute"
        stamped = len({(item["observation"], item["path"]) for item in marked})
        return _result(
            "gap", f"{stamped:,} of {plural(len(prompts), 'system prompt')} {_verb(stamped, 'has', 'have')} a "
                   f"timestamp in {_verb(stamped, 'its', 'their')} first {first:,} characters ({precise})", marked,
            **numbers)
    unsure = [part for count, part in (
        (dated, f"{plural(dated, 'system prompt')} {_verb(dated, 'has', 'have')} a date and time in "
                f"{_verb(dated, 'its', 'their')} first {first:,} characters, but nothing says it is the current time, "
                "and it doesn't change from call to call in this trace"),
        (minute, f"{plural(minute, 'system prompt')} {_verb(minute, 'has', 'have')} a time of day after a label that "
                 f"says it is now in {_verb(minute, 'its', 'their')} first {first:,} characters, but only to the "
                 "minute, and it doesn't change from call to call in this trace: it may be static, such as opening "
                 "hours")) if count]
    if unsure:
        return _not_seen("; ".join(unsure), **numbers)
    return _result("met", f"no system prompt has a timestamp in its first {first:,} characters", **numbers)
