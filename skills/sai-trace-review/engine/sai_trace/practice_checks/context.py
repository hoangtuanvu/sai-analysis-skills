"""The checks of a trace's context (CX): whether an agent keeps its prompt's prefix stable from call to call, how much
of a large prompt it reads from the cache, whether it adds or removes tools mid-run, whether it keeps its failures in
view, and how much a sub-agent passes back.

Calls are compared only within one agent (ruling P11, `_lineage`): a call follows the latest earlier call of the
same generation name and model whose history it continues and whose output it carries. A sub-agent's calls between
the main agent's, agents given the same input side by side, a handoff to another agent (its system prompt and its
tools both change) and a call after a compaction that changed the history's first message follow none, so none of
them is a change. With no call that follows another, a rule that compares calls is not seen. See the package's
docstring for what every check holds to."""
from __future__ import annotations

from collections import Counter

from ..calls import _descendants, reads_cache
from ..flags import plural
from ..load import Trace
from ..practices import Rule
from ..tokens import estimate
from . import (FAILED, FAILED_WINDOW, UNREADABLE, _all, _answered, _at_request, _at_result, _definitions, _lineage,
               _name, _not_seen, _readable, _result, _system_path, _verb, _words, check, least_tokens)

NOT_FOLLOWED = "no model call in this trace follows an earlier call of the same agent"
UNREAD_CALLS = "the trace's model calls can't be read again"
CACHE_LIFE_S = 300       # a prompt cache lives 5 minutes from its last use (Anthropic's default); after that it is cold
SUBAGENT_WORDS = frozenset({"subagent", "agent"})   # a parameter for the agent a task runs: subagent_type, agent_name


def _sequence(t: dict, tool_set: int) -> list[str | None]:
    """The names of a set's tools in the order offered (None for an entry the engine can't read)."""
    return [facts["name"] if facts else None for facts in _definitions(t)["tool_sets"][tool_set]["tools"]]


def _some(names: list[str]) -> str:
    """At most three names, masked, then how many more."""
    shown = ", ".join(_name(name) for name in names[:3])
    return shown + (f" and {len(names) - 3:,} more" if len(names) > 3 else "")


# ---- CX-01: a stable prefix ------------------------------------------------------------------------------------------

@check
def cx_stable_prefix(trace: Trace, t: dict, rule: Rule) -> dict:
    """CX-01: between consecutive model calls of the same agent, the same tools offered in another order, or a
    changed system prompt (the earliest message), is a gap. Only the leading system prompt counts (the top-level
    system and the system messages before any other), so a system message appended later in the history isn't a
    change; tools are compared by name only where every entry can be read. Other changes to earlier messages aren't
    measured."""
    lineage = _lineage(trace, t)
    if lineage is None:
        return _not_seen(UNREAD_CALLS)
    requests, pairs = lineage
    if not pairs:
        return _not_seen(NOT_FOLLOWED)
    changed = []
    for after_index, before_index in sorted(pairs.items()):
        before, after = requests[before_index], requests[after_index]
        said = []
        if before["system"] and after["system"] and before["system"] != after["system"]:
            said.append(("another system prompt", _system_path(trace, after["observation"])))
        if None not in (before["tool_set"], after["tool_set"]) and before["tool_set"] != after["tool_set"]:
            first, then = _sequence(t, before["tool_set"]), _sequence(t, after["tool_set"])
            if None not in first and None not in then and Counter(first) == Counter(then) and first != then:
                said.append((f"the same {plural(len(then), 'tool')} in another order", "tools"))
        if said:
            changed.append((before, after, said))
    numbers = {"followed": len(pairs), "changed": len(changed)}
    if changed:
        did = _verb(len(changed), "changes its system prompt or reorders its tools",
                    "change its system prompt or reorder its tools")
        return _result(
            "gap", f"{len(changed):,} of {plural(len(pairs), 'model call')} after an earlier call of the same agent "
                   f"{did}",
            [_at_request(trace, after, f"after `{before['observation']}`: {detail}", path)
             for before, after, said in changed for detail, path in said], **numbers)
    return _result("met", f"{_all(len(pairs), 'model call')} after an earlier call of the same agent "
                          f"{_verb(len(pairs), 'keeps', 'keep')} its system prompt and its tools' order", **numbers)


# ---- CX-02: the cache hit rate ---------------------------------------------------------------------------------------

def _least_prompt(trace: Trace, usage: str, call: dict) -> int:
    """The smallest prompt a call's usage allows: the most of its prompt tokens as given, its input, and what it read
    from the cache. The digest's (usage_of) adds the cache reads to the input, which counts them twice where the input
    already holds them (as OpenAI's prompt_tokens does); a share of this one is never too low."""
    node = trace.by_id.get(usage)
    details = (node.raw.get("usageDetails") or node.raw.get("usage")) if node is not None else None
    given = [node.raw.get("promptTokens") if node is not None else None, call["cached_tokens"],
             details.get("input") if isinstance(details, dict) else None]
    numbers = [int(value) for value in given if isinstance(value, int | float) and not isinstance(value, bool)]
    return max(numbers) if numbers and max(numbers) > 0 else call["prompt_tokens"]


def _reports_cache(trace: Trace, usage: str) -> bool:
    """Whether a call's usage says what it read from the cache in a key the digest reads (calls.reads_cache, as
    usage_of adds them): a cache field the digest doesn't read (cacheReadInputTokens, prompt_cache_hit_tokens…) leaves
    its cached tokens at 0, so the call doesn't report the cache, and the rule is not seen (ruling P22)."""
    node = trace.by_id.get(usage)
    details = (node.raw.get("usageDetails") or node.raw.get("usage")) if node is not None else None
    return isinstance(details, dict) and any(
        reads_cache(str(key)) and isinstance(value, int | float) and not isinstance(value, bool)
        for key, value in details.items())


@check
def cx_cache_hit_rate(trace: Trace, t: dict, rule: Rule) -> dict:
    """CX-02: a model call that reads `prompt_tokens` or more prompt tokens with less than `cached_percent`% of them
    from the cache is a gap: the low-cache flag's measure, with the rule's numbers, on the calls' cache ratios. A call
    can read from the cache only what an earlier call wrote there: a call that starts its agent's run in this trace (no
    earlier call of its agent), comes more than CACHE_LIFE_S after that call, or whose prompt is mostly new since it
    (that call's prompt and output are under `cached_percent`% of this one's, as after a large tool result) is left
    out, and so is a call whose usage doesn't say what it read from the cache. Each leaves the rule not seen, never a
    gap. A call's share is taken on the smallest prompt its usage allows (_least_prompt), so it is never too low."""
    least, share = int(rule.threshold["prompt_tokens"]), rule.threshold["cached_percent"] / 100
    percent = f"{rule.threshold['cached_percent']:g}%"
    calls = t.get("llm_calls") or []
    if not any(call["prompt_tokens"] for call in calls):
        return _not_seen("no model call in this trace reports its prompt tokens")
    lineage = _lineage(trace, t)
    if lineage is None or len(lineage[0]) != len(calls):
        return _not_seen(UNREAD_CALLS)
    requests, pairs = lineage
    prompts = [_least_prompt(trace, request["usage"], call) for request, call in zip(requests, calls, strict=True)]
    large = [(index, call) for index, call in enumerate(calls) if prompts[index] >= least]
    if not large:
        return _result("met", f"no model call reads {least:,} or more prompt tokens", calls=len(calls), large=0)
    judged, low, cold, late, grown, silent = [], [], 0, 0, 0, 0
    for index, call in large:
        if not _reports_cache(trace, requests[index]["usage"]):
            silent += 1
            continue
        ratio, before = min(1.0, call["cached_tokens"] / prompts[index]), pairs.get(index)
        after_s = None if before is None else requests[index]["start"] - requests[before]["start"]
        if ratio < share and (after_s is None or after_s > CACHE_LIFE_S):
            cold += before is None
            late += before is not None
            continue
        sent = 0 if before is None else calls[before]["prompt_tokens"] + calls[before]["completion_tokens"]
        if ratio < share and sent < share * call["prompt_tokens"]:
            grown += 1                     # most of its prompt is new since that call: no cache could hold it
            continue
        judged.append(ratio)
        if ratio < share:
            low.append((requests[index], requests[before], prompts[index], ratio, after_s))
    numbers = {"large": len(large), "judged": len(judged), "low": len(low), "cold": cold + late, "new": grown,
               "unreported": silent}
    phrase = f"reading {least:,}+ prompt tokens"
    if low:
        return _result(
            "gap", f"{len(low):,} of {plural(len(judged), 'model call')} {phrase} {_verb(len(low), 'reads', 'read')} "
                   f"under {percent} of them from the cache, after an earlier call of the same agent (the lowest: "
                   f"{min(ratio for *_, ratio, _ in low):.0%})",
            [_ev_call(request, f"{prompt:,} prompt tokens, {ratio:.0%} from the cache, {after_s:.1f} s "
                               f"after `{before['observation']}`") for request, before, prompt, ratio, after_s in low],
            **numbers)
    if judged:
        more = [part for count, part in (
            (cold, f"{cold:,} more {_verb(cold, 'starts', 'start')} its agent's run with a cold cache"),
            (late, f"{late:,} more {_verb(late, 'comes', 'come')} over 5 minutes after its agent's last call"),
            (grown, f"{grown:,} more {_verb(grown, 'has', 'have')} most of its prompt new since its agent's last call"),
            (silent, f"{silent:,} more {_verb(silent, 'does not', 'do not')} report the cache")) if count]
        return _result("met", f"{_all(len(judged), 'model call')} {phrase} {_verb(len(judged), 'reads', 'read')} "
                              f"{percent} or more of them from the cache (the lowest: {min(judged):.0%})"
                              + "".join(f"; {part}" for part in more), **numbers)
    if cold or late or grown:
        unsure = cold + late + grown
        return _not_seen(f"{plural(unsure, 'model call')} {phrase} {_verb(unsure, 'reads', 'read')} under {percent} of "
                         "them from the cache, but no earlier call of its agent in the 5 minutes before it could have "
                         f"warmed the cache with {percent} of its prompt", **numbers)
    return _not_seen(f"the model call {phrase} doesn't report what it reads from the cache" if silent == 1 else
                     f"the model calls {phrase} don't report what they read from the cache", **numbers)


def _ev_call(request: dict, detail: str) -> dict:
    """Evidence at the GENERATION a call's usage is read from."""
    return {"observation": request["usage"], "field": None, "path": None, "detail": detail}


# ---- CX-03: tool-set changes -----------------------------------------------------------------------------------------

@check
def cx_tool_set_changes(trace: Trace, t: dict, rule: Rule) -> dict:
    """CX-03: a tool added to or removed from input.tools between consecutive model calls of the same agent is a gap.
    Compared by name, between calls that both offer tools: a call that offers none (a final answer forced without
    tools) isn't compared, and an entry the engine can't read isn't counted."""
    lineage = _lineage(trace, t)
    if lineage is None:
        return _not_seen(UNREAD_CALLS)
    requests, pairs = lineage
    compared = [(requests[before], requests[after]) for after, before in sorted(pairs.items())
                if None not in (requests[before]["tool_set"], requests[after]["tool_set"])]
    if not compared:
        return _not_seen(NOT_FOLLOWED if not pairs else
                         "no model call that offers tools follows an earlier call of the same agent that offers tools")
    changed = []
    for before, after in compared:
        first = Counter(name for name in _sequence(t, before["tool_set"]) if name is not None)
        then = Counter(name for name in _sequence(t, after["tool_set"]) if name is not None)
        added, removed = sorted(then - first), sorted(first - then)
        if added or removed:
            said = ([f"adds {_some(added)}"] if added else []) + ([f"removes {_some(removed)}"] if removed else [])
            changed.append((before, after, "; ".join(said)))
    numbers = {"compared": len(compared), "changed": len(changed)}
    if changed:
        return _result(
            "gap", f"{len(changed):,} of {plural(len(compared), 'model call')} after an earlier call of the same agent "
                   f"{_verb(len(changed), 'adds or removes', 'add or remove')} tools",
            [_at_request(trace, after, f"after `{before['observation']}`: {said}", "tools")
             for before, after, said in changed], **numbers)
    return _result("met", f"{_all(len(compared), 'model call')} after an earlier call of the same agent "
                          f"{_verb(len(compared), 'offers', 'offer')} the same tools", **numbers)


# ---- CX-06: failures kept in view ------------------------------------------------------------------------------------

def _results_held(request: dict) -> dict[str, object]:
    """The tool results a call's history holds, by call id (a result with none can't be followed)."""
    return {msg.call_id: msg for msg in request["msgs"] if msg.role == "tool" and msg.call_id}


def _tool_of(request: dict, call_id: str) -> str:
    """The tool a history's call id was a call to."""
    for msg in request["msgs"]:
        if msg.role == "assistant" and call_id in msg.tool_call_ids:
            return msg.tool_calls[msg.tool_call_ids.index(call_id)][0]
    return "a tool"


@check
def cx_errors_kept(trace: Trace, t: dict, rule: Rule) -> dict:
    """CX-06: a failed tool result that drops out of the same agent's input within `calls` model calls, with no
    compaction, is a gap. A result surely failed where its span says so, or its start does (FAILED, as TR-06 reads
    it); it is followed by its call id from the first call whose history holds it, through the calls of its agent that
    follow. It dropped out where a later call holds no result with its id, nor its text under another id (a framework
    may write new ids). A drop is a gap only where a result that didn't fail was there and stayed: where one left at
    the same step, it is a compaction; where the history held no result but failed ones (a chat harness that keeps
    only text between turns), nothing tells a compaction from a removal. Either is not seen. A result whose text was
    cleared but whose id stays hasn't dropped out."""
    within = int(rule.threshold["calls"])
    lineage = _lineage(trace, t)
    if lineage is None:
        return _not_seen(UNREAD_CALLS)
    requests, pairs = lineage
    following: dict[int, int] = {}
    for after, before in sorted(pairs.items()):
        following.setdefault(before, after)
    span_failed = {span["call_id"] for span in t.get("tool_spans") or [] if span.get("call_id") and span["error"]}
    held = [_results_held(request) for request in requests]
    texts = [{msg.text for msg in request["msgs"] if msg.role == "tool"} for request in requests]

    def kept(call_id: str, text: str, later: int) -> bool:          # by its id, or its text under any id
        return call_id in held[later] or text in texts[later]

    failed = {call_id for results in held for call_id, msg in results.items()
              if call_id in span_failed or FAILED.search((msg.decoded or msg.text)[:FAILED_WINDOW])}
    judged, dropped, compacted, alone, done, done_texts = 0, [], 0, 0, set(), set()
    for index, request in enumerate(requests):
        if index not in following:
            continue
        for call_id, msg in held[index].items():
            if call_id not in failed or call_id in done or msg.text in done_texts:
                continue
            done.add(call_id)
            done_texts.add(msg.text)                       # a failure kept under a new id is the same failure
            step, verdict = index, None
            for _ in range(within):
                later = following.get(step)
                if later is None:
                    break
                if not kept(call_id, msg.text, later):
                    lost = {other for other, held_msg in held[step].items() if not kept(other, held_msg.text, later)}
                    verdict = (("compacted" if not lost <= failed else "alone" if set(held[step]) <= failed
                                else "dropped"), later)
                    break
                verdict, step = ("kept", later), later
            if verdict is None:
                continue
            if verdict[0] in ("compacted", "alone"):
                compacted += verdict[0] == "compacted"
                alone += verdict[0] == "alone"
                continue
            judged += 1
            if verdict[0] == "dropped":
                dropped.append((request, call_id, requests[verdict[1]]))
    numbers = {"failed": judged, "dropped": len(dropped), "compacted": compacted, "alone": alone}
    if dropped:
        return _result(
            "gap", f"{len(dropped):,} of {plural(judged, 'failed tool result')} {_verb(len(dropped), 'drops', 'drop')} "
                   f"out of the same agent's input within {within:,} model calls, with no compaction",
            [_at_request(trace, request, f"{_name(_tool_of(request, call_id))}'s failed result is gone from "
                                         f"`{later['observation']}`'s input", held[request['index']][call_id].text_path)
             for request, call_id, later in dropped], **numbers)
    if judged:
        return _result("met", f"{_all(judged, 'failed tool result')} {_verb(judged, 'stays', 'stay')} in the same "
                              f"agent's input in the calls that follow {_verb(judged, 'it', 'them')} "
                              f"(up to {within:,})", **numbers)
    if compacted:
        return _not_seen(f"{plural(compacted, 'failed tool result')} left the input with results that didn't fail, as "
                         "a compaction or a clearing does", **numbers)
    if alone:
        return _not_seen(f"{plural(alone, 'failed tool result')} left the input, but no other result was there to tell "
                         f"a compaction from {_verb(alone, 'its', 'their')} removal", **numbers)
    return _not_seen("no failed tool result with a call id is followed by a later call of the same agent", **numbers)


# ---- CX-09: what a sub-agent passes back -----------------------------------------------------------------------------

def _runs_an_agent(trace: Trace, t: dict, name: str) -> bool:
    """Whether the trace shows that a tool the anatomy calls a sub-agent's (task) runs one: a parameter for the agent it
    runs (subagent_type, agent_name…), or model calls inside one of its TOOL spans. A to-do list's task tool shows
    neither."""
    if any(SUBAGENT_WORDS.intersection(_words(param)) for _, _, facts in _readable(t) if facts["name"] == name
           for param in facts["param_names"]):
        return True
    return any(span["name"] == name and (node := trace.by_id.get(span["id"])) is not None
               and any(inner.type == "GENERATION" for inner in _descendants(trace, node))
               for span in t.get("tool_spans") or [])


@check
def cx_subagent_return_size(trace: Trace, t: dict, rule: Rule) -> dict:
    """CX-09: a sub-agent's output, as passed back to its parent, of more than `tokens` tokens is a gap. A sub-agent's
    output is a result in the parent's history of a tool the anatomy calls a sub-agent's, where the trace shows it runs
    one (see _runs_an_agent). It is over only when its fewest tokens are (least_tokens), under when its estimate is,
    and too close to tell between: not seen."""
    most = int(rule.threshold["tokens"])
    answered = _answered(trace, t)
    if answered is None:
        return _not_seen(UNREADABLE)
    tools = {row["name"] for row in (t.get("agent") or {}).get("tools") or [] if row.get("source") == "subagents"}
    agents = {name for name in tools if _runs_an_agent(trace, t, name)}
    returned = [result for result, name, _, _ in answered if name in agents]
    if not returned:
        return _not_seen("no sub-agent passes a result back in this trace")
    over, close = [], 0
    for result in returned:
        least = least_tokens(result["text"])
        if least > most:
            over.append((result, least))
        elif estimate(result["text"]) > most:
            close += 1
    numbers = {"returned": len(returned), "over": len(over)}
    if over:
        big, big_least = max(over, key=lambda found: found[0]["chars"])
        return _result(
            "gap", f"{len(over):,} of {plural(len(returned), 'sub-agent result')} passed back "
                   f"{_verb(len(over), 'is', 'are')} over {most:,} tokens (the largest: {big['chars']:,} characters, "
                   f"at least {big_least:,} tokens)",
            [_at_result(result, f"{result['chars']:,} characters, at least {least:,} tokens")
             for result, least in over], **numbers)
    if close:
        return _not_seen(f"{plural(close, 'sub-agent result')} may be over {most:,} tokens: too close to tell from "
                         f"{_verb(close, 'its', 'their')} characters", **numbers)
    largest = max(estimate(result["text"]) for result in returned)
    return _result("met", f"{_all(len(returned), 'sub-agent result')} passed back {_verb(len(returned), 'is', 'are')} "
                          f"{most:,} tokens or fewer (the largest: about {largest:,} tokens by estimate)", **numbers)
