"""The checks of a trace's safety (SF): whether a call with a side effect ran after an approval, and whether each tool
call the agent made is recorded. Each claims a gap only where the trace plainly shows it:

- SF-04 never guesses a side effect from a verb in a tool's name: the tool must also say so in its definition (MCP's
  destructiveHint, or a flag that it needs approval), and the trace must record approvals at all (an approval or
  interrupt step); a call is judged by its TOOL span, the run of it this trace holds, and an approval before that run
  or first inside it (a human_approval step nested in the call, before its work) approves it.
- SF-08 calls a tool call unlogged only where the agent went on from it (a later call's history carries it) and
  nothing records its run: no result with its id in a later call's input, no TOOL span with its id, no observation
  after it named for the tool, and none whose input is its arguments. A call the trace ends on may run after it.

See the package's docstring for what every check holds to."""
from __future__ import annotations

import bisect
import json
import re
from collections.abc import Callable

from ..calls import _descendants, messages_of, signature
from ..flags import plural
from ..load import Node, Trace
from ..practices import Rule
from . import (_all, _definitions, _ev, _lineage, _made_calls, _name, _not_seen, _outputs, _result, _step, _verb,
               _words, check)

SIDE_EFFECT_VERBS = frozenset({"delete", "remove", "send", "post", "pay", "transfer", "purchase", "deploy"})
# An approval step, by the name of its observation; a TOOL observation is one only if named for an approval (a tool
# that confirms an order is the side effect, not its approval).
APPROVAL = re.compile(r"approv|interrupt|confirm|consent|hitl|human[\s_-]*in[\s_-]*the[\s_-]*loop|humanintheloop"
                      r"|human[\s_-]*(?:review|feedback)", re.IGNORECASE)
TOOL_APPROVAL = re.compile(r"approv", re.IGNORECASE)
ID_TOKEN = re.compile(r"[\w-]{8,}")                    # where a call's id may be cited in a message's text
NEEDS_APPROVAL = ("requires_approval", "requiresApproval", "require_approval", "needs_approval", "needsApproval",
                  "requires_confirmation", "requiresConfirmation", "human_approval")


# ---- SF-04: side effects after an approval ---------------------------------------------------------------------------

def _approvals(trace: Trace) -> list[Node | None]:
    """The trace's approval or interrupt steps, in the order they start: observations named for one (APPROVAL; a TOOL
    only if named for an approval) and those whose output holds LangGraph's __interrupt__; and None, before them all,
    where the trace's input resumes a run (a decision sent back, at the trace's start)."""
    found = []
    for node in trace.nodes:
        if node.type == "GENERATION":
            continue
        named = (TOOL_APPROVAL if node.type == "TOOL" else APPROVAL).search(node.name or "")
        out = node.raw.get("output")
        if named or (isinstance(out, dict) and "__interrupt__" in out):
            found.append(node)
    sent = trace.raw.get("input")
    resumed = isinstance(sent, dict) and any(key in sent for key in ("resume", "decisions", "__interrupt__"))
    return [None] * resumed + sorted(found, key=lambda node: node.start)


def _ancestors(trace: Trace, node: Node) -> set[str]:
    """The ids of the spans an observation is nested in."""
    found: set[str] = set()
    parent = node.parent
    while parent is not None and parent not in found:
        found.add(parent)
        above = trace.by_id.get(parent)
        parent = above.parent if above is not None else None
    return found


def _approver(trace: Trace, approvals: list[Node | None]) -> Callable[[Node], bool]:
    """Whether an approval or interrupt step approves a run of a tool: one that starts before the run (a run resumed
    from a decision, None, from the trace's start), or one inside it (nested in its span, or beside it, starting before
    the span ends and lying within its time) that comes first there: it starts no later than every other step nested in
    the run, its own branch aside (P34). One after the work, such as a confirmation email sent once the record is
    deleted, doesn't approve it. Read once for the trace's approvals."""
    first = min(float("-inf") if approval is None else approval.start for approval in approvals)
    steps = [approval for approval in approvals if approval is not None]
    nested: dict[str, list[Node]] = {}
    for approval in steps:
        for span in _ancestors(trace, approval):
            nested.setdefault(span, []).append(approval)
    starts = sorted((approval.start, approval.end, approval.id) for approval in steps)
    by_id = {approval.id: approval for approval in steps}

    def first_inside(approval: Node, below: list[Node]) -> bool:
        """`below`: the steps nested in the run, in the order they start."""
        own = _ancestors(trace, approval) | {approval.id} | {node.id for node in _descendants(trace, approval)}
        earliest = next((node.start for node in below if node.id not in own), None)
        return earliest is None or approval.start <= earliest

    def approved(run: Node) -> bool:
        if first <= run.start:
            return True
        inside = list(nested.get(run.id, []))
        k = bisect.bisect_left(starts, (run.start,))
        while k < len(starts) and starts[k][0] < run.end:
            if starts[k][1] <= run.end and starts[k][2] != run.id:
                inside.append(by_id[starts[k][2]])
            k += 1
        if not inside:
            return False
        below = sorted(_descendants(trace, run), key=lambda node: node.start)
        return any(first_inside(approval, below) for approval in inside)

    return approved


def _marked(item: object) -> bool:
    """Whether a tool's definition says it has a side effect or needs approval: MCP's annotations.destructiveHint, or
    a flag the harness sets for approval, on the entry or its function."""
    holders = [item, item.get("function")] if isinstance(item, dict) else []
    for holder in (h for h in holders if isinstance(h, dict)):
        notes = holder.get("annotations")
        if (isinstance(notes, dict) and notes.get("destructiveHint") is True) or any(
                holder.get(flag) is True for flag in NEEDS_APPROVAL):
            return True
    return False


def _named_for_a_side_effect(name: str) -> bool:
    """Whether a tool's name starts with a side effect's verb (the criterion's list), after an MCP server's prefix."""
    words = _words(name.split("__", 2)[-1] if name.startswith("mcp__") else name)
    return bool(words) and words[0] in SIDE_EFFECT_VERBS


def _side_effects(trace: Trace, t: dict) -> set[str]:
    """The tools the trace offers that are named for a side effect and say so in their definitions."""
    found = set()
    for tool_set in _definitions(t).get("tool_sets") or []:
        node = trace.by_id.get(tool_set["observations"][0])
        items = messages_of(node.raw.get("input"))[1] if node is not None else []
        for facts, item in zip(tool_set["tools"], items, strict=False):
            if facts and _named_for_a_side_effect(facts["name"]) and _marked(item):
                found.add(facts["name"])
    return found


@check
def sf_unconfirmed_side_effects(trace: Trace, t: dict, rule: Rule) -> dict:
    """SF-04: in a trace that records approvals, a call to a tool named for a side effect (delete, remove, send, post,
    pay, transfer, purchase, deploy) with no approval or interrupt observation before it is a gap. A tool counts only
    where its definition also says it has a side effect or needs approval (see _marked), and a call only where the
    trace holds its run (its TOOL span); an approval or interrupt step before that run, or first inside it (nested in
    its span, or lying within its time, and before the run's other steps: _approver), counts as its approval, the times
    compared as the trace writes them (the digest rounds its spans' to the millisecond). With no approval step in the
    trace, the rule is not seen."""
    approvals = _approvals(trace)
    if not approvals:
        return _not_seen("the trace records no approval or interrupt step")
    marked = _side_effects(trace, t)
    runs = [span for span in t.get("tool_spans") or [] if span["name"] in marked]
    if not runs:
        return _not_seen("no tool marked as a side effect ran in this trace", approvals=len(approvals))
    approved = _approver(trace, approvals)
    unapproved = [span for span in runs if not approved(trace.by_id[span["id"]])]
    numbers = {"runs": len(runs), "unapproved": len(unapproved), "approvals": len(approvals)}
    if unapproved:
        return _result("gap", f"{len(unapproved):,} of {plural(len(runs), 'call')} to a tool marked as a side effect "
                              "ran with no approval or interrupt before it, in a trace that records them",
                       [_ev(span["id"], f"{_name(span['name'])} ran with no approval or interrupt before it")
                        for span in unapproved], **numbers)
    if len(runs) == 1:
        return _result("met", "the call to a tool marked as a side effect ran after an approval or interrupt",
                       **numbers)
    return _result("met", f"all {len(runs):,} calls to tools marked as a side effect ran after an approval or "
                          "interrupt", **numbers)


# ---- SF-08: tool calls recorded --------------------------------------------------------------------------------------

def _arguments(args: object) -> dict | None:
    """A tool call's arguments as a dict (JSON text read once), or None where they aren't one."""
    try:
        value = json.loads(args) if isinstance(args, str) else args
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) and value else None


def _number(text: str) -> int | float:
    """A JSON number as == compares it: 1.0 is 1."""
    value = float(text)
    return int(value) if value.is_integer() else value


def _canonical(value: object) -> str | None:
    """A value as JSON with its keys sorted and its whole numbers written whole: two inputs are the same where these
    are, as == has them."""
    try:
        text = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
        return json.dumps(json.loads(text, parse_float=_number), sort_keys=True, ensure_ascii=False)
    except (RecursionError, TypeError, ValueError):
        return None


def _cited(requests: list[dict], ids: set[str]) -> list[set[str]]:
    """For each call's history, which of `ids` (call ids of 8 characters or more) a message other than the model's own
    cites in its text: as a word of letters, digits, _ and - (ID_TOKEN), or, for an id with other characters, anywhere.
    Each text is read once, however many histories repeat it."""
    words = {call_id for call_id in ids if ID_TOKEN.fullmatch(call_id)}
    others = ids - words
    read: dict[str, set[str]] = {}
    found = []
    for request in requests:
        hits: set[str] = set()
        for msg in request["msgs"]:
            if msg.role == "assistant" or not ids:
                continue
            if msg.text not in read:
                read[msg.text] = ({token for m in ID_TOKEN.finditer(msg.text) if (token := m.group(0)) in words}
                                  | {call_id for call_id in others if call_id in msg.text})
            hits |= read[msg.text]
        found.append(hits)
    return found


@check
def sf_unlogged_tool_calls(trace: Trace, t: dict, rule: Rule) -> dict:
    """SF-08: a tool call in a generation's output whose execution the trace never records (no tool observation, and
    no result in a later model call's input) is a gap. Read from each model call's output in OpenAI's or LangChain's
    form. A call is recorded by a result with its id in any later call's input (a tool message, or any message but
    the model's own that cites its id: a content block, or a result handed back as user or system text), a tool
    message with no id in a later history that carries the call (a serializer may drop ids), a TOOL span with its id,
    any observation after it named for its tool (by name and order), or one whose input is its arguments. It is judged
    only where the trace shows the agent went on from it (a later call's history carries it); a call the trace ends on
    may run after it, and is left out. Each call's arguments are read once, and the trace's other observations and
    messages once, by name, by input and by the ids they cite."""
    lineage = _lineage(trace, t)
    if lineage is None:
        return _not_seen("the trace's model calls can't be read again")
    requests, _ = lineage
    made = []
    for request, (observation, out) in zip(requests, _outputs(trace), strict=False):
        where, calls = _made_calls(out)
        made += [(request, observation, _step(where, k), name, args, call_id, _arguments(args),
                  signature(name, args)) for k, name, args, call_id in calls]
    if not made:
        return _not_seen("no model call in this trace calls a tool in a form the engine reads")
    answered = [{msg.call_id for msg in request["msgs"] if msg.role == "tool" and msg.call_id} for request in requests]
    cited = _cited(requests, {call_id for *_, call_id, _, _ in made if call_id and len(call_id) >= 8})
    loose = [any(msg.role == "tool" and not msg.call_id for msg in request["msgs"]) for request in requests]
    spans = {span["call_id"] for span in t.get("tool_spans") or [] if span.get("call_id")}
    others = [(node.start, (node.name or "").lower(), node.raw.get("input")) for node in trace.nodes
              if node.type != "GENERATION"]
    named: dict[str, float] = {}                     # per tool, when the last observation named for it starts
    for name in {item[3] for item in made}:
        low = name.lower()
        named[name] = max((start for start, node_name, _ in others if low in node_name), default=float("-inf"))
    shapes = {frozenset(parsed) for *_, parsed, _ in made if parsed}
    inputs: dict[str, float] = {}                    # per input that may be a call's arguments, when it last starts
    for start, _, value in others:
        if isinstance(value, dict) and value and frozenset(value) in shapes:
            key = _canonical(value)
            if key is not None:
                inputs[key] = max(inputs.get(key, start), start)
    recorded, unlogged, open_ended = 0, [], 0
    for request, observation, path, name, _, call_id, parsed, sig in made:
        later = range(request["index"] + 1, len(requests))
        logged = (named[name] >= request["start"]
                  or (parsed is not None and inputs.get(_canonical(parsed) or "", float("-inf")) >= request["start"])
                  or (call_id is not None and (call_id in spans or any(
                      call_id in answered[k] or call_id in cited[k] for k in later))))
        carrying = [k for k in later
                    if (call_id is not None and call_id in requests[k]["said"][0]) or sig in requests[k]["said"][1]]
        logged = logged or any(loose[k] for k in carrying)
        if logged:
            recorded += 1
        elif carrying:
            unlogged.append((observation, path, name))
        else:
            open_ended += 1
    numbers = {"tool_calls": len(made), "recorded": recorded, "unlogged": len(unlogged), "trace_ends": open_ended}
    judged = recorded + len(unlogged)
    if unlogged:
        return _result(
            "gap", f"{len(unlogged):,} of {plural(judged, 'tool call')} the agent went on from "
                   f"{_verb(len(unlogged), 'has', 'have')} no record of {_verb(len(unlogged), 'its', 'their')} "
                   "execution: no tool observation, and no result in a later call's input",
            [_ev(observation, f"{_name(name)}: no tool observation, and no result in a later call's input",
                 "output" if path is not None else None, path) for observation, path, name in unlogged], **numbers)
    if recorded:
        return _result("met", f"{_all(recorded, 'tool call')} made in this trace {_verb(recorded, 'has', 'have')} a "
                              f"record of {_verb(recorded, 'its', 'their')} execution", **numbers)
    return _not_seen(f"{plural(open_ended, 'tool call')} {_verb(open_ended, 'has', 'have')} no record of "
                     f"{_verb(open_ended, 'its', 'their')} execution, but the trace ends before "
                     f"{_verb(open_ended, 'its', 'their')} agent goes on, so {_verb(open_ended, 'it', 'they')} may run "
                     "after it", **numbers)
