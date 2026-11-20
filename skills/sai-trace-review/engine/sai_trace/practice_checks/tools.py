"""The checks of a trace's tool definitions (TD): how each tool offered to a model call is described, named and
counted, and whether the model's tool calls hold to their schemas. They read the digest's facts about tool schemas
(`definitions`), and the raw trace where those don't hold what a rule needs (a call's arguments, a tool list's raw
entries). See the package's docstring for what every check holds to."""
from __future__ import annotations

import json
import re
from contextlib import suppress

from ..calls import messages_of
from ..flags import plural
from ..load import Trace
from ..practices import Rule
from . import (_all, _at_tools, _definitions, _each, _ev, _made_calls, _name, _no_parameters, _no_tools, _not_seen,
               _offered, _outputs, _result, _sets_in_scope, _step, _verb, candidates, check, scope_reason)

# TD-02: a parameter whose whole name is one of these. Its one naming source says "instead of a parameter named
# user, try a parameter named user_id": the rule names no more than that example.
VAGUE_NAMES = ("user",)
# TD-09: arguments a logger wrote as a Python literal ({'q': 'x'}): how it shows a dict, not what the model sent.
PYTHON_WORD = re.compile(r"\b(?:None|True|False)\b")


def _sentences(facts: dict) -> str:
    return "no description" if not facts["description_chars"] else plural(facts["description_sentences"], "sentence")


@check
def td_description_length(trace: Trace, t: dict, rule: Rule) -> dict:
    """TD-01: a tool whose description has fewer than `sentences` sentences is a gap. Sentences are toolfacts', which
    count high (an abbreviation ends one), so a description called short is short."""
    least = rule.threshold["sentences"]
    tools = _each(_offered(rule, t), lambda facts: -facts["description_sentences"])
    if not tools:
        return _no_tools(rule, t)
    short = [(s, i, f) for s, i, f in tools if f["description_sentences"] < least]
    numbers = {"tools": len(tools), "short": len(short),
               "fewest_sentences": min(f["description_sentences"] for _, _, f in tools)}
    if not short:
        described = _verb(len(tools), "has a description", "have descriptions")
        return _result("met", f"{_all(len(tools), 'tool')} {described} of {plural(least, 'sentence')} or more",
                       **numbers)
    return _result(
        "gap", f"{len(short):,} of {plural(len(tools), 'tool')} "
               f"{_verb(len(short), 'has a description', 'have descriptions')} under {plural(least, 'sentence')}",
        [_at_tools(trace, t, s, f"{_name(f['name'])}: {_sentences(f)}", i) for s, i, f in short], **numbers)


def _vague(facts: dict) -> list[str]:
    return [name for name in facts["param_names"] if name.lower() in VAGUE_NAMES]


def _undescribed(facts: dict) -> int:
    return facts["params"] - facts["params_described"]


@check
def td_parameter_clarity(trace: Trace, t: dict, rule: Rule) -> dict:
    """TD-02: a parameter with no description, or whose whole name is user (VAGUE_NAMES, its source's example), is a
    gap. A `$ref` counts as described (toolfacts doesn't follow it), so a gap is only claimed for a parameter seen to
    say nothing."""
    tools = _each(_offered(rule, t), lambda facts: _undescribed(facts) + len(_vague(facts)))
    if not tools:
        return _no_tools(rule, t)
    params = sum(f["params"] for _, _, f in tools)
    if not params:
        return _no_parameters(tools)
    undescribed = sum(_undescribed(f) for _, _, f in tools)
    vague = sum(len(_vague(f)) for _, _, f in tools)
    numbers = {"tools": len(tools), "params": params, "undescribed": undescribed, "vague_names": vague}
    if not undescribed and not vague:
        return _result("met", f"{_all(params, 'parameter')} {_verb(params, 'has', 'have')} a description, and "
                              f"{_verb(params, 'it is not', 'none is')} named user", **numbers)
    parts = []
    if undescribed:
        parts.append(f"{undescribed:,} of {plural(params, 'parameter')} {_verb(undescribed, 'has', 'have')} "
                     "no description")
    if vague:
        among = "" if undescribed else f" of {plural(params, 'parameter')}"
        parts.append(f"{vague:,}{among} {_verb(vague, 'is', 'are')} named user")
    evidence = []
    for s, i, f in tools:
        said = []
        if _undescribed(f):
            said.append(f"{_undescribed(f):,} of {plural(f['params'], 'parameter')} "
                        f"{_verb(_undescribed(f), 'has', 'have')} no description")
        if _vague(f):
            said.append("named " + ", ".join(_name(name) for name in _vague(f)))
        if said:
            evidence.append(_at_tools(trace, t, s, f"{_name(f['name'])}: {'; '.join(said)}", i))
    return _result("gap", "; ".join(parts), evidence, **numbers)


def _listed(item: object) -> int:
    """How many tools an entry the engine can't read stands for: the named tools of a list it holds (as Gemini's
    function_declarations), else one."""
    if isinstance(item, dict):
        lists = [len(value) for value in item.values() if isinstance(value, list) and value
                 and all(isinstance(entry, dict) and isinstance(entry.get("name"), str) for entry in value)]
        if lists:
            return max(lists)
    return 1


def _deferred(item: object) -> bool:
    """Whether a tool list's entry is marked to load later (`defer_loading`, on the entry or its `function`), as a
    harness that defers part of its tools to tool search writes it."""
    if not isinstance(item, dict):
        return False
    function = item.get("function")
    return item.get("defer_loading") is True or (isinstance(function, dict) and function.get("defer_loading") is True)


def _set_size(trace: Trace, tool_set: dict) -> tuple[int, int] | None:
    """(how many tools a set offers at the start of a turn, how many more it defers), from its raw list: one per entry,
    an entry the engine can't read as many as it holds (`_listed`), and an entry marked defer_loading deferred, not
    offered. None when the list can't be read again."""
    facts = tool_set["tools"]
    node = trace.by_id.get(tool_set["observations"][0])
    items = messages_of(node.raw.get("input"))[1] if node else []
    if len(items) != len(facts):               # the facts are read from this very list: never, unless it is gone
        return None
    offered = deferred = 0
    for f, item in zip(facts, items, strict=True):
        size = 1 if f is not None else _listed(item)
        if _deferred(item):
            deferred += size
        else:
            offered += size
    return offered, deferred


@check
def td_tool_count(trace: Trace, t: dict, rule: Rule) -> dict:
    """TD-05: a model call that offers `tools` tools or more at the start of a turn is a gap. A tool it defers to tool
    search (`defer_loading`) isn't offered then: deferring is the rule's own advice."""
    most = rule.threshold["tools"]
    d = _definitions(t)
    keep = _sets_in_scope(rule.scope, t)
    calls = [call for call in d.get("calls") or [] if call.get("tool_set") is not None and call["tool_set"] in keep]
    if not calls:
        return _not_seen("no model call in this trace offers tools")
    sizes = {s: _set_size(trace, d["tool_sets"][s]) for s in {call["tool_set"] for call in calls}}
    calls = [call for call in calls if sizes[call["tool_set"]] is not None]
    if not calls:
        return _not_seen("the tool lists the model calls offer can't be read again")
    over = [call for call in calls if sizes[call["tool_set"]][0] >= most]
    largest, deferred = max(sizes[call["tool_set"]] for call in calls)
    numbers = {"calls": len(calls), "over": len(over), "most_tools": largest, "deferred": deferred}
    besides = f", besides {deferred:,} deferred" if deferred else ""
    if not over:
        if len(calls) > 1:
            return _result("met", f"every model call offers fewer than {most:,} tools (at most {largest:,}{besides})",
                           **numbers)
        later = f" ({deferred:,} more {_verb(deferred, 'is', 'are')} deferred)" if deferred else ""
        return _result("met", f"the model call offers {plural(largest, 'tool')}, fewer than {most:,}{later}", **numbers)
    sets = dict.fromkeys(call["tool_set"] for call in over)
    return _result(
        "gap", f"{len(over):,} of {plural(len(calls), 'model call')} {_verb(len(over), 'offers', 'offer')} {most:,} "
               f"tools or more (up to {largest:,}{besides})",
        [_at_tools(trace, t, s, f"{plural(sizes[s][0], 'tool')} offered"
                                + (f", {sizes[s][1]:,} more deferred" if sizes[s][1] else "")) for s in sets],
        **numbers)


@check
def td_name_pattern(trace: Trace, t: dict, rule: Rule) -> dict:
    """TD-08: a tool name that doesn't match ^[a-zA-Z0-9_-]{1,characters}$ is a gap."""
    longest = int(rule.threshold["characters"])
    pattern = re.compile(rf"[a-zA-Z0-9_-]{{1,{longest}}}")
    shown = f"^[a-zA-Z0-9_-]{{1,{longest}}}$"
    tools = _each(_offered(rule, t))
    if not tools:
        return _no_tools(rule, t)
    bad = [(s, i, f) for s, i, f in tools if not pattern.fullmatch(f["name"])]
    numbers = {"tools": len(tools), "bad_names": len(bad)}
    if not bad:
        return _result("met", f"{_all(len(tools), 'tool name')} {_verb(len(tools), 'matches', 'match')} {shown}",
                       **numbers)
    evidence = [_at_tools(trace, t, s, f"{_name(f['name'])}: " + (
        f"longer than {longest:,} characters" if len(f["name"]) > longest
        else "has characters other than letters, digits, _ and -"), i) for s, i, f in bad]
    return _result("gap", f"{len(bad):,} of {plural(len(tools), 'tool name')} {_verb(len(bad), 'breaks', 'break')} the "
                          f"pattern {shown}", evidence, **numbers)


def _arguments(raw: object) -> tuple[object, bool]:
    """A tool call's arguments as (their value, whether they parse). Arguments that aren't text are parsed already; an
    empty text is no arguments ({}); a JSON string inside the JSON is read once more. A Python literal ({'q': 'x'}) is
    how some loggers write a dict, not what the model sent: (None, True), neither a gap nor compared."""
    if raw is None:
        return {}, True
    if not isinstance(raw, str):
        return raw, True
    text = raw.strip()
    if not text:
        return {}, True
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        python = text[0] in "{[" and text[-1] in "}]" and ("'" in text or PYTHON_WORD.search(text) is not None)
        return None, python
    if isinstance(value, str):
        with suppress(ValueError, RecursionError):
            value = json.loads(value)
    return value, True


def _required(schemas: list, name: str) -> list[str] | None:
    """The parameters a tool's schema marks required, or None when the set holds no schema of that name; where it
    holds several, only what every one requires."""
    found = [facts["required"] for facts in schemas if facts and facts["name"] == name]
    if not found:
        return None
    return [param for param in found[0] if all(param in other for other in found[1:])]


@check
def td_malformed_arguments(trace: Trace, t: dict, rule: Rule) -> dict:
    """TD-09: a tool call whose arguments don't parse as JSON, or leave out a parameter that its tool's schema in the
    same request marks required, is a gap. Tool calls are read from each model call's output; a call is compared with
    the schema of the tool it names in the tools its own request offered."""
    d = _definitions(t)
    sets, rows = d.get("tool_sets") or [], d.get("calls") or []
    keep = _sets_in_scope(rule.scope, t)
    outputs = _outputs(trace)
    if len(rows) != len(outputs):          # both are the trace's outer calls; never, unless the readings drift apart
        rows = [{}] * len(outputs)
    made = unparsed = compared = missing_required = 0
    evidence = []
    for (observation, out), row in zip(outputs, rows, strict=True):
        where, calls = _made_calls(out)
        index = row.get("tool_set")
        schemas = sets[index]["tools"] if index is not None and index in keep else []
        for k, name, raw, _ in calls:
            made += 1
            path = _step(where, k)
            value, parses = _arguments(raw)
            if not parses:
                unparsed += 1
                evidence.append(_ev(observation, f"{_name(name)}: its arguments don't parse as JSON", "output", path))
                continue
            required = _required(schemas, name)
            if required is None or not isinstance(value, dict):
                continue
            compared += 1
            missing = [param for param in required if param not in value]
            if missing:
                missing_required += 1
                evidence.append(_ev(observation, f"{_name(name)}: leaves out the required "
                                                 + ", ".join(_name(param) for param in missing), "output", path))
    numbers = {"tool_calls": made, "compared": compared, "unparsed": unparsed, "missing_required": missing_required}
    if not made:            # in a form it reads, OpenAI's or LangChain's tool_calls: an Anthropic tool_use block isn't
        return _not_seen("found no tool calls it could read in this trace's model outputs")
    if evidence:
        return _result("gap", f"{len(evidence):,} of {plural(made, 'tool call')} {_verb(len(evidence), 'has', 'have')} "
                              "arguments that don't parse as JSON or leave out a required parameter", evidence,
                       **numbers)
    if not compared:
        return _not_seen(("the tool call couldn't" if made == 1 else f"none of the {made:,} tool calls could")
                         + " be compared with its tool's schema in the request", **numbers)
    return _result("met", f"{_all(made, 'tool call')} {_verb(made, 'has', 'have')} arguments that parse and carry "
                          f"{_verb(made, 'its', 'their')} required parameters ({compared:,} of {made:,} compared "
                          "with a schema)", **numbers)


@candidates("TD-11")
def reasoning_candidates(scope: str, traces: list[dict]) -> list[str]:
    """TD-11's candidates for the run to judge (ruling P17): from the tools offered where TD-11's scope applies, each
    tool with a parameter named for the model's thinking (thinking, thoughts, reasoning or chain_of_thought, by its
    whole name: toolfacts' `reasoning_params`) or whose description seems to ask for it (`reasoning_asks`). Neither
    decides the rule: a parameter named reasoning may ask for the short explanation the rule advises. Once per tool
    name and parameters, masked: "`<observation>` tools[<i>] <tool>: <parameter> (name), <parameter> (description)"."""
    found: dict[tuple, str] = {}
    for t in traces:
        if scope_reason(scope, t) is not None:
            continue
        keep = _sets_in_scope(scope, t)
        for s, tool_set in enumerate(_definitions(t).get("tool_sets") or []):
            if s not in keep:
                continue
            for i, facts in enumerate(tool_set.get("tools") or []):
                named = (facts or {}).get("reasoning_params") or []
                asks = (facts or {}).get("reasoning_asks") or []
                if not (named or asks):
                    continue
                said = ", ".join(
                    f"{_name(param)} (" + ", ".join(why for why, holds in (("name", param in named),
                                                                          ("description", param in asks)) if holds)
                    + ")" for param in facts["param_names"] if param in named or param in asks)
                found.setdefault((facts["name"], said),
                                 f"`{tool_set['observations'][0]}` tools[{i}] {_name(facts['name'])}: {said}")
    return list(found.values())
