"""The checks of a trace's model configuration (MC): how a Claude agent sets tool_choice from call to call, and
whether a fine-tuned OpenAI model calls several strict tools at once. They read each call's settings where the trace
keeps them: its request (an Anthropic-native input carries tool_choice and thinking) or its modelParameters, a value
written as JSON text read as JSON. A setting the trace doesn't show is never taken as on. See the package's docstring
for what every check holds to."""
from __future__ import annotations

import json
import re

from ..flags import plural
from ..load import Trace
from ..practices import Rule
from . import (_definitions, _ev, _input_dict, _lineage, _made_calls, _name, _named, _not_seen, _outputs, _result,
               _sets_in_scope, _verb, check, platform_of)

FORCING = ("any", "tool")                # tool_choice that forces a tool (OpenAI's required is any)
TOOL_NAME = re.compile(r"[A-Za-z0-9_.:-]{1,128}")   # a tool_choice written as a tool's name alone
FINE_TUNED = re.compile(r"(?:^|/)ft:", re.IGNORECASE)


def _value(value: object) -> object:
    """A setting as written: JSON text read as JSON, anything else as it is."""
    if isinstance(value, str) and value.strip()[:1] in ("{", "["):
        try:
            return json.loads(value)
        except (ValueError, RecursionError):
            return value
    return value


def _choice(value: object) -> tuple[str, str | None, bool] | None:
    """A tool_choice as (its kind: auto, none, any or tool; the tool it forces; whether it turns parallel calls off),
    from Anthropic's or OpenAI's form, or a tool's name alone as LangChain takes it; None for a form it can't read
    (text that is neither a keyword nor shaped like a tool's name, such as a Python dict written out)."""
    value = _value(value)
    if isinstance(value, str) and value.strip():
        low = value.strip().lower()
        if low in ("auto", "none", "any", "required"):
            return ("any" if low == "required" else low), None, False
        return ("tool", value.strip(), False) if TOOL_NAME.fullmatch(value.strip()) else None
    if not isinstance(value, dict):
        return None
    kind = str(value.get("type") or "").lower()
    function = value.get("function") if isinstance(value.get("function"), dict) else {}
    name = value.get("name") or function.get("name")
    off = value.get("disable_parallel_tool_use") is True
    if kind in ("auto", "none", "any"):
        return kind, None, off
    if kind == "required":
        return "any", None, off
    return ("tool", str(name), off) if kind in ("tool", "function") and name else None


def _thinking(value: object) -> bool | None:
    """Whether a thinking setting turns thinking on: True or False where it says, None where the trace can't tell."""
    value = _value(value)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return {"enabled": True, "adaptive": True, "disabled": False}.get(value.strip().lower())
    if isinstance(value, dict):
        kind = str(value.get("type") or "").lower()
        if kind in ("enabled", "adaptive", "disabled"):
            return kind != "disabled"
        budget = value.get("budget_tokens")
        if isinstance(budget, int | float) and not isinstance(budget, bool):
            return budget > 0
    return None


def _said(choice: tuple[str, str | None, bool]) -> str:
    kind, name, off = choice
    return (f"tool {_name(name)}" if kind == "tool" else kind) + (", parallel calls off" if off else "")


def _setting(trace: Trace, t: dict, request: dict, key: str) -> tuple[object, str, str | None, str | None]:
    """A call's setting `key`: (its value or None, and the observation, field and path where it is): the request's
    input first (what was sent), then the modelParameters of the GENERATION the call's usage is read from, or of the
    call itself."""
    node = trace.by_id.get(request["observation"])
    value = node.raw.get("input") if node is not None else None
    sent = _input_dict(value).get(key)
    if sent is not None:
        return sent, request["observation"], *(("input", key) if isinstance(value, dict) else (None, None))
    for observation in (request["usage"], request["outer"]):
        params = (trace.by_id[observation].raw.get("modelParameters") if observation in trace.by_id else None) or {}
        if isinstance(params, dict) and params.get(key) is not None:
            return params[key], observation, None, None
    return None, request["outer"], None, None


# ---- MC-05: tool_choice ----------------------------------------------------------------------------------------------

@check
def mc_tool_choice(trace: Trace, t: dict, rule: Rule) -> dict:
    """MC-05: a Claude model call that forces a tool (tool_choice any or tool) while thinking is on, or whose
    tool_choice differs from the previous call of the same agent (`_lineage`), is a gap. Only calls to a Claude model
    that offer tools are judged (a call naming no model, by its Anthropic-shaped tools). Thinking counts as on only
    where its setting says so. Where a call of the trace logs tool_choice, one that doesn't uses the default (auto);
    where none does, or none that it logs can be read, the rule is not seen."""
    lineage = _lineage(trace, t)
    if lineage is None:
        return _not_seen("the trace's model calls can't be read again")
    requests, pairs = lineage
    shaped = _sets_in_scope(rule.scope, t)
    claude = [request for request in requests if request["tool_set"] is not None and (
        platform_of(request["model"]) == "Claude API"
        or (not _named(request["model"]) and request["tool_set"] in shaped))]
    settings = {request["index"]: _setting(trace, t, request, "tool_choice") for request in claude}
    if not any(value is not None for value, *_ in settings.values()):
        return _not_seen("no Claude model call in this trace logs tool_choice")
    choices = {index: ("auto", None, False) if value is None else _choice(value)
               for index, (value, *_) in settings.items()}
    calls = [request for request in claude if choices[request["index"]] is not None]
    if not calls:
        return _not_seen("the tool_choice the Claude model calls log can't be read")
    evidence, broken = [], set()
    for request in calls:
        index, choice = request["index"], choices[request["index"]]
        _, observation, field, path = settings[index]
        said = []
        if choice[0] in FORCING and _thinking(_setting(trace, t, request, "thinking")[0]) is True:
            said.append(f"forces a tool ({choice[0] if choice[0] == 'any' else _name(choice[1])}) with thinking on")
        before = pairs.get(index)
        if before in choices and choices[before] is not None and choices[before] != choice:
            said.append(f"after `{requests[before]['observation']}`: tool_choice {_said(choice)}, where it was "
                        f"{_said(choices[before])}")
        if said:
            broken.add(index)
            evidence += [_ev(observation, detail, field, path) for detail in said]
    numbers = {"calls": len(calls), "broken": len(broken)}
    if broken:
        return _result("gap", f"{len(broken):,} of {plural(len(calls), 'Claude model call')} "
                              f"{_verb(len(broken), 'forces', 'force')} a tool with thinking on, or "
                              f"{_verb(len(broken), 'changes', 'change')} tool_choice from the previous call of the "
                              "same agent", evidence, **numbers)
    return _result("met", "no Claude model call forces a tool with thinking on, or changes tool_choice from the "
                          f"previous call of the same agent ({plural(len(calls), 'call')})", **numbers)


# ---- MC-06: parallel calls on a fine-tuned model with strict tools ---------------------------------------------------

@check
def mc_parallel_strict(trace: Trace, t: dict, rule: Rule) -> dict:
    """MC-06: a fine-tuned OpenAI model (an ft: model id) whose output holds two or more calls to tools marked strict
    is a gap. Strict is read from the tools the same request offered; a call to a tool the engine can't read, or not
    marked strict, isn't counted."""
    d = _definitions(t)
    rows, outputs = d.get("calls") or [], _outputs(trace)
    if len(rows) != len(outputs):
        return _not_seen("the trace's model calls can't be read again")
    tuned = [(row, output) for row, output in zip(rows, outputs, strict=True)
             if platform_of(row.get("model")) == "OpenAI API" and FINE_TUNED.search(row.get("model") or "")]
    if not tuned:
        return _not_seen("no fine-tuned OpenAI model (an ft: model id) in this trace")
    judged = []
    for row, (observation, out) in tuned:
        tools = d["tool_sets"][row["tool_set"]]["tools"] if row.get("tool_set") is not None else []
        strict = {facts["name"] for facts in tools if facts and facts["strict"]}
        if strict:
            where, calls = _made_calls(out)
            judged.append((observation, where, sum(name in strict for _, name, _, _ in calls)))
    if not judged:
        return _not_seen("no fine-tuned model in this trace is offered tools marked strict")
    over = [(observation, where, count) for observation, where, count in judged if count >= 2]
    numbers = {"outputs": len(judged), "over": len(over)}
    if over:
        return _result(
            "gap", f"{len(over):,} of {plural(len(judged), 'output')} of a fine-tuned model "
                   f"{_verb(len(over), 'calls', 'call')} two or more tools marked strict (up to "
                   f"{max(count for *_, count in over):,})",
            [_ev(observation, f"{count:,} calls to tools marked strict in one output", "output" if where is not None
                 else None, where) for observation, where, count in over], **numbers)
    return _result("met", f"no output of a fine-tuned model calls more than one tool marked strict "
                          f"({plural(len(judged), 'output')})", **numbers)
