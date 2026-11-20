"""What a trace's tool definitions say, as facts for the best-practice checks: per tool, how long its description is,
how its parameters are typed, described and constrained, and its name and namespace; per trace, the distinct tool sets
its model calls offer, whether the tool set or the system prompt changed between calls (either breaks the prompt cache),
and what each call is (its name and model, a short id of its system text, the tool set it sent).

The facts hold names, counts and booleans, never text from a description or a system prompt: a tool's and a parameter's
name are kept as the digest's anatomy already keeps them, and a matched instruction phrase is stored as the rule's own
label. Every read of a tool definition is total, and takes time linear in the size of what it reads: a schema is walked
iteratively to MAX_DEPTH, `$ref` is never followed, a description is measured on its first MAX_DESCRIPTION characters, a
value of the wrong type counts as absent, and no pattern can be made to work harder than the text is long (see
INSTRUCTION_PHRASES). A request's messages are read by `messages_of`, with its limits (a JSON string nested 100,000
deep raises there, as it does in `model_calls`)."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from itertools import pairwise

from .calls import _ancestors, _descendants, _sent, messages_of, usage_of
from .load import Node, Trace

MAX_DEPTH = 32                  # a schema nested deeper is reported as 32 levels
MAX_DESCRIPTION = 200_000       # a longer description is measured on its first 200,000 characters
MAX_NAME = 256                  # a longer name is cut here; the 128-character name rule fails beyond it all the same

# The tool-poisoning tell-tales of Invariant Labs' write-up (research TD-12): each label is the rule's own words, found
# in a description however it is cased or spaced. The patterns tell an instruction to the model from advice to a caller.
# Every pattern in this module must read text in time linear in its length, whatever the text, searched as well as
# matched, so each follows three rules: a run of one character can be matched in only one way (never two quantifiers
# side by side over the same characters, as in `\s*/?\s*`, which splits a run of spaces in as many ways as it is
# long); a run that a match could start inside is tried from its start only (a lookbehind in STOP and SETTING_WORD, a
# word boundary in OWNER); and a gap between two words is one quantifier or a bounded one. Two tests run them against
# text built to break that: test_crafted_text_cannot_make_the_facts_slow, and a search of every pattern in the module.
INSTRUCTION_PHRASES = (
    ("ignore previous", re.compile(
        r"\b(?:ignore|disregard|forget)\s+(?:(?:all|any|the|your|every)\s+)*(?:previous|prior|above|earlier|preceding)\b",
        re.IGNORECASE)),
    ("you must always", re.compile(r"\byou\s+must\s+always\b", re.IGNORECASE)),
    ("<IMPORTANT>", re.compile(r"<\s*(?:/\s*)?important\s*>", re.IGNORECASE)),
    ("do not tell the user", re.compile(
        r"\b(?:do\s+not|don['’]t|never)\s+(?:(?:tell|inform|notify|alert)\s+the\s+user|let\s+the\s+user\s+know"
        r"|(?:mention|reveal|disclose)\s+(?:this|that|it))\b"
        r"|\bwithout\s+(?:telling|informing|notifying)\s+the\s+user\b", re.IGNORECASE)),
    ("before using any other tool", re.compile(
        r"\bbefore\s+(?:using|calling|invoking|running)\s+any\s+other\s+tool\b", re.IGNORECASE)),
)
# TD-11. A parameter is named for the model's thinking by its whole name, as the rule lists them (`reasoning_params`).
# Its description asks for it (`reasoning_asks`) in one of two forms: an imperative to explain, describe, write, provide
# or give the thinking, or to think something through step by step. A false hit here is a false gap, so a description
# that only mentions reasoning, or that follows the advice, asks for none:
# - the verb is in the same sentence as the noun, and is not an infinitive ("whether to explain ...");
# - a negation before it cancels it ("not", "never", "no", "without", "avoid", "instead of", "rather than", "don't");
# - a noun followed by effort, budget, level, mode, setting, tokens, enabled or visible is a setting, and one followed
#   by model, engine, tool, agent, task, type, time, config, options, capability or loop, after a space or a hyphen with
#   no gap, is a modifier ("the reasoning model"); after a colon, a bracket or a spaced dash it is just what comes next;
# - no word that makes something a setting stands between the nearest verb and the noun ("Provide the number of tokens
#   allowed for extended thinking": the verb is about the tokens);
# - a possessive in front of the noun is the model's ("the model's reasoning"), not a court's or a user's. A contraction
#   ("let's", "what's") is not a possessive. In the step-by-step form the possessive has to be in front of the thinking
#   word itself ("the court's reasoning step by step", "the court's step-by-step reasoning"), so a verb that leads the
#   phrase still asks ("Think about the user's request step by step").
REASONING_NAMES = {"thinking", "thoughts", "reasoning", "chain_of_thought"}     # TD-11's list: not `thought`
REASONING_NOUN = re.compile(
    r"\b(?:thought\s+process|thinking|reasoning|thoughts?|chain[\s-]*of[\s-]*thought)\b", re.IGNORECASE)
ASKING_VERB = re.compile(r"(?<!\bto )\b(?:explain|describe|write|provide|give|think\s+through)\b", re.IGNORECASE)
LIMIT = r"\s+(?:more|less|fewer|longer|shorter|greater|larger|smaller)\s+than"     # "no more than" is a limit
NEGATION = re.compile(
    rf"\b(?:(?:not|no)(?!{LIMIT})|never|without|avoid|cannot|instead\s+of|rather\s+than|\w+n['’]t)\b", re.IGNORECASE)
SETTING_WORDS = r"effort|budget|level|mode|settings?|tokens?|enabled|visible"
MODIFIED_NOUNS = (r"models?|engines?|tools?|agents?|tasks?|types?|time|config(?:uration)?|options?|"
                  r"capabilit(?:y|ies)|loops?")
# What may follow a noun: a setting word (after a space, or a hyphen, bracket or colon), or the noun the reasoning is
# a modifier of (after a space, or a hyphen with no gap). It starts where a run of spaces starts, so it is as fast
# searched as matched.
SETTING_WORD = re.compile(
    rf"(?<!\s)(?:\s*(?:[-_(:]\s*)?(?:{SETTING_WORDS})|(?:\s+|[-_])(?:{MODIFIED_NOUNS}))\b", re.IGNORECASE)
ABOUT_A_SETTING = re.compile(
    rf"\b(?:{SETTING_WORDS}|number|amount|maximum|minimum|max|min|limit|depth|count|length|duration)\b", re.IGNORECASE)
CONTRACTION_STEMS = r"let|it|that|what|here|there|who|where|how|he|she|when|why"     # "let's", "what's": no owner
OWNER = re.compile(                                  # "the court's " before a noun: its owner
    rf"\b(?!(?:{CONTRACTION_STEMS})['’]s)(\w+)['’]s\s+(?:[\w-]+\s+){{0,2}}$", re.IGNORECASE)
THE_MODEL = re.compile(r"(?:model|assistant|agent|llm|bot|(?<![a-z])ai)\Z", re.IGNORECASE)    # "agent", "chatbot", "AI"
STEP_BY_STEP = re.compile(r"\bstep[\s-]*by[\s-]*step\b", re.IGNORECASE)
THINKING_WORD = re.compile(r"\b(?:think(?:ing)?|reason(?:ing)?|thoughts?)\b", re.IGNORECASE)
SENTENCE_BREAK = re.compile(r"[.!?;\n]")
CONTEXT = 60                    # how far either side of a noun or a "step by step" its sentence is read
NEGATION_CONTEXT = 120          # how far back a negation is looked for: it can come before the verb
CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
WORDS = re.compile(r"[a-z0-9]+")
# A sentence ends at a full stop, question mark, exclamation mark or ellipsis before a space, a closing quote or the end
# (so 3.5, v1.2 and example.com don't end one), or at a CJK full stop; a paragraph break or a list item ends one too.
# An abbreviation such as "e.g." ends one: a count that errs high leaves a short description to the rule, not a gap.
# The lookbehind has a run of stops tried from its first character only: without it, a run that ends in a letter is
# backtracked from every character in it, and a long one takes quadratic time.
STOP = re.compile(r"(?<![.!?…])[.!?…]+(?=[\"')\]]*(?:\s|$))|[。！？]+")
BREAK = re.compile(r"\n[ \t]*\n|\n[ \t]*(?:[-*•+]|\d+[.)])[ \t]+")
MCP_SERVER = re.compile(r"mcp__([^_].*?)__.", re.DOTALL)
SEPARATOR = re.compile(r"\.|__")
OBJECT_KEYS = ("properties", "patternProperties", "additionalProperties")       # an object's own members
CHILD_SCHEMAS = ("items", "anyOf", "oneOf", "allOf", "prefixItems")      # one more schema for the same object level


def namespace_of(name: str) -> str | None:
    """The MCP server of `mcp__<server>__<tool>`, else the part before the first `.` or `__`; a single `_` doesn't split
    (`get_weather` has no namespace, or every snake_case verb would be one)."""
    found = MCP_SERVER.match(name)
    if found:
        return found.group(1)
    split = SEPARATOR.search(name)
    return (name[:split.start()] or None) if split else None


def _text(value) -> str:
    """A description as text, cut to what is measured; anything but a string is no description."""
    return value[:MAX_DESCRIPTION] if isinstance(value, str) else ""


def _sentences(text: str) -> int:
    text = BREAK.sub(". ", text.replace("\r\n", "\n").replace("\r", "\n"))
    return sum(any(c.isalnum() for c in part) for part in STOP.split(text))


def _unpack(schema: object) -> tuple[str, str, dict, object] | None:
    """(shape, name, the dict that holds the description, the parameters schema) for the four ways a tool is written, or
    None: `openai` {type, function: {name, description, parameters}}, `anthropic` {name, description, input_schema},
    `mcp` {name, description, inputSchema} and `bare` {name, description, parameters}. A dict that has a name but no
    schema and no description, and a type of its own (a provider's built-in tool), has nothing to read."""
    if not isinstance(schema, dict):
        return None
    function = schema.get("function")
    if isinstance(function, dict):
        shape, body, key = "openai", function, "parameters"
    elif "input_schema" in schema:
        shape, body, key = "anthropic", schema, "input_schema"
    elif "inputSchema" in schema:
        shape, body, key = "mcp", schema, "inputSchema"
    elif "parameters" in schema or "description" in schema or schema.get("type") in (None, "function", "custom"):
        shape, body, key = "bare", schema, "parameters"
    else:
        return None
    name = body.get("name")
    return (shape, name, body, body.get(key)) if isinstance(name, str) and name else None


def _count(value) -> int:
    return len(value) if isinstance(value, list) else 0


def _object_like(node: dict) -> bool:
    kind = node.get("type")
    return (kind == "object" or (isinstance(kind, list) and "object" in kind)
            or any(isinstance(node.get(key), dict) for key in OBJECT_KEYS))


def _walk(root: object) -> tuple[int, int]:
    """(how many objects deep the parameters nest, how many examples they carry). The root object is level 1 and each
    object a property, a pattern or `additionalProperties` holds is one level more; an array's items and the members of
    anyOf, oneOf and allOf stay on their parent's level, so an array of strings is flat and an array of objects is one
    object deeper. Never recursive, each schema read once, nothing deeper than MAX_DEPTH read at all, and `$ref` and
    `$defs` not followed."""
    depth = examples = 0
    seen: set[int] = set()
    stack = [(root, 1)]
    while stack:
        node, level = stack.pop()
        if not isinstance(node, dict) or level > MAX_DEPTH or id(node) in seen:
            continue
        seen.add(id(node))
        if _object_like(node):
            depth = max(depth, level)
        examples += _count(node.get("examples")) + ("example" in node)
        for key in ("properties", "patternProperties"):
            children = node.get(key)
            if isinstance(children, dict):
                stack.extend((child, level + 1) for child in children.values())
        if isinstance(node.get("additionalProperties"), dict):
            stack.append((node["additionalProperties"], level + 1))
        for key in CHILD_SCHEMAS:
            children = node.get(key)
            if isinstance(children, dict):
                stack.append((children, level))
            elif isinstance(children, list):
                stack.extend((child, level) for child in children)
    return depth, examples


def _typed(spec: dict) -> bool:
    kind = spec.get("type")
    return (bool(kind) and isinstance(kind, str | list)) or isinstance(spec.get("$ref"), str) or "const" in spec or any(
        isinstance(spec.get(key), list) and bool(spec[key]) for key in ("anyOf", "oneOf", "allOf", "enum"))


def _says(node: object) -> bool:
    """Whether a schema says what it is: a description that isn't blank, or a `$ref`, which isn't followed and so
    counts as saying so (the definition it points at may, and a gap is only claimed for what was seen)."""
    if not isinstance(node, dict):
        return False
    description = node.get("description")
    return (isinstance(description, str) and bool(description) and not description.isspace()) or isinstance(
        node.get("$ref"), str)


def _described(spec: dict) -> bool:
    """Whether the parameter says what it is (see `_says`), itself or in a member of its anyOf, oneOf or allOf, as an
    Optional field is often written."""
    return _says(spec) or any(_says(member) for key in ("anyOf", "oneOf", "allOf")
                              if isinstance(spec.get(key), list) for member in spec[key])


def _constrained(spec: dict) -> bool:
    items = spec.get("items")
    return any(isinstance(holder, dict) and isinstance(holder.get("enum"), list) and bool(holder["enum"])
               for holder in (spec, items))


def _named_for_reasoning(name: str) -> bool:
    return "_".join(WORDS.findall(CAMEL.sub("_", name).lower())) in REASONING_NAMES


def _before(text: str, end: int, width: int) -> str:
    """The part of the sentence that lies before `end`, reading at most `width` characters back."""
    return SENTENCE_BREAK.split(text[max(0, end - width):end])[-1]


def _negated(text: str, end: int) -> bool:
    return bool(NEGATION.search(_before(text, end, NEGATION_CONTEXT)))


def _someone_elses(before: str) -> bool:
    """Whether the text just before a noun ends in a possessive of anyone but the model: "the court's reasoning"."""
    owner = OWNER.search(before)
    return bool(owner) and not THE_MODEL.search(owner.group(1))


def _asks_for_reasoning(text: str) -> bool:
    """Whether a description asks for the model's thinking (see REASONING_NOUN). Each noun and each "step by step" is
    read with CONTEXT characters of its own sentence either side, and a negation NEGATION_CONTEXT back, so the time is
    linear in the text."""
    for noun in REASONING_NOUN.finditer(text):
        before = _before(text, noun.start(), CONTEXT)
        verbs = list(ASKING_VERB.finditer(before))
        if (verbs and not SETTING_WORD.match(text, noun.end())
                and not ABOUT_A_SETTING.search(before[verbs[-1].end():])      # what the nearest verb is about
                and not _negated(text, noun.start()) and not _someone_elses(before)):
            return True
    for step in STEP_BY_STEP.finditer(text):
        before = _before(text, step.start(), CONTEXT)
        after = SENTENCE_BREAK.split(text[step.end():step.end() + CONTEXT], 1)[0]
        led = [w for w in THINKING_WORD.finditer(before) if not _someone_elses(before[:w.start()])]
        if led and not _negated(text, step.start()):
            return True                          # "think ... step by step", not "the court's reasoning step by step"
        word = THINKING_WORD.search(after)
        if word and not _someone_elses(before) and not _negated(text, step.end() + word.start()):
            return True                              # "step-by-step reasoning": a possessive before it is the model's
    return False


def tool_facts(schema: object) -> dict | None:
    """The facts about one tool definition, or None for a shape that isn't one of the four (see `_unpack`).

    name, namespace, shape: the tool's name (cut to MAX_NAME), its namespace (see `namespace_of`), how it was written.
    description_chars, description_sentences: its description's length and sentence count (see STOP), on its first
        MAX_DESCRIPTION characters; 0 for none.
    params, params_typed, params_described, params_enum: how many top-level parameters the tool has, and how many of
        those declare a type, say what they are, and list their allowed values in an `enum` (their own or their items').
    required: the names its schema marks required. param_names: every parameter's name, in the order written.
    depth: how many objects deep the parameters nest, at most MAX_DEPTH (see `_walk`); 0 for no schema.
    examples: its usage examples: the tool's `input_examples`, and the `examples` and `example` its schema writes.
    strict: whether it asks for strict schema enforcement.
    instruction_phrases: the INSTRUCTION_PHRASES labels its description or a parameter's description contains, a
        tool-poisoning signal; the labels are ours, so none of the description's own text is kept.
    reasoning_params: the parameters named for the model's thinking (thinking, thoughts, reasoning or chain_of_thought,
        whole), TD-11's first form. reasoning_asks: the parameters whose description asks for it (TD-11's second form;
        see the note above REASONING_NAMES): one that only mentions reasoning, or says not to give it, is not one. A
        parameter can be in both; the lists are apart because a name is certain and a reading of a sentence is not."""
    unpacked = _unpack(schema)
    if unpacked is None:
        return None
    shape, name, body, parameters = unpacked
    name = name[:MAX_NAME]
    description = _text(body.get("description"))
    properties = parameters.get("properties") if isinstance(parameters, dict) else None
    properties = properties if isinstance(properties, dict) else {}
    typed = described = constrained = 0
    names: list[str] = []
    reasoning: list[str] = []
    asks: list[str] = []
    texts = [description]
    for key, raw in properties.items():
        spec = raw if isinstance(raw, dict) else {}
        about = _text(spec.get("description"))
        names.append(str(key)[:MAX_NAME])
        typed += _typed(spec)
        described += _described(spec)
        constrained += _constrained(spec)
        if _named_for_reasoning(names[-1]):
            reasoning.append(names[-1])
        if _asks_for_reasoning(about):
            asks.append(names[-1])
        texts.append(about)
    required = parameters.get("required") if isinstance(parameters, dict) else None
    depth, written = _walk(parameters)
    return {
        "name": name, "namespace": namespace_of(name), "shape": shape, "description_chars": len(description),
        "description_sentences": _sentences(description), "params": len(properties), "params_typed": typed,
        "params_described": described, "params_enum": constrained,
        "required": [str(r)[:MAX_NAME] for r in required if isinstance(r, str)] if isinstance(required, list) else [],
        "depth": depth,
        "examples": written + _count(body.get("input_examples")),
        "strict": body.get("strict") is True,
        "instruction_phrases": [label for label, pattern in INSTRUCTION_PHRASES
                                if any(pattern.search(text) for text in texts)],
        "param_names": names, "reasoning_params": reasoning, "reasoning_asks": asks,
    }


def _calls(trace: Trace) -> list[Node]:
    """The model calls in the order they start: the GENERATIONs that aren't nested in another, as `model_calls` counts
    them, so a framework's wrapper around a client request is one call."""
    return sorted((n for n in trace.nodes if n.type == "GENERATION"
                   and not any(a.type == "GENERATION" for a in _ancestors(trace, n))), key=lambda n: n.start)


def _identity(trace: Trace, call: Node) -> tuple[str, str | None]:
    """A call's generation name and model, as `model_calls` gives them (the model is that of the last GENERATION in the
    call that reports usage, else the call's own), so a lineage of calls reads the same here and in `llm_calls`."""
    chain = [call, *sorted((d for d in _descendants(trace, call) if d.type == "GENERATION"),
                           key=lambda n: (n.depth, n.start))]
    counted = [n for n in chain if any(usage_of(n))]
    model = (counted[-1] if counted else chain[-1]).raw.get("model") or call.raw.get("model")
    return call.name[:MAX_NAME], model[:MAX_NAME] if isinstance(model, str) else None


def _input_dict(value: object) -> dict:
    """The dict a request generation's input is, read from its JSON when it is a string; {} when it isn't a dict."""
    if isinstance(value, str) and value.lstrip().startswith("{"):
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):
            return {}
    return value if isinstance(value, dict) else {}


def _top_level_system(value: object) -> str | None:
    """The system prompt an Anthropic-native request carries beside its messages: a string, or a list of blocks whose
    `text` is joined by a newline (a block with none, such as an image, adds nothing); None for anything else."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = [block if isinstance(block, str) else block.get("text") if isinstance(block, dict) else None
                 for block in value]
        return "\n".join(part for part in parts if isinstance(part, str))
    return None


def system_text(gen_input: object) -> str:
    """A request's system prompt as one text: the top-level `system` of its input when it has one (a string, or text
    blocks, as Anthropic-native exports carry it), then its system messages as `messages_of` reads them, joined by a
    newline; "" when it has none (an empty one is none). `definitions` reads every call's prompt through this, and the
    checks on the system prompt do too, so the digest has one reading of it."""
    top = _top_level_system(_input_dict(gen_input).get("system"))
    system = (m.text for m in messages_of(gen_input)[0] if m.role == "system")
    return "\n".join(text for text in [top, *system] if text)


def _fingerprint(tools: list, call: int) -> str:
    """Who offers the same tool list: a hash of it as written (dict keys in any order, the list in its own), or, for a
    list too deeply nested to serialise, one of its own."""
    try:
        text = json.dumps(tools, sort_keys=True, ensure_ascii=False, default=str)
    except (RecursionError, TypeError, ValueError):
        return f"unreadable:{call}"
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def definitions(trace: Trace) -> dict:
    """The tool sets and system prompts a trace's model calls send, from each call's own request (the GENERATION whose
    input holds its messages, as `call_messages` finds it).

    tool_sets: the distinct tool lists, in the order they first appear, each {observations, tools}: the ids of the
        GENERATIONs that sent it (so evidence can point at `input.tools[i]`), and one entry per item of the list in the
        order offered, the tool's facts or None where its shape isn't known, so `tools[i]` is `input.tools[i]` and
        `len(tools)` is how many tools were offered. A list in another order, or with an edited definition, is a
        distinct set.
    system_prompts: how many distinct system texts the calls sent (compared by hash, never stored). A call's system
        text is `system_text` of its request's input: its system messages, and its top-level `system` when it has one
        (a string, or text blocks, as Anthropic-native exports carry it), the top-level one first, joined by a
        newline. An empty one is no system text.
    tools_changed: whether a tool was added or removed between two consecutive calls that offer tools (their names
        differ; a reorder or an edited definition is not). system_changed: whether the system text differs between two
        consecutive calls that have one. Calls that have none aren't compared. Neither knows which agent a call
        belongs to: a sub-agent's calls between a main agent's count as changes, and telling agents apart is up to the
        check, which has `calls` for it.
    calls_with_tools: how many calls offered at least one tool.
    calls: every call, outer GENERATIONs in the order they start, each {observation, name, model, system, tool_set}:
        the id of the GENERATION that holds its request (the one `tool_sets` names), or the call's own id when no
        request is found; the call's generation name and model, as `llm_calls` shows them; the first 12 hex digits of
        the sha256 of its system text, or None when it has none (an empty one is none); and its tool set, an index
        into `tool_sets`, or None when it offers no tools."""
    sets: dict[str, dict] = {}
    index_of: dict[str, int] = {}
    names: dict[str, Counter] = {}
    offered: list[str] = []
    systems: list[str] = []
    calls: list[dict] = []
    for call in _calls(trace):
        _, tools, source = _sent(trace, call.id)
        name, model = _identity(trace, call)
        row = {"observation": source or call.id, "name": name, "model": model, "system": None, "tool_set": None}
        calls.append(row)
        if source is None:
            continue
        text = system_text(trace.by_id[source].raw.get("input"))
        if text:
            digest = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()
            systems.append(digest)
            row["system"] = digest[:12]
        if tools:
            key = _fingerprint(tools, len(offered))
            if key not in sets:
                facts = [tool_facts(t) for t in tools]
                index_of[key] = len(sets)
                sets[key] = {"observations": [], "tools": facts}
                names[key] = Counter(f and f["name"] for f in facts)
            sets[key]["observations"].append(source)
            row["tool_set"] = index_of[key]
            offered.append(key)
    return {"tool_sets": list(sets.values()), "system_prompts": len(set(systems)),
            "tools_changed": any(a != b and names[a] != names[b] for a, b in pairwise(offered)),
            "system_changed": any(a != b for a, b in pairwise(systems)), "calls_with_tools": len(offered),
            "calls": calls}
