"""A review's suggested revisions: analysis.yaml's `revisions` block. Each fixes a finding by suggesting one tool's
whole definition (`tool`), a few lines of a prompt or a message (`passage`), or a structure where a rewrite isn't
feasible (`outline`), to be read beside the exact text it would replace. `check` holds each one to the traces:

- `at` names a span of the review's traces as digest.md writes it (a trace's label, an observation's full id), its field
  (input or output) and a path in `show --path` syntax, and is read as `show` reads it: the trace files review.json
  lists, each while it holds the bytes digested, the traces it selects, the first observation with that id in the
  trace;
- a passage's `current` is the text at `at` as `show` prints it, masked, copied word for word: at most 40 lines, lying
  within the first 20,000 characters of its string, where the report and `show` stop; a string masked whole as
  <secret> (a credential beside its key) is no passage, and neither is a `current` that, masked on its own as the
  report shows it, reads <secret> (one that ends inside an open quoted credential);
- a tool revision names a tool of the list at `at`, in any of the shapes the engine reads (toolfacts._unpack), and its
  `suggested` is that tool's whole definition as JSON, in the same shape; `why` names what it renames, removes or adds.
  The report shows both definitions cut down to what a revision changes, its name, description and parameters
  (tool_shown), the trace's laid out and then masked whole, as `show` masks the dump of a value (_tool_text), and
  `check` holds the suggestion as the report shows it, decoded, as well as written;
- sizes: at most 8 revisions; a suggestion at most twice what it revises plus 2,000 characters (a passage's current, a
  tool's definition), an outline at most 60 lines and 4,000 characters;
- links: a passage's `current`, verified, is the trace's own text and isn't held to the link rule; an address in
  `suggested` passes when the masked text at `at`, as the report shows it, holds it whole, as a browser takes it (the
  customer's own, carried over as it stands, not a host or a path cut from a longer one), and any other is held to the
  rule as everywhere else (check.off_list).

`check` holds every string of a revision to the rules on personal data and the account's people, as it holds every
other field, and leaves `current` and `suggested` out of the rules for prose (placeholders, measured numbers): they are
text as it stands, never filled. A message here names ids, paths, tool and parameter names and sizes, never a trace's
text."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .check import _article, _as_url, _cited, addresses, off_list, url_ish
from .load import _not_json
from .privacy import find, hidden_by_the_dump, mask, mask_value, masked_dump, strings
from .review import TraceChanged, load_review
from .show import walk_keyed
from .toolfacts import _unpack

KINDS = ("tool", "passage", "outline")
KIND_WORDS = {"tool": "tool definition", "passage": "passage", "outline": "outline"}    # as the report and summary say
FIELDS = ("input", "output")
KEYS = ("id", "kind", "finding", "practices", "at", "current", "suggested", "why")
AT_KEYS = ("trace", "observation", "field", "path", "tool")
REVISION_ID = re.compile(r"V[1-9]\d*")
NUMBERED = re.compile(r"(.*)#([0-9]+)")
MAX_REVISIONS = 8
MAX_CURRENT_LINES = 40
MAX_OUTLINE_LINES = 60
MAX_OUTLINE_CHARS = 4_000       # sixty lines of any length would hold a whole prompt's rewrite
SLACK = 2_000           # a suggestion may run to twice what it revises, and this many characters more
# Where the report cuts a string of the text a revision replaces, in UTF-16 code units, never fewer than the characters
# `show --max` counts. A passage lies within it.
REACH = 20_000
SHAPES = {"openai": "{type, function: {name, description, parameters}}",
          "anthropic": "{name, description, input_schema}",
          "mcp": "{name, description, inputSchema}",
          "bare": "{name, description, parameters}"}
# What a tool revision changes of a definition, by its shape (SHAPES), in the order the report lays it out: the rest of
# a definition (a token, a header, an address, any other key) is never shown.
SHOWN = {"openai": ("name", "description", "parameters"), "anthropic": ("name", "description", "input_schema"),
         "mcp": ("name", "description", "inputSchema"), "bare": ("name", "description", "parameters")}
DECODED = "the decoded text, as the report shows it, holds "


# ---- the review's traces, read as `show` reads them ------------------------------------------------------------------

def key_of_label(label: str) -> tuple[str, int]:
    """The trace a digest label names, as (file stem, n-th trace from 1): `stem#n` is one of a file's several traces,
    `stem` a file's only one (digest.build labels them so)."""
    numbered = NUMBERED.fullmatch(label)
    return (numbered.group(1), int(numbered.group(2))) if numbered else (label, 1)


class _Traces:
    """The traces a review covers, as the `show` command reads them: the trace files the review folder's review.json
    lists, and the traces it selects (review.load_review), every one where it selects none. Each file is read once,
    and only while it holds the bytes digested (review.Review.load)."""

    def __init__(self, run_dir: Path) -> None:
        self.review = load_review(run_dir)
        self.files = {path.stem: path for path in self.review.files}
        self.selection = None if self.review.select is None else set(self.review.select)
        self._read: dict[str, list[dict]] = {}

    def observation(self, label: str, observation: str) -> dict:
        """The first observation with this id in the trace the label names, as `show` finds an exact id
        (show.find_observation); a KeyError saying what to do where there is none, and a TraceChanged where the trace's
        file changed since it was digested."""
        stem, n = key_of_label(label)
        path = self.files.get(stem)
        if path is None or (self.selection is not None and (stem, n) not in self.selection):
            raise KeyError(f"trace {label} isn't one this review covers")
        if not path.is_file():
            raise KeyError(f"trace {label}'s file isn't there any more: {path}")
        if stem not in self._read:
            self._read[stem] = self.review.load(path)
        traces = self._read[stem]
        if n > len(traces):
            raise KeyError(f"trace {label} isn't in its file any more")
        for found in traces[n - 1]["observations"]:
            if str(found.get("id", "")) == observation:
                return found
        raise KeyError(f"no observation {observation!r} in trace {label}: give its full id, as digest.md lists it")


def _value_at(traces: _Traces, at: dict) -> tuple[object, str | None]:
    """The raw value at a read `at` (see _at), walked as `show` walks it (the observation's field, then the path), and
    the mapping key it sits under, beside which a string is masked (show.walk_keyed)."""
    found = traces.observation(at["trace"], at["observation"])
    try:
        return walk_keyed(found.get(at["field"]), at["path"])
    except KeyError as exc:
        raise KeyError(f"{exc.args[0]} in the {at['field']} of {at['observation']}: copy the path you read with "
                       "`show --path`") from None


def _named_tool(value, name: str) -> dict | None:
    """The first definition in the tool list `value`, in any shape toolfacts reads, that `show` prints as named
    `name`."""
    if not isinstance(value, list):
        return None
    for definition in value:
        unpacked = _unpack(definition)
        if unpacked and mask_value(unpacked[1], "name") == name:
            return definition
    return None


def projection(definition) -> dict | None:
    """What a tool revision changes of a tool's definition: its name, description and parameter schema, in the shape
    the trace writes it in (SHAPES, SHOWN). Every other key is left out, and with it anything `mask` misses there.
    `definition` is a definition, or its JSON (a suggestion), decoded here. None where it isn't one tool's definition in
    a shape the engine reads."""
    try:
        if isinstance(definition, str):
            definition = json.loads(definition, parse_constant=_not_json)
        unpacked = _unpack(definition)
    except (ValueError, RecursionError):
        return None
    if unpacked is None:
        return None
    shape, _, body, _ = unpacked
    kept = {key: body[key] for key in SHOWN[shape] if key in body}
    if shape == "openai":
        kept = ({"type": definition["type"]} if "type" in definition else {}) | {"function": kept}
    return kept


def tool_shown(definition) -> str | None:
    """A tool's definition as a tool revision shows it, in both of the report's columns, and as `check` holds a
    suggestion: what a revision changes (projection), laid out as `show` lays out a value, indented JSON, one key a
    line, so that only the lines that change are marked. The trace's own is masked as laid out (_tool_text). None where
    `definition` isn't one tool's definition in a shape the engine reads."""
    kept = projection(definition)
    try:
        return None if kept is None else json.dumps(kept, ensure_ascii=False, indent=1)
    except (ValueError, RecursionError):
        return None


# ---- masked as `show` masks, cut where the report cuts ---------------------------------------------------------------

def _units(text: str) -> int:
    """How long `text` is as REACH counts it: in UTF-16 code units."""
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


def _unit(units: bytes, at: int) -> int:
    return int.from_bytes(units[at:at + 2], "little")


def _cut(text: str) -> str:
    """`text` as the report cuts the text a revision replaces: its first REACH UTF-16 code units, one fewer where the
    cut would split a surrogate pair."""
    if len(text) <= REACH // 2:
        return text
    units = text.encode("utf-16-le", "surrogatepass")
    end = 2 * REACH
    if len(units) <= end:
        return text
    if 0xD800 <= _unit(units, end - 2) <= 0xDBFF and 0xDC00 <= _unit(units, end) <= 0xDFFF:
        end -= 2
    return units[:end].decode("utf-16-le", "surrogatepass")


def _cut_lines(text: str) -> str:
    """A value laid out as `show` prints it, each line cut as _cut cuts a string: the layout writes each string of the
    value on a line of its own."""
    return "\n".join(_cut(line) for line in text.split("\n"))


def _shown(value, key: str | None = None) -> str:
    """The text the report shows of the value at a revision's `at`, and holds a suggestion's links to: what `show`
    prints of it (privacy.shown: a string masked beside the key it sits under, anything else its JSON dump masked
    whole), cut where the report cuts it (a string at REACH, a dump's every line)."""
    if isinstance(value, str):
        return _cut(mask_value(value, key))
    return _cut_lines(masked_dump(value, key))


def _tool_text(definition) -> str | None:
    """A trace's tool definition as a tool revision shows it now, and as `check` holds the suggestion's links to it:
    what a revision changes (projection), laid out as tool_shown lays out a suggestion, masked whole as `show` masks
    the dump of a value (privacy.masked_dump), so that what `mask` finds across its strings (a private key one line a
    string, a credential's schema values) is masked as one; cut where the report cuts it. None where it isn't one
    tool's definition."""
    kept = projection(definition)
    return None if kept is None else _cut_lines(masked_dump(kept))


def _masked(value, key: str | None = None):
    """`value` masked string by string (privacy.mask_value; `key` is the one it sits under), then each string cut at
    REACH."""
    return _cut_strings(mask_value(value, key))


def _cut_strings(value):
    if isinstance(value, str):
        return _cut(value)
    if isinstance(value, list):
        return [_cut_strings(item) for item in value]
    if isinstance(value, dict):
        return {name: _cut_strings(item) for name, item in value.items()}
    return value


def _read_at(at) -> dict | None:
    """`at` as text, {trace, observation, field, path, tool}, or None where it isn't one (see _at for what is wrong)."""
    if not isinstance(at, dict) or any(key not in AT_KEYS for key in at):
        return None
    trace, observation, field, path, tool = (at.get(key) for key in AT_KEYS)
    if not (_word(trace) and _word(observation) and field in FIELDS and isinstance(path, str)):
        return None
    if tool is not None and not (isinstance(tool, str) and tool):
        return None
    return {"trace": str(trace), "observation": str(observation), "field": field, "path": path, "tool": tool}


def _word(value) -> bool:
    """A label or an id as YAML may give one: text, or a whole number written bare."""
    return (isinstance(value, str) and bool(value.strip())) or (isinstance(value, int) and not isinstance(value, bool))


def masked_text_at(run_dir: Path, at: dict) -> str | list | dict | None:
    """The value at a revision's `at` in the review's traces, masked string by string (privacy.mask_value, which hides
    at least what `show` hides), each string cut at REACH: for a string, the text the report shows there (shown_at).
    For a tool revision (`at.tool`), that tool's whole definition in the list. None where `at` doesn't resolve to text,
    a list or a mapping; a TraceChanged where the trace's file changed since it was digested."""
    read = _read_at(at)
    if read is None:
        return None
    try:
        value, key = _value_at(_Traces(run_dir), read)
        if read["tool"] is not None:
            value = _named_tool(value, read["tool"])
        return _masked(value, key) if isinstance(value, str | list | dict) else None
    except TraceChanged:
        raise
    except (KeyError, ValueError, OSError, RecursionError):
        return None


def shown_at(run_dir: Path, at: dict) -> str | None:
    """The text at a revision's `at` in the review's traces as the report shows it, and as `check` holds a suggestion's
    links to it: what `show` prints there, cut where the report cuts it (_shown); for a tool revision (`at.tool`), that
    tool's definition cut down to what a revision changes, masked whole (_tool_text). None where `at` doesn't resolve
    to text, a list or a mapping (or, for a tool revision, to a tool's definition); a TraceChanged where the trace's
    file changed since it was digested, so that no text that wasn't digested is shown, nor a report rendered without
    it."""
    read = _read_at(at)
    if read is None:
        return None
    try:
        value, key = _value_at(_Traces(run_dir), read)
        if read["tool"] is not None:
            definition = _named_tool(value, read["tool"])
            return None if definition is None else _tool_text(definition)
        return _shown(value, key) if isinstance(value, str | list | dict) else None
    except TraceChanged:
        raise
    except (KeyError, ValueError, OSError, RecursionError):
        return None


# ---- the check -------------------------------------------------------------------------------------------------------

class _Reader:
    """The review's traces, read when a revision first needs them; said once when they can't be."""

    def __init__(self, run_dir: Path, err) -> None:
        self.run_dir, self.err = run_dir, err
        self.traces: _Traces | None = None
        self.failed = False

    def get(self) -> _Traces | None:
        if self.traces is None and not self.failed:
            try:
                self.traces = _Traces(self.run_dir)
            except (ValueError, OSError) as exc:
                self.failed = True
                self.err("revisions", f"a revision is checked against the review's traces, which can't be read here "
                                      f"({exc}): check a review folder that `sai-trace digest` made")
        return self.traces


def check_revisions(analysis: dict, digest: dict, run_dir: Path, finding_ids: set[str],
                    rules: dict[str, dict] | None, vetted: frozenset[str], err) -> None:
    """Every problem in the analysis's revisions block, reported as `err(where, message)` (see the module's docstring).
    `rules` are the rules of the rulebook the digest keeps (None for a digest made before it), `vetted` the addresses
    of its sources. The review's traces are read only when a revision's `at` needs them: an analysis without revisions
    reads none."""
    items = analysis.get("revisions")
    if items is None:
        return
    if not isinstance(items, list):
        err("revisions", "revisions must be a list of {id, kind, finding, at, current, suggested, why}")
        return
    if len(items) > MAX_REVISIONS:
        err("revisions", f"at most {MAX_REVISIONS} revisions: keep the {MAX_REVISIONS} that help most")
    labels = {trace["label"] for trace in digest["traces"]}
    reader = _Reader(run_dir, err)
    seen: set[str] = set()
    for i, item in enumerate(items):
        where = f"revisions[{i}]"
        if not isinstance(item, dict):
            err(where, "a revision is a mapping: {id, kind, finding, practices, at, current, suggested, why}")
            continue
        rid = item.get("id")
        if not isinstance(rid, str) or not REVISION_ID.fullmatch(rid):
            err(where, "id must look like V1")
        elif rid in seen:
            err(where, f"{rid} is used twice")
        else:
            seen.add(rid)
            where = rid
        _revision(item, where, labels, finding_ids, rules, vetted, reader, err)


def _revision(item: dict, where: str, labels: set[str], finding_ids: set[str], rules: dict[str, dict] | None,
              vetted: frozenset[str], reader: _Reader, err) -> None:
    for key in item:
        if key not in KEYS:
            err(where, f"{key}: a revision takes id, kind, finding, practices, at, current, suggested and why")
    kind = item.get("kind") if item.get("kind") in KINDS else None
    if kind is None:
        err(where, "kind must be tool, passage or outline")
    finding = item.get("finding")
    if not isinstance(finding, str) or not finding.strip():
        err(where, "needs a finding: the id of the finding it fixes, like F1")
    elif finding not in finding_ids:
        err(where, f"fixes {finding}, which isn't a finding")
    _cited(item, where, rules, err)
    why = item.get("why")
    if not isinstance(why, dict | list) and not (isinstance(why, str) and why.strip()):  # _not_text says the rest
        err(where, "needs a why: what it changes, in a sentence or two, naming any rename, removal or new parameter")
    if "current" in item and kind in ("tool", "outline"):
        err(where, "only a passage takes current: a tool is found by its name, an outline needs none")
    suggested = item.get("suggested")
    if suggested is None or (isinstance(suggested, str) and not suggested.strip()):
        err(where, "needs suggested: the new text (for a tool, its whole definition as JSON)")
        suggested = None
    elif not isinstance(suggested, str):
        err(where, "suggested must be text: for a tool, its full definition as a JSON string (`suggested: |-`, then "
                   "the JSON)")
        suggested = None
    at = _at(item.get("at"), kind, where, labels, err)
    traces = reader.get() if at is not None else None
    if traces is None:
        return                          # what is wrong is said: the suggestion's links are read once `at` resolves
    try:
        value, key = _value_at(traces, at)
    except KeyError as exc:             # no such trace, file, observation or path: the message says which
        err(f"{where}.at", exc.args[0])
        return
    except TraceChanged as exc:         # a trace file exported again since the digest: what to do is said
        err(f"{where}.at", str(exc))
        return
    except ValueError as exc:           # a trace file that no longer reads (load.TraceFormatError)
        err(f"{where}.at", f"trace {at['trace']}'s file can't be read: {exc}")
        return
    except RecursionError:
        err(f"{where}.at", f"trace {at['trace']}'s file is nested too deeply to read")
        return
    if not isinstance(value, str | list | dict):
        err(f"{where}.at", f"{_place(at)} holds no text to revise: point `at` at text, a message or a tool list")
        return
    try:
        if kind == "tool":
            span = _tool(suggested, item.get("why"), value, at, where, err)
        elif kind == "passage":
            span = _passage(item, suggested, value, key, at, where, err)
        else:
            span = _outline(suggested, value, key, where, err) if kind == "outline" else _shown(value, key)
    except RecursionError:
        err(f"{where}.at", f"{_place(at)} is nested too deeply to read")
        return
    if span is None or suggested is None:
        return
    said: set[str] = set()

    def as_written(place: str, message: str) -> None:
        said.add(message)
        err(place, message)

    _links(suggested, span, f"{where}.suggested", vetted, as_written)
    if kind == "tool":
        _decoded(suggested, span, f"{where}.suggested", vetted, said, err)


def _at(at, kind: str | None, where: str, labels: set[str], err) -> dict | None:
    """A revision's `at`, read (_read_at), or None after saying what is wrong with it."""
    if not isinstance(at, dict):
        err(where, "needs at: {trace, observation, field, path}, and tool for a tool revision")
        return None
    name = f"{where}.at"
    wrong: list[str] = [f"{key}: at takes trace, observation, field, path and tool" for key in at if key not in AT_KEYS]
    trace, observation, field, path, tool = (at.get(key) for key in AT_KEYS)
    if not _word(trace):
        wrong.append("trace must be a trace's label, as digest.md writes it, like trace-02")
    elif str(trace) not in labels:
        wrong.append(f"no trace {str(trace)!r} in the digest: use a trace's label, as digest.md writes it")
    if not _word(observation):
        wrong.append("observation must be an observation's full id, as digest.md lists it")
    if field not in FIELDS:
        wrong.append("field must be input or output")
    if not isinstance(path, str):
        wrong.append("path must be text: a path in `show --path` syntax, like messages.0.content ('' for the whole "
                     "field)")
    if kind == "tool" and not (isinstance(tool, str) and tool):
        wrong.append("a tool revision names its tool: tool: <its name in the list>")
    elif kind in ("passage", "outline") and "tool" in at:
        wrong.append("only a tool revision names a tool")
    for message in wrong:
        err(name, message)
    return None if wrong else _read_at(at)


def _place(at: dict) -> str:
    """Where a read `at` points, for a message: its path, or its whole field, and its observation."""
    return f"{at['path']} of {at['observation']}" if at["path"] else f"the {at['field']} of {at['observation']}"


def _passage(item: dict, suggested: str | None, value, key: str | None, at: dict, where: str, err) -> str | None:
    """A passage's checks; the masked text at `at`, cut, for the links its suggestion may carry over."""
    if not isinstance(value, str):
        err(where, f"a passage revises text, and {_place(at)} is a {'list' if isinstance(value, list) else 'mapping'}: "
                   "point `at` at a string, such as messages.0.content")
        return None
    if hidden_by_the_dump(value, key):
        err(where, f"the report shows {_place(at)} as a credential, <secret>: revise another passage")
        return None
    masked = mask(value)                # what `show --path` prints, and the report too, as it hides none of it
    current = item.get("current")
    if current is None:
        err(where, "a passage needs current: the lines it revises, copied from `show --path`")
    elif not isinstance(current, str) or not current.strip():
        err(where, "current must be text: the lines it revises, copied from `show --path`")
    else:
        _current(current, masked, at, where, err)
        limit = 2 * len(current) + SLACK
        if suggested is not None and len(suggested) > limit:
            err(where, f"suggested runs to {len(suggested):,} characters, more than twice current plus {SLACK:,} "
                       f"({limit:,}): keep to the lines current holds")
    return _cut(masked)


def _current(current: str, masked: str, at: dict, where: str, err) -> None:
    """`current` is the masked text at `at`, copied word for word, at most MAX_CURRENT_LINES lines, and its first
    occurrence lies within the first REACH characters, where the report and `show` stop. Masked on its own, as a
    string, `current` reads <secret> whole where it ends inside an open quoted credential (privacy.hidden_by_the_dump):
    it would then stand for another <secret> of the text, so that is refused."""
    lines = len(current.splitlines())
    if lines > MAX_CURRENT_LINES:
        err(where, f"current runs to {lines} lines; a passage revises at most {MAX_CURRENT_LINES}: revise fewer, or "
                   "write an outline")
    start = masked.find(current)
    if start == -1:
        trimmed = current.rstrip("\n")
        hint = (" (it ends in a line end the text doesn't have there: YAML's | adds one, |- doesn't)"
                if trimmed != current and trimmed and trimmed in masked else "")
        source = f"`show --path {at['path']}`" if at["path"] else f"`show --field {at['field']}`"
        err(where, f"current isn't in {_place(at)} as `show` prints it{hint}: copy it from {source}, never retype it")
        return
    if hidden_by_the_dump(current):
        err(where, "the report shows current as a credential, <secret>, because it ends inside one: end it before the "
                   "credential, or revise another passage")
    named = at["path"] or at["field"]
    begin = _units(masked[:start])
    if begin >= REACH:
        err(where, f"{where}'s passage starts past the first {REACH:,} characters of {named}: write an outline "
                   "instead.")
    elif begin + _units(current) > REACH:
        err(where, f"{where}'s passage runs past the first {REACH:,} characters of {named}, where the report and "
                   "`show` stop: end it sooner, or write an outline instead.")


def _outline(suggested: str | None, value, key: str | None, where: str, err) -> str:
    """An outline's check; the masked text at `at` as `show` prints it (_shown), for the links it may carry."""
    lines = len(suggested.splitlines()) if suggested is not None else 0
    if lines > MAX_OUTLINE_LINES:
        err(where, f"an outline is at most {MAX_OUTLINE_LINES} lines, and this one has {lines}: keep to the structure")
    if suggested is not None and len(suggested) > MAX_OUTLINE_CHARS:
        err(where, f"an outline is at most {MAX_OUTLINE_CHARS:,} characters, and this one has {len(suggested):,}: keep "
                   "to the structure")
    return _shown(value, key)


def _tool(suggested: str | None, why, value, at: dict, where: str, err) -> str | None:
    """A tool revision's checks; the tool's definition as the report shows it now (_tool_text: cut down to what a
    revision changes, masked whole), for the links its suggestion may carry over, once the suggestion is a definition
    of that tool."""
    if not isinstance(value, list):
        err(where, f"a tool revision points at the span's tool list, and {_place(at)} isn't one: give the list's path, "
                   "such as tools")
        return None
    definition = _named_tool(value, at["tool"])
    if definition is None:
        err(where, f"no tool {at['tool']!r} in {_place(at)}: name a tool of that list, as `show` prints it")
        return None
    if suggested is None or not _definition(suggested, definition, at["tool"], why, where, err):
        return None
    return _tool_text(definition) or ""                 # "": nothing the suggestion may carry over


def _definition(suggested: str, definition: dict, name: str, why, where: str, err) -> bool:
    """Whether `suggested` is a whole definition of the tool, as JSON, in the shape the trace writes it in, after saying
    what is wrong where it isn't; and, where it is, that it isn't oversized and that `why` names what it changes."""
    try:
        parsed = json.loads(suggested, parse_constant=_not_json)
    except json.JSONDecodeError as exc:
        err(where, f"suggested isn't JSON ({exc.msg} at line {exc.lineno}, column {exc.colno}): write the tool's full "
                   "definition as JSON, in the shape the trace writes it")
        return False
    except (ValueError, RecursionError) as exc:
        err(where, f"suggested isn't JSON ({exc}): write the tool's full definition as JSON, in the shape the trace "
                   "writes it")
        return False
    if not isinstance(parsed, dict):
        err(where, "suggested must be one tool's definition: a JSON object, as the tool list holds it")
        return False
    now, new = _unpack(definition), _unpack(parsed)
    if new is None or new[0] != now[0] or (now[0] == "openai" and parsed.get("type") != definition.get("type")):
        err(where, f"suggested must keep the shape the trace writes {name} in: {SHAPES[now[0]]}")
        return False
    size = len(json.dumps(parsed, ensure_ascii=False, indent=2))
    limit = 2 * len(json.dumps(definition, ensure_ascii=False, indent=2)) + SLACK
    if size > limit:
        err(where, f"suggested runs to {size:,} characters, more than twice the tool's definition plus {SLACK:,} "
                   f"({limit:,}): keep to what its finding needs")
    unsaid = _unsaid(now, new, name, why if isinstance(why, str) else "")
    if unsaid:
        err(where, f"{', '.join(unsaid)}: say each in why, by its name")
    return True


def _unsaid(now: tuple, new: tuple, name: str, why: str) -> list[str]:
    """What a tool's suggested definition (`new`, as toolfacts._unpack reads it) renames, removes or adds against the
    trace's (`now`): its name and its top-level parameters, each that `why` doesn't name as a whole word."""
    def says(word: str) -> bool:
        return re.search(rf"(?<![\w-]){re.escape(word)}(?![\w-])", why) is not None

    found = []
    if new[1] != now[1] and not says(new[1]):
        found.append(f"renames {name} to {new[1]}")
    before, after = _parameters(now[3]), _parameters(new[3])
    removed = [mask_value(parameter) for parameter in before if parameter not in after and not says(parameter)]
    added = [parameter for parameter in after if parameter not in before and not says(parameter)]
    if removed:
        found.append(f"removes {_listed(removed)}")
    if added:
        found.append(f"adds {_listed(added)}")
    return found


def _parameters(schema) -> list[str]:
    properties = schema.get("properties") if isinstance(schema, dict) else None
    return [str(key) for key in properties] if isinstance(properties, dict) else []


def _listed(words: list[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def _decoded(suggested: str, span: str, where: str, vetted: frozenset[str], said: set[str], err) -> None:
    """A tool revision's suggestion as the report shows it (tool_shown: decoded, laid out, cut down to what a revision
    changes), held to the rules on personal data and links as any field is: JSON's escapes (\\u0027, \\u0040, \\/) can
    hide either from the text as written. Personal data is looked for in that text and in each of its strings, decoded
    (the layout writes a quote inside one as \\"). Only what the text as written doesn't show is said: its kinds of
    personal data, which check refuses there on its own, and the link problems said of it (`said`)."""
    shown = tool_shown(suggested)
    if shown is None:
        return
    written = {kind for kind, _ in find(suggested)}
    kinds = sorted({kind for text in (shown, *strings(json.loads(shown))) for kind, _ in find(text)} - written)
    if kinds:
        err(where, f"{DECODED}{' and '.join(map(_article, kinds))} (values aren't repeated here): remove it")

    def as_shown(place: str, message: str) -> None:
        if message not in said:
            err(place, f"{DECODED}an address: {message}")

    _links(shown, span, where, vetted, as_shown)


def _links(suggested: str, span: str, where: str, vetted: frozenset[str], err) -> None:
    """Every address in a suggestion is held to the link rule (check.off_list) but one the masked text at its `at`
    holds whole (_held_whole), the customer's own carried over as it stands, and one the suggestion holds only inside
    such an address (a redirect's target in its query). An email is personal data, which check refuses on its own."""
    emails = {f"mailto:{value}" for kind, value in find(suggested) if kind == "email"}
    found = addresses(suggested)
    held: list[str] | None = None                 # the addresses in the text at `at`, read once one is needed
    carried: dict[str, bool] = {}

    def kept(address: str) -> bool:
        nonlocal held
        if address not in carried:
            if held is None:
                held = addresses(span, markdown=False)
            carried[address] = _held_whole(address, span, held)
        return carried[address]

    for address in found:
        problem = None if address in emails else off_list(address, vetted)
        if problem is None or kept(address):
            continue
        outers = [other for other in found if other != address and address in other[1:] and kept(other)]
        if not (outers and _only_inside(suggested, address, outers)):
            err(where, problem)


def _held_whole(address: str, span: str, held: list[str]) -> bool:
    """Whether the text `span` holds `address` whole: an address check reads there as written (`held`) that a browser
    takes as the same one (check._as_url), at a place where it isn't inside another address read there, past that
    one's start (a redirect's target in a query, say). A host or a path cut from a longer address is none of them."""
    url = _browsed(address)
    for written in held:
        if _browsed(written) != url:
            continue
        around = [other for other in held if other != written and written in other[1:]]
        at = span.find(written)
        while at != -1:
            if not any(_inside(span, at, written, other) for other in around):
                return True
            at = span.find(written, at + 1)
    return False


def _only_inside(text: str, written: str, outers: list[str]) -> bool:
    """Whether `text` holds `written`, and every place it does lies inside one of `outers` there, past its start."""
    at = text.find(written)
    if at == -1:
        return False
    while at != -1:
        if not any(_inside(text, at, written, other) for other in outers):
            return False
        at = text.find(written, at + 1)
    return True


def _inside(span: str, at: int, written: str, other: str) -> bool:
    """Whether `other` stands in `span` around the `written` found at `at`, starting before it."""
    offset = other.find(written, 1)
    while offset != -1:
        if offset <= at and span.startswith(other, at - offset):
            return True
        offset = other.find(written, offset + 1)
    return False


def _browsed(address: str) -> str:
    """An address as a browser takes it (check._as_url), as check reads two forms of one address as one."""
    return _as_url(address) if url_ish(address) else address
