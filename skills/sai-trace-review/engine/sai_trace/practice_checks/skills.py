"""The checks of a trace's skills (SK): a skill's frontmatter and description, how big a skill loaded is, whether its
long reference files open with a table of contents, whether an activation asks for a skill the catalog lists, and
whether a skill reached the model whole. They read what the model got of its skills: the history's results of
load_skill (an activation), of reads of a SKILL.md, and of reads of a skill's other documents, each with the call it
answers, and the skill catalog a system prompt carries in the Agent Skills client guide's form.

A skill never loaded is not seen for the body-size, reference and truncation rules. Frontmatter is judged only where
its text is in the trace: a loaded SKILL.md, or a catalog that lists names and descriptions; and a catalog may list a
skill under its plugin's namespace, join its description with more text, or cut it, so only what can't have changed
there is held against it. See the package's docstring for what every check holds to."""
from __future__ import annotations

import html
import json
import math
import re

import yaml

from ..anatomy import PATH_KEYS, SKILL_READERS, _args, _identifier
from ..calls import messages_of, signature
from ..conversation import READERS
from ..flags import plural
from ..load import Trace
from ..practices import Rule
from ..tokens import ASCII_PER_TOKEN, NON_ASCII_PER_TOKEN, TOKENS_PER_ESCAPE, estimate
from . import (UNREADABLE, WORDS, _all, _answered, _at_prompt, _at_result, _ev, _flagged, _made_calls, _name,
               _not_seen, _outputs, _prompts, _result, _step, _verb, _words, check, least_tokens)

LOADER = "load_skill"                    # the tool that activates a skill, as the anatomy knows it
IMPORTER = "import_skill"                # brings in a skill the catalog needn't list
LISTER = "list_skills"                   # its result lists the skills there are
SKILL_TOOLS = (LOADER, IMPORTER, LISTER, *SKILL_READERS)
SKILL_FILE = "SKILL.md"
FILE_READERS = frozenset(READERS) | frozenset(SKILL_READERS)
REFERENCE_EXTENSIONS = (".md", ".markdown", ".mdx", ".rst")
NOT_REFERENCES = frozenset({"assets", "asset", "scripts", "script", "templates", "template"})   # a skill's folders
FRONTMATTER_MAX = 20_000                 # a frontmatter that doesn't close within this isn't read
WHEN_KEYS = re.compile(r"when|trigger|use|invoke", re.IGNORECASE)   # frontmatter fields that may say when to use it
CATALOG_BLOCK_MAX = 20_000               # nor a <skill> entry longer than this
NUMBERED = re.compile(r"[ \t]*(\d{1,7})(?:\t|→)")              # a line number in front, as cat -n or Claude Code
FENCE = re.compile(r"^(?:---|\.\.\.)[ \t]*\r?$", re.MULTILINE)
SKILL_OPEN = re.compile(r"<skill(?:\s[^<>]{0,200})?>", re.IGNORECASE)
NAMESPACED = re.compile(r"[:/\\\s]")    # plugin:skill, a path, a title: a catalog's own form of a name, not a name
STORED = re.compile(r"(?:[-_@.]v?\d[\w.]*|[-_][0-9a-f]{6,})$", re.IGNORECASE)   # a version or id after the name
# A folder a harness keeps a SKILL.md in that isn't the skill's own: a current or latest copy, a temporary, upload,
# session or sandbox folder, a version, or one named for skills at large. It says nothing of the skill's name. Read by
# plain checks (_generic): a pattern with a run either side of "upload" backtracks on a long name.
GENERIC_NAMES = frozenset({"current", "latest", "default", "active", "stable", "main", "skill", "skills", "workspace"})
GENERIC_STARTS = ("tmp", "temp", "sess", "sandbox")
VERSION = re.compile(r"v?\d[\w.]*", re.IGNORECASE)
# SK-02. A description is judged only in English: a description in another language says when in its own words.
ENGLISH = frozenset({"the", "and", "of", "to", "for", "from", "with", "when", "this", "that", "is", "are", "it", "its",
                     "by", "on", "use", "user", "into", "or", "an", "be", "as", "at", "any", "your", "you", "if"})
# What says when to use a skill, found anywhere in it: a when or if clause, use for (or to, or when), a trigger, a
# kind of task it is for. A missed clause is a gap claimed, so this errs towards finding one.
TRIGGER = re.compile(r"\b(?:when(?:ever)?|if|use[ds]?|using|useful|helpful|good\s+for|ideal|best\s+for|triggers?|"
                     r"invoke[ds]?|apply|applies|relevant|for\s+(?:tasks?|requests?|questions?|queries|working|"
                     r"handling|any))\b", re.IGNORECASE)
# The skill speaking as I or we, or telling its reader what they can do: not "you can't", nor a quoted phrase.
PERSON = re.compile(r"\bI(?:\s+(?:can(?!['’]t|not)|will|help|am|have)\b|['’](?:m|ll|ve)\b)"  # noqa: RUF001
                    r"|\b(?i:we\s+(?:can(?!['’]t|not)|will|help)|you\s+can(?!['’]t|not))\b")  # noqa: RUF001
# The examples a description gives (after like, such as, e.g., for example, for instance), to the end of their
# sentence: a user's words quoted there aren't the description speaking.
EXAMPLES = re.compile(r"(?:\b(?:like|such\s+as|for\s+example|for\s+instance)\b|\be\.g\.)[^.!?\n]*", re.IGNORECASE)
QUOTED = re.compile(r"\"[^\"\n]{0,300}\"|“[^”\n]{0,300}”|‘[^’\n]{0,300}’"  # noqa: RUF001
                    r"|(?<![\w'’])'(?:[^'\n]|'(?=\w)){0,300}'(?![\w'])")  # noqa: RUF001
# SK-05. A table of contents at a file's top: a line that names one, three links to its parts, or three items listed
# that are its headings.
TOC_WINDOW = 50
TOC_WORDS = re.compile(r"\b(?:contents|table\s+of\s+contents|toc|index|outline|overview|sections|navigation|"
                       r"on\s+this\s+page|in\s+this\s+(?:file|document|guide|reference))\b", re.IGNORECASE)
# A heading's and a list item's start; what follows is taken whole and trimmed in Python. (A pattern that reads the
# text and trims it too, such as (.+?)\s*#*\s*$, backtracks over a run of spaces in as many ways as it is long.)
HEADING = re.compile(r"[ \t]{0,3}#{1,6}[ \t]+")
LIST_ITEM = re.compile(r"[ \t]*(?:[-*+]|\d{1,3}[.)])[ \t]+")
LINK = re.compile(r"\[[^\]\n]{1,200}\]\([^)\n]{1,300}\)")
LINK_TARGET = re.compile(r"\]\([^)\n]{0,300}\)")
OFFSET_WORDS = frozenset({"offset", "skip"})                    # 1 or more: not the top
START_WORDS = frozenset({"start", "begin", "from", "line", "lines", "range"})     # more than 1: not the top
FIRST_NUMBER = re.compile(r"\s*(\d{1,9})")
# SK-04: the most tokens one character can be by the digest's estimate (tokens.estimate: a \\uXXXX escape's six
# characters), for the characters a cut left out, whose text the trace doesn't hold.
MOST_TOKENS_PER_CHAR = max(1 / ASCII_PER_TOKEN, 1 / NON_ASCII_PER_TOKEN, TOKENS_PER_ESCAPE / 6)


# ---- what the model got of its skills --------------------------------------------------------------------------------

def _unnumbered(text: str) -> tuple[str, int | None]:
    """A file as a reader shows it, each line's number in front (cat -n's tab, Claude Code's arrow): its text without
    them, and its first line's number; the text as it is, and None, when not every line that holds text has one."""
    lines = text.split("\n")
    marks = [NUMBERED.match(line) for line in lines]
    shown = [mark for line, mark in zip(lines, marks, strict=True) if line.strip()]
    if len(shown) < 2 or not all(shown):
        return text, None
    return "\n".join(line[mark.end():] if mark else line for line, mark in zip(lines, marks, strict=True)), int(
        shown[0].group(1))


def _frontmatter(text: str) -> tuple[dict | None, str]:
    """A SKILL.md's frontmatter, {name, description, when}, where its text starts with a YAML block that holds a name
    and a description as text, else None; `when` is the text of the fields beside them that may say when to use the
    skill (Claude Code's when_to_use, a trigger…: WHEN_KEYS). Then the body after it (the whole text where there is
    none)."""
    start = len(text) - len(text.lstrip("﻿ \t\r\n"))
    opening, newline, _ = text[start:].partition("\n")
    if not newline or opening.strip() != "---":
        return None, text
    inside = start + len(opening) + 1
    end = FENCE.search(text, inside)
    if end is None or end.start() - inside > FRONTMATTER_MAX:
        return None, text
    body = text[end.end():]
    body = body[1:] if body.startswith("\n") else body
    try:
        data = yaml.safe_load(text[inside:end.start()])
    except (yaml.YAMLError, RecursionError, ValueError):
        return None, body
    if not isinstance(data, dict) or not isinstance(data.get("name"), str) or not isinstance(
            data.get("description"), str):
        return None, body
    when = [value for key, value in data.items() if WHEN_KEYS.search(str(key)) and key != "description"]
    said = " ".join(item for value in when for item in (value if isinstance(value, list) else [value])
                    if isinstance(item, str))
    return {"name": data["name"], "description": data["description"], "when": said}, body


def _path(args: dict | None) -> str | None:
    """The file a tool call's arguments name (the anatomy's path keys), or None."""
    if not args:
        return None
    return next((args[key] for key in PATH_KEYS if isinstance(args.get(key), str) and args[key]), None)


def _parts(path: str) -> list[str]:
    return [part for part in re.split(r"[/\\]+", path) if part]


def _reads(trace: Trace, t: dict) -> list[dict] | None:
    """What the model got of the trace's skills, from its history, each {kind, result, path, args, text, first, fm,
    body, skill}:
    - `body`: an activation's result (load_skill), or a read of a SKILL.md;
    - `reference`: a read of a skill's other document (Markdown or reST), by read_skill_file or by a file reader under
      a skills folder, outside its assets, scripts and templates.
    `text` is the result as the model got it, read without line numbers, and `first` the first line's number where
    it had them; `fm` and `body` its frontmatter and the rest; `skill` the skill's name as its frontmatter or its call
    gives it. None when the history can't be read again."""
    answered = _answered(trace, t)
    if answered is None:
        return None
    found = []
    for result, name, args, _ in answered:
        path = _path(args)
        parts = _parts(path) if path else []
        kind = None
        if name == LOADER or (name in FILE_READERS and parts and parts[-1] == SKILL_FILE):
            kind = "body"
        elif (name in FILE_READERS and parts and (name in SKILL_READERS or "skills" in parts[:-1])
              and parts[-1].lower().endswith(REFERENCE_EXTENSIONS)
              and not NOT_REFERENCES.intersection(part.lower() for part in parts[:-1])):
            kind = "reference"
        if kind is None or result["failed"]:
            continue
        text, first = _unnumbered(result["readable"])
        fm, body = _frontmatter(text) if kind == "body" else (None, text)
        asked = args.get("name") if args and isinstance(args.get("name"), str) else None
        found.append({"kind": kind, "result": result, "path": path, "args": args, "text": text, "first": first,
                      "fm": fm, "body": body, "skill": fm["name"] if fm else asked})
    return found


def _element(block: str, tag: str) -> str | None:
    """The text of a block's first <tag>…</tag>, unescaped and stripped; None where it has none."""
    lower = block.lower()
    start = lower.find(f"<{tag}>")
    end = lower.find(f"</{tag}>", start + 1) if start >= 0 else -1
    return html.unescape(block[start + len(tag) + 2:end]).strip() if end >= 0 else None


def _catalog(text: str) -> list[tuple[str, str | None, str | None]]:
    """The skills a system prompt lists in the Agent Skills client guide's form, <skill> with <name> and maybe
    <description> and <location>: each (name, description, location). Read in one pass, each <skill> to the next
    </skill>, an entry longer than CATALOG_BLOCK_MAX skipped."""
    found = []
    lower, at = text.lower(), 0
    while (opened := SKILL_OPEN.search(text, at)) is not None:
        end = lower.find("</skill>", opened.end())
        if end < 0:
            break
        at = end + len("</skill>")
        block = text[opened.end():end]
        name = _element(block, "name") if len(block) <= CATALOG_BLOCK_MAX else None
        if name:
            found.append((name, _element(block, "description"), _element(block, "location")))
    return found


def _generic(folder: str) -> bool:
    """Whether a folder is a harness's own rather than a skill's (GENERIC_NAMES, a name that starts as GENERIC_STARTS,
    one holding upload, or a version), in time linear in its name."""
    low = folder.lower()
    return low in GENERIC_NAMES or low.startswith(GENERIC_STARTS) or "upload" in low or bool(VERSION.fullmatch(low))


def _folder(path: str | None, *, laid_out: bool = True) -> str | None:
    """The skill's own folder, which its name must match, from a SKILL.md's path: its parent, where the path shows the
    Agent Skills layout (a skills folder directly above it), or wherever a catalog's location puts it (`laid_out`
    False). None where it isn't shown so, or the folder is a harness's own (an id, or _generic)."""
    parts = _parts(path) if path else []
    if len(parts) < 2 or parts[-1] != SKILL_FILE or (laid_out and (len(parts) < 3 or parts[-3].lower() != "skills")):
        return None
    folder = parts[-2]
    return None if _identifier(folder) or _generic(folder) else folder


def _matches(name: str, folder: str) -> bool:
    """Whether a skill's name matches its folder's: the same, but for case, or for a version or an id the harness
    stores the folder under (report-writer-1.2.0, report-writer@2)."""
    name, folder = name.strip().lower(), folder.lower()
    return folder == name or (folder.startswith(name) and bool(STORED.fullmatch(folder[len(name):])))


def _no_history(reads: list | None, otherwise: str) -> dict:
    return _not_seen(UNREADABLE if reads is None else otherwise)


# ---- SK-01: frontmatter ----------------------------------------------------------------------------------------------

def _frontmatters(trace: Trace, t: dict, reads: list[dict]) -> list[dict]:
    """Each skill whose frontmatter the trace shows: {name (None for a catalog's own form of one), description (its
    length; None for none), listed (from a catalog, which may add to a description), folder (None where unknown),
    at (its evidence, given a detail)}."""
    found = []
    for read in reads:
        if read["kind"] == "body" and read["fm"]:
            found.append({"name": read["fm"]["name"], "description": len(read["fm"]["description"].strip()),
                          "listed": False, "folder": _folder(read["path"]),
                          "at": lambda detail, r=read["result"]: _at_result(r, detail)})
    for prompt in _prompts(trace, t):
        for name, description, location in _catalog(prompt["text"]):
            found.append({"name": None if NAMESPACED.search(name) else name, "listed": True,
                          "description": None if description is None else len(description.strip()),
                          "folder": _folder(location, laid_out=False),
                          "at": lambda detail, p=prompt: _at_prompt(p, detail)})
    return found


@check
def sk_frontmatter(trace: Trace, t: dict, rule: Rule) -> dict:
    """SK-01: a skill whose name is longer than `name_characters`, holds consecutive hyphens or differs from its
    folder's name, or whose description is longer than `description_characters`, is a gap. Read from a loaded
    SKILL.md's frontmatter, and from a system prompt's catalog: a name the catalog writes in its own form (plugin:skill,
    a path) isn't judged, and a description over the line only in a catalog, which may join it with more text, makes
    the rule not seen. A name is held up to its folder only where the folder is surely the skill's own: a SKILL.md's
    parent in the Agent Skills layout, or a catalog's location, and not a harness's id or working folder (see
    _folder)."""
    most_name, most_description = int(rule.threshold["name_characters"]), int(rule.threshold["description_characters"])
    reads = _reads(trace, t)
    entries = [e for e in _frontmatters(trace, t, reads or []) if e["name"] is not None or e["description"] is not None]
    if not entries:
        return _no_history(reads, "no SKILL.md frontmatter, nor a skill catalog that names skills, in this trace")
    kinds = {"long_name": f"a name over {most_name:,} characters", "hyphens": "a name with consecutive hyphens",
             "folder": "a name unlike its folder", "long_description": f"a description over {most_description:,} "
                                                                      "characters"}
    skills: dict[object, list[str]] = {}
    found_kinds, evidence, unsure, folders = set(), [], set(), False
    for entry in entries:
        name, said = entry["name"], []
        if name is not None:
            if len(name) > most_name:
                found_kinds.add("long_name")
                said.append(f"a name of {len(name):,} characters")
            if "--" in name:
                found_kinds.add("hyphens")
                said.append("a name with consecutive hyphens")
            if entry["folder"] is not None:
                folders = True
                if not _matches(name, entry["folder"]):
                    found_kinds.add("folder")
                    said.append(f"a name unlike its folder, {_name(entry['folder'])}")
        if entry["description"] is not None and entry["description"] > most_description:
            if entry["listed"]:
                unsure.add(name or id(entry))
            else:
                found_kinds.add("long_description")
                said.append(f"a description of {entry['description']:,} characters")
        key = name if name is not None else id(entry)
        known = skills.setdefault(key, [])
        if said and not known:
            evidence.append(entry["at"](f"{_name(name or 'a skill')}: {'; '.join(said)}"))
        known.extend(said)
    broken = [key for key, said in skills.items() if said]
    numbers = {"skills": len(skills), "outside": len(broken), "unsure": len(unsure - set(broken))}
    if broken:
        listed = ", ".join(kinds[kind] for kind in kinds if kind in found_kinds)
        return _result("gap", f"{len(broken):,} of {plural(len(skills), 'skill')} {_verb(len(broken), 'has', 'have')} "
                              f"frontmatter outside the specification's limits: {listed}", evidence, **numbers)
    if numbers["unsure"]:
        return _not_seen(f"no frontmatter outside the limits was seen, but {plural(numbers['unsure'], 'skill')}'s "
                         f"description is over {most_description:,} characters only in the catalog, which may add "
                         "to it", **numbers)
    whose = "the skill's" if len(skills) == 1 else f"all {len(skills):,} skills'"
    matching = ", matching its folder," if folders else ","
    return _result("met", f"{whose} frontmatter is within the specification's limits: a name of {most_name:,} "
                          f"characters or fewer, with no --{matching} and a description of {most_description:,} or "
                          "fewer", **numbers)


# ---- SK-02: descriptions that say when -------------------------------------------------------------------------------

def _english(text: str) -> bool:
    """Whether a description reads as English: nearly all its letters ASCII, and two of English's small words."""
    letters = [c for c in text if c.isalpha()]
    if not letters or sum(c.isascii() for c in letters) < 0.9 * len(letters):
        return False
    return len(ENGLISH.intersection(WORDS.findall(text.lower()))) >= 2


@check
def sk_description_trigger(trace: Trace, t: dict, rule: Rule) -> dict:
    """SK-02: a skill description that never says when to use the skill (no when, if, use for, trigger… clause:
    TRIGGER, found anywhere), or that speaks in the first or second person (I can, you can: PERSON, outside quoted
    phrases and the examples it gives: EXAMPLES), is a gap. Only a description in English is judged. Whether it says
    when is read only from a loaded SKILL.md's frontmatter, with the fields beside the description that may say it
    (when_to_use…): a catalog may show a description cut, or without those fields, however whole it looks. A catalog's
    description is judged for the person it speaks in, which cutting can't add."""
    reads = _reads(trace, t)
    entries = [(read["fm"]["description"], read["fm"]["when"], False, read["skill"],
                lambda d, r=read["result"]: _at_result(r, d))
               for read in reads or [] if read["kind"] == "body" and read["fm"]]
    entries += [(description, "", True, name, lambda d, p=prompt: _at_prompt(p, d))
                for prompt in _prompts(trace, t) for name, description, _ in _catalog(prompt["text"]) if description]
    judged, whole, evidence, seen = 0, 0, [], set()
    for text, when, listed, name, at in entries:
        if text in seen or not _english(text):
            continue
        seen.add(text)
        judged += 1
        whole += not listed
        said = (["never says when to use it"] if not listed and not TRIGGER.search(f"{text} {when}") else []) + (
            ["speaks in the first or second person"] if PERSON.search(EXAMPLES.sub(" ", QUOTED.sub(" ", text)))
            else [])
        if said:
            evidence.append(at(f"{_name(name or 'a skill')}: {'; '.join(said)}"))
    numbers = {"descriptions": judged, "whole": whole, "unclear": len(evidence)}
    if evidence:
        said = _verb(len(evidence), "never says when to use the skill or speaks",
                     "never say when to use the skill or speak")
        return _result("gap", f"{len(evidence):,} of {plural(judged, 'skill description')} {said} in the first or "
                              "second person", evidence, **numbers)
    if not whole:
        if judged:
            return _not_seen("the skill descriptions in English are listed only in a catalog, which may cut them or "
                             "leave out when_to_use, so whether they say when to use the skill can't be told",
                             **numbers)
        return _no_history(reads, "no skill description in English in this trace's SKILL.md frontmatter or skill "
                                  "catalog")
    if judged == 1:
        return _result("met", "the skill description says when to use the skill, in the third person", **numbers)
    return _result("met", f"all {judged:,} skill descriptions say when to use the skill, in the third person",
                   **numbers)


# ---- SK-04: body size ------------------------------------------------------------------------------------------------

@check
def sk_body_size(trace: Trace, t: dict, rule: Rule) -> dict:
    """SK-04: a skill body, as loaded into the context, of `lines` lines or more, or `tokens` tokens or more, is a gap.
    The body is what follows the frontmatter, read without line numbers. Its lines are counted; it is over the token
    line only when its fewest tokens are (least_tokens), under it when its estimate is, and too close to tell between:
    not seen. A body cut before the model saw it is longer than what was measured (M4): over the line as loaded, it is
    a gap; else it is not seen, unless the characters cut are known and settle it under both lines: its loaded lines
    and one more for each character cut, and its estimate with each character cut at the estimate's highest rate
    (MOST_TOKENS_PER_CHAR)."""
    most_lines, most_tokens = int(rule.threshold["lines"]), int(rule.threshold["tokens"])
    reads = _reads(trace, t)
    bodies = [read for read in reads or [] if read["kind"] == "body"]
    if not bodies:
        return _no_history(reads, "no skill was loaded in this trace")
    over, close, unsettled, sizes, settled = [], 0, 0, [], []
    for read in bodies:
        lines, least, guess = len(read["body"].splitlines()), least_tokens(read["body"]), estimate(read["body"])
        sizes.append((lines, guess))
        cut = read["result"]["cut"]
        if lines >= most_lines or least >= most_tokens:
            over.append((read, lines, least))
        elif guess >= most_tokens:
            close += 1
        elif cut is not None:
            whole = (lines + cut, guess + math.ceil(cut * MOST_TOKENS_PER_CHAR))
            if not cut or whole[0] >= most_lines or whole[1] >= most_tokens:
                unsettled += 1
            else:
                settled.append((lines, guess, cut, *whole))
    cuts = sum(read["result"]["cut"] is not None for read in bodies)
    numbers = {"bodies": len(bodies), "over": len(over), "most_lines": max(lines for lines, _ in sizes), "cut": cuts}
    if over:
        _, lines, least = max(over, key=lambda found: (found[1], found[2]))
        return _result(
            "gap", f"{len(over):,} of {plural(len(bodies), 'skill body', 'skill bodies')} loaded "
                   f"{_verb(len(over), 'is', 'are')} {most_lines:,} lines or more, or {most_tokens:,} tokens or more "
                   f"(the largest: {plural(lines, 'line')}, at least {least:,} tokens)",
            [_at_result(read["result"], f"{_name(read['skill'] or 'a skill')}: {plural(lines, 'line')}, at least "
                                        f"{least:,} tokens") for read, lines, least in over], **numbers)
    unsure = [part for count, part in (
        (close, f"{plural(close, 'skill body', 'skill bodies')} may be {most_tokens:,} tokens or more: too close to "
                "tell from their characters"),
        (unsettled, f"{plural(unsettled, 'skill body', 'skill bodies')} loaded {_verb(unsettled, 'was', 'were')} cut "
                    f"before the model saw {_verb(unsettled, 'it', 'them')}, so whether the whole "
                    f"{_verb(unsettled, 'skill is', 'skills are')} under {most_lines:,} lines and {most_tokens:,} "
                    "tokens can't be told")) if count]
    if unsure:
        return _not_seen("; ".join(unsure), **numbers)
    lines, guess = max(sizes)
    if len(bodies) == 1 and settled:
        _, _, cut, whole_lines, whole_tokens = settled[0]
        return _result("met", f"the skill body loaded is {plural(lines, 'line')}, about {guess:,} tokens by estimate, "
                              f"and {cut:,} characters were cut before the model saw it: whole, it is at most "
                              f"{whole_lines:,} lines and about {whole_tokens:,} tokens, under {most_lines:,} lines and "
                              f"{most_tokens:,} tokens", **numbers)
    if len(bodies) == 1:
        return _result("met", f"the skill body loaded is {plural(lines, 'line')}, about {guess:,} tokens by estimate: "
                              f"under {most_lines:,} lines and {most_tokens:,} tokens", **numbers)
    return _result("met", f"all {len(bodies):,} skill bodies loaded are under {most_lines:,} lines and {most_tokens:,} "
                          f"tokens (the largest: {plural(lines, 'line')}, about {guess:,} tokens by estimate)"
                          + (f"; {len(settled):,} {_verb(len(settled), 'was', 'were')} cut before the model saw "
                             f"{_verb(len(settled), 'it', 'them')}, and whole {_verb(len(settled), 'is', 'are')} "
                             "under those lines too" if settled else ""), **numbers)


# ---- SK-05: reference files ------------------------------------------------------------------------------------------

def _plain(text: str) -> str:
    """A heading's or a list item's words, without its links' targets or its marks."""
    return " ".join(WORDS.findall(LINK_TARGET.sub("", text).lower()))


def _after(pattern: re.Pattern, line: str) -> str | None:
    """A heading's or a list item's text: the line after the start `pattern` matches, without its spaces and a
    heading's closing hashes; None where the line doesn't start so."""
    start = pattern.match(line)
    return line[start.end():].strip().rstrip("#").strip() if start else None


def _has_toc(lines: list[str]) -> bool:
    """Whether a file's first TOC_WINDOW lines hold a table of contents: a heading, a short line or a bold one that
    names one (TOC_WORDS), three links among its list items, or three list items that are its headings."""
    window = lines[:TOC_WINDOW]
    for line in window:
        shown = line.strip()
        if shown and len(shown) <= 80 and TOC_WORDS.search(shown) and (
                HEADING.match(line) or len(shown) <= 40 or shown.startswith(("**", "__"))):
            return True
    items = [item for line in window if (item := _after(LIST_ITEM, line))]
    if sum(bool(LINK.search(item)) for item in items) >= 3:
        return True
    headings = {_plain(heading) for line in lines if (heading := _after(HEADING, line))}
    return sum(_plain(item) in headings for item in items if _plain(item)) >= 3


def _from_top(read: dict) -> bool:
    """Whether a read shows a file from its first line: no line number other than 1 in front, and no argument that
    starts it later (an offset or skip of 1 or more; a start, begin, from, line, lines or range past 1, as a number or
    the first number of a text such as "200-350")."""
    if read["first"] not in (None, 1):
        return False
    for key, value in (read["args"] or {}).items():
        written = FIRST_NUMBER.match(value) if isinstance(value, str) else None
        number = value if isinstance(value, int) and not isinstance(value, bool) else (
            int(written.group(1)) if written else None)
        words = set(_words(str(key)))
        if number is not None and ((words & OFFSET_WORDS and number >= 1) or (words & START_WORDS and number > 1)):
            return False
    return True


@check
def sk_reference_toc(trace: Trace, t: dict, rule: Rule) -> dict:
    """SK-05: a skill's reference file of more than `lines` lines with no table of contents at its top is a gap. A
    reference file is a skill's Markdown or reST document other than its SKILL.md, outside its assets, scripts and
    templates (see _reads). Only a read that shows the file from its top is judged; its lines are counted without line
    numbers, and a table of contents is looked for generously (see _has_toc)."""
    most = int(rule.threshold["lines"])
    reads = _reads(trace, t)
    references = [read for read in reads or [] if read["kind"] == "reference"]
    if not references:
        return _no_history(reads, "no skill reference file was read in this trace")
    judged = [read for read in references if _from_top(read)]
    if not judged:
        return _not_seen("the skill reference files read don't show their top", references=len(references))
    blind = [(read, len(read["text"].splitlines())) for read in judged
             if len(read["text"].splitlines()) > most and not _has_toc(read["text"].splitlines())]
    numbers = {"references": len(judged), "without_toc": len(blind)}
    if blind:
        return _result(
            "gap", f"{len(blind):,} of {plural(len(judged), 'skill reference file')} read from its top "
                   f"{_verb(len(blind), 'is', 'are')} over {most:,} lines with no table of contents at its top",
            [_at_result(read["result"], f"{lines:,} lines, no table of contents in its first {TOC_WINDOW} lines")
             for read, lines in blind], **numbers)
    if len(judged) == 1:
        return _result("met", f"the skill reference file read is {most:,} lines or fewer, or starts with a table of "
                              "contents", **numbers)
    return _result("met", f"all {len(judged):,} skill reference files read are {most:,} lines or fewer, or start with "
                          "a table of contents", **numbers)


# ---- SK-06: activation by a listed name ------------------------------------------------------------------------------

def _key(name: str) -> str:
    """A skill name as names are compared: its last part after a namespace or a path, in lower-case words."""
    return " ".join(_words(re.split(r"[:/\\]", name)[-1]))


def _harness_names(trace: Trace) -> set[str]:
    """The skills the harness's own spans list, as the anatomy finds them (a list of names under a key about skills),
    every name kept: the anatomy shows only those it may print."""
    found: set[str] = set()
    stack = [node.raw.get("input") for node in trace.nodes if node.layer == "harness"]
    visited = 0
    while stack and visited < 50_000:
        value = stack.pop()
        visited += 1
        if isinstance(value, str) and value.lstrip().startswith("{"):
            try:
                value = json.loads(value)
            except (ValueError, RecursionError):
                continue
        if isinstance(value, dict):
            for key, inner in value.items():
                if "skill" in str(key).lower() and isinstance(inner, list) and inner and all(
                        isinstance(item, str) for item in inner):
                    found.update(inner)
                elif isinstance(inner, dict | list):
                    stack.append(inner)
        elif isinstance(value, list):
            stack.extend(item for item in value if isinstance(item, dict | list))
    return found


def _skill_tools(trace: Trace, t: dict) -> list[dict]:
    """The definitions of the skill tools the model calls offer, as written in their requests."""
    found = []
    for tool_set in (t.get("definitions") or {}).get("tool_sets") or []:
        node = trace.by_id.get(tool_set["observations"][0])
        for item in messages_of(node.raw.get("input"))[1] if node is not None else []:
            body = item.get("function") if isinstance(item, dict) and isinstance(item.get("function"), dict) else item
            if isinstance(body, dict) and body.get("name") in SKILL_TOOLS:
                found.append(body)
    return found


def _activations(trace: Trace, t: dict) -> list[tuple[str, str, str | None, str | None]]:
    """Each call that activates a skill (load_skill with a name), once: (the name asked for, the observation, the field
    and the path of the message or output that holds it). From the history the digest read, then each model call's
    output."""
    found, seen = [], set()
    talk = t.get("conversation") or {}
    node = trace.by_id.get(talk.get("source_call") or "")
    made = []
    if node is not None:
        for msg in messages_of(node.raw.get("input"))[0]:
            if msg.role == "assistant":
                ids = [*msg.tool_call_ids, *[None] * (len(msg.tool_calls) - len(msg.tool_call_ids))]
                made += [(name, raw, call_id, node.id, "input" if msg.path else None, msg.path)
                         for (name, raw), call_id in zip(msg.tool_calls, ids, strict=False)]
    for observation, out in _outputs(trace):
        where, calls = _made_calls(out)
        made += [(name, raw, call_id, observation, "output" if where is not None else None, _step(where, k))
                 for k, name, raw, call_id in calls]
    for name, raw, call_id, observation, field, path in made:
        args = _args(raw)
        if name != LOADER or not args or not isinstance(args.get("name"), str) or not args["name"].strip():
            continue
        key = call_id or signature(name, raw)
        if key not in seen:
            seen.add(key)
            found.append((args["name"], observation, field, path))
    return found


@check
def sk_activation(trace: Trace, t: dict, rule: Rule) -> dict:
    """SK-06: a call that activates a skill name the catalog doesn't list is a gap. The catalog is every list the
    trace shows: a system prompt's catalog, an enum on the activation tool's name parameter, and the harness's own
    list (every name, not only those the anatomy may print) where an activation names one of its skills, which shows
    it is the skill catalog and not some other list about skills; a skill imported, or listed by list_skills, joins
    it. A name the model could have read anywhere in its system prompts or its skill tools' descriptions counts as
    listed, whatever the form, and names compare by their words (report_writer is report-writer). With no catalog to
    hold them up to, the rule is not seen."""
    asked = _activations(trace, t)
    if not asked:
        return _not_seen("no skill was activated in this trace")
    harness = {_key(name) for name in _harness_names(trace)}
    listed = harness if harness & {_key(name) for name, *_ in asked} else set()
    listed |= {_key(name) for prompt in _prompts(trace, t) for name, _, _ in _catalog(prompt["text"])}
    tools = _skill_tools(trace, t)
    for body in tools:
        properties = (body.get("parameters") or body.get("input_schema") or body.get("inputSchema") or {})
        properties = properties.get("properties") if isinstance(properties, dict) else None
        for spec in (properties or {}).values():
            if isinstance(spec, dict) and isinstance(spec.get("enum"), list):
                listed |= {_key(value) for value in spec["enum"] if isinstance(value, str)}
    if not listed:
        return _not_seen("the trace shows no skill catalog to hold the activations up to", activations=len(asked))
    reads = _answered(trace, t) or []
    listed |= {_key(args["name"]) for _, name, args, _ in reads
               if name == IMPORTER and args and isinstance(args.get("name"), str)}
    context = " ".join([prompt["text"] for prompt in _prompts(trace, t)]
                       + [str(body.get("description") or "") for body in tools]
                       + [result["readable"] for result, name, _, _ in reads if name == LISTER])
    words = f" {' '.join(_words(context))} "
    unlisted = [(name, observation, field, path) for name, observation, field, path in asked
                if _key(name) and _key(name) not in listed and f" {_key(name)} " not in words]
    numbers = {"activations": len(asked), "unlisted": len(unlisted)}
    if unlisted:
        return _result("gap", f"{len(unlisted):,} of {plural(len(asked), 'skill activation')} "
                              f"{_verb(len(unlisted), 'asks', 'ask')} for a skill the catalog doesn't list",
                       [_ev(observation, f"{LOADER} asks for {_name(name)}, which no catalog lists", field, path)
                        for name, observation, field, path in unlisted], **numbers)
    return _result("met", f"{_all(len(asked), 'skill activation')} {_verb(len(asked), 'asks', 'ask')} for a skill the "
                          "catalog lists", **numbers)


# ---- SK-07: a skill loaded cut ---------------------------------------------------------------------------------------

@check
def sk_skill_truncated(trace: Trace, t: dict, rule: Rule) -> dict:
    """SK-07: a skill's activation result (load_skill, or a read of a SKILL.md) that the truncated-tool-output flag
    finds cut is a gap. It starts from the flag: without it, no result was cut. Met says only that no truncation marker
    was seen (M4): content dropped at a compaction isn't measured, and its summary says so; a skill cut without a marker
    isn't seen either."""
    reads = _reads(trace, t)
    bodies = [read for read in reads or [] if read["kind"] == "body"]
    if not bodies:
        return _no_history(reads, "no skill was loaded in this trace")
    cut = [read for read in bodies if read["result"]["cut"] is not None] if _flagged(t, "truncated-tool-output") else []
    numbers = {"loaded": len(bodies), "cut": len(cut)}
    if not cut:
        loaded = "the skill loaded" if len(bodies) == 1 else f"any of the {len(bodies):,} skills loaded"
        return _result("met", f"no truncation marker in {loaded} (skill content lost at a compaction isn't measured)",
                       **numbers)
    said = [read["result"]["cut"] for read in cut]
    amount = f"{sum(said):,} characters cut" if all(said) else "by an amount a result doesn't say"
    return _result(
        "gap", f"{len(cut):,} of {plural(len(bodies), 'skill')} loaded {_verb(len(cut), 'was', 'were')} cut before the "
               f"model saw {_verb(len(cut), 'it', 'them')} ({amount})",
        [_at_result(read["result"], f"{_name(read['skill'] or 'a skill')}: "
                                    + (f"cut {read['result']['cut']:,} characters" if read["result"]["cut"]
                                       else "cut, by an amount it doesn't say")) for read in cut], **numbers)
