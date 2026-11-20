"""The agent's anatomy: where each tool comes from (an MCP server, the file system, the shell, skills, the client…),
where each call goes, what the agent did in each folder, its configuration, and every turn as ordered steps.

Structure only: names, counts, sizes and folder patterns. File names, command arguments and results never leave this
module; labels follow the anatomy design's §4.1 (folders, scripts, skills, setting values)."""
from __future__ import annotations

import hashlib
import json
import re
import shlex
import statistics
from collections import Counter
from collections.abc import Callable
from pathlib import PurePosixPath

from .calls import Msg, at_input, signature
from .conversation import preview
from .load import Trace
from .privacy import find

SOURCES = ("mcp", "files", "shell", "skills", "client", "planning", "memory", "subagents", "platform", "other")
KINDS = ("knowledge", "web", "data", "documents", "actions", "other")
CATEGORY = {"mcp": "s1", "files": "s2", "shell": "s2", "skills": "s3", "client": "s4"}   # every other source: s5
HIDDEN = "{hidden}"
NAME = "{name}"                                        # a label from the traces that isn't plain enough to show
TEXT_VALUE = "(text)"
BUILTIN = {
    "files": ("ls", "read_file", "write_file", "edit_file", "glob", "grep"),
    "shell": ("execute", "bash", "shell", "run_command"),
    "skills": ("load_skill", "read_skill_file", "import_skill", "list_skills"),
    "planning": ("write_todos", "read_todos"),
    "memory": ("edit_memory", "save_memory", "search_memory"),
    "subagents": ("task",),
}
BUILTIN_SOURCE = {name: source for source, names in BUILTIN.items() for name in names}
FILE_ACTIONS = {"read_file": "read", "ls": "list", "glob": "list", "grep": "search", "write_file": "write",
                "edit_file": "edit"}
SOURCE_ACTIONS = {"mcp": "read", "skills": "read", "shell": "run", "subagents": "run", "client": "send",
                  "planning": "plan"}
MEMORY_READS = ("search_memory",)                     # every other memory tool writes
FILE_TOOLS = ("read_file", "write_file", "edit_file")  # they act on one file: a path's last segment is its name
SKILL_READERS = ("read_skill_file",)
PATH_KEYS = ("file_path", "path", "absolute_file_path", "filepath", "file", "dir", "directory", "cwd")
COMMAND_KEYS = ("command", "cmd", "code")
FILE_STATS = ("read", "write", "edit", "list", "search", "run", "other", "evicted", "read_back")
MCP_NAME = re.compile(r"^mcp__([^_].*?)__(.+)$")
UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)
HEX_ID = re.compile(r"^[0-9a-f]{12,}$", re.IGNORECASE)
DIGITS = re.compile(r"\d{6,}")
SLUG = re.compile(r"^[A-Za-z0-9_.-]{1,40}$")
LABEL = re.compile(r"^[A-Za-z0-9_.-]{1,60}$")         # skills, servers and scripts as the report may name them
KEY = re.compile(r"^[A-Za-z0-9_-]{1,40}$")             # a setting's key
TOKEN = re.compile(r"^[A-Za-z0-9_-]{1,24}$")
EXTENSION = re.compile(r"\.[A-Za-z0-9]{1,8}$")
SCRIPT = re.compile(r"\.(?:py|sh|js|ts)$")
OPERATORS = set(";&|\n")
HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")
PROGRAM = re.compile(r"^[A-Za-z_.][A-Za-z0-9_.+-]{0,39}$")
REDIRECT = re.compile(r"\d*>&\d+|&>>?")             # 2>&1 and &>: not command separators
ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
SAMPLING_KEYS = ("temperature", "top_p", "max_tokens", "max_completion_tokens", "reasoning_effort")
SANDBOX_LEAVES = 12
WALK_DEPTH, WALK_ITEMS = 12, 500


# ---- sources, actions and labels --------------------------------------------------------------------------------

def classify(name: str, mcp_map: dict[str, str], client_tools: set[str]) -> tuple[str, str | None]:
    """A tool's source and, for an MCP tool, its server: its name, then the configuration, then well-known names."""
    found = MCP_NAME.match(name)
    if found:
        return "mcp", _vetted(found.group(1)) or NAME
    if name in mcp_map:
        return "mcp", mcp_map[name]
    if name in client_tools:
        return "client", None
    return BUILTIN_SOURCE.get(name, "other"), None


def action_of(name: str, source: str) -> str:
    if source == "files":
        return FILE_ACTIONS.get(name, "other")
    if source == "memory":
        return "read" if name in MEMORY_READS else "write"
    return SOURCE_ACTIONS.get(source, "other")


def _identifier(segment: str) -> bool:
    return bool(UUID.match(segment) or HEX_ID.match(segment) or DIGITS.search(segment))


def folder_of(path: str, is_file: bool = False) -> str | None:
    """A path's folder pattern: its directory, cut to two segments (three when the second is an identifier), with
    identifiers as {id}, a home folder's owner as {user} and anything that isn't plain ASCII as {name}."""
    if not isinstance(path, str) or not path.startswith("/"):
        return None
    parts = [p for p in path.split("/") if p]
    if not parts:
        return None
    if is_file or EXTENSION.search(parts[-1]):
        parts = parts[:-1]
    if not parts:
        return "/"
    home = parts[0] in ("home", "Users")
    keep = parts[:3] if len(parts) >= 3 and (home or _identifier(parts[1])) else parts[:2]
    out = []
    for i, segment in enumerate(keep):
        if i == 1 and home:
            out.append("{user}")
        elif _identifier(segment):
            out.append("{id}")
        elif not SLUG.match(segment):
            out.append("{name}")
        else:
            out.append(segment)
    return "/" + "/".join(out)


def _vetted(text) -> str | None:
    """A label from the traces as the report may show it: plain ASCII with no personal-data shape; else None."""
    return text if isinstance(text, str) and LABEL.match(text) and not find(text) else None


def _add(items: list, value) -> None:
    if value and value not in items:
        items.append(value)


def _without_heredocs(command: str) -> str:
    """The command without the bodies of its here-documents: their lines are data, not commands."""
    out, end = [], None
    for line in command.split("\n"):
        if end is not None:
            end = None if line.strip() == end else end
            continue
        out.append(line)
        found = HEREDOC.search(line)
        end = found.group(2) if found else None
    return "\n".join(out)


def _segments(command: str) -> list[list[str]]:
    """A command's words, split into simple commands at `;`, `&&`, `||`, `|` and newlines outside quotes, here-document
    bodies dropped. With unbalanced quotes, only its first word: what follows can't be told from quoted text."""
    command = REDIRECT.sub(" > ", _without_heredocs(command))
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|\n")
        lexer.whitespace = " \t\r"
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return [command.split()[:1]]
    segments, current = [], []
    for token in tokens:
        if token and set(token) <= OPERATORS:
            segments.append(current)
            current = []
        else:
            current.append(token)
    return [s for s in [*segments, current] if s]


def _command(command: str) -> tuple[dict, list[str]]:
    """command_parts, and the absolute paths of the scripts it runs (for finding their skill; never stored)."""
    programs, scripts, folders, script_paths = [], [], [], []
    cwd = None
    for words in _segments(command if isinstance(command, str) else ""):
        while words and (words[0] == "sudo" or ASSIGNMENT.match(words[0])):
            words = words[1:]
        if not words:
            continue
        if words[0] == "cd":
            if len(words) > 1 and words[1].startswith("/"):
                cwd = words[1].rstrip("/") or "/"
                _add(folders, folder_of(cwd))
            continue
        first = words[0]
        name = PurePosixPath(first).name
        if not SCRIPT.search(first) and PROGRAM.match(name):
            programs.append(name)
        for word in words if SCRIPT.search(first) else words[1:]:
            if SCRIPT.search(word):
                full = word if word.startswith("/") else (f"{cwd}/{word}" if cwd else None)
                if full and "/skills/" in full and _vetted(PurePosixPath(word).name):
                    scripts.append(PurePosixPath(word).name)
                    script_paths.append(full)
                else:
                    where = folder_of(full, is_file=True) if full else None
                    scripts.append(f"a script in {where}" if where else "a script")
                if full:
                    _add(folders, folder_of(full, is_file=True))
            elif word.startswith("/"):
                _add(folders, folder_of(word))
    return {"programs": programs, "scripts": scripts, "folders": folders}, script_paths


def command_parts(command: str) -> dict:
    """A shell command's programs, scripts and folders; its arguments are dropped."""
    return _command(command)[0]


def _value(value):
    """A setting's value as the report may show it: booleans, numbers and short tokens; anything else is (text)."""
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, str) and TOKEN.match(value):
        return value
    return TEXT_VALUE


# ---- the configuration --------------------------------------------------------------------------------------------

def _dicts(value, depth: int = 0):
    if depth > WALK_DEPTH:
        return
    if isinstance(value, dict):
        yield value
        for inner in value.values():
            yield from _dicts(inner, depth + 1)
    elif isinstance(value, list):
        for inner in value[:WALK_ITEMS]:
            yield from _dicts(inner, depth + 1)


def _inputs(trace: Trace):
    for node in trace.nodes:
        if node.layer != "harness":
            continue
        value = node.raw.get("input")
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                continue
        yield value


def _leaves(value, prefix: str = ""):
    if isinstance(value, dict):
        for key, inner in value.items():
            key = key if isinstance(key, str) and KEY.match(key) else NAME
            yield from _leaves(inner, f"{prefix}.{key}" if prefix else key)
    else:
        yield prefix, _value(value)


def config_of(trace: Trace) -> dict:
    """What the harness's spans say about the agent: MCP tools by server, client tools, offered skills, the sandbox's
    settings, subagents and the middleware hooks in the order they first ran."""
    mcp: dict[str, str] = {}
    client: list[str] = []
    skills: list[str] = []
    sandbox, subagents = None, None
    for value in _inputs(trace):
        for item in _dicts(value):
            if isinstance(item.get("server"), str) and isinstance(item.get("tool"), str) \
                    and item.get("kind", "mcp") == "mcp":
                mcp.setdefault(item["tool"], _vetted(item["server"]) or NAME)
            for key, inner in item.items():
                low = str(key).lower()
                if "client_tools" in low and isinstance(inner, list):
                    for name in inner:
                        _add(client, name if isinstance(name, str) else None)
                elif low == "sandbox" and isinstance(inner, dict):
                    leaves = [[k, v] for k, v in _leaves(inner)]
                    if sandbox is None or len(leaves) > len(sandbox):      # the agent's own, not a plan's stub
                        sandbox = leaves
                elif low == "subagents" and isinstance(inner, list) and subagents is None:
                    subagents = len(inner)
                elif "skill" in low and isinstance(inner, list) and inner and all(isinstance(s, str) for s in inner):
                    for name in inner:
                        _add(skills, _vetted(name))
    hooks: dict[str, list[str]] = {}
    for node in sorted((n for n in trace.nodes if n.layer == "middleware" and "." in n.name), key=lambda n: n.start):
        cls, hook = node.name.rsplit(".", 1)
        _add(hooks.setdefault(hook, []), cls)
    return {"mcp": mcp, "client_tools": client, "skills_offered": skills, "sandbox": (sandbox or [])[:SANDBOX_LEAVES],
            "subagents": subagents, "hooks": hooks}


# ---- the turns ----------------------------------------------------------------------------------------------------

def _args(raw) -> dict | None:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        value = json.loads(raw)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _skill_of(path: str, names: set[str]) -> str | None:
    """The skill a path under /skills/ belongs to: the first or second segment after it that names a skill."""
    parts = [p for p in path.split("/") if p]
    if "skills" not in parts:
        return None
    after = parts[parts.index("skills") + 1:]
    found = next((p for p in after[:2] if p in names), None)
    return (_vetted(found) or NAME) if found else None


def _turn_base(text: str, seen: Counter) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    repeats = seen[digest]
    seen[digest] += 1
    return digest if not repeats else f"{digest}#{repeats}"


def _keys(turns: list[dict]) -> None:
    """A turn's key: its user message (counting repeats), then what its first step did — the first call's name and
    arguments, or the answer's length. The same turn replayed in another trace keeps its key; another turn with the
    same message doesn't, even when the histories start at different turns."""
    for turn in turns:
        first = turn["steps"][0] if turn["steps"] else None
        mark = "" if first is None else first["calls"][0]["sig"] if first["calls"] else f"a{first['text_chars']}"
        turn["key"] = f"{turn.pop('base')}~{mark}"


class _Builder:
    """Turns the messages of a trace's fullest model call into turns of steps of calls."""

    def __init__(self, classify_one: Callable[[str], tuple[str, str | None]], skills: set[str]):
        self.classify_one, self.skills = classify_one, skills

    def call(self, name: str, raw_args, call_id: str | None) -> dict:
        source, server = self.classify_one(name)
        args = _args(raw_args)
        folders, programs, scripts, skill = [], [], [], None
        if args:
            if source == "shell":
                command = next((args[k] for k in COMMAND_KEYS if isinstance(args.get(k), str)), "")
                parts, script_paths = _command(command)
                folders, programs, scripts = list(parts["folders"]), parts["programs"], parts["scripts"]
                skill = next((s for p in script_paths if (s := _skill_of(p, self.skills))), None)
            for key in PATH_KEYS:
                value = args.get(key)
                if isinstance(value, str) and value.startswith("/"):
                    _add(folders, folder_of(value, is_file=name in FILE_TOOLS or "file" in key))
                    skill = skill or _skill_of(value, self.skills)
            if source == "skills" and isinstance(args.get("name"), str):
                skill = _vetted(args["name"]) or NAME
        folder = folders[0] if folders else None
        if source == "mcp":
            place = f"mcp:{server}"
        elif source == "files":
            place = f"files:{folder}" if folder else "files"
        else:
            place = source
        return {"tool": name, "source": source, "server": server, "place": place, "action": action_of(name, source),
                "folder": folder, "folders": folders, "programs": programs, "scripts": scripts, "skill": skill,
                "out_chars": len(raw_args) if isinstance(raw_args, str) else 0, "result_chars": 0, "escaped": False,
                "evicted": False, "evicted_to": None, "read_back": False, "truncated": False, "cut": 0,
                "error": False, "dur_s": None, "call_id": call_id, "sig": signature(name, raw_args)}

    @staticmethod
    def result(call: dict, msg: Msg, found: dict | None) -> None:
        call["result_chars"] = found["chars"] if found else len(msg.text)
        if found:
            call["escaped"], call["error"] = bool(found["escaped"]), bool(found["error"])
            call["evicted"] = bool(found["evicted"])
            call["evicted_to"] = folder_of(found["evicted_path"], is_file=True) if found.get("evicted_path") else None
            call["read_back"] = bool(found.get("read_back_chars"))
            call["truncated"] = found["truncated_more"] is not None
            call["cut"] = found["truncated_more"] or 0
        call["answered"] = True

    def turns(self, msgs: list[Msg], results: list[dict]) -> list[dict]:
        turns: list[dict] = []
        current, pending, seen, k = None, [], Counter(), 0
        for m in msgs:
            if m.role == "system":
                continue
            if m.role == "user":
                current = {"index": len(turns) + 1, "base": _turn_base(m.text, seen), "steps": []}
                turns.append(current)
                pending = []
                continue
            if current is None:                       # history that starts before any user message
                current = {"index": 0, "base": _turn_base("", seen), "steps": []}
                turns.append(current)
            if m.role == "assistant":
                ids = list(m.tool_call_ids) + [None] * (len(m.tool_calls) - len(m.tool_call_ids))
                pending = [self.call(name, args, cid) for (name, args), cid in zip(m.tool_calls, ids, strict=False)]
                current["steps"].append({"n": len(current["steps"]) + 1, "calls": pending, "text_chars": len(m.text),
                                         **at_input(m, whole=True)})    # a step is its message's calls, not its text
                continue
            found = results[k] if k < len(results) else None
            k += 1
            waiting = [c for c in pending if not c.get("answered")]
            match = (next((c for c in waiting if m.call_id and c["call_id"] == m.call_id), None)
                     or next((c for c in waiting if m.name and c["tool"] == m.name), None)
                     or (waiting[0] if waiting else None))
            if match is not None:
                self.result(match, m, found)
        return turns


def _close(turns: list[dict], calls: list[dict], builder: _Builder) -> None:
    """The fullest call's own output ends the current turn: its tool calls, or its answer. (A later, shorter call,
    such as one that titles the chat, isn't part of the turn.)"""
    if not turns or not calls:
        return
    source = max(calls, key=lambda c: c["messages_in"])
    made = [builder.call(name, "", None) for name in source["tool_calls_out"]]
    for call, sig in zip(made, source.get("tool_calls_sig") or [], strict=False):
        call["sig"] = sig
    turns[-1]["steps"].append({"n": len(turns[-1]["steps"]) + 1, "calls": made,
                               "text_chars": 0 if made else source["text_out_chars"]})


def _timings(turns: list[dict], spans: list[dict]) -> None:
    """Durations from TOOL spans: by tool_call_id, else (the current turn only) by name in order."""
    by_id = {s["call_id"]: s for s in spans if s.get("call_id")}
    used = set()
    for turn in turns:
        for step in turn["steps"]:
            for call in step["calls"]:
                span = by_id.get(call["call_id"]) if call["call_id"] else None
                if span:
                    call["dur_s"] = span["dur_s"]
                    used.add(span["id"])
    if turns:
        queue = [s for s in spans if s["id"] not in used]
        for step in turns[-1]["steps"]:
            for call in step["calls"]:
                if call["dur_s"] is None:
                    span = next((s for s in queue if s["name"] == call["tool"]), None)
                    if span:
                        call["dur_s"] = span["dur_s"]
                        queue.remove(span)
    for turn in turns:
        for step in turn["steps"]:
            for call in step["calls"]:
                for transient in ("call_id", "answered", "sig"):
                    call.pop(transient, None)


# ---- summaries ----------------------------------------------------------------------------------------------------

def _offered(tools: list, classify_one) -> list[dict]:
    rows = []
    for schema in tools or []:
        if not isinstance(schema, dict):
            continue
        fn = schema.get("function") if isinstance(schema.get("function"), dict) else schema
        name = str(fn.get("name") or "?")
        params = fn.get("parameters") or fn.get("input_schema") or {}
        props = params.get("properties") if isinstance(params, dict) else None
        required = params.get("required") if isinstance(params, dict) else None
        required = set(required) if isinstance(required, list) else set()
        source, server = classify_one(name)
        rows.append({"name": name, "source": source, "server": server,
                     "schema_chars": len(json.dumps(schema, ensure_ascii=False)),
                     "params": [p + ("*" if p in required else "") for p in props] if isinstance(props, dict) else [],
                     "description": preview(str(fn.get("description") or ""))[:120]})
    return rows


def _durations(values: list[float]) -> dict | None:
    return {"median": round(statistics.median(values), 3), "max": round(max(values), 3)} if values else None


def _place() -> dict:
    return {"calls": 0, "in_chars": 0, "out_chars": 0, "errors": 0, "tools": Counter(), "actions": Counter(),
            "turns": set()}


def _tool_stats() -> dict:
    return {"calls": 0, "result_chars": 0, "max_result_chars": 0, "escaped": 0, "evicted": 0, "truncated": 0,
            "errors": 0, "durations": []}


def summarize(turns: list[dict], offered: list[dict], config: dict) -> dict:
    """Tools, MCP servers, folders, the shell, skills and places, counted from the turns' calls."""
    rows = {t["name"]: {**t, "offered": True} for t in offered}
    stats = {name: _tool_stats() for name in rows}
    places: dict[str, dict] = {}
    files: dict[str, dict] = {}
    shell = {"calls": 0, "programs": Counter(), "scripts": Counter(), "errors": 0, "durations": []}
    seen_skills: dict[str, dict] = {}

    def folder(name: str) -> dict:
        return files.setdefault(name, dict.fromkeys(FILE_STATS, 0))

    def count(call: dict, turn: int) -> None:
        name = call["tool"]
        if name not in rows:
            rows[name] = {"name": name, "source": call["source"], "server": call["server"], "schema_chars": 0,
                          "params": [], "description": "", "offered": False}
            stats[name] = _tool_stats()
        s = stats[name]
        s["calls"] += 1
        s["result_chars"] += call["result_chars"]
        s["max_result_chars"] = max(s["max_result_chars"], call["result_chars"])
        for key in ("escaped", "evicted", "truncated"):
            s[key] += bool(call[key])
        s["errors"] += bool(call["error"])
        if call["dur_s"] is not None:
            s["durations"].append(call["dur_s"])
        p = places.setdefault(call["place"], _place())
        p["calls"] += 1
        p["in_chars"] += call["result_chars"]
        p["out_chars"] += call["out_chars"]
        p["errors"] += bool(call["error"])
        p["tools"][name] += 1
        p["actions"][call["action"]] += 1
        p["turns"].add(turn)

    def locate(call: dict) -> None:
        if call["source"] == "files":
            if call["folder"]:
                folder(call["folder"])[call["action"] if call["action"] in FILE_STATS else "other"] += 1
        else:
            for f in call["folders"]:
                folder(f)["run" if call["source"] == "shell" else "other"] += 1
        if call["evicted_to"]:
            folder(call["evicted_to"])["evicted"] += 1
            folder(call["evicted_to"])["read_back"] += call["read_back"]
        if call["source"] == "shell":
            shell["calls"] += 1
            shell["errors"] += bool(call["error"])
            shell["programs"].update(call["programs"])
            shell["scripts"].update(call["scripts"])
            if call["dur_s"] is not None:
                shell["durations"].append(call["dur_s"])

    def skill(call: dict) -> None:
        if not call["skill"]:
            return
        entry = seen_skills.setdefault(call["skill"], {"loaded": None, "files_read": 0, "scripts_run": 0,
                                                       "imported": False})
        if call["tool"] == "load_skill":
            if entry["loaded"] is None or call["result_chars"] > entry["loaded"]["chars"]:
                entry["loaded"] = {"chars": call["result_chars"], "cut": call["cut"]}
        elif call["tool"] == "import_skill":
            entry["imported"] = True
        elif call["tool"] in SKILL_READERS or (call["source"] == "files" and call["action"] == "read"):
            entry["files_read"] += 1
        elif call["source"] == "shell":
            entry["scripts_run"] += 1

    for turn in turns:
        for step in turn["steps"]:
            for call in step["calls"]:
                count(call, turn["index"])
                locate(call)
                skill(call)

    order = {source: i for i, source in enumerate(SOURCES)}
    tools = sorted(({**row, **{k: v for k, v in stats[name].items() if k != "durations"},
                     "timed": len(stats[name]["durations"]), "dur_s": _durations(stats[name]["durations"])}
                    for name, row in rows.items()),
                   key=lambda t: (order.get(t["source"], len(SOURCES)), t["server"] or "", -t["calls"], t["name"]))
    servers: dict[str, dict] = {}
    for t in tools:
        if t["source"] != "mcp" or not t["server"]:
            continue
        server = servers.setdefault(t["server"], {"tools": [], "schema_chars": 0, "calls": 0, "result_chars": 0,
                                                  "escaped": 0, "evicted": 0, "errors": 0, "idle": []})
        server["tools"].append(t["name"])
        server["schema_chars"] += t["schema_chars"]
        for key in ("calls", "result_chars", "escaped", "evicted", "errors"):
            server[key] += t[key]
        if t["offered"] and not t["calls"]:
            server["idle"].append(t["name"])
    return {
        "tools": tools, "servers": servers, "files": dict(sorted(files.items())),
        "shell": {"calls": shell["calls"], "programs": dict(shell["programs"].most_common()),
                  "scripts": dict(shell["scripts"].most_common()), "errors": shell["errors"],
                  "timed": len(shell["durations"]), "dur_s": _durations(shell["durations"])},
        "skills": {"offered": list(config.get("skills_offered") or []), "seen": seen_skills},
        "places": {key: {**p, "tools": dict(p["tools"].most_common()), "actions": dict(p["actions"].most_common()),
                         "turns": sorted(p["turns"])} for key, p in places.items()},
    }


# ---- across a batch: configurations and their distinct turns ----------------------------------------------------

def distinct_turns(traces: list[dict]) -> list[tuple[str, dict]]:
    """(trace label, turn) for every turn the traces show, once. Traces of one session replay its earlier turns: of a
    turn's copies, one with timed calls wins, else the one with more steps, else the later trace's."""
    chosen: dict[tuple, tuple[tuple, str, dict]] = {}
    for position, trace in enumerate(traces):
        session = trace.get("session_key") or f"trace:{trace['label']}"
        for turn in (trace.get("agent") or {}).get("turns") or []:
            key = (session, turn["key"])
            timed = any(c["dur_s"] is not None for step in turn["steps"] for c in step["calls"])
            score = (timed, len(turn["steps"]), position)
            if key not in chosen or score > chosen[key][0]:
                chosen[key] = (score, trace["label"], turn)
    return [(label, turn) for _, label, turn in chosen.values()]


def _merge_config(configs: list[dict]) -> dict:
    """One configuration's settings: a value its traces share, else every distinct value."""
    merged: dict = {}
    for key in configs[0] if configs else []:
        values = [c.get(key) for c in configs]
        if all(v == values[0] for v in values):
            merged[key] = values[0]
        elif isinstance(values[0], list):
            merged[key] = []
            for value in values:
                for item in value or []:
                    _add(merged[key], item)
        elif isinstance(values[0], dict):
            merged[key] = {}
            for value in values:
                for inner_key, inner in (value or {}).items():
                    if isinstance(inner, list):
                        for item in inner:
                            _add(merged[key].setdefault(inner_key, []), item)
                    else:
                        merged[key].setdefault(inner_key, inner)
        else:
            merged[key] = [v for i, v in enumerate(values) if v not in values[:i]]
    return merged


def configurations(traces: list[dict]) -> list[dict]:
    """The batch's agent configurations: traces whose model calls offer the same tools are one agent, keyed agent-1,
    agent-2… in order of appearance, each summed over its distinct turns. Sets each trace's agent_key."""
    groups: dict[tuple, list[dict]] = {}
    for trace in traces:
        offered = tuple((trace.get("agent") or {}).get("offered") or [])
        trace["agent_key"] = None
        if offered:
            groups.setdefault(offered, []).append(trace)
    out: list[dict] = []
    first: set[str] | None = None
    for number, (offered, members) in enumerate(groups.items(), 1):
        key = f"agent-{number}"
        for trace in members:
            trace["agent_key"] = key
        first = set(offered) if first is None else first
        turns = distinct_turns(members)
        rows = [{k: row[k] for k in ("name", "source", "server", "schema_chars", "params", "description")}
                for row in members[0]["agent"]["tools"] if row["offered"]]
        config = _merge_config([trace["agent"]["config"] for trace in members])
        out.append({"key": key, "traces": [trace["label"] for trace in members], "tools_offered": list(offered),
                    "differs": {"added": sorted(set(offered) - first), "missing": sorted(first - set(offered))},
                    "turns": [{"trace": label, "turn": turn["index"], "steps": len(turn["steps"])}
                              for label, turn in turns],
                    "config": config, **summarize([turn for _, turn in turns], rows, config)})
    return out


# ---- for the report: Claude's overrides and hidden labels --------------------------------------------------------

def resolve_turns(digest: dict, refs: list[dict]) -> list[tuple[str, dict]]:
    """(trace label, turn) for a configuration's turn references."""
    by_label = {t["label"]: t for t in digest.get("traces") or []}
    out = []
    for ref in refs:
        turns = ((by_label.get(ref["trace"]) or {}).get("agent") or {}).get("turns") or []
        turn = next((t for t in turns if t["index"] == ref["turn"]), None)
        if turn is not None:
            out.append((ref["trace"], turn))
    return out


def _resourced(call: dict, overrides: dict[str, str]) -> dict:
    source = overrides.get(call["tool"])
    if not source or source == call["source"] or source == "mcp":
        return dict(call)
    place = (f"files:{call['folder']}" if call.get("folder") else "files") if source == "files" else source
    return {**call, "source": source, "server": None, "place": place, "action": action_of(call["tool"], source)}


def reclassify(agent: dict, turns: list[dict], overrides: dict[str, str]) -> tuple[dict, list[dict]]:
    """A configuration and its turns with Claude's source overrides applied: each call's source, place and action
    re-derived, then the configuration's tables summed again."""
    turns = [{**turn, "steps": [{**step, "calls": [_resourced(c, overrides) for c in step["calls"]]}
                                for step in turn["steps"]]} for turn in turns]
    if not overrides:
        return agent, turns
    offered = [{k: row[k] for k in ("name", "source", "server", "schema_chars", "params", "description")}
               | ({"source": overrides[row["name"]], "server": None}
                  if overrides.get(row["name"]) not in (None, "mcp") else {})
               for row in agent.get("tools") or [] if row["offered"]]
    return {**agent, **summarize(turns, offered, agent.get("config") or {})}, turns


def hider(labels: set[str]) -> Callable[[str], str]:
    """Replaces every hidden label, as a whole word (not inside a longer word or number), with {hidden}: a tool's
    server in mcp__<server>__<tool>, a segment of a folder pattern or a place, or a label inside prose."""
    words = sorted({label for label in labels if isinstance(label, str) and label}, key=len, reverse=True)
    pattern = re.compile("|".join(rf"(?<![A-Za-z0-9]){re.escape(word)}(?![A-Za-z0-9])" for word in words)) \
        if words else None

    def hide(text):
        return pattern.sub(HIDDEN, text) if pattern and isinstance(text, str) else text

    return hide


def _remap(mapping: dict, rename) -> dict:
    """A mapping with renamed keys; keys that now collide have their numbers added."""
    out: dict = {}
    for key, value in mapping.items():
        new = rename(key)
        if new in out and isinstance(value, dict) and isinstance(out[new], dict):
            out[new] = {k: (v + out[new][k] if isinstance(v, int) and not isinstance(v, bool)
                            and isinstance(out[new].get(k), int) else out[new].get(k, v)) for k, v in value.items()}
        elif new in out and isinstance(value, int):
            out[new] += value
        else:
            out[new] = value
    return out


def hide_labels(agent: dict, turns: list[dict], labels: set[str]) -> tuple[dict, list[dict]]:
    """A configuration and its turns with every label Claude listed under `hide` shown as {hidden} (see hider)."""
    if not labels:
        return agent, turns
    h = place = hider(labels)
    shell, skills, config = agent.get("shell") or {}, agent.get("skills") or {}, agent.get("config") or {}
    hidden = {
        **agent,
        "places": _remap({k: {**v, "tools": _remap(v["tools"], h)} for k, v in (agent.get("places") or {}).items()},
                         place),
        "files": _remap(agent.get("files") or {}, h),
        "servers": _remap({k: {**v, "tools": [h(t) for t in v["tools"]], "idle": [h(t) for t in v["idle"]]}
                           for k, v in (agent.get("servers") or {}).items()}, h),
        "tools": [{**row, "name": h(row["name"]), "server": h(row["server"])} for row in agent.get("tools") or []],
        "shell": {**shell, "programs": _remap(shell.get("programs") or {}, h),
                  "scripts": _remap(shell.get("scripts") or {}, h)},
        "skills": {"offered": [h(s) for s in skills.get("offered") or []],
                   "seen": _remap(skills.get("seen") or {}, h)},
        "config": {**config, "sandbox": [[h(k), h(v)] for k, v in config.get("sandbox") or []],
                   "client_tools": [h(t) for t in config.get("client_tools") or []],
                   "models": [h(m) for m in config.get("models") or []],
                   "hooks": {hook: [h(c) for c in classes] for hook, classes in (config.get("hooks") or {}).items()}},
        "tools_offered": [h(t) for t in agent.get("tools_offered") or []],
        "differs": {k: [h(t) for t in v] for k, v in (agent.get("differs") or {}).items()},
    }
    calls = ("tool", "server", "folder", "skill")
    turns = [{**turn, "steps": [{**step, "calls": [
        {**c, **{k: h(c[k]) for k in calls}, "place": place(c["place"]), "folders": [h(f) for f in c["folders"]],
         "programs": [h(p) for p in c["programs"]], "scripts": [h(s) for s in c["scripts"]]}
        for c in step["calls"]]} for step in turn["steps"]]} for turn in turns]
    return hidden, turns


def labels_of(digest: dict) -> set[str]:
    """Every label the report's agent section can show: tools, servers, folders and their segments, places,
    programs, scripts, skills, text settings, client tools, models and middleware classes. `hide` must name one."""
    labels: set[str] = set()
    for trace in digest.get("traces") or []:
        a = trace.get("agent") or {}
        labels.update(row["name"] for row in a.get("tools") or [])
        labels.update(a.get("servers") or {})
        for folder in a.get("files") or {}:
            labels.add(folder)
            labels.update(p for p in folder.split("/") if p)
        labels.update(p for p in a.get("places") or {} if ":" in p)     # a bare source is never the partner's word
        shell = a.get("shell") or {}
        labels.update(shell.get("programs") or {})
        labels.update(shell.get("scripts") or {})
        skills = a.get("skills") or {}
        labels.update(skills.get("offered") or [])
        labels.update(skills.get("seen") or {})
        config = a.get("config") or {}
        for key, value in config.get("sandbox") or []:
            labels.add(str(key))
            if isinstance(value, str):
                labels.add(value)
        labels.update(config.get("client_tools") or [])
        labels.update(config.get("models") or [])
        for classes in (config.get("hooks") or {}).values():
            labels.update(classes)
    return labels


def _sampling(calls: list[dict]) -> list[list]:
    found: list[list] = []
    for c in calls:
        for key in SAMPLING_KEYS:
            if key in (c.get("params") or {}):
                _add(found, [key, _value(c["params"][key])])
    return found


def trace_anatomy(trace: Trace, d: dict, msgs: list[Msg], tools: list) -> dict:
    """One trace's anatomy, from its fullest model call's messages and tool schemas (`msgs`, `tools`) and what the
    digest already holds about it (`d`: conversation, tool spans, model calls)."""
    config = config_of(trace)
    offered_names = {str((s.get("function") if isinstance(s.get("function"), dict) else s).get("name"))
                     for s in tools or [] if isinstance(s, dict)}
    config["mcp"] = {tool: server for tool, server in config["mcp"].items()
                     if f"mcp__{server}__{tool}" not in offered_names}     # the MCP tool goes by its prefixed name
    client = set(config["client_tools"])

    def classify_one(name: str) -> tuple[str, str | None]:
        return classify(name, config["mcp"], client)

    talk = d.get("conversation") or {}
    loaded = {args["name"] for m in msgs for name, raw in m.tool_calls
              if BUILTIN_SOURCE.get(name) == "skills" and (args := _args(raw)) and isinstance(args.get("name"), str)}
    builder = _Builder(classify_one, set(config["skills_offered"]) | loaded)
    turns = builder.turns(msgs, talk.get("tool_results") or [])
    calls = d.get("llm_calls") or []
    _close(turns, calls, builder)
    _keys(turns)
    _timings(turns, d.get("tool_spans") or [])
    offered = _offered(tools, classify_one)
    config = {**config, "models": sorted({str(c["model"]) for c in calls if c.get("model")}),
              "sampling": _sampling(calls)}
    return {"config": config, "offered": sorted(r["name"] for r in offered), "turns": turns,
            **summarize(turns, offered, config)}
