"""Conversations compiled from their drafts: the turns up to the question asked at turn k, replayed or live.

A conversation's turns are one mined session's (`input: {session, k}`: the session's turns at k = 1…k), or written
(`input.turns`). Each message compiles as follows:
- **A user's** `{source}` takes the candidate's masked words when the engine finds them clean, else BLD-not-clean.
  `{text, source}` keeps the origin `log` (`import` for a question) when the text is the candidate's after
  privacy.yaml's substitutions and is clean; otherwise it is `authored`, and the case is `rewritten`. A user's
  documents are its own, else the candidate's.
- **An assistant's** `{source}` takes the turn's answer, which must be clean, and its tool calls as mined (a result cut
  at TOOL_RESULT_MAX_CHARS, arguments at TOOL_ARGS_MAX_CHARS, or an answer at ANSWER_MAX_CHARS, is CNV-replay-cut).
- **In live mode,** no turn keeps an assistant.
- **With `inherits`,** the last turn asks the parent's compiled question, and the case takes the parent's expected (its
  own rubric items and checks appended), negative, as_of and as_of_mode.

Every candidate a message names is one of the case's sources, with the turn it is used at.
"""
from __future__ import annotations

import copy
import json
import unicodedata
from collections.abc import Mapping, Sequence

from .limits import ANSWER_MAX_CHARS, MAX_VERBATIM_USER_CHARS, TOOL_ARGS_MAX_CHARS, TOOL_RESULT_MAX_CHARS
from .masking import MASK_TOKEN, Masker
from .model import MESSAGE_ORIGINS
from .packs import Pack
from .rules import Problem, problem

ORIGIN_OF = {"turn": "log", "question": "import"}       # a message's origin, by the kind of candidate it comes from


def compile_conversation(draft: Mapping, where: str, *, candidates: Mapping[str, dict], parent: Mapping | None,
                         masker: Masker, pack: Pack, substitutions: Sequence[tuple[str, str]],
                         max_verbatim_user_chars: int = MAX_VERBATIM_USER_CHARS) -> tuple[dict | None, list[Problem]]:
    """The compiled conversation, or None when it can't be (the problems say why). `parent` is the compiled qa case
    the draft inherits, or None for a draft that inherits none."""
    found: list[Problem] = []
    sources: list[dict] = []
    rewritten = False
    given = draft["input"]
    mode = given["mode"]

    def report(rule: str, message: str) -> None:
        found.append(problem(rule, where, message))

    def substituted(text: str) -> str:
        for old, new in substitutions:
            text = text.replace(old, new)
        return text

    def candidate(source: str, path: str, kinds: tuple[str, ...]) -> dict | None:
        record = candidates.get(source)
        if record is None:
            report("BLD-unknown-from", f"{path}.source: {source}: no such candidate (list and show name them)")
        elif record["kind"] not in kinds:
            report("BLD-from-kind", f"{path}.source: {source} is a {record['kind']}: this message comes from a "
                                    f"{' or a '.join(kinds)}")
        else:
            return record
        return None

    def cite(record: Mapping, n: int) -> None:
        entry = {"source": record["source"], "candidate": record["id"], "turn": n}
        if record["kind"] == "question":
            entry["row"] = record["row"]
        else:
            entry.update(trace=record["trace"], observation=record["observation"], session=record.get("session"))
        if entry not in sources:
            sources.append(entry)

    def user(message: Mapping, n: int, path: str) -> dict | None:
        nonlocal rewritten
        source, text, declared = message.get("source"), message.get("text"), message.get("origin")
        own = {"documents": copy.deepcopy(list(message["documents"]))} if message.get("documents") is not None else {}
        if source is None:
            if declared in ("log", "import"):
                report("CNV-log-altered", f"{path}: origin {declared}, but the message names no source")
                return None
            return {"text": text, "origin": "authored", **own}
        record = candidate(source, path, ("turn", "question"))
        if record is None:
            return None
        theirs = record["user"]["text"] if record["kind"] == "turn" else record["question"]["text"]
        documents = own or ({"documents": copy.deepcopy(record["user"]["documents"])}
                            if record["kind"] == "turn" and record["user"].get("documents") else {})
        short = record["kind"] == "question" or record["user"]["chars"] <= max_verbatim_user_chars
        clean = "clean" in record["flags"] and masker.clean(theirs)
        cite(record, n)
        if text is None:
            if not clean:
                report("BLD-not-clean", f"{path}: {source} isn't clean: write the user's words yourself under text")
                return None
            return {"text": theirs, "origin": ORIGIN_OF[record["kind"]], "source": source, **documents}
        if text == substituted(theirs) and short and masker.clean(text):
            return {"text": text, "origin": ORIGIN_OF[record["kind"]], "source": source, **documents}
        if not clean and pack.fold(text) == pack.fold(theirs):
            report("BLD-not-clean", f"{path}: {source} isn't clean, and text copies it: write the user's words "
                                    "yourself")
            return None
        if declared in ("log", "import"):
            report("CNV-log-altered", f"{path}: origin {declared}, but the text isn't {source}'s words (after "
                                      "privacy.yaml's substitutions), or they aren't clean: leave origin out")
            return None
        rewritten = True
        return {"text": text, "origin": "authored", "source": source, **documents}

    def assistant(message: Mapping, n: int, path: str) -> dict | None:
        nonlocal rewritten
        source, text, declared = message.get("source"), message.get("text"), message.get("origin")
        written = [_tool_call(call) for call in message["tool_calls"]] if message.get("tool_calls") is not None else None
        if source is None:
            if declared in ("log", "import"):
                report("CNV-log-altered", f"{path}: origin {declared}, but the message names no source")
                return None
            return {"text": text, "origin": "authored", "tool_calls": written or []}
        record = candidate(source, path, ("turn",))
        if record is None:
            return None
        answer = record.get("answer")
        if answer is None:
            report("CNV-replay-reply", f"{path}: {source} has no answer to replay: write the reply under text, or make "
                                       "the case live")
            return None
        cite(record, n)
        calls = [_tool_call(tool) for tool in record["tools"]] if written is None else written
        cut = written is None and any(was_cut(tool) for tool in record["tools"])
        if text is None or text == substituted(answer["text"]):
            reply = answer["text"] if text is None else text
            if not masker.clean(reply):
                report("BLD-not-clean", f"{path}: {source}'s answer isn't clean: write the reply under text, or make "
                                        "the case live")
                return None
            if cut or answer["chars"] > ANSWER_MAX_CHARS:
                found.append(problem("CNV-replay-cut", where, f"{path}: {source}'s answer or a tool call's arguments or "
                                                              "result were cut when mined: the replay holds their start"))
            return {"text": reply, "origin": "log", "source": source, "tool_calls": calls}
        if declared in ("log", "import"):
            report("CNV-log-altered", f"{path}: origin {declared}, but the text isn't {source}'s answer: leave origin "
                                      "out")
            return None
        if cut:
            found.append(problem("CNV-replay-cut", where, f"{path}: a tool call's arguments or result of {source} were "
                                                          "cut when mined: the replay holds their start"))
        rewritten = True
        return {"text": text, "origin": "authored", "source": source, "tool_calls": calls}

    inheriting = parent is not None
    if "turns" in given:
        drafted = given["turns"]
    else:
        drafted = _session_turns(given, inheriting, candidates, report)
        if drafted is None:
            return None, found
    target = len(drafted)
    turns: list[dict] = []
    for i, turn in enumerate(drafted):
        path, n = f"input.turns[{i}]", turn["n"]
        if n == target and inheriting:
            asked = _inherited_target(turn.get("user") or {}, parent, f"{path}.user", pack, report, cite, n)
        else:
            asked = user(turn["user"], n, f"{path}.user")
        reply = assistant(turn["assistant"], n, f"{path}.assistant") if mode == "replay" and n < target else None
        if asked is not None:
            turns.append({"n": n, "user": asked, **({"assistant": reply} if reply is not None else {})})
    if any(p.severity == "error" for p in found):
        return None, found
    case = json.loads(json.dumps({k: v for k, v in draft.items() if k != "input"}, ensure_ascii=False, default=str))
    case["input"] = {"mode": mode, "target_turn": target, "turns": turns}
    case["question"] = turns[-1]["user"]["text"]
    case["sources"], case["rewritten"] = sources, rewritten
    if inheriting:
        case["expected"] = _inherited_expected(parent, case.get("expected") or {}, target, report)
        for key in ("negative", "as_of", "as_of_mode"):
            if parent.get(key) is not None:
                case[key] = parent[key]
        if any(p.severity == "error" for p in found):
            return None, found
    slices = set(draft.get("slices") or [])
    if target >= 5:
        slices.add("turn_5_plus")
    if any((turn.get("assistant") or {}).get("tool_calls") for turn in turns):
        slices.add("has_tool_history")
    if pack.unaccented(case["question"]):
        slices.add("unaccented")
    if case.get("negative"):
        slices.add(f"negative:{case['negative']}")
    case["slices"] = sorted(slices)
    return case, found


def _session_turns(given: Mapping, inheriting: bool, candidates: Mapping[str, dict], report) -> list[dict] | None:
    """The turns the session form stands for, each taking its user and assistant from the session's turn at its k."""
    sid, k = given["session"], given["k"]
    session = candidates.get(sid)
    if session is None:
        report("BLD-unknown-from", f"input.session: {sid}: no such session (list --kind session shows them)")
        return None
    if session["kind"] != "session":
        report("BLD-from-kind", f"input.session: {sid} is a {session['kind']}, not a session")
        return None
    at: dict[int, str] = {}
    for turn_id, turn_k in zip(session["turns"], session["ks"]):
        at.setdefault(turn_k, turn_id)                     # a turn asked twice at one k: the first asked stands
    top = k - 1 if inheriting else k
    missing = next((n for n in range(1, top + 1) if n not in at), None)
    if missing is not None:
        held = sorted(at)
        holds = f"k=1..{held[-1]}" if len(held) > 1 and held == list(range(1, held[-1] + 1)) else \
            "k=" + ", ".join(map(str, held))
        why = f"k={top} is past its end" if missing > held[-1] else f"k={missing} is missing"
        report("CNV-k-past-end", f"input: the session holds {holds}: {why}")
        return None
    turns = [{"n": n, "user": {"source": at[n]}, "assistant": {"source": at[n]}} for n in range(1, k)]
    return turns + [{"n": k} if inheriting else {"n": k, "user": {"source": at[k]}}]


def _inherited_target(message: Mapping, parent: Mapping, path: str, pack: Pack, report, cite, n: int) -> dict | None:
    """The last turn of an inheriting conversation: the parent's question, as the parent has it."""
    question = parent["question"]
    if message.get("text") is not None and pack.fold(message["text"]) != pack.fold(question):
        report("CNV-target", f"{path}: the last turn asks {parent['case_id']}'s question: leave its text out, or write "
                             "that question")
        return None
    asked = {"text": question, "origin": parent.get("origin") if parent.get("origin") in MESSAGE_ORIGINS else "authored"}
    for source in parent.get("sources") or []:
        cite({"id": source["candidate"], "kind": "question" if "row" in source else "turn", **source}, n)
        asked.setdefault("source", source["candidate"])
    documents = message.get("documents") if message.get("documents") is not None else parent.get("documents")
    if documents:
        asked["documents"] = copy.deepcopy(list(documents))
    return asked


def _inherited_expected(parent: Mapping, own: Mapping, target: int, report) -> dict:
    """The parent's expected with the draft's rubric items and checks appended. A parent's copies_value check copies
    from its question, turn 1, which this conversation asks at `target`."""
    expected = copy.deepcopy(dict(parent.get("expected") or {}))
    theirs = {item.get("id") for key in ("rubric", "checks") for item in expected.get(key) or []}
    for key in ("rubric", "checks"):
        mine = json.loads(json.dumps(list(own.get(key) or []), ensure_ascii=False, default=str))
        for item in mine:
            if item.get("id") in theirs:
                report("SCH-duplicate-id", f"expected.{key}: {item.get('id')} is the parent's too: give it another id")
        taken = [{**item, "from_turn": target} if key == "checks" and item.get("type") == "copies_value"
                 and item.get("from_turn") == 1 else item for item in expected.get(key) or []]
        if taken or mine:
            expected[key] = taken + mine
    return expected


def was_cut(tool: Mapping) -> bool:
    """Whether mining cut a tool call's arguments or result (a candidate from before args_chars was kept: arguments as
    long as the cap)."""
    args = tool.get("args")
    args_chars = tool.get("args_chars", len(args) if isinstance(args, str) else 0)
    return (tool.get("result_chars") or 0) > TOOL_RESULT_MAX_CHARS or args_chars > TOOL_ARGS_MAX_CHARS or \
        ("args_chars" not in tool and args_chars >= TOOL_ARGS_MAX_CHARS)


def _tool_call(call: Mapping) -> dict:
    return {"name": call["name"], "args": call.get("args"), "result": call.get("result"), "ok": call.get("ok", True)}


def lead_in_key(case: Mapping, pack: Pack) -> str | None:
    """The folded user words of a conversation's turns before its question, one line each: two conversations with
    one key replay the same history. None for a case without them."""
    given = case.get("input")
    if not isinstance(given, Mapping):
        return None
    lead = [turn["user"]["text"] for turn in given.get("turns") or [] if turn["n"] < given.get("target_turn", 0)]
    return "\n".join(pack.fold(text) for text in lead) or None


def copies_value_problems(case: Mapping, where: str) -> list[Problem]:
    """SCH-copies-value for each copies_value check whose value is a mask token, or isn't in the user's words at its
    from_turn, exactly after NFC. A qa or retrieval case's turn 1 is its question."""
    given = case.get("input")
    if isinstance(given, Mapping):
        said = {turn["n"]: turn["user"]["text"] for turn in given.get("turns") or []}
    else:
        said = {1: case.get("question") or ""}
    found = []
    for check in (case.get("expected") or {}).get("checks") or []:
        if not isinstance(check, Mapping) or check.get("type") != "copies_value":
            continue
        value = unicodedata.normalize("NFC", str(check.get("value")))
        turn = check.get("from_turn")
        words = said.get(turn) if isinstance(turn, int) and not isinstance(turn, bool) else None
        if MASK_TOKEN.search(value):
            found.append(problem("SCH-copies-value", where, f"{check.get('id')}: the value is a mask token: copy a "
                                                            "value the user gave"))
        elif value not in unicodedata.normalize("NFC", words or ""):
            found.append(problem("SCH-copies-value", where, f"{check.get('id')}: the user's words at turn {turn} don't "
                                                            "hold the value exactly"))
    return found
