"""The report: analysis.yaml and digest.json → a self-contained, script-free report.html, and a PDF when Chrome is on
this machine. Every number comes from the digest; the prose comes from the analysis, its placeholders filled, then
escaped. Files are named, never located."""
from __future__ import annotations

import difflib
import hashlib
import html
import json
import os
import re
import secrets
import shutil
import subprocess
import tempfile
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape
from markupsafe import Markup, escape

from .anatomy import (
    HIDDEN,
    SOURCES,
    hide_labels,
    hider,
    reclassify,
    resolve_turns,
)
from .anatomy_svgs import STRIP_ROWS, flow_svg, sequence_svg, short_tool, strips_svg
from .check import (
    LINK,
    Resolver,
    addresses,
    check,
    estimated,
    fill,
    format_value,
    off_list,
    on_list,
    parse_analysis,
    resolve_metric,
)
from .digest import STATUS_WORDS, framework_text
from .practice_checks import unseen_scope
from .practices import NOT_VISIBLE, REVIEWER_SET, SURFACES, snapshot_urls
from .privacy import LONE_SURROGATE, TOKENS, find, strings
from .review import check_review_id
from .revisions import KIND_WORDS, shown_at, tool_shown
from .summary import counts_text, practices_summary, render_suggestions, render_summary, stack_fits
from .svgs import (
    PARTS,
    TIME_ROWS,
    breakdown_svg,
    composition_svg,
    lanes_svg,
    timeline_svg,
)

TEMPLATES = Path(__file__).parent / "templates"
CHROME_MAC = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
SEVERITIES = (("high", "⚠", "High"), ("medium", "◆", "Medium"), ("low", "•", "Low"))
Describer = Callable[[str], str | None]
HREF = re.compile(r"""\shref\s*=\s*(?:"([^"]*)"|'([^']*)')""", re.IGNORECASE)
OFF_LIST = ("NVIDIA documentation or one of the rulebook's sources: find where the analysis carries it, then render "
            "again")
NO_LABEL = ("ga", "unlabeled")       # a maturity the report doesn't label: GA is the unmarked case, unlabeled has none
HANDOFF = "handoff to the data and model owners"
MASKED = tuple(TOKENS.values())      # what `show` writes in place of personal data and credentials: none of either
# The end of a privacy.find match that is a quoted value of exactly one placeholder: a credential `show` masked whole
# beside its key ("token": "<secret>"). A quoted value that holds a placeholder and more is one masked in part.
LONE = re.compile(r"""["'](?:%s)["']\Z""" % "|".join(map(re.escape, MASKED)))


def inline(text, digest: dict) -> Markup:
    """One line of prose: placeholders filled, escaped, then `code`, **bold** and links (check.LINK, which `check` held
    to NVIDIA's documentation and the rulebook's sources). A link opens in a tab of its own, as the template's do: a
    page that shows the report in a frame (a preview, say) can't fill that frame with a site that forbids framing."""
    out = str(escape(fill(str(text), digest)))
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
    out = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", out)
    return Markup(LINK.sub(r'<a href="\2" target="_blank" rel="noopener noreferrer">\1</a>', out))


def prose(text, digest: dict) -> Markup:
    blocks = []
    for paragraph in re.split(r"\n\s*\n", str(text or "").strip()):
        lines = [line.strip() for line in paragraph.splitlines() if line.strip()]
        if lines and all(line.startswith(("- ", "* ")) for line in lines):
            blocks.append("<ul>" + "".join(f"<li>{inline(line[2:], digest)}</li>" for line in lines) + "</ul>")
        elif lines:
            blocks.append(f"<p>{inline(' '.join(lines), digest)}</p>")
    return Markup("".join(blocks))


def _shown(value) -> str:
    if isinstance(value, dict | list):
        text = json.dumps(value, ensure_ascii=False)
        return text if len(text) <= 80 else text[:79] + "…"
    return format_value(value, None)


def _num(value, digits: int = 2) -> str:
    if value is None:
        return "–"
    return f"{value:,}" if isinstance(value, int) else f"{value:,.{digits}f}"


def _compact(value: float) -> str:
    return format_value(value, "k")


def _tiles(digest: dict) -> list[tuple[str, str, str]]:
    agg, traces = digest["aggregate"], digest["traces"]
    calls = [c for t in traces for c in t["llm_calls"]]
    tiles = []
    if agg.get("latency_s"):
        s = agg["latency_s"]
        tiles.append(("Turn time, median", f"{s['median']:.1f} s",
                      f"{s['min']:.1f}–{s['max']:.1f} s across {agg['traces']} traces"))
    if agg.get("model_calls"):
        steps = agg.get("steps_per_turn")
        busiest = f"up to {agg['model_calls']['max']} in one trace"
        tiles.append(("Model calls per turn, median", f"{agg['model_calls']['median']:g}",
                      busiest + (f"; up to {steps['max']} steps in earlier turns" if steps else "")))
    if agg.get("prompt_tokens"):
        s = agg["prompt_tokens"]
        tiles.append(("Prompt per call, median", f"{_compact(s['median'])} tokens", f"largest {_compact(s['max'])}"))
    if agg.get("cache_ratio"):
        tiles.append(("Prompt served from cache", f"{agg['cache_ratio']['median'] * 100:.1f}%", "median per call"))
    # A share of escape overhead is a measure only where the call's composition is reliable: an estimate is never shown
    # as one here, and where every call with escape overhead has only an estimate, the tile says so.
    escaped = [c for c in calls if c["prompt_tokens"] and c["composition"]["escape_overhead"] > 0]
    measured = [c["composition"]["escape_overhead"] / c["prompt_tokens"] for c in escaped
                if c["composition"].get("reliable", True)]
    if measured:
        tiles.append(("Escape overhead, largest", f"{max(measured) * 100:.0f}%", "of one call's prompt tokens"))
    elif escaped:
        tiles.append(("Escape overhead, largest", "–", "only an estimate here: see the prompt composition, marked ~"))
    high = sorted({f["code"] for t in traces for f in t["flags"] if f["severity"] == "high"})
    tiles.append(("High-severity flags", str(len(high)), ", ".join(high[:3]) + (" …" if len(high) > 3 else "")))
    return tiles


def _scope(digest: dict) -> dict:
    traces = digest["traces"]
    stamps = sorted(str(t["timestamp"]) for t in traces if t.get("timestamp"))
    first = traces[0]["fingerprint"] if traces else {}
    models = sorted({str(c["model"]) for t in traces for c in t["llm_calls"] if c.get("model")})
    harness = " · ".join(filter(None, [first.get("sdk"), framework_text(first), "LangGraph" if first.get("langgraph") else "",
                                       ", ".join(models)]))
    return {"count": len(traces), "files": ", ".join(t["file"] for t in traces),
            "period": f"{stamps[0][:16].replace('T', ' ')} → {stamps[-1][:16].replace('T', ' ')} UTC" if stamps else "",
            "harness": harness}


def _evidence(finding: dict, digest: dict) -> list[dict]:
    """A finding's evidence, as rows: what it names, and the value of the metric it cites, marked ~ and said to be an
    estimate where it is one (check.estimated)."""
    rows = []
    for ev in finding.get("evidence") or []:
        parts = [(k, str(ev[k])) for k in ("trace", "observation", "flag") if ev.get(k)]
        if ev.get("metric"):
            metric = str(ev["metric"])
            value = _shown(resolve_metric(digest, metric))
            parts.append(("metric", f"{metric} = ~{value}, an estimate" if estimated(digest, metric)
                          else f"{metric} = {value}"))
        rows.append({"parts": parts, "note": inline(ev["note"], digest) if ev.get("note") else ""})
    return rows


def _tables(digest: dict) -> dict:
    traces = digest["traces"]
    calls, time, parts, tools, flags = [], [], [], [], []
    for t in traces:
        timing = t["timing"]
        time.append([t["label"], f"{timing['total']:.2f}", *[f"{timing.get(k, 0):.2f}" for k, _, _ in TIME_ROWS]])
        for i, c in enumerate(t["llm_calls"], 1):
            p = c["params"]
            calls.append([t["label"], str(i), str(c["model"]), f"{c['start_s']:.2f}", f"{c['dur_s']:.2f}",
                          _num(c["ttft_s"]), _num(c["prompt_tokens"]),
                          "–" if c["cache_ratio"] is None else f"{c['cache_ratio'] * 100:.1f}%",
                          _num(c["completion_tokens"]), _num(c["decode_tps"], 0), str(p.get("temperature", "–")),
                          str(p.get("max_tokens", p.get("max_completion_tokens", "–"))),
                          ", ".join(c["tool_calls_out"]) or "answer"])
            comp = c["composition"]
            estimate = not comp.get("reliable", True)
            parts.append([f"{t['label']} · call {i}", *[_estimate(comp[k], estimate) for k, _, _ in PARTS],
                          _estimate(sum(comp[k] for k, _, _ in PARTS), comp["scale"] is None), _scale(comp)])
        for s in t["tool_spans"]:
            tools.append([t["label"], s["name"], f"{s['start_s']:.2f}", f"{s['dur_s']:.2f}", _num(s["bytes_out"]),
                          "error" if s["error"] else (s["status"] or "")])
        for f in t["flags"]:
            flags.append([t["label"], f["severity"], f["code"], f["summary"]])
    return {"calls": calls, "time": time, "parts": parts, "tools": tools, "flags": flags}


def _estimate(value: int, marked: bool) -> str:
    """A part of a call's prompt composition, ~ before it where it is an estimate (as digest.md marks one)."""
    return f"~{_num(value)}" if marked and value else _num(value)


def _scale(composition: dict) -> str:
    """The factor a call's composition was scaled by to its measured prompt, ⚠ after it where the composition is an
    estimate: the call's recorded input doesn't explain its prompt, or it measured none to scale to."""
    if composition["scale"] is None:
        return "not scaled ⚠"
    return f"{composition['scale']:.2f}" + ("" if composition.get("reliable", True) else " ⚠")


def _filled_lanes(lanes: list, digest: dict) -> list:
    """The lanes with their placeholders filled: the diagram shows values, like the prose."""
    filled = []
    for lane in lanes or []:
        new = {**lane, **{k: fill(lane[k], digest) for k in ("name", "note") if isinstance(lane.get(k), str)}}
        new["steps"] = [{**step, **{k: fill(step[k], digest) for k in ("label", "note") if isinstance(step.get(k), str)}}
                        for step in lane.get("steps") or []]
        filled.append(new)
    return filled


# ---- inside the agent ---------------------------------------------------------------------------------------------

SOURCE_NAMES = {"mcp": "MCP servers", "files": "File system", "shell": "Shell", "skills": "Skills",
                "client": "Client", "planning": "Planning", "memory": "Memory",
                "subagents": "Subagents", "platform": "Platform", "other": "Other tools"}
NOTE_NAMES = {"tools": "Tools", "servers": "MCP servers", "files": "File system and shell", "flows": "How work moves",
              "turns": "Turns", "skills": "Skills", "settings": "Settings and hooks"}


PARAMS_SHOWN = 3


def _params(params: list[str]) -> str:
    """A tool's parameters: all of them when there are few, else the required ones and how many more."""
    if len(params) <= PARAMS_SHOWN:
        return ", ".join(params)
    required = [p for p in params if p.endswith("*")]
    return ", ".join([*required, f"+{len(params) - len(required)} more"])


def _turn_label(label: str, turn: dict) -> str:
    steps = len(turn["steps"])
    return f"{label} · turn {turn['index']} · {steps} step{'' if steps == 1 else 's'}"


def _source_rows(agent: dict) -> list[dict]:
    rows = []
    for source in SOURCES:
        tools = [t for t in agent["tools"] if t["source"] == source]
        if tools:
            rows.append({"source": SOURCE_NAMES[source],
                         "tools": [(short_tool(t["name"], t["server"]) + (f" ({t['server']})" if t["server"] else ""),
                                    t["calls"], t["offered"] and not t["calls"]) for t in tools],
                         "calls": sum(t["calls"] for t in tools), "chars": sum(t["result_chars"] for t in tools),
                         "errors": sum(t["errors"] for t in tools)})
    return rows


def _server_rows(agent: dict, labels: dict[str, dict], digest: dict) -> list[dict]:
    rows = []
    by_name = {t["name"]: t for t in agent["tools"]}
    for name, server in agent["servers"].items():
        label = labels.get(name) or {}
        rows.append({"name": name, "kind": label.get("kind", "–"), "role": inline(label.get("role", ""), digest),
                     "tools": [f"{short_tool(t, name)}({_params(by_name[t]['params'])})" if t in by_name else t
                               for t in server["tools"]],
                     "calls": server["calls"], "chars": server["result_chars"], "escaped": server["escaped"],
                     "evicted": server["evicted"], "errors": server["errors"],
                     "idle": [short_tool(t, name) for t in server["idle"]]})
    return rows


def _folder_rows(agent: dict) -> list[dict]:
    return [{"folder": folder, "read": s["read"], "write": s["write"], "edit": s["edit"],
             "list": s["list"] + s["search"], "run": s["run"], "other": s["other"], "evicted": s["evicted"],
             "read_back": s["read_back"]} for folder, s in agent["files"].items()]


def _skill_rows(agent: dict) -> tuple[list[dict], list[str]]:
    seen = agent["skills"]["seen"]
    rows = [{"skill": name, "loaded": s["loaded"], "files_read": s["files_read"], "scripts_run": s["scripts_run"],
             "imported": s["imported"]} for name, s in seen.items()]
    return rows, [name for name in agent["skills"]["offered"] if name not in seen]


def _change(agent: dict) -> str:
    differs = agent.get("differs") or {}
    parts = [("adds " + ", ".join(differs["added"])) if differs.get("added") else "",
             ("lacks " + ", ".join(differs["missing"])) if differs.get("missing") else ""]
    return " and ".join(p for p in parts if p)


def _sequences(digest: dict, block: dict, overrides: dict, hide: set) -> list[dict]:
    out = []
    for k, item in enumerate(block.get("sequences") or [], 1):
        trace = next((t for t in digest["traces"] if t["label"] == str(item.get("trace"))), None)
        turn = next((t for t in ((trace or {}).get("agent") or {}).get("turns") or []
                     if t["index"] == item.get("turn")), None)
        if turn is None:
            continue
        _, (turn,) = reclassify({}, [turn], overrides)
        _, (turn,) = hide_labels({}, [turn], hide)
        title = fill(str(item.get("title") or f"{trace['label']} · turn {turn['index']}"), digest)
        out.append({"title": title, "trace": trace["label"], "turn": turn["index"],
                    "note": prose(item.get("note", ""), digest), "svg": Markup(sequence_svg(turn, title, f"seq-{k}"))})
    return out


def hidden_labels(analysis: dict) -> set[str]:
    """The labels Claude listed under agent.hide (`check` refuses anything but a list of the digest's labels)."""
    block = analysis.get("agent") if isinstance(analysis.get("agent"), dict) else {}
    hide = block.get("hide")
    return {label for label in hide if isinstance(label, str)} if isinstance(hide, list) else set()


def _hide_page(page: str, labels: set[str]) -> str:
    """Every hidden label shown as {hidden} anywhere on the page: in its text and in the places the anatomy's
    pictures name, never in the styles or the markup itself."""
    if not labels:
        return page
    h = hider(labels | {html.escape(label, quote=True) for label in labels})
    head, style_end, body = page.partition("</style>")
    if not style_end:
        head, body = "", page
    body = re.sub(r">([^<]*)<", lambda m: ">" + h(m.group(1)) + "<", body)
    body = re.sub(r'(data-(?:place|edge)=")([^"]*)(")', lambda m: m.group(1) + h(m.group(2)) + m.group(3), body)
    return head + style_end + body


def _still_shown(page: str, labels: set[str]) -> list[str]:
    text = _visible_text(page).replace(HIDDEN, " ")
    return sorted(label for label in labels
                  if re.search(rf"(?<![A-Za-z0-9]){re.escape(label)}(?![A-Za-z0-9])", text))


def _agent_context(digest: dict, analysis: dict, by_id: dict) -> dict | None:
    """The Inside the agent section: one block per agent configuration, then every turn and the chosen sequences,
    with Claude's source overrides applied and the labels Claude hid shown as {hidden}."""
    agents = (digest.get("aggregate") or {}).get("agents") or []
    if not agents:
        return None
    block = analysis.get("agent") if isinstance(analysis.get("agent"), dict) else {}
    overrides = block.get("sources") or {}
    hide = hidden_labels(analysis)
    h = hider(hide)
    names = {key: fill(str(name), digest) for key, name in (block.get("names") or {}).items()}
    servers = {h(s["name"]): s for s in block.get("servers") or [] if isinstance(s, dict) and s.get("name")}
    badges = {h(place): f for place, f in (block.get("marks") or {}).items() if f in by_id}
    badges |= {f"mcp:{name}": s["finding"] for name, s in servers.items() if s.get("finding") in by_id}
    labels = {f"mcp:{name}": " · ".join(filter(None, [s.get("kind"), fill(str(s.get("role") or ""), digest)]))
              for name, s in servers.items()}
    configs, turns_seen = [], []
    for number, agent in enumerate(agents, 1):
        refs = resolve_turns(digest, agent["turns"])
        shown, turns = reclassify(agent, [turn for _, turn in refs], overrides)
        shown, turns = hide_labels(shown, turns, hide)
        turns_seen += [(label, turn) for (label, _), turn in zip(refs, turns, strict=True)]
        skills, unused = _skill_rows(shown)
        configs.append({
            "key": agent["key"], "name": names.get(agent["key"]) or agent["key"], "traces": agent["traces"],
            "change": _change(shown) if number > 1 else "",
            "flow": Markup(flow_svg(shown, ", ".join(shown["config"].get("models") or []), labels, badges,
                                    f"flow-{number}")),
            "sources": _source_rows(shown), "servers": _server_rows(shown, servers, digest),
            "folders": _folder_rows(shown), "shell": shown["shell"], "skills": skills, "unused_skills": unused,
            "config": shown["config"]})
    rows = sorted(({"label": _turn_label(label, turn),
                    "steps": [step["calls"] for step in turn["steps"]],
                    "size": sum(len(step["calls"]) for step in turn["steps"])}
                   for label, turn in turns_seen if turn["steps"]), key=lambda r: -r["size"])
    return {"summary": prose(block.get("summary", ""), digest), "configs": configs,
            "notes": [(NOTE_NAMES.get(part, part), inline(" ".join(str(text).split()), digest))
                      for part, text in (block.get("notes") or {}).items()],
            "strips": Markup(strips_svg(rows[:STRIP_ROWS])) if rows else "",
            "more_turns": max(len(rows) - STRIP_ROWS, 0), "sequences": _sequences(digest, block, overrides, hide),
            "unknowns": [inline(u, digest) for u in block.get("unknowns") or []]}


def _visible_text(page: str) -> str:
    page = re.sub(r"<style.*?</style>", " ", page, flags=re.DOTALL)
    return html.unescape(re.sub(r"<[^>]+>", " ", page))


def _pointer(pointer: dict, describe: Describer, digest: dict) -> dict:
    """An NVIDIA pointer for the page: a documentation link, or a ref by the title `describe` gives it."""
    why = inline(pointer.get("why", ""), digest)
    if pointer.get("url"):
        return {"ref": None, "url": pointer["url"], "title": pointer.get("title") or pointer["url"], "why": why}
    return {"ref": pointer["ref"], "url": None, "title": describe(pointer["ref"]) or pointer["ref"], "why": why}


# ---- against best practice ----------------------------------------------------------------------------------------

SPANS_SHOWN = 3        # evidence spans a trace shows in a scorecard row: the digest holds them all, `show` reads each


def _spans(label: str, found: dict) -> list[dict]:
    """One trace's evidence for a rule, shown as a finding's evidence is (the trace and the observation, as text, never
    a link: the report stands alone), with what the engine measured there."""
    return [{"parts": [("trace", label), ("observation", str(ev["observation"]))], "note": str(ev.get("detail") or "")}
            for ev in found.get("evidence") or [] if isinstance(ev, dict) and ev.get("observation")]


def _sources(rule: dict) -> list[tuple]:
    """A rule's sources as (publisher, title, address), each page once (two quotes of one page are one source): linked
    by publisher and title, never with the quote."""
    return list(dict.fromkeys((s.get("publisher"), s.get("title"), s.get("url"))
                              for s in rule.get("sources") or [] if isinstance(s, dict) and s.get("url")))


def _scope_tag(rule: dict) -> str | None:
    """The platform a rule's guidance is from, shown beside its title (M3), or None for a rule for all: a rule of the
    Claude API's or the Agent Skills specification's guidance doesn't read as universal."""
    scope = rule.get("scope")
    return scope if isinstance(scope, str) and scope and scope != "all" else None


def _threshold(rule: dict) -> str | None:
    """Whose number a rule's threshold is: a source's (its publisher) or this review's own."""
    if not rule.get("threshold"):
        return None
    source = rule.get("threshold_source")
    return "threshold set by this review, not by the sources" if source == REVIEWER_SET else f"threshold: {source}"


def _practice_row(rule: dict, status: str, entry: dict, per_trace: list[tuple[str, dict]], digest: dict) -> dict:
    """A gap or met rule's row. What was seen: for a rule the engine measures, the traces whose own status is the row's,
    those that measured the same line together ("a, b: <measured.summary>", never the numbers behind it) and, for each
    trace, its first SPANS_SHOWN evidence spans and how many more there are; and, where the run gave the row's status,
    the run's evidence. Then the run's note, and the sources by publisher and title."""
    groups: dict[str, dict] = {}
    for label, found in per_trace:
        mine = found.get(rule["id"])
        if rule.get("kind") != "judgment" and mine and mine.get("status") == status:
            line = (mine.get("measured") or {}).get("summary") or ""
            spans = _spans(label, mine)
            group = groups.setdefault(line, {"summary": line, "labels": [], "traces": []})
            group["labels"].append(label)
            group["traces"].append({"label": label, "spans": spans[:SPANS_SHOWN],
                                    "more": max(len(spans) - SPANS_SHOWN, 0)})
    evidence = entry.get("evidence")
    ran = entry.get("status") == status and isinstance(evidence, list)
    return {"id": rule["id"], "title": rule["title"], "scope": _scope_tag(rule), "status": status,
            "criterion": rule.get("criterion") if rule.get("threshold") else None, "threshold": _threshold(rule),
            "seen": list(groups.values()), "run": _evidence({"evidence": evidence}, digest) if ran else [],
            "note": inline(entry["note"], digest) if entry.get("note") else "", "sources": _sources(rule)}


def _cited_rules(item: dict, rules: dict[str, dict], statuses: dict[str, str]) -> list[dict]:
    """The rules a finding or a recommendation cites (`practices: [TD-06]`, each in the digest's rulebook: `check` holds
    it to that), each once, in the order cited: its title, the one status the review gives it (the pill), and its
    sources by publisher and title, linked."""
    cited = item.get("practices")
    ids = dict.fromkeys(rule_id for rule_id in (cited if isinstance(cited, list) else []) if isinstance(rule_id, str))
    return [{"id": rule_id, "title": rules[rule_id]["title"], "scope": _scope_tag(rules[rule_id]),
             "status": statuses[rule_id],
             "word": STATUS_WORDS[statuses[rule_id]], "sources": _sources(rules[rule_id])}
            for rule_id in ids if rule_id in rules and rule_id in statuses]


# ---- the NVIDIA stack ---------------------------------------------------------------------------------------------

def _stack_label(entry: dict) -> str:
    """NVIDIA's own maturity label for a stack, where it gives one (preview, beta, early-access, deprecated): none for a
    GA stack, and none for one the catalog marks unlabeled, whose label the report doesn't guess."""
    maturity = entry.get("maturity")
    return maturity if isinstance(maturity, str) and maturity not in NO_LABEL else ""


def _stack_line(entry: dict, digest: dict) -> dict:
    """A recommendation's stack, for its line: the name, linked to the stack's documentation, the label, and how the
    stack carries this fix, in the run's words."""
    return {"name": entry["name"], "label": _stack_label(entry), "doc": entry["doc"],
            "how": inline(entry.get("how") or "", digest)}


def _stack_section(fits: dict, recommendations: list[dict], internal: bool, digest: dict) -> dict:
    """The NVIDIA stack for this agent: a row for each stack the recommendations name, with what it carries here (each
    recommendation, the findings it addresses and its expected effect) and its documentation; the recommendations no
    stack fits, with why, which are never a row; and the date of the catalog the digest keeps. In an internal report a
    data-model stack's row is a handoff to the owners of that work; a customer report frames it no way, and names no
    one."""
    by_id = {r["id"]: r for r in recommendations}
    rows = [{"name": fit["entry"]["name"], "label": _stack_label(fit["entry"]), "doc": fit["entry"]["doc"],
             "doc_title": fit["entry"]["doc_title"],
             "handoff": HANDOFF if internal and fit["entry"]["owner"] == "data-model" else "",
             "carries": [{"id": rec_id, "title": by_id[rec_id]["title"], "expected": by_id[rec_id]["expected"],
                          "findings": [finding for finding, _ in by_id[rec_id]["addresses"]]}
                         for rec_id in fit["recommendations"]]}
            for fit in fits["fits"]]
    return {"reviewed": fits["reviewed"], "rows": rows,
            "none": [{"id": item["id"], "why": inline(item["why"] or "", digest)} for item in fits["none"]]}


UNJUDGED = "not judged in this review"         # a judgment rule an analysis leaves out (check refuses that: P34)
UNMEASURED = "not measured in these traces"     # a measured rule with no result of the engine's to say why


def _unseen_item(rule: dict, entry: dict, per_trace: list[tuple[str, dict]], digest: dict) -> dict:
    """A rule the traces can't show, with why (ruling P33): the engine's own account where it measures the rule, else
    the platform no trace shows, or that no trace can show the rule at all, else the run's note, which check requires
    on a judgment rule it calls not seen. A judgment rule with none of these was left out of the practices block,
    which check refuses (P34): were one rendered all the same, it would say so (UNJUDGED), as a measured rule with no
    result does."""
    reasons: list[str] = []
    if rule.get("kind") != "judgment":
        for _, found in per_trace:
            mine = found.get(rule["id"]) or {}
            said = (mine.get("measured") or {}).get("summary")
            if mine.get("status") == "not-seen" and said and said not in reasons:
                reasons.append(said)
    if not reasons:
        absent = unseen_scope(str(rule.get("scope")), digest["traces"])
        if absent:
            reasons = [f"not applicable: {absent}"]
        elif str(rule.get("observe") or "").strip() == NOT_VISIBLE:
            reasons = [NOT_VISIBLE]
    note = inline(entry["note"], digest) if isinstance(entry.get("note"), str) and entry["note"].strip() else ""
    if not reasons and not note:
        reasons = [UNJUDGED if rule.get("kind") == "judgment" else UNMEASURED]
    return {"id": rule["id"], "title": rule["title"], "scope": _scope_tag(rule), "reason": "; ".join(reasons),
            "note": note}


def _practices_context(digest: dict, analysis: dict, scored: dict | None) -> dict:
    """The Against best practice section: per surface a line of counts and a table of its gaps, then its met rules, then
    the rules the traces can't show. Each rule has the one status the summary gives it (`scored`, practices_summary's);
    a digest without results, made before the checks, has no scorecard."""
    if scored is None:
        return {"scored": False}
    block = analysis.get("practices")
    entries = {e["id"]: e for e in block if isinstance(e, dict) and isinstance(e.get("id"), str)} \
        if isinstance(block, list) else {}
    per_trace = [(t["label"], {r["id"]: r for r in t.get("practices") or [] if isinstance(r, dict) and "id" in r})
                 for t in digest["traces"]]
    surfaces, unseen = [], []
    for code, name in SURFACES.items():
        mine = [r for r in digest["practices"]["rules"]
                if isinstance(r, dict) and r.get("surface") == code and r.get("id") in scored["rules"]]
        if not mine:
            continue
        status = {r["id"]: scored["rules"][r["id"]] for r in mine}
        rows = [_practice_row(r, status[r["id"]], entries.get(r["id"]) or {}, per_trace, digest)
                for r in mine if status[r["id"]] != "not-seen"]
        unseen += [_unseen_item(r, entries.get(r["id"]) or {}, per_trace, digest)
                   for r in mine if status[r["id"]] == "not-seen"]
        counts = Counter(status.values())
        surfaces.append({"name": name, "counts": counts_text(counts["gap"], counts["met"], counts["not-seen"]),
                         "rows": sorted(rows, key=lambda row: row["status"] != "gap")})         # gaps first
    return {"scored": True, "version": scored["version"], "rules": len(scored["rules"]),
            "total": counts_text(scored["gaps"], scored["met"], scored["notSeen"]),
            "surfaces": surfaces, "unseen": unseen}


def revision_spans(run_dir: Path, analysis: dict) -> dict[str, str | None]:
    """The text each revision would replace, by the revision's id, as the report shows it: the value at its `at` in the
    review's traces as `show` prints it (revisions.shown_at); for a tool revision, only what a revision changes of the
    tool's definition, laid out and masked whole. None where `at` doesn't resolve, which `check` refuses before a
    report is rendered."""
    items = analysis.get("revisions")
    spans: dict[str, str | None] = {}
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            spans[item["id"]] = shown_at(Path(run_dir), item["at"])
    return spans


def _marked(now: list[str], new: list[str]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """The lines of the text now and of the suggestion, each marked `same`, `del` (the text now only) or `add` (the
    suggestion only), by a line diff."""
    left: list[tuple[str, str]] = []
    right: list[tuple[str, str]] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=now, b=new, autojunk=False).get_opcodes():
        left += [("same" if tag == "equal" else "del", line) for line in now[i1:i2]]
        right += [("same" if tag == "equal" else "add", line) for line in new[j1:j2]]
    return left, right


def _revision_rows(digest: dict, analysis: dict, spans: dict[str, str | None], by_id: dict, rules: dict,
                   statuses: dict) -> list[dict]:
    """The Suggested revisions section: each revision with where its text is, the text now beside the suggestion (an
    outline has no text now, only the structure it suggests), the changed lines marked, why, and the rules it applies.
    A tool's definition, its own and the suggested one, shows only what a revision changes (revisions.tool_shown),
    both laid out alike, so that only the lines that change are marked."""
    rows = []
    for item in analysis.get("revisions") or []:
        kind, at = item["kind"], item["at"]
        span = spans.get(item["id"])
        if kind == "tool":
            now, new = span, tool_shown(str(item["suggested"]))
            if new is None:
                raise ValueError(f"{item['id']}'s suggestion isn't a tool's definition: run `check`, and fix what it "
                                 "says")
        elif kind == "passage":
            now, new = str(item["current"]), str(item["suggested"])
        else:
            now, new = None, str(item["suggested"])
        left, right = _marked([] if now is None else now.splitlines(), new.splitlines())
        if now is None:
            right = [("same", line) for _, line in right]         # nothing it changes: a structure, all of it new
        place = [("trace", str(at["trace"])), ("observation", str(at["observation"])), ("", at["field"]),
                 ("path", at["path"] or "the whole field")]
        if at.get("tool"):
            place.append(("tool", at["tool"]))
        finding = by_id.get(item["finding"])
        rows.append({"id": item["id"], "kind": KIND_WORDS[kind].capitalize(), "finding": item["finding"],
                     "finding_title": inline(finding["title"], digest) if finding else "",
                     "place": place, "why": inline(item.get("why") or "", digest),
                     "now": None if now is None else left, "new": right, "outline": kind == "outline",
                     "rules": _cited_rules(item, rules, statuses)})
    return rows


def _context(digest: dict, analysis: dict, describe: Describer, spans: dict[str, object] | None = None) -> dict:
    """What the template renders. `spans` (revision_spans) is the text each revision would replace: without it, the
    report shows no revisions."""
    harness = analysis.get("harness") or {}
    findings = analysis.get("findings") or []
    by_id = {f["id"]: f for f in findings}
    scored = practices_summary(digest, analysis)
    kept = digest.get("practices")
    rules = {r["id"]: r for r in kept.get("rules") or [] if isinstance(r, dict) and isinstance(r.get("id"), str)} \
        if isinstance(kept, dict) else {}
    statuses = scored["rules"] if scored else {}
    fits = stack_fits(digest, analysis)
    groups = []
    for key, icon, label in SEVERITIES:
        items = [{"id": f["id"], "title": inline(f["title"], digest), "dimension": f["dimension"],
                  "confidence": f["confidence"], "detail": prose(f.get("detail", ""), digest),
                  "evidence": _evidence(f, digest), "rules": _cited_rules(f, rules, statuses)}
                 for f in findings if f.get("severity") == key]
        if items:
            groups.append({"key": key, "icon": icon, "label": label, "items": items})
    recommendations = []
    for r in analysis.get("recommendations") or []:
        recommendations.append({
            "id": r["id"], "title": inline(r["title"], digest), "priority": r["priority"], "effort": r["effort"],
            "addresses": [(a, by_id[a]["title"] if a in by_id else a) for a in r.get("addresses") or []],
            "steps": [inline(s, digest) for s in r.get("steps") or []],
            "expected": inline(r.get("expected", ""), digest),
            "stacks": [_stack_line(entry, digest) for entry in (fits["by_rec"].get(r["id"]) if fits else None) or []],
            "nvidia": [_pointer(n, describe, digest) for n in r.get("nvidia") or []],
            "rules": _cited_rules(r, rules, statuses)})
    calls = [(f"{t['label']} · call {i}", c) for t in digest["traces"] for i, c in enumerate(t["llm_calls"], 1)]
    scales = [c["composition"]["scale"] for _, c in calls if c["composition"]["scale"]]
    return {
        "title": fill(str(analysis["title"]), digest), "level": analysis["level"],
        "audience": analysis.get("audience", "partner"),
        "generated": digest["generated"][:10], "scope": _scope(digest), "tiles": _tiles(digest),
        "summary": [inline(s, digest) for s in analysis.get("summary") or []],
        "lanes": Markup(lanes_svg(_filled_lanes(harness.get("lanes"), digest), by_id)),
        "narrative": prose(harness.get("narrative", ""), digest),
        "components": [{"name": inline(c.get("name", ""), digest), "layer": c.get("layer", ""),
                        "evidence": inline(c.get("evidence", ""), digest)} for c in harness.get("components") or []],
        "unknowns": [inline(u, digest) for u in harness.get("unknowns") or []],
        "breakdown": Markup(breakdown_svg(digest["traces"])),
        "timelines": [{"label": t["label"], "total": t["timing"]["total"], "svg": Markup(timeline_svg(t))}
                      for t in digest["traces"]],
        "composition": Markup(composition_svg(calls)) if calls else "",
        "anatomy": [{"label": t["label"], "prompt": t["prompt"]} for t in digest["traces"]
                    if t["prompt"] and (t["prompt"]["system_chars"] or t["prompt"]["tool_count"])],
        "agent": _agent_context(digest, analysis, by_id),
        "practices": _practices_context(digest, analysis, scored),
        "groups": groups, "recommendations": recommendations,
        "revisions": [] if spans is None else _revision_rows(digest, analysis, spans, by_id, rules, statuses),
        "stack_section": _stack_section(fits, recommendations, analysis.get("audience") == "internal", digest)
        if fits else None,
        "questions": [inline(q, digest) for q in analysis.get("questions") or []],
        "tables": _tables(digest), "time_heads": [name for _, name, _ in TIME_ROWS],
        "part_heads": [name for _, name, _ in PARTS], "tokenizer": digest["tokenizer"],
        "scale_range": f"{min(scales):.2f}–{max(scales):.2f}" if scales else "–",
    }


def _traced(digest: dict) -> frozenset[str]:
    """Every address the digest's own strings hold, read once: the traces' material (a span named for its endpoint,
    say), not the review's writing."""
    return frozenset(address for text in strings(digest)
                     if ":" in text or "//" in text or "@" in text or "www." in text.lower()
                     for address in addresses(text, markdown=False))


def _page_off_list(page: str, digest: dict, vetted: frozenset[str], held: frozenset[str] = frozenset()) -> list[str]:
    """What the report would link to, or show, that a review may not write: any link but its own anchors, NVIDIA's
    documentation and the rulebook's sources, and any such address in its text, read as it is shown (unescaped once).
    An address the digest's strings hold (_traced), or the text a revision replaces (`held`: the trace's own, which a
    suggestion may keep), stands in the text, cut short or not, never as a link."""
    hrefs = (html.unescape(double or single) for double, single in HREF.findall(page))
    found = [href for href in hrefs if not href.startswith("#") and not on_list(href, vetted)]
    shown = [address for address in addresses(_visible_text(page), markdown=False) if off_list(address, vetted)]
    if shown:
        traced = _traced(digest) | held
        found += [address for address in shown
                  if address not in traced and not any(full.startswith(address) for full in traced)]
    return list(dict.fromkeys(found))


def _page_personal(page: str) -> list[str]:
    """The kinds of personal data and credentials the page would show (privacy.find over its visible text), less a
    credential beside its key whose quoted value is exactly one placeholder (LONE): what `show` wrote in its place."""
    return sorted({kind for kind, value in find(_visible_text(page)) if not LONE.search(value)})


def _named(found: list[str]) -> str:
    """The addresses a gate refuses, for its message: never one that holds personal data."""
    named = ", ".join("an address that holds personal data" if find(address) else address for address in found)
    return named + (", which isn't " if len(found) == 1 else ", which aren't ")


def render(run_dir: Path, resolve: Resolver | None = None, describe: Describer | None = None, *,
           review_id: str | None = None, batch_label: str | None = None, audience: str | None = None,
           workloads: set[str] | None = None, people: list[str] | None = None,
           report_link: str | None = None) -> Path:
    """report.html from a checked analysis; with `review_id` (the CLI gives the review folder's name), also summary.md,
    summary.json and suggestions.json, the summary naming the review's label (`batch_label`) and linking `report_link`
    where one is given. analysis.yaml is read once: those bytes are what is checked, what is rendered and what
    summary.json's hash names, so that an edit made meanwhile can't reach a page unchecked. Nothing is written when any
    of them would carry personal data, or show or link an address that isn't NVIDIA's documentation or one of the
    rulebook's sources, or when the review's id breaks a label's rules (review.check_review_id). Every output is
    encoded before any is written, and each is written whole or not at all (_write_all): a failure leaves the previous
    outputs as they were."""
    run_dir = Path(run_dir)
    try:
        raw = (run_dir / "analysis.yaml").read_bytes()
    except OSError as exc:
        raise ValueError(f"analysis.yaml can't be read ({exc}): run `check` and fix what it says first") from None
    errors = [p for p in check(run_dir, resolve, audience=audience, workloads=workloads, people=people,
                               analysis_bytes=raw) if p.level == "error"]
    if errors:
        raise ValueError(f"the analysis has {len(errors)} check errors: run `check` and fix them first")
    digest = json.loads((run_dir / "digest.json").read_text(encoding="utf-8"))
    environment = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=select_autoescape(("html", "j2")),
                              trim_blocks=True, lstrip_blocks=True)
    analysis = parse_analysis(raw.decode("utf-8"))
    hide = hidden_labels(analysis)
    spans = revision_spans(run_dir, analysis)
    page = _hide_page(environment.get_template("report.html.j2").render(
        **_context(digest, analysis, describe or (lambda _ref: None), spans)), hide)
    shown = _still_shown(page, hide)
    if shown:
        raise ValueError(f"the report would still show labels you hid ({', '.join(shown)}): render again after "
                         "checking where they come from")
    held = _page_personal(page)
    if held:
        raise ValueError(f"the report would show personal data or credentials ({', '.join(held)}): find where the "
                         "digest, the analysis or a revision's text now carries it, then render again")
    vetted = snapshot_urls(digest.get("practices"))
    spanned = frozenset(address for span in spans.values() if span is not None
                        for address in addresses(span, markdown=False))
    off = _page_off_list(page, digest, vetted, spanned)
    if off:
        raise ValueError(f"the report would show or link {_named(off)}{OFF_LIST}")
    extra: dict[str, str] = {}
    if review_id is not None:
        check_review_id(review_id)
        hide_text = hider(hide) if hide else (lambda text: text)
        analysis_sha256 = hashlib.sha256(raw).hexdigest()
        markdown, summary = render_summary(digest, analysis, batch_label or "", review_id, hide_text,
                                           report_link=report_link, analysis_sha256=analysis_sha256)
        suggestions = render_suggestions(digest, analysis, review_id, hide_text)
        prose = [markdown.split("---\n", 2)[-1], *summary["headline"],
                 *(x for item in suggestions["items"] for x in (item["text"], item["reason"]))]
        held = sorted({kind for text in prose for kind, _ in find(text)})
        if held:
            raise ValueError(f"the summary would show personal data or credentials ({', '.join(held)}): find where the "
                             "analysis carries it, then render again")
        # Read as markdown reads it, where a field's text and the next one's meet on a line. The review's label and its
        # name are the user's: each is read as a plain word where the summary writes it, and nowhere else.
        gated, _ = render_summary(digest, analysis, "label", "review", hide_text, report_link=report_link)
        off = [address for address in addresses(gated) if off_list(address, vetted)]
        if off:
            raise ValueError(f"the summary would show or link {_named(off)}{OFF_LIST}")
        extra = {"summary.md": markdown,
                 "summary.json": json.dumps(summary, ensure_ascii=False, indent=1) + "\n",
                 "suggestions.json": json.dumps(suggestions, ensure_ascii=False, indent=1) + "\n"}
    _write_all(run_dir, _encoded({"report.html": page, **extra}))
    return run_dir / "report.html"


def _encoded(outputs: dict[str, str]) -> dict[str, bytes]:
    """Each output as the UTF-8 it is written in, every one encoded before any is written: a ValueError names one that
    can't be, holding half of a character (a lone surrogate), which UTF-8 has no bytes for."""
    encoded: dict[str, bytes] = {}
    for name, text in outputs.items():
        half = LONE_SURROGATE.search(text)
        if half:
            raise ValueError(f"{name} would hold half of a character, a lone surrogate (\\u{ord(half.group(0)):04x}), "
                             "which UTF-8 can't write: find where the analysis or the traces carry it, then render "
                             "again")
        encoded[name] = text.encode("utf-8")
    return encoded


def _write_all(folder: Path, outputs: dict[str, bytes]) -> None:
    """Each output written whole or not at all, in `folder`: all of them to files of their own beside their places
    first, then each moved into its place (os.replace), so that a failure leaves no output empty or cut, the previous
    ones as they were, and no file left over."""
    staged: list[tuple[Path, Path]] = []
    try:
        for name, data in outputs.items():
            temporary = folder / f".{name}.{secrets.token_hex(6)}.tmp"
            staged.append((temporary, folder / name))
            with open(temporary, "xb") as out:
                out.write(data)
        for temporary, target in staged:
            os.replace(temporary, target)
    finally:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)


def find_chrome() -> str | None:
    """SAI_CHROME when set (then only it), else Chrome's macOS path, else chromium or google-chrome on PATH."""
    chosen = os.environ.get("SAI_CHROME")
    if chosen:
        return chosen if Path(chosen).is_file() else None
    if Path(CHROME_MAC).is_file():
        return CHROME_MAC
    return next((found for name in ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable")
                 if (found := shutil.which(name))), None)


def to_pdf(html: Path, chrome: str | None = None, timeout: int = 120) -> Path | None:
    """Print the report with headless Chrome in a throwaway profile; None when there is no Chrome or it fails."""
    chrome = chrome or find_chrome()
    if not chrome:
        return None
    pdf = Path(html).with_suffix(".pdf")
    pdf.unlink(missing_ok=True)            # a failed print must not leave the last run's PDF looking new
    with tempfile.TemporaryDirectory() as profile:
        command = [chrome, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
                   "--disable-background-networking", "--disable-component-update", "--disable-extensions",
                   "--disable-sync", f"--user-data-dir={profile}", "--no-pdf-header-footer", "--print-to-pdf-no-header",
                   f"--print-to-pdf={pdf}", Path(html).resolve().as_uri()]
        try:
            subprocess.run(command, capture_output=True, timeout=timeout, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return None
    return pdf if pdf.is_file() and pdf.stat().st_size > 0 else None
