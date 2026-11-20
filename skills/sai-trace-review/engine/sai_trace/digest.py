"""A digest of traces: what the script measures, for Claude to read instead of the raw exports (`digest.md`) and for
the check and the report to resolve against (`digest.json`). Free text is masked and cut; files are named, never
located."""
from __future__ import annotations

import ast
import hashlib
import json
import statistics
from collections import Counter
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from urllib.parse import urlparse

from .anatomy import configurations, trace_anatomy
from .calls import RELIABLE_SCALE, call_messages, messages_source, model_calls, scaled_by
from .conversation import conversation, payload, preview, prompt_anatomy, text_of
from .flags import PUBLIC_URL, URL, compute_flags, plural
from .load import Trace, TraceFormatError, as_dict, load_bytes, normalize, trace_label
from .practice_checks import aggregate, listed_candidates, run_checks, settle_across, unseen_scope
from .practices import SURFACES, Rulebook, load_rulebook
from .privacy import mask, scan, strings
from .stacks import load_catalog, snapshot as stacks_snapshot
from .timing import BUCKETS, breakdown, gaps
from .tokens import Tokenizer, get_tokenizer
from .toolfacts import definitions

SCHEMA = 1
COMPOSITION = ("system", "tool_schemas", "conversation", "tool_results", "escape_overhead")
TOOL_RESULT_ROWS = 15
STATUS_WORDS = {"gap": "gap", "met": "met", "not-seen": "not seen"}
CANDIDATES_SHOWN = 8                # a judged rule's candidates digest.md lists, at most


def versions_text(value) -> str:
    """Framework versions as text: {'deepagents': '0.7.13'} (a dict or its repr) → deepagents 0.7.13."""
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value
    if isinstance(value, dict):
        return ", ".join(f"{k} {v}" for k, v in value.items())
    return "" if value is None else str(value)


def framework_text(fingerprint: dict) -> str:
    """The integration and its versions in one phrase, without saying the name twice."""
    versions, integration = versions_text(fingerprint.get("versions")), str(fingerprint.get("integration") or "")
    return versions if integration and integration in versions else " ".join(filter(None, [integration, versions]))


def _masked(value):
    """Identity fields can hold an address or a number: masked like every preview."""
    return mask(value) if isinstance(value, str) else value


def _fingerprint(trace: Trace) -> dict:
    sdk = otel = service = None
    for node in trace.nodes:
        scope = node.meta.get("scope") if isinstance(node.meta.get("scope"), dict) else {}
        resource = node.meta.get("resourceAttributes") if isinstance(node.meta.get("resourceAttributes"), dict) else {}
        sdk = sdk or (f"{scope.get('name')} {scope.get('version') or ''}".strip() if scope.get("name") else None)
        otel = otel or resource.get("telemetry.sdk.version")
        service = service or resource.get("service.name")
    meta = as_dict(trace.raw.get("metadata"))
    integration = meta.get("ls_integration") or next(
        (n.meta["ls_integration"] for n in trace.nodes if n.meta.get("ls_integration")), None)
    versions = meta.get("versions") or next((n.meta["versions"] for n in trace.nodes if n.meta.get("versions")), None)
    steps = [n.meta["langgraph_step"] for n in trace.nodes if isinstance(n.meta.get("langgraph_step"), int)]
    return {"sdk": sdk, "otel": otel, "service_name": service, "integration": integration,
            "versions": versions if isinstance(versions, str | dict) or versions is None else str(versions),
            "langgraph": bool(steps) or any(n.name == "LangGraph" or n.meta.get("langgraph_node") for n in trace.nodes),
            "langgraph_step_max": max(steps) if steps else None,
            "middlewares": sorted({n.name.split(".")[0] for n in trace.nodes if n.layer == "middleware"})}


def _tree(trace: Trace, sizes: dict) -> list[dict]:
    rows, seen = [], set()
    stack = list(reversed(trace.roots()))
    while stack:
        node = stack.pop()
        if node.id in seen:
            continue
        seen.add(node.id)
        rows.append(node)
        stack.extend(reversed(trace.children.get(node.id, [])))
    rows += [n for n in trace.nodes if n.id not in seen]       # members of a parent cycle
    return [{"id": n.id, "parent": n.parent, "depth": n.depth, "type": n.type, "name": n.name, "layer": n.layer,
             "start_s": round(n.start, 3), "end_s": round(n.end, 3), "dur_s": round(n.dur, 3), "level": n.level,
             "status": preview(n.status) if n.status else None, "bytes_in": sizes[n.id][0], "bytes_out": sizes[n.id][1]}
            for n in rows]


def _tool_spans(trace: Trace, sizes: dict) -> list[dict]:
    spans = []
    for node in trace.nodes:
        if node.layer != "tool":
            continue
        out = node.raw.get("output")
        status = out.get("status") if isinstance(out, dict) else None
        call_id = out.get("tool_call_id") if isinstance(out, dict) else None
        spans.append({"id": node.id, "name": node.name, "start_s": round(node.start, 3), "dur_s": round(node.dur, 3),
                      "bytes_in": sizes[node.id][0], "bytes_out": sizes[node.id][1], "chars_out": len(text_of(out)),
                      "call_id": call_id, "status": status,
                      "error": node.level == "ERROR" or status == "error",
                      "input_preview": preview(text_of(node.raw.get("input"))), "output_preview": preview(text_of(out))})
    return spans


def _public_links(trace: Trace, history: list, history_node: str | None) -> dict:
    found: dict[str, str] = {}
    for node in trace.nodes:
        if node.type in ("TOOL", "GENERATION"):
            for text in strings(node.raw.get("output")):
                for url in URL.findall(text):
                    if PUBLIC_URL.search(url):
                        found.setdefault(url, node.id)
    for msg in history:
        if msg.role == "tool" and history_node:
            for url in URL.findall(msg.decoded or msg.text):
                if PUBLIC_URL.search(url):
                    found.setdefault(url, history_node)
    return {"count": len(found), "hosts": dict(Counter(urlparse(u).netloc for u in found)),
            "nodes": sorted(set(found.values()))}


@cache
def _package_rulebook() -> Rulebook:
    """The package's rulebook, read once in a process for a trace digested on its own (`build` reads it per build)."""
    return load_rulebook()


def digest_trace(trace: Trace, tok: Tokenizer, rulebook: Rulebook | None = None) -> dict:
    """One trace's digest, with its best-practice results (`practices`) measured against `rulebook`, or the package's
    own when none is given."""
    data = payload(trace)
    sizes = data.pop("sizes")
    calls = model_calls(trace, tok)
    source = max(calls, key=lambda c: c["messages_in"]) if calls else None
    msgs, tools = call_messages(trace, source["id"]) if source else ([], [])
    history_node = messages_source(trace, source["id"]) if source else None
    talk = {"source_call": history_node, "messages": len(msgs), **conversation(msgs)} if msgs else None
    raw = trace.raw
    d = {
        "label": trace.label, "file": mask(Path(trace.file).name), "sha256": None, "id": raw.get("id"),
        "name": _masked(raw.get("name")), "timestamp": raw.get("timestamp"), "latency_s": raw.get("latency"),
        "session_id": _masked(raw.get("sessionId")), "user_id": _masked(raw.get("userId")), "public": raw.get("public"),
        "input_preview": preview(text_of(raw.get("input"))),
        "fingerprint": _fingerprint(trace),
        "counts": {"observations": len(trace.nodes), "by_type": dict(Counter(n.type for n in trace.nodes)),
                   "by_layer": dict(Counter(n.layer for n in trace.nodes))},
        "bytes": data, "tree": _tree(trace, sizes), "timing": {**breakdown(trace), "gaps": gaps(trace)},
        "llm_calls": calls, "tool_spans": _tool_spans(trace, sizes), "conversation": talk,
        "prompt": prompt_anatomy(msgs, tools, tok) if msgs else None, "privacy": scan(raw),
        "public_links": _public_links(trace, msgs, history_node),
    }
    session = raw.get("sessionId")
    d["session_key"] = hashlib.sha256(str(session).encode("utf-8")).hexdigest()[:12] if session else None
    d["definitions"] = definitions(trace)
    d["agent"] = trace_anatomy(trace, d, msgs, tools)
    d["flags"] = compute_flags(trace, d)
    d["practices"] = run_checks(trace, d, rulebook if rulebook is not None else _package_rulebook())
    return d


def _spread(values) -> dict | None:
    numbers = [v for v in values if isinstance(v, int | float)]
    if not numbers:
        return None
    return {"median": round(statistics.median(numbers), 4), "min": min(numbers), "max": max(numbers)}


def _aggregate(traces: list[dict]) -> dict:
    calls = [c for t in traces for c in t["llm_calls"]]
    turns = [turn for t in traces if t["conversation"] for turn in t["conversation"]["turns"] if turn["steps"]]
    return {"traces": len(traces), "latency_s": _spread(t["timing"]["total"] for t in traces),
            "model_calls": _spread(len(t["llm_calls"]) for t in traces),
            "prompt_tokens": _spread(c["prompt_tokens"] for c in calls),
            "cache_ratio": _spread(c["cache_ratio"] for c in calls),
            "steps_per_turn": _spread(turn["steps"] for turn in turns),
            "flags": dict(Counter(f["code"] for t in traces for f in t["flags"]))}


def build(files: list[Path], tokenizer: str = "auto", select: list[tuple[str, int]] | None = None) -> dict:
    """The digest of every trace in `files`, or, with `select`, of only those (file stem, n-th trace from 1) pairs.
    A trace keeps its label either way: `stem` alone in a one-trace file, else `stem#n`, and its file's SHA-256, of the
    bytes read once and digested. The best-practice results are measured against the rulebook, read once, a rule whose
    criterion spans the review's traces is settled across them, and the digest keeps a snapshot of the rulebook
    (`practices`) and of the NVIDIA stack catalog (`stacks`)."""
    tok = get_tokenizer(tokenizer)
    rulebook, catalog = load_rulebook(), load_catalog()
    wanted = None if select is None else set(select)
    found: set[tuple[str, int]] = set()
    traces: list[dict] = []
    labels: set[str] = set()
    for path in map(Path, files):
        if wanted is not None and not any(stem == path.stem for stem, _ in wanted):
            continue
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise TraceFormatError(f"{path.name}: not readable JSON ({exc})") from exc
        raws, sha = load_bytes(data, path.name), hashlib.sha256(data).hexdigest()
        for i, raw in enumerate(raws, 1):
            if wanted is not None and (path.stem, i) not in wanted:
                continue
            found.add((path.stem, i))
            label = trace_label(path.stem, i, len(raws))
            while label in labels:
                label += "-2"
            labels.add(label)
            d = digest_trace(normalize(raw, label, path.name), tok, rulebook)
            d["sha256"] = sha
            traces.append(d)
    if wanted is not None and wanted - found:
        raise ValueError("not in these files: " + ", ".join(f"{stem}#{n}" for stem, n in sorted(wanted - found)))
    settle_across(traces, rulebook)
    agents = configurations(traces)
    return {"schema": SCHEMA, "generated": datetime.now(UTC).isoformat(timespec="seconds"), "tokenizer": tok.name,
            "traces": traces, "aggregate": {**_aggregate(traces), "agents": agents},
            "practices": aggregate(traces, rulebook), "stacks": stacks_snapshot(catalog)}


def write(digest: dict, out: Path) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "digest.json").write_text(json.dumps(digest, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "digest.md").write_text(render_md(digest), encoding="utf-8")


# ---- digest.md ------------------------------------------------------------------------------------------------------

def _n(value) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:,.2f}"
    return f"{value:,}" if isinstance(value, int) else str(value)


def _kb(size: int) -> str:
    return f"{size / 1_000_000:.1f} MB" if size >= 1_000_000 else f"{size / 1000:.0f} KB" if size >= 1000 else f"{size} B"


def _tree_lines(rows: list[dict]) -> list[str]:
    children: dict = {}
    ids = {r["id"] for r in rows}
    for row in rows:
        children.setdefault(row["parent"] if row["parent"] in ids else None, []).append(row)
    lines: list[str] = []

    def line(row: dict) -> str:
        sizes = f" · in {_kb(row['bytes_in'])} / out {_kb(row['bytes_out'])}" if row["bytes_in"] or row["bytes_out"] else ""
        level = f" · {row['level']}" if row["level"] not in ("DEFAULT", None) else ""
        return (f"{'  ' * row['depth']}- [{row['type']}] {row['name']} · {row['layer']} · "
                f"{row['start_s']:.2f}→{row['end_s']:.2f} s ({row['dur_s']:.2f} s){sizes}{level} · `{row['id']}`")

    def walk(parent) -> None:
        kids = children.get(parent, [])
        i = 0
        while i < len(kids):
            run = [kids[i]]
            while (kids[i]["layer"] == "middleware" and i + len(run) < len(kids)
                   and kids[i + len(run)]["layer"] == "middleware" and kids[i + len(run)]["id"] not in children):
                run.append(kids[i + len(run)])
            if len(run) > 1 and kids[i]["id"] not in children:
                first, last = run[0], run[-1]
                lines.append(f"{'  ' * first['depth']}- middleware ×{len(run)}: "
                             + " → ".join(r["name"] for r in run)
                             + f" · {first['start_s']:.2f}→{last['end_s']:.2f} s "
                               f"({sum(r['dur_s'] for r in run):.2f} s)")
                i += len(run)
                continue
            lines.append(line(kids[i]))
            walk(kids[i]["id"])
            i += 1

    walk(None)
    return lines


def _trace_md(t: dict) -> list[str]:
    fp, timing = t["fingerprint"], t["timing"]
    graph = f"yes (steps up to {fp['langgraph_step_max']})" if fp["langgraph"] else "no"
    types = ", ".join(f"{k} {v}" for k, v in sorted(t["counts"]["by_type"].items()))
    out = [f"## {t['label']} — {t['timestamp']} · {timing['total']:.2f} s · trace `{t['id']}`", "",
           f"File: {t['file']} · user message: “{t['input_preview']}”",
           (f"Fingerprint: {fp['sdk']} · OTel {fp['otel']} · service {fp['service_name']} · {framework_text(fp)} · "
            f"LangGraph {graph} · middlewares: {', '.join(fp['middlewares']) or '–'}"),
           (f"Observations: {t['counts']['observations']} ({types}) · {_kb(t['bytes']['total_bytes'])}"),
           "", "### Time", "", "| bucket | seconds | share |", "|---|---:|---:|"]
    for bucket in BUCKETS:
        share = timing[bucket] / timing["total"] if timing["total"] else 0
        out.append(f"| {bucket} | {timing[bucket]:.2f} | {share:.0%} |")
    if timing["gaps"]:
        out += ["", "Untraced gaps (no child span): " + "; ".join(
            f"{g['name']} {g['start']:.2f}→{g['end']:.2f} s ({g['dur']:.2f} s, `{g['node']}`)" for g in timing["gaps"][:6])]
    out += ["", "### Span tree", "", *_tree_lines(t["tree"])]
    if t["llm_calls"]:
        out += ["", "### Model calls", "",
                "| # | call (inner) | model | start s | dur s | TTFT s | prompt | cached | out | tok/s | temp | max | tools called |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
        for i, c in enumerate(t["llm_calls"], 1):
            p = c["params"]
            out.append(f"| {i} | `{c['id']}` (`{c['inner_id'] or '–'}`) | {c['model']} | {c['start_s']:.2f} | "
                       f"{c['dur_s']:.2f} | {_n(c['ttft_s'])} | {_n(c['prompt_tokens'])} | {_n(c['cached_tokens'])} | "
                       f"{_n(c['completion_tokens'])} | {_n(c['decode_tps'])} | {_n(p.get('temperature'))} | "
                       f"{_n(p.get('max_tokens', p.get('max_completion_tokens')))} | "
                       f"{', '.join(c['tool_calls_out']) or 'answer'} |")
        method = t["llm_calls"][0]["composition"]["method"]
        out += ["", f"Context of each call (tokens; {method}):", "",
                "| # | system | tool schemas | conversation | tool results | escape overhead | total | scaled |",
                "|---|---:|---:|---:|---:|---:|---:|---|"]
        out += [_composition_row(i, c["composition"]) for i, c in enumerate(t["llm_calls"], 1)]
        if not all(c["composition"].get("reliable", True) for c in t["llm_calls"]):
            low, high = RELIABLE_SCALE
            out += ["", (f"~ an estimate: the call's recorded input doesn't explain its measured prompt (its parts "
                         f"scaled outside ×{low:.2f}–×{high:.2f}, or not scaled where it measured none), so the "
                         "parts are a guess at the split, not measures: don't cite them as measured. A scaled row's "
                         "total is its measured prompt.")]
    talk = t["conversation"]
    if talk:
        out += ["", f"### Conversation (history carried by `{talk['source_call']}`, {talk['messages']} messages)", "",
                "| turn | at | user | steps | tool calls | result chars | escaped | cut | evicted | errors |",
                "|---:|---|---|---:|---|---:|---:|---:|---:|---:|"]
        for turn in talk["turns"]:
            tools = ", ".join(f"{k}×{v}" for k, v in turn["tool_calls"].items()) or "–"
            out.append(f"| {turn['index']} | {turn['at'] or '–'} | {turn['user_preview']} | {turn['steps']} | {tools} | "
                       f"{_n(turn['tool_result_chars'])} | {turn['escaped_results']} | {turn['truncated']} | "
                       f"{turn['evicted']} | {turn['errors']} |")
        largest = sorted(talk["tool_results"], key=lambda r: -r["chars"])[:TOOL_RESULT_ROWS]
        if largest:
            out += ["", "Largest tool results:", "", "| turn | tool | chars | escaped | cut | evicted → read back | error |",
                    "|---:|---|---:|---|---:|---|---|"]
            for r in largest:
                out.append(f"| {r['turn']} | {r['name']} | {_n(r['chars'])} | {'yes' if r['escaped'] else ''} | "
                           f"{_n(r['truncated_more']) if r['truncated_more'] is not None else ''} | "
                           f"{('yes → ' + _n(r['read_back_chars'])) if r['evicted'] else ''} | "
                           f"{'yes' if r['error'] else ''} |")
        if talk["error_messages"]:
            out += ["", "Errors in the history: " + "; ".join(f"turn {e['turn']}: “{e['preview']}”"
                                                             for e in talk["error_messages"])]
    anatomy = t["prompt"]
    if anatomy:
        sections = sorted(anatomy["sections"], key=lambda s: -s["chars"])[:8]
        out += ["", "### Prompt anatomy", "",
                f"System prompt: {_n(anatomy['system_chars'])} characters (~{_n(anatomy['system_tokens'])} tokens), "
                f"{len(anatomy['sections'])} headed sections; largest: "
                + ", ".join(f"{s['title']} ({_n(s['chars'])})" for s in sections),
                "Repeated lines: " + ("; ".join(f"“{r['text']}” ×{r['count']}" for r in anatomy["repeated_lines"][:5])
                                      or "none"),
                "Memory blocks: " + (", ".join(f"<{b['tag']}> ({_n(b['chars'])})" for b in anatomy["memory_blocks"])
                                     or "none"),
                f"Tools: {anatomy['tool_count']} ({_n(anatomy['tool_schema_chars'])} characters of schemas); MCP servers: "
                + (", ".join(f"{k} ({v})" for k, v in anatomy["servers"].items()) or "none") + "; largest schemas: "
                + ", ".join(f"{s['name']} ({_n(s['chars'])})" for s in anatomy["tools"][:6])]
    out += _agent_md(t)
    data = t["bytes"]
    out += ["", "### Payload", "",
            f"{_kb(data['total_bytes'])}; by type: " + ", ".join(f"{k} {_kb(v)}" for k, v in data["by_type"].items()),
            "Largest observations: " + ", ".join(f"{r['name']} {_kb(r['bytes'])} (`{r['id']}`)" for r in data["largest"][:5]),
            (f"State logged in {data['repeated_state']['count']} framework spans: "
             f"{_kb(data['repeated_state']['bytes'])} ({data['repeated_state']['share']:.0%} of the trace)"),
            "", "### Privacy", "",
            "Found (values never shown): " + ", ".join(f"{k} {v}" for k, v in t["privacy"].items())
            + f" · public-looking links: {t['public_links']['count']}"
            + (f" ({', '.join(t['public_links']['hosts'])})" if t["public_links"]["count"] else ""),
            "", "### Flags (hypotheses: verify with `show`)", ""]
    for flag in t["flags"]:
        out.append(f"- **[{flag['severity']}] {flag['code']}** — {flag['summary']}")
        out += [f"  - `{e['observation']}` {e['detail']}" for e in flag["evidence"]]
    if not t["flags"]:
        out.append("- none")
    return out


def _composition_row(i: int, parts: dict) -> str:
    """One call's row of what its context is made of, then the factor its parts were scaled by (calls.scaled_by). A
    composition that is an estimate (not `reliable`) says so, and marks its parts ~, and its total where it wasn't
    scaled to the measured prompt."""
    estimate = not parts.get("reliable", True)

    def cell(value: int, marked: bool) -> str:
        return f"~{_n(value)}" if marked and value else _n(value)

    total = sum(parts[k] for k in COMPOSITION)
    return (f"| {i} | " + " | ".join(cell(parts[k], estimate) for k in COMPOSITION)
            + f" | {cell(total, parts.get('scale') is None)} | {scaled_by(parts)}"
            + (", an estimate |" if estimate else " |"))


def _size(chars: int) -> str:
    return f"{chars / 1000:.1f}K" if chars >= 1000 else str(chars)


def _marks(call: dict) -> str:
    return "".join(mark for mark, on in (("!", call["error"]), ("e", call["escaped"]), ("→file", call["evicted"]),
                                         ("✂", call["truncated"])) if on)


def _turn_lines(turn: dict) -> list[str]:
    """One turn as tokens `tool→place size marks`, `+` joining calls of one step, consecutive one-call steps of the
    same tool and place collapsed to ×n; wrapped between tokens."""
    tokens: list[list] = []                     # [signature, count, chars, parallel]
    for step in turn["steps"]:
        if not step["calls"]:
            tokens.append([f"answer {_size(step['text_chars'])}", 1, None, False])
            continue
        for i, call in enumerate(step["calls"]):
            marks = _marks(call)
            signature = f"{call['tool']}→{call['place']}" + (f" {marks}" if marks else "")
            last = tokens[-1] if tokens else None
            if (len(step["calls"]) == 1 and last and last[0] == signature and last[2] is not None
                    and not last[3]):
                last[1] += 1
                last[2] += call["result_chars"]
            else:
                tokens.append([signature, 1, call["result_chars"], i > 0])
    words = [(" + " if parallel else " · ",
              signature if chars is None else f"{signature}{f' ×{count}' if count > 1 else ''} {_size(chars)}")
             for signature, count, chars, parallel in tokens]
    lines, line = [], f"- turn {turn['index']} ({len(turn['steps'])} steps): "
    for i, (joint, word) in enumerate(words):
        piece = word if i == 0 else joint + word
        if i and len(line) + len(piece) > 110:
            lines.append(line.rstrip())
            line = "    " + piece.lstrip()
        else:
            line += piece
    lines.append(line.rstrip())
    return lines


def _agent_md(t: dict) -> list[str]:
    a = t.get("agent") or {}
    if not a.get("tools") and not a.get("turns"):
        return []
    key = f" (configuration {t['agent_key']})" if t.get("agent_key") else ""
    out = ["", f"### Agent anatomy{key}", ""]
    by_source: dict[str, list[dict]] = {}
    for row in a["tools"]:
        by_source.setdefault(row["source"], []).append(row)
    out.append("Tools by source: " + " · ".join(f"{source} {len(rows)} ({plural(sum(r['calls'] for r in rows), 'call')})"
                                                for source, rows in by_source.items()))
    for name, server in a["servers"].items():
        out.append(f"- MCP server **{name}**: {server['calls']} calls · {_n(server['result_chars'])} characters into the "
                   f"context · escaped {server['escaped']} · moved to a file {server['evicted']} · errors "
                   f"{server['errors']}" + (f" · never called: {', '.join(server['idle'])}" if server["idle"] else ""))
        out += [f"  - {r['name']}({', '.join(r['params'])}) ×{r['calls']} — {r['description'] or '–'}"
                for r in a["tools"] if r["server"] == name]
    others = [r for r in a["tools"] if r["source"] != "mcp"]
    if others:
        out.append("Tools not from MCP: " + ", ".join(f"{r['name']} [{r['source']}] ×{r['calls']}" for r in others))
    if a["files"]:
        out.append("Folders: " + " · ".join(f"{folder}: " + ", ".join(f"{k} {v}" for k, v in stats.items() if v)
                                            for folder, stats in a["files"].items()))
    shell = a["shell"]
    if shell["calls"]:
        out.append(f"Shell: {shell['calls']} calls · programs "
                   + (", ".join(f"{k} ×{v}" for k, v in shell["programs"].items()) or "none") + " · scripts "
                   + (", ".join(f"{k} ×{v}" for k, v in shell["scripts"].items()) or "none")
                   + f" · errors {shell['errors']}")
    skills = a["skills"]
    if skills["offered"] or skills["seen"]:
        seen = "; ".join(f"{name}: " + ", ".join(filter(None, [
            f"loaded {_n(s['loaded']['chars'])} (cut {_n(s['loaded']['cut'])})" if s["loaded"] else "",
            f"files read {s['files_read']}" if s["files_read"] else "",
            f"scripts run {s['scripts_run']}" if s["scripts_run"] else "", "imported" if s["imported"] else ""]))
            for name, s in skills["seen"].items())
        out.append(f"Skills: offered {', '.join(skills['offered']) or 'none listed'}" + (f" · {seen}" if seen else ""))
    c = a["config"]
    out.append("Settings: sandbox " + (", ".join(f"{k}={v}" for k, v in c["sandbox"]) or "–")
               + f" · subagents {_n(c['subagents'])} · client tools {', '.join(c['client_tools']) or '–'} · models "
               + (", ".join(c["models"]) or "–") + " · sampling "
               + (", ".join(f"{k}={v}" for k, v in c["sampling"]) or "–"))
    if c["hooks"]:
        out.append("Hooks: " + " → ".join(f"{hook}: {', '.join(classes)}" for hook, classes in c["hooks"].items()))
    out += ["", ("Turns (tool→place size marks: `!` error, `e` escaped, `→file` moved to a file, `✂` cut; "
                 "`+` joins calls of one step):"), ""]
    out += [line for turn in a["turns"] for line in _turn_lines(turn)]
    return out


def _configuration_md(a: dict) -> str:
    differs = a["differs"]
    change = "; ".join(filter(None, ["adds " + ", ".join(differs["added"]) if differs["added"] else "",
                                     "lacks " + ", ".join(differs["missing"]) if differs["missing"] else ""]))
    turns = ", ".join(f"{t['trace']}#{t['turn']} ({t['steps']} steps)" for t in a["turns"])
    return (f"- **{a['key']}**: traces {', '.join(a['traces'])} · {len(a['tools_offered'])} tools"
            + (f" · {change}" if change else "") + f" · distinct turns: {turns or 'none'}")


def _where(item: dict) -> str:
    """Where a piece of evidence is, as `show` takes it: the observation, then its field and the path inside it."""
    return " ".join(filter(None, [f"`{item['observation']}`", item.get("field"),
                                  item.get("path") if item.get("field") else None]))


def _measured_line(result: dict, per_trace: list[tuple[str, dict]]) -> str:
    """One measured rule: its status across the traces and what each measured. Traces that measured the same are one
    group; where they differ, each group is named by its traces' labels. A gap points at its first piece of evidence,
    and, in a digest of several traces, at the trace that holds it."""
    groups: dict[tuple[str, str], list[str]] = {}
    pointers: dict[tuple[str, str], str] = {}
    for label, found in per_trace:
        mine = found.get(result["id"])
        if mine is None:
            continue
        key = (mine["status"], (mine.get("measured") or {}).get("summary") or "")
        groups.setdefault(key, []).append(label)
        if mine["status"] == "gap" and mine.get("evidence") and key not in pointers:
            pointers[key] = _where(mine["evidence"][0]) + (f" in {label}" if len(per_trace) > 1 else "")

    def said(key: tuple[str, str]) -> str:
        return key[1] + (f" (e.g. {pointers[key]})" if key in pointers else "")

    head = f"- {result['id']} {STATUS_WORDS.get(result['status'], result['status'])}: "
    if len(groups) <= 1:
        return head + (said(next(iter(groups))) if groups else "no trace measured it")
    return head + " · ".join(f"{', '.join(labels)}: {STATUS_WORDS.get(key[0], key[0])}, {said(key)}"
                             for key, labels in groups.items())


def judged_notes(rule: dict, traces: list[dict]) -> tuple[str | None, list[str] | None]:
    """What a digest's traces say of a rule the run judges (a rule as the digest's snapshot keeps it): why none of them
    shows its platform, when none does; else the candidates the engine lists for it (CANDIDATES), from the traces where
    it applies, or None when it lists none for this rule. digest.md and the `practices` command both say it."""
    absent = unseen_scope(rule["scope"], traces)
    if absent:
        return absent, None
    return None, listed_candidates(rule["id"], rule["scope"], traces)


def _judged_line(rule: dict, traces: list[dict]) -> str:
    """One rule for the run to judge: its id, kind and scope, title, and where a trace shows it (`observe`, how to
    judge it); whether no trace shows its platform; and the candidates the engine lists for it (judged_notes)."""
    tags = [tag for tag in ("both" if rule["kind"] == "both" else None,
                            None if rule["scope"] == "all" else rule["scope"]) if tag]
    line = f"- {rule['id']}" + (f" ({', '.join(tags)})" if tags else "") + f" {rule['title']}: {rule['observe']}"
    absent, found = judged_notes(rule, traces)
    if absent:
        return line + f" (not in these traces: {absent})"
    if found is not None:
        more = f"; and {len(found) - CANDIDATES_SHOWN} more" if len(found) > CANDIDATES_SHOWN else ""
        line += (f". Candidates: {'; '.join(found[:CANDIDATES_SHOWN])}{more}." if found
                 else ". No candidates in these traces.")
    return line


def _practices_md(digest: dict) -> list[str]:
    """The best-practice checks: per surface, each measured rule's status and what was measured, one line each; then
    the rules the run judges, with how to judge each. Nothing for a digest made before the checks."""
    practices = digest.get("practices")
    if not isinstance(practices, dict) or not practices.get("results"):
        return []
    rules = {rule["id"]: rule for rule in practices.get("rules") or []}
    traces = digest.get("traces") or []
    per_trace = [(t["label"], {r["id"]: r for r in t.get("practices") or []}) for t in traces]
    out = ["## Best practice checks", "",
           (f"Rulebook {practices['version']}. The engine measured each rule below on every trace: a gap is only "
            "what a trace shows, and a gap in any trace is a gap. A rule is not seen where the traces don't hold what "
            "it needs, or don't show the platform it is scoped to. Each result's evidence (observation, field and "
            "path) is in digest.json, under its trace's practices. The run may add a note to a measured rule, never "
            "another status."),
           ""]
    for surface, title in SURFACES.items():
        lines = [_measured_line(result, per_trace) for result in practices["results"]
                 if (rules.get(result["id"]) or {}).get("surface") == surface]
        if lines:
            out += [f"{title}:", "", *lines, ""]
    judged = [rule for rule in practices.get("rules") or [] if rule.get("kind") != "mechanical"]
    if judged:
        out += ["### Judgment rules for the run", "",
                ("Judge each with `show`, from where a trace shows it, and give it a status in the analysis's "
                 "practices block; a both rule's measure is above. A rule scoped to a platform applies only where a "
                 "trace shows that platform."), ""]
        out += [_judged_line(rule, traces) for rule in judged] + [""]
    return out


def render_md(digest: dict) -> str:
    agg = digest["aggregate"]
    out = ["# Trace digest", "",
           (f"Generated {digest['generated']} · tokenizer: {digest['tokenizer']} · {agg['traces']} traces. Numbers are "
            "measured by the script; flags are hypotheses to verify with `show`. Text is masked and cut to 160 "
            "characters."),
           ""]
    rows = [("wall time per trace (s)", agg.get("latency_s")), ("model calls per trace", agg.get("model_calls")),
            ("prompt tokens per call", agg.get("prompt_tokens")), ("cache ratio per call", agg.get("cache_ratio")),
            ("model steps per user turn (history)", agg.get("steps_per_turn"))]
    out += ["## Across traces", "", "| | median | min | max |", "|---|---:|---:|---:|"]
    out += [f"| {name} | {_n(s['median'])} | {_n(s['min'])} | {_n(s['max'])} |" for name, s in rows if s]
    flags = agg.get("flags") or {}
    out += ["", "Flags: " + (", ".join(f"{k} ×{v}" for k, v in sorted(flags.items())) or "none"), ""]
    if agg.get("agents"):
        out += ["## Agent configurations", "",
                "Traces whose model calls offer the same tools are one agent; each lists its turns once.", ""]
        out += [_configuration_md(a) for a in agg["agents"]] + [""]
    out += _practices_md(digest)
    for trace in digest["traces"]:
        out += _trace_md(trace) + [""]
    return "\n".join(out)
