"""The report's pictures as inline SVG: the reconstructed harness (lanes), where each turn's time goes (a timeline per
trace and a breakdown across traces) and what each model call reads (composition).

Colours are CSS classes the report styles for light and dark (s1–s5 are the categorical slots in a fixed order).
Every text is escaped and every mark carries a <title> tooltip; the report's appendix has the same numbers as tables."""
from __future__ import annotations

import html
import math
import re
from itertools import pairwise

W = 1000                                   # viewBox width; the SVG scales to its column
STEP_CHAR, NOTE_CHAR, NAME_CHAR = 7.4, 6.4, 7.0   # average glyph widths (px) used to size boxes
BOX_MIN, BOX_MAX, PAD = 104, 236, 11
LANE_LABEL = 158
GAP_X, ROW_GAP, LANE_GAP = 24, 26, 30
BAR, ROW = 14, 30                          # bar thickness and row pitch in the charts
TIME_ROWS = (("model", "Model calls", "s1"), ("tools", "Tools", "s2"),
             ("framework", "Framework (middleware, graph)", "s3"), ("harness", "Harness steps", "s4"),
             ("untraced", "Untraced (no child span)", "gap"))
PARTS = (("system", "System prompt", "s1"), ("tool_schemas", "Tool schemas", "s2"),
         ("conversation", "Conversation", "s3"), ("tool_results", "Tool results", "s4"),
         ("escape_overhead", "Escape overhead", "s5"))


def esc(text) -> str:
    return html.escape(str(text), quote=True)


def _uid(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "-", text)[:40] or "x"


def _wrap(text: str, width: int, lines: int) -> list[str]:
    out, line = [], ""
    for word in str(text or "").split():
        candidate = f"{line} {word}".strip()
        if line and len(candidate) > width:
            out.append(line)
            line = word
        else:
            line = candidate
    if line:
        out.append(line)
    out = [w if len(w) <= width else w[: width - 1] + "…" for w in out]
    if len(out) > lines:
        out = out[:lines]
        out[-1] = out[-1][: width - 1].rstrip() + "…"
    return out


def _defs(uid: str) -> str:
    return (f'<defs><marker id="arrow-{uid}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L8,4 L0,8 z" class="arrow-head"/></marker>'
            f'<pattern id="hatch-{uid}" width="6" height="6" patternUnits="userSpaceOnUse" '
            f'patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="6" class="hatch-line"/></pattern></defs>')


def _svg(uid: str, height: float, label: str, body: list[str], css: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {math.ceil(height)}" class="chart {css}" '
            f'role="img" aria-label="{esc(label)}"><title>{esc(label)}</title>{_defs(uid)}{"".join(body)}</svg>')


# ---- the reconstruction ---------------------------------------------------------------------------------------------

def _box(step: dict) -> dict:
    label = _wrap(step.get("label", ""), 27, 2)
    note = _wrap(step.get("note", ""), 33, 3)
    longest = max([len(t) * STEP_CHAR for t in label] + [len(t) * NOTE_CHAR for t in note] + [0])
    return {"w": max(BOX_MIN, min(BOX_MAX, math.ceil(longest + 2 * PAD))),
            "h": max(42, 2 * PAD + 16 * len(label) + 15 * len(note)), "label": label, "note": note,
            "finding": step.get("finding"), "full": " — ".join(filter(None, [step.get("label"), step.get("note")]))}


def lanes_svg(lanes: list[dict], findings: dict[str, dict]) -> str:
    """Stacked lanes, each a row of step boxes joined by arrows; a loop lane gets a return arrow, and a step that
    names a finding gets a red outline and a badge linking to it."""
    uid, body, y = "lanes", [], 18.0
    x0, right = LANE_LABEL + 28, W - 14
    for index, lane in enumerate(lanes):
        boxes = [_box(s) for s in lane.get("steps") or []]
        rows, row, x = [], [], x0
        for box in boxes:
            if row and x + box["w"] > right:
                rows.append(row)
                row, x = [], x0
            box["x"] = x
            row.append(box)
            x += box["w"] + GAP_X
        if row:
            rows.append(row)
        top = y
        for row in rows:
            height = max(b["h"] for b in row)
            for box in row:
                box["y"] = y + (height - box["h"]) / 2
            y += height + ROW_GAP
        y = max(y - ROW_GAP, top + 44)
        flat = [b for r in rows for b in r]
        loop = bool(lane.get("loop")) and len(flat) > 1
        bottom = y + (34 if loop else 0)
        body.append(f'<rect class="lane-band" x="6" y="{top - 12:.1f}" width="{W - 12}" '
                    f'height="{bottom - top + 24:.1f}" rx="10"/>')
        for k, line in enumerate(_wrap(lane.get("name", ""), int(LANE_LABEL / NAME_CHAR), 3)):
            body.append(f'<text class="lane-name" x="22" y="{top + 12 + 16 * k:.1f}">{esc(line)}</text>')
        for k, line in enumerate(_wrap(lane.get("note", ""), int(LANE_LABEL / 6.2), 3)):
            body.append(f'<text class="lane-note" x="22" y="{top + 62 + 14 * k:.1f}">{esc(line)}</text>')
        for a, b in pairwise(flat):
            if abs(a["y"] + a["h"] / 2 - (b["y"] + b["h"] / 2)) < 1 and b["x"] > a["x"]:
                ya = a["y"] + a["h"] / 2
                body.append(f'<path class="edge" d="M{a["x"] + a["w"]:.1f},{ya:.1f} H{b["x"] - 3:.1f}" '
                            f'marker-end="url(#arrow-{uid})"/>')
            else:
                mid = (a["y"] + a["h"] + b["y"]) / 2
                body.append(f'<path class="edge" d="M{a["x"] + a["w"] / 2:.1f},{a["y"] + a["h"]:.1f} V{mid:.1f} '
                            f'H{b["x"] + b["w"] / 2:.1f} V{b["y"] - 3:.1f}" marker-end="url(#arrow-{uid})"/>')
        if loop:    # back along the bottom and up the gutter left of the boxes, into the first step's side
            first, last, ly, gutter = flat[0], flat[-1], y + 20, x0 - 17
            body.append(f'<path class="edge loop" d="M{last["x"] + last["w"] / 2:.1f},{last["y"] + last["h"]:.1f} '
                        f'V{ly:.1f} H{gutter:.1f} V{first["y"] + first["h"] / 2:.1f} H{first["x"] - 3:.1f}" '
                        f'marker-end="url(#arrow-{uid})"/>')
            body.append(f'<text class="loop-label" x="{(gutter + last["x"] + last["w"] / 2) / 2:.1f}" '
                        f'y="{ly - 5:.1f}" text-anchor="middle">loop until the model answers</text>')
        for box in flat:
            flagged = box["finding"] and box["finding"] in findings
            body.append(f'<g><title>{esc(box["full"])}</title><rect class="box{" flagged" if flagged else ""}" '
                        f'x="{box["x"]:.1f}" y="{box["y"]:.1f}" width="{box["w"]}" height="{box["h"]}" rx="7"/>')
            ty = box["y"] + PAD + 12
            for line in box["label"]:
                body.append(f'<text class="step" x="{box["x"] + PAD:.1f}" y="{ty:.1f}">{esc(line)}</text>')
                ty += 16
            for line in box["note"]:
                body.append(f'<text class="note" x="{box["x"] + PAD:.1f}" y="{ty:.1f}">{esc(line)}</text>')
                ty += 15
            body.append("</g>")
            if flagged:
                fid = box["finding"]
                bx, by = box["x"] + box["w"] - 52, box["y"] - 10
                body.append(f'<a href="#{esc(fid)}"><rect class="badge" x="{bx:.1f}" y="{by:.1f}" width="48" '
                            f'height="19" rx="9.5"/><text class="badge-text" x="{bx + 24:.1f}" y="{by + 13.5:.1f}" '
                            f'text-anchor="middle">⚠ {esc(fid)}</text></a>')
        if index < len(lanes) - 1:
            body.append(f'<path class="edge" d="M{LANE_LABEL / 2:.1f},{bottom + 12:.1f} V{bottom + LANE_GAP - 4:.1f}" '
                        f'marker-end="url(#arrow-{uid})"/>')
        y = bottom + LANE_GAP + 8
    return _svg(uid, y - LANE_GAP + 4, "The harness, reconstructed", body, "lanes")


# ---- charts ---------------------------------------------------------------------------------------------------------

def _nice(top: float, ticks: int = 5) -> float:
    raw = top / ticks if top > 0 else 1
    magnitude = 10 ** math.floor(math.log10(raw))
    return next(m * magnitude for m in (1, 2, 2.5, 5, 10) if raw <= m * magnitude)


def _compact(value: float) -> str:
    for size, suffix in ((1e6, "M"), (1e3, "K")):
        if abs(value) >= size:
            scaled = value / size
            return f"{scaled:.0f}{suffix}" if scaled >= 100 else f"{scaled:.1f}".rstrip("0").rstrip(".") + suffix
    return f"{value:.0f}"


def _axis(left: float, plot: float, top_value: float, y_top: float, y_axis: float, fmt) -> list[str]:
    step = _nice(top_value)
    out, value = [], 0.0
    while value <= top_value * 1.0001:
        x = left + plot * value / top_value
        out.append(f'<line class="grid" x1="{x:.1f}" y1="{y_top:.1f}" x2="{x:.1f}" y2="{y_axis:.1f}"/>')
        out.append(f'<text class="ax" x="{x:.1f}" y="{y_axis + 15:.1f}" text-anchor="middle">{esc(fmt(value))}</text>')
        value += step
    out.append(f'<line class="axis" x1="{left:.1f}" y1="{y_axis:.1f}" x2="{left + plot:.1f}" y2="{y_axis:.1f}"/>')
    return out


def _legend(items: list[tuple[str, str]], uid: str, y: float = 14) -> list[str]:
    out, x = [], 12.0
    for label, css in items:
        fill = f' fill="url(#hatch-{uid})"' if css == "gap" else ""
        out.append(f'<rect class="{css}" x="{x:.1f}" y="{y - 9:.1f}" width="11" height="11" rx="2"/>')
        if css == "gap":
            out.append(f'<rect x="{x:.1f}" y="{y - 9:.1f}" width="11" height="11" rx="2"{fill}/>')
        out.append(f'<text class="lbl" x="{x + 16:.1f}" y="{y:.1f}">{esc(label)}</text>')
        x += 16 + len(label) * 6.6 + 18
    return out


def _bar(css: str, x: float, y: float, w: float, h: float, tip: str, uid: str, rounded: bool = False) -> str:
    w = max(w, 1.5)
    if rounded and w > 5:
        r = 4
        shape = (f'<path class="{css}" d="M{x:.1f},{y:.1f} H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f}'
                 f' V{y + h - r:.1f} Q{x + w:.1f},{y + h:.1f} {x + w - r:.1f},{y + h:.1f} H{x:.1f} Z"/>')
    else:
        shape = f'<rect class="{css}" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h}" rx="2"/>'
    hatch = (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h}" fill="url(#hatch-{uid})"/>'
             if css == "gap" else "")
    return f"<g><title>{esc(tip)}</title>{shape}{hatch}</g>"


def timeline_svg(trace: dict) -> str:
    """One trace on a seconds axis: a row per kind of work, a bar per span (or untraced gap)."""
    uid = "tl-" + _uid(trace["label"])
    total = trace["timing"]["total"] or 1e-9
    tree = trace["tree"]
    parents = {r["parent"] for r in tree}
    layer_of = {r["id"]: r["layer"] for r in tree}
    model = [r for r in tree if r["layer"] == "model"] or [
        r for r in tree if r["layer"] == "llm" and layer_of.get(r["parent"]) != "llm"]
    tools = [r for r in tree if r["layer"] == "tool"] or [r for r in tree if r["layer"] == "tools"]
    calls = trace["llm_calls"]

    def call_tip(row: dict) -> str:
        call = next((c for c in calls if row["start_s"] - 0.001 <= c["start_s"] <= row["end_s"] + 0.001), None)
        if not call:
            return f"{row['name']}: {row['dur_s']:.2f} s"
        cache = f", {call['cache_ratio']:.0%} cached" if call["cache_ratio"] is not None else ""
        return (f"model call at {call['start_s']:.2f} s: {call['dur_s']:.2f} s, {call['prompt_tokens']:,} prompt tokens"
                f"{cache} → {', '.join(call['tool_calls_out']) or 'answer'}")

    rows = {
        "model": [(r["start_s"], r["end_s"], call_tip(r)) for r in model],
        "tools": [(r["start_s"], r["end_s"], f"{r['name']}: {r['dur_s']:.2f} s") for r in tools],
        "framework": [(r["start_s"], r["end_s"], f"{r['name']}: {r['dur_s'] * 1000:.0f} ms")
                      for r in tree if r["layer"] in ("middleware", "graph-node")],
        "harness": [(r["start_s"], r["end_s"], f"{r['name']}: {r['dur_s']:.2f} s")
                    for r in tree if r["layer"] == "harness" and r["id"] not in parents and r["dur_s"] > 0],
        "untraced": [(g["start"], g["end"], f"untraced inside {g['name']}: {g['dur']:.2f} s")
                     for g in trace["timing"]["gaps"]],
    }
    shown = [(key, name, css) for key, name, css in TIME_ROWS if rows[key]]
    left, right, top = 190.0, 64.0, 34.0
    plot = W - left - right
    body = _legend([(name, css) for _, name, css in shown], uid)
    y = top
    for key, name, css in shown:
        body.append(f'<text class="lbl" x="{left - 10:.1f}" y="{y + ROW / 2 + 4:.1f}" text-anchor="end">'
                    f'{esc(name.split(" (")[0])}</text>')
        for start, end, tip in rows[key]:
            x = left + plot * start / total
            body.append(_bar(css, x, y + (ROW - BAR) / 2, plot * (end - start) / total, BAR, tip, uid))
        y += ROW
    body += _axis(left, plot, total, top - 4, y + 4, lambda v: f"{v:g} s")
    body.append(f'<text class="val" x="{left + plot + 8:.1f}" y="{top + 12:.1f}">{total:.1f} s</text>')
    return _svg(uid, y + 28, f"Timeline of {trace['label']}", body, "timeline")


def breakdown_svg(traces: list[dict]) -> str:
    """One stacked bar per trace: the wall time split into model, tools, framework, harness and untraced."""
    uid = "breakdown"
    top_value = max((t["timing"]["total"] for t in traces), default=1) or 1
    left, right, top = 150.0, 64.0, 34.0
    plot = W - left - right
    body = _legend([(name, css) for _, name, css in TIME_ROWS], uid)
    y = top
    for trace in traces:
        timing = trace["timing"]
        body.append(f'<text class="lbl" x="{left - 10:.1f}" y="{y + ROW / 2 + 4:.1f}" text-anchor="end">'
                    f'{esc(trace["label"])}</text>')
        x = left
        present = [(k, n, c) for k, n, c in TIME_ROWS if timing.get(k, 0) > 0]
        for i, (key, name, css) in enumerate(present):
            width = plot * timing[key] / top_value
            share = timing[key] / timing["total"] if timing["total"] else 0
            gap = 2 if i < len(present) - 1 else 0
            body.append(_bar(css, x, y + (ROW - 20) / 2, max(width - gap, 0.5), 20,
                             f"{trace['label']} · {name}: {timing[key]:.2f} s ({share:.0%})", uid,
                             rounded=i == len(present) - 1))
            x += width
        body.append(f'<text class="val" x="{x + 8:.1f}" y="{y + ROW / 2 + 4:.1f}">{timing["total"]:.1f} s</text>')
        y += ROW
    body += _axis(left, plot, top_value, top - 4, y + 4, lambda v: f"{v:g} s")
    return _svg(uid, y + 28, "Where each turn's time goes", body, "breakdown")


def composition_svg(calls: list[tuple[str, dict]]) -> str:
    """One stacked bar per model call: what its prompt is made of, in tokens. Where a call's composition is an estimate
    (not `reliable`: its recorded input doesn't explain its measured prompt), each part says so, marked ~, and so does
    its total where it wasn't scaled to a measured prompt."""
    uid = "composition"
    totals = [sum(call["composition"][k] for k, _, _ in PARTS) for _, call in calls]
    top_value = max(totals, default=1) or 1
    left, right, top = 150.0, 64.0, 34.0
    plot = W - left - right
    body = _legend([(name, css) for _, name, css in PARTS], uid)
    y = top
    for (label, call), total in zip(calls, totals, strict=True):
        estimate = not call["composition"].get("reliable", True)
        body.append(f'<text class="lbl" x="{left - 10:.1f}" y="{y + ROW / 2 + 4:.1f}" text-anchor="end">'
                    f'{esc(label)}</text>')
        x = left
        present = [(k, n, c) for k, n, c in PARTS if call["composition"][k] > 0]
        for i, (key, name, css) in enumerate(present):
            value = call["composition"][key]
            width = plot * value / top_value
            gap = 2 if i < len(present) - 1 else 0
            tip = (f"{label} · {name}: ~{value:,} tokens ({value / total:.0%}), an estimate" if estimate
                   else f"{label} · {name}: {value:,} tokens ({value / total:.0%})")
            body.append(_bar(css, x, y + (ROW - 20) / 2, max(width - gap, 0.5), 20, tip, uid,
                             rounded=i == len(present) - 1))
            x += width
        shown_total = ("~" if call["composition"]["scale"] is None else "") + _compact(total)
        body.append(f'<text class="val" x="{x + 8:.1f}" y="{y + ROW / 2 + 4:.1f}">{shown_total}</text>')
        y += ROW
    body += _axis(left, plot, top_value, top - 4, y + 4, _compact)
    return _svg(uid, y + 28, "What each model call reads", body, "composition")
