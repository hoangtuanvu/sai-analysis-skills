"""The anatomy's pictures as inline SVG: how work moves between the model and the places it reads from or acts on
(a hub-and-spoke map per agent configuration), every turn at a glance (one chip per tool call), and one turn step by
step (a sequence diagram). Same conventions as svgs.py: classes the report styles, every text escaped, every mark with
a <title>."""
from __future__ import annotations

from .anatomy import CATEGORY
from .svgs import W, _compact, _legend, _svg, _wrap, esc

BOX_TOOLS = 4                 # tools listed in a map box
STRIP_ROWS = 12               # turns in the strips, longest first
SEQUENCE_ROWS = 45            # rows in one sequence diagram after collapsing repeats: one printed page
LEGEND = (("MCP servers", "s1"), ("Sandbox: files and shell", "s2"), ("Skills", "s3"), ("Client", "s4"),
          ("Other tools", "s5"))
NAMES = {"files": "Files", "shell": "Shell", "skills": "Skills", "client": "Client", "planning": "Planning",
         "memory": "Memory", "subagents": "Subagents", "platform": "Platform", "other": "Other tools"}
ROLES = {"files": "the sandbox's file system", "shell": "the sandbox's shell", "skills": "the skill store",
         "client": "the user's screen", "planning": "the agent's to-do list", "memory": "long-term memory",
         "subagents": "delegated agents", "platform": "the platform's services", "other": "tools no rule placed"}
LEFT = ("mcp", "skills", "memory")                       # places that feed the model
RIGHT = ("files", "shell", "client", "planning", "subagents", "platform", "other")
LANES = ("mcp", "skills", "files", "shell", "client", "planning", "memory", "subagents", "platform", "other")
INTO = {"read", "list", "search", "run", "other"}        # actions whose results come back into the model
OUT = {"write", "edit", "send", "plan", "run", "other"}  # actions that send something out of it
MAX_LANES = 7


def source_of(place: str) -> str:
    return place.split(":", 1)[0]


def place_name(place: str) -> str:
    source, _, rest = place.partition(":")
    return rest if rest else NAMES.get(source, source)


def short_tool(call_or_name, server: str | None = None) -> str:
    name = call_or_name if isinstance(call_or_name, str) else call_or_name["tool"]
    server = server if isinstance(call_or_name, str) else call_or_name.get("server")
    prefix = f"mcp__{server}__"
    return name[len(prefix):] if server and name.startswith(prefix) else name


def _plural(count: int, one: str) -> str:
    return f"{count:,} {one if count == 1 else one + 's'}"


# ---- how work moves -------------------------------------------------------------------------------------------------

def _box_lines(place: str, data: dict | None, label: str | None, notes: list[str]) -> list[str]:
    lines = [place_name(place), *_wrap(label or ROLES.get(source_of(place), ""), 40, 2)]
    if data:
        server = place.partition(":")[2] if source_of(place) == "mcp" else None
        tools = list(data["tools"].items())
        lines += [f"{short_tool(name, server)} ×{n}" for name, n in tools[:BOX_TOOLS]]
        if len(tools) > BOX_TOOLS:
            lines.append(f"+ {len(tools) - BOX_TOOLS} more tools")
    else:
        lines.append("never called")
    return lines + notes


def _notes(place: str, agent: dict) -> list[str]:
    source, _, rest = place.partition(":")
    notes = []
    if source == "mcp":
        moved = (agent.get("servers") or {}).get(rest, {}).get("evicted", 0)
        if moved:
            notes.append(f"{_plural(moved, 'result')} moved to a file")
    if source == "files":
        stats = (agent.get("files") or {}).get(rest) or {}
        if stats.get("evicted"):
            notes.append(f"{_plural(stats['evicted'], 'result')} moved here, {stats.get('read_back', 0)} read back")
        if stats.get("run"):
            notes.append(f"named by {_plural(stats['run'], 'shell command')}")
    return notes


def _box(x: float, y: float, w: float, place: str, lines: list[str], css: str, badge: str | None,
         idle: bool) -> tuple[list[str], float]:
    h = 16 + 15 * len(lines)
    cls = "box" + (" flagged" if badge else "") + (" idle" if idle else "")
    out = [(f'<g class="place" data-place="{esc(place)}"><title>{esc(" — ".join(lines))}</title>'
            f'<rect class="{cls}" x="{x:.1f}" y="{y:.1f}" width="{w}" height="{h}" rx="8"/>'
            f'<rect class="{css}" x="{x + 5:.1f}" y="{y + 7:.1f}" width="4" height="{h - 14}" rx="2"/>')]
    ty = y + 19
    for i, line in enumerate(lines):
        out.append(f'<text class="{"step" if i == 0 else "note"}" x="{x + 16:.1f}" y="{ty:.1f}">{esc(line)}</text>')
        ty += 15
    out.append("</g>")
    if badge:
        bx, by = x + w - 52, y - 10
        out.append(f'<a href="#{esc(badge)}"><rect class="badge" x="{bx:.1f}" y="{by:.1f}" width="48" height="19" '
                   f'rx="9.5"/><text class="badge-text" x="{bx + 24:.1f}" y="{by + 13.5:.1f}" '
                   f'text-anchor="middle">⚠ {esc(badge)}</text></a>')
    return out, h


def _connector(place: str, data: dict, y: float, x1: float, x2: float, on_left: bool, uid: str) -> list[str]:
    actions = set(data["actions"])
    into, out = bool(actions & INTO), bool(actions & OUT)
    model_end, place_end = ("marker-end", "marker-start") if on_left else ("marker-start", "marker-end")
    markers = (f' {model_end}="url(#arrow-{uid})"' if into else "") + (f' {place_end}="url(#arrow-{uid})"' if out else "")
    tip = (f"{place_name(place)}: {_plural(data['calls'], 'call')}, {data['in_chars']:,} characters in, "
           f"{data['out_chars']:,} out")
    mid = (x1 + x2) / 2
    errors = f" · {_plural(data['errors'], 'error')}" if data["errors"] else ""
    flows = [f"{_compact(data['in_chars'])} in" if into and data["in_chars"] else "",
             f"{_compact(data['out_chars'])} out" if out and data["out_chars"] else ""]
    lines = [(f'<g><title>{esc(tip)}</title><path class="edge" data-edge="{esc(place)}" '
              f'd="M{x1 + 3:.1f},{y:.1f} H{x2 - 3:.1f}"{markers}/></g>'),
             (f'<text class="lbl" x="{mid:.1f}" y="{y - 5:.1f}" text-anchor="middle">'
              f'{esc(_plural(data["calls"], "call") + errors)}</text>')]
    if any(flows):
        lines.append(f'<text class="ax" x="{mid:.1f}" y="{y + 13:.1f}" text-anchor="middle">'
                     f'{esc(" · ".join(f for f in flows if f))}</text>')
    return lines


def flow_svg(agent: dict, model: str, labels: dict[str, str], badges: dict[str, str], uid: str) -> str:
    """One configuration as a hub and spoke: the model in the middle, the places that feed it on the left, the places
    it acts on on the right, a connector per place with its calls and characters."""
    places: dict[str, dict | None] = dict(agent.get("places") or {})
    for server, data in (agent.get("servers") or {}).items():
        if not data.get("calls"):
            places.setdefault(f"mcp:{server}", None)       # offered, never called
    order = {source: i for i, source in enumerate(LEFT + RIGHT)}

    def rank(place: str) -> tuple:
        data = places[place]
        return order.get(source_of(place), len(order)), -(data["calls"] if data else -1), place

    left = sorted((p for p in places if source_of(p) in LEFT), key=rank)
    right = sorted((p for p in places if source_of(p) not in LEFT), key=rank)
    box_w, centre_w, gap, top = 262, 176, 14, 16
    left_x, centre_x, right_x = 16, (W - centre_w) / 2, W - 16 - box_w
    body: list[str] = []
    mids: dict[str, float] = {}
    bottom = top
    for column, x in ((left, left_x), (right, right_x)):
        y = top
        for place in column:
            lines = _box_lines(place, places[place], labels.get(place), _notes(place, agent))
            idle = places[place] is None
            drawn, h = _box(x, y, box_w, place, lines, CATEGORY.get(source_of(place), "s5"),
                            None if idle else badges.get(place), idle)
            body += drawn
            mids[place] = y + h / 2
            y += h + gap
        bottom = max(bottom, y - gap)
    height = max(bottom - top, 120)
    steps = sum(t["steps"] for t in agent.get("turns") or [] if isinstance(t.get("steps"), int))
    turns = len(agent.get("turns") or [])
    model_lines = ["Model", *_wrap((model or "the model").replace("/", "/ "), 22, 3),
                   f"{_plural(steps, 'step')} in {_plural(turns, 'turn')}", "reads every result"]
    model_lines = [line.replace("/ ", "/") for line in model_lines]
    texts = "".join(f'<text class="{"step" if i == 0 else "note"}" x="{centre_x + centre_w / 2:.1f}" '
                    f'y="{top + height / 2 - 8 * len(model_lines) + 15 * i + 10:.1f}" text-anchor="middle">'
                    f'{esc(line)}</text>' for i, line in enumerate(model_lines))
    body.insert(0, f'<g class="model"><title>{esc(" — ".join(model_lines))}</title>'
                   f'<rect class="box hub" x="{centre_x:.1f}" y="{top:.1f}" width="{centre_w}" height="{height:.1f}" '
                   f'rx="12"/>{texts}</g>')
    for place, y in mids.items():
        if places[place] is None:
            continue
        on_left = source_of(place) in LEFT
        x1, x2 = (left_x + box_w, centre_x) if on_left else (centre_x + centre_w, right_x)
        body += _connector(place, places[place], y, x1, x2, on_left, uid)
    return _svg(uid, top + height + 16, "How work moves", body, "flow")


# ---- every turn at a glance -----------------------------------------------------------------------------------------

def _tip(call: dict) -> str:
    marks = [m for m, on in (("error", call["error"]), ("escaped", call["escaped"]), ("moved to a file", call["evicted"]),
                             ("cut", call["truncated"])) if on]
    timed = f", {call['dur_s']:.2f} s" if call.get("dur_s") is not None else ""
    return (f"{short_tool(call)} → {place_name(call['place'])}: {call['result_chars']:,} characters back{timed}"
            + (f" ({', '.join(marks)})" if marks else ""))


def strips_svg(rows: list[dict]) -> str:
    """One row per turn: a chip per tool call in its category's colour, steps apart, an ink chip for an answer."""
    uid, label_w, chip_w, chip_h, gap, step_gap = "strips", 210.0, 10.0, 14.0, 2.0, 6.0
    body = _legend(list(LEGEND), uid)
    legend_x = 12 + sum(16 + len(label) * 6.6 + 18 for label, _ in LEGEND)
    body.append(f'<rect class="legend-answer" x="{legend_x:.1f}" y="5" width="11" height="11" rx="2"/>'
                f'<text class="lbl" x="{legend_x + 16:.1f}" y="14">answer</text>')
    y = 34.0
    for row in rows:
        body.append(f'<text class="lbl" x="{label_w - 10:.1f}" y="{y + 11:.1f}" text-anchor="end">'
                    f'{esc(row["label"])}</text>')
        x = label_w
        for step in row["steps"]:
            chips = step or [None]
            if x > label_w and x + len(chips) * (chip_w + gap) > W - 8:
                x, y = label_w, y + chip_h + 6
            for call in chips:
                if call is None:
                    body.append(f'<g><title>an answer</title><rect class="chip answer" x="{x:.1f}" y="{y:.1f}" '
                                f'width="{chip_w}" height="{chip_h}" rx="2"/></g>')
                else:
                    css = CATEGORY.get(call["source"], "s5") + (" err" if call["error"] else "")
                    mark = (f'<text class="chip-x" x="{x + chip_w / 2:.1f}" y="{y + 11:.1f}" '
                            f'text-anchor="middle">✗</text>') if call["error"] else ""
                    body.append(f'<g><title>{esc(_tip(call))}</title><rect class="chip {css}" x="{x:.1f}" '
                                f'y="{y:.1f}" width="{chip_w}" height="{chip_h}" rx="2"/>{mark}</g>')
                x += chip_w + gap
            x += step_gap
        y += chip_h + 10
    return _svg(uid, y + 4, "Every turn at a glance", body, "strips")


# ---- one turn, step by step -----------------------------------------------------------------------------------------

def _lane(call: dict) -> str:
    if call["source"] == "mcp":
        return f"mcp:{call['server']}"
    return call["source"] if call["source"] in LANES else "other"


def _label(call: dict) -> str:
    detail = ""
    if call["source"] == "shell":
        detail = (call.get("scripts") or call.get("programs") or [""])[0]
    elif call.get("folder"):
        detail = call["folder"]
    return f"{short_tool(call)} {detail}".strip()


def _rows(turn: dict) -> list[dict]:
    """The turn's calls in order, consecutive identical one-call steps collapsed (×n), and its answers."""
    rows: list[dict] = []
    for step in turn["steps"]:
        if not step["calls"]:
            rows.append({"answer": True, "step": step["n"], "chars": step["text_chars"]})
            continue
        for i, call in enumerate(step["calls"]):
            key = (call["tool"], _lane(call), call.get("folder"), call["error"], tuple(call.get("scripts") or []))
            last = rows[-1] if rows else None
            if len(step["calls"]) == 1 and last and not last["answer"] and last["key"] == key and last["single"]:
                last["count"] += 1
                last["chars"] += call["result_chars"]
                last["steps"].append(step["n"])
                continue
            rows.append({"answer": False, "key": key, "call": call, "count": 1, "chars": call["result_chars"],
                         "steps": [step["n"]], "first": i == 0, "parallel": len(step["calls"]) > 1,
                         "single": len(step["calls"]) == 1})
    return rows


def _lanes(rows: list[dict]) -> list[str]:
    used: list[str] = []
    for row in rows:
        if not row["answer"] and _lane(row["call"]) not in used:
            used.append(_lane(row["call"]))
    order = {source: i for i, source in enumerate(LANES)}
    first_use = {lane: i for i, lane in enumerate(used)}
    used.sort(key=lambda lane: (order.get(source_of(lane), len(order)), first_use[lane]))
    return used if len(used) <= MAX_LANES else [*used[:MAX_LANES - 1], "other"]


def sequence_svg(turn: dict, title: str, uid: str) -> str:
    """Lifelines for the model and each place the turn used; a solid arrow per call, a dashed return with what came
    back; repeats collapsed; at most SEQUENCE_ROWS rows."""
    rows = _rows(turn)
    used = _lanes(rows)
    model_x, row_h, top = 170.0, 26.0, 52.0
    first, last_x = model_x + 150, W - 60
    xs = {lane: (first + (last_x - first) * i / (len(used) - 1) if len(used) > 1 else (first + last_x) / 2)
          for i, lane in enumerate(used)}
    shown, hidden = rows[:SEQUENCE_ROWS], max(len(rows) - SEQUENCE_ROWS, 0)
    bottom = top + row_h * (len(shown) + (1 if hidden else 0)) + 6
    body: list[str] = []
    spacing = (last_x - first) / (len(used) - 1) if len(used) > 1 else 124
    head = min(124.0, spacing - 10, 2 * (first - model_x) - 10)
    for name, x, css in (("Model", model_x, "box hub"), *[(place_name(lane), xs[lane], "box") for lane in used]):
        body.append(f'<rect class="{css}" x="{x - head / 2:.1f}" y="8" width="{head:.1f}" height="24" rx="6"/>'
                    f'<text class="step" x="{x:.1f}" y="24" text-anchor="middle">{esc(name[:18])}</text>'
                    f'<line class="lifeline" x1="{x:.1f}" y1="32" x2="{x:.1f}" y2="{bottom:.1f}"/>')
    y = top
    for row in shown:
        if row["answer"]:
            body.append(f'<g class="answer"><title>the answer, {row["chars"]:,} characters</title>'
                        f'<path class="edge" d="M{model_x - 3:.1f},{y:.1f} H60" marker-end="url(#arrow-{uid})"/>'
                        f'<text class="lbl" x="66" y="{y - 5:.1f}">answer · {row["chars"]:,} characters</text></g>')
            y += row_h
            continue
        call = row["call"]
        x = xs.get(_lane(call), xs.get("other", last_x))
        label = _label(call) + (f" ×{row['count']}" if row["count"] > 1 else "")
        marks = [m for m, on in (("✗ error", call["error"]), ("escaped", call["escaped"]),
                                 ("→ file", call["evicted"]), ("cut", call["truncated"])) if on]
        timed = f" · {call['dur_s']:.2f} s" if call.get("dur_s") is not None and row["count"] == 1 else ""
        back = f"{_compact(row['chars'])} back" + (f" · {' · '.join(marks)}" if marks else "") + timed
        steps = row["steps"]
        number = f"{steps[0]}–{steps[-1]}" if len(steps) > 1 else str(steps[0])
        body.append(f'<g class="call"><title>{esc(_tip(call))}</title>'
                    + (f'<text class="ax" x="14" y="{y + 4:.1f}">{esc(number)}</text>' if row["first"] else "")
                    + (f'<line class="bracket" x1="34" y1="{y - 6:.1f}" x2="34" y2="{y + 16:.1f}"/>'
                       if row["parallel"] else "")
                    + f'<path class="edge" d="M{model_x + 3:.1f},{y:.1f} H{x - 3:.1f}" marker-end="url(#arrow-{uid})"/>'
                    f'<text class="lbl" x="{model_x + 8:.1f}" y="{y - 5:.1f}">{esc(f"{label} → {back}")}</text>'
                    f'<path class="edge ret{" err" if call["error"] else ""}" d="M{x - 3:.1f},{y + 8:.1f} '
                    f'H{model_x + 3:.1f}" marker-end="url(#arrow-{uid})"/></g>')
        y += row_h
    if hidden:
        body.append(f'<text class="lbl" x="{model_x + 8:.1f}" y="{y:.1f}">… {hidden} more calls</text>')
    return _svg(uid, bottom + 8, title, body, "sequence")
