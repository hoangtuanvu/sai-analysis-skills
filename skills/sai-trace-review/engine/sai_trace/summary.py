"""A checked review's summary files, beside its report: summary.md (the review in short, as a doc), summary.json (its
headline and rows, as data) and suggestions.json (the follow-up for the user to take up or drop). Every number is
filled from the digest, as in the report, and every label the analysis hides is hidden. The best-practice counts and
each rule's one status (practices_summary) are the report's scorecard's too, and so are the NVIDIA stacks the
recommendations name (stack_fits)."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from datetime import date

import yaml

from .check import NO_STACK, fill, kept_stacks
from .practices import STATUSES, merged_status
from .revisions import KIND_WORDS

Hide = Callable[[str], str]


def _date_of(digest: dict) -> str:
    """The review's day: the day its digest was made, as the report's header gives it."""
    return str(digest.get("generated") or "")[:10]


def _cell(text: str) -> str:
    return str(text).replace("\n", " ").replace("|", "\\|")


def _due(value) -> str:
    return value.isoformat() if isinstance(value, date) else str(value)


def render_suggestions(digest: dict, analysis: dict, review_id: str, hide: Hide = lambda s: s) -> dict:
    """suggestions.json: each suggestion with its text filled, and a workload note's workload as `workloadId`."""
    items = []
    for item in analysis.get("suggestions") or []:
        out = {"id": item["id"], "kind": item["kind"], "text": hide(fill(str(item["text"]), digest)),
               "reason": hide(fill(str(item["reason"]), digest)), "addresses": list(item["addresses"])}
        if item.get("owner"):
            out["owner"] = item["owner"]
        if item.get("due"):
            out["due"] = _due(item["due"])
        if item["kind"] == "workload-note":
            out["workloadId"] = item["workload"]
        items.append(out)
    return {"schema": 1, "runId": review_id, "items": items}


def documentation_links(analysis: dict, stacks: dict | None = None) -> list[dict]:
    """The documentation links the report shows for the recommendations, each once (by address, under its first title):
    the pointers the run wrote, then the documentation page of each stack the recommendations name (`stacks`, from
    stack_fits, in the order they are first named). A stack's page is here because its `how` is the run's own claim of
    how an NVIDIA product carries the fix, which no check can judge: the user opens the page to see it says what the
    report says. `check` keeps every link to NVIDIA's documentation sites, but nothing opens them: summary.json lists
    them for the user to open before sharing. The rulebook's sources the report links aren't here: the run writes
    nothing about them."""
    links: dict[str, str] = {}
    for rec in analysis.get("recommendations") or []:
        for pointer in (rec.get("nvidia") or []) if isinstance(rec, dict) else []:
            if isinstance(pointer, dict) and isinstance(pointer.get("url"), str):
                links.setdefault(pointer["url"], str(pointer.get("title") or pointer["url"]))
    for row in (stacks or {}).get("fits") or []:
        entry = row["entry"]
        links.setdefault(entry["doc"], str(entry.get("doc_title") or entry["doc"]))
    return [{"title": title, "url": url} for url, title in links.items()][:100]


def _status(value) -> str | None:
    """A status the rulebook knows, else None: `check` refuses any other before a review is rendered."""
    return value if value in STATUSES else None


def practices_summary(digest: dict, analysis: dict) -> dict | None:
    """The review's best-practice counts, {version, checked, gaps, met, notSeen, rules}: `rules` gives every rule of the
    digest's rulebook its one status (merged_status, from the engine's measure and the run's judgment in the analysis's
    practices block), and `checked` is the gaps and the met. None for a digest without results (made before the
    checks)."""
    kept = digest.get("practices")
    results = kept.get("results") if isinstance(kept, dict) else None
    rules = kept.get("rules") if isinstance(kept, dict) else None
    if not results or not isinstance(rules, list):
        return None
    block = analysis.get("practices")
    measured = {r.get("id"): _status(r.get("status")) for r in results if isinstance(r, dict)}
    judged = {e.get("id"): _status(e.get("status")) for e in block if isinstance(e, dict)} \
        if isinstance(block, list) else {}
    statuses = {rule["id"]: merged_status(rule.get("kind"), measured.get(rule["id"]), judged.get(rule["id"]))
                for rule in rules if isinstance(rule, dict) and isinstance(rule.get("id"), str)}
    found = Counter(statuses.values())
    return {"version": kept["version"], "checked": found["gap"] + found["met"], "gaps": found["gap"],
            "met": found["met"], "notSeen": found["not-seen"], "rules": statuses}


def stack_fits(digest: dict, analysis: dict) -> dict | None:
    """The NVIDIA stack each recommendation names, as `check` held it to the catalog the digest keeps: {reviewed,
    by_rec, fits, none}. `by_rec` gives each recommendation's stacks in the order it names them, each the snapshot's
    entry with the recommendation's `how`. `fits` has one row per stack named, in the order the recommendations first
    name it: the entry and the ids of the recommendations that carry it. `none` lists the recommendations that say no
    stack fits, with their `stack_why`: never a row of `fits`. None for a digest made before the catalog, which holds
    nothing to name a stack by, so a stack the analysis writes all the same shows nowhere."""
    kept = kept_stacks(digest)
    if kept is None:
        return None
    entries, _ = kept
    by_rec: dict[str, list[dict]] = {}
    fits: dict[str, dict] = {}
    none: list[dict] = []
    for rec in analysis.get("recommendations") or []:
        if not isinstance(rec, dict):
            continue
        stack = rec.get("stack")
        if stack == NO_STACK:
            none.append({"id": rec["id"], "why": rec.get("stack_why")})
        for item in stack if isinstance(stack, list) else []:
            entry = entries.get(item.get("id")) if isinstance(item, dict) else None
            if entry is None:
                continue                        # check refuses it before a review is rendered
            by_rec.setdefault(rec["id"], []).append({**entry, "how": item.get("how")})
            fits.setdefault(entry["id"], {"entry": entry, "recommendations": []})["recommendations"].append(rec["id"])
    return {"reviewed": digest["stacks"].get("reviewed"), "by_rec": by_rec, "fits": list(fits.values()), "none": none}


def counts_text(gaps: int, met: int, not_seen: int) -> str:
    """The counts as the report and summary.md say them: 1 gap, 2 gaps (met and not seen stay as they are)."""
    return f"{gaps} {'gap' if gaps == 1 else 'gaps'}, {met} met, {not_seen} not seen in the traces"


def render_summary(digest: dict, analysis: dict, batch_label: str, review_id: str,
                   hide: Hide = lambda s: s, *, report_link: str | None = None,
                   analysis_sha256: str | None = None) -> tuple[str, dict]:
    """summary.md, the review as a doc, and summary.json, the same as data. `batch_label` is the review's label,
    `review_id` its name, `report_link` a link to the report where there is one (else summary.md names report.html,
    beside it), and `analysis_sha256` the analysis.yaml it was rendered from."""
    def filled(text) -> str:
        return hide(fill(str(text), digest))

    count = len(digest["traces"])
    traces = f"{count} trace{'' if count == 1 else 's'}"
    title = filled(analysis["title"])
    headline = [filled(s) for s in analysis.get("summary") or []]
    findings = [f for f in analysis.get("findings") or [] if isinstance(f, dict)]
    recommendations = [r for r in analysis.get("recommendations") or [] if isinstance(r, dict)]
    suggestions = render_suggestions(digest, analysis, review_id, hide)["items"]
    unknowns = [filled(u) for u in (analysis.get("harness") or {}).get("unknowns") or []]
    front = {"title": f"Trace review: {title}", "kind": "trace-review", "date": _date_of(digest), "runId": review_id}
    scored = practices_summary(digest, analysis)
    stacks = stack_fits(digest, analysis)
    lines = [f"A review of {traces} ({batch_label}).", "", "## Summary", ""]
    lines += [f"- {line}" for line in headline]
    if scored:
        counts = counts_text(scored["gaps"], scored["met"], scored["notSeen"])
        lines += ["", f"Best practice (as of {scored['version']}): {counts}."]
    lines += ["", "## Findings", "", "| # | Severity | Dimension | Finding |", "|---|---|---|---|"]
    lines += [f"| {f['id']} | {f.get('severity')} | {f.get('dimension')} | {_cell(filled(f['title']))} |" for f in findings]
    lines += ["", "## Recommendations", "", "| # | When | Effort | Recommendation | Addresses |", "|---|---|---|---|---|"]
    lines += [f"| {r['id']} | {r.get('priority')} | {r.get('effort')} | {_cell(filled(r['title']))} | "
              f"{', '.join(r.get('addresses') or [])} |" for r in recommendations]
    if stacks is not None:
        names = [hide(row["entry"]["name"]) for row in stacks["fits"]]
        lines += ["", f"NVIDIA stacks recommended: {', '.join(names) or 'none fit'}"]
    revisions = [r for r in analysis.get("revisions") or [] if isinstance(r, dict)]
    if revisions:
        lines += ["", "## Suggested revisions", ""]
        lines += [f"- **{r.get('id')}** ({KIND_WORDS.get(r.get('kind'), r.get('kind'))}, fixes {r.get('finding')}): "
                  + " ".join(filled(r.get("why") or "").split()) for r in revisions]
        lines += ["", "The report shows each one beside the text it would replace."]
    lines += ["", "## Suggestions", ""]
    for s in suggestions:
        extra = "; ".join(x for x in (s.get("owner") and f"owner {s['owner']}", s.get("due") and f"due {s['due']}") if x)
        lines.append(f"- **{s['id']}** ({s['kind']}): {s['text']} {s['reason']}" + (f" ({extra})" if extra else ""))
    if not suggestions:
        lines.append("None.")
    lines += ["", "## What the traces can't show", ""] + ([f"- {u}" for u in unknowns] or ["Nothing listed."])
    lines += ["", f"The full report: [Open the report]({report_link})." if report_link
              else "The full report is report.html, beside this summary."]
    markdown = "---\n" + yaml.safe_dump(front, sort_keys=False, allow_unicode=True) + "---\n\n" + "\n".join(lines) + "\n"
    summary = {"schema": 1, "runId": review_id, "title": title, "audience": analysis.get("audience"),
               "level": analysis.get("level"), "headline": headline,
               "findings": [{"id": f["id"], "severity": f.get("severity"), "title": filled(f["title"])} for f in findings],
               "recommendations": [{"id": r["id"], "priority": r.get("priority"), "effort": r.get("effort"),
                                    "title": filled(r["title"])} for r in recommendations],
               "links": [{**link, "title": hide(link["title"])} for link in documentation_links(analysis, stacks)]}
    if stacks is not None:
        summary["stacks"] = [{"id": row["entry"]["id"], "name": hide(row["entry"]["name"]),
                              "recommendations": row["recommendations"]} for row in stacks["fits"]]
    if scored:
        summary["practices"] = scored
    if analysis_sha256 is not None:
        summary["analysisSha256"] = analysis_sha256
    return markdown, summary
