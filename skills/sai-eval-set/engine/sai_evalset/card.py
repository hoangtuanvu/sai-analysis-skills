"""card: the dataset card, card.md and card.json.

The card states the gate first, from a fresh check, then the coverage against the plan. The rest follows the sections of
Datasheets for Datasets (Gebru et al., arXiv:1803.09010):
- Motivation, Uses and Maintenance come from the plan's words, masked; a field the plan leaves out reads "not stated in
  the plan";
- Composition, Collection and Labelling are counts the engine computes;
- Distribution is fixed text.

The card is written whatever the gate says, so a set that can't pass yet still says what it holds and what it owes.
"""
from __future__ import annotations

from collections import Counter
from datetime import date
from pathlib import Path

from . import __version__
from .build import BUILT
from .candidates import _jsonl, load_candidates
from .check import check
from .workspace import Workspace, atomic_write, dumps_json

NOT_STATED = "not stated in the plan"
DISTRIBUTION = ("This set holds masked text from the team's own sources. Keep it out of git, and share it only as the "
                "team's policy allows.")


def _counts(counter: Counter) -> str:
    return ", ".join(f"{key} {n}" for key, n in sorted(counter.items())) or "none"


def _said(value, masker) -> str:
    if value in (None, "", [], {}):
        return NOT_STATED
    if isinstance(value, dict):
        return "; ".join(f"{key}: {_said(item, masker)}" for key, item in value.items())
    if isinstance(value, list):
        return ", ".join(masker.mask(str(item)) for item in value)
    return masker.mask(str(value))


def _listed(value, masker) -> list[str]:
    """A list from the plan, one Markdown item a line (a mapping as `key: value; …`)."""
    if not isinstance(value, list) or not value:
        return [_said(value, masker)]
    return [f"- {_said(item, masker)}" for item in value]


def card(ws: Workspace, *, today: date) -> tuple[Path, Path]:
    result = check(ws, today=today)
    plan, _ = ws.plan()
    raw = plan.raw if plan is not None else {}
    masker = ws.masker()
    cases = _jsonl(ws.root / BUILT)
    candidates = list(load_candidates(ws).values())
    passed = result.errors == 0
    gate = "Gate: passed" if passed else \
        f"Gate: not passed ({result.errors} errors, {result.warnings} warnings): run check"
    facets = {facet: Counter(c.get(facet) for c in cases if c.get(facet)) for facet in ("persona", "domain", "job")}
    slices = Counter(name for c in cases for name in c.get("slices") or [])
    kinds = Counter(c.get("kind") for c in cases)
    drafts = {item: Counter((c.get("drafts") or {}).get(item) or "none" for c in cases)
              for item in ("behavior", "evidence", "reference_answer")}
    masks = Counter()
    for record in candidates:
        masks.update(record.get("masks") or {})
    turns = [r for r in candidates if r["kind"] == "turn"]
    questions = [r for r in candidates if r["kind"] == "question"]
    lines = [f"# {ws.data['label']}", "", gate, "", "## Coverage against the plan", "",
             "| target | facet | kind | split | min | target | drafted | eligible | needs |",
             "|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['target']} | {r['facet'] or '-'} | {r['kind']} | {r['split']} | {r['min']} | {r['target_n']} | "
              f"{r['drafted']} | {r['eligible']} | {r['required_n']} |" for r in result.coverage]
    if not result.coverage:
        lines.append("| - | - | - | - | - | - | - | - | - |")
    lines += ["", "## Motivation", "", _said(raw.get("purpose"), masker), "", "## Composition", "",
              f"Cases: {len(cases)} ({_counts(kinds)}); written anew from their source: "
              f"{sum(bool(c.get('rewritten')) for c in cases)}.",
              f"By persona: {_counts(facets['persona'])}. By domain: {_counts(facets['domain'])}. "
              f"By job: {_counts(facets['job'])}.",
              f"Slices: {_counts(slices)}.", "", "## Collection", "", "What each source is for, in the plan's words:",
              *_listed(raw.get("sources"), masker), "", "| source | kind | sha256 | added | read |",
              "|---|---|---|---|---|"]
    for source in ws.data["sources"]:
        read = source.get("traces", source.get("rows", "-"))
        lines.append(f"| {source['id']} | {source['kind']} | {source['sha256'][:12]} | {source['added']} | {read} |")
    lines += ["",
              f"Candidates: {len(turns)} turns ({sum('clean' in r['flags'] for r in turns)} clean), "
              f"{len(questions)} questions ({sum(r.get('dup_of') is None for r in questions)} once each after folding).",
              f"Masked across the candidates: {_counts(masks)}.", "", "## Labelling", "",
              "No expert labels yet: every value is a draft. "
              f"Behaviour: {_counts(drafts['behavior'])}. Evidence: {_counts(drafts['evidence'])}. "
              f"Reference answers: {_counts(drafts['reference_answer'])}.", "", "## Uses", "",
              _said(raw.get("uses"), masker), "", "## Distribution", "", DISTRIBUTION, "", "## Maintenance", "",
              f"Owners: {_said(raw.get('owners'), masker)}.", f"Refresh: {_said(raw.get('refresh'), masker)}.", "",
              f"sai-evalset {__version__} · pack {ws.data['pack']['id']} {ws.data['pack']['version']} · "
              f"seed {ws.data['seed']} · made {today.isoformat()}", ""]
    markdown, data = ws.root / "card.md", ws.root / "card.json"
    atomic_write(markdown, "\n".join(lines).encode("utf-8"))
    atomic_write(data, dumps_json({
        "label": ws.data["label"], "gate": {"passed": passed, "errors": result.errors, "warnings": result.warnings},
        "coverage": result.coverage, "owed": result.owed,
        "composition": {"cases": len(cases), "kinds": dict(kinds), "facets": {k: dict(v) for k, v in facets.items()},
                        "slices": dict(slices), "rewritten": sum(bool(c.get("rewritten")) for c in cases)},
        "sources": [{key: s.get(key) for key in ("id", "kind", "sha256", "added", "traces", "rows")}
                    for s in ws.data["sources"]],
        "labelling": {"labelled": 0, "drafts": {k: dict(v) for k, v in drafts.items()}},
        "masks": dict(masks), "made": today.isoformat(), "engine": __version__,
        "pack": ws.data["pack"], "seed": ws.data["seed"]}))
    return markdown, data
