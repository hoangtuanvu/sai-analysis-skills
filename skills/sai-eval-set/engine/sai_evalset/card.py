"""card: the dataset card, card.md and card.json.

The card states the gate first, from a fresh check, then the coverage against the plan. The rest follows the sections of
Datasheets for Datasets (Gebru et al., arXiv:1803.09010):
- Motivation, Uses and Maintenance come from the plan's words, masked; a field the plan leaves out reads "not stated in
  the plan";
- Composition, Collection and Labelling are counts the engine computes: cases by kind and split, all and eligible;
  negatives, variants, derived cases, cases that carry documents, attrition by slice and clusters; each source's dates,
  masks, clean share and duplicates; label origins, agreement and each labeller's accept, edit and write rates;
- Results you can read off it: each reported slice's eligible n, the half-width of its Wilson interval at the plan's
  expected pass rate, and its paired n;
- Distribution is fixed text.

card.json carries every number card.md shows. The card is written whatever the gate says, so a set that can't pass yet
still says what it holds and what it owes.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path

from . import __version__
from .build import BUILT
from .candidates import _jsonl, load_candidates
from .check import check
from .labels import CONFIRMATIONS, RETIRING, effective, read_events
from .model import SPLITS, Plan
from .packs import RefError, as_date
from .split import retired
from .stats import wilson_halfwidth
from .status import in_force, load_status
from .workspace import Workspace, atomic_write, dumps_json

NOT_STATED = "not stated in the plan"
DISTRIBUTION = ("This set holds masked text from the team's own sources. Keep it out of git, and share it only as the "
                "team's policy allows.")
ORIGIN_ITEMS = ("behavior", "evidence", "reference_answer", *CONFIRMATIONS)
ACTIONS = ("accept", "edit", "write")


def _counts(counter: Mapping) -> str:
    return ", ".join(f"{key} {n}" for key, n in sorted(counter.items())) or "none"


def _share(n: int, total: int) -> str:
    return f"{n / total:.0%}" if total else "-"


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


def _composition(ws: Workspace, plan: Plan | None, cases: list[dict], events: list[dict]
                 ) -> tuple[list[str], dict]:
    """Cases by kind and split, then by facet, all and eligible; negatives, variants, derived cases, documents;
    attrition by slice; clusters."""
    kinds = Counter(c.get("kind") for c in cases)
    by_split = Counter((c.get("kind"), c.get("split") or "none") for c in cases)
    eligible_by = Counter((c.get("kind"), c.get("split") or "none") for c in cases if c.get("eligible"))
    order = {name: n for n, name in enumerate((*SPLITS, "none"))}
    table = [{"kind": kind, "split": split, "cases": n, "eligible": eligible_by[(kind, split)]}
             for (kind, split), n in sorted(by_split.items(), key=lambda item: (item[0][0], order[item[0][1]]))]
    facets = {facet: {value: {"all": sum(1 for c in cases if c.get(facet) == value),
                              "eligible": sum(1 for c in cases if c.get(facet) == value and c.get("eligible"))}
                      for value in sorted({c[facet] for c in cases if c.get(facet)})}
              for facet in ("persona", "domain", "job")}
    slices = Counter(name for c in cases for name in c.get("slices") or [])
    negatives = Counter(c["negative"] for c in cases if c.get("negative"))
    variants = {"generated": sum(1 for c in cases if c.get("generated")),
                "authored": sum(1 for c in cases if c.get("origin") == "variant" and not c.get("generated"))}
    derived = sum(1 for c in cases if c.get("origin") == "derived")
    documents = sum(1 for c in cases if c.get("documents") or any(
        turn["user"].get("documents") for turn in (c.get("input") or {}).get("turns") or []))
    attrition: dict[str, Counter] = {}
    jaccard_min = plan.jaccard_min if plan is not None else 0.8
    for case in cases:
        if not retired(case):
            continue
        label = effective(events, case, jaccard_min=jaccard_min, pack=ws.pack).get("case")
        action = label.value if label is not None and label.value in RETIRING else "retire"
        for name in ["all", *(case.get("slices") or [])]:
            attrition.setdefault(name, Counter())[action] += 1
    clusters = Counter(c.get("cluster_id") or c["case_id"] for c in cases)
    rewritten = sum(bool(c.get("rewritten")) for c in cases)
    lines = [f"Cases: {len(cases)} ({_counts(kinds)}); written anew from their source: {rewritten}.", "",
             "| kind | split | cases | eligible |", "|---|---|---|---|"]
    lines += [f"| {row['kind']} | {row['split']} | {row['cases']} | {row['eligible']} |" for row in table]
    if not table:
        lines.append("| - | - | - | - |")
    lines += [""] + [f"- By {facet}: " + (", ".join(f"{value} {n['all']} ({n['eligible']} eligible)"
                                                    for value, n in values.items()) or "none") + "."
                     for facet, values in facets.items()]
    lines += [f"- Slices: {_counts(slices)}.", f"- Negatives: {_counts(negatives)}.",
              f"- Variants: {variants['generated']} the engine made, {variants['authored']} written.",
              f"- Derived cases: {derived}.", f"- Cases that carry documents: {documents}.",
              "- Attrition (cases the experts rejected, were unsure of or retired), by slice: " +
              ("; ".join(f"{name}: {_counts(counter)}" for name, counter in sorted(
                  attrition.items(), key=lambda item: (item[0] != "all", item[0]))) or "none") + ".",
              f"- Clusters: {len(clusters)}; the largest holds {max(clusters.values(), default=0)} cases."]
    return lines, {"cases": len(cases), "kinds": dict(kinds), "by_kind_split": table, "facets": facets,
                   "slices": dict(slices), "rewritten": rewritten, "negatives": dict(negatives), "variants": variants,
                   "derived": derived, "with_documents": documents,
                   "attrition": {name: dict(counter) for name, counter in sorted(attrition.items())},
                   "clusters": {"count": len(clusters), "largest": max(clusters.values(), default=0)}}


def _collection(ws: Workspace, candidates: list[dict]) -> tuple[list[str], list[dict]]:
    """Per source of traces or questions: the dates it spans, what was masked, the clean share, duplicates removed."""
    lines, rows = [], []
    for source in ws.data["sources"]:
        if source["kind"] not in ("traces", "import"):
            continue
        mine = [r for r in candidates if r.get("source") == source["id"] and r["kind"] in ("turn", "question")]
        dated = sorted(r.get("asked_on") or r.get("answered_on") for r in mine if r.get("asked_on") or r.get("answered_on"))
        masks: Counter = Counter()
        for record in mine:
            masks.update(record.get("masks") or {})
        row = {"id": source["id"], "kind": source["kind"], "dates": [dated[0], dated[-1]] if dated else None,
               "masks": dict(masks), "clean": sum("clean" in (r.get("flags") or []) for r in mine),
               "candidates": len(mine), "duplicates": sum(r.get("dup_of") is not None for r in mine),
               "near_duplicates": sum(r.get("near_of") is not None for r in mine)}
        rows.append(row)
        verb = "asked" if source["kind"] == "traces" else "answered"
        when = f"{verb} {dated[0]} to {dated[-1]}" if dated else f"no {verb} dates"
        lines.append(f"- {source['id']} ({source['kind']}): {when}; masked {_counts(masks)}; clean {row['clean']} of "
                     f"{row['candidates']}; duplicates {row['duplicates']}, near-duplicates {row['near_duplicates']}.")
    return lines, rows


def _labelling(ws: Workspace, cases: list[dict], events: list[dict], agreed: Mapping, today: date
               ) -> tuple[list[str], dict]:
    """Label origins per item, agreement, each labeller's rates, the as_of range, the next expiry and the share of
    required evidence in force."""
    origins = {item: Counter((c.get("labels") or {})[item]["origin"] for c in cases if item in (c.get("labels") or {}))
               for item in ORIGIN_ITEMS}
    origins = {item: counter for item, counter in origins.items() if counter}
    lines = []
    if not any(event["kind"] == "label" for event in events):
        lines.append("No expert labels yet: every value is a draft.")
    for item, counter in origins.items():
        total = sum(counter.values())
        lines.append(f"{item}: " + ", ".join(f"{origin} {n} ({_share(n, total)})" for origin, n in sorted(counter.items()))
                     + ".")
    pairs = agreed.get("pairs") or 0
    if not pairs:
        lines.append("Agreement: no double-labelled pairs yet.")
    elif agreed.get("kappa") is None:
        lines.append(f"κ undefined over {pairs} pairs: every pair has one behaviour.")
    elif agreed.get("low") is not None:
        lines.append(f"κ {agreed['kappa']:.2f} (95% interval {agreed['low']:.2f}–{agreed['high']:.2f}, cluster "
                     f"bootstrap over {pairs} pairs).")
    else:
        lines.append(f"κ {agreed['kappa']:.2f} over {pairs} pairs (no interval: too many resamples leave κ undefined).")
    if pairs:
        premise = agreed.get("premise_kappa")
        jaccard = agreed.get("jaccard_mean")
        lines.append(f"Premise κ: {'none' if premise is None else f'{premise:.2f}'}. Mean evidence Jaccard: "
                     f"{'none' if jaccard is None else f'{jaccard:.2f}'}. Labelled twice, blind: "
                     f"{agreed.get('double_share') or 0:.2f} of the labelled cases (the plan: "
                     f"{agreed.get('plan_double_share') or 0:.2f}).")
    taken: dict[str, Counter] = {}
    for event in events:
        if event["kind"] == "label" and event["item"] not in ("case", "comment"):
            taken.setdefault(event["labeller"], Counter())[event["action"]] += 1
    for labeller, counter in sorted(taken.items()):
        total = sum(counter.values())
        lines.append(f"{labeller}: " + ", ".join(f"{action} {counter[action]} ({_share(counter[action], total)})"
                                                 for action in ACTIONS) + ".")
    as_of = sorted(c["as_of"] for c in cases if c.get("as_of"))
    expiries = sorted(c["expires_on"] for c in cases if c.get("expires_on") and not retired(c))
    lines.append(f"Judged as of: {as_of[0]} to {as_of[-1]}." if as_of else "Judged as of: no as_of.")
    lines.append(f"Next expiry: {expiries[0]}." if expiries else "Next expiry: none (the plan sets no "
                                                                  "refresh.max_age_days, or nothing is reviewed yet).")
    try:
        status = load_status(ws)
    except ValueError:
        status = None
    held = checked = 0
    if status is not None:
        for case in cases:
            when = as_date(case.get("as_of"))
            for ref_text in ((case.get("expected") or {}).get("evidence") or {}).get("required") or []:
                try:
                    ref = ws.pack.parse_ref(ref_text)
                except RefError:
                    continue
                found = in_force(status, ref, when) if when is not None else None
                if found is not None:
                    checked += 1
                    held += bool(found)
        lines.append(f"Required evidence in force on its case's as_of: {held} of the {checked} references the status "
                     f"table holds ({_share(held, checked)}).")
    else:
        lines.append("Required evidence in force: not checked (no status table).")
    lines = [f"- {line}" for line in lines]               # one fact a line, as a list, so it renders a line each
    return lines, {"origins": {item: dict(counter) for item, counter in origins.items()}, "agreement": dict(agreed),
                   "labellers": {labeller: {action: counter[action] for action in ACTIONS}
                                 for labeller, counter in sorted(taken.items())},
                   "as_of": [as_of[0], as_of[-1]] if as_of else None, "next_expiry": expiries[0] if expiries else None,
                   "in_force": {"held": held, "checked": checked} if status is not None else None}


def results(plan: Plan | None, cases: Sequence[Mapping]) -> tuple[list[str], list[dict]]:
    """Each reported slice's eligible n, the half-width of its Wilson interval at the plan's expected pass rate (in
    points, at the plan's confidence) and its paired n: the conversations whose parent is eligible."""
    if plan is None:
        return [NOT_STATED], []
    eligible = {c["case_id"] for c in cases if c.get("eligible")}
    stats = plan.stats
    lines = [f"Each reported slice's pass rate, read off its eligible cases: the half-width of a {stats.confidence:.0%} "
             f"Wilson interval at the plan's expected pass rate of {stats.expected_pass:.0%}, and the pairs a turn 1 "
             "against turn N comparison rests on."]
    rows = []
    for name in plan.reported:
        mine = [c for c in cases if c["case_id"] in eligible and name in (c.get("slices") or [])]
        paired = sum(1 for c in mine if c.get("kind") == "conversation" and c.get("inherits") in eligible)
        width = round(wilson_halfwidth(stats.expected_pass, len(mine), stats.confidence) * 100, 1) if mine else None
        rows.append({"slice": name, "eligible": len(mine), "halfwidth_pp": width, "paired_n": paired})
        lines.append(f"- {name}: ±{width} points at n {len(mine)}; paired n {paired}." if mine else
                     f"- {name}: no eligible cases yet.")
    if not plan.reported:
        lines.append("- the plan reports no slices.")
    return lines, rows


def _thin(result) -> list[str]:
    """What the agreement warnings say of a gate that passed: κ on few pairs, no interval or a low bound under the bar,
    agreement not measured."""
    rules = {p.rule for p in result.problems}
    agreement = result.agreement
    said = []
    if "AGR-not-measured" in rules:
        said.append("agreement not measured")
    if "AGR-few-pairs" in rules:
        said.append(f"κ on {agreement.get('pairs', 0)} pairs")
    if "AGR-kappa-low-bound" in rules:
        low = agreement.get("low")
        said.append("no interval" if low is None else f"κ's low bound {low:.2f} under the bar")
    return said


def card(ws: Workspace, *, today: date) -> tuple[Path, Path]:
    result = check(ws, today=today)
    plan, _ = ws.plan()
    raw = plan.raw if plan is not None else {}
    masker = ws.masker()
    cases = _jsonl(ws.root / BUILT)
    candidates = list(load_candidates(ws).values())
    events = read_events(ws)
    passed = result.errors == 0
    gate = "Gate: passed" + "".join(f", {said}" for said in _thin(result)) if passed else \
        f"Gate: not passed ({result.errors} errors, {result.warnings} warnings): run check"
    masks: Counter = Counter()
    for record in candidates:
        masks.update(record.get("masks") or {})
    turns = [r for r in candidates if r["kind"] == "turn"]
    questions = [r for r in candidates if r["kind"] == "question"]
    composition, composed = _composition(ws, plan, cases, events)
    collection, collected = _collection(ws, candidates)
    labelling, labelled = _labelling(ws, cases, events, result.agreement, today)
    readings, read_rows = results(plan, cases)
    splits = raw.get("splits") if isinstance(raw.get("splits"), Mapping) else {}
    lines = [f"# {ws.data['label']}", "", gate, "", "## Coverage against the plan", "",
             "| target | facet | kind | split | min | target | drafted | eligible | eligible clusters | needs |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['target']} | {r['facet'] or '-'} | {r['kind']} | {r['split']} | {r['min']} | {r['target_n']} | "
              f"{r['drafted']} | {r['eligible']} | {r['eligible_clusters']} | {r['required_n']} |"
              for r in result.coverage]
    if not result.coverage:
        lines.append("| - | - | - | - | - | - | - | - | - | - |")
    lines += ["", "## Motivation", "", _said(raw.get("purpose"), masker), "", "## Composition", "", *composition, "",
              "## Collection", "", "What each source is for, in the plan's words:", *_listed(raw.get("sources"), masker),
              "", "| source | kind | sha256 | added | read |", "|---|---|---|---|---|"]
    for source in ws.data["sources"]:
        read = source.get("traces", source.get("rows", "-"))
        lines.append(f"| {source['id']} | {source['kind']} | {source['sha256'][:12]} | {source['added']} | {read} |")
    lines += ["", *collection, *([""] if collection else []),
              f"Candidates: {len(turns)} turns ({sum('clean' in r['flags'] for r in turns)} clean), "
              f"{len(questions)} questions ({sum(r.get('dup_of') is None for r in questions)} once each after folding).",
              f"Masked across the candidates: {_counts(masks)}.", "", "## Labelling", "", *labelling, "",
              "## Results you can read off it", "", *readings, "", "## Uses", "",
              _said(raw.get("uses"), masker), "", "## Distribution", "", DISTRIBUTION, "", "## Maintenance", "",
              f"Owners: {_said(raw.get('owners'), masker)}.", f"Refresh: {_said(raw.get('refresh'), masker)}.",
              f"Holdout custody: {_said(splits.get('holdout_custody'), masker)}.", "",
              f"sai-evalset {__version__} · pack {ws.data['pack']['id']} {ws.data['pack']['version']} · "
              f"seed {ws.data['seed']} · made {today.isoformat()}", ""]
    markdown, data = ws.root / "card.md", ws.root / "card.json"
    atomic_write(markdown, "\n".join(lines).encode("utf-8"))
    atomic_write(data, dumps_json({
        "label": ws.data["label"], "gate": {"passed": passed, "errors": result.errors, "warnings": result.warnings},
        "coverage": result.coverage, "owed": result.owed, "composition": composed,
        "sources": [{key: s.get(key) for key in ("id", "kind", "sha256", "added", "traces", "rows")}
                    for s in ws.data["sources"]],
        "collection": collected, "labelling": labelled, "results": read_rows,
        "maintenance": {"owners": _said(raw.get("owners"), masker), "refresh": _said(raw.get("refresh"), masker),
                        "holdout_custody": _said(splits.get("holdout_custody"), masker)},
        "masks": dict(masks), "made": today.isoformat(), "engine": __version__,
        "pack": ws.data["pack"], "seed": ws.data["seed"]}))
    return markdown, data
