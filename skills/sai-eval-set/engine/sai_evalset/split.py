"""split: every case into dev, test or holdout, by whole clusters, seeded, and the holdout frozen by content.

A run builds the set and clusters every case, as build does (clusters.py); a retired case keeps its split and counts
for none, but still holds its cluster together, so a redraft sharing an article with it joins its split. Then:
- **a cluster whose cases sit in two splits** is refused (split-across), unless --reconcile moves it whole: into the
  split its cases were first assigned to (the one holding more of them on a tie), or into the split of its holdout or
  exported cases, which never move;
- **a cluster with one split** takes its new cases into it;
- **each new cluster,** in the order of sha256("<seed>:<cluster id>"), joins the split furthest behind its share of the
  plan: share × (the cases assigned + the cluster's) − the split's cases; ties go dev, then test, then holdout.

A case assigned to holdout is frozen: splits.json keeps its case_sha (check holds it there). splits.json records each
case's split and the run that assigned it; build then gives every case its split and cluster id.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from .clusters import clusters_of
from .model import SPLITS
from .near import near_pairs
from .refusals import Refusal
from .workspace import Workspace, dumps_json

SPLITS_FILE = "splits.json"
NAMED = 3                     # a refusal names this many cases of each split, then counts the rest


@dataclass
class SplitReport:
    counts: dict[str, int]
    shares: dict[str, float]
    clusters: int
    new: int
    moved: list[str] = field(default_factory=list)


def load_splits(ws: Workspace) -> dict:
    """splits.json, or what it holds before the first split."""
    path = ws.root / SPLITS_FILE
    if not path.is_file():
        return {"seed": ws.data["seed"], "rounds": 0, "cases": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def retired(case: Mapping) -> bool:
    return any(str(reason).startswith("retired") for reason in case.get("why_not") or [])


def _immovable(entry: Mapping) -> bool:
    return entry["split"] == "holdout" or bool(entry.get("exported"))


def _naming(ids: Iterable[str], assigned: Mapping[str, Mapping]) -> str:
    by_split: dict[str, list[str]] = {}
    for case_id in sorted(ids):
        by_split.setdefault(assigned[case_id]["split"], []).append(case_id)
    return " and ".join(f"{', '.join(by_split[name][:NAMED])}"
                        f"{f' and {len(by_split[name]) - NAMED} more' if len(by_split[name]) > NAMED else ''} ({name})"
                        for name in SPLITS if name in by_split)


def split(ws: Workspace, *, reconcile: bool = False) -> SplitReport:
    from .build import build                            # build reads splits.json: imported here, not at the top
    plan, _ = ws.plan()
    if plan is None:
        raise Refusal("bad-input", name="plan.yaml", problem="isn't valid yet: run `check` to see what to fix, then "
                                                             "split")
    record = load_splits(ws)
    assigned: dict[str, dict] = record["cases"]
    every = {case["case_id"]: case for case in build(ws, write=False).cases}
    cases = {case_id: case for case_id, case in every.items() if not retired(case)}
    near = near_pairs({case_id: case["question"] for case_id, case in every.items() if case.get("question")},
                      ws.pack.fold)                       # near-duplicate questions stay in one split too
    members: dict[str, list[str]] = {}
    gone: dict[str, list[str]] = {}                       # the retired cases each cluster holds: they still join it
    for case_id, cluster in sorted(clusters_of(list(every.values()), ws.pack, cluster_by=plan.cluster_by,
                                               pairs=near).items()):
        (members if case_id in cases else gone).setdefault(cluster, []).append(case_id)
    run = record.get("rounds", 0) + 1
    new = sum(1 for case_id in cases if case_id not in assigned)
    moved: list[str] = []

    def assign(case_id: str, name: str) -> None:
        assigned[case_id] = {"split": name, "round": run}
        if name == "holdout":
            assigned[case_id]["frozen_sha"] = cases[case_id]["case_sha"]

    fresh: list[tuple[str, list[str]]] = []
    for cluster, ids in sorted(members.items()):
        old = [case_id for case_id in ids if case_id in assigned]
        held = sorted({assigned[case_id]["split"] for case_id in old}, key=SPLITS.index)
        if not held:                          # only retired cases assigned: their split, the immovable one's first
            kept = sorted((case_id for case_id in gone.get(cluster, []) if case_id in assigned),
                          key=lambda case_id: (not _immovable(assigned[case_id]), assigned[case_id]["round"], case_id))
            held = [assigned[kept[0]]["split"]] if kept else []
        if not held:
            fresh.append((cluster, ids))
            continue
        if len(held) > 1:
            if not reconcile:
                raise Refusal("split-across", cases=_naming(old, assigned))
            fixed = [case_id for case_id in old if _immovable(assigned[case_id])]
            if len({assigned[case_id]["split"] for case_id in fixed}) > 1:
                raise Refusal("split-frozen", cases=_naming(fixed, assigned))
            if fixed:
                into = assigned[fixed[0]]["split"]
            else:
                into = min(held, key=lambda name: (min(assigned[i]["round"] for i in old if assigned[i]["split"] == name),
                                                   -sum(assigned[i]["split"] == name for i in old), SPLITS.index(name)))
            for case_id in old:
                if assigned[case_id]["split"] != into:
                    assign(case_id, into)
                    moved.append(case_id)
            held = [into]
        for case_id in ids:
            if case_id not in assigned:
                assign(case_id, held[0])
    total = sum(1 for case_id in cases if case_id in assigned)
    counts = Counter(assigned[case_id]["split"] for case_id in cases if case_id in assigned)
    seed = ws.data["seed"]
    for cluster, ids in sorted(fresh, key=lambda item: hashlib.sha256(f"{seed}:{item[0]}".encode("utf-8")).hexdigest()):
        into = max(SPLITS, key=lambda name: (plan.splits[name] * (total + len(ids)) - counts[name], -SPLITS.index(name)))
        for case_id in ids:
            assign(case_id, into)
        total += len(ids)
        counts[into] += len(ids)
    record.update(seed=seed, rounds=run, cases=dict(sorted(assigned.items())))
    ws.write_derived(SPLITS_FILE, dumps_json(record))
    build(ws)                                           # build/set.jsonl, now with each case's split and cluster
    return SplitReport({name: counts[name] for name in SPLITS},
                       {name: counts[name] / total if total else 0.0 for name in SPLITS}, len(members), new, sorted(moved))


def mark_exported(ws: Workspace, case_ids: Iterable[str], release: str) -> None:
    """Record that these cases left in `release`: from now on they never move."""
    record = load_splits(ws)
    for case_id in case_ids:
        if case_id in record["cases"]:
            record["cases"][case_id]["exported"] = release
    ws.write_derived(SPLITS_FILE, dumps_json(record))
