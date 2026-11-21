"""sample: case stubs for one of the plan's targets, drawn from the candidates into a new file the agent then owns.

The pool is the questions imported, each once after folding, and the turns mined at the start of a session (k = 1), less
any candidate a draft already names and the turns that rest on documents the user selected or attached (a case can't
carry those documents yet). The target's sources narrow the pool when it names them. The draw is seeded with
the set's seed and the target's id, and it is stratified by topic: each topic gets its share, the largest remainders
first. A stub names its candidate and drafts what the candidate brings (an imported answer and its citations). The
facets are left for the agent to fill in. A candidate the engine didn't mark clean gets `question: null` and a note to
write the question anew.
"""
from __future__ import annotations

import random
from pathlib import Path

import yaml

from .build import load_drafts
from .candidates import load_candidates
from .refusals import Refusal
from .workspace import Workspace, atomic_write

NOT_CLEAN = "  # not clean: write the question in your own words"
DOCUMENTS = frozenset({"context", "attachment"})      # turn flags: the words rest on documents the user selected or attached


def _stratified(pool: list[dict], wanted: int, rng: random.Random) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for record in pool:
        groups.setdefault(record.get("topic") or "", []).append(record)
    if len(groups) < 2:
        return rng.sample(pool, wanted)
    shares = {topic: wanted * len(members) / len(pool) for topic, members in groups.items()}
    counts = {topic: int(share) for topic, share in shares.items()}
    for topic in sorted(shares, key=lambda t: (-(shares[t] - counts[t]), t))[:wanted - sum(counts.values())]:
        counts[topic] += 1
    return [record for topic in sorted(groups) for record in rng.sample(groups[topic], counts[topic])]


def _stub(record: dict, case_id: str, kind: str, as_of: str | None) -> str:
    stub: dict = {"case_id": case_id, "kind": kind, "origin": "import" if record["kind"] == "question" else "log",
                  "from": record["id"]}
    clean = "clean" in record["flags"]
    if not clean:
        stub["question"] = None
    if kind == "qa":
        stub.update(persona=None, domain=None, job=None)
    else:
        stub["domain"] = None
    if as_of is not None:
        stub["as_of"] = as_of
    evidence = {"required": list(record.get("cited") or []), "acceptable": [], "forbidden": []}
    if kind == "qa":
        answer = record.get("answer") if record["kind"] == "question" else None
        stub["expected"] = {"behavior": "answer", "evidence": evidence,
                            "reference_answer": answer["text"] if answer else None}
    else:
        stub["expected"] = {"evidence": evidence}
    text = yaml.safe_dump([stub], allow_unicode=True, sort_keys=False, width=1000)
    return text if clean else text.replace("  question: null\n", f"  question: null{NOT_CLEAN}\n", 1)


def sample(ws: Workspace, *, cell: str, n: int | None = None) -> tuple[Path, int]:
    plan, _ = ws.plan()
    if plan is None:
        raise Refusal("bad-input", name="plan.yaml", problem="isn't valid yet: run `check` to see what to fix, then "
                                                             "sample")
    target = next((t for t in plan.targets if t.id == cell), None)
    if target is None:
        raise Refusal("unknown-cell", cell=cell, cells=", ".join(t.id for t in plan.targets))
    if target.kind not in ("qa", "retrieval"):
        raise Refusal("bad-input", name=cell, problem="sample drafts qa and retrieval cases: write conversation "
                                                      "drafts in cases/ yourself")
    path = ws.root / "cases" / f"sampled-{cell}.yaml"
    if path.exists():
        raise Refusal("sampled-exists", path=f"cases/{path.name}")
    drafts, _ = load_drafts(ws)
    used = {draft.get("from") for _, draft in drafts if isinstance(draft, dict)}
    drafted = sum(1 for _, draft in drafts if isinstance(draft, dict) and str(draft.get("case_id", "")).startswith(f"{cell}-"))
    wanted = n if n is not None else max(0, target.target - drafted)
    pool = sorted((r for r in load_candidates(ws).values()
                   if (r["kind"] == "question" or (r["kind"] == "turn" and r["k"] == 1)) and not r.get("dup_of")
                   and not DOCUMENTS & set(r.get("flags") or [])
                   and r["id"] not in used and (not target.sources or r["source"] in target.sources)),
                  key=lambda r: r["id"])
    if len(pool) < wanted:
        raise Refusal("pool-too-small", cell=cell, wanted=wanted, left=len(pool))
    chosen = _stratified(pool, wanted, random.Random(f"{ws.data['seed']}:{cell}"))
    as_of = plan.as_of.isoformat() if plan.as_of else None
    header = (f"# Drafted by `sai-evalset sample --cell {cell}` from {len(pool)} candidates (seed {ws.data['seed']}). "
              "These are your drafts to edit:\n# fill persona, domain and job, check each value, and write any "
              "question the engine didn't mark clean.\n")
    stubs = [_stub(record, f"{cell}-{drafted + i:04d}", target.kind, as_of) for i, record in enumerate(chosen, 1)]
    atomic_write(path, (header + "".join(stubs)).encode("utf-8"))
    return path, len(chosen)
