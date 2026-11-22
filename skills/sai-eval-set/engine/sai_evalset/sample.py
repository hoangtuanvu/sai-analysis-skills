"""sample: case stubs for one of the plan's targets, drawn into a new file the agent then owns.

**qa and retrieval targets.** The pool is the questions imported, each once after folding, and the turns mined at the
start of a session (k = 1), less any candidate a draft already names. A turn that rests on documents the user selected
or attached joins a qa pool only once inputs/corpus_map.csv names every one of them, and its stub carries them. The
target's sources narrow the pool when it names them. The draw is seeded with the set's seed and the target's id, and it
is stratified by topic: each topic gets its share, the largest remainders first. A stub names its candidate and drafts
what the candidate brings: an imported answer and its citations and, with a vn-legal status table, the evidence it must
not rest on (the versions that ended by as_of, and the documents its documents replaced). The facets are left for the
agent to fill in. A candidate the engine didn't mark clean gets `question: null` and a note to write the question anew.

**Conversation targets.** Each stub asks a compiled qa case again at the target's turn k, after k−1 lead-ins replayed
from mined turns: the first k−1 turns of one session whose turns are all usable, else usable turns drawn across sessions
(k = 1 turns first, then any). A usable turn replays nothing check would flag: its words, answer and tool calls are clean
and hold no mask token, it rests on no document, and it asks no question the set holds. Conversations whose lead-ins
share a turn, a session or a long turn's words fall into one cluster, so no more than a fifth of the target's
conversations share them (check's CNV-history-reused holds a split's to a fifth); when the turns can't give a history
for every stub, sample refuses and says how many to draw and how many to write by hand. The parents are the qa cases
that no conversation at that k inherits yet, stratified by domain.

A target whose drafts already reach its count is refused, unless --n asks for more.
"""
from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from pathlib import Path

import yaml

from .build import build, load_drafts
from .candidates import load_candidates
from .clusters import UnionFind
from .conversation import was_cut
from .corpus import load_corpus_map
from .limits import AUTHORED_HISTORY_SHARE, HISTORY_KEY_MIN_WORDS
from .model import Plan, Target
from .near import near_pairs
from .packs import RefError
from .refusals import Refusal
from .split import retired
from .status import ended_versions, load_status, predecessors
from .workspace import Workspace, atomic_write

NOT_CLEAN = "  # not clean: write the question in your own words"
DOCUMENTS = frozenset({"context", "attachment"})      # turn flags: the words rest on documents the user selected or attached
PROPOSED = ("# forbidden evidence is proposed from inputs/status.csv: the versions that ended by as_of and the "
            "documents they replaced; check each.\n")


def _stratified(pool: list, wanted: int, rng: random.Random, key: Callable[[Mapping], str | None]) -> list:
    groups: dict[str, list] = {}
    for record in pool:
        groups.setdefault(key(record) or "", []).append(record)
    if len(groups) < 2:
        return rng.sample(pool, wanted)
    shares = {group: wanted * len(members) / len(pool) for group, members in groups.items()}
    counts = {group: int(share) for group, share in shares.items()}
    for group in sorted(shares, key=lambda g: (-(shares[g] - counts[g]), g))[:wanted - sum(counts.values())]:
        counts[group] += 1
    return [record for group in sorted(groups) for record in rng.sample(groups[group], counts[group])]


def _stub(record: dict, case_id: str, kind: str, as_of: str | None, forbidden: list[str]) -> str:
    stub: dict = {"case_id": case_id, "kind": kind, "origin": "import" if record["kind"] == "question" else "log",
                  "from": record["id"]}
    clean = "clean" in record["flags"]
    if not clean:
        stub["question"] = None
    if kind == "qa":
        stub.update(persona=None, domain=None, job=None)
        documents = record["user"].get("documents") if record["kind"] == "turn" else None
        if documents:
            stub["documents"] = [{"ref": d["ref"], "role": d["role"], "name": d["name"]} for d in documents]
    else:
        stub["domain"] = None
    if as_of is not None:
        stub["as_of"] = as_of
    evidence = {"required": list(record.get("cited") or []), "acceptable": [], "forbidden": forbidden}
    if kind == "qa":
        answer = record.get("answer") if record["kind"] == "question" else None
        stub["expected"] = {"behavior": "answer", "evidence": evidence,
                            "reference_answer": answer["text"] if answer else None}
    else:
        stub["expected"] = {"evidence": evidence}
    text = yaml.safe_dump([stub], allow_unicode=True, sort_keys=False, width=1000)
    return text if clean else text.replace("  question: null\n", f"  question: null{NOT_CLEAN}\n", 1)


def _proposer(ws: Workspace, plan: Plan) -> Callable[[list[str]], list[str]] | None:
    """What a stub's required evidence implies it must not rest on, from the status table; None without one."""
    if ws.pack.id != "vn-legal" or plan.as_of is None:
        return None
    try:
        status = load_status(ws)
    except ValueError as exc:
        raise Refusal("bad-input", name="inputs/status.csv",
                      problem=f"{exc}: fix it and add it again with `inputs --kind status`") from None
    if status is None:
        return None

    def forbidden(required: list[str]) -> list[str]:
        refs = []
        for text in required:
            try:
                refs.append(ws.pack.parse_ref(text))
            except RefError:
                continue
        proposed = []
        for ref in refs:
            for text in ended_versions(status, ref, plan.as_of) + predecessors(status, ref.doc):
                found = ws.pack.parse_ref(text)
                if not any((r.doc, r.path) == (found.doc, found.path) and found.pin in (None, r.pin) for r in refs):
                    proposed.append(text)                      # never what the stub requires (VN-…-overlap)
        return list(dict.fromkeys(proposed))
    return forbidden


def _pool(ws: Workspace, target: Target, drafts: list) -> list[dict]:
    """The candidates a qa or retrieval target draws from, by id."""
    used = {draft.get("from") for _, draft in drafts if isinstance(draft, dict)}
    corpus = load_corpus_map(ws)

    def documented(record: dict) -> bool:
        documents = record["user"].get("documents") or []
        return target.kind == "qa" and corpus is not None and bool(documents) and all(d.get("ref") for d in documents)

    return sorted((r for r in load_candidates(ws).values()
                   if (r["kind"] == "question" or (r["kind"] == "turn" and r["k"] == 1)) and not r.get("dup_of")
                   and not r.get("near_of")
                   and (not DOCUMENTS & set(r.get("flags") or []) or documented(r))
                   and r["id"] not in used and (not target.sources or r["source"] in target.sources)),
                  key=lambda r: r["id"])


def sample(ws: Workspace, *, cell: str, n: int | None = None, top_up: bool = False) -> tuple[Path, int]:
    plan, _ = ws.plan()
    if plan is None:
        raise Refusal("bad-input", name="plan.yaml", problem="isn't valid yet: run `check` to see what to fix, then "
                                                             "sample")
    target = next((t for t in plan.targets if t.id == cell), None)
    if target is None:
        raise Refusal("unknown-cell", cell=cell, cells=", ".join(t.id for t in plan.targets))
    drafts, _ = load_drafts(ws)
    drafted = sum(1 for _, draft in drafts if isinstance(draft, dict) and str(draft.get("case_id", "")).startswith(f"{cell}-"))
    if top_up:
        return _top_up(ws, plan, target, drafts, drafted)
    path = ws.root / "cases" / f"sampled-{cell}.yaml"
    if path.exists():
        raise Refusal("sampled-exists", path=f"cases/{path.name}")
    if n is None and drafted >= target.target:
        raise Refusal("sampled-enough", cell=cell, drafted=drafted)
    wanted = n if n is not None else target.target - drafted
    rng = random.Random(f"{ws.data['seed']}:{cell}")
    if target.kind == "conversation":
        return _conversations(ws, target, path, drafts, drafted, wanted, rng)
    pool = _pool(ws, target, drafts)
    if len(pool) < wanted:
        raise Refusal("pool-too-small", cell=cell, wanted=wanted, left=len(pool))
    chosen = _stratified(pool, wanted, rng, lambda r: r.get("topic"))
    as_of = plan.as_of.isoformat() if plan.as_of else None
    forbidden = _proposer(ws, plan)
    header = (f"# Drafted by `sai-evalset sample --cell {cell}` from {len(pool)} candidates (seed {ws.data['seed']}). "
              "These are your drafts to edit:\n# fill persona, domain and job, check each value, and write any "
              "question the engine didn't mark clean.\n" + (PROPOSED if forbidden else ""))
    stubs = [_stub(record, f"{cell}-{drafted + i:04d}", target.kind, as_of,
                   forbidden(list(record.get("cited") or [])) if forbidden else [])
             for i, record in enumerate(chosen, 1)]
    atomic_write(path, (header + "".join(stubs)).encode("utf-8"))
    return path, len(chosen)


def _top_up(ws: Workspace, plan: Plan, target: Target, drafts: list, drafted: int) -> tuple[Path, int]:
    """One stub for each retired case of the target not topped up yet, each drawn from its retired case's stratum (its
    candidate's topic; "" for a turn), into cases/sampled-<target>-top-up-<k>.yaml."""
    cell = target.id
    topped = {str(draft.get("notes") or "") for _, draft in drafts if isinstance(draft, dict)}
    gone = sorted((case for case in build(ws, write=False).cases if case["case_id"].startswith(f"{cell}-")
                   and retired(case) and f"tops up {case['case_id']}" not in topped), key=lambda case: case["case_id"])
    if not gone:
        raise Refusal("bad-input", name="sample --top-up", problem=f"no case of {cell} is retired: nothing to top up")
    k = 1
    while (ws.root / "cases" / f"sampled-{cell}-top-up-{k}.yaml").exists():
        k += 1
    path = ws.root / "cases" / f"sampled-{cell}-top-up-{k}.yaml"
    rng = random.Random(f"{ws.data['seed']}:{cell}:top-up:{k}")
    candidates, pool = load_candidates(ws), _pool(ws, target, drafts)
    chosen: list[tuple[dict, dict]] = []
    for case in gone:
        source = next((s.get("candidate") for s in case.get("sources") or [] if s.get("candidate")), None)
        stratum = (candidates.get(source) or {}).get("topic") or ""
        options = [record for record in pool if (record.get("topic") or "") == stratum
                   and all(record is not taken for taken, _ in chosen)]
        if not options:
            raise Refusal("pool-too-small", cell=cell, wanted=len(gone), left=len(chosen))
        chosen.append((rng.choice(options), case))
    as_of = plan.as_of.isoformat() if plan.as_of else None
    forbidden = _proposer(ws, plan)
    header = (f"# Topped up by `sai-evalset sample --cell {cell} --top-up` for {len(gone)} retired cases, each from its "
              f"case's stratum (seed {ws.data['seed']}).\n# fill persona, domain and job, and check each value.\n"
              + (PROPOSED if forbidden else ""))
    stubs = []
    for i, (record, case) in enumerate(chosen, 1):
        text = _stub(record, f"{cell}-{drafted + i:04d}", target.kind, as_of,
                     forbidden(list(record.get("cited") or [])) if forbidden else [])
        stubs.append(text.replace(f"- case_id: {cell}-{drafted + i:04d}\n",
                                  f"- case_id: {cell}-{drafted + i:04d}\n  notes: tops up {case['case_id']}\n", 1))
    atomic_write(path, (header + "".join(stubs)).encode("utf-8"))
    return path, len(chosen)


def _k_of(draft: Mapping) -> int | None:
    """The turn a conversation draft asks its question at."""
    given = draft.get("input")
    if not isinstance(given, Mapping):
        return None
    if "session" in given:
        return given.get("k") if isinstance(given.get("k"), int) else None
    return len(given["turns"]) if isinstance(given.get("turns"), list) else None


def _conversations(ws: Workspace, target: Target, path: Path, drafts: list, drafted: int, wanted: int,
                   rng: random.Random) -> tuple[Path, int]:
    k, cell = target.k, target.id
    taken = {draft.get("inherits") for _, draft in drafts
             if isinstance(draft, Mapping) and draft.get("kind") == "conversation" and _k_of(draft) == k}
    cases = build(ws, write=False).cases
    parents = sorted((case for case in cases
                      if case["kind"] == "qa" and case.get("origin") != "variant" and case["case_id"] not in taken),
                     key=lambda case: case["case_id"])
    if len(parents) < wanted:
        raise Refusal("pool-too-small", cell=cell, wanted=wanted, left=len(parents))
    chosen = _stratified(parents, wanted, rng, lambda case: case.get("domain"))
    held = {case["case_id"]: case["question"] for case in cases if case.get("question")}
    named = {draft.get("from") for _, draft in drafts if isinstance(draft, Mapping)}
    share = max(1, int(AUTHORED_HISTORY_SHARE * max(target.target, drafted + wanted)))   # not --n's: its advice holds
    before = [[source["candidate"] for source in case.get("sources") or []
               if source.get("candidate") and source.get("turn", 0) < (case.get("input") or {}).get("target_turn", 0)]
              for case in cases if case["kind"] == "conversation" and case["case_id"].startswith(f"{cell}-")]
    histories = _lead_ins(ws, cell, k - 1, len(chosen), rng, held=held, named=named, share=share, before=before)
    if len(histories) < len(chosen):
        raise Refusal("histories-too-few", cell=cell, wanted=len(chosen), left=len(histories),
                      write=len(chosen) - len(histories), share=share)
    stubs = [{"case_id": f"{cell}-{drafted + i:04d}", "kind": "conversation", "origin": "composed",
              "inherits": case["case_id"], "persona": case.get("persona"), "domain": case.get("domain"),
              "job": case.get("job"),
              "input": {"mode": "replay", "turns": [{"n": n, "user": {"source": turn}, "assistant": {"source": turn}}
                                                    for n, turn in enumerate(history, 1)] + [{"n": k}]}}
             for i, (case, history) in enumerate(zip(chosen, histories), 1)]
    header = (f"# Drafted by `sai-evalset sample --cell {cell}` from {len(parents)} qa cases (seed {ws.data['seed']}). "
              f"Each asks its qa case again at turn {k},\n# after {k - 1} lead-ins replayed from mined turns: check that "
              "no lead-in changes the answer (an expert confirms it), and write any lead-in anew that doesn't fit.\n")
    atomic_write(path, (header + yaml.safe_dump(stubs, allow_unicode=True, sort_keys=False, width=1000)).encode("utf-8"))
    return path, len(stubs)


def _lead_ins(ws: Workspace, cell: str, wanted: int, count: int, rng: random.Random, *, held: Mapping[str, str],
              named: set, share: int, before: list[list[str]] = ()) -> list[list[str]]:
    """Up to `count` histories of `wanted` usable turns each: whole sessions first, then turns drawn across sessions
    (k = 1 turns first, then any), the least shared first.

    A usable turn replays nothing check would flag: its words, answer and tool calls are clean and hold no mask token,
    it rests on no document, and it asks no question the set holds (`held`, by case id: folded, or a near-duplicate as
    check's ISO-near-duplicate reads one) nor is a candidate a draft names.
    Two conversations whose histories share a turn, a session or a long turn's words (HISTORY_KEY_MIN_WORDS or more)
    fall into one cluster, so no such group holds more than `share` conversations: a fifth of the target's, as check's
    CNV-history-reused holds a split's. The histories of the target's conversations drafted `before` count toward
    those groups. Fewer histories than `count` come back when the turns can't give more."""
    masker, candidates, fold = ws.masker(), load_candidates(ws), ws.pack.fold
    asked = {fold(question) for question in held.values()}
    texts = {f"\0{case_id}": question for case_id, question in held.items()}     # "\0" sorts a question first
    texts.update((record["id"], record["user"]["text"]) for record in candidates.values() if record["kind"] == "turn")
    near = {b for a, b in near_pairs(texts, fold) if a.startswith("\0") and not b.startswith("\0")}

    def usable(turn: Mapping) -> bool:
        answer = turn.get("answer")
        replayed = [turn["user"]["text"], answer["text"] if answer else None]
        replayed += [part for tool in turn.get("tools") or [] for part in (tool.get("args"), tool.get("result"))
                     if isinstance(part, str)]
        return ("clean" in turn["flags"] and not DOCUMENTS & set(turn["flags"]) and answer is not None
                and not any(was_cut(tool) for tool in turn.get("tools") or [])
                and all(masker.clean(text) for text in replayed) and fold(turn["user"]["text"]) not in asked
                and turn["id"] not in near and turn["id"] not in named)

    turns = sorted((r for r in candidates.values() if r["kind"] == "turn" and usable(r)), key=lambda t: t["id"])
    if len(turns) < wanted:
        raise Refusal("lead-ins-too-few", cell=cell, wanted=wanted, left=len(turns))
    by_id = {turn["id"]: turn for turn in turns}

    def keys(turn_id: str) -> list[str]:
        turn = by_id.get(turn_id) or candidates.get(turn_id)
        if turn is None or turn["kind"] != "turn":
            return [f"t:{turn_id}"]
        words = fold(turn["user"]["text"])
        return [f"t:{turn_id}"] + ([f"s:{turn['session']}"] if turn.get("session") else []) + \
            ([f"h:{words}"] if len(words.split()) >= HISTORY_KEY_MIN_WORDS else [])

    groups = UnionFind([])                       # the histories taken, joined by the keys they share
    size: dict[str, int] = {}
    owner: dict[str, str] = {}                   # a key → a history that holds it

    def joined(history: list[str]) -> int:
        """How many histories this one would join, itself included."""
        roots = {groups.find(owner[key]) for turn in history for key in keys(turn) if key in owner}
        return 1 + sum(size[root] for root in roots)

    def take(history: list[str], *, drafted: bool = False) -> None:
        name = str(len(groups.parent))            # each history its own name, never reused
        groups.parent[name], size[name] = name, 1
        for key in (key for turn in history for key in keys(turn)):
            if key in owner and groups.find(owner[key]) != groups.find(name):
                a, b = groups.find(owner[key]), groups.find(name)
                groups.join(a, b)
                size[b] += size.pop(a)
            owner.setdefault(key, name)
        if not drafted:
            histories.append(history)

    histories: list[list[str]] = []
    for history in before:
        take(history, drafted=True)
    whole = []
    for session in sorted((r for r in candidates.values() if r["kind"] == "session"), key=lambda s: s["id"]):
        at: dict[int, str] = {}
        for turn_id, turn_k in zip(session["turns"], session["ks"]):
            at.setdefault(turn_k, turn_id)                 # a turn asked twice at one k: the first asked stands
        if all(at.get(n) in by_id for n in range(1, wanted + 1)):
            whole.append([at[n] for n in range(1, wanted + 1)])
    rng.shuffle(whole)
    for history in whole:
        if len(histories) < count and joined(history) <= share:
            take(history)
    openers: dict[str, str] = {}
    for turn in turns:
        if turn["k"] == 1:
            openers.setdefault(turn.get("session") or turn["id"], turn["id"])
    first = sorted(openers.values())
    order = rng.sample(first, len(first)) + rng.sample([t["id"] for t in turns if t["id"] not in set(first)],
                                                       len(turns) - len(first))
    while len(histories) < count:
        history: list[str] = []
        for turn in sorted(order, key=lambda t: joined([t])):      # the least shared first, openers before the rest
            if turn not in history and joined(history + [turn]) <= share:
                history.append(turn)
                if len(history) == wanted:
                    break
        if len(history) < wanted:
            break
        take(history)
    return histories
