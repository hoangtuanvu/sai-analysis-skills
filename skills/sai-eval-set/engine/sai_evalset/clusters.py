"""Clusters: the cases that aren't independent of one another, which a split keeps together and a gate counts as one.

Two cases share a cluster when they share a key, or when one links to the other (variant_of, derived_from, inherits):
- **isolation keys:** the same question (a conversation's is its last turn's), or the same history turn of
  HISTORY_KEY_MIN_WORDS words or more, folded;
- the same source candidate, or the same session;
- an article their required or acceptable evidence rests on; with `splits.cluster_by: primary_article`, the article of
  the first required reference only, for a set whose cases mostly cite one article besides their own;
- the same declared `cluster`.

A cluster's id is "c-" and the first 10 hex digits of the sha256 of its case ids, sorted.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence

from .limits import HISTORY_KEY_MIN_WORDS
from .packs import Pack

CLUSTER_BY = ("article", "primary_article")
LINKS = ("variant_of", "derived_from", "inherits")


class UnionFind:
    def __init__(self, ids: Iterable[str]) -> None:
        self.parent = {i: i for i in ids}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, a: str, b: str) -> None:
        self.parent[self.find(a)] = self.find(b)

    def groups(self) -> dict[str, list[str]]:
        found: dict[str, list[str]] = {}
        for x in sorted(self.parent):
            found.setdefault(self.find(x), []).append(x)
        return found


def isolation_keys(case: Mapping, pack: Pack) -> list[str]:
    """What two cases in different splits must not share: a question, or a long history turn, folded."""
    keys = [f"q:{pack.fold(case['question'])}"] if case.get("question") else []
    given = case.get("input")
    if isinstance(given, Mapping):
        for turn in given.get("turns") or []:
            folded = pack.fold(turn["user"]["text"]) if turn["n"] < given.get("target_turn", 0) else ""
            if len(folded.split()) >= HISTORY_KEY_MIN_WORDS:
                keys.append(f"h:{folded}")
    return keys


def cluster_keys(case: Mapping, pack: Pack, *, cluster_by: str) -> list[str]:
    keys = isolation_keys(case, pack)
    for source in case.get("sources") or []:
        if isinstance(source, Mapping):
            keys += [f"src:{source['candidate']}"] if source.get("candidate") else []
            keys += [f"session:{source['session']}"] if source.get("session") else []
    evidence = (case.get("expected") or {}).get("evidence") or {}
    required = [ref for ref in evidence.get("required") or [] if isinstance(ref, str)]
    acceptable = [ref for ref in evidence.get("acceptable") or [] if isinstance(ref, str)]
    keys += [f"a:{pack.cluster_key(ref)}" for ref in (required[:1] if cluster_by == "primary_article"
                                                       else required + acceptable)]
    keys += [f"c:{case['cluster']}"] if case.get("cluster") else []
    return keys


def clusters_of(cases: Sequence[Mapping], pack: Pack, *, cluster_by: str = "article",
                pairs: Iterable[tuple[str, str]] = ()) -> dict[str, str]:
    """Each case's cluster id. `pairs` joins more cases (ones near-duplicate, say)."""
    found = UnionFind(case["case_id"] for case in cases)
    first: dict[str, str] = {}
    for case in cases:
        for key in cluster_keys(case, pack, cluster_by=cluster_by):
            if key in first:
                found.join(case["case_id"], first[key])
            else:
                first[key] = case["case_id"]
        for link in LINKS:
            if case.get(link) in found.parent:
                found.join(case["case_id"], case[link])
    for a, b in pairs:
        if a in found.parent and b in found.parent:
            found.join(a, b)
    return {case_id: "c-" + hashlib.sha256("\n".join(members).encode("utf-8")).hexdigest()[:10]
            for members in found.groups().values() for case_id in members}
