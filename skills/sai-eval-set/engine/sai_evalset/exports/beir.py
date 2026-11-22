"""beir: a split's retrieval cases, drafted and derived, as BEIR reads them, at the corpus's unit (--level): queries,
graded qrels (required 2, acceptable 1, the higher when both) and, beside them, the forbidden pairs a retriever should
rank low. The team supplies corpus.jsonl, whose ids the corpus map names.

Every required and acceptable reference must map to a corpus id at the level, or nothing is written (beir-unmapped). A
forbidden reference that maps to nothing, or to a corpus id the query's qrels hold (a document's own earlier version, at
document level), is left out and counted, and so is a query with no required or acceptable reference (BEIR has no
qrels to score it on).
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

from ..corpus import CorpusMap
from ..packs import Pack, as_date
from ..refusals import Refusal
from ..workspace import dumps_jsonl


def write(cases: Sequence[Mapping], *, split: str, level: str, corpus: CorpusMap, status: Mapping | None,
          pack: Pack) -> tuple[dict[str, bytes], Counter]:
    folder = f"beir/{level}"
    queries, qrels, barred = [], [], []
    unmapped = 0
    skipped: Counter = Counter()
    for case in cases:
        if case["kind"] != "retrieval":
            continue
        evidence = (case.get("expected") or {}).get("evidence") or {}
        as_of = as_date(case.get("as_of"))
        scores: dict[str, int] = {}
        before = unmapped
        for role, score in (("required", 2), ("acceptable", 1)):
            for ref in evidence.get(role) or []:
                corpus_id = corpus.at_level(ref, level, pack=pack, status=status, as_of=as_of)
                if corpus_id is None:
                    unmapped += 1
                else:
                    scores[corpus_id] = max(scores.get(corpus_id, 0), score)
        if not scores and unmapped == before:
            skipped[f"{folder}: queries with no required or acceptable ref"] += 1
            continue
        for ref in evidence.get("forbidden") or []:
            corpus_id = corpus.at_level(ref, level, pack=pack, status=status, as_of=as_of)
            if corpus_id is None:
                skipped[f"{folder}: forbidden refs without a corpus id"] += 1
            elif corpus_id in scores:
                skipped[f"{folder}: forbidden refs whose corpus id the qrels hold"] += 1
            elif (case["case_id"], corpus_id) not in barred:
                barred.append((case["case_id"], corpus_id))
        queries.append({"_id": case["case_id"], "text": case["question"]})
        qrels += [(case["case_id"], corpus_id, score) for corpus_id, score in sorted(scores.items())]
    if unmapped:
        raise Refusal("beir-unmapped", n=unmapped, level=level)
    if not queries:
        raise Refusal("bad-input", name="--format beir", problem=f"{split} holds no retrieval case: draft some, or derive "
                                                                 "them from the qa cases with a target's derive_from: qa")
    return {f"{folder}/queries.jsonl": dumps_jsonl(queries),
            f"{folder}/qrels/{split}.tsv": ("query-id\tcorpus-id\tscore\n" + "".join(
                f"{query}\t{corpus_id}\t{score}\n" for query, corpus_id, score in qrels)).encode("utf-8"),
            f"{folder}/forbidden.tsv": ("query-id\tcorpus-id\n" + "".join(
                f"{query}\t{corpus_id}\n" for query, corpus_id in sorted(barred))).encode("utf-8")}, skipped
