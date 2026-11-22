"""rag-eval: a split's qa cases as the NVIDIA RAG Blueprint's evaluation reads them, which scores answers with RAGAS
rather than ranking: train.json, a JSON array of {id, question, answer, is_impossible, contexts}, the ids 0…n−1 in
case-id order, and id_map.json, which turns them back into case ids. The team supplies corpus/, the files the
contexts name.

The Blueprint's scripts/eval/evaluate_rag.py reads question, answer (the judge's reference) and id; contexts and
is_impossible follow its conversion guide, for runners that read them. `answer` is the reference answer, so a case
without one is left out and counted; `is_impossible` says the agent should abstain; each context names the file of a
required reference's document, as the corpus map names it, and a reference whose document has no file name there is
left out and counted. Both files are ASCII, every other character escaped: the driver opens train.json in the
system's encoding.
"""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence

from ..corpus import CorpusMap
from ..packs import Pack, RefError
from ..refusals import Refusal


def _ascii_json(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, indent=1) + "\n").encode("ascii")


def write(cases: Sequence[Mapping], *, corpus: CorpusMap | None, pack: Pack) -> tuple[dict[str, bytes], Counter]:
    rows, ids = [], {}
    skipped: Counter = Counter()
    for case in cases:
        if case["kind"] != "qa":
            continue
        expected = case.get("expected") or {}
        if not expected.get("reference_answer"):
            skipped["rag-eval: qa cases without a reference answer"] += 1
            continue
        contexts: list[dict] = []
        for ref in (expected.get("evidence") or {}).get("required") or []:
            try:
                row = corpus.by_ref(pack.parse_ref(ref).doc) if corpus is not None else None
            except RefError:
                row = None
            if row is None or not row.name:
                skipped["rag-eval: required refs whose document the corpus map names no file for"] += 1
            elif {"filename": row.name} not in contexts:
                contexts.append({"filename": row.name})
        ids[str(len(rows))] = case["case_id"]
        rows.append({"id": len(rows), "question": case["question"], "answer": expected["reference_answer"],
                     "is_impossible": expected.get("behavior") == "abstain", "contexts": contexts})
    if not rows:
        raise Refusal("bad-input", name="--format rag-eval", problem="no qa case in the split has a reference answer: "
                                                                    "rag-eval grades answers against them")
    return {"rag-eval/train.json": _ascii_json(rows), "rag-eval/id_map.json": _ascii_json(ids)}, skipped
