"""langfuse: a split as a Langfuse dataset, for experiments in the team's own Langfuse: dataset.json, the body of a
create-dataset request; items.jsonl, one create-dataset-item request per case; and items.csv for the UI's import.

An item's id is "<label's slug>-<release>-<case_id>", at most LANGFUSE_ID_MAX characters (the slug is cut first, then
a long case id gives way to its hash), so uploading a release again updates its items instead of adding new ones. An
item's input is what the agent is asked (a qa case's question, a conversation's mode and messages, a retrieval case's
query) with the documents it carries; its expected output, what the case expects. sourceTraceId links an item to the trace
its question came from, only when the target's words are the user's as logged and the trace's id isn't hashed (an id
the masker found personal data in is stored as h-…).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence

from ..limits import LANGFUSE_ID_MAX
from ..workspace import dumps_json, dumps_jsonl
from .chat import _attachments, messages, metadata


def slug(text: str) -> str:
    """Marks stripped, đ as d, lowercase, every run of other characters one "-", trimmed."""
    plain = "".join(char for char in unicodedata.normalize("NFKD", text.replace("đ", "d").replace("Đ", "D"))
                    if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-")


def item_id(label_slug: str, release: str, case_id: str) -> str:
    tail = f"-{release}-{case_id}"
    if len(tail) > LANGFUSE_ID_MAX // 2:            # a long case id keeps its start and its hash
        digest = hashlib.sha256(case_id.encode("utf-8")).hexdigest()[:12]
        tail = f"-{release}-{case_id[:LANGFUSE_ID_MAX // 2 - len(release) - 15]}-{digest}"
    return label_slug[:LANGFUSE_ID_MAX - len(tail)].rstrip("-") + tail


def _documents(case: Mapping) -> list[dict]:
    found = list(case.get("documents") or [])
    for turn in (case.get("input") or {}).get("turns") or []:
        found += turn["user"].get("documents") or []
    return _attachments(found)


def source_trace(case: Mapping) -> str | None:
    """The trace the case's target words come from, as logged; None for written words or a hashed trace id."""
    if case.get("kind") == "conversation":
        given = case.get("input") or {}
        target = next((turn["user"] for turn in given.get("turns") or [] if turn["n"] == given.get("target_turn")), {})
        if target.get("origin") != "log":
            return None
        trace = next((source.get("trace") for source in case.get("sources") or []
                      if source.get("candidate") == target.get("source") and source.get("turn") == given["target_turn"]),
                     None)
    else:
        if case.get("origin") != "log" or case.get("rewritten"):
            return None
        trace = next((source.get("trace") for source in case.get("sources") or [] if source.get("trace")), None)
    return trace if trace and not trace.startswith("h-") else None


def _input(case: Mapping) -> dict:
    documents = _documents(case)
    if case["kind"] == "retrieval":
        return {"query": case["question"]}
    found = {"mode": case["input"]["mode"],               # live: a runner plays the user turns, one at a time
             "messages": [{key: value for key, value in message.items() if key != "attachments"}
                          for message in messages(case)]} if case["kind"] == "conversation" else \
        {"question": case["question"]}
    return {**found, **({"documents": documents} if documents else {})}


def _expected(case: Mapping) -> dict:
    expected = case.get("expected") or {}
    return {"behavior": expected.get("behavior"), "premise": expected.get("premise"),
            "reference_answer": expected.get("reference_answer"), "evidence": expected.get("evidence") or {},
            "rubric": expected.get("rubric") or [], "checks": expected.get("checks") or []}


def write(cases: Sequence[Mapping], *, label: str, release: str, split: str, content_sha: str, purpose: str,
          engine: str, pack: Mapping) -> tuple[dict[str, bytes], Counter]:
    named = slug(label) or "set"                # Langfuse refuses "//" in a dataset name; an id needs a start
    name = f"eval-sets/{named}/{release}/{split}"
    dataset = {"name": name, "description": purpose,
               "metadata": {"engine": engine, "pack": pack, "release": release, "split": split,
                            "content_sha": content_sha}}
    items = []
    for case in cases:
        about = {key: value for key, value in metadata(case, release).items() if key != "expected"}
        item = {"datasetName": name, "id": item_id(named, release, case["case_id"]), "input": _input(case),
                "expectedOutput": _expected(case), "metadata": about, "status": "ACTIVE"}
        if trace := source_trace(case):
            item["sourceTraceId"] = trace
        items.append(item)
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["input", "expected_output", "metadata"])
    for item in items:
        writer.writerow([json.dumps(item[key], ensure_ascii=False, sort_keys=True)
                         for key in ("input", "expectedOutput", "metadata")])
    return {"langfuse/dataset.json": dumps_json(dataset), "langfuse/items.jsonl": dumps_jsonl(items),
            "langfuse/items.csv": table.getvalue().encode("utf-8")}, Counter()
