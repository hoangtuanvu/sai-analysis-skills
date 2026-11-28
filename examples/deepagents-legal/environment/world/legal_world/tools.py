"""The world's four tools, as plain functions over a corpus. Problems are planted in them on purpose (README.md)."""

from __future__ import annotations

import re
from datetime import date

from legal_world.corpus import Corpus
from legal_world.search import snippet
from legal_world.text import tokens

MAX_K = 50
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class WorldError(Exception):
    """A refusal; its message is the whole answer the model reads."""


def search_law(corpus: Corpus, query: str, k: int = 10) -> list[dict]:
    if not tokens(query):
        raise WorldError("empty query")
    if k < 1:
        raise WorldError("k must be at least 1")
    hits = corpus.index.search(query, min(k, MAX_K))
    return [
        {
            "id": article.id,
            "doc_id": corpus.act(article.id.split("#")[0]).doc_id,
            "score": round(score, 3),
            "snippet": snippet(article),
        }
        for article, score in hits
    ]


def get_provision(corpus: Corpus, provision_id: str) -> dict:
    provision = corpus.provision(provision_id)
    if provision is None:
        raise WorldError("not found")
    return {"id": provision.id, "level": provision.level, "text": provision.text}


def get_document(corpus: Corpus, doc_id: str) -> dict:
    act = corpus.document(doc_id)
    if act is None:
        raise WorldError("document not found")
    return {"doc_id": act.doc_id, "ref": act.ref, "title": act.title, "text": act.text}


def check_validity(corpus: Corpus, ref: str, as_of: str) -> dict:
    ref = ref.strip().split("#")[0]
    if not ref:
        raise WorldError("empty ref")
    day = as_of.strip()
    try:
        if not DATE.match(day):
            raise ValueError(day)
        as_date = date.fromisoformat(day)
    except ValueError:
        raise WorldError("invalid as_of") from None
    act = corpus.act(ref)
    if act is None:
        return {
            "ref": ref,
            "as_of": day,
            "status": "unknown",
            "version": None,
            "effective_from": None,
            "effective_to": None,
            "replaced_by": None,
            "amended_on": None,
        }
    return {"ref": act.ref, "as_of": day, **act.validity(as_date)}
