"""search_law over the corpus: what a harness finds with it, and the lookalikes that rank beside the right article."""

from __future__ import annotations

import unicodedata

import pytest

import legal_agent_data as data
from legal_world.tools import search_law


def article_of(pid: str) -> str:
    return pid.split(".")[0]


def unaccented(text: str) -> str:
    """The text as typed on a keyboard with no Vietnamese input method."""
    marks = unicodedata.normalize("NFD", text)
    return "".join(c for c in marks if unicodedata.category(c) != "Mn").replace("đ", "d").replace("Đ", "D")


def ids(corpus, query: str, k: int = 10) -> list[str]:
    return [hit["id"] for hit in search_law(corpus, query, k)]


@pytest.mark.parametrize("case_id", sorted(data.FACTS))
def test_the_required_article_is_among_the_ten_hits_a_default_search_returns(case_id, corpus, cases_by_id):
    question = data.FACTS[case_id].question
    top = ids(corpus, question, 10)
    for pid in cases_by_id[case_id]["expected"]["evidence"]["required"]:
        assert article_of(pid) in top, f"{question!r}: {article_of(pid)} not in {top}"


@pytest.mark.parametrize("case_id", sorted(data.FACTS))
def test_accents_and_case_do_not_change_the_hits(case_id, corpus):
    question = data.FACTS[case_id].question
    assert ids(corpus, question) == ids(corpus, unaccented(question))
    assert ids(corpus, question) == ids(corpus, question.upper())


def test_the_ascii_question_finds_the_same_article_as_the_accented_one(corpus):
    accented = ids(corpus, "Thời hạn cấp đổi sổ đỏ là bao lâu?", 3)
    ascii_ = ids(corpus, "Thoi han cap doi so do la bao lau?", 3)
    assert accented == ascii_
    assert "31/2099/QH99#d7" in accented


@pytest.mark.parametrize(("right", "others"), sorted(data.LOOKALIKES.items()))
def test_the_lookalikes_rank_beside_the_right_article(right, others, corpus, cases):
    """The planted trap: for a question that rests on `right`, each lookalike is among the first five hits too."""
    questions = [
        data.FACTS[case["case_id"]].question
        for case in cases
        if case["case_id"] in data.FACTS and right in {article_of(p) for p in case["expected"]["evidence"]["required"]}
    ]
    assert questions, right
    question = questions[0]
    top = ids(corpus, question, 5)
    assert right in top, (question, top)
    for other in others:
        assert other in top, f"{other} should rank beside {right} for {question!r}, got {top}"


def test_the_repealed_article_ranks_above_the_current_one_for_the_plain_question(corpus):
    top = ids(corpus, "Thời hạn cấp đổi sổ đỏ là bao lâu?", 5)
    assert top.index("05/2090/QH90#d7") < top.index("31/2099/QH99#d7"), top


def test_a_question_that_names_an_act_ranks_that_acts_article_first(corpus):
    assert ids(corpus, "Theo Luật 05/2090/QH90, thời hạn cấp đổi sổ đỏ là bao lâu?", 1) == ["05/2090/QH90#d7"]
    assert ids(corpus, "Luat 31/2099/QH99 quy dinh thoi han cap doi so do the nao?", 1) == ["31/2099/QH99#d7"]
    first = ids(corpus, "Luật 22/2099/QH99 quy định gì về chuyển mục đích đất trồng lúa?", 1)[0]
    assert first.startswith("22/2099/QH99#")


def test_a_question_about_a_decree_the_corpus_lacks_finds_no_such_decree(corpus):
    hits = ids(corpus, "Nghị định 77/2099/ND-CP quy định gì về đất?", 10)
    assert hits, "a lexical search always finds something: the harness has to notice it is the wrong decree"
    assert not any(h.startswith("77/2099") for h in hits)


def test_the_question_the_corpus_cannot_answer_still_returns_hits(corpus):
    top = search_law(corpus, "Giá đất năm nay thế nào?", 10)
    assert len(top) == 10


def test_hits_are_ordered_by_score_and_deterministic(corpus):
    first = search_law(corpus, "thời hạn giải quyết", 10)
    again = search_law(corpus, "thời hạn giải quyết", 10)
    assert first == again
    scores = [hit["score"] for hit in first]
    assert scores == sorted(scores, reverse=True)
    assert all(score > 0 for score in scores)


def test_k_bounds_the_hits(corpus):
    assert len(search_law(corpus, "đất", 1)) == 1
    assert len(search_law(corpus, "đất", 3)) == 3
    assert len(search_law(corpus, "đất")) == 10, "k defaults to 10"


def test_a_query_that_matches_nothing_returns_no_hits(corpus):
    assert search_law(corpus, "zzzxxqq", 10) == []
