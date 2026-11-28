"""The four tools of the world, called in-process on the corpus: what each returns, and what each refuses."""

from __future__ import annotations

import pytest

import legal_agent_data as data
from legal_world.tools import WorldError, check_validity, get_document, get_provision, search_law


def squashed(text: str) -> str:
    return data.squash(text)


# --- search_law -------------------------------------------------------------------------------------------------


def test_a_hit_has_an_id_a_document_a_score_and_a_snippet_and_nothing_else(corpus):
    hits = search_law(corpus, "thời hạn cấp đổi giấy chứng nhận", 3)
    assert len(hits) == 3
    for hit in hits:
        assert set(hit) == {"id", "doc_id", "score", "snippet"}
        assert hit["id"] == corpus.provision(hit["id"]).id
        assert hit["doc_id"] == corpus.act(hit["id"].split("#")[0]).doc_id
        assert isinstance(hit["score"], float)


def test_a_snippet_opens_with_the_whole_long_article_title_and_runs_long(corpus):
    top = {hit["id"]: hit for hit in search_law(corpus, "thời hạn cấp đổi giấy chứng nhận", 10)}
    hit = top["31/2099/QH99#d7"]
    title = corpus.provision("31/2099/QH99#d7").title
    assert len(title) >= 100, "a long title"
    assert hit["snippet"].startswith(title)
    assert 450 <= len(hit["snippet"]) <= 620, len(hit["snippet"])


def test_search_refuses_an_empty_query_and_a_k_below_one(corpus):
    for bad in ("", "   ", "?!"):
        with pytest.raises(WorldError) as error:
            search_law(corpus, bad, 10)
        assert "query" in str(error.value)
    with pytest.raises(WorldError) as error:
        search_law(corpus, "đất", 0)
    assert "k" in str(error.value)


# --- get_provision ----------------------------------------------------------------------------------------------


def test_an_article_comes_whole_with_its_title_and_every_clause(corpus):
    result = get_provision(corpus, "31/2099/QH99#d7")
    assert result["id"] == "31/2099/QH99#d7"
    assert result["level"] == "article"
    text = result["text"]
    assert text.startswith("Điều 7. Thời hạn")
    assert "15 ngày làm việc" in text and "giấy xác nhận mất" in text


def test_a_clause_comes_alone_under_its_article_title(corpus):
    result = get_provision(corpus, "31/2099/QH99#d7.k1")
    assert (result["id"], result["level"]) == ("31/2099/QH99#d7.k1", "clause")
    assert result["text"].startswith("Điều 7. Thời hạn")
    assert "15 ngày làm việc" in result["text"]
    assert "giấy xác nhận mất" not in result["text"], "clause 2 is not part of clause 1"


def test_a_point_comes_with_the_lead_in_of_its_clause_and_not_its_sister_points(corpus):
    result = get_provision(corpus, "15/2099/NĐ-CP#d5.k2.a")
    assert (result["id"], result["level"]) == ("15/2099/NĐ-CP#d5.k2.a", "point")
    text = squashed(result["text"])
    assert "đồng" in text, "the amount is in the lead-in of clause 2"
    assert "đèn tín hiệu giao thông" in text
    sister = squashed(get_provision(corpus, "15/2099/NĐ-CP#d5.k2.b")["text"])
    assert "đèn tín hiệu giao thông" not in sister
    assert "người điều khiển giao thông" in sister


def test_the_id_is_matched_without_regard_to_case_or_to_the_stroke_of_the_d(corpus):
    result = get_provision(corpus, "15/2099/ND-CP#D5.K2.A")
    assert result["id"] == "15/2099/NĐ-CP#d5.k2.a", "the result carries the canonical id"


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "Điều 7 khoản 1 Luật 31/2099/QH99",
        "31/2099/QH99",
        "31/2099/QH99#7",
        "31/2099/QH99#d99",
        "31/2099/QH99#d7.k9",
        "31/2099/QH99#d7.k1.a",
        "77/2099/NĐ-CP#d1",
        "31/2099/QH99 #d7",
        "31/2099/QH99#d7.k1@2099-04-01",
    ],
)
def test_a_bad_or_unknown_id_is_answered_with_a_bare_not_found(bad, corpus):
    with pytest.raises(WorldError) as error:
        get_provision(corpus, bad)
    assert str(error.value) == "not found"


# --- get_document -----------------------------------------------------------------------------------------------


def test_a_document_is_a_whole_act_and_many_times_a_clause(corpus):
    result = get_document(corpus, "doc-luat-31-2099-qh99")
    assert result["doc_id"] == "doc-luat-31-2099-qh99"
    assert result["ref"] == "31/2099/QH99"
    act = corpus.act("31/2099/QH99")
    for number in act.articles:
        assert f"Điều {number}. " in result["text"], f"article {number} is in the document"
    clause = get_provision(corpus, "31/2099/QH99#d7.k1")["text"]
    assert len(result["text"]) > 15 * len(clause)


def test_a_document_is_found_by_its_act_number_too(corpus):
    assert get_document(corpus, "15/2099/NĐ-CP")["doc_id"] == "doc-nghi-dinh-15-2099-nd-cp"
    assert get_document(corpus, "15/2099/ND-CP")["doc_id"] == "doc-nghi-dinh-15-2099-nd-cp"


def test_an_unknown_document_is_refused(corpus):
    for bad in ("", "doc-nothing", "77/2099/NĐ-CP"):
        with pytest.raises(WorldError) as error:
            get_document(corpus, bad)
        assert "document" in str(error.value)


# --- check_validity ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ref", "as_of", "status", "version", "effective_from", "effective_to", "replaced_by", "amended_on"),
    [
        ("31/2099/QH99", "2099-06-01", "in_force", "2099-04-01", "2099-04-01", None, None, None),
        ("31/2099/QH99", "2099-04-01", "in_force", "2099-04-01", "2099-04-01", None, None, None),
        ("31/2099/QH99", "2099-03-31", "in_force", "2099-01-01", "2099-01-01", "2099-04-01", None, "2099-04-01"),
        ("31/2099/QH99", "2098-12-31", "not_yet_in_force", None, "2099-01-01", None, None, None),
        ("05/2090/QH90", "2099-06-01", "repealed", "2090-01-01", "2090-07-01", "2099-01-01", "31/2099/QH99", None),
        ("05/2090/QH90", "2099-01-01", "repealed", "2090-01-01", "2090-07-01", "2099-01-01", "31/2099/QH99", None),
        ("05/2090/QH90", "2098-12-31", "in_force", "2090-01-01", "2090-07-01", "2099-01-01", None, None),
        ("15/2099/NĐ-CP", "2099-01-31", "not_yet_in_force", None, "2099-02-01", None, None, None),
        ("15/2099/NĐ-CP", "2099-02-01", "in_force", "2099-02-01", "2099-02-01", None, None, None),
        ("22/2099/QH99", "2099-06-01", "not_yet_in_force", None, "2100-01-01", None, None, None),
        ("22/2099/QH99", "2100-01-01", "in_force", "2100-01-01", "2100-01-01", None, None, None),
    ],
)
def test_validity_follows_the_status_table(
    corpus, ref, as_of, status, version, effective_from, effective_to, replaced_by, amended_on
):
    result = check_validity(corpus, ref, as_of)
    assert result == {
        "ref": ref,
        "as_of": as_of,
        "status": status,
        "version": version,
        "effective_from": effective_from,
        "effective_to": effective_to,
        "replaced_by": replaced_by,
        "amended_on": amended_on,
    }


def test_validity_of_a_provision_is_that_of_its_act(corpus):
    assert check_validity(corpus, "05/2090/QH90#d7", "2099-06-01")["status"] == "repealed"
    assert check_validity(corpus, "31/2099/QH99#d7.k1", "2099-06-01")["ref"] == "31/2099/QH99"


def test_validity_does_not_mind_the_stroke_of_the_d(corpus):
    assert check_validity(corpus, "15/2099/ND-CP", "2099-06-01")["ref"] == "15/2099/NĐ-CP"


def test_an_act_the_corpus_lacks_is_unknown(corpus):
    result = check_validity(corpus, "77/2099/NĐ-CP", "2099-06-01")
    assert result["status"] == "unknown"
    assert result["ref"] == "77/2099/NĐ-CP"
    assert result["version"] is None and result["replaced_by"] is None


@pytest.mark.parametrize("bad", ["", "1/6/2099", "01/06/2099", "2099-6-1", "2099-13-01", "2099-02-30", "June 2099", "20990601"])
def test_a_date_that_is_not_year_month_day_is_refused_without_saying_which_form_is_wanted(bad, corpus):
    with pytest.raises(WorldError) as error:
        check_validity(corpus, "31/2099/QH99", bad)
    message = str(error.value)
    assert message == "invalid as_of"
    assert "YYYY" not in message and "-" not in message


def test_validity_refuses_an_empty_ref(corpus):
    with pytest.raises(WorldError):
        check_validity(corpus, "  ", "2099-06-01")
