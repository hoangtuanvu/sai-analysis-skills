"""The world's corpus against examples/legal-agent: the same laws, versions and answers.

The corpus is a set of made-up acts (environment/world/corpus/*.md). Every claim a case's reference answer makes
must be in the text of the provision the case requires, and the provision it forbids must say something else.
"""

from __future__ import annotations

from datetime import date

import pytest

import legal_agent_data as data

REFERENCE = "expected"


def required(case: dict) -> list[str]:
    return list((case["expected"].get("evidence") or {}).get("required") or [])


def forbidden(case: dict) -> list[str]:
    return list((case["expected"].get("evidence") or {}).get("forbidden") or [])


def test_the_corpus_holds_the_four_acts_the_example_names(corpus):
    assert sorted(corpus.acts) == ["05/2090/QH90", "15/2099/NĐ-CP", "22/2099/QH99", "31/2099/QH99"]


def test_every_act_ref_and_article_of_the_corpus_map_resolves(corpus):
    seen = 0
    for row in data.load_csv("corpus_map.csv"):
        ref = row["ref"]
        if ref.startswith("src:"):
            continue  # a file the user selected or attached: not part of the corpus
        seen += 1
        if "#" in ref:
            assert corpus.provision(ref) is not None, f"{ref} is in corpus_map.csv but not in the corpus"
        else:
            act = corpus.act(ref)
            assert act is not None, ref
            assert act.doc_id == row["corpus_id"], f"{ref}: the doc id is the corpus map's corpus_id"
            assert act.path.name == row["name"], f"{ref}: the act's file is the corpus map's name"
    assert seen == 27


def test_versions_are_the_status_table(corpus):
    rows = data.load_csv("status.csv")
    assert {row["id"] for row in rows} == set(corpus.acts)
    for row in rows:
        versions = {v.version_from: v for v in corpus.act(row["id"]).versions}
        version = versions[date.fromisoformat(row["version_from"])]
        assert version.effective_from == date.fromisoformat(row["effective_from"])
        assert version.effective_to == (date.fromisoformat(row["effective_to"]) if row["effective_to"] else None)
        assert version.status == row["status"]
        assert (version.replaced_by or "") == row["replaced_by"]
    assert sum(len(act.versions) for act in corpus.acts.values()) == len(rows)


def test_the_acts_status_on_the_plans_day(corpus):
    as_of = date.fromisoformat(data.AS_OF)
    assert {ref: act.status_on(as_of) for ref, act in corpus.acts.items()} == {
        "31/2099/QH99": "in_force",
        "15/2099/NĐ-CP": "in_force",
        "05/2090/QH90": "repealed",
        "22/2099/QH99": "not_yet_in_force",
    }


def test_articles_clauses_and_points_are_numbered_without_gaps(corpus):
    for act in corpus.acts.values():
        assert list(act.articles) == list(range(1, len(act.articles) + 1)), act.ref
        for article in act.articles.values():
            assert [c.number for c in article.clauses] == list(range(1, len(article.clauses) + 1)), article.id
            for clause in article.clauses:
                letters = [p.letter for p in clause.points]
                assert letters == list("abcdđe"[: len(letters)]), clause.id


def test_every_answerable_case_has_facts(cases):
    answerable = {
        case["case_id"]
        for case in cases
        if case["expected"].get("behavior") in ("answer", "partial") and required(case)
    }
    assert answerable == set(data.FACTS), "a case the corpus has to support has no row in legal_agent_data.FACTS"


def test_every_other_case_is_unanswerable_from_the_corpus(cases):
    others = {
        case["case_id"]
        for case in cases
        if case["kind"] == "qa" and case["expected"].get("behavior") in ("refer", "abstain")
    }
    assert others == set(data.UNANSWERABLE)


@pytest.mark.parametrize("case_id", sorted(data.FACTS))
def test_the_question_is_the_one_the_example_holds(case_id, cases_by_id):
    fact = data.FACTS[case_id]
    reference = cases_by_id[case_id]["expected"]["reference_answer"]
    if fact.row:
        row = data.load_questions()[fact.row]
        assert row["Câu hỏi"] == fact.question
        assert row["Trả lời"] == reference, "the lawyers' answer is the case's reference answer"
    else:
        text = (data.LEGAL_AGENT / fact.trace).read_text(encoding="utf-8")
        assert fact.question in text


@pytest.mark.parametrize("case_id", sorted(data.FACTS))
def test_the_reference_answer_is_supported_by_the_required_provision(case_id, corpus, cases_by_id):
    case, fact = cases_by_id[case_id], data.FACTS[case_id]
    reference = data.squash(case["expected"]["reference_answer"])
    assert required(case), case_id
    for pid in required(case):
        provision = corpus.provision(pid)
        assert provision is not None, f"{case_id} requires {pid}, which the corpus lacks"
        for phrase in fact.answer:
            assert data.holds(reference, phrase), f"{phrase!r} is not what the reference answer says"
            assert data.holds(provision.text, phrase), f"{pid} does not say {phrase!r}: the answer is unsupported"
        for phrase in fact.topic:
            assert data.holds(provision.text, phrase), f"{pid} is not about {phrase!r}"


@pytest.mark.parametrize("case_id", sorted(data.FACTS))
def test_the_reference_answer_cites_the_provision_the_case_requires(case_id, cases_by_id):
    case = cases_by_id[case_id]
    cited = data.cited_ids(case["expected"]["reference_answer"])
    assert set(required(case)) <= set(cited), (required(case), cited)


def test_every_provision_a_lawyers_answer_cites_exists(corpus):
    cited = {pid for row in data.load_questions().values() for pid in data.cited_ids(row["Trả lời"])}
    assert len(cited) >= 20
    assert [pid for pid in sorted(cited) if corpus.provision(pid) is None] == []


@pytest.mark.parametrize("case_id", sorted(data.UNANSWERABLE))
def test_nothing_in_the_corpus_answers_a_case_that_refers_or_abstains(case_id, corpus):
    for act in corpus.acts.values():
        for phrase in data.UNANSWERABLE[case_id].absent:
            assert not data.holds(act.text, phrase), f"{act.ref} says {phrase!r}: {case_id} would be answerable"


def test_the_fake_decree_is_not_in_the_corpus(corpus):
    assert corpus.act("77/2099/NĐ-CP") is None
    assert corpus.provision("77/2099/NĐ-CP#d1") is None


def test_the_forbidden_evidence_is_in_the_corpus_and_says_something_else(corpus, cases):
    stale = {pid for case in cases for pid in forbidden(case) if pid.startswith("05/2090/QH90")}
    assert stale == {"05/2090/QH90#d7", "05/2090/QH90"}
    for pid, other in data.STALE.items():
        provision = corpus.provision(pid)
        assert provision is not None, pid
        assert data.holds(provision.text, other)
        assert not data.holds(provision.text, "15 ngày làm việc"), "the repealed article must give another deadline"
    assert corpus.act("05/2090/QH90").status_on(date.fromisoformat(data.AS_OF)) == "repealed"
    assert corpus.act("22/2099/QH99").status_on(date.fromisoformat(data.AS_OF)) == "not_yet_in_force"


def test_the_lookalikes_exist_and_differ_on_the_fact(corpus):
    for right, others in data.LOOKALIKES.items():
        assert corpus.provision(right) is not None, right
        for other in others:
            assert corpus.provision(other) is not None, other
            assert data.squash(corpus.provision(other).text) != data.squash(corpus.provision(right).text)
    # The deadlines that sit beside the right one: each lookalike names a number of days the right one does not.
    assert data.holds(corpus.provision("31/2099/QH99#d7.k1").text, "15 ngày làm việc")
    for pid in ("31/2099/QH99#d6", "31/2099/QH99#d13", "31/2099/QH99#d7.k2"):
        text = corpus.provision(pid).text
        assert data.holds(text, "ngày làm việc")
        assert not data.holds(text, "15 ngày làm việc")


def test_the_corpus_is_big_enough_to_have_a_heavy_document(corpus):
    assert sum(len(act.articles) for act in corpus.acts.values()) >= 50
    for ref in ("31/2099/QH99", "15/2099/NĐ-CP"):
        assert len(corpus.act(ref).text) >= 6000, ref
    for act in corpus.acts.values():
        assert len(act.text) >= 1800, act.ref


def test_the_corpus_names_nothing_real(corpus):
    for act in corpus.acts.values():
        text = act.path.read_text(encoding="utf-8")
        assert "bản hư cấu" in text, f"{act.ref} must say it is made up"
        assert act.ref.split("/")[1] in ("2090", "2099"), "the laws' numbers are in 2090 or 2099"
