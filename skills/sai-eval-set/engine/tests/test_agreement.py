"""Agreement between two labellers: Cohen's κ, its cluster-bootstrap interval, and the article-level Jaccard of two
evidence sets. The vectors are synthetic; the reference values were computed with the reference implementation when the
plan was written."""

import time

import pytest
from sai_evalset.agreement import Interval, article_jaccard, kappa, kappa_interval
from sai_evalset.packs import get_pack

V1A = ["answer"] * 8 + ["partial"] * 3 + ["abstain"] * 3 + ["clarify"] * 2 + ["refuse"] * 2 + ["refer"] * 2
V1B = ["answer"] * 7 + ["partial"] * 3 + ["answer"] + ["abstain"] * 2 + ["clarify"] * 3 + ["refuse"] * 2 + ["refer",
                                                                                                          "abstain"]
C1 = [f"c{i // 2:02d}" for i in range(20)]
PREMISE_A = ["ok"] * 12 + ["false"] * 4 + ["outdated"] * 4
PREMISE_B = ["ok"] * 11 + ["false"] * 4 + ["ok"] + ["outdated"] * 3 + ["ok"]


def test_kappa_matches_the_reference():
    assert kappa(V1A, V1B) == pytest.approx(0.738562091503268, abs=1e-12)
    assert kappa(PREMISE_A, PREMISE_B) == pytest.approx(0.7222222222222222, abs=1e-12)


def test_kappa_undefined_and_perfect():
    assert kappa(["answer"] * 6, ["answer"] * 6) is None
    assert kappa([], []) is None
    assert kappa(["answer", "abstain"] * 2, ["answer", "abstain"] * 2) == 1.0


def test_interval_near_the_reference():
    found = kappa_interval(V1A, V1B, C1, seed="7:kappa")
    assert found.estimate == kappa(V1A, V1B) and found.resamples == 10_000
    assert found.low == pytest.approx(0.5024875621890548, abs=0.02)
    assert found.high == pytest.approx(0.924812030075188, abs=0.02)


def test_interval_is_seeded():
    one, two = (kappa_interval(V1A, V1B, C1, seed="7:kappa", resamples=2000) for _ in range(2))
    other = kappa_interval(V1A, V1B, C1, seed="8:kappa", resamples=2000)
    assert one == two and (one.low, one.high) != (other.low, other.high)


def test_interval_with_one_cluster_is_withheld():
    found = kappa_interval(V1A, V1B, ["c00"] * len(V1A), seed="7:kappa")
    assert isinstance(found, Interval) and (found.low, found.high) == (None, None)
    assert found.estimate == kappa(V1A, V1B)


def test_interval_with_too_many_undefined_resamples_is_withheld():
    a = ["answer"] * 19 + ["abstain"]                         # nearly every resample sees one label only
    found = kappa_interval(a, list(a), [f"c{i:02d}" for i in range(20)], seed="7:kappa", resamples=1000)
    assert found.dropped > 50 and (found.low, found.high) == (None, None)


def test_misaligned_lists_raise():
    with pytest.raises(ValueError):
        kappa(["answer"], ["answer", "abstain"])
    with pytest.raises(ValueError):
        kappa_interval(V1A, V1B, C1[:-1], seed="7:kappa")


def test_interval_is_fast():
    a = (["answer", "partial", "abstain", "refuse"] * 50)
    b = a[:150] + (["partial", "answer", "abstain", "refer"] * 13)[:50]
    clusters = [f"c{i // 2:03d}" for i in range(200)]
    started = time.perf_counter()
    found = kappa_interval(a, b, clusters, seed="7:kappa")
    assert time.perf_counter() - started < 2.0 and found.low is not None


def test_article_jaccard():
    key = get_pack("vn-legal").cluster_key
    assert article_jaccard(["31/2099/QH99#d7.k1", "15/2099/NĐ-CP#d5.k2.a"],
                           ["31/2099/QH99#d7.k2", "15/2099/NĐ-CP#d6"], key) == pytest.approx(1 / 3)
    assert article_jaccard([], [], key) == 1.0
