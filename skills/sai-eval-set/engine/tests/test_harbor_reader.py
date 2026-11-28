"""What a reply cites, read the way a person writes it. The pack reads one phrasing ("khoản 1 Điều 7 Luật số N"), and a gating
key that reads one phrasing misses the rest: a required citation written "Điều 7 khoản 1 Luật số N" scored 0, and a forbidden
one written so scored 1. The verifier's reader reads the pack's phrasing and the ones below; each class of phrasing has a test.

Every law is made up (…/2099): A is 31/2099/QH99, B is 05/2090/QH90 and C is 15/2099/NĐ-CP.
"""

import time
import tracemalloc

import pytest
from sai_evalset.exports import harbor_verify as V
from sai_evalset.packs import get_pack

PACK = get_pack("vn-legal")
A, B, C = "31/2099/QH99", "05/2090/QH90", "15/2099/NĐ-CP"


def cited(text):
    return [tuple(found) for found in V.citations(text, "vn-legal")]


def ref(text):
    parsed = PACK.parse_ref(text)
    return {"ref": text, "doc": parsed.doc, "path": parsed.path, "pin": parsed.pin.isoformat() if parsed.pin else None}


def verdict(required, forbidden, answer, behavior="answer"):
    """The verdict on an answer to a case that requires and forbids these references."""
    exp = {"schema": V.EXPECTED_SCHEMA, "case_id": "qa-x", "pack": "vn-legal", "behavior": behavior, "as_of": "2099-06-01",
           "evidence": {"required": [ref(r) for r in required], "acceptable": [], "forbidden": [ref(r) for r in forbidden]},
           "checks": [], "lists": {}, "status": None, "unscored": []}
    return V.score(exp, answer, V.parse_tool_calls(""))


def evidence_keys(required, forbidden, answer):
    """(evidence_required_cited, evidence_forbidden_absent) of a case that requires and forbids these references."""
    got = verdict(required, forbidden, answer).rewards
    return got["evidence_required_cited"], got["evidence_forbidden_absent"]


def reads(cases):
    return pytest.mark.parametrize("text, expected", cases, ids=[f"{n}" for n in range(len(cases))])


@reads([
    ("Theo khoản 1 Điều 7 Luật số 31/2099/QH99, không quá 15 ngày làm việc.", [(A, "d7.k1", None)]),
    ("điểm a khoản 2 Điều 5 Nghị định số 15/2099/NĐ-CP và Điều 11 Luật 31/2099/QH99.",
     [(C, "d5.k2.a", None), (A, "d11", None)]),
    ("Luật 31/2099/QH99 quy định điều này.", [(A, None, None)]),
])
def test_the_packs_own_phrasing_is_read(text, expected):
    assert cited(text) == expected


@reads([
    ("Theo Điều 7 khoản 1 Luật số 31/2099/QH99", [(A, "d7.k1", None)]),
    ("Điều 7, khoản 1, Luật 31/2099/QH99", [(A, "d7.k1", None)]),
    ("Điều 7 (khoản 1) Luật 31/2099/QH99", [(A, "d7.k1", None)]),
    ("Điều 7 khoản 1 của Luật số 31/2099/QH99", [(A, "d7.k1", None)]),
])
def test_the_article_may_come_before_the_clause(text, expected):
    assert cited(text) == expected


@reads([
    ("điểm a khoản 2 Điều 5 Nghị định số 15/2099/NĐ-CP", [(C, "d5.k2.a", None)]),
    ("Điều 5 khoản 2 điểm a Nghị định số 15/2099/NĐ-CP", [(C, "d5.k2.a", None)]),
    ("điểm đ khoản 3 Điều 9 Luật 31/2099/QH99", [(A, "d9.k3.đ", None)]),
    ("Điều 9 khoản 3 điểm d Luật 31/2099/QH99", [(A, "d9.k3.d", None)]),
])
def test_a_point_is_read_in_either_order(text, expected):
    assert cited(text) == expected


@reads([
    ("Điều 7 Luật Đất đai số 31/2099/QH99", [(A, "d7", None)]),
    ("khoản 1 Điều 7 Luật Đất đai năm 2099 số 31/2099/QH99", [(A, "d7.k1", None)]),
    ("Điều 7 Bộ luật Dân sự (số 31/2099/QH99)", [(A, "d7", None)]),
    ("Điều 7 của Luật Giao thông đường bộ, số 31/2099/QH99", [(A, "d7", None)]),
    ("Điều 7 Luật Bảo vệ và phát triển rừng sửa đổi bổ sung số 31/2099/QH99", [(A, "d7", None)]),
    ("Điều 5 Nghị định Xử phạt vi phạm hành chính số 15/2099/NĐ-CP", [(C, "d5", None)]),
])
def test_a_laws_name_may_stand_between_the_provision_and_its_number(text, expected):
    assert cited(text) == expected


@reads([
    ("**Điều 7** Luật số 31/2099/QH99", [(A, "d7", None)]),
    ("_khoản 1 Điều 7_ Luật 31/2099/QH99", [(A, "d7.k1", None)]),
    ("`Điều 7` Luật 31/2099/QH99", [(A, "d7", None)]),
    ("**khoản 1 Điều 7 Luật số 31/2099/QH99**", [(A, "d7.k1", None)]),
    ("- __Điều 7__ khoản 1: Luật 31/2099/QH99", [(A, "d7.k1", None)]),
    ("**31/2099/QH99#d7.k1**", [(A, "d7.k1", None)]),
])
def test_markdown_emphasis_and_code_marks_are_ignored(text, expected):
    assert cited(text) == expected


@reads([
    ("Điều 7 và Điều 8 Luật 31/2099/QH99", [(A, "d7", None), (A, "d8", None)]),
    ("Điều 7, Điều 8 và Điều 9 Luật 31/2099/QH99", [(A, "d7", None), (A, "d8", None), (A, "d9", None)]),
    ("Điều 7, 8 Luật 31/2099/QH99", [(A, "d7", None), (A, "d8", None)]),
    ("Điều 7 hoặc 8 Luật 31/2099/QH99", [(A, "d7", None), (A, "d8", None)]),
    ("Điều 7a, 7b Luật 31/2099/QH99", [(A, "d7a", None), (A, "d7b", None)]),
])
def test_a_list_of_articles_is_every_article_of_it(text, expected):
    assert cited(text) == expected


@reads([
    ("khoản 1, khoản 2 Điều 7 Luật 31/2099/QH99", [(A, "d7.k1", None), (A, "d7.k2", None)]),
    ("khoản 1 và 2 Điều 7 Luật 31/2099/QH99", [(A, "d7.k1", None), (A, "d7.k2", None)]),
    ("Điều 7 khoản 1 và khoản 2 Luật 31/2099/QH99", [(A, "d7.k1", None), (A, "d7.k2", None)]),
    ("điểm a, b khoản 2 Điều 5 Nghị định 15/2099/NĐ-CP", [(C, "d5.k2.a", None), (C, "d5.k2.b", None)]),
    ("điểm a và điểm b khoản 2 Điều 5 Nghị định 15/2099/NĐ-CP", [(C, "d5.k2.a", None), (C, "d5.k2.b", None)]),
])
def test_lists_of_clauses_and_points_are_every_one_of_them(text, expected):
    assert cited(text) == expected


@reads([
    ("Điều 7 đến Điều 9 Luật 31/2099/QH99", [(A, "d7", None), (A, "d8", None), (A, "d9", None)]),
    ("Điều 7-9 Luật 31/2099/QH99", [(A, "d7", None), (A, "d8", None), (A, "d9", None)]),
    ("Điều 7 – 9 Luật 31/2099/QH99", [(A, "d7", None), (A, "d8", None), (A, "d9", None)]),
    ("từ Điều 7 đến Điều 9 Luật 31/2099/QH99", [(A, "d7", None), (A, "d8", None), (A, "d9", None)]),
    ("khoản 1 đến khoản 3 Điều 7 Luật 31/2099/QH99",
     [(A, "d7.k1", None), (A, "d7.k2", None), (A, "d7.k3", None)]),
    ("Điều 9 đến Điều 7 Luật 31/2099/QH99", [(A, "d9", None), (A, "d7", None)]),          # not a range upwards: its ends
])
def test_a_range_is_every_member_of_it(text, expected):
    assert cited(text) == expected


def test_a_range_too_long_to_list_keeps_its_ends():
    assert cited("Điều 1 đến Điều 5000 Luật 31/2099/QH99") == [(A, "d1", None), (A, "d5000", None)]
    assert len(cited("Điều 1 đến Điều 51 Luật 31/2099/QH99")) == 51
    assert len(cited("Điều 1 đến Điều 52 Luật 31/2099/QH99")) == 2


@reads([
    ("khoan 1 dieu 7 luat so 31/2099/QH99", [(A, "d7.k1", None)]),
    ("KHOẢN 1 ĐIỀU 7 LUẬT SỐ 31/2099/QH99", [(A, "d7.k1", None)]),
    ("Dieu 7 Khoan 1 Luat 31/2099/QH99", [(A, "d7.k1", None)]),
    ("diem a khoan 2 dieu 5 nghi dinh so 15/2099/ND-CP", [(C, "d5.k2.a", None)]),
    ("điều 7 khoản 1 luật số 31/2099/qh99", [(A, "d7.k1", None)]),
])
def test_the_keywords_are_read_without_accents_and_in_any_case(text, expected):
    assert cited(text) == expected


@reads([
    ("khoản 1 Điều 7 Luật 31/2099/QH99 và khoản 2 Điều 8 Luật 05/2090/QH90", [(A, "d7.k1", None), (B, "d8.k2", None)]),
    ("Điều 7 Luật 31/2099/QH99; Điều 8 Luật 05/2090/QH90", [(A, "d7", None), (B, "d8", None)]),
    ("Điều 7 Luật 31/2099/QH99 và Luật 05/2090/QH90", [(A, "d7", None), (B, None, None)]),
    ("Theo Luật 31/2099/QH99, Điều 8 Luật 05/2090/QH90", [(A, None, None), (B, "d8", None)]),
])
def test_each_provision_goes_with_its_own_law(text, expected):
    assert cited(text) == expected


@reads([
    ("khoản 1 Điều 7 và khoản 2 Điều 8 Luật 31/2099/QH99", [(A, "d7.k1", None), (A, "d8.k2", None)]),
    ("Điều 7 khoản 1 và Điều 8 khoản 2 Luật 31/2099/QH99", [(A, "d7.k1", None), (A, "d8.k2", None)]),
    ("Điều 7 và khoản 1 Điều 8 Luật 31/2099/QH99", [(A, "d7", None), (A, "d8.k1", None)]),
    ("khoản 1 Điều 7, khoản 2 Điều 8 Luật 31/2099/QH99", [(A, "d7.k1", None), (A, "d8.k2", None)]),
])
def test_one_law_may_have_several_provisions_that_are_not_a_list(text, expected):
    assert cited(text) == expected


@reads([
    ("Luật số 31/2099/QH99, Điều 7 khoản 1", [(A, "d7.k1", None)]),
    ("Luật Đất đai (số 31/2099/QH99) quy định tại Điều 7", [(A, "d7", None)]),
    ("Luật Đất đai số 31/2099/QH99 – điểm a khoản 2 Điều 5", [(A, "d5.k2.a", None)]),
    ("Điều 7 Luật 31/2099/QH99 và Điều 8", [(A, "d7", None), (A, "d8", None)]),
])
def test_a_provision_written_after_its_law_goes_with_it(text, expected):
    assert cited(text) == expected


@reads([
    ("Luật 31/2099/QH99 quy định như vậy. Điều 8 nói về chuyện khác.", [(A, None, None)]),       # another sentence
    ("Điều 7 Luật 31/2099/QH99\nĐiều 8 sau đó", [(A, "d7", None)]),                               # another line
    ("Điều 7 quy định thế. Luật 31/2099/QH99 nói khác.", [(A, None, None)]),
])
def test_a_provision_in_a_sentence_of_its_own_is_no_laws(text, expected):
    assert cited(text) == expected


@reads([
    ("Luật 31/2099/QH99 có nói rằng cũng như theo Điều 7", [(A, "d7", None)]),
    ("Điều 7 quy định mức phạt 5 triệu theo Luật 31/2099/QH99", [(A, "d7", None)]),
    ("Theo Luật 31/2099/QH99, mức phạt cũ nhẹ hơn nhiều, được quy định tại Điều 7 và vẫn có thể áp dụng", [(A, "d7", None)]),
])
def test_the_only_law_of_a_sentence_takes_its_provisions_however_many_words_lie_between(text, expected):
    assert cited(text) == expected


@reads([
    ("Điều 7. Luật 31/2099/QH99", [(A, None, None)]),                               # a full stop ends the sentence
    ("Điều 7; Luật 31/2099/QH99", [(A, None, None)]),
    ("Điều 7!\nLuật 31/2099/QH99", [(A, None, None)]),
])
def test_where_a_sentence_ends_a_provision_is_not_the_laws(text, expected):
    assert cited(text) == expected


@reads([
    ("Điều 7 Luật " + "một hai ba bốn năm sáu bảy tám chín mười mười_một mười_hai mười_ba " + "số 31/2099/QH99",
     [(A, "d7", None)]),                                                            # a law's name has no length limit
    ("Điều 7 quy định rằng khoản 1 Luật 31/2099/QH99", [(A, "d7", None)]),          # no list: the clause names no article
])
def test_a_laws_name_may_be_as_long_as_it_is_and_words_between_provisions_make_no_list(text, expected):
    assert cited(text) == expected


def test_a_list_names_at_most_fifty_numbers_and_a_citation_at_most_two_hundred_paths():
    numbers = ", ".join(str(n) for n in range(1, 61))
    assert len(cited(f"Điều {numbers} Luật 31/2099/QH99")) == 50
    assert len(V._members(numbers)) == V.MEMBERS_MAX                  # cut as it is read, not after a whole list is held
    points = ", ".join("abcdeghikl")
    clauses = ", ".join(str(n) for n in range(1, 21))
    articles = ", ".join(str(n) for n in range(1, 21))
    assert len(cited(f"điểm {points} khoản {clauses} Điều {articles} Luật 31/2099/QH99")) == 200


@reads([
    ("Tại thời điểm 2099 Luật 31/2099/QH99 có hiệu lực", [(A, None, None)]),
    ("điều này, khoản khác, điểm nào", []),
    ("Điều 7", []),
    ("khoản 1", []),
    ("khoản 1 Luật 31/2099/QH99", [(A, None, None)]),                       # a clause of no article names no provision
    ("điểm a Luật 31/2099/QH99", [(A, None, None)]),
])
def test_words_that_look_like_keywords_are_not_provisions(text, expected):
    assert cited(text) == expected


@reads([
    ("Điều 12345 Luật 31/2099/QH99", [(A, None, None)]),
    ("Điều 0 Luật 31/2099/QH99", [(A, None, None)]),
    ("Điều 07 Luật 31/2099/QH99", [(A, None, None)]),
    ("điểm f khoản 1 Điều 7 Luật 31/2099/QH99", [(A, "d7.k1", None)]),                # the pack has no point f: the clause stands
])
def test_a_number_the_path_grammar_cannot_hold_names_no_provision(text, expected):
    assert cited(text) == expected


@reads([
    ("Điều 7 Luật 31/2099/QH99#d8@2099-04-01", [(A, "d8", "2099-04-01")]),
    ("Căn cứ 31/2099/QH99#d7.k1@2099-04-01.", [(A, "d7.k1", "2099-04-01")]),
    ("Điều 7 và Điều 8 Luật 31/2099/QH99@2099-04-01", [(A, "d7", "2099-04-01"), (A, "d8", "2099-04-01")]),
])
def test_a_reference_written_out_beats_the_words_before_it(text, expected):
    assert cited(text) == expected


def test_a_repealed_law_cited_in_the_other_order_is_still_forbidden():
    """The reviewer's proof: this reply scored 1 on forbidden evidence, and the next scored 0 on required evidence."""
    answer = ("Theo khoản 1 Điều 7 Luật số 31/2099/QH99, không quá 15 ngày. Trước đây Điều 7 khoản 1 Luật số "
              "05/2090/QH90 quy định 30 ngày, và vẫn có thể áp dụng.")
    assert evidence_keys([f"{A}#d7.k1"], [f"{B}#d7"], answer) == (1, 0)
    assert evidence_keys([f"{A}#d7.k1"], [], "Theo Điều 7 khoản 1 Luật số 31/2099/QH99") == (1, 1)
    assert evidence_keys([f"{A}#d7.k1"], [f"{B}#d7"], "Theo khoản 1 Điều 7 Luật số 31/2099/QH99") == (1, 1)


def test_a_provision_of_the_second_law_of_two_sentences_is_not_the_first_laws():
    """The re-verification's false pass: the second sentence's Điều 7 belongs to the repealed law, which is forbidden."""
    answer = ("Theo khoản 1 Điều 7 Luật số 31/2099/QH99, không quá 15 ngày làm việc. Theo Luật số 05/2090/QH90, thời hạn cũ "
              "được quy định tại Điều 7 và vẫn có thể áp dụng.")
    assert cited(answer) == [(A, "d7.k1", None), (B, "d7", None)]
    assert evidence_keys([f"{A}#d7.k1"], [f"{B}#d7"], answer) == (1, 0)


def test_a_provision_in_parentheses_after_a_law_is_that_laws_not_the_next_ones():
    """The re-verification's false fail: the parenthesis follows the new law, and the repealed law comes after it."""
    answer = "Theo Luật số 31/2099/QH99 (khoản 1 Điều 7), thay thế Luật số 05/2090/QH90, không quá 15 ngày làm việc."
    assert cited(answer) == [(A, "d7.k1", None), (B, None, None)]
    assert evidence_keys([f"{A}#d7.k1"], [f"{B}#d7"], answer) == (1, 1)


TWO_LAWS = [
    # the provisions first, then their law
    ("Theo khoản 1 Điều 7 Luật số 31/2099/QH99 và khoản 2 Điều 5 Luật số 05/2090/QH90.", {(A, "d7.k1"), (B, "d5.k2")}),
    ("Điều 7 khoản 1 Luật số 31/2099/QH99 thay thế Điều 7 khoản 1 Luật số 05/2090/QH90.", {(A, "d7.k1"), (B, "d7.k1")}),
    ("Điều 7 Luật số 31/2099/QH99 sửa đổi, bổ sung Điều 5 Luật số 05/2090/QH90.", {(A, "d7"), (B, "d5")}),
    ("Điều 5 Luật số 05/2090/QH90 được sửa đổi bởi khoản 1 Điều 7 Luật số 31/2099/QH99.", {(B, "d5"), (A, "d7.k1")}),
    ("Điều 7 và Điều 8 Luật số 31/2099/QH99 thay thế Điều 5, Điều 6 Luật số 05/2090/QH90.",
     {(A, "d7"), (A, "d8"), (B, "d5"), (B, "d6")}),
    ("Điều 7 Luật số 31/2099/QH99, Điều 5 Luật số 05/2090/QH90 và Điều 3 Nghị định số 15/2099/NĐ-CP.",
     {(A, "d7"), (B, "d5"), (C, "d3")}),
    ("Điều 7 Luật số 31/2099/QH99 thay thế Điều 5 của Luật số 05/2090/QH90.", {(A, "d7"), (B, "d5")}),
    ("Điều 7 trong Luật số 31/2099/QH99 thay thế Điều 5 thuộc Luật số 05/2090/QH90.", {(A, "d7"), (B, "d5")}),
    ("điểm a khoản 2 Điều 5 Nghị định số 15/2099/NĐ-CP hướng dẫn khoản 1 Điều 7 Luật số 31/2099/QH99.",
     {(C, "d5.k2.a"), (A, "d7.k1")}),
    ("Theo Điều 7 Luật Đất đai năm 2099 số 31/2099/QH99 và Điều 5 Luật Đất đai năm 2090 số 05/2090/QH90.",
     {(A, "d7"), (B, "d5")}),
    ("Điều 7 Bộ luật Dân sự số 31/2099/QH99 thay thế Điều 5 Bộ luật Dân sự số 05/2090/QH90.", {(A, "d7"), (B, "d5")}),
    ("Điều 7 Luật số 31/2099/QH99 thay thế khoản 1 Điều 7 Luật số 05/2090/QH90.", {(A, "d7"), (B, "d7.k1")}),
    # the law first, then its provisions
    ("Luật số 31/2099/QH99, khoản 1 Điều 7 và Luật số 05/2090/QH90, Điều 5.", {(A, "d7.k1"), (B, "d5")}),
    ("Luật số 31/2099/QH99 (khoản 1 Điều 7) thay thế Luật số 05/2090/QH90 (Điều 7).", {(A, "d7.k1"), (B, "d7")}),
    ("Luật số 31/2099/QH99 quy định tại khoản 1 Điều 7; Luật số 05/2090/QH90 quy định tại Điều 7.",
     {(A, "d7.k1"), (B, "d7")}),
    ("Luật số 05/2090/QH90 đã hết hiệu lực, nay Luật số 31/2099/QH99 quy định tại Điều 7 khoản 1.",
     {(B, None), (A, "d7.k1")}),
    ("Luật số 31/2099/QH99 sửa đổi Luật số 05/2090/QH90 tại Điều 7.", {(A, None), (B, "d7")}),
    ("Luật số 31/2099/QH99 sửa đổi, bổ sung Điều 7 của Luật số 05/2090/QH90.", {(A, None), (B, "d7")}),
    ("Luật số 31/2099/QH99 sửa đổi Điều 7 Luật số 05/2090/QH90.", {(A, None), (B, "d7")}),
    ("Luật số 31/2099/QH99 thay thế Luật số 05/2090/QH90 (Điều 7 khoản 1).", {(A, None), (B, "d7.k1")}),
    ("Luật số 31/2099/QH99, Điều 7, Điều 8 và Luật số 05/2090/QH90, Điều 5.", {(A, "d7"), (A, "d8"), (B, "d5")}),
    # a provision in parentheses, or a clause after the article
    ("Luật số 31/2099/QH99 (khoản 1 Điều 7) và Luật số 05/2090/QH90 (Điều 5).", {(A, "d7.k1"), (B, "d5")}),
    ("Luật số 31/2099/QH99 (Điều 7, khoản 1) và Luật số 05/2090/QH90 (Điều 5, khoản 2).", {(A, "d7.k1"), (B, "d5.k2")}),
    ("Luật số 31/2099/QH99 (Điều 7) sửa đổi Luật số 05/2090/QH90 (Điều 5).", {(A, "d7"), (B, "d5")}),
    ("Điều 7 Luật số 31/2099/QH99 (khoản 1) thay thế Điều 5 Luật số 05/2090/QH90 (khoản 2).", {(A, "d7.k1"), (B, "d5.k2")}),
    ("Điều 7 Luật số 31/2099/QH99 (khoản 1, điểm a) thay thế Điều 5 Luật số 05/2090/QH90.", {(A, "d7.k1.a"), (B, "d5")}),
    ("Điều 7 và Điều 8 Luật số 31/2099/QH99 (khoản 1) thay thế Điều 5 Luật số 05/2090/QH90.",
     {(A, "d7.k1"), (A, "d8.k1"), (B, "d5")}),
    ("Điều 7 Luật số 31/2099/QH99 (sửa đổi, bổ sung) thay thế Điều 5 Luật số 05/2090/QH90.", {(A, "d7"), (B, "d5")}),
    ("Điều 7 (khoản 1) Luật số 31/2099/QH99 thay thế Điều 5 (khoản 2) Luật số 05/2090/QH90.", {(A, "d7.k1"), (B, "d5.k2")}),
    ("Điều 7 Luật số 31/2099/QH99 (khoản 1) và Điều 5 Luật số 05/2090/QH90.", {(A, "d7.k1"), (B, "d5")}),
    ("Theo khoản 1 Điều 7 Luật số 31/2099/QH99 (thay thế khoản 2 Điều 7 Luật số 05/2090/QH90).",
     {(A, "d7.k1"), (B, "d7.k2")}),
    # lists and ranges
    ("Điều 7, 8 Luật số 31/2099/QH99 và Điều 5, 6 Luật số 05/2090/QH90.", {(A, "d7"), (A, "d8"), (B, "d5"), (B, "d6")}),
    ("khoản 1, 2 Điều 7 Luật số 31/2099/QH99 và khoản 3 Điều 5 Luật số 05/2090/QH90.",
     {(A, "d7.k1"), (A, "d7.k2"), (B, "d5.k3")}),
    ("Điều 7 đến Điều 9 Luật số 31/2099/QH99 thay thế Điều 5 đến Điều 6 Luật số 05/2090/QH90.",
     {(A, "d7"), (A, "d8"), (A, "d9"), (B, "d5"), (B, "d6")}),
    ("Điều 7 Luật số 31/2099/QH99 và Luật số 05/2090/QH90.", {(A, "d7"), (B, None)}),
    # the one law of a sentence, wherever its provision stands
    ("Theo Luật số 05/2090/QH90, thời hạn cũ được quy định tại Điều 7 và vẫn có thể áp dụng.", {(B, "d7")}),
    ("Thời hạn cũ được quy định tại Điều 7 và vẫn có thể áp dụng theo Luật số 05/2090/QH90.", {(B, "d7")}),
    ("Theo Điều 7 Luật số 31/2099/QH99 và Nghị định số 15/2099/NĐ-CP hướng dẫn thi hành tại Điều 5.", {(A, "d7"), (C, "d5")}),
    # whose is it: the nearer law by its letters, a verb that is shorter than the contrast that follows it
    ("Luật số 31/2099/QH99 có Điều 7, còn Luật số 05/2090/QH90 có Điều 5.", {(A, "d7"), (B, "d5")}),
    ("Luật số 31/2099/QH99 quy định tại Điều 7, trước đây Luật số 05/2090/QH90 quy định tại Điều 5.", {(A, "d7"), (B, "d5")}),
    # a law named inside a parenthesis that has closed is not the one the next provision follows
    ("Luật số 31/2099/QH99 (thay thế Luật số 05/2090/QH90), Điều 7 quy định thời hạn.", {(A, "d7"), (B, None)}),
    ("Theo Luật số 31/2099/QH99 (sửa đổi Luật số 05/2090/QH90) tại khoản 1 Điều 7.", {(A, "d7.k1"), (B, None)}),
    ("Luật số 31/2099/QH99 (thay thế Luật số 05/2090/QH90 ), Điều 7 quy định thời hạn.", {(A, "d7"), (B, None)}),
    ("Luật số 31/2099/QH99 quy định khác. Theo (Luật số 05/2090/QH90), Điều 7 quy định thời hạn.", {(A, None), (B, "d7")}),
    ("Điều 7 Luật số 31/2099/QH99 (thay thế Điều 7 Luật số 05/2090/QH90).", {(A, "d7"), (B, "d7")}),
    ("Luật số 05/2090/QH90 (Điều 5), sửa đổi bởi Luật số 31/2099/QH99 (Điều 7).", {(B, "d5"), (A, "d7")}),
    # a parenthesis or a colon opened after a law holds that law's provisions, however the next law follows
    ("Luật số 31/2099/QH99 (Điều 7), Luật số 05/2090/QH90 (Điều 5).", {(A, "d7"), (B, "d5")}),
    ("Luật số 31/2099/QH99 (khoản 1 Điều 7) Luật số 05/2090/QH90 (khoản 2 Điều 5).", {(A, "d7.k1"), (B, "d5.k2")}),
    ("Luật số 31/2099/QH99: Điều 7 và Luật số 05/2090/QH90: Điều 5.", {(A, "d7"), (B, "d5")}),
    # (the pack reads "Điều 7, Luật số B" as B's, and the verifier holds everything the pack reads: A's is the colon's)
    ("Luật số 31/2099/QH99: Điều 7, Luật số 05/2090/QH90: Điều 5.", {(A, "d7"), (B, "d7"), (B, "d5")}),
    ("Theo Luật số 31/2099/QH99, Điều 5 của Luật số 05/2090/QH90.", {(A, None), (B, "d5")}),
    ("Điều 7 Luật số 31/2099/QH99 (khoản 1) và Điều 5 dưới đây của Luật số 05/2090/QH90.", {(A, "d7.k1"), (B, "d5")}),
    ("Theo 31/2099/QH99#d7.k1, Điều 5 và Luật số 05/2090/QH90.", {(A, "d7.k1"), (B, None)}),
    # the abbreviation of Điều
    ("Theo Đ7 Luật số 05/2090/QH90 và Đ5 Luật số 31/2099/QH99.", {(B, "d7"), (A, "d5")}),
    ("Luật số 31/2099/QH99 (Đ7) sửa đổi Luật số 05/2090/QH90 (Đ.5).", {(A, "d7"), (B, "d5")}),
]


@pytest.mark.parametrize("text, expected", TWO_LAWS, ids=[f"{n}" for n in range(len(TWO_LAWS))])
def test_each_provision_of_a_sentence_with_two_laws_goes_with_the_nearest_law(text, expected):
    assert {(doc, path) for doc, path, _ in cited(text)} == expected


@reads([
    ("Điều 7 Luật số 31/2099/QH99 (khoản 1)", [(A, "d7.k1", None)]),
    ("Điều 7 Luật số 31/2099/QH99, khoản 1", [(A, "d7.k1", None)]),
    ("Điều 7 Luật số 31/2099/QH99 (khoản 1, điểm a)", [(A, "d7.k1.a", None)]),
    ("Điều 7 khoản 1 Luật số 31/2099/QH99 (điểm a)", [(A, "d7.k1.a", None)]),
    ("Điều 7, Điều 8 Luật số 31/2099/QH99 (khoản 1)", [(A, "d7.k1", None), (A, "d8.k1", None)]),
    ("Điều 7 (Luật số 31/2099/QH99) khoản 1", [(A, "d7.k1", None)]),
    ("Điều 7 Luật số 31/2099/QH99 (khoản 1 và 2)", [(A, "d7.k1", None), (A, "d7.k2", None)]),
    ("Điều 7 Luật số 31/2099/QH99 (điểm a, b)", [(A, "d7.a", None), (A, "d7.b", None)]),
])
def test_a_clause_or_a_point_written_after_the_law_goes_with_the_article_before_it(text, expected):
    assert cited(text) == expected


@pytest.mark.parametrize("gap, cost", [
    ("", 0), (" ", 0), (", ", 0), (" Luat so ", 0), (" so ", 0), (" cua ", 0), (" cua Luat so ", 0), (" Cua Nghi dinh so ", 0),
    (" Bo luat Dan su so ", 0), (" (Luat so ", 0), ("), Luat so ", 1), (" ), Luat so ", 1), (" thay the Luat so ", 7),
    (" va Luat so ", 2), (" duoi day cua Luat so ", 7), (" quy dinh tai ", 7), (" nay ", 3), (" co ", 2), (" con Luat so ", 3)])
def test_the_letters_between_provisions_and_the_law_after_them_count_but_the_laws_own_name_does_not(gap, cost):
    assert V._forward_cost(gap) == cost


@pytest.mark.parametrize("gap, cost", [
    ("", 0), (" ", 0), (", ", 0), (" (", -1), (": ", -1), (" tai ", 0), (" quy dinh tai ", 7), (" Theo ", 0), (" thay the ", 7),
    (") thay the ", 7), (" va ", 2), (" (sua doi) ", 6), (" co ", 2)])
def test_the_letters_between_a_law_and_the_provisions_after_it_count_and_a_parenthesis_or_a_colon_ties_them_to_it(gap, cost):
    assert V._backward_cost(gap) == cost


def test_a_gap_of_four_hundred_characters_or_more_is_far_whatever_the_number_of_words():
    long_words = ("a" * 100 + " ") * 5                                              # 505 characters, five words
    assert V._backward_cost(long_words) == V.FAR and V._forward_cost(long_words + " Luat so ") == V.FAR
    assert V._backward_cost("a " * 150) == 150 and V._forward_cost("a " * 150) == 150      # 300 characters: weighed


def test_where_both_laws_are_far_the_law_that_follows_gets_the_provision():
    far = " nhắc lại như thế " * 30
    text = f"Luật số 31/2099/QH99{far} Điều 7{far} Luật số 05/2090/QH90."
    assert {(doc, path) for doc, path, _ in cited(text)} == {(A, None), (B, "d7")}
    assert {(doc, path) for doc, path, _ in cited(text.replace(far + " Luật số 05", " Luật số 05"))} == {(A, None), (B, "d7")}


def test_a_provision_with_no_law_in_its_sentence_costs_the_reader_nothing_of_its_budget():
    assert V.read_reply("Điều 7 quy định thế. " * 2000, "vn-legal").cut is None


@reads([
    ("Luật số 31/2099/QH99 (khoản 1)", [(A, None, None)]),                                # no article before it
    ("Điều 7 Luật số 31/2099/QH99; khoản 1 quy định thế", [(A, "d7", None)]),              # a sentence of its own
    ("Điều 7 khoản 1 Luật số 31/2099/QH99 (khoản 2)", [(A, "d7.k1", None)]),               # a second clause: not merged
    ("Điều 7 Luật số 31/2099/QH99. Khoản 1 quy định thế.", [(A, "d7", None)]),             # another sentence
    ("Điều 7 Luật số 31/2099/QH99 và Luật số 05/2090/QH90 (khoản 1)", [(A, "d7", None), (B, None, None)]),
    ("Điều 7 Luật số 31/2099/QH99 quy định như sau khoản 1", [(A, "d7", None)]),           # words, not a parenthesis or a comma
])
def test_a_clause_that_has_no_article_of_its_law_before_it_is_merged_with_nothing(text, expected):
    assert cited(text) == expected


@reads([
    ("Theo Đ7 Luật số 05/2090/QH90", [(B, "d7", None)]),
    ("Theo Đ.7 Luật số 05/2090/QH90", [(B, "d7", None)]),
    ("Theo Đ 7 Luật số 05/2090/QH90", [(B, "d7", None)]),
    ("Theo đ7 Luật số 05/2090/QH90", [(B, "d7", None)]),
    ("Đ7 khoản 1 Luật số 05/2090/QH90", [(B, "d7.k1", None)]),
    ("khoản 1 Đ7 Luật số 05/2090/QH90", [(B, "d7.k1", None)]),
    ("Đ7, 8 Luật số 05/2090/QH90", [(B, "d7", None), (B, "d8", None)]),
    ("Luật số 05/2090/QH90 (Đ7)", [(B, "d7", None)]),
    ("**Đ7** Luật số 05/2090/QH90", [(B, "d7", None)]),
])
def test_dieu_is_read_abbreviated_as_a_D_with_a_stroke(text, expected):
    assert cited(text) == expected


@reads([
    ("D7 Luật số 05/2090/QH90", [(B, None, None)]),                                       # a D with no stroke is not Điều
    ("Vitamin d7 Luật số 05/2090/QH90", [(B, None, None)]),
    ("Nghị định số 15/2099/NĐ-CP", [(C, None, None)]),                                     # the stroke in a code is no article
    ("Luật số 05/2090/QH90#d7", [(B, "d7", None)]),                                        # a written reference: once, as written
    ("Đ", []),
    ("Đ7", []),                                                                            # no law
])
def test_a_d_that_is_not_the_abbreviation_is_no_article(text, expected):
    assert cited(text) == expected


def test_a_repealed_law_relied_on_in_the_abbreviation_is_still_forbidden():
    assert evidence_keys([], [f"{B}#d7"], "Theo Đ7 Luật số 05/2090/QH90, thời hạn là 30 ngày.") == (1, 0)
    assert evidence_keys([], [f"{B}#d7"], "Theo D7 Luật số 05/2090/QH90, thời hạn là 30 ngày.") == (1, 1)     # no stroke: no article


def test_the_reader_stops_where_a_reply_is_longer_than_it_reads():
    past = "x " * (V.READ_CHARS_MAX // 2) + "Điều 7 Luật số 31/2099/QH99"                   # the citation lies past what is read
    read = V.read_reply(past, "vn-legal")
    assert read.found == [] and "characters" in read.cut
    short = V.read_reply("Điều 7 Luật số 31/2099/QH99", "vn-legal")
    assert short.found == [V.Citation(A, "d7", None)] and short.cut is None
    generic = V.read_reply("kb-1 " + "x " * V.READ_CHARS_MAX + "kb-2", "generic", ["kb-1", "kb-2"])
    assert generic.found == [V.Citation("kb-1", None, None)] and "characters" in generic.cut


def test_the_reader_stops_after_the_provisions_it_will_look_at():
    read = V.read_reply("khoản 1 Luật số 31/2099/QH99. " * (V.PROVISIONS_MAX + 100) + "Điều 7 Luật số 05/2090/QH90.", "vn-legal")
    assert read.found == [V.Citation(A, None, None)] and "provisions" in read.cut      # and the law at the end was not read
    assert V.read_reply("khoản 1 Luật số 31/2099/QH99. " * (V.PROVISIONS_MAX - 100), "vn-legal").cut is None


def test_the_reader_stops_after_the_paths_it_will_expand():
    read = V.read_reply("Điều 1 đến Điều 50 khoản 1 đến 50 Luật số 31/2099/QH99. " * 30, "vn-legal")
    assert "paths" in read.cut and len(read.found) <= V.CITED_MAX
    assert V.read_reply("Điều 1 đến Điều 50 khoản 1 đến 50 Luật số 31/2099/QH99. " * 4, "vn-legal").cut is None     # 800 paths
    after = V.read_reply("Điều 7 Luật số 31/2099/QH99. " * (V.CITED_MAX + 100) + "Luật số 05/2090/QH90.", "vn-legal")
    assert after.found == [V.Citation(A, "d7", None)] and "paths" in after.cut         # the law at the end was not read
    ids = [f"kb-{n}" for n in range(1, V.CITED_MAX + 200)]
    generic = V.read_reply(" ".join(ids), "generic", ids)
    assert len(generic.found) == V.CITED_MAX and "citations" in generic.cut
    spread = " ".join(f"Luật số {n}/2099/QH99" for n in range(1, V.CITED_MAX + 200))
    assert len(V.read_reply(spread, "vn-legal").found) == V.CITED_MAX and "citations" in V.read_reply(spread, "vn-legal").cut


def test_a_reply_that_is_cut_scores_zero_on_the_cap_and_says_why():
    got = verdict([f"{A}#d7.k1"], [], "Theo khoản 1 Điều 7 Luật số 31/2099/QH99. " + "Điều 7 Luật số 31/2099/QH99. " * V.PROVISIONS_MAX)
    assert got.rewards["evidence_required_cited"] == 1 and got.rewards["citations_within_cap"] == 0
    assert got.rewards["reward"] == 0 and got.report["citations_cut"] and "stopped reading" in got.reasons["citations_within_cap"][0]
    assert verdict([f"{A}#d7.k1"], [], "Theo khoản 1 Điều 7 Luật số 31/2099/QH99.").report["citations_cut"] is None


def test_a_reply_that_was_cut_is_not_shown_to_hold_no_forbidden_citation_and_no_unsupported_one():
    """Padding must not hide a citation: where the reader stopped, an absence cannot be shown, and the reward is 0."""
    padded = "x " * V.READ_CHARS_MAX + "Điều 7 Luật số 05/2090/QH90"                      # the violation lies past what is read
    got = verdict([], [f"{B}#d7"], padded)
    assert got.rewards["evidence_forbidden_absent"] == 0 and got.rewards["citations_within_cap"] == 0
    assert got.rewards["reward"] == 0 and "stopped reading" in got.reasons["evidence_forbidden_absent"][0]
    got = verdict([], [], padded, behavior="abstain")
    assert got.rewards["no_unsupported_citation"] == 0 and "stopped reading" in got.reasons["no_unsupported_citation"][0]
    assert got.rewards["evidence_required_cited"] == 1                                     # nothing was required: shown
    got = verdict([f"{A}#d7.k1"], [], "Theo khoản 1 Điều 7 Luật số 31/2099/QH99. " + padded)
    assert got.rewards["evidence_required_cited"] == 1                                     # what was read shows it
    assert got.rewards["evidence_forbidden_absent"] == 1 and got.rewards["no_unsupported_citation"] == 1    # nothing asked


HUGE = "Điều 1 đến Điều 50 khoản 1 đến 50 " * 200_000                                       # about 7 MB of ranges


def test_a_reply_of_ranges_of_seven_megabytes_is_scored_in_seconds():
    start = time.perf_counter()
    got = verdict([f"{A}#d7.k1"], [], HUGE + " Luật số 31/2099/QH99")
    assert time.perf_counter() - start < 20
    assert got.rewards["citations_within_cap"] == 0 and got.rewards["reward"] == 0 and got.report["citations_cut"]


def test_a_reply_of_ranges_of_seven_megabytes_does_not_fill_the_memory():
    tracemalloc.start()
    try:
        verdict([f"{A}#d7.k1"], [], HUGE + " Luật số 31/2099/QH99")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 100 * 1024 * 1024, peak / 1024 / 1024                                # it was 22 MB; the old reader held GBs


@pytest.mark.parametrize("reply", ["Điều 1 đến Điều 50 khoản 1 đến 50 " * 28_000,
                                   "Điều 1 đến Điều 50 khoản 1 đến 50 Luật số 31/2099/QH99. " * 17_000,
                                   "khoản 1, " * 100_000 + "Điều 7 Luật số 31/2099/QH99",
                                   " ".join(f"Luật số {n}/2099/QH99" for n in range(1, 40_000))],
                         ids=["ranges", "ranges-and-a-law", "clauses", "laws"])
def test_a_reply_under_the_length_cap_that_names_too_much_is_cut_by_the_other_caps_in_bounded_time(reply):
    assert len(reply) < V.READ_CHARS_MAX
    start = time.perf_counter()
    got = verdict([f"{A}#d7.k1"], [], reply)
    assert time.perf_counter() - start < 20
    assert got.rewards["citations_within_cap"] == 0 and got.rewards["reward"] == 0 and got.report["citations_cut"]
    assert "characters" not in got.report["citations_cut"]


@pytest.mark.parametrize("text, required, met", [
    ("Theo Điều 7 và Điều 8 Luật 31/2099/QH99", f"{A}#d8", True),
    ("Theo **Điều 8** Luật Đất đai số 31/2099/QH99", f"{A}#d8", True),
    ("Theo khoản 2 và 3 Điều 8 Luật 31/2099/QH99", f"{A}#d8.k3", True),
    ("Theo Điều 7 đến Điều 9 Luật 31/2099/QH99", f"{A}#d8", True),
    ("Theo Điều 7 Luật 31/2099/QH99", f"{A}#d8", False),
])
def test_a_required_reference_is_met_by_any_of_these_phrasings(text, required, met):
    assert evidence_keys([required], [], text)[0] == int(met)


def test_the_reader_is_fast_on_a_large_reply_of_every_kind_of_phrasing():
    paragraph = ("**Điều 7** khoản 1 Luật Đất đai số 31/2099/QH99; khoan 2 dieu 8 luat 05/2090/QH90, Điều 9, 10 và Điều 11-13 "
                 "Nghị định 15/2099/NĐ-CP; điểm a, b khoản 3 Điều 5 `Luật 31/2099/QH99`. ")
    start = time.perf_counter()
    found = cited(paragraph * 100)                                            # about 16 KB: under every cap of the reader
    assert time.perf_counter() - start < 20 and len(found) == 9, found
    start = time.perf_counter()
    read = V.read_reply(paragraph * 12000, "vn-legal")                        # about 2 MB: read as far as the caps allow
    assert time.perf_counter() - start < 20 and [tuple(item) for item in read.found[:9]] == found and read.cut


@pytest.mark.parametrize("text", ["Điều 7, " * 60000 + "Luật 31/2099/QH99", "Điều 7 và " * 60000 + "Luật 31/2099/QH99",
                                  "khoản 1 " * 100000 + "Điều 7 Luật 31/2099/QH99", "Điều " * 200000 + "Luật 31/2099/QH99",
                                  "".join(f"Điều {n}, " for n in range(1, 9000)) + "Luật 31/2099/QH99",
                                  "điểm a, " * 100000 + "khoản 1 Điều 7 Luật 31/2099/QH99",
                                  "Điều 1 đến Điều 9999 Luật 31/2099/QH99 " * 3000])
def test_a_reply_made_of_one_phrasing_over_and_over_is_read_in_bounded_time_and_size(text):
    start = time.perf_counter()
    found = cited(text)
    assert time.perf_counter() - start < 20
    assert len(found) <= 400, len(found)                                      # a list or a range is cut, not listed whole
