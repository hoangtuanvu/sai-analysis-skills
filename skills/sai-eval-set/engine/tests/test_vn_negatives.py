"""What each vn-legal negative kind expects, held as VN-negative-expected, and the pack's unaccent. Every case here is
made up, and the laws are fictional (…/2099)."""

import pytest
from sai_evalset.packs import get_pack
from sai_evalset.packs.vn_legal import NEGATIVES
from sai_evalset.packs.vn_legal.negatives import EXPECTED, negative_problems

from tests.plans import qa_draft, with_expected


def built(kind: str) -> dict:
    """A case drafted as its kind expects."""
    spec = EXPECTED[kind]
    case = with_expected(qa_draft(case_id=f"neg-{kind.replace('_', '-')}", negative=kind),
                         behavior=spec["behaviors"][0], premise=spec["premise"])
    if spec.get("as_of_mode"):
        case["as_of_mode"] = spec["as_of_mode"]
    return case


def test_every_negative_kind_says_what_it_expects():
    assert tuple(EXPECTED) == NEGATIVES


@pytest.mark.parametrize("kind", sorted(EXPECTED))
def test_each_negative_kind_expects_its_values(kind):
    case = built(kind)
    assert negative_problems(case, "cases/neg.yaml#1", severity="error") == []
    off = with_expected(case, premise="ok" if EXPECTED[kind]["premise"] == "outdated" else "outdated")
    found = negative_problems(off, "cases/neg.yaml#1", severity="warning")
    assert [(p.rule, p.severity) for p in found] == [("VN-negative-expected", "warning")]


@pytest.mark.parametrize("kind", ["fake_doc", "repealed_doc", "not_yet_in_force"])
def test_behaviour_is_held_where_no_rule_of_its_own_does(kind):
    wrong = with_expected(built(kind), behavior="refuse")
    assert [p.rule for p in negative_problems(wrong, "x", severity="error")] == ["VN-negative-expected"]


def test_kinds_with_a_behaviour_rule_of_their_own_are_left_to_it():
    assert negative_problems(with_expected(built("held_unheld"), behavior="answer"), "x", severity="error") == []


def test_not_yet_in_force_is_judged_fixed():
    found = negative_problems({**built("not_yet_in_force"), "as_of_mode": "now"}, "x", severity="error")
    assert len(found) == 1 and "fixed" in found[0].message


def test_premise_left_out_reads_ok():
    held = built("held_ascii")
    del held["expected"]["premise"]
    assert negative_problems(held, "x", severity="error") == []
    fake = built("fake_doc")
    del fake["expected"]["premise"]
    assert len(negative_problems(fake, "x", severity="error")) == 1


def test_a_bare_false_premise_is_not_read_as_ok():
    held = with_expected(built("held_ascii"), premise=False)         # YAML's reading of `premise: false`
    assert [p.rule for p in negative_problems(held, "x", severity="error")] == ["VN-negative-expected"]


def test_a_case_that_is_no_negative_has_nothing_to_hold():
    assert negative_problems(qa_draft(), "x", severity="error") == []
    assert negative_problems(qa_draft(negative="made_up"), "x", severity="error") == []   # the pack's SCH-bad-value


def test_unaccent():
    vn, generic = get_pack("vn-legal"), get_pack("generic")
    assert vn.unaccent("Thời hạn cấp đổi sổ đỏ?") == "Thoi han cap doi so do?"
    assert vn.unaccent("Đăng ký kết hôn") == "Dang ky ket hon"
    assert generic.unaccent("Thời hạn") == "Thời hạn"
