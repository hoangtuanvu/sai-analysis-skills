"""Evidence references: the vn-legal grammar (a canonical document number, a provision path, a version pin), the numbered
citations found in running text, and the article a reference clusters under. The laws here are made up (…/2099)."""

import re
from datetime import date

import pytest
from sai_evalset.packs import Ref, RefError, get_pack

VN = get_pack("vn-legal")
GENERIC = get_pack("generic")


def test_parse_ref_valid():
    assert VN.parse_ref("15/2099/NĐ-CP#d5.k2.a@2099-01-01") == Ref("15/2099/NĐ-CP", "d5.k2.a", date(2099, 1, 1))
    assert VN.parse_ref("src:vbpl:abc#d1") == Ref("src:vbpl:abc", "d1", None)
    assert VN.parse_ref("31/2099/QH99") == Ref("31/2099/QH99", None, None)
    assert str(VN.parse_ref("31/2099/QH99#pl1.d3.k1@2099-01-01")) == "31/2099/QH99#pl1.d3.k1@2099-01-01"


def test_parse_ref_ascii_suggests_canonical():
    with pytest.raises(RefError, match=re.escape("15/2099/NĐ-CP#d5")) as caught:
        VN.parse_ref("15/2099/ND-CP#d5")
    assert caught.value.rule == "VN-not-canonical"


@pytest.mark.parametrize("ref", ["15/2099/NĐ-CP#d5.f", "15/2099/NĐ-CP#d5@2099-13-01", "15/2099/NĐ-CP#", "", "Điều 5"])
def test_parse_ref_rejects(ref):
    with pytest.raises(RefError) as caught:
        VN.parse_ref(ref)
    assert caught.value.rule == "VN-ref-grammar"


def test_refs_in_text():
    text = "theo điểm a khoản 2 Điều 5 Nghị định số 15/2099/NĐ-CP và Luật 31/2099/QH99"
    assert VN.refs_in_text(text) == ["15/2099/NĐ-CP#d5.k2.a", "31/2099/QH99"]
    assert VN.refs_in_text("Điều 7 Luật 45/2099/QH16") == ["45/2099/QH16#d7"]
    assert VN.refs_in_text("nd 15/2099/ND-CP") == ["15/2099/NĐ-CP"]
    assert VN.refs_in_text("Điều 7 và Điều 7 Luật 45/2099/QH16, lại Điều 7 Luật 45/2099/QH16") == ["45/2099/QH16#d7"]


def test_cluster_key():
    assert VN.cluster_key("15/2099/NĐ-CP#d5.k2.a@2099-01-01") == "15/2099/NĐ-CP#d5"
    assert VN.cluster_key("31/2099/QH99#pl1.d3.k1") == "31/2099/QH99#pl1.d3"
    assert VN.cluster_key("15/2099/NĐ-CP") == "15/2099/NĐ-CP"


@pytest.mark.parametrize("number", ["100/2099/NĐ-CP", "45/2099/QH16", "03/VBHN-VPQH", "1234/QĐ-TTg", "12/2099/TT-BTC"])
def test_masker_keeps_document_numbers(number):
    assert VN.masker().mask(f"Nghị định {number} và 0912345678") == f"Nghị định {number} và <phone>"


def test_generic_refs():
    assert GENERIC.parse_ref("doc-12#chunk-3@2099-01-01") == Ref("doc-12", "chunk-3", date(2099, 1, 1))
    assert GENERIC.refs_in_text("anything 15/2099/NĐ-CP") == []
    assert GENERIC.cluster_key("doc-12#chunk-3") == "doc-12"
    with pytest.raises(RefError):
        GENERIC.parse_ref("two words")
