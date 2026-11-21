"""Folding: a question and its unaccented, unpunctuated, NFD or look-alike spelling fold the same, and the vn-legal pack
reads document numbers in their canonical form first."""

import unicodedata

from sai_evalset.fold import fold
from sai_evalset.packs import get_pack

VN = get_pack("vn-legal")


def test_fold_accents_case_punctuation():
    assert fold("VƯỢT  ĐÈN, ĐỎ!") == fold("vuot den do") == "vuot den do"


def test_fold_nfd_equals_nfc():
    nfc = "Vượt đèn đỏ"
    assert fold(unicodedata.normalize("NFD", nfc)) == fold(nfc) == fold("Vư​ợt đèn​ đỏ") == "vuot den do"


def test_vn_fold_lookalikes_and_numbers():
    assert VN.fold("Vượt đеn đỏ") == "vuot den do"            # a Cyrillic е typed for the Latin e
    assert VN.fold("Nghị định 5/2099/ND-CP") == VN.fold("nghi dinh 05/2099/NĐ-CP")


def test_unaccented():
    assert VN.unaccented("vuot den do bi phat")
    assert not VN.unaccented("Vượt đèn đỏ bị phạt")
    assert not VN.unaccented("OK 123")
    assert not get_pack("generic").unaccented("vuot den do bi phat")
