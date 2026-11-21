"""The masker: the generic pack masks exactly as sai-trace-review does, and the Vietnamese one reads text as NFC."""

import json
import time
import unicodedata
import urllib.parse
from pathlib import Path

import pytest
from sai_evalset import privacy
from sai_evalset.masking import MASK_TOKEN, TOKENS
from sai_evalset.packs import PACKS, get_pack

CASES = json.loads((Path(__file__).parent / "fixtures" / "mask" / "cases.json").read_text(encoding="utf-8"))


def test_generic_masker_matches_privacy_mask():
    masker = get_pack("generic").masker()
    wrong = [i for i, case in enumerate(CASES) if masker.mask(case["text"]) != privacy.mask(case["text"])]
    assert not wrong, wrong


def test_masker_reads_nfd_text():
    nfd = unicodedata.normalize("NFD", "Nguyễn") + "​" + unicodedata.normalize("NFD", " Văn Thử")
    masked = get_pack("vn-legal").masker().mask("gặp " + nfd)
    assert masked == "gặp <name>"
    assert unicodedata.is_normalized("NFC", masked)


def test_masker_reads_escaped_text():
    """A client JSON-encodes a tool call's arguments with its letters escaped: the masker reads them as letters, in
    every pack, encoded once or twice, the hide list included."""
    args = json.dumps({"address": "số 12 ngõ 34 phố Huế", "who": "Trần Thị Ẩn"})
    for name, kinds in (("vn-legal", {"address", "hidden"}), ("generic", {"hidden"})):
        masker = get_pack(name).masker(hide=["Trần Thị Ẩn"])
        for text in (args, json.dumps(args)):
            masked = masker.mask(text)
            assert "Ẩn" not in masked and chr(92) + "u" not in masked, (name, masked)
            assert kinds <= set(masker.scan([text])), name
            assert not masker.clean(text), name


def test_masker_reads_url_and_html_escapes():
    """A fetch or search tool's URL percent-encodes its query, and a fetched page writes letters as HTML entities: the
    masker reads both as the letters they stand for, in every pack."""
    url = "https://example.vn/tim?q=" + urllib.parse.quote_plus("hỏi Trần Thị Ẩn") + "&sdt=%2B84912345678"
    entities = "".join(f"&#{ord(ch)};" if ord(ch) > 127 else ch for ch in "Gửi Trần Thị Ẩn")
    for name in ("vn-legal", "generic"):
        masker = get_pack(name).masker(hide=["Trần Thị Ẩn"])
        for text in (url, entities):
            masked = masker.mask(text)
            assert "<name>" in masked and "%E1" not in masked and "&#" not in masked, (name, masked)
    assert "912345678" not in get_pack("vn-legal").masker().mask(url)


def test_mask_long_text_is_fast():
    chunk = "Người dân hỏi về thủ tục cấp đổi giấy chứng nhận quyền sử dụng đất tại phường. "
    phones = [f"Gọi 09{n:08d}. " for n in range(1000)]
    text = "".join(chunk * 20 + phone for phone in phones)
    while len(text.encode("utf-8")) < 2_000_000:
        text += chunk
    masker = get_pack("vn-legal").masker()
    started = time.perf_counter()
    masked = masker.mask(text)
    assert time.perf_counter() - started < 1.0
    assert masked.count("<phone>") == 1000


def test_scan_counts_distinct_values():
    masker = get_pack("generic").masker()
    assert masker.scan({"a": "0912345678", "b": ["0912345678", "x@y.vn"]}) == {"email": 1, "phone": 1}


def test_clean():
    masker = get_pack("vn-legal").masker()
    assert masker.clean("Vượt đèn đỏ bị phạt bao nhiêu?")
    assert not masker.clean("gọi 0912345678")
    assert not masker.clean("đã che <phone>")


def test_tokens_cover_every_kind():
    assert MASK_TOKEN.fullmatch("<name>") and MASK_TOKEN.fullmatch("<account>")
    assert set(TOKENS) >= {"email", "phone", "long_number", "secret", "id", "account", "plate", "name", "address", "hidden"}


def test_get_pack():
    assert PACKS == ("generic", "vn-legal")
    assert get_pack("vn-legal").id == "vn-legal" and get_pack("generic").timezone == "UTC"
    with pytest.raises(KeyError):
        get_pack("xx")
