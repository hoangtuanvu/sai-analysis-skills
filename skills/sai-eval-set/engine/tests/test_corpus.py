"""The corpus map: each of a team's refs with the corpus id its documents carry and, optionally, the file's name as a
corpus or a user names it. Every row here is made up."""

import os

import pytest
from sai_evalset.corpus import name_key, parse_corpus_map
from sai_evalset.packs import get_pack

from tests.traces import cli

VN = get_pack("vn-legal")
ENV = {**os.environ, "SAI_TODAY": "2099-06-01"}
CORPUS = ("ref,corpus_id,name\n31/2099/QH99,doc-31,Luật 31-2099-QH99.md\n31/2099/QH99#d7,doc-31-d7,\n"
          "src:user-docs:ket-luan-01,u-01,Kết luận số 01 năm 2099.pdf\n")


def parse(text: str):
    return parse_corpus_map(text.encode("utf-8"), VN)


def test_parse_reads_refs_ids_and_names():
    corpus = parse(CORPUS)
    assert len(corpus.rows) == 3 and corpus.rows[1].name is None
    assert corpus.by_name(name_key("KẾT LUẬN SỐ 01 NĂM 2099.PDF", VN)).corpus_id == "u-01"
    assert corpus.by_ref("31/2099/QH99#d7@2099-01-01").corpus_id == "doc-31-d7"
    assert corpus.by_ref("31/2099/QH99#d7.k1") is None
    assert corpus.by_corpus_id("doc-31").ref == "31/2099/QH99"


def test_a_map_without_names_still_reads():
    corpus = parse("ref,corpus_id\n31/2099/QH99,doc-31\n")
    assert len(corpus.rows) == 1 and dict(corpus.names) == {}


@pytest.mark.parametrize(("text", "row", "holds"), [
    ("ref,corpus_id\n31/2099/QH99,a\n31/2099/QH99,b\n", "row 3", None),
    ("ref,corpus_id,name\n31/2099/QH99,a,Đơn của bà Thị Ẩn.pdf\n15/2099/NĐ-CP,b,ĐƠN CỦA BÀ THỊ ẨN.PDF\n", "row 3", None),
    ("ref,corpus_id\n31/2099/QH99,\n", "row 2", None),
    ("ref,corpus_id\n15/2099/ND-CP,a\n", "row 2", "15/2099/NĐ-CP"),
])
def test_bad_rows_are_named_not_quoted(text, row, holds):
    with pytest.raises(ValueError) as caught:
        parse(text)
    message = str(caught.value)
    assert row in message and "Ẩn" not in message and "ẨN" not in message, message
    assert holds is None or holds in message


def test_inputs_refuses_a_bad_corpus_map(tmp_path):
    ws = tmp_path / "set"
    assert cli("init", ws, "--pack", "vn-legal", "--label", "Synthetic", env=ENV).returncode == 0
    (tmp_path / "corpus.csv").write_text("ref,corpus_id\n31/2099/QH99,\n", encoding="utf-8")
    run = cli("inputs", ws, tmp_path / "corpus.csv", "--kind", "corpus_map", env=ENV)
    assert run.returncode == 2 and "row 2" in run.stderr



def test_names_that_differ_only_in_personal_data_are_two_files():
    """Names are compared folded, never masked: records of two vehicles' plates are two rows, each found by its name."""
    from tests.legal import PLANTED
    corpus = parse(f"ref,corpus_id,name\nsrc:user-docs:a,u-a,Biên bản xe {PLANTED['plate']}.pdf\n"
                   "src:user-docs:b,u-b,Biên bản xe 30B-456.78.pdf\n")
    assert corpus.by_name(name_key(f"BIÊN BẢN XE {PLANTED['plate']}.PDF", VN)).corpus_id == "u-a"
    assert corpus.by_name(name_key("Biên bản xe 30B-456.78.pdf", VN)).corpus_id == "u-b"
