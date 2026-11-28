"""The verifier vendors the engine's few pure functions, because a task runs it in python:3.12-slim with nothing installed:
text normalisation, folding, the pack's citation reader and the status lookup. These tests hold each vendored function to
the engine's own, on curated text and on a seeded fuzz, so the two cannot drift. Every text and law here is made up."""

import random
import re
import unicodedata
from datetime import date

import pytest
from sai_evalset.exports import harbor
from sai_evalset.exports import harbor_verify as V
from sai_evalset.fold import strip_marks
from sai_evalset.packs import get_pack
from sai_evalset.packs.vn_legal.refs import normalize_text
from sai_evalset.status import in_force, parse_status

PACK = get_pack("vn-legal")
STATUS_CSV = (
    "id,version_from,effective_from,effective_to,status,replaced_by\n"
    "31/2099/QH99,2099-01-01,2099-01-01,2099-04-01,amended,\n"
    "31/2099/QH99,2099-04-01,2099-04-01,,in_force,\n"
    "31/2099/QH99#d7,2099-01-01,2099-01-01,2099-03-01,amended,\n"
    "31/2099/QH99#d7,2099-03-01,2099-03-01,,in_force,\n"
    "31/2099/QH99#d7.k1,2099-01-01,2099-01-01,2099-02-01,amended,\n"
    "31/2099/QH99#d7.k1,2099-02-01,2099-02-01,2099-12-01,amended,\n"
    "31/2099/QH99#d7.k1,2099-12-01,2099-12-01,,in_force,\n"
    "05/2090/QH90,2090-01-01,2090-07-01,2099-01-01,repealed,31/2099/QH99\n"
    "22/2099/QH99,2100-01-01,2100-01-01,,not_yet_in_force,\n"
    "15/2099/NĐ-CP,2099-02-01,,,in_force,\n")
AS_OFS = ["2090-06-30", "2090-07-01", "2095-01-01", "2098-12-31", "2099-01-01", "2099-02-01", "2099-02-15", "2099-03-01",
          "2099-04-01", "2099-06-01", "2099-12-01", "2100-01-01", "2101-01-01"]
REFS = ["31/2099/QH99", "31/2099/QH99#d7", "31/2099/QH99#d7.k1", "31/2099/QH99#d7.k1.a", "31/2099/QH99#d7.k2",
        "31/2099/QH99#d8", "31/2099/QH99#d8.k1", "31/2099/QH99#pl1.d1", "05/2090/QH90", "05/2090/QH90#d7",
        "22/2099/QH99", "22/2099/QH99#d1", "15/2099/NĐ-CP", "15/2099/NĐ-CP#d5.k2.a", "77/2099/NĐ-CP",
        "31/2099/QH99@2099-01-01", "31/2099/QH99@2099-04-01", "31/2099/QH99@2099-02-02", "31/2099/QH99#d7@2099-03-01",
        "31/2099/QH99#d7.k1@2099-02-01", "31/2099/QH99#d7.k1@2099-12-01", "31/2099/QH99#d7.k1@2098-01-01",
        "05/2090/QH90@2090-01-01", "22/2099/QH99@2100-01-01", "15/2099/NĐ-CP@2099-02-01", "15/2099/NĐ-CP#d5@2001-01-01"]


def iso(pin):
    return pin.isoformat() if pin else None


# ---- text ---------------------------------------------------------------------------------------------------------------

NORMALIZE = ["", "a\r\nb\rc", "Điều\N{ZERO WIDTH SPACE} 7", "Ðiều 7", "100/2019/NĐ–CP", "hoà bình, Hòa", "qủy hoà", "a  \t b",
             "x\N{LINE SEPARATOR}y\N{PARAGRAPH SEPARATOR}z\u0085w", "cấp đổi", unicodedata.normalize("NFD", "cấp đổi"),
             "Ɖiều 7", "\N{ZERO WIDTH NO-BREAK SPACE}31/2099/QH99", "ND-CP", "oà oè uý Oà OÀ", "thuý, thủy, thuỷ"]
PROSE = [
    "Theo khoản 1 Điều 7 Luật số 31/2099/QH99, không quá 15 ngày làm việc.",
    "Theo điểm a khoản 2 Điều 5 Nghị định số 15/2099/NĐ-CP và Điều 11 Luật 31/2099/QH99.",
    "khoản 2 Điều 5 Nghị định số 5/2099/ND-CP", "Điều 5 của Nghị định 15/2099/NĐ-CP", "ĐIỀU 5 LUẬT 31/2099/QH99",
    "Luật 31/2099/QH99; Luật 31/2099/QH99; Điều 3 Luật 31/2099/QH99", "03/VBHN-VPQH và 1234/QĐ-TTg", "12/2099",
    "09/TT/LB và 95/1997/TT/BTC", "điểm đ khoản 3 Điều 9 Bộ luật 100/2019/QH14", "điểm f khoản 3 Điều 9 Luật 31/2099/QH99",
    "Điều 7, khoản 1 Luật 31/2099/QH99", "Thông tư liên tịch số 12/2099/TTLT-BYT-BTC", "100/2019/NĐ–CP",
    "Điều 7a Luật 31/2099/QH99", "khoản 1a Điều 7 Luật 31/2099/QH99", "Luật 31 / 2099 / QH99", "x31/2099/QH99",
    "1.000/2099/QH99", "Điều 7 Luật 31/2099/QH99-2", "Luật 31/2099/QH99/1", "Điều 0 Luật 0/2099/QH99",
    "Điều 7 Luật số 31/2099/QH99 và khoản 1 Điều 8 Luật số 31/2099/QH99",
]
VOCAB = ["Điều", "điều", "ĐIỀU", "khoản", "Khoản", "điểm", "Điểm", "Luật", "luật", "Bộ luật", "Nghị định", "Thông tư",
         "số", "của", "31/2099/QH99", "15/2099/NĐ-CP", "15/2099/ND-CP", "5/2099/ND-CP", "03/VBHN-VPQH", "1234/QĐ-TTg",
         "05/2090/QH90", "12/2099", "a", "b", "đ", "f", "7", "12", "2", "1a", ",", ".", ";", ":", "-", "–", "/", "NĐ", "CP",
         "09/TT/LB", "95/1997/TT/BTC", "é", "\u200b", "hoà", "Hòa", "ND-CP", "2099", "QH99", "\n", "(", ")"]


def fuzz(seed, n):
    rng = random.Random(seed)
    for _ in range(n):
        yield "".join(rng.choice(VOCAB) + rng.choice([" ", " ", "", "  ", ", "]) for _ in range(rng.randint(1, 14)))


@pytest.mark.parametrize("text", NORMALIZE, ids=[f"n{n}" for n in range(len(NORMALIZE))])
def test_normalize_text_is_the_engines(text):
    assert V.normalize_text(text) == normalize_text(text)


def test_normalize_text_is_the_engines_on_a_fuzz():
    assert all(V.normalize_text(text) == normalize_text(text) for text in fuzz(11, 1500))


@pytest.mark.parametrize("text", PROSE, ids=[f"p{n}" for n in range(len(PROSE))])
def test_the_citation_reader_is_the_packs(text):
    assert V.refs_in_text(text) == PACK.refs_in_text(text)


def test_the_citation_reader_is_the_packs_on_a_fuzz():
    texts = list(fuzz(5, 3000))
    assert any(PACK.refs_in_text(text) for text in texts)                 # the fuzz reaches the reader
    assert [V.refs_in_text(text) for text in texts] == [PACK.refs_in_text(text) for text in texts]


WITH_FUZZ = PROSE + list(fuzz(3, 300))
MORE_VOCAB = [*VOCAB, "**", "_", "`", "đến", "và", "hoặc", "-", "–", "Luật Đất đai", "số", "năm 2099", "(", ")", "khoan", "dieu",
              "DIEU", "Điều 7 khoản 1", "khoản 1 Điều 7", "điểm a, b", "7, 8", "7-9", "tại", "theo"]
MARKS = re.compile(r"[*`]|(?<![A-Za-z0-9])_|_(?![A-Za-z0-9])")


def reads_everything_the_pack_reads(text):
    """The verifier's citations hold every reference the pack reads in `text`: the same path, a path inside it (the verifier
    reads "khoản 1 và 2 Điều 7" as the clauses, where the pack reads the article), and for a document alone any citation of
    it. The verifier reads more than the pack, never less."""
    ours = V.citations(text, "vn-legal")
    for ref in PACK.refs_in_text(text):
        doc, _, path = ref.partition("#")
        assert any(found.doc == doc and (not path or (found.path is not None and
                                                      (found.path == path or found.path.startswith(path + "."))))
                   for found in ours), (text, ref, ours)


@pytest.mark.parametrize("text", WITH_FUZZ, ids=[f"t{n}" for n in range(len(WITH_FUZZ))])
def test_the_verifier_reads_everything_the_pack_reads(text):
    reads_everything_the_pack_reads(text)


def test_the_verifier_reads_everything_the_pack_reads_on_a_fuzz_with_markdown_and_lists():
    """Over text that has the other phrasings in it: against the pack's reading of the text without its markdown marks."""
    rng = random.Random(21)
    texts = ["".join(rng.choice(MORE_VOCAB) + rng.choice([" ", " ", "", "  ", ", "]) for _ in range(rng.randint(1, 16)))
             for _ in range(3000)]
    assert sum(bool(V.citations(text, "vn-legal")) for text in texts) > 300             # the fuzz reaches the reader
    for text in texts:
        reads_everything_the_pack_reads(MARKS.sub(" ", text))
        assert len(V.citations(text, "vn-legal")) < 1000


def test_folds_are_the_engines_functions_composed():
    def engine(text, mode):
        text = unicodedata.normalize("NFC", text)
        if mode == "case":
            text = text.casefold()
        elif mode == "accents":
            text = strip_marks(text.casefold())
        return " ".join(text.split())

    texts = [*NORMALIZE, *PROSE, "İstanbul ÉÈ Đà Nẵng ð", "ẤẦẨẪẬ ấầẩẫậ", "Straße", "a\N{ZERO WIDTH SPACE}b", "ｆｕｌｌ ｗｉｄｔｈ", "ﬁ ligature",
             *fuzz(9, 500)]
    for mode in V.FOLDS:
        assert [V.fold_text(text, mode) for text in texts] == [engine(text, mode) for text in texts], mode


# ---- the status table ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("as_of", AS_OFS)
def test_the_baked_status_lookup_is_the_engines_in_force(as_of):
    table = parse_status(STATUS_CSV.encode("utf-8"), PACK)
    on = date.fromisoformat(as_of)
    rows = harbor.status_rows(table, on)
    for text in REFS:
        ref = PACK.parse_ref(text)
        assert V.in_force(rows, ref.doc, ref.path, iso(ref.pin)) == in_force(table, ref, on), (text, as_of)


def test_status_rows_hold_every_id_and_version_and_nothing_else():
    table = parse_status(STATUS_CSV.encode("utf-8"), PACK)
    rows = harbor.status_rows(table, date(2099, 6, 1))
    assert set(rows) == set(table) and all(set(version) == {"version", "in_force"} for each in rows.values()
                                            for version in each)
    assert rows["31/2099/QH99"] == [{"version": "2099-01-01", "in_force": False},
                                    {"version": "2099-04-01", "in_force": True}]


# ---- what the oracle writes is what the pack reads --------------------------------------------------------------------

@pytest.mark.parametrize("text", ["31/2099/QH99", "31/2099/QH99#d7", "31/2099/QH99#d7.k1", "15/2099/NĐ-CP#d5.k2.a",
                                  "03/VBHN-VPQH#d12.k3", "1234/QĐ-TTg#d1", "05/2090/QH90#d7.k1.đ", "45/2099/QH16#d100a",
                                  "src:user-docs:ket-luan-01"])
def test_the_citation_the_oracle_writes_is_read_back_by_the_pack_and_the_verifier(text):
    ref = PACK.parse_ref(text)
    written = harbor.render_citation(text, PACK)
    assert PACK.refs_in_text(written) == [text] or text.startswith("src:"), written
    assert [(doc, path) for doc, path, _ in V.citations(written, "vn-legal")] == [(ref.doc, ref.path)], written


def test_a_reference_the_pack_cannot_write_in_prose_is_written_as_it_is():
    """An annex has no Điều-khoản-điểm words, and a pin no prose form: the oracle writes the reference itself."""
    for text in ("15/2099/NĐ-CP#pl1.d3.k1", "31/2099/QH99#d7.k1@2099-04-01"):
        ref = PACK.parse_ref(text)
        written = harbor.render_citation(text, PACK)
        assert text in written
        assert V.citations(written, "vn-legal") == [(ref.doc, ref.path, iso(ref.pin))]


def test_generic_references_are_written_as_they_are():
    generic = get_pack("generic")
    assert harbor.render_citation("kb-42#sec-3", generic) == "kb-42#sec-3"
    assert harbor.render_citation("kb-42#sec-3@2099-04-01", generic) == "kb-42#sec-3@2099-04-01"
