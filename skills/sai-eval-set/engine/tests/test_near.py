"""Near-duplicate questions: word 3-grams of the folded text, a Jaccard of 0.8 or more, found exactly by prefix filtering,
then kept in one split, marked at import and left out of sample. Every question here is made up."""

import random
import time
from itertools import combinations

import pytest
from sai_evalset.fold import fold
from sai_evalset.imports import import_table, load_imported
from sai_evalset.near import jaccard, near_pairs, shingles
from sai_evalset.refusals import Refusal
from sai_evalset.sample import sample
from sai_evalset.split import load_splits, split
from sai_evalset.workspace import Workspace

from tests.flows import make_set
from tests.plans import qa_draft

ASKED = "vượt đèn đỏ bằng xe máy bị phạt bao nhiêu tiền"
NEAR = ASKED + " vậy"
FAR = "vượt đèn đỏ bằng xe máy thì bị phạt bao nhiêu tiền"
WORDS = ("đất sổ đỏ cấp đổi thời hạn bao lâu thủ tục giấy tờ cần mang tách thửa phạt xe máy vượt đèn hồ sơ nộp ở đâu "
         "lệ phí ngày làm việc ủy ban xã huyện tỉnh luật nghị định điều khoản").split()


def test_jaccard_at_the_bar():
    assert jaccard(shingles(ASKED, fold), shingles(NEAR, fold)) == pytest.approx(0.9)
    assert jaccard(shingles(ASKED, fold), shingles(FAR, fold)) == pytest.approx(7 / 12)
    assert near_pairs({"a": ASKED, "b": NEAR, "c": FAR}, fold) == [("a", "b")]


def test_short_texts_have_no_shingles():
    assert shingles("phạt bao", fold) == frozenset()
    assert near_pairs({"a": "phạt bao", "b": "phạt bao"}, fold) == []


def test_near_pairs_match_brute_force():
    rng = random.Random(7)
    texts = {}
    for i in range(150):
        words = [rng.choice(WORDS) for _ in range(rng.randint(5, 16))]
        texts[f"t{i:03d}"] = " ".join(words)
        changed = list(words)
        changed[rng.randrange(len(changed))] = rng.choice(WORDS)
        texts[f"u{i:03d}"] = " ".join(changed + ([rng.choice(WORDS)] if rng.random() < 0.5 else []))
    sets = {key: shingles(text, fold) for key, text in texts.items()}
    brute = sorted((a, b) for a, b in combinations(sorted(texts), 2)
                   if sets[a] and sets[b] and jaccard(sets[a], sets[b]) >= 0.8)
    assert brute and near_pairs(texts, fold) == brute


def test_split_keeps_near_duplicates_together(tmp_path):
    cases = [qa_draft(case_id="qa-near-a", question=ASKED, domain="traffic",
                      expected={"behavior": "answer", "evidence": {"required": ["15/2099/NĐ-CP#d5.k2.a"]}}),
             qa_draft(case_id="qa-near-b", question=NEAR, domain="traffic",
                      expected={"behavior": "answer", "evidence": {"required": ["15/2099/NĐ-CP#d9"]}})]
    ws = make_set(tmp_path, cases, status=None, slices={"reported": [], "tracked": []})
    assert split(ws).clusters == 1
    assigned = load_splits(Workspace.open(ws.root))["cases"]
    assert assigned["qa-near-a"]["split"] == assigned["qa-near-b"]["split"]


def test_import_marks_near_duplicates_and_sample_skips_them(tmp_path):
    ws = make_set(tmp_path, [], status=None)
    rows = [ASKED, "Thủ tục tách thửa đất ở cần những giấy tờ gì?", NEAR, FAR]
    (tmp_path / "q.csv").write_text("Câu hỏi\n" + "".join(f'"{row}"\n' for row in rows), encoding="utf-8")
    import_table(ws, tmp_path / "q.csv", "question=Câu hỏi")
    records = load_imported(Workspace.open(ws.root))
    first, near = records[0], records[2]
    assert near["near_of"] == first["id"] and [r.get("near_of") for r in records].count(None) == 3
    assert "Near-duplicates: 1" in (ws.root / "import.md").read_text(encoding="utf-8")
    with pytest.raises(Refusal) as caught:
        sample(Workspace.open(ws.root), cell="qa-test", n=10)
    assert "only 3 unused" in str(caught.value)                   # the near-duplicate isn't drawn


def test_near_pairs_are_fast():
    rng = random.Random(8)
    texts = {f"t{i:04d}": " ".join(rng.choice(WORDS) for _ in range(rng.randint(6, 20))) for i in range(2000)}
    started = time.perf_counter()
    near_pairs(texts, fold)
    assert time.perf_counter() - started < 2.0
