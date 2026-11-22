"""The engine's time and memory budgets at a real team's scale, run only with SAI_SLOW=1. Every question here is made
up, from a fixed vocabulary and a fixed seed, and the laws are fictional (…/2099)."""

import random
import time
import tracemalloc

import pytest
import yaml
from sai_evalset.agreement import kappa_interval
from sai_evalset.build import build
from sai_evalset.check import check
from sai_evalset.imports import import_table, load_imported
from sai_evalset.merge import merge
from sai_evalset.near import near_pairs
from sai_evalset.packs import get_pack
from sai_evalset.sheets import issue
from sai_evalset.split import split
from sai_evalset.workspace import Workspace

from tests.flows import TODAY, fill, make_set, split_set
from tests.plans import qa_draft

pytestmark = pytest.mark.slow

WORDS = ("đất", "nhà", "thuế", "phí", "hồ sơ", "thời hạn", "thủ tục", "giấy phép", "hợp đồng", "thừa kế", "ly hôn",
         "con nuôi", "xe máy", "ô tô", "nồng độ cồn", "tốc độ", "bồi thường", "thu hồi", "quy hoạch", "tách thửa",
         "chuyển nhượng", "thế chấp", "đăng ký", "công chứng", "chứng thực", "khai sinh", "kết hôn", "cư trú",
         "tạm trú", "lao động", "bảo hiểm", "tiền lương", "nghỉ phép", "kỷ luật", "doanh nghiệp", "cổ phần",
         "giải thể", "phá sản", "khiếu nại", "tố cáo")
NOT_REPORTED = {"reported": [], "tracked": ["colloquial"]}
ALL_PROTECTED = {"dev": 0.0, "test": 0.8, "holdout": 0.2}
GB = 1024 ** 3


def question(rng: random.Random) -> str:
    return "Hỏi về " + ", ".join(rng.sample(WORDS, 6)) + " thì thế nào?"


def timed(name, step, *, memory=False):
    """step()'s result, its seconds and, with memory, its peak traced memory in bytes (else 0); printed under -s."""
    if memory:
        tracemalloc.start()
    started = time.perf_counter()
    try:
        result = step()
        seconds, peak = time.perf_counter() - started, tracemalloc.get_traced_memory()[1] if memory else 0
    finally:
        if memory:
            tracemalloc.stop()
    print(f"budget {name}: {seconds:.1f} s" + (f", peak {peak / 1024 ** 2:.0f} MB" if memory else ""))
    return result, seconds, peak


def test_build_split_check_10000_cases(tmp_path):
    """10,000 qa cases drafted from imported questions, each with a retrieval case derived from it: 20,000 cases."""
    targets = [{"id": "qa-test", "kind": "qa", "split": "test", "min": 62, "target": 100},
               {"id": "ret-test", "kind": "retrieval", "split": "test", "min": 62, "target": 80, "derive_from": "qa"}]
    ws = make_set(tmp_path, [], slices=NOT_REPORTED, targets=targets)
    rng = random.Random(7)
    table = tmp_path / "questions.csv"
    table.write_text("Mã,Câu hỏi,Trả lời\n" + "".join(f'{n},"{question(rng)}","Theo Điều {n % 300 + 1}."\n'
                                                       for n in range(10_000)), encoding="utf-8")
    import_table(ws, table, "id=Mã,question=Câu hỏi,answer=Trả lời")
    drafts = [{"case_id": f"qa-imp-{n:05d}", "kind": "qa", "origin": "import", "from": record["id"],
               "persona": "citizen", "domain": "land", "job": "ask",
               "expected": {"behavior": "answer",
                            "evidence": {"required": [f"31/2099/QH99#d{n % 300 + 1}.k{n % 3 + 1}"]},
                            "reference_answer": record["answer"]["text"]}}
              for n, record in enumerate(r for r in load_imported(ws) if not r.get("dup_of"))]
    assert len(drafts) == 10_000
    (ws.root / "cases" / "qa.yaml").write_text(yaml.safe_dump(drafts, allow_unicode=True, sort_keys=False),
                                               encoding="utf-8")
    built, seconds, peak = timed("build 10,000", lambda: build(Workspace.open(ws.root)), memory=True)
    assert len(built.cases) == 20_000 and seconds < 120 and peak < GB, (len(built.cases), seconds, peak)
    _, seconds, peak = timed("split 10,000", lambda: split(Workspace.open(ws.root)), memory=True)
    assert seconds < 120 and peak < GB, (seconds, peak)
    result, seconds, peak = timed("check 10,000", lambda: check(Workspace.open(ws.root), today=TODAY), memory=True)
    assert result.problems is not None and seconds < 120 and peak < GB, (seconds, peak)


def test_issue_and_merge_1000_cases(tmp_path):
    cases = [qa_draft(case_id=f"qa-{n:04d}", question=question(random.Random(n)),
                      expected={"behavior": "answer", "evidence": {"required": [f"31/2099/QH99#d{n % 300 + 1}"]},
                                "reference_answer": f"Theo Điều {n % 300 + 1}."})
             for n in range(1000)]
    ws = split_set(tmp_path, cases, splits=ALL_PROTECTED)
    sheets, seconds, _ = timed("issue 1,000", lambda: issue(ws, task="label", labellers=["L1", "L2"]))
    assert sum(len(sheet.cases) for sheet in sheets) >= 1000 and seconds < 30, seconds
    article = {case["case_id"]: str(int(case["case_id"][3:]) % 300 + 1) for case in cases}
    written = {"action": "write", "behaviour": "answer", "premise": "ok", "as_of": "2099-06-01"}
    filled = [fill(sheet.path, tmp_path / f"{sheet.labeller}.xlsx",
                   cases={case_id: written if case_id in sheet.blind else {"action": "accept"}
                          for case_id in sheet.cases},
                   evidence={case_id: [{"role": "required", "document": "31/2099/QH99", "article": article[case_id]}]
                             for case_id in sheet.blind})
              for sheet in sheets]
    _, seconds, _ = timed("merge 1,000", lambda: merge(Workspace.open(ws.root), filled))
    assert seconds < 30, seconds


def test_near_pairs_10000_questions():
    rng = random.Random(7)
    texts = {f"q{n:05d}": question(rng) for n in range(10_000)}
    texts.update({f"q{n:05d}-again": texts[f"q{n:05d}"].replace("thì thế nào?", "thì thế nào ạ?")
                  for n in range(0, 10_000, 100)})
    pairs, seconds, _ = timed("near pairs 10,100", lambda: near_pairs(texts, get_pack("vn-legal").fold))
    assert seconds < 20, seconds
    assert {(f"q{n:05d}", f"q{n:05d}-again") for n in range(0, 10_000, 100)} <= set(pairs)


def test_kappa_interval_1000_pairs():
    rng = random.Random(7)
    a = [rng.choice(("answer", "abstain", "partial")) for _ in range(1000)]
    b = [label if rng.random() < 0.85 else rng.choice(("answer", "abstain", "partial")) for label in a]
    clusters = [f"c{n % 300}" for n in range(1000)]
    interval, seconds, _ = timed("kappa interval 1,000", lambda: kappa_interval(a, b, clusters, seed="7",
                                                                                 resamples=10_000))
    assert seconds < 5, seconds
    assert interval.low is not None and interval.low <= interval.estimate <= interval.high
