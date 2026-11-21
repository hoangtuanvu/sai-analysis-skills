"""sample and build: case stubs drawn from candidates, seeded and stratified, then the agent's drafts compiled into
build/set.jsonl, a text used word for word only when it is clean. Every row and trace is synthetic."""

import json
import re
from datetime import date

import pytest
import yaml
from sai_evalset.build import build, case_sha
from sai_evalset.candidates import load_candidates
from sai_evalset.imports import import_table
from sai_evalset.mine import mine
from sai_evalset.refusals import Refusal
from sai_evalset.sample import sample
from sai_evalset.workspace import Workspace

from tests.legal import ATTACHED_BLOCK, CONTEXT_BLOCK, PLANTED, legal_trace
from tests.plans import plan_data

ROWS = [("Thời hạn cấp đổi sổ đỏ?", "Theo Điều 7 Luật 31/2099/QH99, 15 ngày.", "đất đai"),
        ("Thủ tục tách thửa?", "Theo Điều 8 Luật 31/2099/QH99.", "đất đai"),
        ("Đất nông nghiệp chuyển mục đích?", "Theo Điều 9 Luật 31/2099/QH99.", "đất đai"),
        ("Vượt đèn đỏ phạt bao nhiêu?", "Theo Điều 5 Nghị định 15/2099/NĐ-CP.", "giao thông"),
        ("Không đội mũ bảo hiểm?", "Theo Điều 6 Nghị định 15/2099/NĐ-CP.", "giao thông"),
        ("Chạy quá tốc độ?", "Theo Điều 7 Nghị định 15/2099/NĐ-CP.", "giao thông"),
        ("vuot den do phat bao nhieu", "Như trên.", "giao thông"),
        (f"Gọi tôi ở {PLANTED['phone']} được không?", "Không.", "khác")]


@pytest.fixture
def ws(tmp_path):
    ws = Workspace.create(tmp_path / "set", pack="vn-legal", label="Synthetic", seed=7, today=date(2099, 6, 1))
    (ws.root / "plan.yaml").write_text(yaml.safe_dump(plan_data(), allow_unicode=True), encoding="utf-8")
    lines = ["Câu hỏi,Trả lời,Lĩnh vực"] + [",".join(f'"{cell}"' for cell in row) for row in ROWS]
    (tmp_path / "q.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    import_table(ws, tmp_path / "q.csv", "question=Câu hỏi,answer=Trả lời,topic=Lĩnh vực")
    traces = [legal_trace(trace_id="clean", user="Ly hôn đơn phương thế nào?", answer="Nộp đơn."),
              legal_trace(trace_id="dirty", user=f"Tôi là {PLANTED['name']}, ly hôn thế nào?", answer="Nộp đơn.")]
    (tmp_path / "t.json").write_text(json.dumps(traces, ensure_ascii=False), encoding="utf-8")
    mine(Workspace.open(ws.root), [tmp_path / "t.json"])
    return Workspace.open(ws.root)


def by_text(ws, text):
    return next(r for r in load_candidates(ws).values()
                if (r.get("question") or r.get("user") or {}).get("text", "").startswith(text))


def write_cases(ws, cases, name="qa.yaml"):
    (ws.root / "cases" / name).write_text(yaml.safe_dump(cases, allow_unicode=True, sort_keys=False), encoding="utf-8")


def draft(case_id, source, **changes):
    case = {"case_id": case_id, "kind": "qa", "origin": "import" if source.startswith("q-") else "log", "from": source,
            "persona": "citizen", "domain": "land", "job": "ask",
            "expected": {"behavior": "answer", "evidence": {"required": ["31/2099/QH99#d7"]}}}
    case.update(changes)
    return case


def test_sample_writes_seeded_stratified_stubs(ws):
    # The pool: 7 questions once each (3 land, 3 traffic, 1 other) and 2 mined turns with no topic. Six drawn in
    # proportion, largest remainder first: 2 land, 2 traffic, 1 other, 1 turn.
    path, count = sample(ws, cell="qa-test", n=6)
    text = path.read_text(encoding="utf-8")
    stubs = yaml.safe_load(text)
    assert count == 6 and len(stubs) == 6 and text.startswith("# Drafted by `sai-evalset sample --cell qa-test`")
    topics = [load_candidates(ws)[s["from"]].get("topic") for s in stubs]
    assert topics.count("đất đai") == 2 and topics.count("giao thông") == 2
    assert all(s["as_of"] == "2099-06-01" and s["persona"] is None for s in stubs)
    path.unlink()
    assert sample(ws, cell="qa-test", n=6)[0].read_text(encoding="utf-8") == text


def test_sample_excludes_duplicates_and_used(ws):
    used = by_text(ws, "Thời hạn cấp đổi")["id"]
    write_cases(ws, [draft("qa-test-0001", used)])
    path, count = sample(ws, cell="qa-test", n=7)
    picked = {s["from"] for s in yaml.safe_load(path.read_text(encoding="utf-8"))}
    assert count == 7 and used not in picked and by_text(ws, "vuot den do")["id"] not in picked


def test_sample_unclean_gets_question_null(ws):
    path, _ = sample(ws, cell="qa-test", n=8)
    text = path.read_text(encoding="utf-8")
    assert "question: null  # not clean: write the question in your own words" in text and PLANTED["phone"] not in text


def test_sample_refusals(ws):
    for key, call in [("unknown-cell", lambda: sample(ws, cell="nope", n=1)),
                      ("pool-too-small", lambda: sample(ws, cell="qa-test", n=50))]:
        with pytest.raises(Refusal) as caught:
            call()
        assert caught.value.key == key
    sample(ws, cell="qa-test", n=1)
    with pytest.raises(Refusal) as caught:
        sample(ws, cell="qa-test", n=1)
    assert caught.value.key == "sampled-exists"


def test_sample_leaves_out_turns_that_rest_on_documents(ws, tmp_path):
    """A question about documents the user selected or attached ("summarise this") is no case without them."""
    def left() -> int:
        with pytest.raises(Refusal) as caught:
            sample(Workspace.open(ws.root), cell="qa-test", n=1000)
        return int(re.search(r"only (\d+) unused", str(caught.value)).group(1))
    before = left()
    traces = [legal_trace(trace_id=f"doc-{n}", session=f"session-doc-{n}", stamp=False, answer="Đây.",
                          user=f"{block}[Fri 2099-06-05 22:55 GMT+7] Tóm tắt văn bản số {n}.")
              for n, block in enumerate((CONTEXT_BLOCK, ATTACHED_BLOCK))]
    (tmp_path / "docs.json").write_text(json.dumps(traces, ensure_ascii=False), encoding="utf-8")
    mine(Workspace.open(ws.root), [tmp_path / "docs.json"])
    assert left() == before


def test_small_pool_refusal_says_how_to_draw_what_fits(ws):
    with pytest.raises(Refusal) as caught:
        sample(ws, cell="qa-test", n=50)
    left = re.search(r"only (\d+) unused", str(caught.value)).group(1)
    assert f"--n {left}" in str(caught.value) and "data owner" in str(caught.value)


def test_build_qa_from_import_and_from_turn(ws):
    question, turn = by_text(ws, "Thời hạn cấp đổi"), by_text(ws, "Ly hôn đơn phương")
    write_cases(ws, [draft("qa-a", question["id"]), draft("qa-b", turn["id"])])
    built = build(ws)
    assert [c["case_id"] for c in built.cases] == ["qa-a", "qa-b"] and not built.problems
    first, second = built.cases
    assert first["question"] == "Thời hạn cấp đổi sổ đỏ?" and first["sources"] == [{"source": question["source"],
                                                                                    "row": question["row"],
                                                                                    "candidate": question["id"]}]
    assert second["sources"][0]["trace"] == "clean" and first["split"] is None and first["eligible"] is False
    assert (ws.root / "build" / "set.jsonl").is_file() and "build/set.jsonl" in ws.data["derived"]


def test_build_refuses_unclean_verbatim(ws):
    write_cases(ws, [draft("qa-a", by_text(ws, "Tôi là")["id"])])
    built = build(ws)
    assert built.cases == [] and [p.rule for p in built.problems] == ["BLD-not-clean"]


def test_build_refuses_a_copy_of_unclean_text_under_question(ws, tmp_path):
    dirty = by_text(ws, "Tôi là")
    write_cases(ws, [draft("qa-a", dirty["id"], question=dirty["user"]["text"]),
                     draft("qa-b", dirty["id"], question=dirty["user"]["text"].upper() + " !")])
    assert [p.rule for p in build(ws).problems] == ["BLD-not-clean", "BLD-not-clean"]
    story = "Tôi kể chuyện gia đình mình rất dài. " * 15                  # over 400 characters: never clean
    (tmp_path / "long.json").write_text(json.dumps([legal_trace(trace_id="long", user=story, answer="Đáp.")],
                                                   ensure_ascii=False), encoding="utf-8")
    mine(Workspace.open(ws.root), [tmp_path / "long.json"])
    long = by_text(Workspace.open(ws.root), "Tôi kể chuyện")
    write_cases(ws, [draft("qa-c", long["id"], question=long["user"]["text"])])
    assert [p.rule for p in build(Workspace.open(ws.root)).problems] == ["BLD-not-clean"]


def test_rewritten_question_flagged(ws):
    write_cases(ws, [draft("qa-a", by_text(ws, "Tôi là")["id"], question="Ly hôn thế nào?")])
    case = build(ws).cases[0]
    assert case["question"] == "Ly hôn thế nào?" and case["rewritten"] is True


def test_unknown_from_and_duplicates(ws):
    known = by_text(ws, "Thời hạn cấp đổi")["id"]
    write_cases(ws, [draft("qa-a", "q-000000000000"), draft("qa-b", known), draft("qa-b", known),
                     draft("qa-c", by_text(ws, "Không đội")["id"], question="Thời hạn cấp đổi sổ đỏ?")])
    rules = sorted(p.rule for p in build(ws).problems)
    assert rules == ["BLD-duplicate-question", "BLD-unknown-from", "SCH-duplicate-id"]


def test_conversation_skipped_with_warning(ws):
    conversation = {"case_id": "conv-a", "kind": "conversation", "origin": "authored", "persona": "citizen",
                    "domain": "land", "job": "ask", "input": {"mode": "live", "turns": [{"n": 1}]}}
    write_cases(ws, [conversation])
    data = plan_data(kinds=["qa", "retrieval", "conversation"])
    (ws.root / "plan.yaml").write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    built = build(ws)
    assert built.cases == [] and [(p.rule, p.severity) for p in built.problems] == [("BLD-conversation-later", "warning")]


def test_case_sha_ignores_engine_owned_keys():
    case = {"case_id": "a", "question": "Q?", "expected": {"behavior": "answer"}}
    assert case_sha({**case, "split": "test", "eligible": True}) == case_sha(case)
    assert case_sha({**case, "question": "Q2?"}) != case_sha(case)


def test_build_is_deterministic_and_records_draft_origins(ws):
    question = by_text(ws, "Thời hạn cấp đổi")
    kept = draft("qa-a", question["id"])
    kept["expected"].update(reference_answer=question["answer"]["text"], evidence={"required": question["cited"]})
    edited = draft("qa-b", by_text(ws, "Thủ tục tách")["id"])
    edited["expected"]["reference_answer"] = "Một câu trả lời khác."
    write_cases(ws, [kept, edited])
    first = build(ws)
    before = (ws.root / "build" / "set.jsonl").read_bytes()
    assert build(Workspace.open(ws.root)) and (ws.root / "build" / "set.jsonl").read_bytes() == before
    assert first.cases[0]["drafts"] == {"behavior": "llm_drafted", "evidence": "imported", "reference_answer": "imported"}
    assert first.cases[1]["drafts"]["reference_answer"] == "llm_drafted"
