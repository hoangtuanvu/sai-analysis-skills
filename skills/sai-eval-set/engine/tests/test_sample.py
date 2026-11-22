"""sample v2: conversation stubs asking a qa case again at turn k after lead-ins drawn from mined turns, document turns
once the corpus map names their documents, and the forbidden evidence the status table implies. Every session and
question here is made up, and the laws fictional (…/2099). Part 1's sample tests are in test_build.py."""

import json
import os
from datetime import date

import pytest
import yaml
from sai_evalset.build import build
from sai_evalset.candidates import load_candidates
from sai_evalset.imports import import_table
from sai_evalset.mine import mine
from sai_evalset.refusals import Refusal
from sai_evalset.sample import sample
from sai_evalset.workspace import Workspace

from tests.legal import ATTACHED_BLOCK, CONTEXT_BLOCK, legal_trace
from tests.plans import plan_data
from tests.traces import cli

ENV = {**os.environ, "SAI_TODAY": "2099-06-01"}
ASKED = ["Chào bạn, tôi muốn hỏi về đất đai.", "Sổ đỏ nhà tôi bị rách.", "Tôi cần làm gì trước?",
         "Cấp đổi sổ đỏ mất bao lâu?", "Cần mang giấy tờ gì?"]
ANSWERS = ["Bạn cứ hỏi.", "Bạn có thể đề nghị cấp đổi.", "Bạn nộp đơn trước.", "Không quá 15 ngày làm việc.",
           "Đơn và sổ cũ."]
TARGETS = [*plan_data()["targets"],
           {"id": "conv-k5", "kind": "conversation", "split": "test", "min": 2, "target": 3, "k": 5},
           {"id": "conv-k4", "kind": "conversation", "split": "test", "min": 2, "target": 3, "k": 4},
           {"id": "qa-small", "kind": "qa", "split": "dev", "min": 1, "target": 2}]
STATUS = ("id,version_from,effective_from,effective_to,status,replaced_by\n"
          "31/2099/QH99,2099-01-01,2099-01-01,2099-04-01,amended,\n"
          "31/2099/QH99,2099-04-01,2099-04-01,,in_force,\n"
          "05/2090/QH90,2090-01-01,2090-07-01,2099-01-01,repealed,31/2099/QH99\n")
CORPUS = "ref,corpus_id,name\nsrc:user-docs:ket-luan-01,u-01,Kết luận số 01 năm 2099.pdf\n"


def parent(case_id, question, domain, ref="31/2099/QH99#d7.k1"):
    return {"case_id": case_id, "kind": "qa", "origin": "authored", "question": question, "persona": "citizen",
            "domain": domain, "job": "ask", "expected": {"behavior": "answer", "evidence": {"required": [ref]}}}


PARENTS = [parent("qa-land-0001", "Thời hạn cấp đổi sổ đỏ?", "land"),
           parent("qa-land-0002", "Thủ tục tách thửa?", "land", "31/2099/QH99#d8"),
           parent("qa-traffic-0001", "Vượt đèn đỏ phạt bao nhiêu?", "traffic", "15/2099/NĐ-CP#d5.k2.a")]


def session(name, asked, answers, ks=None):
    """A session's traces, one per turn exported (`ks`, every turn by default), each with the turns before it."""
    return [legal_trace(trace_id=f"{name}-{k}", session=name, user=asked[k - 1], answer=answers[k - 1],
                        history=[(asked[i], answers[i]) for i in range(k - 1)]) for k in ks or range(1, len(asked) + 1)]


OPENERS = [turn for i in range(1, 9) for turn in session(f"session-{i}", [f"Xin hỏi về thủ tục số {i}."],
                                                         [f"Thủ tục số {i} gồm hai bước."])]


def make(tmp_path, traces, *, cases=PARENTS, targets=TARGETS):
    ws = Workspace.create(tmp_path / "set", pack="vn-legal", label="Synthetic", seed=7, today=date(2099, 6, 1))
    plan = plan_data(kinds=["qa", "retrieval", "conversation"], targets=targets)
    (ws.root / "plan.yaml").write_text(yaml.safe_dump(plan, allow_unicode=True), encoding="utf-8")
    (ws.root / "cases" / "qa.yaml").write_text(yaml.safe_dump(cases, allow_unicode=True, sort_keys=False),
                                               encoding="utf-8")
    if traces:
        (tmp_path / "traces.json").write_text(json.dumps(traces, ensure_ascii=False), encoding="utf-8")
        mine(Workspace.open(ws.root), [tmp_path / "traces.json"])
    return Workspace.open(ws.root)


def stubs_of(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def turn_ids(ws):
    return {record["trace"]: record["id"] for record in load_candidates(ws).values() if record["kind"] == "turn"}


def test_conversation_stubs_inherit_qa_parents(tmp_path):
    ws = make(tmp_path, session("session-long", ASKED, ANSWERS) + OPENERS)
    path, count = sample(ws, cell="conv-k5")
    stubs = stubs_of(path)
    parents = {p["case_id"]: p for p in PARENTS}
    assert count == 3 and sorted(stub["inherits"] for stub in stubs) == sorted(parents)
    for stub in stubs:
        turns, mine_ = stub["input"]["turns"], parents[stub["inherits"]]
        assert (stub["kind"], stub["origin"], stub["input"]["mode"]) == ("conversation", "composed", "replay")
        assert [stub[key] for key in ("persona", "domain", "job")] == [mine_[key] for key in ("persona", "domain", "job")]
        assert [t["n"] for t in turns] == [1, 2, 3, 4, 5] and turns[-1] == {"n": 5}
        assert all(t["user"]["source"] == t["assistant"]["source"] for t in turns[:4])
    built = build(Workspace.open(ws.root))
    assert [p for p in built.problems if p.severity == "error"] == []
    assert {stub["case_id"] for stub in stubs} <= {case["case_id"] for case in built.cases}


def test_lead_ins_come_from_one_session_when_one_is_long_enough(tmp_path):
    ws = make(tmp_path, session("session-long", ASKED, ANSWERS) + OPENERS)
    turns = stubs_of(sample(ws, cell="conv-k5", n=1)[0])[0]["input"]["turns"]
    ids = turn_ids(ws)
    assert [t["user"]["source"] for t in turns[:4]] == [ids[f"session-long-{k}"] for k in range(1, 5)]


def test_conversation_sample_with_gaps_and_unclean_turns(tmp_path):
    long = "Tôi muốn hỏi thêm về đất. " * 20                       # over 400 characters: never used word for word
    ws = make(tmp_path, session("session-gap", ASKED[:4], ANSWERS[:4], ks=(1, 2, 4)) + session("session-x", [long],
                                                                                               ["Vâng."]))
    ids = turn_ids(ws)
    usable = {ids["session-gap-1"], ids["session-gap-2"], ids["session-gap-4"]}
    turns = stubs_of(sample(ws, cell="conv-k4", n=1)[0])[0]["input"]["turns"]
    assert {t["user"]["source"] for t in turns[:3]} == usable
    with pytest.raises(Refusal) as caught:
        sample(ws, cell="conv-k5", n=1)
    assert caught.value.key == "lead-ins-too-few" and "only 3 fit" in str(caught.value)


def test_document_turns_join_once_the_corpus_map_names_their_documents(tmp_path):
    traces = [legal_trace(trace_id=f"doc-{n}", session=f"session-doc-{n}", stamp=False, answer="Đây là tóm tắt.",
                          user=f"{block}[Fri 2099-06-05 22:55 GMT+7] Tóm tắt văn bản số {n}.")
              for n, block in enumerate((CONTEXT_BLOCK, ATTACHED_BLOCK))]
    ws = make(tmp_path, traces, cases=[])
    with pytest.raises(Refusal) as caught:
        sample(ws, cell="qa-test", n=1)
    assert caught.value.key == "pool-too-small"                    # no corpus map: neither turn is drawn
    (tmp_path / "corpus_map.csv").write_text(CORPUS, encoding="utf-8")
    assert cli("inputs", ws.root, tmp_path / "corpus_map.csv", "--kind", "corpus_map", env=ENV).returncode == 0
    mine(Workspace.open(ws.root), [tmp_path / "traces.json"])
    stubs = stubs_of(sample(Workspace.open(ws.root), cell="qa-test", n=1)[0])
    assert stubs[0]["from"] == turn_ids(ws)["doc-0"]               # doc-1 attached a file the map doesn't name
    assert stubs[0]["documents"] == [{"ref": "src:user-docs:ket-luan-01", "role": "selected",
                                      "name": "Kết luận số 01 năm 2099.pdf"}]


def test_forbidden_evidence_is_proposed_from_the_status_table(tmp_path):
    ws = make(tmp_path, [], cases=[])
    (tmp_path / "status.csv").write_text(STATUS, encoding="utf-8")
    assert cli("inputs", ws.root, tmp_path / "status.csv", "--kind", "status", env=ENV).returncode == 0
    (tmp_path / "q.csv").write_text('Câu hỏi,Trả lời\n"Thời hạn cấp đổi sổ đỏ?","Theo khoản 1 Điều 7 Luật '
                                    '31/2099/QH99, 15 ngày làm việc."\n', encoding="utf-8")
    import_table(Workspace.open(ws.root), tmp_path / "q.csv", "question=Câu hỏi,answer=Trả lời")
    path, _ = sample(Workspace.open(ws.root), cell="qa-test", n=1)
    text = path.read_text(encoding="utf-8")
    stub = yaml.safe_load(text)[0]
    assert stub["expected"]["evidence"]["required"] == ["31/2099/QH99#d7.k1"]
    assert stub["expected"]["evidence"]["forbidden"] == ["31/2099/QH99#d7.k1@2099-01-01", "05/2090/QH90"]
    assert "forbidden evidence is proposed from inputs/status.csv" in text
    stub.update(persona="citizen", domain="land", job="ask")
    path.write_text(yaml.safe_dump([stub], allow_unicode=True), encoding="utf-8")
    assert "VN-required-forbidden-overlap" not in {p.rule for p in build(Workspace.open(ws.root)).problems}


def test_a_drafted_target_refuses_instead_of_writing_an_empty_file(tmp_path):
    ws = make(tmp_path, [], cases=[parent("qa-small-0001", "Thời hạn cấp đổi sổ đỏ?", "land"),
                                   parent("qa-small-0002", "Thủ tục tách thửa?", "land")])
    with pytest.raises(Refusal) as caught:
        sample(ws, cell="qa-small")
    assert caught.value.key == "sampled-enough" and "qa-small has 2 drafts" in str(caught.value)
    assert not (ws.root / "cases" / "sampled-qa-small.yaml").exists()


LONG = "Cho tôi hỏi thêm một chút về thủ tục hành chính số {i} ở phường mình."     # 8 words or more: a history key


def openers(n, text=LONG):
    return [turn for i in range(1, n + 1) for turn in session(f"session-o{i}", [text.format(i=i)],
                                                              [f"Thủ tục số {i} gồm hai bước."])]


def lead_in_ids(stub):
    return [turn["user"]["source"] for turn in stub["input"]["turns"][:-1]]


def test_composed_lead_ins_never_tie_a_fifth_of_the_target_into_one_cluster(tmp_path):
    """check's rule: no history replayed by more than a fifth of a split's conversations, and one cluster no more than
    a tenth of the set. A lead-in turn, its session or its words (8 words or more) shared by two conversations ties
    them into one cluster, so sample shares them among at most a fifth of the target's conversations."""
    from sai_evalset.clusters import clusters_of
    parents = [parent(f"qa-land-{i:04d}", f"Câu hỏi số {i} về đất đai?", "land", f"31/2099/QH99#d{10 + i}")
               for i in range(1, 11)]
    ws = make(tmp_path, openers(16), cases=parents)
    path, count = sample(ws, cell="conv-k4", n=10)                 # 10 × 3 lead-ins from 16 turns: some are shared
    stubs = stubs_of(path)
    assert count == 10 and all(len(set(lead_in_ids(stub))) == 3 for stub in stubs)
    talks = [case for case in build(Workspace.open(ws.root), write=False).cases if case["kind"] == "conversation"]
    sizes = {}
    for cluster in clusters_of(talks, ws.pack).values():
        sizes[cluster] = sizes.get(cluster, 0) + 1
    assert len(talks) == 10 and max(sizes.values()) <= 2           # a fifth of 10


def test_a_small_target_shares_no_lead_in(tmp_path):
    ws = make(tmp_path, openers(9))
    stubs = stubs_of(sample(ws, cell="conv-k4", n=3)[0])
    used = [turn for stub in stubs for turn in lead_in_ids(stub)]
    assert len(used) == len(set(used)) == 9                         # a fifth of 3 is under 1: each turn once


def test_lead_ins_skip_the_sets_questions_and_mask_tokens(tmp_path):
    """A turn that asks a question the set holds, or whose replay (a tool call's arguments or result) holds a mask
    token, is never a lead-in: check reports both."""
    from tests.legal import PLANTED, SEARCH
    asked = [turn for i, question in enumerate(p["question"] for p in PARENTS) for turn in
             session(f"session-q{i}", [question], ["Bạn xem Điều 7."])]
    masked = [legal_trace(trace_id="masked-1", session="session-m", user="Cho tôi hỏi một việc khác.",
                          answer="Vâng.", tools=[(SEARCH, {"q": "x"}, f"Gọi {PLANTED['phone']}")])]
    ws = make(tmp_path, asked + masked + openers(9))
    ids = turn_ids(ws)
    stubs = stubs_of(sample(ws, cell="conv-k4", n=3)[0])
    used = {turn for stub in stubs for turn in lead_in_ids(stub)}
    assert not used & {ids[f"session-q{i}-1"] for i in range(3)} and ids["masked-1"] not in used


def test_too_few_distinct_histories_refuses_saying_how_many_to_write(tmp_path):
    ws = make(tmp_path, openers(4))
    with pytest.raises(Refusal) as caught:
        sample(ws, cell="conv-k4", n=3)
    said = str(caught.value)
    assert caught.value.key == "histories-too-few" and "--n 1" in said and "write the lead-ins of 2 " in said, said
    assert not (ws.root / "cases" / "sampled-conv-k4.yaml").exists()


def test_a_second_draw_counts_the_lead_ins_drafted_before(tmp_path):
    ws = make(tmp_path, openers(3))
    path, _ = sample(ws, cell="conv-k4", n=1)
    path.rename(ws.root / "cases" / "first.yaml")
    with pytest.raises(Refusal) as caught:                         # the 3 turns are the first conversation's
        sample(Workspace.open(ws.root), cell="conv-k4", n=1)
    assert caught.value.key == "histories-too-few"


def test_a_turn_with_a_cut_tool_call_is_never_a_lead_in(tmp_path):
    from tests.legal import SEARCH
    cut = [legal_trace(trace_id="cut-args", session="session-ca", user="Cho tôi hỏi một việc khác nữa.", answer="Vâng.",
                       tools=[(SEARCH, {"q": "thủ tục " * 100}, "Không thấy.")]),
           legal_trace(trace_id="cut-result", session="session-cr", user="Cho tôi hỏi thêm một việc.", answer="Vâng.",
                       tools=[(SEARCH, {"q": "x"}, "Kết quả dài. " * 300)])]
    ws = make(tmp_path, cut + openers(9))
    ids = turn_ids(ws)
    used = {turn for stub in stubs_of(sample(ws, cell="conv-k4", n=3)[0]) for turn in lead_in_ids(stub)}
    assert not used & {ids["cut-args"], ids["cut-result"]}


def test_the_advised_n_succeeds(tmp_path):
    """histories-too-few names an --n that works: the share rests on the target's size, not on the --n asked, so it
    doesn't shrink as --n does."""
    import re
    parents = [parent(f"qa-land-{i:04d}", f"Câu hỏi số {i} về đất đai?", "land", f"31/2099/QH99#d{10 + i}")
               for i in range(1, 31)]
    big = TARGETS + [{"id": "conv-k3", "kind": "conversation", "split": "test", "min": 2, "target": 25, "k": 3}]
    ws = make(tmp_path, openers(4), cases=parents, targets=big)
    with pytest.raises(Refusal) as caught:
        sample(ws, cell="conv-k3", n=20)
    advised = int(re.search(r"--n (\d+)", str(caught.value)).group(1))
    assert advised > 2 and sample(Workspace.open(ws.root), cell="conv-k3", n=advised)[1] == advised


def test_a_turn_that_nearly_asks_a_question_the_set_holds_is_never_a_lead_in(tmp_path):
    """check's ISO-near-duplicate reads 3-gram overlap, not only exact folded words: a lead-in held to exact matches
    would bring the near-duplicate in."""
    question = "Thời hạn cấp đổi giấy chứng nhận quyền sử dụng đất ở phường là bao lâu"
    parents = [parent("qa-land-0001", question + "?", "land")] + PARENTS[1:]
    near = session("session-near", [question + " vậy bạn?"], ["Bạn xem Điều 7."])
    ws = make(tmp_path, near + openers(9), cases=parents)
    ids = turn_ids(ws)
    used = {turn for stub in stubs_of(sample(ws, cell="conv-k4", n=3)[0]) for turn in lead_in_ids(stub)}
    assert ids["session-near-1"] not in used
