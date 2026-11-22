"""Conversations built at turn k: lead-ins from a mined session or written, replayed or live, and a qa case asked
again at the last turn. The sessions are made up, the laws fictional (…/2099), and the one name is PLANTED's."""

import copy
import json
from datetime import date

import pytest
import yaml
from sai_evalset.build import BUILT, build
from sai_evalset.candidates import load_candidates
from sai_evalset.conversation import lead_in_key
from sai_evalset.mine import mine
from sai_evalset.turns import short_hash
from sai_evalset.workspace import Workspace

from tests.legal import PLANTED, SEARCH, SEARCH_RESULT, legal_trace
from tests.plans import plan_data

ASKED = ["Chào bạn, tôi muốn hỏi về đất đai.", "Sổ đỏ nhà tôi bị rách.", "Tôi cần làm gì trước?",
         "Cấp đổi sổ đỏ mất bao lâu?", "Cần mang giấy tờ gì?"]
ANSWERS = ["Bạn cứ hỏi.", "Bạn có thể đề nghị cấp đổi.", "Bạn nộp đơn trước.",
           "Theo khoản 1 Điều 7 Luật 31/2099/QH99, không quá 15 ngày làm việc.", "Đơn và sổ cũ."]
LOOKUP = [(SEARCH, {"q": "cấp đổi"}, SEARCH_RESULT)]
LONG_RESULT = ("31/2099/QH99#d7.k1@2099-01-01: Thời hạn cấp đổi là 15 ngày làm việc. " * 60)[:3000]
PLANTED_TURN = f"Tôi là {PLANTED['name']}, sổ đỏ bị rách."
LEAD_INS = [{"user": {"text": ASKED[i]}, "assistant": {"text": ANSWERS[i]}} for i in range(4)]
R9 = {"id": "r9", "text": "Không hỏi lại điều người dùng đã nói", "weight": "important"}


def session(name, asked, answers, *, ks=None, tools=None):
    """A session's traces, one per turn exported (`ks`, every turn by default), each with the turns before it."""
    return [legal_trace(trace_id=f"{name}-{k}", session=name, user=asked[k - 1], answer=answers[k - 1],
                        history=[(asked[i], answers[i]) for i in range(k - 1)], tools=(tools or {}).get(k, ()))
            for k in ks or range(1, len(asked) + 1)]


CLEAN, GAP, SHORT = ("s-" + short_hash(name) for name in ("session-clean", "session-gap", "session-short"))


@pytest.fixture
def ws(tmp_path):
    ws = Workspace.create(tmp_path / "set", pack="vn-legal", label="Synthetic", seed=7, today=date(2099, 6, 1))
    plan = plan_data(kinds=["qa", "retrieval", "conversation"])
    (ws.root / "plan.yaml").write_text(yaml.safe_dump(plan, allow_unicode=True), encoding="utf-8")
    traces = (session("session-clean", ASKED, ANSWERS, tools={4: LOOKUP, 5: LOOKUP})
              + session("session-gap", ASKED[:4], ANSWERS[:4], ks=(1, 2, 4))
              + session("session-short", ["Thời hạn cấp đổi sổ đỏ?", "Nộp hồ sơ ở đâu?", "Lệ phí bao nhiêu?"],
                        ["Mười lăm ngày.", "Tại bộ phận một cửa.", "Theo quy định của tỉnh."],
                        tools={1: [(SEARCH, {"q": "thời hạn"}, LONG_RESULT)]})
              + session("session-p", [PLANTED_TURN], [ANSWERS[1]]))
    (tmp_path / "t.json").write_text(json.dumps(traces, ensure_ascii=False), encoding="utf-8")
    mine(Workspace.open(ws.root), [tmp_path / "t.json"])
    return Workspace.open(ws.root)


def run(ws, drafts):
    (ws.root / "cases" / "conv.yaml").write_text(yaml.safe_dump(drafts, allow_unicode=True, sort_keys=False),
                                                 encoding="utf-8")
    return build(ws)


def compiled(built, case_id):
    return next(case for case in built.cases if case["case_id"] == case_id)


def problems(built, case_id):
    return [(p.rule, p.severity) for p in built.problems if p.where.endswith(f" {case_id}")]


def conversation(case_id, given, **changes):
    draft = {"case_id": case_id, "kind": "conversation", "origin": "log", "persona": "citizen", "domain": "land",
             "job": "ask", "input": given}
    if "inherits" not in changes:                                # an inheriting draft takes its parent's
        draft["expected"] = {"behavior": "answer", "evidence": {"required": ["31/2099/QH99#d7.k1"]}}
    draft.update(changes)
    return draft


def written(case_id, *lead_ins, target="Cấp đổi sổ đỏ mất bao lâu?", mode="replay", **changes):
    turns = [{"n": n, **copy.deepcopy(turn)} for n, turn in enumerate(lead_ins, 1)]
    turns.append({"n": len(turns) + 1, **({"user": {"text": target}} if target else {})})
    return conversation(case_id, {"mode": mode, "turns": turns}, **{"origin": "authored", **changes})


def parent_qa(**changes):
    draft = {"case_id": "qa-land-0001", "kind": "qa", "origin": "authored", "question": "Thời hạn cấp đổi sổ đỏ?",
             "persona": "citizen", "domain": "land", "job": "ask", "as_of": "2099-06-01",
             "expected": {"behavior": "answer", "evidence": {"required": ["31/2099/QH99#d7.k1"]},
                          "rubric": [{"id": "r1", "text": "Nêu đúng 15 ngày làm việc", "weight": "essential"}]}}
    draft.update(changes)
    return draft


def by_text(ws, text):
    return next(record["id"] for record in load_candidates(ws).values()
                if record["kind"] == "turn" and record["user"]["text"].startswith(text))


def test_session_lead_ins_compile_in_replay(ws):
    case = compiled(run(ws, [conversation("conv-a", {"mode": "replay", "session": CLEAN, "k": 5})]), "conv-a")
    turns = case["input"]["turns"]
    assert case["input"]["target_turn"] == 5 and [t["n"] for t in turns] == [1, 2, 3, 4, 5]
    assert [t["assistant"]["text"] for t in turns[:4]] == ANSWERS[:4] and "assistant" not in turns[4]
    assert [t["user"]["text"] for t in turns] == ASKED and {t["user"]["origin"] for t in turns} == {"log"}
    assert case["question"] == ASKED[4] and [s["turn"] for s in case["sources"]] == [1, 2, 3, 4, 5]
    assert "turn_5_plus" in case["slices"] and case["rewritten"] is False


def test_session_with_a_missing_turn(ws):
    built = run(ws, [conversation("conv-gap", {"mode": "replay", "session": GAP, "k": 5})])
    found = [p.message for p in built.problems if p.rule == "CNV-k-past-end"]
    assert len(found) == 1 and "the session holds k=1, 2, 4: k=3 is missing" in found[0]
    assert all(case["case_id"] != "conv-gap" for case in built.cases)


def test_k_past_the_session_end(ws):
    built = run(ws, [conversation("conv-short", {"mode": "replay", "session": SHORT, "k": 5})])
    found = [p.message for p in built.problems if p.rule == "CNV-k-past-end"]
    assert len(found) == 1 and "the session holds k=1..3: k=5 is past its end" in found[0]


def test_unknown_sessions_and_sources(ws):
    built = run(ws, [conversation("conv-x", {"mode": "replay", "session": "s-000000000000", "k": 5})])
    assert ("BLD-unknown-from", "error") in problems(built, "conv-x")
    lead = {"user": {"source": CLEAN}, "assistant": {"text": "Vâng."}}
    assert ("BLD-from-kind", "error") in problems(run(ws, [written("conv-y", lead)]), "conv-y")


def test_live_mode_keeps_user_turns_only(ws):
    case = compiled(run(ws, [conversation("conv-live", {"mode": "live", "session": CLEAN, "k": 5})]), "conv-live")
    assert case["input"]["mode"] == "live" and all("assistant" not in t for t in case["input"]["turns"])
    assert "has_tool_history" not in case["slices"]


def test_inherits_puts_the_parent_question_last(ws):
    conv = written("conv-k5", *LEAD_INS, target=None, inherits="qa-land-0001", expected={"rubric": [R9]})
    built = run(ws, [parent_qa(), conv])
    case, qa = compiled(built, "conv-k5"), compiled(built, "qa-land-0001")
    last = case["input"]["turns"][-1]
    assert last["n"] == 5 and last["user"]["text"] == qa["question"] == case["question"]
    assert last["user"]["origin"] == "authored" and "assistant" not in last
    assert case["expected"] == {**qa["expected"], "rubric": qa["expected"]["rubric"] + [R9]}
    assert case["as_of"] == qa["as_of"] and "turn_5_plus" in case["slices"]


def test_inherited_target_must_ask_the_parent_question(ws):
    conv = written("conv-k5", *LEAD_INS, target="Thủ tục tách thửa?", inherits="qa-land-0001",
                   expected={"rubric": [R9]})
    built = run(ws, [parent_qa(), conv])
    assert ("CNV-target", "error") in problems(built, "conv-k5")
    assert all(case["case_id"] != "conv-k5" for case in built.cases)
    again = written("conv-k5", *LEAD_INS, target="thoi han cap doi so do?", inherits="qa-land-0001")
    assert compiled(run(ws, [parent_qa(), again]), "conv-k5")["question"] == "Thời hạn cấp đổi sổ đỏ?"


def test_inherited_ids_stay_unique(ws):
    conv = written("conv-k5", *LEAD_INS, target=None, inherits="qa-land-0001",
                   expected={"rubric": [{**R9, "id": "r1"}]})
    assert ("SCH-duplicate-id", "error") in problems(run(ws, [parent_qa(), conv]), "conv-k5")


def test_a_parent_that_isnt_there_is_a_broken_link(ws):
    conv = written("conv-k5", *LEAD_INS, target=None, inherits="qa-nope")
    assert ("SCH-link", "error") in problems(run(ws, [conv]), "conv-k5")


def test_unclean_messages_must_be_written(ws):
    planted = by_text(ws, "Tôi là")
    lead = {"user": {"source": planted}, "assistant": {"text": ANSWERS[1]}}
    assert ("BLD-not-clean", "error") in problems(run(ws, [written("conv-p", lead)]), "conv-p")
    lead["user"]["text"] = "Tôi là ông A, sổ đỏ bị rách."
    case = compiled(run(ws, [written("conv-p", lead)]), "conv-p")
    assert case["input"]["turns"][0]["user"]["origin"] == "authored" and case["rewritten"] is True
    assert PLANTED["name"] not in json.dumps(case, ensure_ascii=False)


def test_a_recorded_substitution_keeps_a_log_origin(ws):
    (ws.root / "privacy.yaml").write_text('hide: []\nsubstitutions:\n  - {from: "<name>", to: "ông A"}\n',
                                          encoding="utf-8")
    planted = by_text(ws, "Tôi là")
    lead = {"user": {"source": planted, "text": "Tôi là ông A, sổ đỏ bị rách."}, "assistant": {"text": ANSWERS[1]}}
    case = compiled(run(ws, [written("conv-p", lead)]), "conv-p")
    assert case["input"]["turns"][0]["user"]["origin"] == "log" and case["rewritten"] is False
    assert [s["candidate"] for s in case["sources"]] == [planted]
    lead["user"].update(text="Sổ đỏ của tôi bị rách.", origin="log")
    assert ("CNV-log-altered", "error") in problems(run(ws, [written("conv-p", lead)]), "conv-p")


def test_replayed_tool_results_and_cuts(ws):
    built = run(ws, [conversation("conv-long", {"mode": "replay", "session": SHORT, "k": 3})])
    call = compiled(built, "conv-long")["input"]["turns"][0]["assistant"]["tool_calls"][0]
    assert call["name"] == SEARCH and len(call["result"]) == 2000 and call["ok"] is True
    assert problems(built, "conv-long") == [("CNV-replay-cut", "warning")]


def test_has_tool_history_slice(ws):
    built = run(ws, [conversation("conv-3", {"mode": "replay", "session": CLEAN, "k": 3}),
                     conversation("conv-5", {"mode": "replay", "session": CLEAN, "k": 5})])
    assert "has_tool_history" not in compiled(built, "conv-3")["slices"]
    assert "has_tool_history" in compiled(built, "conv-5")["slices"]


def test_copies_value_is_verbatim_and_not_a_mask(ws):
    def asking(value):
        leads = [{"user": {"text": "Chào bạn."}, "assistant": {"text": "Bạn cứ hỏi."}},
                 {"user": {"text": "Họ hẹn tôi 15 ngày, gọi số <phone>."}, "assistant": {"text": "Vâng."}}]
        check = {"id": "c1", "type": "copies_value", "value": value, "from_turn": 2}
        return written("conv-c", *leads, expected={"behavior": "answer", "checks": [check],
                                                   "evidence": {"required": ["31/2099/QH99#d7.k1"]}})
    assert problems(run(ws, [asking("15 ngày")]), "conv-c") == []
    assert ("SCH-copies-value", "error") in problems(run(ws, [asking("16 ngày")]), "conv-c")
    assert ("SCH-copies-value", "error") in problems(run(ws, [asking("<phone>")]), "conv-c")
    check = {"id": "c1", "type": "copies_value", "value": "15 ngày", "from_turn": 1}
    qa = parent_qa(question="Hồ sơ hẹn 15 ngày, đúng không?",
                   expected={"behavior": "answer", "checks": [check], "evidence": {"required": ["31/2099/QH99#d7.k1"]}})
    assert problems(run(ws, [qa]), "qa-land-0001") == []         # a qa case's turn 1 is its question


def test_lead_in_key(ws):
    built = run(ws, [parent_qa(), conversation("conv-a", {"mode": "replay", "session": CLEAN, "k": 5})])
    assert lead_in_key(compiled(built, "conv-a"), ws.pack) == "\n".join(ws.pack.fold(text) for text in ASKED[:4])
    assert lead_in_key(compiled(built, "qa-land-0001"), ws.pack) is None


def test_conversations_build_deterministically(ws):
    drafts = [parent_qa(), conversation("conv-a", {"mode": "replay", "session": CLEAN, "k": 5}),
              written("conv-k5", *LEAD_INS, target=None, inherits="qa-land-0001", expected={"rubric": [R9]})]
    run(ws, drafts)
    first = (ws.root / BUILT).read_bytes()
    run(ws, drafts[::-1])                                        # a conversation before the case it inherits
    assert (ws.root / BUILT).read_bytes() == first and b"conv-k5" in first


def test_replayed_tool_arguments_cut_when_mined(tmp_path):
    """A tool call's arguments cut when mined are CNV-replay-cut too, and chat writes them as valid JSON."""
    from sai_evalset.exports.chat import messages

    ws = Workspace.create(tmp_path / "set", pack="vn-legal", label="Synthetic", seed=7, today=date(2099, 6, 1))
    (ws.root / "plan.yaml").write_text(yaml.safe_dump(plan_data(kinds=["qa", "retrieval", "conversation"]),
                                                      allow_unicode=True), encoding="utf-8")
    traces = session("session-args", ["Thời hạn cấp đổi sổ đỏ?", "Nộp hồ sơ ở đâu?"],
                     ["Mười lăm ngày.", "Tại bộ phận một cửa."],
                     tools={1: [(SEARCH, {"q": "thời hạn cấp đổi " * 60}, "Không thấy.")]})
    (tmp_path / "t.json").write_text(json.dumps(traces, ensure_ascii=False), encoding="utf-8")
    mine(Workspace.open(ws.root), [tmp_path / "t.json"])
    built = run(Workspace.open(ws.root), [conversation("conv-args", {"mode": "replay", "session": "s-" +
                                                                     short_hash("session-args"), "k": 2})])
    assert problems(built, "conv-args") == [("CNV-replay-cut", "warning")]
    calls = [call for message in messages(compiled(built, "conv-args")) for call in message.get("tool_calls") or []]
    assert calls and all(isinstance(json.loads(call["function"]["arguments"]), dict | str) for call in calls)
