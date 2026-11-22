"""Conversation drafts, variants and documents, held to the case model. Every draft here is made up, and the laws are
fictional (…/2099)."""

from sai_evalset.model import validate_case, validate_plan
from sai_evalset.packs import get_pack

from tests.plans import plan_data, qa_draft

VN = get_pack("vn-legal")
PLAN = validate_plan(plan_data(kinds=["qa", "retrieval", "conversation"]), pack=VN)[0]
DOC = {"ref": "src:user-docs:ket-luan-01", "role": "selected", "name": "Kết luận số 01 năm 2099.pdf"}


def rules(draft) -> list[str]:
    return sorted({p.rule for p in validate_case(draft, where="cases/conv.yaml#1", plan=PLAN, pack=VN, lists={})})


def conversation(**changes) -> dict:
    """Five turns replayed: four written lead-ins with their replies, and the target asked at turn 5."""
    turns = [{"n": n, "user": {"text": f"Câu hỏi số {n}?"}, "assistant": {"text": f"Đáp {n}."}} for n in range(1, 5)]
    draft = {"case_id": "conv-k5-0001", "kind": "conversation", "origin": "composed", "persona": "citizen",
             "domain": "land", "job": "ask",
             "input": {"mode": "replay", "turns": turns + [{"n": 5, "user": {"text": "Cấp đổi sổ đỏ mất bao lâu?"}}]},
             "expected": {"behavior": "answer", "evidence": {"required": ["31/2099/QH99#d7.k1"]}}}
    draft.update(changes)
    return draft


def inheriting(**changes) -> dict:
    """The qa case qa-land-0001 asked again at turn 5: its question and expectations are the parent's."""
    draft = conversation(inherits="qa-land-0001",
                         expected={"rubric": [{"id": "r9", "text": "Không nhắc lại", "weight": "important"}]}, **changes)
    draft["input"]["turns"][-1] = {"n": 5}
    return draft


def test_valid_conversation_drafts_pass():
    assert rules(conversation()) == []
    assert rules(conversation(input={"mode": "replay", "session": "s-0123456789ab", "k": 5})) == []
    assert rules(inheriting()) == []
    sourced = conversation()
    sourced["input"]["turns"][0] = {"n": 1, "user": {"source": "t-0123456789ab", "origin": "log"},
                                    "assistant": {"source": "t-0123456789ab"}}
    assert rules(sourced) == []


def test_turns_numbered_one_to_n():
    draft = conversation(input={"mode": "replay", "turns": [
        {"n": 1, "user": {"text": "A?"}, "assistant": {"text": "a."}},
        {"n": 2, "user": {"text": "B?"}, "assistant": {"text": "b."}},
        {"n": 4, "user": {"text": "C?"}}]})
    assert "CNV-numbering" in rules(draft)


def test_the_target_is_the_last_user_turn():
    replied = conversation()
    replied["input"]["turns"][-1]["assistant"] = {"text": "x."}
    assert "CNV-target" in rules(replied)
    wordless = conversation()
    wordless["input"]["turns"][-1] = {"n": 5}
    assert "CNV-target" in rules(wordless)


def test_replay_needs_replies_and_live_has_none():
    unreplied = conversation()
    del unreplied["input"]["turns"][1]["assistant"]
    assert "CNV-replay-reply" in rules(unreplied)
    live = conversation()
    live["input"]["mode"] = "live"
    assert "CNV-live-reply" in rules(live)
    calling = conversation()
    calling["input"]["mode"] = "live"
    for turn in calling["input"]["turns"][:-1]:
        turn["assistant"] = {"tool_calls": [{"name": "mcp__law__search", "args": "{}"}]}
    assert "CNV-live-reply" in rules(calling)
    for turn in calling["input"]["turns"][:-1]:
        del turn["assistant"]
    assert rules(calling) == []


def test_message_fields():
    for key, value, rule in (("origin", "web", "SCH-bad-value"), ("source", "x-1", "SCH-bad-value"),
                             ("text", "", "SCH-bad-value"), ("role", "user", "SCH-unknown-field")):
        draft = conversation()
        draft["input"]["turns"][0]["user"][key] = value
        assert rule in rules(draft), key
    nameless = conversation()
    nameless["input"]["turns"][0]["assistant"]["tool_calls"] = [{"args": "{}"}]
    assert "SCH-bad-value" in rules(nameless)


def test_input_has_turns_or_a_session():
    both = conversation()
    both["input"].update(session="s-0123456789ab", k=5)
    assert "SCH-bad-value" in rules(both)
    assert "SCH-bad-value" in rules(conversation(input={"mode": "replay"}))
    assert "SCH-bad-value" in rules(conversation(input={"session": "s-0123456789ab", "k": 5}))
    assert "SCH-bad-value" in rules(conversation(input={"mode": "replay", "session": "s-1", "k": 5}))
    assert "SCH-bad-value" in rules(conversation(input={"mode": "replay", "session": "s-0123456789ab", "k": 1}))


def test_inherits_adds_only_rubric_and_checks():
    with_behavior = inheriting()
    with_behavior["expected"]["behavior"] = "answer"
    assert "SCH-inherits-expected" in rules(with_behavior)
    assert "SCH-inherits-expected" in rules(inheriting(as_of="2099-01-01"))
    assert "SCH-bad-value" in rules(qa_draft(inherits="qa-land-0002"))
    unpaired = conversation()
    del unpaired["expected"]
    assert "SCH-missing-field" in rules(unpaired)            # without inherits, a conversation says what it expects


def test_a_conversation_has_no_question_field():
    assert "SCH-bad-value" in rules(conversation(question="Cấp đổi sổ đỏ mất bao lâu?"))
    assert "SCH-bad-value" in rules(conversation(origin="log", **{"from": "s-0123456789ab"}))


def test_documents_shape_and_place():
    assert rules(qa_draft(documents=[DOC])) == []
    assert "SCH-bad-value" in rules(qa_draft(documents=[{**DOC, "role": "uploaded"}]))
    assert "SCH-bad-value" in rules(qa_draft(documents=[{**DOC, "name": ""}]))
    assert "VN-not-canonical" in rules(qa_draft(documents=[{**DOC, "ref": "15/2099/ND-CP"}]))
    retrieval = {"case_id": "ret-land-0001", "kind": "retrieval", "origin": "authored", "question": "Thời hạn cấp đổi?",
                 "domain": "land", "expected": {"evidence": {"required": ["31/2099/QH99#d7.k1"]}}, "documents": [DOC]}
    assert "SCH-bad-value" in rules(retrieval)
    assert "SCH-bad-value" in rules(conversation(documents=[DOC]))
    on_a_turn = conversation()
    on_a_turn["input"]["turns"][0]["user"]["documents"] = [DOC]
    assert rules(on_a_turn) == []


def test_variants_take_their_parents_expectations():
    variant = {"case_id": "qa-land-0001-colloquial", "kind": "qa", "origin": "variant",
               "question": "sổ đỏ cấp lại mất bao lâu vậy?"}
    assert "SCH-missing-field" in rules(variant)
    variant["variant_of"] = "qa-land-0001"
    assert rules(variant) == []
    assert "SCH-variant-expected" in rules({**variant, "expected": {"behavior": "answer"}})
    assert "SCH-bad-value" in rules(qa_draft(variant_of="qa-land-0002"))   # only a variant names the case it rewords
