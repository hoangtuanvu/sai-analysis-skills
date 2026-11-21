"""One trace, one masked turn: its place in the session, the user's words, the answer, the tools and what they found,
with nothing personal left. Every trace here is synthetic (tests/legal.py)."""

import hashlib
import json
import re

import pytest
from sai_evalset.load import normalize
from sai_evalset.packs import get_pack
from sai_evalset.turns import TurnContext, sessions_of, turn_of

from tests.legal import (ATTACHED_BLOCK, CONTEXT_BLOCK, DRAFT, GET, ID_PATTERN, PLANTED, SEARCH, SEARCH_RESULT, WEB,
                         langchain_trace, leaked, legal_trace, no_user_trace)

VN = get_pack("vn-legal")


def context(pattern: str | None = ID_PATTERN, **changes) -> TurnContext:
    values = dict(source="S1", masker=VN.masker(), pack=VN, evidence_tools=(SEARCH,),
                  id_pattern=re.compile(pattern) if pattern else None, web_tools=(WEB,), drafting_tools=(DRAFT,),
                  max_verbatim_user_chars=400)
    values.update(changes)
    return TurnContext(**values)


def turn(raw: dict, ctx: TurnContext | None = None):
    return turn_of(normalize(raw, raw["id"], "x.json"), ctx or context())


ANSWER = "Theo khoản 1 Điều 7 Luật 31/2099/QH99, không quá 15 ngày làm việc."


def test_turn_of_reads_user_answer_tools():
    raw = legal_trace(trace_id="trace-1", user="Cấp đổi sổ đỏ mất bao lâu?", answer=ANSWER,
                      history=[("Chào bạn.", "Chào bạn, tôi giúp gì được?"), ("Tôi hỏi về đất.", "Bạn cứ hỏi.")],
                      tools=[(SEARCH, {"q": "cấp đổi"}, SEARCH_RESULT),
                             (GET, {"id": "31/2099/QH99#d7.k1"}, "Error: status_code: 500")])
    got = turn(raw)
    assert got["k"] == 3 and got["kind"] == "turn" and got["source"] == "S1" and got["trace"] == "trace-1"
    assert got["user"] == {"text": "Cấp đổi sổ đỏ mất bao lâu?", "chars": len("Cấp đổi sổ đỏ mất bao lâu?")}
    assert got["answer"]["text"] == ANSWER and got["answer"]["observation"] == "gen-final"
    assert [(t["name"], t["ok"]) for t in got["tools"]] == [(SEARCH, True), (GET, False)]
    assert "failed" in got["flags"] and got["id"].startswith("t-") and len(got["id"]) == 14
    assert got["prompt_tokens_max"] == 5000 and got["asked_on"] == "2026-01-05"


def test_turn_of_reads_retrieved_and_cited():
    raw = legal_trace(trace_id="trace-2", user="Cấp đổi sổ đỏ mất bao lâu?", answer=ANSWER,
                      tools=[(SEARCH, {"q": "cấp đổi"}, SEARCH_RESULT)])
    assert turn(raw)["retrieved"] == ["31/2099/QH99#d7.k1@2099-01-01", "05/2090/QH90#d7@2090-07-01"]
    assert turn(raw, context(pattern=None))["retrieved"] == ["31/2099/QH99", "05/2090/QH90"]
    assert turn(raw)["cited"] == ["31/2099/QH99#d7.k1"]


def test_turn_of_reads_langchain_messages():
    got = turn(langchain_trace(trace_id="trace-lc", user="Vượt đèn đỏ bị phạt bao nhiêu?", answer="Phạt tiền.",
                               history=[("Chào.", "Chào bạn.")]))
    assert got["k"] == 2 and got["user"]["text"] == "Vượt đèn đỏ bị phạt bao nhiêu?"
    assert got["answer"]["text"] == "Phạt tiền."


def test_turn_of_skips_trace_without_user_message():
    assert turn(no_user_trace()) == "no-user-message"


@pytest.mark.parametrize(("block", "flag"), [(CONTEXT_BLOCK, "context"), (ATTACHED_BLOCK, "attachment")])
def test_turn_keeps_the_users_words_apart_from_the_harness_block(block, flag):
    """A harness writes the documents a user selected or attached before the user's stamped words: the question is the
    words; the block is kept apart, masked, and the turn flagged, since a case would need those documents."""
    raw = legal_trace(trace_id="wrapped", user=f"{block}[Fri 2099-06-05 22:55 GMT+7] Tóm tắt văn bản này.",
                      answer="Đây là bản tóm tắt.", stamp=False)
    got = turn(raw)
    assert got["user"]["text"] == "Tóm tắt văn bản này." and got["user"]["chars"] == len("Tóm tắt văn bản này.")
    assert flag in got["flags"] and got["user"]["context"].startswith(block.splitlines()[0])


def test_turn_of_reads_the_question_from_a_text_input():
    """A chain that traces its input as {"input": "..."} and sends no user message still asked something."""
    raw = no_user_trace("trace-input-0001")
    raw["input"] = {"input": "Thủ tục ly hôn thế nào?"}
    assert turn(raw)["user"]["text"] == "Thủ tục ly hôn thế nào?"


def test_turn_masks_planted_values():
    raw = legal_trace(trace_id="trace-3", user=f"Tôi là {PLANTED['name']}, số điện thoại {PLANTED['phone']}.",
                      answer=f"Anh ghi CCCD {PLANTED['cccd']} vào đơn.",
                      tools=[(DRAFT, {"plate": PLANTED["plate"], "address": PLANTED["address"]}, "Đã soạn.")])
    text = json.dumps(turn(raw), ensure_ascii=False)
    assert not leaked(text)
    assert "user-planted-0001" not in text and "session-a" not in text


def test_clean_flag():
    short = turn(legal_trace(trace_id="t-a", user="Vượt đèn đỏ bị phạt bao nhiêu?", answer="Phạt tiền."))
    long = turn(legal_trace(trace_id="t-b", user="Vượt đèn đỏ bị phạt bao nhiêu? " * 14, answer="Phạt tiền."))
    personal = turn(legal_trace(trace_id="t-c", user="Gọi tôi ở 0912345678 nhé.", answer="Vâng."))
    assert "clean" in short["flags"] and "clean" not in long["flags"] and "clean" not in personal["flags"]


def test_web_drafting_and_unaccented_flags():
    got = turn(legal_trace(trace_id="t-d", user="vuot den do bi phat bao nhieu", answer="Phạt tiền.",
                           tools=[(WEB, {"q": "phạt"}, "Kết quả."), (DRAFT, {"x": 1}, "Đã soạn.")]))
    assert {"web_search", "drafting", "unaccented"} <= set(got["flags"])


def test_sessions_of_orders_and_dedupes():
    asked = ["Chào.", "Tôi hỏi về đất.", "Cấp đổi mất bao lâu?"]
    traces = [legal_trace(trace_id=f"a{k}", user=asked[k - 1], answer="Đáp.",
                          history=[(asked[i], "Đáp.") for i in range(k - 1)]) for k in (3, 1, 2)]
    traces.append(legal_trace(trace_id="a2-again", user=asked[1], answer="Đáp.", history=[(asked[0], "Đáp.")]))
    traces.append(legal_trace(trace_id="b1", user="Khác.", answer="Đáp.", session="session-b"))
    sessions = sessions_of([turn(raw) for raw in traces])
    assert len(sessions) == 2
    first = next(s for s in sessions if s["session"] == hashlib.sha256(b"session-a").hexdigest()[:12])
    assert first["ks"] == [1, 2, 3] and first["complete"] and len(first["turns"]) == 3
    assert first["id"] == "s-" + first["session"] and first["kind"] == "session"
