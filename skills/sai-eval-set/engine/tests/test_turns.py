"""One trace, one masked turn: its place in the session, the user's words, the answer, the tools and what they found,
with nothing personal left. Every trace here is synthetic (tests/legal.py)."""

import hashlib
import json
import re
import unicodedata

import pytest
from sai_evalset.corpus import parse_corpus_map
from sai_evalset.load import normalize
from sai_evalset.packs import get_pack
from sai_evalset.turns import TurnContext, sessions_of, turn_of

from tests.legal import (ATTACHED_BLOCK, CONTEXT_BLOCK, DRAFT, GET, ID_PATTERN, PLANTED, SEARCH, SEARCH_RESULT, WEB,
                         anthropic_trace, file_agent_trace, langchain_trace, leaked, legal_trace, no_user_trace)
from tests.traces import call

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


USER_DOCS = "ref,corpus_id,name\nsrc:user-docs:ket-luan-01,u-01,Kết luận số 01 năm 2099.pdf\n"


def documents(block: str, ctx: TurnContext | None = None) -> list:
    raw = legal_trace(trace_id="docs", user=f"{block}[Fri 2099-06-05 22:55 GMT+7] Tóm tắt văn bản này.",
                      answer="Đây là bản tóm tắt.", stamp=False)
    return turn(raw, ctx)["user"]["documents"]


def test_turn_reads_the_documents_a_user_selected_or_attached():
    assert documents(CONTEXT_BLOCK) == [{"role": "selected", "name": "Kết luận số 01 năm 2099.pdf", "ref": None}]
    assert documents(ATTACHED_BLOCK) == [{"role": "attached", "name": "bao-cao-2099.docx", "ref": None}]
    corpus = parse_corpus_map(USER_DOCS.encode("utf-8"), VN)
    assert documents(CONTEXT_BLOCK, context(corpus=corpus))[0]["ref"] == "src:user-docs:ket-luan-01"


def test_document_names_are_masked():
    block = CONTEXT_BLOCK.replace("Kết luận số 01 năm 2099.pdf", f"Đơn của {PLANTED['name']}.pdf")
    raw = legal_trace(trace_id="docs", user=f"{block}[Fri 2099-06-05 22:55 GMT+7] Tóm tắt.", answer="Đây.", stamp=False)
    got = turn(raw)
    assert got["user"]["documents"][0]["name"] == "Đơn của <name>.pdf"
    assert not leaked(json.dumps(got, ensure_ascii=False))


def test_a_turn_without_a_block_has_no_documents():
    assert "documents" not in turn(legal_trace(trace_id="plain", user="Thủ tục ly hôn?", answer="Nộp đơn."))["user"]


def test_turn_of_reads_anthropic_messages():
    """M2: the model's tool_use block is a tool call, and a user message holding only a tool_result block is its result,
    not a user turn."""
    raw = anthropic_trace(trace_id="anthropic-1", user="Cấp đổi sổ đỏ mất bao lâu?",
                          answer="Không quá 15 ngày làm việc.", search_result=SEARCH_RESULT)
    got = turn(raw)
    assert got["k"] == 1 and got["user"]["text"] == "Cấp đổi sổ đỏ mất bao lâu?"
    assert [(t["name"], t["ok"]) for t in got["tools"]] == [(SEARCH, True)]
    assert got["answer"]["text"] == "Không quá 15 ngày làm việc."
    assert got["retrieved"] == ["31/2099/QH99#d7.k1@2099-01-01", "05/2090/QH90#d7@2090-07-01"]


def test_stored_text_is_nfc_in_every_pack():
    """M1: the generic pack masks as sai-trace-review does, without reading NFC, yet what a candidate stores is NFC."""
    nfd = unicodedata.normalize("NFD", "Vượt đèn đỏ bị phạt bao nhiêu?")
    generic = get_pack("generic")
    got = turn(legal_trace(trace_id="nfd", user=nfd, answer=nfd, tools=[(SEARCH, {"q": nfd}, nfd)]),
               context(masker=generic.masker(), pack=generic))
    texts = [got["user"]["text"], got["answer"]["text"], got["tools"][0]["args"], got["tools"][0]["result"]]
    assert all(unicodedata.is_normalized("NFC", text) for text in texts), texts


def test_ids_holding_personal_data_are_hashed():
    got = turn(legal_trace(trace_id=f"trace-{PLANTED['phone']}", user="Thủ tục ly hôn?", answer="Nộp đơn."))
    assert re.fullmatch(r"h-[0-9a-f]{12}", got["trace"]) and not leaked(json.dumps(got, ensure_ascii=False))


def test_tool_results_are_kept_masked_and_cut():
    result = (f"Gọi {PLANTED['phone']}. " + "x" * 3000)[:3000]
    raw = legal_trace(trace_id="results", user="Tra cứu giúp tôi.", answer="Đây.", tools=[(SEARCH, {"q": "a"}, result)])
    final = next(o for o in raw["observations"] if o["id"] == "gen-final")
    final["output"] = {"role": "assistant", "content": "", "tool_calls": [call(GET, {"id": "31/2099/QH99#d7"}, "c9")]}
    tools = turn(raw)["tools"]
    assert len(tools[0]["result"]) == 2000 and "<phone>" in tools[0]["result"] and tools[0]["result_chars"] == 3000
    assert tools[1]["name"] == GET and tools[1]["result"] is None and tools[1]["result_chars"] == 0


def test_id_pattern_keeps_the_whole_match():
    raw = legal_trace(trace_id="ids", user="Tra cứu.", answer="Đây.",
                      tools=[(SEARCH, {"q": "a"}, "id=31/2099/QH99#d7.k1, rồi mấy dòng khác")])
    assert turn(raw, context(pattern=r"(?<=id=)[^\s,]+"))["retrieved"] == ["31/2099/QH99#d7.k1"]
    grouped = turn(raw, context(pattern=r"id=([^\s,]+)"))
    assert grouped["retrieved"] == [] and grouped["tools"][0]["evidence"] == {"kept": 0, "dropped": 1}


def test_evidence_ids_come_from_arguments_through_the_corpus_map():
    raw = file_agent_trace(trace_id="files", session="session-f", user="Điều 7 nói gì?", answer="Đây.",
                           reads=[("/corpus/doc-31-d7.md", "Nội dung điều 7.")])
    corpus = parse_corpus_map(b"ref,corpus_id,name\n31/2099/QH99#d7,doc-31-d7,\n", VN)
    reads = dict(pattern=r"doc-[0-9a-z-]+(?=\.md)", evidence_tools=("read_file",))
    assert turn(raw, context(corpus=corpus, **reads))["retrieved"] == ["31/2099/QH99#d7"]
    assert turn(raw, context(**reads))["retrieved"] == []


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


def test_tool_arguments_keep_their_length():
    """Arguments are cut at TOOL_ARGS_MAX_CHARS like a result at its own: the length kept says one was cut."""
    raw = legal_trace(trace_id="args", user="Tra cứu giúp tôi.", answer="Đây.",
                      tools=[(SEARCH, {"q": "cấp đổi " * 80}, "Không thấy.")])
    tool = turn(raw)["tools"][0]
    assert len(tool["args"]) == 400 and tool["args_chars"] > 400


def test_a_truncated_id_match_is_dropped():
    """A pattern that stops inside an id ("31/2099/QH" of "31/2099/QH99") would keep a reference no law has: a match
    followed by a letter or digit is counted as dropped."""
    raw = legal_trace(trace_id="short", user="Tra cứu.", answer="Đây.",
                      tools=[(SEARCH, {"q": "a"}, "Văn bản 31/2099/QH99 còn hiệu lực.")])
    got = turn(raw, context(pattern=r"\d+/\d{4}/[A-Z]+"))
    assert got["retrieved"] == [] and got["tools"][0]["evidence"] == {"kept": 0, "dropped": 1}


def test_a_failed_call_retrieves_nothing():
    """An id in the arguments of a call that failed ("Error: timeout") was asked for, never retrieved."""
    raw = legal_trace(trace_id="failed", user="Tra cứu.", answer="Đây.",
                      tools=[(SEARCH, {"q": "31/2099/QH99#d7.k1"}, "Error: timeout")])
    got = turn(raw, context(pattern=None))
    assert got["tools"][0]["ok"] is False and got["retrieved"] == [] and "evidence" not in got["tools"][0]
