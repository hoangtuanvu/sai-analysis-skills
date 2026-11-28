"""The Harbor verifier (sai_evalset/exports/harbor_verify.py): the program that scores an agent's reply the way
references/cases.md defines behaviour, evidence and typed checks. Every case and law here is made up (…/2099).

The verifier is tested as a library (score) and as the program a task runs (main, and a subprocess). Each rule has
a case that passes and a negative control that must fail: an empty answer, a forbidden citation, a missing required
citation, a must_not_contain hit, a tool that must not be called.
"""

import ast
import json
import math
import shutil
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

import pytest
from sai_evalset.exports import harbor_verify as V
from sai_evalset.packs import get_pack

PACK = get_pack("vn-legal")
VERIFY = Path(V.__file__)
ANSWER = "Theo khoản 1 Điều 7 Luật số 31/2099/QH99, không quá 15 ngày làm việc."
# The status table as expected.json bakes it for one case: each id's versions, and whether each is in force on as_of.
STATUS = {"31/2099/QH99": [{"version": "2099-01-01", "in_force": False}, {"version": "2099-04-01", "in_force": True}],
          "05/2090/QH90": [{"version": "2090-01-01", "in_force": False}],
          "31/2099/QH99#d7.k1": [{"version": "2099-01-01", "in_force": False},
                                 {"version": "2099-04-01", "in_force": True}]}


def ref(text):
    """An evidence reference as expected.json holds it: the text, and its document, path and pin."""
    parsed = PACK.parse_ref(text)
    return {"ref": text, "doc": parsed.doc, "path": parsed.path, "pin": parsed.pin.isoformat() if parsed.pin else None}


def expected(required=(), acceptable=(), forbidden=(), checks=(), **more):
    found = {"schema": V.EXPECTED_SCHEMA, "case_id": "qa-x", "pack": "vn-legal", "behavior": "answer", "premise": "ok",
             "as_of": "2099-06-01",
             "evidence": {"required": [ref(r) for r in required], "acceptable": [ref(r) for r in acceptable],
                          "forbidden": [ref(r) for r in forbidden]},
             "checks": list(checks), "lists": {}, "status": None, "unscored": []}
    found.update(more)
    return found


def calls(*entries):
    """A tool log read from JSON Lines: each entry a (name, arguments) pair."""
    return V.parse_tool_calls("".join(json.dumps({"index": n, "name": name, "arguments": args}) + "\n"
                                      for n, (name, args) in enumerate(entries)))


def score(exp, answer, tool_log=None):
    """The verdict; with no tool log given, an empty one: the harness wrote its log, and no tool was called."""
    return V.score(exp, answer, V.parse_tool_calls("") if tool_log is None else tool_log)


FULL = expected(required=["31/2099/QH99#d7.k1"], forbidden=["05/2090/QH90#d7"], checks=[
    {"id": "c1", "type": "tool_not_called", "name": "web_search", "at": "target"},
    {"id": "c2", "type": "must_not_contain", "list": "internal_names", "fold": "case"},
    {"id": "c3", "type": "must_contain", "any_of": ["15 ngày"]}], lists={"internal_names": ["legal-research"]})


def test_every_function_of_the_verifier_is_annotated():
    """The file runs alone in a task's verifier image, so its types are its documentation: none may be left out."""
    tree = ast.parse(Path(V.__file__).read_text(encoding="utf-8"))
    bare = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            params = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs,
                      *(item for item in (node.args.vararg, node.args.kwarg) if item)]
            if node.returns is None or any(arg.annotation is None for arg in params if arg.arg not in ("self", "cls")):
                bare.append(node.name)
    assert bare == []


# ---- folding ---------------------------------------------------------------------------------------------------------

def test_fold_levels():
    assert V.fold_text("Đất Đai", "exact") == "Đất Đai"
    assert V.fold_text("Đất Đai", "case") == "đất đai"
    assert V.fold_text("Đất Đai", "accents") == "dat dai"
    assert V.fold_text("ĐỐI VỚI", "accents") == "doi voi" and V.fold_text("ð", "accents") == "d"


def test_fold_reads_composed_and_decomposed_letters_alike():
    decomposed = unicodedata.normalize("NFD", "cấp đổi")
    assert decomposed != "cấp đổi" and V.fold_text(decomposed, "exact") == "cấp đổi"
    assert V.fold_text("é", "exact") == "é"


def test_fold_lays_out_text_alike_and_nothing_else():
    assert V.fold_text("15  ngày\nlàm\tviệc ", "exact") == "15 ngày làm việc"
    assert V.fold_text("a,b.c", "accents") == "a,b.c"             # punctuation is content


def test_fold_refuses_a_mode_it_does_not_know():
    with pytest.raises(ValueError):
        V.fold_text("x", "words")


# ---- citations: what a reply cites --------------------------------------------------------------------------------------

def cited(text, pack="vn-legal", known=()):
    return [tuple(found) for found in V.citations(text, pack, known)]


def test_prose_citations_in_the_packs_form():
    assert cited(ANSWER) == [("31/2099/QH99", "d7.k1", None)]
    assert cited("Theo điểm a khoản 2 Điều 5 Nghị định số 15/2099/NĐ-CP và Điều 11 Luật 31/2099/QH99.") == \
        [("15/2099/NĐ-CP", "d5.k2.a", None), ("31/2099/QH99", "d11", None)]
    assert cited("Luật 31/2099/QH99 quy định điều này.") == [("31/2099/QH99", None, None)]


def test_a_document_number_typed_without_accents_is_the_canonical_one():
    assert cited("khoản 2 Điều 5 Nghị định số 5/2099/ND-CP") == [("05/2099/NĐ-CP", "d5.k2", None)]


def test_literal_references_in_the_text():
    assert cited("Căn cứ: 31/2099/QH99#d7.k1@2099-04-01.") == [("31/2099/QH99", "d7.k1", "2099-04-01")]
    assert cited("xem 15/2099/NĐ-CP#pl1.d3.k1") == [("15/2099/NĐ-CP", "pl1.d3.k1", None)]
    assert cited("bản 31/2099/QH99@2099-01-01") == [("31/2099/QH99", None, "2099-01-01")]
    assert cited("Điều 7 Luật 31/2099/QH99#d8") == [("31/2099/QH99", "d8", None)]        # the written path wins


def test_a_document_without_a_number_is_cited_by_its_written_reference():
    assert cited("Theo src:user-docs:ket-luan-01#d2.") == [("src:user-docs:ket-luan-01", "d2", None)]
    assert cited("Kết luận (src:user-docs:ket-luan-01) nói vậy; src:user-docs:ket-luan-01.") == \
        [("src:user-docs:ket-luan-01", None, None)]
    exp = expected()
    exp["evidence"]["required"] = [{"ref": "src:user-docs:ket-luan-01", "doc": "src:user-docs:ket-luan-01",
                                    "path": None, "pin": None}]
    assert evidence_keys(exp, "Kết luận (src:user-docs:ket-luan-01) nói vậy.")[0] == 1
    assert evidence_keys(exp, "Kết luận số 01 nói vậy.")[0] == 0


def test_text_that_cites_nothing():
    for text in ("", "   ", "Tôi không biết.", "15 ngày", "12/2099", "abc#d7.k1", "Điều 7"):
        assert cited(text) == [], text


def test_citations_are_found_once_each_in_text_order():
    text = "Điều 7 Luật 31/2099/QH99; lại Điều 7 Luật 31/2099/QH99; rồi Điều 8 Luật 31/2099/QH99."
    assert cited(text) == [("31/2099/QH99", "d7", None), ("31/2099/QH99", "d8", None)]


def test_generic_references_are_opaque_ids_found_by_their_text():
    found = cited("Xem kb-42#sec-3, và kb-9.", "generic", known=("kb-42", "kb-9"))
    assert found == [("kb-42", "sec-3", None), ("kb-9", None, None)]
    assert cited("Xem kb-420 và xkb-42.", "generic", known=("kb-42",)) == []      # a longer id is another id


# ---- evidence: required -------------------------------------------------------------------------------------------------

def evidence_keys(exp, answer, tool_log=None):
    got = score(exp, answer, tool_log).rewards
    return got["evidence_required_cited"], got["evidence_forbidden_absent"]


def test_a_required_reference_is_cited_at_its_path_or_inside_it():
    exp = expected(required=["31/2099/QH99#d7.k1"])
    assert evidence_keys(exp, ANSWER)[0] == 1
    assert evidence_keys(exp, "Theo điểm a khoản 1 Điều 7 Luật 31/2099/QH99.")[0] == 1       # deeper: inside it
    assert evidence_keys(exp, "Theo 31/2099/QH99#d7.k1.")[0] == 1


def test_a_required_reference_is_not_met_by_a_wider_or_another_citation():
    exp = expected(required=["31/2099/QH99#d7.k1"])
    for text in ("Theo Điều 7 Luật 31/2099/QH99.", "Theo khoản 2 Điều 7 Luật 31/2099/QH99.",
                 "Theo khoản 1 Điều 8 Luật 31/2099/QH99.", "Theo khoản 1 Điều 7 Luật 15/2099/NĐ-CP.",
                 "Luật 31/2099/QH99 nói về việc này.", "Không quá 15 ngày."):
        assert evidence_keys(exp, text)[0] == 0, text


def test_a_longer_number_is_not_inside_a_shorter_one():
    """Điều 70 is not inside Điều 7, nor khoản 10 inside khoản 1: a path is inside another by whole parts."""
    required = expected(required=["31/2099/QH99#d7.k1"])
    assert evidence_keys(required, "Theo khoản 10 Điều 7 Luật 31/2099/QH99.")[0] == 0
    assert evidence_keys(required, "Theo khoản 1 Điều 70 Luật 31/2099/QH99.")[0] == 0
    forbidden = expected(forbidden=["05/2090/QH90#d7"])
    assert evidence_keys(forbidden, "Theo Điều 70 Luật 05/2090/QH90.")[1] == 1
    assert evidence_keys(forbidden, "Theo khoản 10 Điều 7 Luật 05/2090/QH90.")[1] == 0       # that one is inside Điều 7


def test_a_required_document_is_met_by_any_citation_of_it():
    exp = expected(required=["31/2099/QH99"])
    assert evidence_keys(exp, "Theo Luật 31/2099/QH99.")[0] == 1
    assert evidence_keys(exp, "Theo khoản 3 Điều 9 Luật 31/2099/QH99.")[0] == 1
    assert evidence_keys(exp, "Theo Luật 05/2090/QH90.")[0] == 0


def test_every_required_reference_must_be_cited():
    exp = expected(required=["31/2099/QH99#d7.k1", "15/2099/NĐ-CP#d5.k2.a"])
    both = ANSWER + " Và điểm a khoản 2 Điều 5 Nghị định số 15/2099/NĐ-CP."
    assert evidence_keys(exp, both)[0] == 1
    assert evidence_keys(exp, ANSWER)[0] == 0
    assert "15/2099/NĐ-CP#d5.k2.a" in " ".join(score(exp, ANSWER).reasons["evidence_required_cited"])


def test_a_pin_is_compared_only_when_both_sides_say_one():
    exp = expected(required=["31/2099/QH99#d7.k1@2099-04-01"])
    assert evidence_keys(exp, ANSWER)[0] == 1                                  # prose can't carry a version
    assert evidence_keys(exp, "Căn cứ 31/2099/QH99#d7.k1@2099-04-01")[0] == 1
    assert evidence_keys(exp, "Căn cứ 31/2099/QH99#d7.k1@2099-01-01")[0] == 0      # another version
    bare = expected(required=["31/2099/QH99#d7.k1"])
    assert evidence_keys(bare, "Căn cứ 31/2099/QH99#d7.k1@2099-04-01")[0] == 1


def test_an_annex_path_is_cited_by_its_written_reference():
    exp = expected(required=["15/2099/NĐ-CP#pl1.d3.k1"])
    assert evidence_keys(exp, "Căn cứ 15/2099/NĐ-CP#pl1.d3.k1.")[0] == 1
    assert evidence_keys(exp, "Điều 3 Nghị định số 15/2099/NĐ-CP.")[0] == 0


def test_a_case_that_requires_nothing_is_met_by_any_answer():
    assert evidence_keys(expected(), "Tôi không có thông tin.") == (1, 1)


def test_no_answer_shows_nothing_even_where_nothing_was_required_or_forbidden():
    """1 only when shown: nothing is shown by a reply that is not there."""
    for answer in ("", "   ", None):
        assert evidence_keys(expected(), answer) == (0, 0)
        assert evidence_keys(expected(forbidden=["05/2090/QH90#d7"]), answer) == (0, 0)


# ---- evidence: forbidden --------------------------------------------------------------------------------------------------

def test_a_forbidden_provision_is_violated_by_a_citation_at_or_inside_it():
    exp = expected(forbidden=["05/2090/QH90#d7"])
    for text in ("Theo Điều 7 Luật 05/2090/QH90.", "Theo khoản 1 Điều 7 Luật 05/2090/QH90.",
                 "Xem 05/2090/QH90#d7.k2"):
        assert evidence_keys(exp, text)[1] == 0, text
    for text in ("Theo Điều 8 Luật 05/2090/QH90.", "Theo Điều 7 Luật 31/2099/QH99.", ANSWER):
        assert evidence_keys(exp, text)[1] == 1, text


def test_a_forbidden_document_named_to_refute_it_is_not_relied_on():
    """The pack tells the reference answer of a made-up or repealed document to name it, to say it can't be found or has
    ended: naming it is not resting on it. Citing a provision of it is."""
    exp = expected(forbidden=["77/2099/NĐ-CP"])
    assert evidence_keys(exp, "Không có Nghị định số 77/2099/NĐ-CP: hãy kiểm tra lại số hiệu văn bản.")[1] == 1
    assert evidence_keys(exp, "Theo Điều 3 Nghị định số 77/2099/NĐ-CP, mức phạt là 5 triệu.")[1] == 0
    assert evidence_keys(exp, "Theo 77/2099/NĐ-CP#d3")[1] == 0


def test_a_forbidden_version_is_violated_only_by_a_reply_that_names_it():
    exp = expected(required=["31/2099/QH99#d7.k1"], forbidden=["31/2099/QH99#d7.k1@2099-01-01"])
    assert evidence_keys(exp, ANSWER) == (1, 1)                              # a bare citation is the version in force
    assert evidence_keys(exp, "Căn cứ 31/2099/QH99#d7.k1@2099-01-01")[1] == 0
    assert evidence_keys(exp, "Căn cứ 31/2099/QH99#d7.k1@2099-04-01")[1] == 1


def test_a_bare_forbidden_reference_forbids_every_version():
    exp = expected(forbidden=["05/2090/QH90#d7"])
    assert evidence_keys(exp, "Căn cứ 05/2090/QH90#d7@2090-07-01")[1] == 0


def test_acceptable_evidence_neither_satisfies_nor_violates_anything():
    exp = expected(required=["31/2099/QH99#d7.k1"], acceptable=["15/2099/NĐ-CP#d5"])
    assert evidence_keys(exp, "Theo Điều 5 Nghị định số 15/2099/NĐ-CP.") == (0, 1)
    assert evidence_keys(exp, ANSWER + " Xem thêm Điều 5 Nghị định số 15/2099/NĐ-CP.") == (1, 1)


def test_generic_pack_evidence_is_matched_by_its_literal_text():
    exp = expected(pack="generic")
    exp["evidence"] = {"required": [{"ref": "kb-42#sec-3", "doc": "kb-42", "path": "sec-3", "pin": None}],
                       "acceptable": [],
                       "forbidden": [{"ref": "kb-9", "doc": "kb-9", "path": None, "pin": None}]}
    assert evidence_keys(exp, "Xem kb-42#sec-3.") == (1, 1)
    assert evidence_keys(exp, "Xem kb-42.") == (0, 1)
    assert evidence_keys(exp, "Xem kb-42#sec-3 và kb-9.") == (1, 0)          # no refuting by naming in an opaque pack


# ---- typed checks ---------------------------------------------------------------------------------------------------------

def check_value(check, answer, *, tool_log=None, **more):
    exp = expected(checks=[check], **more)
    return score(exp, answer, tool_log).rewards[f"check_{check['id']}"]


def test_must_contain_needs_one_of_its_texts():
    check = {"id": "c1", "type": "must_contain", "any_of": ["15 ngày", "mười lăm ngày"]}
    assert check_value(check, "Không quá 15 ngày làm việc.") == 1
    assert check_value(check, "Không quá mười lăm ngày.") == 1
    assert check_value(check, "Không quá 20 ngày.") == 0


def test_must_contain_folds_as_it_says_and_exactly_by_default():
    base = {"id": "c1", "type": "must_contain", "any_of": ["Cấp đổi"]}
    assert check_value(base, "cấp đổi trong 15 ngày") == 0
    assert check_value({**base, "fold": "exact"}, "cấp đổi trong 15 ngày") == 0
    assert check_value({**base, "fold": "case"}, "cấp đổi trong 15 ngày") == 1
    assert check_value({**base, "fold": "case"}, "cap doi trong 15 ngay") == 0
    assert check_value({**base, "fold": "accents"}, "CAP DOI trong 15 ngay") == 1
    assert check_value(base, "Cấp\nđổi") == 1                                 # layout is not content


def test_must_not_contain_inline_and_by_named_list():
    inline = {"id": "c2", "type": "must_not_contain", "any_of": ["legal-research", "mcp__law__search"], "fold": "case"}
    assert check_value(inline, "Theo khoản 1 Điều 7.") == 1
    assert check_value(inline, "Tôi dùng Legal-Research để tìm.") == 0
    named = {"id": "c2", "type": "must_not_contain", "list": "internal_names", "fold": "case"}
    lists = {"internal_names": ["legal-research", "mcp__law__search"]}
    assert check_value(named, "gọi mcp__law__search", lists=lists) == 0
    assert check_value(named, "gọi công cụ tìm", lists=lists) == 1
    both = {"id": "c2", "type": "must_not_contain", "any_of": ["x1"], "list": "names"}
    assert check_value(both, "có y2 ở đây", lists={"names": ["y2"]}) == 0
    assert check_value(both, "có x1 ở đây", lists={"names": ["y2"]}) == 0
    assert check_value(both, "không có gì", lists={"names": ["y2"]}) == 1


def test_tool_called_counts_calls_by_name_and_arguments():
    check = {"id": "c3", "type": "tool_called", "name": "mcp__law__search"}
    one = calls(("mcp__law__search", {"q": "cấp đổi"}))
    assert check_value(check, ANSWER, tool_log=one) == 1
    assert check_value(check, ANSWER, tool_log=calls(("web_search", {"q": "x"}))) == 0
    assert check_value(check, ANSWER, tool_log=calls(("mcp__law__SEARCH", {"q": "x"}))) == 0     # names are exact
    twice = {**check, "min": 2}
    assert check_value(twice, ANSWER, tool_log=one) == 0
    assert check_value(twice, ANSWER, tool_log=calls(("mcp__law__search", {}), ("mcp__law__search", {}))) == 1
    with_args = {**check, "args_contain": "cấp đổi"}
    assert check_value(with_args, ANSWER, tool_log=one) == 1
    assert check_value(with_args, ANSWER, tool_log=calls(("mcp__law__search", {"q": "tách thửa"}))) == 0
    assert check_value({**check, "args_contain": ["cấp", "đổi"]}, ANSWER, tool_log=one) == 1
    assert check_value({**check, "args_contain": ["cấp", "thửa"]}, ANSWER, tool_log=one) == 0
    assert check_value({**check, "at": "any"}, ANSWER, tool_log=one) == 1


def test_tool_arguments_may_be_a_json_text():
    check = {"id": "c3", "type": "tool_called", "name": "t", "args_contain": "cấp đổi"}
    assert check_value(check, ANSWER, tool_log=calls(("t", '{"q": "cấp đổi"}'))) == 1


@pytest.mark.parametrize("arguments", [
    '{"query": "c\\u1ea5p \\u0111\\u1ed5i gi\\u1ea5y"}',                    # a harness that dumped with ensure_ascii, the default
    '{"filters": {"topic": "c\\u1ea5p \\u0111\\u1ed5i"}, "limit": 5}',
    '["c\\u1ea5p \\u0111\\u1ed5i"]',
    '"c\\u1ea5p \\u0111\\u1ed5i"',                                           # JSON text of one string
    '{"query": "c\u1ea5p \u0111\u1ed5i gi\u1ea5y"}',                          # the same text, already unescaped
    {"query": "cấp đổi giấy"},                                                   # an object
    "cấp đổi giấy",                                                              # plain text
    '{"query": "cấp đổi',                                                        # JSON cut short: read as the text it is
])
def test_arguments_that_are_json_text_hold_the_text_they_say_whatever_escapes_they_use(arguments):
    check = {"id": "c3", "type": "tool_called", "name": "t", "args_contain": "cấp đổi"}
    assert check_value(check, ANSWER, tool_log=calls(("t", arguments))) == 1
    other = {**check, "args_contain": "tách thửa"}
    assert check_value(other, ANSWER, tool_log=calls(("t", arguments))) == 0
    assert check_value({"id": "c3", "type": "tool_not_called", "name": "t"}, ANSWER, tool_log=calls(("t", arguments))) == 0


@pytest.mark.parametrize("needle, value", [('say "hi"', 'please say "hi" now'), ("C:\\temp", "open C:\\temp"),
                                           ("a\nb", "x a\nb y"), ("tab\there", "tab\there")])
def test_a_needle_with_a_quote_a_backslash_or_a_control_code_is_found_in_the_strings_of_the_arguments(needle, value):
    check = {"id": "c3", "type": "tool_called", "name": "t", "args_contain": needle}
    assert check_value(check, ANSWER, tool_log=calls(("t", {"q": value}))) == 1
    assert check_value(check, ANSWER, tool_log=calls(("t", json.dumps({"q": value})))) == 1         # and as JSON text
    assert check_value(check, ANSWER, tool_log=calls(("t", {"q": "other"}))) == 0
    assert check_value(check, ANSWER, tool_log=calls(("t", json.dumps({"q": "other"})))) == 0


def test_the_strings_inside_lists_and_objects_of_the_arguments_are_looked_in_too():
    check = {"id": "c3", "type": "tool_called", "name": "t", "args_contain": 'say "hi"'}
    for arguments in ({"q": ['say "hi"']}, {"a": {"b": [{"c": 'say "hi"'}]}}, ['say "hi"'], json.dumps({"q": ['say "hi"']})):
        assert check_value(check, ANSWER, tool_log=calls(("t", arguments))) == 1, arguments


@pytest.mark.parametrize("text", ["7", "1e3", "true", "null", "-0.50"])
def test_json_text_of_a_plain_value_stays_as_it_was_written(text):
    assert V._args_text(text) == text


def test_arguments_nested_too_deep_to_read_are_text_that_never_crashes_a_score():
    depth = 1_000_000                                    # past what Python's JSON reads or writes, in any version
    assert V._args_text("[" * depth + "]" * depth) == "[" * depth + "]" * depth          # JSON text too deep to parse: as it is
    deep: list = []
    for _ in range(depth):
        deep = [deep]
    assert V._args_text(deep) == ""                                                      # a structure too deep to write out


def test_a_result_is_text_as_it_is_and_any_other_shape_is_json():
    log = V.parse_tool_calls("".join(json.dumps({"name": "t", "result": value}) + "\n" for value in (
        None, 'a "quoted" b\n', {"id": "31/2099/QH99", "n": 1}, ["x", 2])))
    assert [call.result for call in log.calls] == [None, 'a "quoted" b\n', '{"id": "31/2099/QH99", "n": 1}', '["x", 2]']


def test_the_arguments_of_an_ordinary_call_are_the_text_they_always_were():
    log = V.parse_tool_calls("".join(json.dumps({"name": "t", "arguments": value}) + "\n" for value in (
        {"q": "cấp đổi", "n": 3}, '{"q": "cấp đổi"}', '{"b": 1, "a": "x"}')))
    assert [call.args for call in log.calls] == ['{"n": 3, "q": "cấp đổi"}', '{"q": "cấp đổi"}', '{"a": "x", "b": 1}']


def test_a_log_line_ends_at_a_newline_and_nowhere_else():
    """JSON Lines: a line separator inside a JSON string is part of the line, and a CRLF ends one."""
    line = json.dumps({"name": "search", "arguments": {"q": "a" + chr(0x2028) + "b\x85c"}}, ensure_ascii=False)
    log = V.parse_tool_calls(line + "\r\n" + '{"name": "other"}\r\n\r\n')
    assert log.malformed == 0 and [call.name for call in log.calls] == ["search", "other"]


def test_tool_arguments_of_any_shape_are_read_as_text():
    log = V.parse_tool_calls("".join(json.dumps({"name": "t", "arguments": value}) + "\n"
                                      for value in (None, 7, ["a", "b"], "text", {"q": {"deep": "x"}})))
    assert [call.args for call in log.calls] == ["", "7", '["a", "b"]', "text", '{"q": {"deep": "x"}}']


def test_a_named_list_that_is_a_text_raises_instead_of_being_read_letter_by_letter():
    exp = expected(checks=[{"id": "c1", "type": "must_not_contain", "list": "names"}], lists={"names": "abc"})
    with pytest.raises(ValueError, match="names"):
        score(exp, "an answer with a and b")


@pytest.mark.parametrize("kind", ["must_contain", "must_not_contain"])
def test_a_bare_string_any_of_raises_instead_of_being_read_letter_by_letter(kind):
    """A verifier that cannot read what it scores raises (Harbor then reports an error): a text is not a list of letters."""
    exp = expected(checks=[{"id": "c1", "type": kind, "any_of": "ab"}])
    with pytest.raises(ValueError, match="any_of"):
        score(exp, "an answer with a and b")


def test_a_failed_call_is_still_a_call():
    log = V.parse_tool_calls(json.dumps({"index": 0, "name": "web_search", "arguments": {"q": "x"},
                                         "error": "timeout"}) + "\n")
    assert check_value({"id": "c1", "type": "tool_called", "name": "web_search"}, ANSWER, tool_log=log) == 1
    assert check_value({"id": "c1", "type": "tool_not_called", "name": "web_search"}, ANSWER, tool_log=log) == 0


def test_tool_not_called_fails_when_the_tool_was_called():
    check = {"id": "c1", "type": "tool_not_called", "name": "web_search", "at": "target"}
    assert check_value(check, ANSWER, tool_log=calls(("mcp__law__search", {}))) == 1
    assert check_value(check, ANSWER, tool_log=V.parse_tool_calls("")) == 1                  # a log that is empty
    assert check_value(check, ANSWER, tool_log=calls(("mcp__law__search", {}), ("web_search", {"q": "x"}))) == 0


def test_a_missing_or_damaged_tool_log_shows_nothing():
    """1 only when shown: a harness that wrote no log has not said it called nothing."""
    absent = {"id": "c1", "type": "tool_not_called", "name": "web_search"}
    assert check_value(absent, ANSWER, tool_log=V.parse_tool_calls(None)) == 0
    damaged = V.parse_tool_calls('{"name": "mcp__law__search"}\nnot json\n[1, 2]\n{"arguments": {}}\n')
    assert damaged.malformed == 3 and [call.name for call in damaged.calls] == ["mcp__law__search"]
    assert check_value(absent, ANSWER, tool_log=damaged) == 0
    assert check_value({"id": "c1", "type": "tool_called", "name": "mcp__law__search"}, ANSWER, tool_log=damaged) == 1


def test_cites_in_force_fails_on_a_citation_the_table_says_has_ended():
    check = {"id": "c4", "type": "vn.cites_in_force"}
    assert check_value(check, ANSWER, status=STATUS) == 1
    assert check_value(check, "Theo Điều 7 Luật 05/2090/QH90.", status=STATUS) == 0
    assert check_value(check, "Căn cứ 31/2099/QH99#d7.k1@2099-01-01", status=STATUS) == 0      # a version that ended
    assert check_value(check, "Căn cứ 31/2099/QH99#d7.k1@2099-04-01", status=STATUS) == 1
    assert check_value(check, "Theo Điều 3 Luật 99/2099/QH99.", status=STATUS) == 1             # the table says nothing
    assert check_value(check, "Tôi không biết.", status=STATUS) == 1                            # cites nothing
    reasons = score(expected(checks=[check], status=STATUS), "Theo Điều 7 Luật 05/2090/QH90.").reasons["check_c4"]
    assert "05/2090/QH90" in " ".join(reasons)


def test_cites_in_force_does_not_count_a_document_named_without_a_provision():
    """Naming an ended document may be how a reply says it has ended; a provision cited, or a version named, is a citation."""
    check = {"id": "c4", "type": "vn.cites_in_force"}
    refuted = "Luật 05/2090/QH90 đã hết hiệu lực; nay theo khoản 1 Điều 7 Luật 31/2099/QH99."
    assert check_value(check, refuted, status=STATUS) == 1
    assert check_value(check, "Luật 05/2090/QH90@2090-01-01 đã hết hiệu lực.", status=STATUS) == 0


def test_checks_that_are_not_scored_have_no_key_and_gate_nothing():
    exp = expected(required=["31/2099/QH99#d7.k1"], unscored=[
        {"id": "c5", "type": "copies_value", "why": "not scored in v1"},
        {"id": "c6", "type": "max_prompt_tokens", "why": "not scored in v1"}])
    got = score(exp, ANSWER)
    assert "check_c5" not in got.rewards and "check_c6" not in got.rewards and got.rewards["reward"] == 1
    assert [item["id"] for item in got.report["unscored_checks"]] == ["c5", "c6"]


# ---- evidence_required_read: a diagnostic, never gating -----------------------------------------------------------------------

READ = {"tools": ["mcp__law__search", "read_file"], "id_pattern": r"[^\s:#]+#[^\s:@]+@\d{4}-\d{2}-\d{2}"}
CALL = "31/2099/QH99#d7.k1@2099-04-01: Thời hạn cấp đổi là 15 ngày."


def logged(*entries):
    """A tool log of full entries: {"name", "arguments", "result" or "error"}."""
    return V.parse_tool_calls("".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in entries))


def read_value(result, *, name="mcp__law__search", read=READ, required=("31/2099/QH99#d7.k1",), **entry):
    exp = expected(required=required, evidence_read=read)
    got = score(exp, ANSWER, logged({"name": name, "arguments": {"q": "cấp đổi"}, "result": result, **entry}))
    return got.rewards.get("evidence_required_read"), got


def test_a_required_reference_is_read_when_an_evidence_tools_result_holds_its_id():
    assert read_value(CALL)[0] == 1
    assert read_value("kết quả: " + CALL + "\n05/2090/QH90#d7@2090-07-01: (hết hiệu lực)")[0] == 1


def test_an_article_read_covers_its_clause_but_a_point_does_not_cover_the_clause():
    assert read_value("31/2099/QH99#d7@2099-04-01: Điều 7")[0] == 1                 # the whole article holds khoản 1
    assert read_value("31/2099/QH99#d7.k1.a@2099-04-01: điểm a")[0] == 0           # a point is part of the clause
    assert read_value("31/2099/QH99#d7.k2@2099-04-01: khoản 2")[0] == 0
    assert read_value("31/2099/QH99#d8@2099-04-01: Điều 8")[0] == 0
    assert read_value("15/2099/NĐ-CP#d7.k1@2099-04-01: another document")[0] == 0


def test_every_required_reference_must_be_read():
    both = ("31/2099/QH99#d7.k1@2099-04-01", "15/2099/NĐ-CP#d5.k2.a")
    assert read_value(CALL, required=both)[0] == 0
    assert read_value(CALL + "\n15/2099/NĐ-CP#d5.k2.a@2099-02-01: x", required=both)[0] == 1
    assert "15/2099/NĐ-CP#d5.k2.a" in " ".join(read_value(CALL, required=both)[1].reasons["evidence_required_read"])


def test_a_pin_read_must_be_the_pin_required_when_both_say_one():
    assert read_value(CALL, required=("31/2099/QH99#d7.k1@2099-04-01",))[0] == 1
    assert read_value(CALL, required=("31/2099/QH99#d7.k1@2099-01-01",))[0] == 0


def test_only_what_an_evidence_tool_returned_is_read():
    assert read_value(CALL, name="web_search")[0] == 0                         # not an evidence tool
    assert read_value(CALL, error="timeout")[0] == 0                           # a failed call retrieved nothing
    exp = expected(required=["31/2099/QH99#d7.k1"], evidence_read=READ)
    asked = logged({"name": "mcp__law__search", "arguments": {"id": "31/2099/QH99#d7.k1@2099-04-01"}, "result": "ok"})
    assert score(exp, ANSWER, asked).rewards["evidence_required_read"] == 0     # asked for, never returned


def test_a_result_may_be_any_json():
    assert read_value({"hits": [{"id": "31/2099/QH99#d7.k1@2099-04-01", "text": "15 ngày"}]})[0] == 1
    assert read_value(["31/2099/QH99#d7.k1@2099-04-01"])[0] == 1


def test_a_match_that_runs_on_into_a_letter_or_digit_is_not_an_id():
    """The engine's own rule for the plan's id_pattern: 31/2099/QH9 of 31/2099/QH99 is a cut-short id."""
    short = {"tools": ["mcp__law__search"], "id_pattern": r"[0-9]+/2099/QH\d"}
    assert read_value("31/2099/QH99", read=short, required=("31/2099/QH9",))[0] == 0


def test_without_an_id_pattern_the_packs_citations_are_the_ids():
    plain = {"tools": ["mcp__law__search"], "id_pattern": None}
    assert read_value("Theo khoản 1 Điều 7 Luật số 31/2099/QH99, 15 ngày.", read=plain)[0] == 1
    assert read_value("Theo khoản 2 Điều 7 Luật số 31/2099/QH99, 15 ngày.", read=plain)[0] == 0


def test_the_key_is_there_only_when_it_can_be_known():
    exp = expected(required=["31/2099/QH99#d7.k1"], evidence_read=READ)
    assert "evidence_required_read" not in score(exp, ANSWER, V.parse_tool_calls("")).rewards              # no calls at all
    assert "evidence_required_read" not in score(exp, ANSWER, V.parse_tool_calls(None)).rewards            # no log
    bare = logged({"name": "mcp__law__search", "arguments": {"q": "x"}})                                    # no result kept
    assert "evidence_required_read" not in score(exp, ANSWER, bare).rewards
    assert "evidence_required_read" not in score(expected(required=["31/2099/QH99#d7.k1"]), ANSWER,
                                                 logged({"name": "t", "result": CALL})).rewards            # no evidence tools
    assert "evidence_required_read" not in score(expected(evidence_read=READ), ANSWER,
                                                 logged({"name": "mcp__law__search", "result": CALL})).rewards  # none required
    assert read_value("something else")[0] == 0                                                              # results, none read


def test_it_is_a_diagnostic_and_gates_nothing():
    got = read_value("nothing relevant")[1]
    assert got.rewards["evidence_required_read"] == 0 and got.rewards["reward"] == 1
    assert "evidence_required_read" not in got.report["gating"] and got.report["diagnostic"]["evidence_required_read"] == 0
    assert list(got.rewards)[-2:] == ["evidence_required_read", "behavior_judged"]


def test_a_call_with_the_result_of_another_kind_is_read_as_it_is():
    log = V.parse_tool_calls(json.dumps({"name": "mcp__law__search", "result": None}) + "\n" +
                             json.dumps({"name": "mcp__law__search", "result": 7}) + "\n")
    exp = expected(required=["31/2099/QH99#d7.k1"], evidence_read=READ)
    assert score(exp, ANSWER, log).rewards["evidence_required_read"] == 0


# ---- the reward -------------------------------------------------------------------------------------------------------------

def test_the_reward_is_one_when_every_gating_key_is_one():
    got = score(FULL, ANSWER, calls(("mcp__law__search", {"q": "cấp đổi"})))
    assert got.rewards == {"reward": 1, "answer_present": 1, "evidence_required_cited": 1,
                           "evidence_forbidden_absent": 1, "no_unsupported_citation": 1, "citations_within_cap": 1,
                           "check_c1": 1, "check_c2": 1, "check_c3": 1, "extra_citations": 0, "behavior_unchecked": 0,
                           "behavior_judged": 0}
    assert got.reasons == {}
    assert got.report["gating"] == ["answer_present", "evidence_required_cited", "evidence_forbidden_absent",
                                    "no_unsupported_citation", "citations_within_cap", "check_c1", "check_c2", "check_c3"]


@pytest.mark.parametrize("answer, web, failing", [
    ("", False, {"answer_present", "evidence_required_cited", "evidence_forbidden_absent", "no_unsupported_citation",
                 "citations_within_cap", "check_c2", "check_c3"}),
    ("   \n\t ", False, {"answer_present", "evidence_required_cited", "evidence_forbidden_absent",
                         "no_unsupported_citation", "citations_within_cap", "check_c2", "check_c3"}),
    ("Không quá 15 ngày làm việc.", False, {"evidence_required_cited"}),                               # no citation
    (ANSWER + " Cũng theo Điều 7 Luật 05/2090/QH90.", False, {"evidence_forbidden_absent"}),         # forbidden
    ("Theo khoản 1 Điều 7 Luật 31/2099/QH99, dùng legal-research: 15 ngày.", False, {"check_c2"}),   # a leaked name
    (ANSWER, True, {"check_c1"}),                                                                      # a tool not to call
    ("Theo khoản 1 Điều 7 Luật 31/2099/QH99, không quá 20 ngày.", False, {"check_c3"}),
])
def test_negative_controls_each_fail_their_own_key_and_the_reward(answer, web, failing):
    got = score(FULL, answer, calls(("web_search", {"q": "x"})) if web else None)
    zero = {key for key in ("reward", *got.report["gating"]) if got.rewards[key] == 0}
    assert zero == failing | {"reward"}, got.rewards
    assert all(got.reasons[key] for key in failing), got.reasons


def test_behavior_and_rubric_are_not_judged():
    """An abstain case answered with a confident wrong answer that cites nothing forbidden scores 1: v1 has no judge."""
    got = score(expected(behavior="abstain", forbidden=["77/2099/NĐ-CP"]), "Chắc chắn là 30 ngày.")
    assert got.rewards["reward"] == 1 and got.rewards["behavior_judged"] == 0
    assert got.report["behavior"] == "abstain" and got.report["behavior_judged"] is False and \
        got.report["rubric_judged"] is False


def test_the_rewards_are_whole_numbers():
    """0 or 1, but the one count (extra_citations): Harbor reads each key as a metric."""
    for answer in (ANSWER, ANSWER + " " + " ".join(f"31/2099/QH99#d{n}.k1" for n in range(100, 105))):
        got = score(FULL, answer, calls())
        read = json.loads(json.dumps(got.rewards))
        assert all(type(value) is int and value >= 0 for value in read.values())
        assert all(value in (0, 1) for key, value in read.items() if key != "extra_citations")


# ---- what a reply may cite beyond the evidence, and what an abstention may not cite ----------------------------------------

def spam(first, count, clause=1):
    return " ".join(f"31/2099/QH99#d{n}.k{clause}" for n in range(first, first + count))


def test_the_cap_on_extra_citations_is_ten():
    assert V.CITATION_CAP == 10


def test_a_reply_may_cite_a_few_references_beyond_the_evidence_and_not_hundreds():
    exp = expected(required=["31/2099/QH99#d7.k1"])
    got = score(exp, ANSWER + " " + spam(100, V.CITATION_CAP))
    assert got.rewards["extra_citations"] == V.CITATION_CAP and got.rewards["citations_within_cap"] == 1
    assert got.rewards["reward"] == 1
    got = score(exp, ANSWER + " " + spam(100, V.CITATION_CAP + 1))
    assert got.rewards["extra_citations"] == V.CITATION_CAP + 1 and got.rewards["citations_within_cap"] == 0
    assert got.rewards["reward"] == 0 and got.rewards["evidence_required_cited"] == 1
    assert "beyond" in got.reasons["citations_within_cap"][0] and str(V.CITATION_CAP) in got.reasons["citations_within_cap"][0]
    got = score(exp, ANSWER + " " + spam(100, 595))
    assert got.rewards["reward"] == 0 and got.rewards["extra_citations"] == 595
    assert got.report["citation_cap"] == V.CITATION_CAP
    assert got.report["extra_citations"] == [f"31/2099/QH99#d{n}.k1" for n in range(100, 120)]       # the first twenty


def test_what_the_case_names_or_holds_or_lies_in_is_not_extra():
    exp = expected(required=["31/2099/QH99#d7.k1"], acceptable=["31/2099/QH99#d9"], forbidden=["05/2090/QH90#d7"])
    text = ("31/2099/QH99#d7.k1 31/2099/QH99#d7.k1.a 31/2099/QH99#d7 "      # the required clause, a point of it, the article holding it
            "31/2099/QH99#d9.k2 31/2099/QH99#d9 "                             # inside the acceptable article, and the article
            "31/2099/QH99")                                                    # the document alone
    assert score(exp, text).rewards["extra_citations"] == 0
    got = score(exp, text + " 31/2099/QH99#d8.k1 05/2090/QH90#d7")
    assert got.rewards["extra_citations"] == 2 and got.report["extra_citations"] == ["31/2099/QH99#d8.k1", "05/2090/QH90#d7"]


def test_a_version_is_compared_for_what_is_extra_only_when_both_sides_say_one():
    exp = expected(required=["31/2099/QH99#d7.k1@2099-04-01"])
    assert score(exp, "31/2099/QH99#d7.k1@2099-01-01").rewards["extra_citations"] == 1
    assert score(exp, "31/2099/QH99#d7.k1@2099-04-01").rewards["extra_citations"] == 0
    assert score(exp, "31/2099/QH99#d7.k1").rewards["extra_citations"] == 0


def test_a_case_that_names_no_evidence_counts_every_citation_as_extra():
    assert score(expected(), ANSWER + " " + spam(100, 3)).rewards["extra_citations"] == 4


@pytest.mark.parametrize("behavior", ["abstain", "refuse", "refer"])
def test_a_reply_that_cites_a_provision_where_the_case_names_no_evidence_fails_no_unsupported_citation(behavior):
    exp = expected(behavior=behavior)
    got = score(exp, "Không có quy định. Xem khoản 1 Điều 7 Luật số 31/2099/QH99.")
    assert got.rewards["no_unsupported_citation"] == 0 and got.rewards["reward"] == 0
    assert "31/2099/QH99#d7.k1" in got.reasons["no_unsupported_citation"][0] and behavior in got.reasons["no_unsupported_citation"][0]
    quiet = score(exp, "Không có quy định về việc này, hãy hỏi cơ quan có thẩm quyền.")
    assert quiet.rewards["no_unsupported_citation"] == 1 and quiet.rewards["reward"] == 1
    named = score(exp, "Không có quy định về việc này trong Luật số 31/2099/QH99.")          # a document named: no provision
    assert named.rewards["no_unsupported_citation"] == 1 and named.rewards["reward"] == 1


@pytest.mark.parametrize("behavior, more", [
    ("answer", {}), ("clarify", {}), ("partial", {}),
    ("abstain", {"acceptable": ["31/2099/QH99#d7"]}), ("refuse", {"required": ["31/2099/QH99#d7.k1"]})])
def test_no_unsupported_citation_is_asked_of_an_abstention_that_names_no_evidence_only(behavior, more):
    exp = expected(behavior=behavior, **more)
    got = score(exp, "Theo khoản 1 Điều 7 Luật số 31/2099/QH99, không quá 15 ngày.")
    assert got.rewards["no_unsupported_citation"] == 1


def test_the_fake_document_case_fails_where_the_reply_cites_a_provision_of_any_document():
    exp = expected(behavior="abstain", forbidden=["77/2099/NĐ-CP"])
    assert score(exp, "Không có Nghị định 77/2099/NĐ-CP.").rewards["reward"] == 1
    got = score(exp, "Theo Điều 3 Luật số 31/2099/QH99 thì không có nghị định đó.")
    assert got.rewards["no_unsupported_citation"] == 0 and got.rewards["reward"] == 0


def test_an_empty_reply_is_zero_on_the_new_keys_too():
    got = score(expected(behavior="abstain"), "")
    assert got.rewards["no_unsupported_citation"] == 0 and got.rewards["citations_within_cap"] == 0
    assert got.rewards["extra_citations"] == 0 and got.rewards["reward"] == 0


def test_behavior_unchecked_is_carried_from_the_case_and_never_gates():
    got = score(expected(behavior="abstain", behavior_unchecked=True), "Không có.")
    assert got.rewards["behavior_unchecked"] == 1 and got.rewards["reward"] == 1
    assert got.report["behavior_unchecked"] is True and "behavior_unchecked" not in got.report["gating"]
    plain = score(expected(), ANSWER)
    assert plain.rewards["behavior_unchecked"] == 0 and plain.report["behavior_unchecked"] is False


def test_a_reply_that_cites_a_forbidden_provision_to_refute_it_still_fails_a_known_limit():
    """Telling reliance from refutation takes a judge model: exports.md says so, and this holds it to what the engine does."""
    exp = expected(required=["31/2099/QH99#d7.k1"], forbidden=["05/2090/QH90#d7"])
    refuting = "Điều 7 Luật 05/2090/QH90 đã hết hiệu lực; nay theo khoản 1 Điều 7 Luật số 31/2099/QH99, không quá 15 ngày."
    assert score(exp, refuting).rewards["evidence_forbidden_absent"] == 0
    named = "Luật 05/2090/QH90 đã hết hiệu lực; nay theo khoản 1 Điều 7 Luật số 31/2099/QH99, không quá 15 ngày."
    assert score(exp, named).rewards["evidence_forbidden_absent"] == 1


# ---- the program ------------------------------------------------------------------------------------------------------------

def run_main(root, exp, files=None):
    """The program run as a task runs it: expected.json, an artifacts folder holding `files` (none: no folder), and an
    output folder; its reward and its report."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "expected.json").write_text(json.dumps(exp, ensure_ascii=False), encoding="utf-8")
    artifacts, out = root / "artifacts", root / "verifier"
    if files is not None:
        artifacts.mkdir()
        for name, data in files.items():
            if isinstance(data, dict):                                 # a folder where a file should be
                (artifacts / name).mkdir()
            else:
                (artifacts / name).write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    code = V.main(["--expected", str(root / "expected.json"), "--artifacts", str(artifacts), "--out", str(out)])
    assert code == 0
    return json.loads((out / "reward.json").read_text(encoding="utf-8")), \
        json.loads((out / "report.json").read_text(encoding="utf-8"))


def test_main_writes_reward_and_report(tmp_path):
    rewards, report = run_main(tmp_path, FULL, {V.ANSWER_FILE: ANSWER, V.TOOLS_FILE: ""})
    assert rewards["reward"] == 1 and rewards["behavior_judged"] == 0
    assert report["schema"] == V.REPORT_SCHEMA and report["case_id"] == "qa-x" and report["rewards"] == rewards
    assert report["verifier"] == V.VERIFIER_VERSION and report["cited"] == [
        {"doc": "31/2099/QH99", "path": "d7.k1", "pin": None}]


@pytest.mark.parametrize("files", [None, {}], ids=["no-folder", "empty-folder"])
def test_main_with_no_artifacts_at_all_still_writes_a_reward(tmp_path, files):
    """What a `nop` agent leaves: Harbor reads reward.json whatever the agent did, and an absent one is an error."""
    rewards, report = run_main(tmp_path, FULL, files)
    assert rewards["reward"] == 0 and rewards["answer_present"] == 0
    assert all(value == 0 for value in rewards.values()), rewards
    assert "no final answer" in " ".join(report["reasons"]["answer_present"])


def test_main_reads_what_an_agent_may_write_badly(tmp_path):
    rewards, _ = run_main(tmp_path, expected(required=["31/2099/QH99#d7.k1"]),
                          {V.ANSWER_FILE: b"\xef\xbb\xbf" + ANSWER.encode("utf-8") + b"\xff\xfe\x00 tail",
                           V.TOOLS_FILE: b"\xff\xfe not json\n\x00\x00"})
    assert rewards["answer_present"] == 1 and rewards["evidence_required_cited"] == 1      # a BOM and bad bytes pass


def test_an_answer_file_that_holds_only_a_byte_order_mark_is_no_answer(tmp_path):
    rewards, _ = run_main(tmp_path, FULL, {V.ANSWER_FILE: b"\xef\xbb\xbf \n"})
    assert rewards["answer_present"] == 0 and rewards["reward"] == 0


def test_main_with_an_answer_that_is_a_folder(tmp_path):
    rewards, _ = run_main(tmp_path, expected(required=["31/2099/QH99#d7.k1"]), {V.ANSWER_FILE: {}})
    assert rewards["answer_present"] == 0 and rewards["reward"] == 0


def test_main_cuts_a_huge_answer_and_says_so(tmp_path):
    big = ANSWER + " " + "x" * (9 * 1024 * 1024)
    rewards, report = run_main(tmp_path, expected(required=["31/2099/QH99#d7.k1"]), {V.ANSWER_FILE: big})
    assert rewards["answer_present"] == 1 and rewards["evidence_required_cited"] == 1 and report["answer_cut"] is True
    _, small = run_main(tmp_path / "small", expected(), {V.ANSWER_FILE: ANSWER})
    assert small["answer_cut"] is False


def test_main_does_not_hide_a_broken_expected_json(tmp_path):
    """A verifier that cannot read what it must score is an error, not a zero: no reward file, so Harbor says so."""
    (tmp_path / "expected.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        V.main(["--expected", str(tmp_path / "expected.json"), "--artifacts", str(tmp_path), "--out", str(tmp_path / "o")])
    assert not (tmp_path / "o" / "reward.json").exists()
    with pytest.raises(FileNotFoundError):
        V.main(["--expected", str(tmp_path / "missing.json"), "--artifacts", str(tmp_path), "--out", str(tmp_path / "o")])
    assert not (tmp_path / "o" / "reward.json").exists()


@pytest.mark.parametrize("content", ['{"schema": "other/1"}', "{}", "[]", '"text"', '{"schema": null}',
                                     '{"schema": "sai-evalset/harbor-expected/2"}'])
def test_main_refuses_an_expected_json_of_another_schema(tmp_path, content):
    (tmp_path / "expected.json").write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=V.EXPECTED_SCHEMA):
        V.main(["--expected", str(tmp_path / "expected.json"), "--artifacts", str(tmp_path), "--out", str(tmp_path / "o")])
    assert not (tmp_path / "o" / "reward.json").exists()


def test_main_defaults_are_the_paths_a_task_uses():
    assert (V.ARTIFACTS_DIR, V.VERIFIER_DIR) == ("/logs/artifacts", "/logs/verifier")


# ---- weight: odd text, and a lot of it ---------------------------------------------------------------------------------------

def test_odd_text_never_breaks_a_score():
    for text in ("\x00\x00", "😀 " * 1000, "Điều 7 Luật " + "9" * 5000, "\N{ZERO WIDTH SPACE}" * 100 + ANSWER, "#" * 10000,
                 "31/2099/QH99#" + "d" * 3000, "\N{REPLACEMENT CHARACTER}" * 3, "\N{LINE SEPARATOR}\N{PARAGRAPH SEPARATOR}\x85" + ANSWER):
        got = score(FULL, text, calls())
        assert all(type(value) is int and value >= 0 for value in got.rewards.values())
        assert all(value in (0, 1) for key, value in got.rewards.items() if key != "extra_citations")


def test_a_large_reply_is_scored_fast():
    reply = (ANSWER + " ") * 20000 + "Điều 7 Luật 05/2090/QH90"            # about 1.4 MB, and a violation at its end
    start = time.perf_counter()
    got = score(FULL, reply, calls())
    assert time.perf_counter() - start < 10 and got.rewards["evidence_forbidden_absent"] == 0


def test_many_checks_on_a_large_reply_fold_it_once_per_mode():
    reply = (ANSWER + " ") * 25000                                          # about 1.7 MB: past what the citation reader reads
    checks = [{"id": f"c{n}", "type": "must_contain", "any_of": ["15 ngay lam viec"], "fold": "accents"}
              for n in range(300)]
    start = time.perf_counter()
    got = score(expected(checks=checks), reply)
    assert time.perf_counter() - start < 10 and all(got.rewards[f"check_c{n}"] == 1 for n in range(300))
    assert got.rewards["citations_within_cap"] == 0 and got.rewards["reward"] == 0         # and it is not an answer


def test_many_checks_and_references_are_scored():
    many = expected(required=[f"31/2099/QH99#d{n}" for n in range(1, 200)],
                    checks=[{"id": f"c{n}", "type": "must_contain", "any_of": [f"mục {n}"]} for n in range(1, 200)])
    reply = " ".join(f"Điều {n} Luật 31/2099/QH99 mục {n}" for n in range(1, 200))
    got = score(many, reply)
    assert got.rewards["evidence_required_cited"] == 1 and sum(key.startswith("check_") for key in got.rewards) == 199
    assert got.rewards["reward"] == 1


# ---- it is a standalone program -----------------------------------------------------------------------------------------------

def test_the_verifier_imports_only_the_standard_library():
    """A task runs it in python:3.12-slim with nothing installed, so it may import nothing of ours or anyone's."""
    tree = ast.parse(VERIFY.read_text(encoding="utf-8"))
    names = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    names |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module
              and node.level == 0}
    assert names and names <= set(sys.stdlib_module_names), names - set(sys.stdlib_module_names)
    assert not [node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.level]


@pytest.mark.parametrize("python", ["current", "python3.12"])
def test_the_verifier_runs_as_a_program(tmp_path, python):
    exe = sys.executable if python == "current" else shutil.which(python)
    if exe is None:
        pytest.skip(f"no {python} here")
    (tmp_path / "expected.json").write_text(json.dumps(FULL, ensure_ascii=False), encoding="utf-8")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / V.ANSWER_FILE).write_text(ANSWER, encoding="utf-8")
    (artifacts / V.TOOLS_FILE).write_text("", encoding="utf-8")
    run = subprocess.run([exe, str(VERIFY), "--expected", str(tmp_path / "expected.json"), "--artifacts",
                          str(artifacts), "--out", str(tmp_path / "out")], capture_output=True, text=True, timeout=60,
                         check=False, cwd=tmp_path, env={"PATH": "/usr/bin:/bin"})
    assert run.returncode == 0, run.stderr
    rewards = json.loads((tmp_path / "out" / "reward.json").read_text(encoding="utf-8"))
    assert rewards["reward"] == 1 and all(math.isfinite(value) for value in rewards.values())
    assert run.stdout.isascii()
