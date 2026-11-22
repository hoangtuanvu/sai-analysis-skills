"""list and show: paging masked candidates, and showing one, or one part of a turn re-read from its pinned source,
masked. Every trace and row is synthetic."""

import json
import os
from datetime import date

import pytest
import yaml
from sai_evalset.candidates import load_candidates, one_line, page_of, sampled, select, show
from sai_evalset.imports import import_table
from sai_evalset.mine import mine
from sai_evalset.refusals import Refusal
from sai_evalset.workspace import Workspace

from tests.legal import DRAFT, ID_PATTERN, PLANTED, SEARCH, SEARCH_RESULT, WEB, legal_trace
from tests.plans import plan_data
from tests.traces import cli

ENV = {**os.environ, "SAI_TODAY": "2099-06-01"}


@pytest.fixture
def ws(tmp_path):
    ws = Workspace.create(tmp_path / "set", pack="vn-legal", label="Synthetic", seed=7, today=date(2099, 6, 1))
    plan = plan_data(evidence={"tools": [SEARCH], "id_pattern": ID_PATTERN})
    (ws.root / "plan.yaml").write_text(yaml.safe_dump(plan, allow_unicode=True), encoding="utf-8")
    traces = [legal_trace(trace_id="t1", user="Vượt đèn đỏ bị phạt bao nhiêu?", answer="Phạt tiền.",
                          tools=[(SEARCH, {"q": "đèn đỏ"}, SEARCH_RESULT), (WEB, {"q": "x"}, f"Gọi {PLANTED['phone']}")]),
              legal_trace(trace_id="t2", user="Soạn đơn giúp tôi.", answer="Đây là đơn.", session="session-b",
                          tools=[(DRAFT, {"x": 1}, "Đã soạn.")]),
              legal_trace(trace_id="t3", user="Còn gì nữa?", answer="Hết.", session="session-b",
                          history=[("Soạn đơn giúp tôi.", "Đây là đơn.")])]
    (tmp_path / "x.json").write_text(json.dumps(traces, ensure_ascii=False), encoding="utf-8")
    mine(ws, [tmp_path / "x.json"])
    (tmp_path / "q.csv").write_text("Câu hỏi\nThủ tục ly hôn?\nTHU TUC LY HON\n", encoding="utf-8")
    import_table(Workspace.open(ws.root), tmp_path / "q.csv", "question=Câu hỏi")
    return Workspace.open(ws.root)


def test_list_pages_and_header(ws):
    run = cli("list", ws.root, env=ENV)
    lines = run.stdout.splitlines()
    assert run.returncode == 0 and lines[0] == "candidates 7, page 1 of 1" and len(lines) == 8
    assert page_of(list(range(120)), 3) == list(range(100, 120))


def test_list_and_show_mask_with_the_current_privacy_yaml(ws):
    (ws.root / "privacy.yaml").write_text("hide: [ly hôn]\n", encoding="utf-8")
    run = cli("list", ws.root, "--kind", "question", env=ENV)
    assert run.returncode == 0 and "<name>" in run.stdout
    assert "ly hôn" not in run.stdout.lower() and "ly hon" not in run.stdout.lower()
    question = next(r for r in load_candidates(ws).values() if r["kind"] == "question")
    assert "ly hôn" not in show(Workspace.open(ws.root), question["id"]).lower()


def test_list_grep_ignores_accents(ws):
    records = list(load_candidates(ws).values())
    found = select(records, grep="vuot den do", fold=ws.pack.fold)
    assert [r["kind"] for r in found] == ["turn"] and "Vượt đèn đỏ" in one_line(found[0])
    assert len(select(records, kind="question", grep="thu tuc ly hon", fold=ws.pack.fold)) == 2


def test_list_filters_tool_min_turns_clean(ws):
    records = list(load_candidates(ws).values())
    assert [r["trace"] for r in select(records, tool=DRAFT)] == ["t2"]
    assert [len(r["turns"]) for r in select(records, kind="session", min_turns=2)] == [2]
    assert all("clean" in r["flags"] for r in select(records, clean=True))


def test_list_sample_is_seeded(ws):
    records = list(load_candidates(ws).values())
    assert sampled(records, 3, 7) == sampled(records, 3, 7) and len(sampled(records, 3, 7)) == 3


def test_show_candidate_and_session(ws):
    records = load_candidates(ws)
    turn = next(r for r in records.values() if r["kind"] == "turn" and r["trace"] == "t1")
    assert json.loads(show(ws, turn["id"]))["user"]["text"] == "Vượt đèn đỏ bị phạt bao nhiêu?"
    session = next(r for r in records.values() if r["kind"] == "session" and len(r["turns"]) == 2)
    assert len(show(ws, session["id"]).splitlines()) == 2


def test_show_tool_result_masked(ws):
    turn = next(r for r in load_candidates(ws).values() if r["kind"] == "turn" and r["trace"] == "t1")
    shown = show(ws, turn["id"], part="tool-result:2")
    assert "<phone>" in shown and PLANTED["phone"] not in shown
    assert show(ws, turn["id"], part="answer") == "Phạt tiền."


def test_show_part_finds_a_hashed_trace(ws, tmp_path):
    """M5: a trace id holding personal data is stored hashed; show --part still finds the trace in its source."""
    trace = legal_trace(trace_id=f"trace-{PLANTED['phone']}", user="Thủ tục ly hôn?", answer="Nộp đơn tại tòa.",
                        session="session-h")
    (tmp_path / "h.json").write_text(json.dumps([trace], ensure_ascii=False), encoding="utf-8")
    mine(Workspace.open(ws.root), [tmp_path / "h.json"])
    opened = Workspace.open(ws.root)
    hashed = next(r for r in load_candidates(opened).values() if r["kind"] == "turn" and r["trace"].startswith("h-"))
    assert show(opened, hashed["id"], part="answer") == "Nộp đơn tại tòa."


def test_show_after_source_changed_prints_stored_record(ws, tmp_path):
    turn = next(r for r in load_candidates(ws).values() if r["kind"] == "turn" and r["trace"] == "t1")
    (tmp_path / "x.json").write_text("[]", encoding="utf-8")
    shown = show(ws, turn["id"], part="answer")
    assert "the source changed since it was mined" in shown and '"user"' in shown


def test_show_unknown_id_refused(ws):
    with pytest.raises(Refusal) as caught:
        show(ws, "t-000000000000")
    assert caught.value.key == "unknown-id"
    run = cli("show", ws.root, "t-000000000000", env=ENV)
    assert run.returncode == 2 and "`list` shows the candidates" in run.stderr


def test_show_max_cuts_each_long_text_and_keeps_the_json_whole(ws):
    """--max cuts each text longer than it, marking the cut; what show prints still parses, its ids whole."""
    turn = next(r for r in load_candidates(ws).values() if r["kind"] == "turn" and r["trace"] == "t1")
    run = cli("show", ws.root, turn["id"], "--max", "12", env=ENV)
    assert run.returncode == 0, run.stderr
    shown = json.loads(run.stdout)
    assert shown["id"] == turn["id"] and shown["trace"] == "t1"
    assert shown["user"]["text"] == "Vượt đèn đỏ …[cut: 30 characters in all]"
    assert shown["answer"]["text"] == "Phạt tiền."                    # short enough: whole
    assert show(ws, turn["id"], part="tool-result:2", most=5).endswith("…[cut: 11 characters in all]")
