"""mine: Langfuse exports into masked turn and session candidates, with a summary of counts only. Every trace here is
synthetic (tests/legal.py)."""

import json
import os
import time
import tracemalloc
from datetime import date

import pytest
import yaml
from sai_evalset.check import check
from sai_evalset.imports import import_table
from sai_evalset.mine import mine
from sai_evalset.workspace import Workspace

from tests.legal import (ATTACHED_BLOCK, CONTEXT_BLOCK, FILE_TOOLS, ID_PATTERN, PLANTED, SEARCH, SEARCH_RESULT,
                         file_agent_trace, leaked, legal_trace, no_user_trace)
from tests.plans import plan_data
from tests.traces import cli

ENV = {**os.environ, "SAI_TODAY": "2099-06-01"}
ASKED = ["Chào bạn.", "Tôi hỏi về đất.", "Cấp đổi sổ đỏ mất bao lâu?"]


def make_set(tmp_path, name="set", **plan_changes):
    ws = Workspace.create(tmp_path / name, pack="vn-legal", label="Synthetic", seed=7, today=date(2099, 6, 1))
    data = plan_data(evidence={"tools": [SEARCH], "id_pattern": ID_PATTERN}, **plan_changes)
    (ws.root / "plan.yaml").write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return ws


def session_turn(k: int, session: str = "session-a", **kwargs) -> dict:
    return legal_trace(trace_id=f"{session}-{k}", session=session, user=ASKED[k - 1], answer="Không quá 15 ngày.",
                       history=[(ASKED[i], "Đáp.") for i in range(k - 1)],
                       tools=[(SEARCH, {"q": "cấp đổi"}, SEARCH_RESULT)], **kwargs)


def write_json(path, traces):
    path.write_text(json.dumps(traces, ensure_ascii=False), encoding="utf-8")
    return path


def write_jsonl(path, traces, extra_lines=()):
    lines = [json.dumps(t, ensure_ascii=False) for t in traces] + list(extra_lines)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def mined(ws):
    return [json.loads(line) for line in (ws.root / "candidates" / "mined.jsonl").read_text().splitlines()]


def test_mine_json_and_jsonl(tmp_path):
    ws = make_set(tmp_path)
    first = write_json(tmp_path / "a.json", [session_turn(1), session_turn(2)])
    second = write_jsonl(tmp_path / "b.jsonl", [session_turn(3), session_turn(1, "session-b"), session_turn(2, "session-b")])
    report = mine(ws, [first, second])
    assert report.traces == 5 and report.turns == 5 and report.sessions == 2 and report.added == ["a.json", "b.jsonl"]
    records = mined(ws)
    sessions = [r for r in records if r["kind"] == "session"]
    assert sorted(s["ks"] for s in sessions) == [[1, 2], [1, 2, 3]] and all(s["complete"] for s in sessions)
    turns = [r for r in records if r["kind"] == "turn"]
    assert {t["source"] for t in turns} == {"S1", "S2"}
    assert all(t["retrieved"] == ["31/2099/QH99#d7.k1@2099-01-01", "05/2090/QH90#d7@2090-07-01"] for t in turns)
    assert "candidates/mined.jsonl" in ws.data["derived"] and (ws.root / "mine.md").is_file()


def test_mine_same_file_twice_is_noop(tmp_path):
    ws = make_set(tmp_path)
    export = write_json(tmp_path / "a.json", [session_turn(1)])
    mine(ws, [export])
    before = (ws.root / "candidates" / "mined.jsonl").read_bytes()
    report = mine(Workspace.open(ws.root), [export])
    assert report.already == ["a.json"] and report.added == []
    assert (ws.root / "candidates" / "mined.jsonl").read_bytes() == before


def test_mine_again_after_settings_change(tmp_path):
    ws = make_set(tmp_path)
    export = write_json(tmp_path / "a.json", [session_turn(1)])
    mine(ws, [export])
    data = plan_data(evidence={"tools": [SEARCH]})
    (ws.root / "plan.yaml").write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    report = mine(Workspace.open(ws.root), [export])
    assert report.added == ["a.json"] and len(Workspace.open(ws.root).data["sources"]) == 1
    turns = [r for r in mined(ws) if r["kind"] == "turn"]
    assert len(turns) == 1 and turns[0]["retrieved"] == ["31/2099/QH99", "05/2090/QH90"]


def test_mine_again_after_privacy_yaml_changes(tmp_path):
    ws = make_set(tmp_path)
    export = write_json(tmp_path / "a.json", [legal_trace(trace_id="h1", user="Gửi Lan Anh: hỏi về đất.", answer="Được.")])
    mine(ws, [export])
    assert "Lan Anh" in (ws.root / "candidates" / "mined.jsonl").read_text(encoding="utf-8")
    (ws.root / "privacy.yaml").write_text("hide: [Lan Anh]\n", encoding="utf-8")
    report = mine(Workspace.open(ws.root), [export])
    assert report.added == ["a.json"]
    assert "Lan Anh" not in (ws.root / "candidates" / "mined.jsonl").read_text(encoding="utf-8")
    assert "clean" not in next(r for r in mined(ws) if r["kind"] == "turn")["flags"]


def docs_trace(trace_id: str, block: str, session: str) -> dict:
    return legal_trace(trace_id=trace_id, session=session, stamp=False, answer="Đây là bản tóm tắt.",
                       user=f"{block}[Fri 2099-06-05 22:55 GMT+7] Tóm tắt văn bản này.")


def test_mine_again_after_the_corpus_map_changes(tmp_path):
    ws = make_set(tmp_path)
    export = write_json(tmp_path / "d.json", [docs_trace("d1", CONTEXT_BLOCK, "session-d")])
    mine(ws, [export])
    (tmp_path / "corpus.csv").write_text("ref,corpus_id,name\nsrc:user-docs:ket-luan-01,u-01,Kết luận số 01 năm 2099.pdf\n",
                                         encoding="utf-8")
    assert cli("inputs", ws.root, tmp_path / "corpus.csv", "--kind", "corpus_map", env=ENV).returncode == 0
    report = mine(Workspace.open(ws.root), [export])
    assert report.added == ["d.json"]
    turn = next(r for r in mined(ws) if r["kind"] == "turn")
    assert turn["user"]["documents"][0]["ref"] == "src:user-docs:ket-luan-01"


def test_mine_md_counts_documents(tmp_path):
    ws = make_set(tmp_path)
    mine(ws, [write_json(tmp_path / "d.json", [docs_trace("d1", CONTEXT_BLOCK, "session-d1"),
                                               docs_trace("d2", ATTACHED_BLOCK, "session-d2")])])
    assert ("Documents: 2 turns rest on documents the user selected or attached; 0 of 2 documents named in the corpus "
            "map." in (ws.root / "mine.md").read_text(encoding="utf-8"))


def test_summaries_are_engine_files(tmp_path):
    ws = make_set(tmp_path)
    mine(ws, [write_json(tmp_path / "a.json", [session_turn(1)])])
    (tmp_path / "q.csv").write_text("Câu hỏi\nThủ tục ly hôn?\n", encoding="utf-8")
    import_table(Workspace.open(ws.root), tmp_path / "q.csv", "question=Câu hỏi")
    assert {"mine.md", "import.md"} <= set(Workspace.open(ws.root).data["derived"])
    (ws.root / "mine.md").write_text("edited\n", encoding="utf-8")
    problems = check(Workspace.open(ws.root), today=date(2099, 6, 1)).problems
    assert any(p.rule == "INT-derived-changed" and p.where == "mine.md" for p in problems)


def file_plan(tmp_path, ws, **evidence):
    data = plan_data(evidence=evidence or {"tools": [SEARCH], "id_pattern": ID_PATTERN})
    data["agent"]["tools"] = data["agent"]["tools"] + list(FILE_TOOLS)
    (ws.root / "plan.yaml").write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")


def test_mine_one_trace_per_file_in_five_sessions(tmp_path):
    ws = make_set(tmp_path)
    file_plan(tmp_path, ws)
    every_tool = [(name, {"x": 1}, "xong.") for name in FILE_TOOLS[1:]]
    exports = []
    for n, (session, k) in enumerate([("s1", 1), ("s1", 2), ("s2", 1), ("s3", 1), ("s4", 1), ("s5", 1)], 1):
        history = [("Câu hỏi đầu?", "Đáp.")] if k == 2 else ()
        trace = file_agent_trace(trace_id=f"one-{n}", session=session, user=f"Câu hỏi {n}?", answer="Đáp.",
                                 history=history, reads=[(f"/kb/file-{n}.md", "Nội dung.")], tools=every_tool)
        exports.append(write_json(tmp_path / f"turn-{n}.json", trace))
    report = mine(Workspace.open(ws.root), exports)
    summary = (ws.root / "mine.md").read_text(encoding="utf-8")
    assert report.turns == 6 and report.sessions == 5 and "k=1 5, k=2 1, k=3 0, k=4 0, k=5+ 0" in summary
    assert all(name in summary for name in FILE_TOOLS)


def test_mine_md_reports_each_evidence_tool(tmp_path):
    ws = make_set(tmp_path)
    file_plan(tmp_path, ws, tools=["read_file"], id_pattern=r"doc-[0-9a-z-]+(?=\.md)")
    (tmp_path / "corpus.csv").write_text("ref,corpus_id\n31/2099/QH99#d7,doc-31-d7\n", encoding="utf-8")
    assert cli("inputs", ws.root, tmp_path / "corpus.csv", "--kind", "corpus_map", env=ENV).returncode == 0
    reads = [(f"/corpus/{name}.md", "Nội dung.") for name in ("doc-31-d7", "doc-x", "doc-y")]
    trace = file_agent_trace(trace_id="reads", session="session-r", user="Tra cứu.", answer="Đáp.", reads=reads)
    mine(Workspace.open(ws.root), [write_json(tmp_path / "r.json", [trace])])
    assert ("Evidence tools: read_file 3 calls, 1 with ids kept, 2 ids dropped (neither a reference nor in the corpus "
            "map)." in (ws.root / "mine.md").read_text(encoding="utf-8"))


def test_mine_md_lists_twenty_sources_then_counts(tmp_path):
    ws = make_set(tmp_path)
    exports = [write_json(tmp_path / f"t-{n:02d}.json", session_turn(1, f"session-{n}")) for n in range(25)]
    mine(ws, exports)
    summary = (ws.root / "mine.md").read_text(encoding="utf-8")
    assert sum(line.startswith("| S") for line in summary.splitlines()) == 20
    assert "and 5 more sources: set.json lists every one." in summary


def test_mine_again_after_the_candidate_format_changes(tmp_path):
    ws = make_set(tmp_path)
    export = write_json(tmp_path / "a.json", [session_turn(1)])
    mine(ws, [export])
    ws = Workspace.open(ws.root)
    del ws.data["sources"][0]["settings"]["format"]
    ws.save()
    assert mine(Workspace.open(ws.root), [export]).added == ["a.json"]


def test_mine_changed_file_refused(tmp_path):
    ws = make_set(tmp_path)
    export = write_json(tmp_path / "a.json", [session_turn(1)])
    assert cli("mine", ws.root, export, env=ENV).returncode == 0
    write_json(export, [session_turn(2)])
    run = cli("mine", ws.root, export, env=ENV)
    assert run.returncode == 2 and "export it to a new file" in run.stderr


def test_mine_refuses_personal_file_name(tmp_path):
    ws = make_set(tmp_path)
    export = write_json(tmp_path / "session_0912345678.json", [session_turn(1)])
    run = cli("mine", ws.root, export, env=ENV)
    assert run.returncode == 2 and "rename" in run.stderr and "0912345678" not in run.stderr


def test_mine_writes_no_planted_values(tmp_path):
    ws = make_set(tmp_path)
    trace = legal_trace(trace_id="p1", user=f"Tôi là {PLANTED['name']}, gọi {PLANTED['phone']}.",
                        answer=f"Ghi CCCD {PLANTED['cccd']}, xe {PLANTED['plate']}, ở {PLANTED['address']}.")
    mine(ws, [write_json(tmp_path / "p.json", [trace])])
    for name in ("candidates/mined.jsonl", "mine.md"):
        text = (ws.root / name).read_text(encoding="utf-8")
        assert not leaked(text), name


def test_mine_counts_skipped(tmp_path):
    ws = make_set(tmp_path)
    export = write_jsonl(tmp_path / "x.jsonl", [session_turn(1), no_user_trace()], extra_lines=["not json"])
    report = mine(ws, [export])
    assert report.turns == 1 and report.skipped == {"no-user-message": 1, "bad-line": 1}
    summary = (ws.root / "mine.md").read_text(encoding="utf-8")
    assert "no-user-message 1" in summary and "bad-line 1" in summary


def test_mine_stops_at_max_traces(tmp_path):
    ws = make_set(tmp_path)
    export = write_jsonl(tmp_path / "x.jsonl", [legal_trace(trace_id=f"t{n}", user=f"Câu hỏi số {n}?", answer="Đáp.")
                                                for n in range(5)])
    report = mine(ws, [export], max_traces=2)
    assert report.turns == 2 and report.stopped_at == 2
    assert "stopped at 2 traces" in (ws.root / "mine.md").read_text(encoding="utf-8")


def test_mine_is_deterministic(tmp_path):
    traces = [session_turn(1), session_turn(2), session_turn(3)]
    outputs = []
    for name in ("one", "two"):
        ws = make_set(tmp_path, name)
        mine(ws, [write_json(tmp_path / f"{name}.json", traces)])
        outputs.append(((ws.root / "candidates" / "mined.jsonl").read_bytes(), (ws.root / "mine.md").read_bytes()))
    assert outputs[0][0] == outputs[1][0]
    assert outputs[0][1].replace(b"one.json", b"x") == outputs[1][1].replace(b"two.json", b"x")


def test_mine_long_tool_result_fast(tmp_path):
    ws = make_set(tmp_path)
    huge = "Điều khoản dài. Gọi 0912345678. " * 60000                       # about 2 MB
    export = write_json(tmp_path / "big.json", [legal_trace(trace_id="big", user="Hỏi?", answer="Đáp.",
                                                            tools=[(SEARCH, {"q": "x"}, huge)])])
    started = time.perf_counter()
    assert mine(ws, [export]).turns == 1
    assert time.perf_counter() - started < 2.0


@pytest.mark.slow
def test_mine_5000_jsonl_traces_budget(tmp_path):
    ws = make_set(tmp_path)
    export = write_jsonl(tmp_path / "many.jsonl", [session_turn(1 + n % 3, f"s{n // 3}") for n in range(5000)])
    tracemalloc.start()
    started = time.perf_counter()
    report = mine(ws, [export])
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert report.turns == 5000 and elapsed < 60 and peak < 500 * 1024 * 1024
