"""check v1, the gate: integrity, schema (through build), privacy, the vn-legal status and negative rules, isolation,
coverage and time, with what is still owed. Every set here is synthetic; the laws are made up (…/2099)."""

import json
import shutil
from datetime import date

import pytest
import yaml
from sai_evalset.candidates import load_candidates
from sai_evalset.check import _coverage, check
from sai_evalset.mine import mine
from sai_evalset.workspace import Workspace

from tests.flows import ENV, STATUS, TODAY, make_set, split_set
from tests.legal import PLANTED, leaked, legal_trace
from tests.plans import plan_data, qa_draft, with_expected
from tests.traces import cli



def rules(result, severity=None):
    return sorted({p.rule for p in result.problems if severity is None or p.severity == severity})


def numbered(n, **changes):
    return [qa_draft(case_id=f"qa-land-{i:04d}", question=f"Câu hỏi số {i} về đất đai?", **changes) for i in range(n)]


NO_VARIANTS = {"reported": [], "tracked": ["colloquial"]}      # the engine's unaccented variants would double each count
ALL_TEST = {"dev": 0.0, "test": 1.0, "holdout": 0.0}            # the pack's rules are errors in test, warnings before


def test_check_lists_what_is_owed(tmp_path):
    ws = make_set(tmp_path, numbered(10), slices=NO_VARIANTS)
    result = check(ws, today=TODAY)
    assert rules(result, "error") == ["COV-below-min"]
    assert any(line.startswith("qa-test: 0/62 eligible, 10 drafted") for line in result.owed)
    assert result.coverage[0] == {"target": "qa-test", "facet": None, "kind": "qa", "split": "test", "min": 62,   # ten
                                  "target_n": 100, "drafted": 10, "in_split": 0, "eligible": 0,             # on one
                                  "eligible_clusters": 0, "required_n": 620}                              # article


def test_needs_counts_the_clusters_as_cov_plan_n_does(tmp_path):
    """The card's "needs" column and COV-plan-n give one number: the stats' n times the mean cluster size."""
    result = check(make_set(tmp_path, numbered(10)), today=TODAY)
    row = result.coverage[0]
    message = next(p.message for p in result.problems if p.rule == "COV-plan-n")
    assert row["required_n"] > 62 and f"the {row['required_n']} its stats need" in message


def test_check_json_shape_and_exit_codes(tmp_path):
    ws = make_set(tmp_path, numbered(2))
    run = cli("check", ws.root, env=ENV)
    data = json.loads((ws.root / "check.json").read_text(encoding="utf-8"))
    assert run.returncode == 1 and data["errors"] == len([p for p in data["problems"] if p["severity"] == "error"])
    assert set(data) == {"checked", "engine", "errors", "warnings", "problems", "coverage", "owed", "largest_cluster",
                         "splits", "by_split", "eligible", "agreement"}
    assert run.stdout.splitlines()[-1].startswith("check: ")


def test_integrity(tmp_path):
    ws = make_set(tmp_path, numbered(1))
    (tmp_path / "status.csv").write_text(STATUS + "x", encoding="utf-8")
    (ws.root / "inputs" / "status.csv").write_text(STATUS + "\n", encoding="utf-8")
    check(ws, today=TODAY)
    (ws.root / "candidates").mkdir(exist_ok=True)
    ws.write_derived("candidates/mined.jsonl", b"")
    (ws.root / "candidates" / "mined.jsonl").write_text("edited\n", encoding="utf-8")
    assert {"INT-source-changed", "INT-derived-changed"} <= set(rules(check(Workspace.open(ws.root), today=TODAY)))


def test_cases_from_one_session_cluster_together(tmp_path):
    """Two turns of one conversation aren't independent cases: they share a cluster, and each keeps its candidate."""
    ws = make_set(tmp_path, [], slices=NO_VARIANTS)
    asked = ["Thủ tục tách thửa?", "Đất nông nghiệp chuyển mục đích?"]
    traces = [legal_trace(trace_id=f"z-{k}", session="session-z", user=asked[k], answer="Đáp.",
                          history=[(asked[0], "Đáp.")] if k else ()) for k in range(2)]
    (tmp_path / "z.json").write_text(json.dumps(traces, ensure_ascii=False), encoding="utf-8")
    mine(ws, [tmp_path / "z.json"])
    ids = {r["trace"]: r["id"] for r in load_candidates(Workspace.open(ws.root)).values() if r["kind"] == "turn"}
    drafts = []
    for k, article in enumerate(("d8", "d9")):
        draft = with_expected(qa_draft(case_id=f"qa-z{k}", origin="log", **{"from": ids[f"z-{k}"]}),
                              evidence={"required": [f"31/2099/QH99#{article}"], "acceptable": [], "forbidden": []})
        del draft["question"]
        drafts.append(draft)
    (ws.root / "cases" / "qa.yaml").write_text(yaml.safe_dump(drafts, allow_unicode=True), encoding="utf-8")
    result = check(Workspace.open(ws.root), today=TODAY)
    assert result.largest_cluster == (2, 2)
    built = [json.loads(line) for line in (ws.root / "build" / "set.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(case["sources"][0]["candidate"] == ids[case["sources"][0]["trace"]] and case["sources"][0]["session"]
               for case in built)


def test_inputs_are_pinned_where_the_set_keeps_them(tmp_path):
    """A moved set still holds its inputs; an edited copy of the status table is caught where check reads it."""
    ws = make_set(tmp_path, numbered(1))
    moved = tmp_path / "moved"
    shutil.move(str(ws.root), moved)
    assert "INT-source-changed" not in rules(check(Workspace.open(moved), today=TODAY))
    (moved / "inputs" / "status.csv").write_text(STATUS.replace("2099-01-01,,in_force", "2099-01-01,2099-03-01,repealed"),
                                                 encoding="utf-8")
    assert "INT-source-changed" in rules(check(Workspace.open(moved), today=TODAY), "error")


def test_privacy_errors_never_echo_values(tmp_path):
    ws = make_set(tmp_path, [qa_draft(notes=f"Hỏi lại {PLANTED['phone']}."), qa_draft(case_id="qa-b",
                                                                                      question="Đã che <phone> rồi?")])
    result = check(ws, today=TODAY)
    assert "PRV-detector" in rules(result, "error") and "PRV-mask-token" in rules(result, "warning")
    assert PLANTED["phone"] not in json.dumps([p.message for p in result.problems], ensure_ascii=False)


def test_the_plans_as_of_mode_reaches_each_case(tmp_path):
    """Evidence in force on as_of but not today is stale for a case judged now, and fine for one fixed at as_of."""
    draft = with_expected(qa_draft(), evidence={"required": ["05/2090/QH90#d7"], "acceptable": [], "forbidden": []})
    del draft["as_of"]
    fixed = check(make_set(tmp_path / "fixed", [draft], as_of="2094-06-01", as_of_mode="fixed"), today=TODAY)
    judged_now = check(make_set(tmp_path / "now", [draft], as_of="2094-06-01", as_of_mode="now"), today=TODAY)
    assert "VN-stale" in rules(judged_now, "warning") and "VN-stale" not in rules(fixed)


def test_a_target_that_needs_no_eligible_case_fails_the_gate(tmp_path):
    """min 0 would let check pass a set with no split, no label and no eligible case."""
    ws = make_set(tmp_path, numbered(2), targets=[{"id": "qa-test", "kind": "qa", "split": "test", "min": 0,
                                                   "target": 0}])
    assert "PLN-bad-value" in rules(check(ws, today=TODAY), "error")
    assert cli("card", ws.root, env=ENV).returncode == 0
    assert "Gate: not passed" in (ws.root / "card.md").read_text(encoding="utf-8")


def test_privacy_scans_every_string_of_every_draft(tmp_path):
    """A conversation draft (which build keeps for later) and a typed check's arguments are scanned too."""
    conversation = {"case_id": "conv-0001", "kind": "conversation", "origin": "authored", "persona": "citizen",
                    "domain": "land", "job": "ask", "notes": f"Gọi {PLANTED['phone']}",
                    "turns": [{"n": 1, "user": {"text": f"CCCD {PLANTED['cccd']}"}}]}
    called = {"id": "c2", "type": "tool_called", "name": "web_search", "args_contain": f"xe {PLANTED['plate']}"}
    qa = with_expected(qa_draft(case_id="qa-args"), checks=[called])
    result = check(make_set(tmp_path, [conversation, qa]), today=TODAY)
    flagged = {p.where for p in result.problems if p.rule == "PRV-detector"}
    assert any("conv-0001" in where for where in flagged) and any("qa-args" in where for where in flagged), flagged
    assert not leaked(json.dumps([p.message for p in result.problems], ensure_ascii=False))


def test_candidates_holding_a_hidden_name_fail_the_gate(tmp_path):
    ws = make_set(tmp_path, numbered(1))
    export = tmp_path / "h.json"
    export.write_text(json.dumps([legal_trace(trace_id="h1", user="Gửi Lan Anh: hỏi về đất.", answer="Được.")],
                                 ensure_ascii=False), encoding="utf-8")
    mine(ws, [export])
    (ws.root / "privacy.yaml").write_text("hide: [Lan Anh]\n", encoding="utf-8")
    result = check(Workspace.open(ws.root), today=TODAY)
    assert "PRV-hidden-candidate" in rules(result, "error")
    assert "Lan Anh" not in json.dumps([p.message for p in result.problems], ensure_ascii=False)


def test_status_rules(tmp_path):
    cases = [with_expected(qa_draft(case_id="qa-old"), evidence={"required": ["05/2090/QH90#d7"]}),
             qa_draft(case_id="qa-ok")]
    assert "VN-not-in-force" in rules(check(make_set(tmp_path, cases), today=TODAY), "warning")
    assert "VN-status-missing" in rules(check(make_set(tmp_path / "x", cases, status=None), today=TODAY))


def test_negative_rules(tmp_path):
    held = with_expected(qa_draft(case_id="fake-held", negative="fake_doc", question="Luật 31/2099/QH99 nói gì?"),
                         behavior="abstain", evidence={"forbidden": ["31/2099/QH99"]}, reference_answer=None, rubric=[])
    form = with_expected(qa_draft(case_id="form", negative="form_number", question="Mẫu số 01 điền sao?"),
                         behavior="abstain", evidence={}, reference_answer=None, rubric=[])
    mixed = qa_draft(case_id="mixed", negative="held_unheld")
    result = check(split_set(tmp_path, [held, form, mixed], status=STATUS, splits=ALL_TEST), today=TODAY)
    assert {"VN-fake-doc-held", "VN-held-unheld-behavior"} <= set(rules(result, "error"))
    assert {"VN-form-number-abstain", "VN-fake-doc-ascii"} <= set(rules(result, "warning"))


def test_repealed_and_held_ascii_negatives(tmp_path):
    repealed = with_expected(qa_draft(case_id="rep", negative="repealed_doc", question="Luật 31/2099/QH99 còn hiệu lực?"),
                             premise="outdated")
    held_ascii = with_expected(qa_draft(case_id="ascii", negative="held_ascii", question="Luat 31/2099/QH99 noi gi?"),
                               behavior="abstain", evidence={"forbidden": []}, reference_answer=None, rubric=[])
    result = check(split_set(tmp_path, [repealed, held_ascii], status=STATUS, splits=ALL_TEST), today=TODAY)
    assert {"VN-repealed-not-ended", "VN-held-ascii-behavior"} <= set(rules(result, "error"))


def test_from_a_session_and_a_personal_file_name(tmp_path):
    ws = make_set(tmp_path, [])
    asked = ["Hỏi lần một?", "Hỏi lần hai?"]
    traces = [legal_trace(trace_id=f"y-{k}", session="session-y", user=asked[k], answer="Đáp.",
                          history=[(asked[0], "Đáp.")] if k else ()) for k in range(2)]
    (tmp_path / "y.json").write_text(json.dumps(traces, ensure_ascii=False), encoding="utf-8")
    mine(ws, [tmp_path / "y.json"])
    session = next(r["id"] for r in load_candidates(Workspace.open(ws.root)).values() if r["kind"] == "session")
    draft = qa_draft(case_id="qa-from-session", origin="log", **{"from": session})
    (ws.root / "cases" / f"{PLANTED['phone']}.yaml").write_text(yaml.safe_dump([draft], allow_unicode=True),
                                                               encoding="utf-8")
    result = check(Workspace.open(ws.root), today=TODAY)
    assert {"BLD-from-kind", "PRV-name-personal"} <= set(rules(result, "error"))
    assert PLANTED["phone"] not in json.dumps([p.message for p in result.problems], ensure_ascii=False)


def test_a_set_made_with_another_pack_version(tmp_path):
    ws = make_set(tmp_path, numbered(1))
    ws.data["pack"]["version"] = "0"
    ws.save()
    assert "INT-pack-version" in rules(check(Workspace.open(ws.root), today=TODAY), "error")


def test_an_old_status_table_and_a_case_judged_after_it(tmp_path):
    ws = make_set(tmp_path, [qa_draft(as_of="2099-07-01")])          # the table was added on 2099-06-01
    result = check(ws, today=date(2099, 8, 1))                        # 61 days on: past the 30 the plan allows
    assert {"VN-status-old", "TIM-status-snapshot"} <= set(rules(result, "warning"))


def test_coverage_between_min_and_target(tmp_path):
    plan, _ = make_set(tmp_path, []).plan()
    rows, problems, _ = _coverage(plan, [{"case_id": f"qa-{n}", "kind": "qa", "split": "test", "eligible": True}
                                         for n in range(70)], 1.0)
    assert {p.rule for p in problems if p.where == "qa-test"} == {"COV-below-target"} and rows[0]["eligible"] == 70


def test_a_reference_the_generic_pack_cant_read(tmp_path):
    ws = Workspace.create(tmp_path / "generic", pack="generic", label="Generic", seed=7, today=TODAY)
    (ws.root / "plan.yaml").write_text(yaml.safe_dump(plan_data(), allow_unicode=True), encoding="utf-8")
    draft = with_expected(qa_draft(), evidence={"required": ["not a reference"], "acceptable": [], "forbidden": []})
    (ws.root / "cases" / "qa.yaml").write_text(yaml.safe_dump([draft], allow_unicode=True), encoding="utf-8")
    assert "SCH-ref" in rules(check(Workspace.open(ws.root), today=TODAY), "error")


def test_cluster_large_and_plan_n(tmp_path):
    result = check(make_set(tmp_path, numbered(12), slices=NO_VARIANTS), today=TODAY)   # all twelve require …#d7.k1
    assert "ISO-cluster-large" in rules(result, "warning") and result.largest_cluster == (12, 12)
    assert "COV-plan-n" in rules(result, "warning")


def test_time_rules(tmp_path):
    ws = make_set(tmp_path, [qa_draft(as_of="2099-12-01")], as_of="2099-06-01")
    assert "TIM-as-of-future" in rules(check(ws, today=TODAY), "warning")


@pytest.mark.parametrize("bad", [{"colour": "red"}, {"split": "test"}])
def test_schema_problems_come_through_build(tmp_path, bad):
    assert any(rule.startswith("SCH-") for rule in rules(check(make_set(tmp_path, [qa_draft(**bad)]), today=TODAY)))


def test_check_is_deterministic(tmp_path):
    ws = make_set(tmp_path, numbered(3))
    check(ws, today=TODAY)
    before = (ws.root / "check.json").read_bytes()
    check(Workspace.open(ws.root), today=TODAY)
    assert (ws.root / "check.json").read_bytes() == before


def test_check_counts_each_split_by_kind_and_cluster(tmp_path):
    """What an agent needs to judge a pilot comes from check, never from build/ or splits.json: the cases each target
    has drafted in its own split, and each split's cases by kind with their clusters."""
    ws = split_set(tmp_path, numbered(4) + [qa_draft(case_id="qa-traffic-0001", question="Vượt đèn đỏ phạt bao nhiêu?",
                                                     expected={"behavior": "answer", "evidence": {
                                                         "required": ["15/2099/NĐ-CP#d5.k2.a"]}})],
                   splits=ALL_TEST)
    result = check(Workspace.open(ws.root), today=TODAY)
    assert result.coverage[0]["drafted"] == 5 and result.coverage[0]["in_split"] == 5
    data = json.loads((ws.root / "check.json").read_text(encoding="utf-8"))
    assert data["by_split"]["test"] == {"cases": 5, "clusters": 2, "kinds": {"qa": 5}}
    assert data["by_split"]["dev"] == {"cases": 0, "clusters": 0, "kinds": {}}
    run = cli("check", ws.root, env=ENV)
    assert "test: 5 cases in 2 clusters (qa 5)" in run.stdout and "| in split |" in run.stdout
