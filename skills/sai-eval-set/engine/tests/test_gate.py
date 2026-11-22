"""check v2: isolation across splits, replayed histories, documents, the pack's rules by split, integrity and time.
Every case here is made up, and the laws fictional (…/2099)."""

import json
import shutil
from datetime import date

from sai_evalset.build import build
from sai_evalset.check import check, severity_in
from sai_evalset.mine import mine
from sai_evalset.packs import get_pack
from sai_evalset.rules import format_problem
from sai_evalset.sheets import issue
from sai_evalset.split import load_splits
from sai_evalset.workspace import Workspace

from tests.flows import ENV, STATUS, TODAY, labelled_set, make_set, mixed, replan, split_set, write_cases
from tests.legal import CONTEXT_BLOCK, PLANTED, legal_trace
from tests.plans import plan_data, qa_draft
from tests.traces import cli

VN = get_pack("vn-legal")

ALL_TEST = {"dev": 0.0, "test": 1.0, "holdout": 0.0}
ALL_DEV = {"dev": 1.0, "test": 0.0, "holdout": 0.0}
NO_VARIANTS = {"reported": [], "tracked": []}
TWICE = {"labellers": [{"id": "L1", "role": "expert"}, {"id": "L2", "role": "expert"}, {"id": "L3", "role": "adjudicator"}],
         "roster": "kept by the legal team lead", "double_share": 1.0}
NO_ADJUDICATOR = {"labellers": [{"id": "L1", "role": "expert"}, {"id": "L2", "role": "expert"}],
                  "roster": "kept by the legal team lead", "double_share": 1.0}
SIX = [{"id": "qa-test", "kind": "qa", "split": "test", "min": 6, "target": 6}]
DOC = {"ref": "src:user-docs:ket-luan-01", "role": "selected", "name": "Kết luận số 01 năm 2099.pdf"}
ASKED = "vượt đèn đỏ bằng xe máy bị phạt bao nhiêu tiền"


def twenty():
    return [qa_draft(case_id=f"qa-d{a}-{i:02d}", question=f"Câu hỏi {i} về Điều {a}?",
                     expected={"behavior": "answer", "evidence": {"required": [f"31/2099/QH99#d{a}.k{i % 3 + 1}"]},
                               "reference_answer": f"Theo Điều {a}."})
            for a in range(5, 10) for i in range(4)]


def rules(result, severity=None):
    return {p.rule for p in result.problems if severity is None or p.severity == severity}


def found(result, rule):
    return [p for p in result.problems if p.rule == rule]


def in_two_splits(tmp_path, change):
    """The twenty cases split, then one case in test changed by `change(test_case, dev_case)`."""
    cases = twenty()
    ws = split_set(tmp_path, cases)
    assigned = load_splits(ws)["cases"]
    dev = next(case for case in cases if assigned[case["case_id"]]["split"] == "dev")
    test = next(case for case in cases if assigned[case["case_id"]]["split"] == "test")
    change(test, dev)
    write_cases(ws, cases)
    return check(Workspace.open(ws.root), today=TODAY), test


def conversation(case_id, *, tool="mcp__law__search", lead="Chào bạn, tôi có một câu hỏi về đất đai nhà mình ạ."):
    return {"case_id": case_id, "kind": "conversation", "origin": "authored", "persona": "citizen", "domain": "land",
            "job": "ask", "input": {"mode": "replay", "turns": [
                {"n": 1, "user": {"text": lead}, "assistant": {"text": "Bạn cứ hỏi.",
                                                               "tool_calls": [{"name": tool, "args": "{}"}]}},
                {"n": 2, "user": {"text": f"Câu hỏi riêng của {case_id}?"}}]},
            "expected": {"behavior": "answer", "evidence": {"required": [f"31/2099/QH99#d{20 + int(case_id[-1])}"]}}}


def test_severity_in():
    assert (severity_in("test"), severity_in("holdout"), severity_in("dev"), severity_in(None)) == \
        ("error", "error", "warning", "warning")


def test_iso_key_across(tmp_path):
    result, _ = in_two_splits(tmp_path, lambda test, dev: test.update(question=dev["question"]))
    assert "ISO-key-across" in rules(result, "error")


def test_iso_cluster_across(tmp_path):
    result, _ = in_two_splits(tmp_path, lambda test, dev: test["expected"]["evidence"].update(
        required=list(dev["expected"]["evidence"]["required"])))
    assert "ISO-cluster-across" in rules(result, "error")
    assert any("split --reconcile" in p.message for p in found(result, "ISO-cluster-across"))


def test_iso_near_duplicate(tmp_path):
    def near(test, dev):
        dev["question"], test["question"] = ASKED, ASKED + " vậy"
    result, _ = in_two_splits(tmp_path, near)
    assert "ISO-near-duplicate" in rules(result, "warning") and "ISO-key-across" not in rules(result)


def test_iso_split_share(tmp_path):
    cases = [case for case in twenty() if case["case_id"] < "qa-d7"]       # two clusters: dev and test, no holdout
    result = check(split_set(tmp_path, cases), today=TODAY)
    assert "ISO-split-share" in rules(result, "warning")


def test_iso_holdout_changed(tmp_path):
    cases = twenty()
    ws = split_set(tmp_path, cases)
    holdout = next(case for case in cases if load_splits(ws)["cases"][case["case_id"]]["split"] == "holdout")
    holdout["expected"]["reference_answer"] = "Một câu trả lời khác."
    write_cases(ws, cases)
    assert [p.where for p in found(check(Workspace.open(ws.root), today=TODAY), "ISO-holdout-changed")] == \
        [holdout["case_id"]]


def test_iso_case_missing(tmp_path):
    """A holdout case's draft deleted, or renamed (which would bring it back as a new case), is caught."""
    cases = twenty()
    ws = split_set(tmp_path, cases)
    assigned = load_splits(ws)["cases"]
    held = sorted(case_id for case_id, entry in assigned.items() if entry["split"] == "holdout")
    kept = [case for case in cases if case["case_id"] != held[0]]
    renamed = next(case for case in kept if case["case_id"] == held[1])
    renamed["case_id"] = renamed["case_id"] + "-moi"
    write_cases(ws, kept)
    problems = found(check(Workspace.open(ws.root), today=TODAY), "ISO-case-missing")
    assert [(p.severity, p.where) for p in problems] == [("error", held[0]), ("error", held[1])]
    assert all("restore it, or retire it on a sheet" in p.message for p in problems)


def test_cnv_tool_undeclared(tmp_path):
    ws = make_set(tmp_path, [conversation("conv-1", tool="teleport")], status=None, kinds=["qa", "retrieval",
                                                                                          "conversation"])
    assert "CNV-tool-undeclared" in rules(check(ws, today=TODAY), "warning")


def test_cnv_history_reused(tmp_path):
    cases = [conversation(f"conv-{n}") for n in range(1, 4)]
    ws = split_set(tmp_path, cases, kinds=["qa", "retrieval", "conversation"], splits=ALL_TEST)
    assert "CNV-history-reused" in rules(check(ws, today=TODAY), "warning")


def test_doc_not_in_corpus(tmp_path):
    cases = [qa_draft(documents=[dict(DOC)])]
    assert "DOC-not-in-corpus" in rules(check(split_set(tmp_path, cases, splits=ALL_TEST), today=TODAY), "error")
    dev = split_set(tmp_path, cases, name="dev", splits=ALL_DEV)
    assert "DOC-not-in-corpus" in rules(check(dev, today=TODAY), "warning")


def test_vn_negative_expected(tmp_path):
    fake = qa_draft(case_id="qa-fake", negative="fake_doc", question="Nghị định 77/2099/ND-CP nói gì?",
                    expected={"behavior": "abstain", "evidence": {"forbidden": ["77/2099/NĐ-CP"]}})
    early = qa_draft(case_id="qa-early", negative="not_yet_in_force", question="Luật 31/2099/QH99 khi nào có hiệu lực?",
                     as_of_mode="fixed", expected={"behavior": "answer", "premise": "false",
                                                   "evidence": {"required": ["31/2099/QH99#d7.k1"]}})
    result = check(split_set(tmp_path, [fake, early], splits=ALL_TEST, status=STATUS), today=TODAY)
    wheres = {p.where for p in found(result, "VN-negative-expected") if p.severity == "error"}
    assert {"qa-fake", "qa-early"} <= wheres                        # premise left out; 31/2099/QH99 is in force


def test_int_sheet_unmerged(tmp_path):
    ws = split_set(tmp_path, twenty())
    (ws.root / "sheets" / "returned").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ws.root / "set.json", ws.root / "sheets" / "returned" / "label-L9-01.xlsx")
    assert "INT-sheet-unmerged" in rules(check(Workspace.open(ws.root), today=TODAY), "warning")


def test_tim_expired(tmp_path):
    ws = labelled_set(tmp_path, twenty()[:4], splits=ALL_TEST, labelling=TWICE, modified=date(2099, 6, 1),
                      refresh={"max_age_days": 30, "status_max_age_days": 30})
    assert "TIM-expired" in rules(check(Workspace.open(ws.root), today=date(2099, 8, 1)), "error")


def test_pack_rules_are_errors_in_protected_splits_and_warnings_in_dev(tmp_path):
    old = [qa_draft(case_id="qa-old", expected={"behavior": "answer", "evidence": {"required": ["05/2090/QH90#d7"]}})]
    before = make_set(tmp_path, old, name="before", slices=NO_VARIANTS)
    severities = {"before": {p.severity for p in found(check(before, today=TODAY), "VN-not-in-force")}}
    for name, shares in (("test", ALL_TEST), ("dev", ALL_DEV)):
        ws = split_set(tmp_path, old, name=name, status=STATUS, splits=shares)
        severities[name] = {p.severity for p in found(check(ws, today=TODAY), "VN-not-in-force")}
    assert severities == {"before": {"warning"}, "test": {"error"}, "dev": {"warning"}}


def test_document_names_with_personal_data_fail_the_gate(tmp_path):
    named = qa_draft(documents=[{**DOC, "name": f"Đơn {PLANTED['name']}.pdf"}])
    problems = found(check(split_set(tmp_path, [named]), today=TODAY), "PRV-detector")
    assert any("documents[0].name" in p.message for p in problems)
    assert all(PLANTED["name"] not in p.message for p in problems)


def test_corpus_map_owed_when_documents_wait(tmp_path):
    ws = make_set(tmp_path, [], status=None)
    trace = legal_trace(trace_id="doc-1", stamp=False, answer="Đây là tóm tắt.",
                        user=f"{CONTEXT_BLOCK}[Fri 2099-06-05 22:55 GMT+7] Tóm tắt văn bản này.")
    (tmp_path / "t.json").write_text(json.dumps([trace], ensure_ascii=False), encoding="utf-8")
    mine(ws, [tmp_path / "t.json"])
    assert "inputs/corpus_map.csv, and the documents 1 turns rest on (the data owner)" in \
        check(Workspace.open(ws.root), today=TODAY).owed


def test_check_json_counts_splits(tmp_path):
    ws = split_set(tmp_path, twenty())
    check(ws, today=TODAY)
    assert json.loads((ws.root / "check.json").read_text(encoding="utf-8"))["splits"] == \
        {"dev": 8, "test": 8, "holdout": 4}


# ---- eligibility, agreement, coverage and what is owed -------------------------------------------------------------

def test_elg_not_eligible(tmp_path):
    problems = found(check(split_set(tmp_path, twenty()), today=TODAY), "ELG-not-eligible")
    assert len(problems) == 12 and {p.severity for p in problems} == {"error"}     # test and holdout; dev isn't held
    assert all(p.message == "not signed: behavior, evidence, reference_answer" for p in problems)


def test_retired_cases_are_attrition_not_errors(tmp_path):
    ws = labelled_set(tmp_path, mixed(4), retire=["qa-k-01"], splits=ALL_TEST, labelling=TWICE)
    assert "qa-k-01" not in {p.where for p in found(check(ws, today=TODAY), "ELG-not-eligible")}


def test_elg_unknown_labeller(tmp_path):
    ws = labelled_set(tmp_path, mixed(4), splits=ALL_TEST, labelling=TWICE)
    ws = replan(ws, labelling={**TWICE, "labellers": [{"id": "L1", "role": "expert"}, {"id": "L3", "role": "adjudicator"}]})
    assert [(p.severity, p.where) for p in found(check(ws, today=TODAY), "ELG-unknown-labeller")] == [("error", "L2")]


def test_elg_future_review(tmp_path):
    ws = labelled_set(tmp_path, mixed(4), splits=ALL_TEST, labelling=TWICE, modified=date(2099, 7, 1))
    problems = found(check(Workspace.open(ws.root), today=TODAY), "ELG-future-review")
    assert {(p.severity, p.where) for p in problems} == {("error", f"qa-k-0{k}") for k in range(1, 5)}


def test_elg_dev_unsigned_once(tmp_path):
    problems = found(check(split_set(tmp_path, twenty()), today=TODAY), "ELG-dev-unsigned")
    assert [(p.severity, p.message) for p in problems] == \
        [("warning", "8 dev cases hold unsigned items: results on dev rest on drafts")]


def test_elg_accept_all(tmp_path):
    """Only the drafts a labeller saw count: a blind row must be written, so it says nothing of accepting."""
    ws = labelled_set(tmp_path, mixed(40), disagree=[(f"qa-k-{k:02d}", "behavior") for k in range(1, 41)],
                      splits=ALL_TEST, labelling={**TWICE, "double_share": 0.1})
    assert [(p.severity, p.where) for p in found(check(ws, today=TODAY), "ELG-accept-all")] == [("warning", "L1")]


def test_agr_double_share(tmp_path):
    ws = labelled_set(tmp_path, mixed(10), splits=ALL_TEST)             # the plan's 0.2: 2 of the 10 labelled twice
    ws = replan(ws, labelling={**plan_data()["labelling"], "double_share": 0.5})
    problems = found(check(ws, today=TODAY), "AGR-double-share")
    assert [p.severity for p in problems] == ["error"] and "0.20" in problems[0].message and "0.50" in problems[0].message


def test_agr_kappa_below_the_bar(tmp_path):
    ws = labelled_set(tmp_path, mixed(), disagree=[("qa-k-03", "behavior"), ("qa-k-06", "behavior")], splits=ALL_TEST,
                      labelling=TWICE)
    problems = found(check(ws, today=TODAY), "AGR-kappa")
    assert [p.severity for p in problems] == ["error"] and "0.33" in problems[0].message


def test_kappa_undefined_when_every_pair_has_one_behaviour(tmp_path):
    ws = labelled_set(tmp_path, twenty()[:3], splits=ALL_TEST, labelling=TWICE)
    problems = found(check(ws, today=TODAY), "AGR-kappa")
    assert len(problems) == 1 and "undefined" in problems[0].message and "other behaviours" in problems[0].message


def test_agr_kappa_low_bound(tmp_path):
    ws = labelled_set(tmp_path, mixed(10), disagree=[("qa-k-01", "behavior")], splits=ALL_TEST, labelling=TWICE)
    result = check(ws, today=TODAY)
    assert "AGR-kappa-low-bound" in rules(result, "warning") and "AGR-kappa" not in rules(result)


def test_agr_few_pairs(tmp_path):
    ws = labelled_set(tmp_path, mixed(4), splits=ALL_TEST, labelling=TWICE)
    assert "AGR-few-pairs" in rules(check(ws, today=TODAY), "warning")


def test_agr_not_measured(tmp_path):
    ws = labelled_set(tmp_path, mixed(4), splits=ALL_TEST, labelling={**TWICE, "double_share": 0.0})
    result = check(ws, today=TODAY)
    assert "AGR-not-measured" in rules(result, "warning") and not {"AGR-kappa", "AGR-double-share"} & rules(result)


def test_agr_rules_wait_for_a_merged_label(tmp_path):
    assert not {rule for rule in rules(check(split_set(tmp_path, twenty()), today=TODAY)) if rule.startswith("AGR-")}


def test_cov_slice_n(tmp_path):
    ws = split_set(tmp_path, twenty(), slices={"reported": ["unaccented"], "tracked": []})
    assert [(p.severity, p.where) for p in found(check(ws, today=TODAY), "COV-slice-n")] == [("warning", "unaccented")]


def test_coverage_counts_eligible_clusters(tmp_path):
    ws = labelled_set(tmp_path, mixed(6), splits=ALL_TEST, labelling=TWICE, targets=SIX)
    row = check(ws, today=TODAY).coverage[0]
    assert (row["eligible"], row["eligible_clusters"]) == (6, 6)


def test_coverage_counts_variants_only_toward_their_slice(tmp_path):
    targets = [{"id": "qa-test", "kind": "qa", "split": "test", "min": 1, "target": 1},
               {"id": "qa-unaccented", "kind": "qa", "split": "test", "slice": "unaccented", "min": 1, "target": 1}]
    ws = split_set(tmp_path, mixed(4), splits=ALL_TEST, targets=targets, slices={"reported": ["unaccented"], "tracked": []})
    rows = {row["target"]: row for row in check(ws, today=TODAY).coverage}
    assert (rows["qa-test"]["drafted"], rows["qa-unaccented"]["drafted"]) == (4, 4)


def test_conversation_targets_count_their_turn(tmp_path):
    targets = [{"id": "conv-k2", "kind": "conversation", "split": "test", "min": 1, "target": 1, "k": 2},
               {"id": "conv-k5", "kind": "conversation", "split": "test", "min": 1, "target": 1}]
    ws = split_set(tmp_path, [conversation(f"conv-{n}") for n in range(1, 4)], kinds=["qa", "retrieval", "conversation"],
                   splits=ALL_TEST, targets=targets)
    rows = {row["target"]: row for row in check(ws, today=TODAY).coverage}
    assert (rows["conv-k2"]["drafted"], rows["conv-k5"]["drafted"]) == (3, 0)


def test_owed_names_roles_and_no_absent_adjudicator(tmp_path):
    ws = labelled_set(tmp_path, mixed(6), disagree=[("qa-k-01", "behavior"), ("qa-k-02", "behavior")], splits=ALL_TEST,
                      labelling=NO_ADJUDICATOR)
    owed = check(ws, today=TODAY).owed
    assert any("disputed items (qa-k-01 behavior" in line and
               line.endswith(" need an adjudicator: name one in the plan (the plan's owner)") for line in owed), owed
    assert not any("the adjudicator)" in line for line in owed) and all(line.endswith(")") for line in owed), owed


def test_owed_sends_disputes_and_their_sheet_to_the_adjudicator(tmp_path):
    ws = labelled_set(tmp_path, mixed(6), disagree=[("qa-k-01", "behavior")], splits=ALL_TEST, labelling=TWICE)
    issue(Workspace.open(ws.root), task="adjudicate", labellers=["L3"])
    owed = check(Workspace.open(ws.root), today=TODAY).owed
    assert any("disputed items" in line and line.endswith("(the adjudicator)") for line in owed), owed
    assert any("adjudicate-L3-01" in line and line.endswith("(the adjudicator)") for line in owed), owed


def test_owed_counts_unsigned_protected_cases_for_the_experts(tmp_path):
    owed = check(split_set(tmp_path, twenty()), today=TODAY).owed
    assert "12 test and holdout cases hold unsigned items: label them on label sheets (the experts)" in owed, owed
    assert not any("they need a split" in line for line in owed)


def test_a_signed_set_passes_the_gate(tmp_path):
    ws = labelled_set(tmp_path, mixed(6), splits=ALL_TEST, labelling=TWICE, targets=SIX)
    result = check(ws, today=TODAY)
    assert result.errors == 0, [format_problem(p) for p in result.problems if p.severity == "error"]
    run = cli("check", ws.root, env=ENV)
    assert run.returncode == 0 and "| eligible | clusters | needs" in run.stdout


def test_check_json_reports_agreement(tmp_path):
    ws = labelled_set(tmp_path, mixed(10), splits=ALL_TEST)
    check(ws, today=TODAY)
    data = json.loads((ws.root / "check.json").read_text(encoding="utf-8"))
    agreed = data["agreement"]
    assert set(agreed) == {"pairs", "kappa", "low", "high", "premise_kappa", "jaccard_mean", "double_share",
                           "plan_double_share"}
    assert (agreed["pairs"], agreed["kappa"], agreed["double_share"], agreed["plan_double_share"]) == (2, 1.0, 0.2, 0.2)
    assert data["eligible"] == 10


def test_privacy_reads_text_not_the_engines_ids():
    """A cluster id, a candidate or session key, an export's trace id, a corpus id: ids, which a plate or phone pattern
    can match by chance (about 3 in 100 hex ids look like a plate). The scan reads what people wrote."""
    from sai_evalset.check import _texts
    plate_like = "29a1234567"
    case = {"case_id": "qa-1", "case_sha": plate_like, "cluster_id": f"c-{plate_like}", "from": f"t-{plate_like}",
            "question": "Hỏi?", "input": {"session": f"s-{plate_like}", "k": 5},
            "sources": [{"source": "S1", "trace": plate_like, "observation": plate_like, "candidate": f"t-{plate_like}",
                         "session": plate_like, "path": "export.json"}],
            "documents": [{"ref": "src:user-docs:01", "role": "selected", "name": "Đơn.pdf", "corpus_id": plate_like}]}
    case["input"] = {"mode": "replay", "turns": [{"n": 1, "user": {"text": "Hỏi?", "source": f"q-{plate_like}"}}]}
    assert [path for path, _ in _texts(case)] == ["question", "input.mode", "input.turns[0].user.text",
                                                  "sources[0].path", "documents[0].ref", "documents[0].role",
                                                  "documents[0].name"]


def test_check_prints_a_warning_on_many_cases_once(tmp_path):
    """A warning rule firing on more than WARNINGS_LISTED cases prints one line: its count and a few case ids. Errors
    stay listed in full, and check.json keeps every problem."""
    from sai_evalset.limits import WARNING_EXAMPLES, WARNINGS_LISTED
    ws = split_set(tmp_path, twenty())
    early = {**ENV, "SAI_TODAY": "2099-01-01"}                     # as_of 2099-06-01 is after this today
    run = cli("check", ws.root, env=early)
    future = [line for line in run.stdout.splitlines() if "TIM-as-of-future" in line]
    kept = [p for p in json.loads((ws.root / "check.json").read_text("utf-8"))["problems"]
            if p["rule"] == "TIM-as-of-future"]
    assert len(kept) == 20 > WARNINGS_LISTED
    ids = sorted(p["where"] for p in kept)
    assert future == [f"warning TIM-as-of-future on 20 cases ({', '.join(ids[:WARNING_EXAMPLES])} and 17 more): "
                      "as_of 2099-06-01 is after today"], run.stdout
    errors = [p for p in json.loads((ws.root / "check.json").read_text("utf-8"))["problems"] if p["severity"] == "error"]
    printed = [line for line in run.stdout.splitlines() if line.startswith("error ")]
    assert len(printed) == len(errors) > 0


def test_owed_names_each_disputed_item_and_its_case(tmp_path):
    """The adjudicator's line names every disputed item with its case: one outside the gating items (a premise, say)
    is named nowhere else, and the adjudicate sheet is not the agent's to open."""
    ws = labelled_set(tmp_path, mixed(6), disagree=[("qa-k-01", "behavior"), ("qa-k-02", "behavior")], splits=ALL_TEST,
                      labelling=TWICE)
    result = check(Workspace.open(ws.root), today=TODAY)
    disputed = sorted((case["case_id"], item) for case in build(Workspace.open(ws.root), write=False).cases
                      if case.get("split") in ("test", "holdout")
                      for item, label in (case.get("labels") or {}).items() if label.get("disputed"))
    assert {case_id for case_id, _ in disputed} == {"qa-k-01", "qa-k-02"}
    line = next(line for line in result.owed if "disputed items" in line)
    named = ", ".join(f"{case_id} {item}" for case_id, item in disputed)
    assert line == f"{len(disputed)} disputed items ({named}): decide them on an adjudicate sheet (the adjudicator)"


def test_ids_people_write_are_read_as_text():
    """An id inside a tool call's arguments or result is what the agent sent or got, and a rubric item's or check's id
    is written by a person: both are read (and masked) as text. An engine id holding a dict is text too."""
    from sai_evalset.check import _texts
    from sai_evalset.masking import mask_fields
    case = {"case_id": "qa-1", "expected": {"rubric": [{"id": "goi-0912345678", "text": "Nêu thời hạn"}]},
            "input": {"turns": [{"n": 1, "assistant": {"tool_calls": [
                {"name": "mcp__law__get", "args": {"id": "001099012345"}, "result": {"id": "0912345678"}}]}}]},
            "source": {"note": "Gọi 0912345678"}}
    paths = [path for path, _ in _texts(case)]
    assert {"expected.rubric[0].id", "input.turns[0].assistant.tool_calls[0].args.id",
            "input.turns[0].assistant.tool_calls[0].result.id", "source.note"} <= set(paths)
    assert "case_id" not in paths
    masked = json.dumps(mask_fields(case, VN.masker()), ensure_ascii=False)
    assert "001099012345" not in masked and "0912345678" not in masked and '"qa-1"' in masked


def test_a_rubric_item_id_is_a_slug():
    from sai_evalset.model import validate_case
    problems = [p.message for p in validate_case(qa_draft(expected={
        "behavior": "answer", "evidence": {"required": ["31/2099/QH99#d7.k1"]},
        "rubric": [{"id": "Nêu Thời Hạn", "text": "Nêu thời hạn", "weight": "important"}]}), where="cases/qa.yaml",
        plan=None, pack=VN, lists={})]
    assert any("expected.rubric[0]" in message for message in problems), problems
