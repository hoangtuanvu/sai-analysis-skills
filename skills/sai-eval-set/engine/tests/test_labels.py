"""Labels in effect: what the merged events make of each case, the set's agreement and eligibility, adjudication,
re-confirmation and top-ups. Every case and label here is made up, and the laws fictional (…/2099)."""

from datetime import date

import yaml
from sai_evalset.build import build
from sai_evalset.candidates import load_candidates
from sai_evalset.imports import import_table
from sai_evalset.labels import Agreement, agreed_evidence, agreement, effective, eligibility, read_events
from sai_evalset.merge import merge
from sai_evalset.model import validate_plan
from sai_evalset.packs import get_pack
from sai_evalset.sample import sample
from sai_evalset.sheets import issue
from sai_evalset.split import split
from sai_evalset.workspace import Workspace

from tests.flows import fill, label_all, labelled_set, make_set, mixed, signed, write_cases
from tests.plans import plan_data, qa_draft
from tests.xlsx import cells

VN = get_pack("vn-legal")
PLAN = validate_plan(plan_data(), pack=VN)[0]
MET = Agreement(pairs=10, kappa=0.9, interval=None, premise_kappa=None, jaccard_mean=None, double_share=0.3,
                labelled=20)
TODAY = date(2099, 6, 2)
ALL_TEST = {"dev": 0.0, "test": 1.0, "holdout": 0.0}
TWICE = {**plan_data()["labelling"], "double_share": 1.0}
DRAFT_EVIDENCE = {"required": ["31/2099/QH99#d7.k1"], "acceptable": [], "forbidden": [], "as_of": "2099-06-01"}


def case(**changes):
    found = {"case_id": "qa-a", "kind": "qa", "case_sha": "sha-1", "split": "test", "as_of": "2099-06-01",
             "drafts": {"behavior": "llm_drafted", "evidence": "llm_drafted", "reference_answer": "imported"},
             "expected": {"behavior": "answer", "evidence": {"required": ["31/2099/QH99#d7.k1"]},
                          "reference_answer": "Không quá 15 ngày làm việc."}}
    found.update(changes)
    return found


def event(labeller, item, action, value, *, seq=1, blind=False, kind="label", case_sha="sha-1", case_id="qa-a"):
    return {"seq": seq, "kind": kind, "sheet": f"{kind}-{labeller}-01", "labeller": labeller, "case_id": case_id,
            "item": item, "action": action, "value": value, "case_sha": case_sha, "blind": blind,
            "labelled_on": "2099-06-01"}


def labels(events, **changes):
    return effective(events, case(**changes), jaccard_min=0.8, pack=VN)


def judged(found, events, *, parent_eligible=None):
    return eligibility(found, effective(events, found, jaccard_min=0.8, pack=VN), agreement=MET, plan=PLAN, today=TODAY,
                       stale=[], parent_eligible=parent_eligible)


SIGNED = [event("L1", "behavior", "accept", "answer", seq=1), event("L1", "evidence", "accept", DRAFT_EVIDENCE, seq=2),
          event("L1", "reference_answer", "accept", "Không quá 15 ngày làm việc.", seq=3)]


def protected(ws, **at):
    ws = Workspace.open(ws.root)
    for key, value in at.items():
        setattr(ws, key, value)
    return [case for case in build(ws, write=False).cases if case["split"] in ("test", "holdout")]


def test_one_signer_writes_or_accepts():
    assert labels([event("L1", "behavior", "edit", "partial")])["behavior"].origin == "human_expert"
    accepted = labels([event("L1", "behavior", "accept", "answer")])
    assert accepted["behavior"].origin == "human_adjudicated" and accepted["behavior"].by == ("L1",)
    assert accepted["reference_answer"].origin == "imported" and not accepted["reference_answer"].signed


def test_two_blind_signers_agree_dispute_or_are_adjudicated():
    agree = labels([event("L1", "behavior", "accept", "answer", seq=1, blind=True),
                    event("L2", "behavior", "write", "answer", seq=2, blind=True)])["behavior"]
    assert (agree.origin, agree.by, agree.signed) == ("human_expert", ("L1", "L2"), True)
    split_ = [event("L1", "behavior", "accept", "answer", seq=1, blind=True),
              event("L2", "behavior", "write", "abstain", seq=2, blind=True)]
    assert labels(split_)["behavior"].disputed
    decided = labels(split_ + [event("L3", "behavior", "decide", "abstain", seq=3, kind="adjudicate")])["behavior"]
    assert (decided.origin, decided.adjudicator, decided.value) == ("human_adjudicated", "L3", "abstain")
    assert not labels([event("L1", "behavior", "edit", "partial", case_sha="sha-0")])["behavior"].signed


def test_evidence_agreement_intersects_and_widens():
    first = {**DRAFT_EVIDENCE, "required": ["31/2099/QH99#d7.k1", "15/2099/NĐ-CP#d5.k2"]}
    second = {**DRAFT_EVIDENCE, "required": ["31/2099/QH99#d7.k1", "15/2099/NĐ-CP#d5.k3"]}
    agreed = agreed_evidence(first, second, jaccard_min=0.8, pack=VN)
    assert agreed["required"] == ["15/2099/NĐ-CP#d5", "31/2099/QH99#d7.k1"]
    assert agreed["acceptable"] == ["15/2099/NĐ-CP#d5.k2", "15/2099/NĐ-CP#d5.k3"]
    assert agreed_evidence(first, {**first, "required": ["31/2099/QH99#d8"]}, jaccard_min=0.8, pack=VN) is None
    assert agreed_evidence({**first, "forbidden": ["15/2099/NĐ-CP#d5.k3"]}, second, jaccard_min=0.8, pack=VN) is None
    both = labels([event("L1", "evidence", "accept", first, seq=1, blind=True),
                   event("L2", "evidence", "write", second, seq=2, blind=True)])["evidence"]
    assert both.signed and both.value == agreed


def test_eligible_when_every_gating_item_is_signed():
    assert judged(case(), SIGNED) == (True, [])
    assert judged(case(), SIGNED[:2]) == (False, ["not signed: reference_answer"])
    rubric = [{"id": "r1", "text": "Nêu đúng 15 ngày", "weight": "essential"}]
    with_rubric = case(expected={**case()["expected"], "rubric": rubric})
    assert judged(with_rubric, SIGNED[:2] + [event("L1", "rubric:r1", "accept", rubric[0], seq=4)]) == (True, [])
    assert judged(case(split="dev"), SIGNED) == (False, ["in dev: only test and holdout cases count"])


def test_set_wide_agreement_gates_eligibility(tmp_path):
    ws = labelled_set(tmp_path, mixed(), disagree=[("qa-k-03", "behavior"), ("qa-k-06", "behavior")],
                      splits=ALL_TEST, labelling=TWICE)
    cases = protected(ws)
    assert len(cases) == 6 and all(case["why_not"][-1] == "agreement: κ 0.33 below 0.70" for case in cases)


def test_confirmations_gate_their_cases():
    turns = {"turns": [{"n": 1, "user": {"text": "Chào bạn."}}, {"n": 2, "user": {"text": "Hỏi gì?"}}], "target_turn": 2}
    talk = case(case_id="conv-a", kind="conversation", inherits="qa-a", input=turns)
    assert judged(talk, [], parent_eligible=True) == (False, ["history not confirmed neutral"])
    assert judged(talk, [event("L1", "history_neutral", "write", "yes", case_id="conv-a")], parent_eligible=True) == \
        (True, [])
    assert judged(talk, [event("L1", "history_neutral", "write", "no", case_id="conv-a")], parent_eligible=True)[1] == \
        ["history changes the answer (L1 said no)"]
    variant = case(case_id="qa-a-v", origin="variant", variant_of="qa-a")
    assert judged(variant, [], parent_eligible=True)[1] == ["variant not confirmed"]
    papers = case(documents=[{"ref": "src:user-docs:ket-luan-01", "role": "selected", "name": "Kết luận số 01.pdf",
                              "corpus_id": None}])
    assert judged(papers, SIGNED)[1] == ["documents not confirmed"]
    assert judged(papers, SIGNED + [event("L1", "documents_ok", "write", "yes", seq=4)]) == (True, [])


def test_engine_variants_and_derived_follow_their_parent():
    made = case(case_id="qa-a-unaccented", origin="variant", variant_of="qa-a", generated="unaccented")
    derived = case(case_id="qa-a-ret", kind="retrieval", origin="derived", derived_from="qa-a")
    for child in (made, derived):
        assert judged(child, [], parent_eligible=True) == (True, [])
        assert judged(child, [], parent_eligible=False) == (False, ["parent qa-a isn't eligible"])


def test_retired_cases_leave_and_are_topped_up(tmp_path):
    ws = make_set(tmp_path, [], status=None, slices={"reported": [], "tracked": []}, splits=ALL_TEST, labelling=TWICE)
    rows = [(f"Câu hỏi đất đai số {n}?", "Theo Điều 7 Luật 31/2099/QH99.", "đất đai") for n in range(6)] + \
        [(f"Câu hỏi giao thông số {n}?", "Theo Điều 5 Nghị định 15/2099/NĐ-CP.", "giao thông") for n in range(6)]
    (tmp_path / "q.csv").write_text("Câu hỏi,Trả lời,Lĩnh vực\n" + "".join(f'"{q}","{a}","{t}"\n' for q, a, t in rows),
                                    encoding="utf-8")
    import_table(ws, tmp_path / "q.csv", "question=Câu hỏi,answer=Trả lời,topic=Lĩnh vực")
    path, _ = sample(Workspace.open(ws.root), cell="qa-test", n=4)
    stubs = yaml.safe_load(path.read_text(encoding="utf-8"))
    for stub in stubs:
        stub.update(persona="citizen", domain="land", job="ask")
    path.write_text(yaml.safe_dump(stubs, allow_unicode=True, sort_keys=False), encoding="utf-8")
    split(Workspace.open(ws.root))
    ws = label_all(Workspace.open(ws.root), tmp_path, retire=["qa-test-0003"])
    retired = next(case for case in build(ws, write=False).cases if case["case_id"] == "qa-test-0003")
    assert "retired (retire by L1)" in retired["why_not"] and not retired["eligible"]
    topped, count = sample(Workspace.open(ws.root), cell="qa-test", top_up=True)
    assert topped.name == "sampled-qa-test-top-up-1.yaml" and count == 1
    candidates = load_candidates(Workspace.open(ws.root))
    old = next(stub for stub in stubs if stub["case_id"] == "qa-test-0003")
    new = yaml.safe_load(topped.read_text(encoding="utf-8"))[0]
    assert candidates[new["from"]]["topic"] == candidates[old["from"]]["topic"] and new["from"] != old["from"]


def test_a_case_relabelled_after_its_draft_changed_uses_the_new_labels(tmp_path):
    cases = mixed(4)
    ws = labelled_set(tmp_path, cases, splits=ALL_TEST, labelling=TWICE)
    first_merge = max(event["seq"] for event in read_events(ws))
    cases[0]["expected"]["reference_answer"] = "Có, trong 15 ngày."
    write_cases(ws, cases)
    build(Workspace.open(ws.root))
    again = issue(Workspace.open(ws.root), task="label", labellers=["L1", "L2"])
    assert {case_id for sheet in again for case_id in sheet.cases} == {"qa-k-01"}
    merge(Workspace.open(ws.root), [fill(sheet.path, tmp_path / f"again-{sheet.sheet_id}.xlsx",
                                         **signed(Workspace.open(ws.root), sheet)) for sheet in again])
    relabelled = next(case for case in protected(ws) if case["case_id"] == "qa-k-01")
    assert all(label["event"] > first_merge for label in relabelled["labels"].values() if label["event"])
    assert relabelled["eligible"], relabelled["why_not"]


def test_expired_cases_need_reconfirmation(tmp_path):
    ws = labelled_set(tmp_path, mixed(4), splits=ALL_TEST, labelling=TWICE, modified=date(2099, 6, 1),
                      refresh={"max_age_days": 30, "status_max_age_days": 30})
    later = date(2099, 8, 1)
    assert all("expired on 2099-07-01" in case["why_not"] for case in protected(ws, today=later))
    opened = Workspace.open(ws.root)
    opened.today = later
    sheets = issue(opened, task="confirm", labellers=["L1"])
    rows = [row for sheet in sheets for row in cells(sheet.path, "Confirm")]
    assert {row["item"] for row in rows} == {"reconfirm"} and len(rows) == 4
    answers = {(row["case_id"], row["item"]): "yes" for row in rows}
    merge(opened, [fill(sheet.path, tmp_path / f"again-{sheet.sheet_id}.xlsx", confirm=answers, modified=later)
                   for sheet in sheets])
    assert all(case["eligible"] for case in protected(ws, today=later))


def test_adjudicate_sheet_shows_both_values_unattributed(tmp_path):
    labelling = {**TWICE, "labellers": [*plan_data()["labelling"]["labellers"], {"id": "L1", "role": "adjudicator"}]}
    ws = labelled_set(tmp_path, mixed(4), disagree=[("qa-k-02", "behavior")], splits=ALL_TEST, labelling=labelling)
    assert issue(Workspace.open(ws.root), task="adjudicate", labellers=["L1"]) == []    # L1 labelled the case
    sheets = issue(Workspace.open(ws.root), task="adjudicate", labellers=["L3"])
    rows = [row for sheet in sheets for row in cells(sheet.path, "Disputes")]
    assert ("qa-k-02", "behavior") in [(row["case_id"], row["item"]) for row in rows]
    behaviour = next(row for row in rows if row["item"] == "behavior")
    assert {behaviour["value 1"], behaviour["value 2"]} == {"abstain", "answer"}
    assert all("L1" not in str(value) and "L2" not in str(value) for row in rows for value in row.values())
    chosen = "1" if behaviour["value 1"] == "abstain" else "2"
    decisions = {(row["case_id"], row["item"]): {"decision": chosen if row["item"] == "behavior" else "1"} for row in rows}
    merge(Workspace.open(ws.root), [fill(sheets[0].path, tmp_path / "decided.xlsx", disputes=decisions)])
    decided = next(case for case in protected(ws) if case["case_id"] == "qa-k-02")
    assert decided["labels"]["behavior"]["adjudicator"] == "L3" and decided["expected"]["behavior"] == "abstain"


def test_double_share_counts_every_case_labelled_twice(tmp_path):
    """A retrieval case labelled twice, blind, has no behaviour to pair, and is labelled twice all the same."""
    retrieval = {"case_id": "ret-0001", "kind": "retrieval", "origin": "authored", "question": "Điều kiện tách thửa đất?",
                 "persona": "citizen", "domain": "land", "job": "ask",
                 "expected": {"evidence": {"required": ["31/2099/QH99#d9.k1"]}}}
    ws = labelled_set(tmp_path, mixed(2) + [retrieval], splits=ALL_TEST, labelling=TWICE)
    agreed = agreement(read_events(ws), protected(ws), pack=VN, seed=7, jaccard_min=0.8)
    assert (agreed.pairs, agreed.labelled, agreed.double_share) == (2, 3, 1.0)


def test_label_origin_counts_the_answer_item_that_was_signed(tmp_path):
    """A signed reference answer stands for the essential rubric items (eligibility asks one of them), so an unsigned
    rubric item doesn't make the case's label origin a draft's."""
    abstain = qa_draft(case_id="qa-abstain-0002", question="Luật nào cấm nuôi rồng?",
                       expected={"behavior": "abstain", "evidence": {"forbidden": ["77/2099/NĐ-CP"]},
                                 "reference_answer": "Không có luật này."})
    ws = labelled_set(tmp_path, [qa_draft(), abstain], splits=ALL_TEST, labelling=TWICE)
    case = next(case for case in protected(ws) if case["case_id"] == "qa-land-0001")
    assert case["labels"]["rubric:r1"]["origin"] == "llm_drafted" and case["eligible"], case["why_not"]
    assert case["label_origin"] == "human_adjudicated"
