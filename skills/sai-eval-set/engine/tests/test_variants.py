"""Documents, variants and derived retrieval cases, and the links between cases. Every case here is made up, and the
laws fictional (…/2099)."""

from datetime import date

import yaml
from sai_evalset.build import BUILT, build
from sai_evalset.workspace import Workspace

from tests.plans import plan_data

CORPUS = "ref,corpus_id,name\nsrc:user-docs:ket-luan-01,u-01,Kết luận số 01 năm 2099.pdf\n"
DOC = {"ref": "src:user-docs:ket-luan-01", "role": "selected", "name": "Kết luận số 01 năm 2099.pdf"}
DERIVE = {"id": "ret-derived", "kind": "retrieval", "split": "test", "min": 62, "target": 80, "derive_from": "qa"}
NOT_REPORTED = {"reported": [], "tracked": ["colloquial"]}


def make(tmp_path, name="set", **plan_changes):
    ws = Workspace.create(tmp_path / name, pack="vn-legal", label="Synthetic", seed=7, today=date(2099, 6, 1))
    plan = plan_data(kinds=["qa", "retrieval", "conversation"], **plan_changes)
    (ws.root / "plan.yaml").write_text(yaml.safe_dump(plan, allow_unicode=True), encoding="utf-8")
    return Workspace.open(ws.root)


def qa(case_id, question, **changes):
    draft = {"case_id": case_id, "kind": "qa", "origin": "authored", "question": question, "persona": "citizen",
             "domain": "land", "job": "ask",
             "expected": {"behavior": "answer", "evidence": {"required": ["31/2099/QH99#d7.k1"]}}}
    draft.update(changes)
    return draft


def variant(case_id, of, question, kind="qa", **changes):
    return {"case_id": case_id, "kind": kind, "origin": "variant", "variant_of": of, "question": question, **changes}


def run(ws, *files):
    """Build from these cases files, each a list of drafts, named a.yaml, b.yaml and so on."""
    for path in (ws.root / "cases").glob("*.yaml"):
        path.unlink()
    for name, drafts in zip("abcdefgh", files):
        (ws.root / "cases" / f"{name}.yaml").write_text(yaml.safe_dump(drafts, allow_unicode=True, sort_keys=False),
                                                        encoding="utf-8")
    return build(ws)


def cases(built):
    return {case["case_id"]: case for case in built.cases}


def rules_of(built, case_id):
    return [p.rule for p in built.problems if p.where.endswith(f" {case_id}")]


def test_documents_resolve_through_the_corpus_map(tmp_path):
    ws = make(tmp_path, slices=NOT_REPORTED)
    conv = {"case_id": "conv-a", "kind": "conversation", "origin": "authored", "persona": "citizen", "domain": "land",
            "job": "ask", "input": {"mode": "live", "turns": [{"n": 1, "user": {"text": "Tóm tắt giúp tôi.",
                                                                                "documents": [DOC]}}]},
            "expected": {"behavior": "answer", "evidence": {"required": ["31/2099/QH99#d7.k1"]}}}
    drafts = [qa("qa-a", "Kết luận này nói gì về thời hạn?", documents=[DOC]), conv]
    built = cases(run(ws, drafts))
    assert built["qa-a"]["documents"] == [{**DOC, "corpus_id": None}]
    (ws.root / "inputs").mkdir(exist_ok=True)
    (ws.root / "inputs" / "corpus_map.csv").write_text(CORPUS, encoding="utf-8")
    built = cases(run(ws, drafts))
    assert built["qa-a"]["documents"] == [{**DOC, "corpus_id": "u-01"}]
    assert built["conv-a"]["input"]["turns"][0]["user"]["documents"] == [{**DOC, "corpus_id": "u-01"}]


def test_unaccented_variants_follow_the_reported_slice(tmp_path):
    ws = make(tmp_path)                                          # plan_data reports the unaccented slice
    built = cases(run(ws, [qa("qa-a", "Thời hạn cấp đổi sổ đỏ?", documents=[DOC]),
                           qa("qa-b", "thoi han tach thua la bao lau")]))
    made, parent = built["qa-a-unaccented"], built["qa-a"]
    assert made["question"] == "Thoi han cap doi so do?" and made["generated"] == "unaccented"
    assert (made["origin"], made["variant_of"], made["kind"]) == ("variant", "qa-a", "qa")
    assert made["expected"] == parent["expected"] and made["documents"] == parent["documents"]
    assert made["as_of"] == parent["as_of"] and set(made["slices"]) == set(parent["slices"]) | {"unaccented"}
    assert "qa-b-unaccented" not in built                        # typed without accents already
    plain = make(tmp_path, "plain", slices=NOT_REPORTED)
    assert "qa-a-unaccented" not in cases(run(plain, [qa("qa-a", "Thời hạn cấp đổi sổ đỏ?")]))


def test_authored_variant_takes_the_parent_expectations(tmp_path):
    ws = make(tmp_path, slices=NOT_REPORTED)
    built = cases(run(ws, [variant("qa-a-colloquial", "qa-a", "sổ đỏ cấp lại mất bao lâu vậy?", slices=["colloquial"]),
                           qa("qa-a", "Thời hạn cấp đổi sổ đỏ?", documents=[DOC], persona="lawyer")]))
    mine, parent = built["qa-a-colloquial"], built["qa-a"]
    assert mine["expected"] == parent["expected"] and mine["documents"] == parent["documents"]
    assert (mine["persona"], mine["domain"], mine["job"]) == ("lawyer", "land", "ask")
    assert "colloquial" in mine["slices"] and mine["question"] == "sổ đỏ cấp lại mất bao lâu vậy?"


def test_derived_retrieval_cases(tmp_path):
    ws = make(tmp_path, slices=NOT_REPORTED, targets=[*plan_data()["targets"], DERIVE])
    abstain = qa("qa-b", "Nghị định 77/2099/ND-CP quy định gì?", negative="fake_doc",
                 expected={"behavior": "abstain", "premise": "false", "evidence": {"forbidden": ["77/2099/NĐ-CP"]}})
    built = cases(run(ws, [qa("qa-a", "Thời hạn cấp đổi sổ đỏ?"), abstain]))
    derived, parent = built["qa-a-ret"], built["qa-a"]
    assert (derived["kind"], derived["origin"], derived["derived_from"]) == ("retrieval", "derived", "qa-a")
    assert derived["expected"] == {"evidence": parent["expected"]["evidence"]}
    assert derived["question"] == parent["question"] and derived["drafts"] == {"evidence": parent["drafts"]["evidence"]}
    assert "qa-b-ret" not in built
    plain = make(tmp_path, "plain", slices=NOT_REPORTED)
    assert "qa-a-ret" not in cases(run(plain, [qa("qa-a", "Thời hạn cấp đổi sổ đỏ?")]))


def test_links_resolve_and_never_cycle(tmp_path):
    ws = make(tmp_path, slices=NOT_REPORTED)
    assert "SCH-link" in rules_of(run(ws, [variant("qa-x", "qa-nope", "Hỏi lại được không?")]), "qa-x")
    built = run(ws, [variant("qa-a", "qa-b", "Câu hỏi một?"), variant("qa-b", "qa-a", "Câu hỏi hai?")])
    found = [p for p in built.problems if p.rule == "SCH-link"]
    assert len(found) == 2 and all("cycle" in p.message for p in found) and built.cases == []
    ret = {"case_id": "ret-a", "kind": "retrieval", "origin": "authored", "question": "Thời hạn cấp đổi?",
           "domain": "land", "expected": {"evidence": {"required": ["31/2099/QH99#d7.k1"]}}}
    conv = {"case_id": "conv-a", "kind": "conversation", "origin": "authored", "persona": "citizen", "domain": "land",
            "job": "ask", "inherits": "ret-a",
            "input": {"mode": "live", "turns": [{"n": 1, "user": {"text": "Chào bạn."}}, {"n": 2}]}}
    built = run(ws, [ret, conv, variant("ret-v", "qa-p", "Thời hạn?", kind="retrieval"), qa("qa-p", "Thời hạn?")])
    assert "SCH-link" in rules_of(built, "conv-a") and "SCH-link" in rules_of(built, "ret-v")
    broken = qa("qa-q", "Câu hỏi khác?", expected={"behavior": "maybe"})
    assert "which didn't build" in " ".join(p.message for p in run(
        ws, [broken, variant("qa-q-v", "qa-q", "Câu khác?")]).problems if p.rule == "SCH-link")


def test_the_engine_s_cases_repeat_no_duplicate_warning(tmp_path):
    ws = make(tmp_path, targets=[*plan_data()["targets"], DERIVE])
    built = run(ws, [qa("qa-a", "Thời hạn cấp đổi sổ đỏ?"), qa("qa-b", "Thời hạn cấp đổi sổ đỏ?")])
    assert {"qa-b-unaccented", "qa-b-ret"} <= set(cases(built))
    assert [p.rule for p in built.problems] == ["BLD-duplicate-question"]       # qa-b's own, said once


def test_build_order_is_deterministic(tmp_path):
    ws = make(tmp_path, targets=[*plan_data()["targets"], DERIVE])
    parent = qa("qa-a", "Thời hạn cấp đổi sổ đỏ?", documents=[DOC])
    colloquial = variant("qa-a-colloquial", "qa-a", "sổ đỏ cấp lại mất bao lâu vậy?")
    conv = {"case_id": "conv-a", "kind": "conversation", "origin": "authored", "persona": "citizen", "domain": "land",
            "job": "ask", "inherits": "qa-a",
            "input": {"mode": "live", "turns": [{"n": 1, "user": {"text": "Chào bạn."}}, {"n": 2}]}}
    run(ws, [parent, colloquial, conv])
    first = (ws.root / BUILT).read_bytes()
    assert all(f'"{case_id}"'.encode() in first for case_id in ("qa-a-unaccented", "qa-a-ret", "conv-a"))
    run(ws, [conv, colloquial], [parent])
    assert (ws.root / BUILT).read_bytes() == first
