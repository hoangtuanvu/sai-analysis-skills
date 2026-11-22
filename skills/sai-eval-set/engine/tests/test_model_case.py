"""A case draft, held to the model: one test per rule, on drafts made from tests/plans.py."""

import unicodedata

from sai_evalset.model import load_yaml, validate_case, validate_plan
from sai_evalset.packs import get_pack

from tests.plans import plan_data, qa_draft, with_expected

VN = get_pack("vn-legal")
GENERIC = get_pack("generic")
PLAN = validate_plan(plan_data(), pack=VN)[0]
LISTS = {"internal_names": ["agent-core"]}


def check(draft, plan=PLAN, pack=VN):
    return validate_case(draft, where="cases/qa.yaml#1", plan=plan, pack=pack, lists=LISTS)


def rules(draft, **kwargs):
    return sorted({p.rule for p in check(draft, **kwargs)})


def test_valid_qa_and_retrieval_drafts_pass():
    assert check(qa_draft()) == []
    imported = qa_draft(origin="import")
    del imported["question"]
    imported["from"] = "q-0123456789ab"
    assert check(imported) == []
    retrieval = {"case_id": "ret-land-0001", "kind": "retrieval", "origin": "import", "from": "q-0123456789ab",
                 "domain": "land", "as_of": "2099-06-01", "expected": {"evidence": {"required": ["31/2099/QH99#d7.k1"]}}}
    assert check(retrieval) == []


def test_unknown_and_missing_fields():
    assert rules(qa_draft(colour="red")) == ["SCH-unknown-field"]
    draft = qa_draft()
    del draft["persona"]
    assert rules(draft) == ["SCH-missing-field"]
    assert rules(qa_draft(persona=None)) == ["SCH-missing-field"]
    authored = qa_draft()
    del authored["question"]
    assert rules(authored) == ["SCH-missing-field"]


def test_engine_owned_field_refused():
    assert rules(qa_draft(split="test")) == ["SCH-engine-owned"]
    assert rules(qa_draft(generated="unaccented")) == ["SCH-engine-owned"]
    assert rules(qa_draft(comments=[{"by": "L1", "text": "x"}])) == ["SCH-engine-owned"]


def test_not_nfc():
    assert rules(qa_draft(question=unicodedata.normalize("NFD", "Vượt đèn đỏ bị phạt bao nhiêu?"))) == ["SCH-not-nfc"]


def test_undeclared_facets():
    assert rules(qa_draft(domain="tax")) == ["SCH-undeclared"]
    assert rules(qa_draft(slices=["made-up"])) == ["SCH-undeclared"]
    assert rules(with_expected(qa_draft(), checks=[{"id": "c1", "type": "must_not_contain", "list": "nope"}])) == \
        ["SCH-undeclared"]
    assert rules(with_expected(qa_draft(), checks=[{"id": "c1", "type": "tool_called", "name": "teleport"}])) == \
        ["SCH-undeclared"]


def test_behavior_evidence_rules():
    assert rules(with_expected(qa_draft(), evidence={"required": []})) == ["SCH-behavior-evidence"]
    assert rules(with_expected(qa_draft(), behavior="abstain")) == ["SCH-behavior-evidence"]
    abstain = with_expected(qa_draft(), behavior="abstain", evidence={"forbidden": ["77/2099/QH99"]},
                            reference_answer=None, rubric=[], checks=[])
    assert check(abstain) == []


def test_bad_values_and_duplicates():
    assert rules(qa_draft(case_id="Bad Id")) == ["SCH-bad-value"]
    assert rules(with_expected(qa_draft(), behavior="maybe")) == ["SCH-bad-value"]
    rubric = [{"id": "r1", "text": "a", "weight": "essential"}, {"id": "r1", "text": "b", "weight": "pitfall"}]
    assert rules(with_expected(qa_draft(), rubric=rubric)) == ["SCH-duplicate-id"]


def test_a_bare_false_premise_is_told_to_quote_it():
    found = check(with_expected(qa_draft(), premise=False))          # YAML reads `premise: false` as a boolean
    assert [p.rule for p in found] == ["SCH-bad-value"] and '"false"' in found[0].message


def test_typed_checks():
    assert rules(with_expected(qa_draft(), checks=[{"id": "c1", "type": "teleport"}])) == ["SCH-check"]
    assert rules(with_expected(qa_draft(), checks=[{"id": "c1", "type": "must_contain"}])) == ["SCH-check"]
    fine = [{"id": "c1", "type": "must_not_contain", "list": "internal_names", "fold": "case"},
            {"id": "c2", "type": "max_prompt_tokens", "value": 24000, "per": "call"}, {"id": "c3", "type": "vn.cites_in_force"}]
    assert check(with_expected(qa_draft(), checks=fine)) == []


def test_reserved_kind():
    assert rules(qa_draft(kind="classification")) == ["SCH-reserved-kind"]


def test_vn_refs_reported_by_their_rule():
    assert rules(with_expected(qa_draft(), evidence={"required": ["31/2099/QH99#d7.f"]})) == ["VN-ref-grammar"]
    assert rules(with_expected(qa_draft(), evidence={"required": ["15/2099/ND-CP#d5"]})) == ["VN-not-canonical"]


def test_vn_as_of_and_pins():
    no_as_of = qa_draft()
    del no_as_of["as_of"]
    assert check(no_as_of) == []                                   # the plan's as_of stands in
    assert rules(no_as_of, plan=None) == ["VN-as-of-missing"]
    assert rules(with_expected(qa_draft(), evidence={"required": ["31/2099/QH99#d7.k1@2099-07-01"]})) == \
        ["VN-pin-after-as-of"]


def test_vn_overlap():
    overlap = {"required": ["31/2099/QH99#d7.k1"], "forbidden": ["31/2099/QH99#d7.k1"]}
    assert rules(with_expected(qa_draft(), evidence=overlap)) == ["VN-required-forbidden-overlap"]
    other_version = {"required": ["31/2099/QH99#d7.k1@2099-01-01"], "forbidden": ["31/2099/QH99#d7.k1@2090-01-01"]}
    assert check(with_expected(qa_draft(), evidence=other_version)) == []


def test_negatives():
    assert rules(qa_draft(negative="made_up")) == ["SCH-bad-value"]
    fake = with_expected(qa_draft(negative="fake_doc"), behavior="abstain", evidence={"forbidden": ["77/2099/QH99"]},
                         reference_answer=None, rubric=[])
    assert check(fake) == []
    generic_plan = validate_plan(plan_data(), pack=GENERIC)[0]
    assert "SCH-bad-value" in rules(fake, plan=generic_plan, pack=GENERIC)


def test_duplicate_yaml_key(tmp_path):
    path = tmp_path / "qa.yaml"
    path.write_text("- case_id: a\n  case_id: b\n", encoding="utf-8")
    _, problems = load_yaml(path, "cases/qa.yaml")
    assert [p.rule for p in problems] == ["SCH-duplicate-key"]


def test_bad_yaml(tmp_path):
    path = tmp_path / "qa.yaml"
    path.write_text("- a: [\n", encoding="utf-8")
    data, problems = load_yaml(path, "cases/qa.yaml")
    assert data is None and [p.rule for p in problems] == ["SCH-yaml"]
