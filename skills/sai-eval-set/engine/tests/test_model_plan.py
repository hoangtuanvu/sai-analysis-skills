"""The coverage plan: the skeleton names what is still to fill in, a filled plan reads into a Plan with its defaults,
and every value out of range is reported."""

from datetime import date

import pytest
import yaml
from sai_evalset.model import Plan, required_n, validate_plan
from sai_evalset.packs import get_pack

from tests.plans import plan_data

VN = get_pack("vn-legal")
GENERIC = get_pack("generic")


def rules(problems):
    return sorted({p.rule for p in problems})


@pytest.mark.parametrize("key", ["purpose", "agent", "users", "kinds", "slices", "stats", "targets", "sources", "splits",
                                 "labelling", "evidence", "refresh", "privacy", "owners", "uses"])
@pytest.mark.parametrize("value", [{}, [], "x", 3, None])
def test_any_section_any_shape_is_a_plan_problem_never_a_crash(key, value):
    plan, problems = validate_plan(plan_data(**{key: value}), pack=VN)
    assert plan is not None or any(p.rule.startswith("PLN-") for p in problems)


@pytest.mark.parametrize("key", ["splits", "labelling"])
def test_an_empty_required_section_is_missing(key):
    plan, problems = validate_plan(plan_data(**{key: {}}), pack=VN)
    assert plan is None and "PLN-missing" in rules(problems)


@pytest.mark.parametrize("pack", [VN, GENERIC], ids=["vn-legal", "generic"])
def test_skeleton_reports_its_todos(pack):
    plan, problems = validate_plan(yaml.safe_load(pack.plan_skeleton()), pack=pack)
    assert plan is None and problems and rules(problems) == ["PLN-missing"]


def test_valid_plan_parses():
    plan, problems = validate_plan(plan_data(), pack=VN)
    assert problems == [] and isinstance(plan, Plan)
    assert (plan.max_verbatim_user_chars, plan.double_share, plan.kappa_min, plan.jaccard_min, plan.seed) == \
        (400, 0.2, 0.70, 0.8, 7)
    assert plan.web_tools == ("web_search",) and plan.drafting_tools == ("draft_document",)
    assert [t.id for t in plan.targets] == ["qa-test", "ret-test"] and plan.as_of == date(2099, 6, 1)


def test_defaults_when_optional_parts_are_left_out():
    data = plan_data()
    del data["agent"], data["evidence"]
    plan, problems = validate_plan(data, pack=VN)
    assert problems == []
    assert plan.web_tools == ("web_search",) and plan.drafting_tools == () and plan.evidence_tools == ()


def test_target_below_required_n_warns():
    data = plan_data(targets=[{"id": "qa-test", "kind": "qa", "split": "test", "min": 40, "target": 100}])
    plan, problems = validate_plan(data, pack=VN)
    assert plan is not None and [(p.rule, p.severity) for p in problems] == [("PLN-target-below-n", "warning")]
    assert "62" in problems[0].message


def test_required_n_for_conversation_targets_is_paired():
    data = plan_data(kinds=["qa", "conversation"],
                     targets=[{"id": "conv", "kind": "conversation", "split": "test", "min": 120, "target": 150}])
    plan, problems = validate_plan(data, pack=VN)
    assert problems == [] and required_n(plan, plan.targets[0]) == 116


def test_conversation_and_derived_targets():
    def read(*targets):
        return validate_plan(plan_data(kinds=["qa", "retrieval", "conversation"], targets=list(targets)), pack=VN)

    conv = {"id": "conv", "kind": "conversation", "split": "test", "min": 120, "target": 150}
    qa = {"id": "qa", "kind": "qa", "split": "test", "min": 62, "target": 100}
    ret = {"id": "ret", "kind": "retrieval", "split": "test", "min": 62, "target": 80}
    plan, problems = read({**conv, "k": 4}, {**conv, "id": "conv-5"}, qa)
    assert problems == [] and [t.k for t in plan.targets] == [4, 5, None]
    plan, problems = read({**ret, "derive_from": "qa"}, qa)
    assert problems == [] and plan.targets[0].derive_from == "qa"
    for bad in ({**conv, "k": 1}, {**conv, "k": 51}, {**conv, "k": True}, {**qa, "k": 4},
                {**ret, "derive_from": "x"}, {**qa, "derive_from": "qa"}):
        plan, problems = read(bad, qa)
        assert plan is None and "PLN-bad-value" in rules(problems), bad
    no_qa = validate_plan(plan_data(kinds=["retrieval"], targets=[{**ret, "derive_from": "qa"}]), pack=VN)
    assert no_qa[0] is None and "PLN-bad-value" in rules(no_qa[1])    # nothing to derive from


@pytest.mark.parametrize("change", [
    {"splits": {"dev": 0.5, "test": 0.3, "holdout": 0.1}},
    {"labelling": {"labellers": [{"id": "Nguyen", "role": "expert"}]}},
    {"labelling": {"labellers": [{"id": "L1", "role": "expert"}], "agreement": {"behavior": {"kappa_min": 1.5}}}},
    {"evidence": {"tools": ["mcp__law__search"], "id_pattern": "("}},
    {"kinds": ["qa", "classification"]},
    {"targets": [{"id": "Bad Id", "kind": "qa", "split": "test", "min": 62, "target": 100}]},
    {"as_of": "next year"},
    {"colour": "red"},
], ids=["shares", "labeller-name", "kappa", "pattern", "reserved-kind", "target-id", "as-of", "unknown"])
def test_bad_values(change):
    plan, problems = validate_plan(plan_data(**change), pack=VN)
    assert plan is None and "PLN-bad-value" in rules(problems)


def test_vn_needs_as_of_generic_does_not():
    data = plan_data()
    del data["as_of"]
    assert rules(validate_plan(data, pack=VN)[1]) == ["PLN-missing"]
    assert validate_plan(data, pack=GENERIC)[1] == []


@pytest.mark.parametrize("path", [("labelling", "agreement", "behaviour"), ("labelling", "agreement", "behavior",
                                   "kappa"), ("labelling", "agreement", "evidence", "jacard_min"),
                                  ("refresh", "max_age_day"), ("labelling", "double_shares"), ("splits", "sed"),
                                  ("stats", "confidance"), ("agent", "tool"), ("users", "persona"),
                                  ("slices", "report"), ("evidence", "id_patern"), ("privacy", "max_chars"),
                                  ("uses", "intend")])
def test_a_misspelt_field_in_a_section_is_named(path):
    """A typo inside a section would leave its default in force unnoticed: each one is an unknown field."""
    data = plan_data()
    holder = data
    for key in path[:-1]:
        holder = holder.setdefault(key, {})
    holder[path[-1]] = 0.5
    plan, problems = validate_plan(data, pack=VN)
    assert plan is None and [p.where for p in problems if p.message.startswith("unknown field")] == \
        [f"plan.yaml {'.'.join(path)}"], problems


def test_the_documented_fields_are_known():
    data = plan_data()
    data["splits"]["holdout_custody"] = "the QA lead keeps the holdout's files"
    data["splits"]["cluster_by"] = "primary_article"
    data["labelling"]["agreement"] = {"behavior": {"kappa_min": 0.7}, "evidence": {"jaccard_min": 0.8}}
    data["refresh"] = {"max_age_days": 365, "status_max_age_days": 30}
    data["uses"] = {"intended": ["release gating"], "not_for": ["training"]}
    assert validate_plan(data, pack=VN)[1] == []
