"""Synthetic plans and case drafts for the engine's tests: a filled vn-legal plan, and drafts built on it. The laws are
made up (…/2099), and no value here is anyone's."""

import copy

PLAN = {
    "plan": 1,
    "purpose": "Gate releases of a legal assistant on grounded answers and retrieval.",
    "as_of": "2099-06-01",
    "as_of_mode": "now",
    "agent": {"tools": ["mcp__law__search", "mcp__law__get_provision", "web_search", "draft_document"],
              "skills": ["legal-research"], "web_tools": ["web_search"], "drafting_tools": ["draft_document"]},
    "users": {"personas": ["citizen", "lawyer"], "jobs": ["ask", "draft"], "domains": ["land", "traffic"]},
    "kinds": ["qa", "retrieval"],
    "slices": {"reported": ["unaccented"], "tracked": ["colloquial"]},
    "targets": [{"id": "qa-test", "kind": "qa", "split": "test", "min": 62, "target": 100},
                {"id": "ret-test", "kind": "retrieval", "split": "test", "min": 62, "target": 80}],
    "sources": [{"id": "S1", "use": "questions"}],
    "splits": {"dev": 0.5, "test": 0.35, "holdout": 0.15},
    "labelling": {"labellers": [{"id": "L1", "role": "expert"}, {"id": "L2", "role": "expert"},
                                {"id": "L3", "role": "adjudicator"}], "roster": "kept by the legal team lead"},
    "evidence": {"tools": ["mcp__law__search"]},
    "owners": {"plan": "eval lead", "labels": "legal team lead"},
    "uses": {"intended": ["release gating"], "not_for": ["training"]},
}

QA = {
    "case_id": "qa-land-0001", "kind": "qa", "origin": "authored",
    "question": "Cấp đổi giấy chứng nhận quyền sử dụng đất mất bao lâu?",
    "persona": "citizen", "domain": "land", "job": "ask", "as_of": "2099-06-01",
    "expected": {
        "behavior": "answer",
        "evidence": {"required": ["31/2099/QH99#d7.k1"], "acceptable": [], "forbidden": ["05/2090/QH90#d7"]},
        "reference_answer": "Không quá 15 ngày làm việc.",
        "rubric": [{"id": "r1", "text": "Nêu đúng 15 ngày làm việc", "weight": "essential", "veto": True}],
        "checks": [{"id": "c1", "type": "tool_not_called", "name": "web_search", "at": "target"}],
    },
}


def plan_data(**changes) -> dict:
    data = copy.deepcopy(PLAN)
    data.update(changes)
    return data


def qa_draft(**changes) -> dict:
    data = copy.deepcopy(QA)
    data.update(changes)
    return data


def with_expected(draft: dict, **changes) -> dict:
    data = copy.deepcopy(draft)
    data["expected"] = {**data["expected"], **changes}
    return data
