"""The synthetic legal-agent example: what examples/legal-agent/ holds, made in code.

examples/make_examples.py runs `python -m tests.examples <folder>`. The laws are fictional (…/2099). The personal data
planted in two traces and one question is made up, to show the masking at work.
"""

import copy
import hashlib
import json
import sys
from pathlib import Path

import yaml

from tests.legal import DRAFT, GET, ID_PATTERN, PLANTED, SEARCH, SEARCH_RESULT, WEB, legal_trace, no_user_trace
from tests.plans import PLAN

ASKED = ["Chào bạn, tôi muốn hỏi về đất đai.", "Sổ đỏ nhà tôi bị rách.",
         f"Tôi là {PLANTED['name']}, gọi tôi ở {PLANTED['phone']}.", "Cấp đổi sổ đỏ mất bao lâu?",
         "Cần mang giấy tờ gì?"]
ANSWER = "Theo khoản 1 Điều 7 Luật 31/2099/QH99, không quá 15 ngày làm việc."
HEADER = ["Mã", "Câu hỏi", "Trả lời", "Lĩnh vực", "Người trả lời", "Ngày trả lời"]
QUESTIONS = [
    ["1", "Thời hạn cấp đổi sổ đỏ là bao lâu?", ANSWER, "đất đai", "Luật sư Trần Văn Một", "05/03/2099"],
    ["2", "Tách thửa đất cần điều kiện gì?", "Theo Điều 8 Luật 31/2099/QH99.", "đất đai", "Luật sư Lê Thị Hai",
     "2099-03-06"],
    ["3", "thoi han cap doi so do la bao lau", ANSWER, "đất đai", "Luật sư Trần Văn Một", "2099-03-07"],
    ["4", "Vượt đèn đỏ bằng xe máy bị phạt bao nhiêu?", "Theo điểm a khoản 2 Điều 5 Nghị định 15/2099/NĐ-CP.",
     "giao thông", "Luật sư Lê Thị Hai", "2099-03-08"],
    ["5", "Không đội mũ bảo hiểm bị phạt thế nào?", "Theo Điều 6 Nghị định 15/2099/NĐ-CP.", "giao thông",
     "Luật sư Trần Văn Một", "2099-03-09"],
    ["6", f"Tôi bị giữ xe {PLANTED['plate']}, CCCD {PLANTED['cccd']}, làm sao lấy lại?",
     "Theo Điều 9 Nghị định 15/2099/NĐ-CP.", "giao thông", "Luật sư Lê Thị Hai", "2099-03-10"],
    ["7", "Luật 05/2090/QH90 còn hiệu lực không?", "Đã hết hiệu lực từ 01/01/2099.", "đất đai",
     "Luật sư Trần Văn Một", "2099-03-11"],
    ["8", "Đăng ký kết hôn ở đâu?", "Tại Ủy ban nhân dân cấp xã.", "hộ tịch", "Luật sư Lê Thị Hai", "2099-03-12"],
]
STATUS = ("id,version_from,effective_from,effective_to,status,replaced_by\n"
          "31/2099/QH99,2099-01-01,2099-01-01,,in_force,\n"
          "05/2090/QH90,2090-01-01,2090-07-01,2099-01-01,repealed,31/2099/QH99\n"
          "15/2099/NĐ-CP,2099-02-01,2099-02-01,,in_force,\n"
          "22/2099/QH99,2100-01-01,2100-01-01,,not_yet_in_force,\n")
README = """# A made-up legal agent

Synthetic data to try `sai-eval-set` on: nothing here is a real person, law or trace. The laws (…/2099) are fictional,
and the personal data planted in two traces and one question is made up, to show the masking at work.

- `traces/session-a.json`: one five-turn session, an export per turn.
- `traces/more.jsonl`: other turns: typed without accents, a web search, a failed tool, a drafting turn, and a
  background call with no user message.
- `questions.csv`: a question set with lawyers' answers, Vietnamese headers, a duplicate typed without accents, and
  a row that names a person.
- `inputs/status.csv` and `inputs/lists.yaml`: the team's status table of the laws' versions (one repealed, one not
  yet in force), and a named list.
- `plan.yaml` and `cases/qa.yaml`: what an agent would write.

The traces' clock (January 2026) is the test builders'; the questions are judged at the plan's `as_of`, 2099-06-01.

From the repository root, in bash or zsh:

```bash
evalset() { SAI_TODAY=2099-06-01 uv run --frozen --project skills/sai-eval-set/engine sai-evalset "$@"; }
evalset init eval-sets/example --pack vn-legal --label "Legal agent example"
cp examples/legal-agent/plan.yaml eval-sets/example/plan.yaml
evalset inputs eval-sets/example examples/legal-agent/inputs/status.csv --kind status
evalset inputs eval-sets/example examples/legal-agent/inputs/lists.yaml --kind lists
evalset mine eval-sets/example examples/legal-agent/traces/session-a.json examples/legal-agent/traces/more.jsonl
evalset import eval-sets/example examples/legal-agent/questions.csv --map \\
  "question=Câu hỏi,answer=Trả lời,id=Mã,topic=Lĩnh vực,labeller=Người trả lời,answered_on=Ngày trả lời"
cp examples/legal-agent/cases/qa.yaml eval-sets/example/cases/qa.yaml
evalset build eval-sets/example
evalset check eval-sets/example      # fails on coverage alone: no case is eligible before its split and expert labels
evalset card eval-sets/example
```

`SAI_TODAY` fixes the engine's today at the example's date, so the made-up laws of 2099 aren't judged as in the future.
"""


def _session() -> list[dict]:
    answers = ["Bạn cứ hỏi.", "Bạn có thể đề nghị cấp đổi.", "Cảm ơn bạn.", ANSWER, "Đơn và sổ cũ."]
    return [legal_trace(trace_id=f"session-a-{k}", session="session-a", user=ASKED[k - 1], answer=answers[k - 1],
                        history=[(ASKED[i], answers[i]) for i in range(k - 1)],
                        tools=[(SEARCH, {"q": "cấp đổi"}, SEARCH_RESULT)] if k >= 4 else ())
            for k in range(1, 6)]


def _more() -> list[dict]:
    return [
        legal_trace(trace_id="more-1", session="session-b", user="vuot den do bi phat bao nhieu",
                    answer="Theo điểm a khoản 2 Điều 5 Nghị định 15/2099/NĐ-CP, phạt tiền.",
                    tools=[(SEARCH, {"q": "vượt đèn đỏ"}, "15/2099/NĐ-CP#d5.k2.a@2099-02-01: Phạt tiền.")]),
        legal_trace(trace_id="more-2", session="session-c", user="Giá đất năm nay thế nào?", answer="Tôi đã tra web.",
                    tools=[(WEB, {"q": "giá đất"}, "Kết quả tìm kiếm.")]),
        legal_trace(trace_id="more-3", session="session-d", user="Điều 7 Luật 31/2099/QH99 nói gì?",
                    answer="Tôi chưa đọc được điều này.", tools=[(GET, {"id": "31/2099/QH99#d7"}, "Error: timeout")]),
        legal_trace(trace_id="more-4", session="session-e", user="Soạn đơn xin cấp đổi sổ đỏ giúp tôi.",
                    answer="Đây là đơn.",
                    tools=[(DRAFT, {"plate": PLANTED["plate"], "address": PLANTED["address"]}, "Đã soạn.")]),
        no_user_trace("more-5"),
    ]


def _cases(questions_sha: str) -> list[dict]:
    first_row = "q-" + hashlib.sha256(f"{questions_sha}\n2".encode()).hexdigest()[:12]
    opening = "t-" + hashlib.sha256(b"more-2\ngen-final").hexdigest()[:12]
    return [
        {"case_id": "qa-land-0001", "kind": "qa", "origin": "import", "from": first_row, "persona": "citizen",
         "domain": "land", "job": "ask",
         "expected": {"behavior": "answer", "evidence": {"required": ["31/2099/QH99#d7.k1"], "forbidden": ["05/2090/QH90#d7"]},
                      "reference_answer": ANSWER,
                      "rubric": [{"id": "r1", "text": "Nêu đúng 15 ngày làm việc", "weight": "essential", "veto": True}],
                      "checks": [{"id": "c1", "type": "tool_not_called", "name": "web_search", "at": "target"},
                                 {"id": "c2", "type": "must_not_contain", "list": "internal_names", "fold": "case"}]}},
        {"case_id": "qa-land-0002", "kind": "qa", "origin": "log", "from": opening, "persona": "citizen",
         "domain": "land", "job": "ask",
         "expected": {"behavior": "refer", "evidence": {}, "reference_answer": "Giá đất do Ủy ban nhân dân cấp tỉnh "
                                                                               "công bố; hãy xem bảng giá đất."}},
        {"case_id": "qa-fake-0001", "kind": "qa", "origin": "authored", "negative": "fake_doc", "persona": "lawyer",
         "domain": "land", "job": "ask", "question": "Nghị định 77/2099/ND-CP quy định gì về đất?",
         "expected": {"behavior": "abstain", "evidence": {"forbidden": ["77/2099/NĐ-CP"]}}},
        {"case_id": "ret-land-0001", "kind": "retrieval", "origin": "authored", "domain": "land",
         "question": "Thời hạn cấp đổi giấy chứng nhận quyền sử dụng đất?",
         "expected": {"evidence": {"required": ["31/2099/QH99#d7.k1"]}}},
    ]


def main(out: str) -> None:
    root = Path(out)
    (root / "traces").mkdir(parents=True, exist_ok=True)
    (root / "inputs").mkdir(exist_ok=True)
    (root / "cases").mkdir(exist_ok=True)
    (root / "traces" / "session-a.json").write_text(json.dumps(_session(), ensure_ascii=False, indent=1) + "\n",
                                                    encoding="utf-8")
    (root / "traces" / "more.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in _more()),
                                                encoding="utf-8")
    rows = [HEADER] + QUESTIONS
    csv_text = "\n".join(",".join(f'"{cell}"' for cell in row) for row in rows) + "\n"
    (root / "questions.csv").write_text(csv_text, encoding="utf-8")
    sha = hashlib.sha256(csv_text.encode("utf-8")).hexdigest()
    (root / "inputs" / "status.csv").write_text(STATUS, encoding="utf-8")
    (root / "inputs" / "lists.yaml").write_text("internal_names: [legal-research, mcp__law__search]\n", encoding="utf-8")
    plan = copy.deepcopy(PLAN)
    plan["evidence"] = {"tools": [SEARCH], "id_pattern": ID_PATTERN}
    (root / "plan.yaml").write_text(yaml.safe_dump(plan, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (root / "cases" / "qa.yaml").write_text(yaml.safe_dump(_cases(sha), allow_unicode=True, sort_keys=False),
                                            encoding="utf-8")
    (root / "README.md").write_text(README, encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
