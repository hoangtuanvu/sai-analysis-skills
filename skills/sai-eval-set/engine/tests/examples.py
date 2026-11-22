"""The synthetic legal-agent example: what examples/legal-agent/ holds, made in code.

examples/make_examples.py runs `python -m tests.examples <folder>`. The laws are fictional (…/2099). The personal data
planted in two traces and one question is made up, to show the masking at work, and so are the lawyers' names.

cases/conversations.yaml holds what `sample --cell conv-k5 --n 2` draws for the example, and one conversation whose
lead-ins are written by hand: the mined turns give two histories that keep the conversations apart, not three, and
sample's refusal says to draw two and write the third. main() runs the walkthrough's first steps in a scratch set to
get them, so the lead-ins drawn are the ones the engine picks from the mined turns.
"""

import copy
import csv
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import openpyxl
import yaml
from sai_evalset.imports import answered_on
from sai_evalset.packs import get_pack

from tests.legal import (ATTACHED_BLOCK, CONTEXT_BLOCK, DRAFT, FILE_TOOLS, GET, ID_PATTERN, PLANTED, SEARCH,
                         SEARCH_RESULT, WEB, file_agent_trace, legal_trace, no_user_trace)
from tests.plans import PLAN
from tests.traces import cli

VN = get_pack("vn-legal")
FILL = Path(__file__).parent / "fill_sheets.py"
ENV = {**os.environ, "SAI_TODAY": "2099-06-01"}
ASKED = ["Chào bạn, tôi muốn hỏi về đất đai.", "Sổ đỏ nhà tôi bị rách.",
         f"Tôi là {PLANTED['name']}, gọi tôi ở {PLANTED['phone']}.", "Cấp đổi sổ đỏ mất bao lâu?",
         "Cần mang giấy tờ gì?"]
ANSWER = "Theo khoản 1 Điều 7 Luật 31/2099/QH99, không quá 15 ngày làm việc."
HEADER = ["Mã", "Câu hỏi", "Trả lời", "Lĩnh vực", "Người trả lời", "Ngày trả lời"]
ONE, TWO = "Luật sư Trần Văn Một", "Luật sư Lê Thị Hai"
QUESTIONS = [
    ["1", "Thời hạn cấp đổi sổ đỏ là bao lâu?", ANSWER, "đất đai", ONE, "05/03/2099"],
    ["2", "Tách thửa đất cần điều kiện gì?", "Theo Điều 8 Luật 31/2099/QH99.", "đất đai", TWO, "2099-03-06"],
    ["3", "thoi han cap doi so do la bao lau", ANSWER, "đất đai", ONE, "2099-03-07"],
    ["4", "Vượt đèn đỏ bằng xe máy bị phạt bao nhiêu?", "Theo điểm a khoản 2 Điều 5 Nghị định 15/2099/NĐ-CP.",
     "giao thông", TWO, "2099-03-08"],
    ["5", "Không đội mũ bảo hiểm bị phạt thế nào?", "Theo Điều 6 Nghị định 15/2099/NĐ-CP.", "giao thông", ONE,
     "2099-03-09"],
    ["6", f"Tôi bị giữ xe {PLANTED['plate']}, CCCD {PLANTED['cccd']}, làm sao lấy lại?",
     "Theo Điều 9 Nghị định 15/2099/NĐ-CP.", "giao thông", TWO, "2099-03-10"],
    ["7", "Luật 05/2090/QH90 còn hiệu lực không?", "Đã hết hiệu lực từ 01/01/2099.", "đất đai", ONE, "2099-03-11"],
    ["8", "Đăng ký kết hôn ở đâu?", "Tại Ủy ban nhân dân cấp xã.", "hộ tịch", TWO, "2099-03-12"],
    ["9", "Chuyển mục đích sử dụng đất nông nghiệp sang đất ở cần điều kiện gì?",
     "Theo khoản 1 Điều 10 Luật 31/2099/QH99, phải phù hợp quy hoạch và được cơ quan có thẩm quyền cho phép.",
     "đất đai", ONE, "2099-03-13"],
    ["10", "Nhà nước thu hồi đất trong trường hợp nào?",
     "Theo Điều 11 Luật 31/2099/QH99, vì quốc phòng, an ninh hoặc phát triển kinh tế - xã hội.", "đất đai", TWO,
     "2099-03-14"],
    ["11", "Bồi thường khi bị thu hồi đất được tính thế nào?",
     "Theo khoản 2 Điều 12 Luật 31/2099/QH99, theo giá đất cụ thể tại thời điểm thu hồi.", "đất đai", ONE,
     "2099-03-15"],
    ["12", "Diện tích tối thiểu để tách thửa đất ở là bao nhiêu?",
     "Theo khoản 2 Điều 9 Luật 31/2099/QH99, do Ủy ban nhân dân cấp tỉnh quy định.", "đất đai", TWO, "2099-03-16"],
    ["13", "Lái xe máy có nồng độ cồn bị phạt bao nhiêu?",
     "Theo khoản 3 Điều 7 Nghị định 15/2099/NĐ-CP, phạt tiền và tước giấy phép lái xe.", "giao thông", ONE,
     "2099-03-17"],
    ["14", "Chạy xe quá tốc độ quy định bị phạt thế nào?",
     "Theo điểm b khoản 1 Điều 10 Nghị định 15/2099/NĐ-CP, phạt tiền theo mức vượt.", "giao thông", TWO,
     "2099-03-18"],
    ["15", "Không mang giấy phép lái xe bị phạt bao nhiêu?", "Theo Điều 11 Nghị định 15/2099/NĐ-CP, phạt cảnh cáo "
     "hoặc phạt tiền.", "giao thông", ONE, "2099-03-19"],
    ["16", "TÁCH THỬA ĐẤT CẦN ĐIỀU KIỆN GÌ", "Theo Điều 8 Luật 31/2099/QH99.", "đất đai", TWO, "2099-03-20"],
    ["17", "Vượt đèn đỏ bằng xe máy bị phạt bao nhiêu", "Theo điểm a khoản 2 Điều 5 Nghị định 15/2099/NĐ-CP.",
     "giao thông", ONE, "2099-03-21"],
    ["18", "Chuyển mục đích sử dụng đất nông nghiệp sang đất ở cần điều kiện gì vậy?",
     "Theo khoản 1 Điều 10 Luật 31/2099/QH99.", "đất đai", TWO, "2099-03-22"],
    ["19", "Nhà nước thu hồi đất trong trường hợp nào ạ?", "Theo Điều 11 Luật 31/2099/QH99.", "đất đai", ONE,
     "2099-03-23"],
    ["20", "Nghị định 77/2099/NĐ-CP quy định gì về đất đai?", "Không có Nghị định 77/2099/NĐ-CP.", "đất đai", TWO,
     "2099-03-24"],
    ["21", "Luat 31/2099/QH99 quy dinh thoi han cap doi so do the nao?", ANSWER, "đất đai", ONE, "2099-03-25"],
    ["22", "So sánh Luật 31/2099/QH99 và Nghị định 77/2099/NĐ-CP về cấp đổi sổ đỏ.",
     "Điều 7 Luật 31/2099/QH99 quy định việc cấp đổi; không có Nghị định 77/2099/NĐ-CP.", "đất đai", TWO,
     "2099-03-26"],
    ["23", "Theo Luật 05/2090/QH90, thời hạn cấp đổi sổ đỏ là bao lâu?",
     "Luật 05/2090/QH90 đã hết hiệu lực; nay theo khoản 1 Điều 7 Luật 31/2099/QH99, không quá 15 ngày làm việc.",
     "đất đai", ONE, "2099-03-27"],
    ["24", "Luật 22/2099/QH99 quy định gì về chuyển mục đích đất trồng lúa?",
     "Luật 22/2099/QH99 chưa có hiệu lực; nay theo Điều 10 Luật 31/2099/QH99.", "đất đai", TWO, "2099-03-28"],
    ["25", "Mẫu số 01/ĐK dùng để làm gì?",
     "Là đơn đăng ký biến động đất đai, theo Điều 13 Luật 31/2099/QH99.", "đất đai", ONE, "2099-03-29"],
    ["26", "Thời hạn sử dụng đất nông nghiệp là bao lâu?",
     "Theo khoản 1 Điều 14 Luật 31/2099/QH99, 50 năm.", "đất đai", TWO, "2099-03-30"],
    ["27", "Đất ở có thời hạn sử dụng không?", "Theo Điều 15 Luật 31/2099/QH99, được sử dụng ổn định lâu dài.",
     "đất đai", ONE, "2099-03-31"],
    ["28", "Người nước ngoài có được mua nhà ở không?",
     "Theo Điều 16 Luật 31/2099/QH99, được sở hữu nhà ở có điều kiện.", "đất đai", TWO, "2099-04-01"],
    ["29", "Xe máy không có gương chiếu hậu bị phạt bao nhiêu?",
     "Theo điểm c khoản 1 Điều 6 Nghị định 15/2099/NĐ-CP.", "giao thông", ONE, "2099-04-02"],
    ["30", "Dừng xe sai quy định bị phạt thế nào?", "Theo Điều 8 Nghị định 15/2099/NĐ-CP.", "giao thông", TWO,
     "2099-04-03"],
    ["31", "Ô tô chở quá số người quy định bị phạt ra sao?", "Theo Điều 12 Nghị định 15/2099/NĐ-CP.", "giao thông",
     ONE, "2099-04-04"],
    ["32", "Đăng ký khai sinh cần giấy tờ gì?", "Cần giấy chứng sinh và giấy tờ tùy thân của cha mẹ.", "hộ tịch", TWO,
     "2099-04-05"],
    ["33", "Có được thay đổi họ tên cho con không?", "Được, khi có lý do chính đáng.", "hộ tịch", ONE, "2099-04-06"],
    ["34", "Trích lục khai tử xin ở đâu?", "Tại Ủy ban nhân dân cấp xã nơi đã đăng ký khai tử.", "hộ tịch", TWO,
     "2099-04-07"],
    ["35", "Tranh chấp đất đai giải quyết ở đâu?",
     "Theo Điều 17 Luật 31/2099/QH99, hòa giải ở cấp xã trước khi khởi kiện.", "đất đai", ONE, "2099-04-08"],
    ["36", "Có được thế chấp quyền sử dụng đất không?", "Theo khoản 1 Điều 18 Luật 31/2099/QH99, được.", "đất đai",
     TWO, "2099-04-09"],
    ["37", "Vượt đèn vàng có bị phạt như đèn đỏ không?",
     "Theo điểm a khoản 2 Điều 5 Nghị định 15/2099/NĐ-CP, như vượt đèn đỏ.", "giao thông", ONE, "2099-04-10"],
    ["38", "Mất sổ đỏ thì xin cấp lại thế nào?",
     "Theo khoản 2 Điều 7 Luật 31/2099/QH99, nộp đơn kèm giấy xác nhận mất.", "đất đai", TWO, "2099-04-11"],
    ["39", "Cho thuê đất nông nghiệp có cần hợp đồng không?",
     "Theo Điều 19 Luật 31/2099/QH99, phải có hợp đồng bằng văn bản.", "đất đai", ONE, "2099-04-12"],
    ["40", "Thời hạn nộp phạt vi phạm giao thông là bao lâu?",
     "Theo Điều 20 Nghị định 15/2099/NĐ-CP, 10 ngày kể từ ngày nhận quyết định.", "giao thông", TWO, "2099-04-13"],
]
STATUS = ("id,version_from,effective_from,effective_to,status,replaced_by\n"
          "31/2099/QH99,2099-01-01,2099-01-01,2099-04-01,amended,\n"
          "31/2099/QH99,2099-04-01,2099-04-01,,in_force,\n"
          "05/2090/QH90,2090-01-01,2090-07-01,2099-01-01,repealed,31/2099/QH99\n"
          "15/2099/NĐ-CP,2099-02-01,2099-02-01,,in_force,\n"
          "22/2099/QH99,2100-01-01,2100-01-01,,not_yet_in_force,\n")
DOCUMENTS = {"31/2099/QH99": "luat-31-2099-qh99", "15/2099/NĐ-CP": "nghi-dinh-15-2099-nd-cp",
             "05/2090/QH90": "luat-05-2090-qh90", "22/2099/QH99": "luat-22-2099-qh99"}
KET_LUAN = {"ref": "src:user-docs:ket-luan-01", "role": "selected", "name": "Kết luận số 01 năm 2099.pdf"}
USER_FILES = [("src:user-docs:ket-luan-01", "user-ket-luan-01", KET_LUAN["name"]),
              ("src:user-docs:bao-cao-2099", "user-bao-cao-2099", "bao-cao-2099.docx")]
LAW = "/kho-luat/31-2099-qh99"
MAP = "question=Câu hỏi,answer=Trả lời,id=Mã,topic=Lĩnh vực,answered_by=Người trả lời,answered_on=Ngày trả lời"
README = """# A made-up legal agent

Synthetic data to try `sai-eval-set` on: nothing here is a real person, law or trace. The laws (…/2099) are fictional,
and the personal data planted in two traces and one question is made up, to show the masking at work; so are the
lawyers' names in the question set.

- `traces/session-a.json`: one five-turn session, an export per turn.
- `traces/more.jsonl`: other turns: typed without accents, a web search, a failed tool, a drafting turn, and a
  background call with no user message.
- `traces/one-per-file/`: six turns of a harness that reads its sources as files, one trace a file, in five sessions;
  one turn rests on a document the user selected in a project, one on a file the user attached.
- `questions.csv` and `questions.xlsx`: one question set with lawyers' answers, in two formats (the workbook's ids are
  numbers and its dates date cells), with duplicates, near-duplicates and a row that names a person.
- `inputs/`: the team's status table of the laws' versions (one amended, one repealed, one not yet in force), the
  corpus map that names each law, article and user file in the team's corpus, and a named list.
- `plan.yaml` and `cases/`: what an agent would write; `cases/conversations.yaml` holds two conversations
  `sample --cell conv-k5 --n 2` drew and a third whose lead-ins are written by hand, as sample's refusal asks when
  the mined turns can't give every conversation a history of its own.
- `fill_sheets.py`: plays the experts: L1 and L2 label (and disagree twice), L3 adjudicates.

`walkthrough.md` runs the whole flow, from `init` to `export`, every command written out in full. The traces' clock
(January 2026) is the test builders'; the questions are judged at the plan's `as_of`, 2099-06-01.
"""


def _command(*args: str) -> str:
    return "SAI_TODAY=2099-06-01 uv run --frozen --project skills/sai-eval-set/engine sai-evalset " + " ".join(args)


EX = "examples/legal-agent"
SET = "eval-sets/example"
WALKTHROUGH = f"""# Walkthrough: the legal-agent example, from init to export

Run these from the repository root, in bash or zsh. `SAI_TODAY` fixes the engine's today at the example's date, so the
made-up laws of 2099 aren't judged as in the future. eval-sets/ is git-ignored: the set stays out of git.

## 1. The set and its sources

```bash
{_command("init", SET, "--pack vn-legal", '--label "Legal agent example"')}
cp {EX}/plan.yaml {SET}/plan.yaml
{_command("inputs", SET, f"{EX}/inputs/status.csv", "--kind status")}
{_command("inputs", SET, f"{EX}/inputs/corpus_map.csv", "--kind corpus_map")}
{_command("inputs", SET, f"{EX}/inputs/lists.yaml", "--kind lists")}
{_command("mine", SET, f"{EX}/traces/session-a.json", f"{EX}/traces/more.jsonl", f"{EX}/traces/one-per-file/*.json")}
{_command("import", SET, f"{EX}/questions.csv", "--map", f'"{MAP}"')}
```

mine.md and import.md say what was kept and masked. `list` and `show` read the candidates, masked.

## 2. The cases, built and split

```bash
cp {EX}/cases/*.yaml {SET}/cases/
{_command("build", SET)}
{_command("split", SET)}
```

split assigns whole clusters of cases to dev, test and holdout, seeded, before any expert labels them.

## 3. The experts label and confirm

```bash
{_command("sheet", SET, "--task label --labellers L1,L2")}
{_command("sheet", SET, "--task confirm --labellers L1,L2")}
uv run --frozen --project skills/sai-eval-set/engine python {EX}/fill_sheets.py {SET} eval-sets/example-returned
{_command("merge", SET, "eval-sets/example-returned/*.xlsx")}
```

In a real run you send the sheets to the experts, and they fill them in. Here fill_sheets.py plays them: L1 and L2
accept the drafts, but disagree twice on the cases both label blind.

## 4. The adjudicator decides

```bash
{_command("sheet", SET, "--task adjudicate --labellers L3")}
uv run --frozen --project skills/sai-eval-set/engine python {EX}/fill_sheets.py {SET} eval-sets/example-adjudicated
{_command("merge", SET, "eval-sets/example-adjudicated/*.xlsx")}
```

## 5. The gate, the card and the exports

```bash
{_command("check", SET)}
{_command("card", SET)}
{_command("export", SET, "--format chat")}
{_command("export", SET, "--format beir --level article")}
```

check reports 0 errors, and its warnings are worth reading: the example is small, so its targets sit below what their
statistics need. card.md says what the set holds; release/v1/ holds the exports, with a manifest of their sha256.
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


def _one_per_file() -> list[dict]:
    """Six turns of a harness that reads its sources as files, in five sessions: turn 3 rests on a document the user
    selected in a project, turn 4 on a file the user attached."""
    split_rule = "31/2099/QH99#d8@2099-04-01: Điều kiện tách thửa đất ở."
    return [
        file_agent_trace(trace_id="file-1", session="session-f", user="Thủ tục tách thửa đất ở cần những gì?",
                         answer="Theo Điều 8 Luật 31/2099/QH99, cần đơn đề nghị tách thửa và giấy chứng nhận.",
                         reads=[(f"{LAW}/dieu-8.md", split_rule)],
                         tools=[("write_todos", {"todos": ["đọc Điều 8", "trả lời"]}, "Đã ghi việc cần làm.")]),
        file_agent_trace(trace_id="file-2", session="session-f", user="Diện tích tối thiểu là bao nhiêu?",
                         answer="Theo khoản 2 Điều 9 Luật 31/2099/QH99, do Ủy ban nhân dân cấp tỉnh quy định.",
                         history=[("Thủ tục tách thửa đất ở cần những gì?",
                                   "Theo Điều 8 Luật 31/2099/QH99, cần đơn đề nghị tách thửa và giấy chứng nhận.")],
                         reads=[(f"{LAW}/dieu-9.md", "31/2099/QH99#d9.k2@2099-04-01: Diện tích tối thiểu.")]),
        file_agent_trace(trace_id="file-3", session="session-g", stamp=False,
                         user=CONTEXT_BLOCK + "[Fri 2099-06-05 09:30 GMT+7] Kết luận này áp dụng Điều 8 Luật "
                                              "31/2099/QH99 về tách thửa có đúng không?",
                         answer="Đúng: Điều 8 Luật 31/2099/QH99 quy định điều kiện tách thửa đất ở.",
                         reads=[("/projects/0123/ket-luan.md", "Kết luận về việc tách thửa đất ở."),
                                (f"{LAW}/dieu-8.md", split_rule)]),
        file_agent_trace(trace_id="file-4", session="session-h", stamp=False,
                         user=ATTACHED_BLOCK + "[Fri 2099-06-05 10:15 GMT+7] Báo cáo này có vấn đề pháp lý gì không?",
                         answer="Báo cáo cần nêu căn cứ bồi thường theo Điều 12 Luật 31/2099/QH99.",
                         reads=[("/projects/chat/sessions/0123/bao-cao.md", "Báo cáo về bồi thường đất.")],
                         tools=[("execute", {"command": "wc -w bao-cao.md"}, "812 bao-cao.md")]),
        file_agent_trace(trace_id="file-5", session="session-i", user="Soạn giúp tôi đơn đề nghị cấp đổi sổ đỏ.",
                         answer="Tôi đã soạn đơn, bạn mở đường dẫn để xem.",
                         tools=[("write_file", {"file_path": "/out/don.md", "content": "Đơn đề nghị cấp đổi."}, "Đã ghi."),
                                ("edit_file", {"file_path": "/out/don.md", "old": "Đơn", "new": "ĐƠN"}, "Đã sửa."),
                                ("show_artifact", {"file_path": "/out/don.md"}, "Đã hiển thị."),
                                ("generate_shared_link", {"file_path": "/out/don.md"}, "Đã tạo đường dẫn chia sẻ.")]),
        file_agent_trace(trace_id="file-6", session="session-j", user="Lái xe máy có nồng độ cồn bị phạt thế nào?",
                         answer="Theo khoản 3 Điều 7 Nghị định 15/2099/NĐ-CP, phạt tiền và tước giấy phép lái xe.",
                         reads=[("/kho-luat/15-2099-nd-cp/dieu-7.md",
                                 "15/2099/NĐ-CP#d7.k3@2099-02-01: Phạt nồng độ cồn.")]),
    ]


def _csv(rows: list[list[str]]) -> str:
    out = io.StringIO()
    csv.writer(out, quoting=csv.QUOTE_ALL, lineterminator="\n").writerows([HEADER, *rows])
    return out.getvalue()


def _xlsx(rows: list[list[str]]) -> bytes:
    """The same rows as a workbook a spreadsheet saves: ids as numbers, dates as date cells."""
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Câu hỏi"
    sheet.append(HEADER)
    for row in rows:
        sheet.append([float(row[0]), *row[1:5], datetime.fromisoformat(answered_on(row[5]))])
    out = io.BytesIO()
    book.properties.created = book.properties.modified = datetime(2099, 4, 14)
    book.save(out)
    return out.getvalue()


def _corpus_map(rows: list[list[str]], extra: list[str]) -> str:
    """A row for each law, for each article an answer cites (or a case forbids), and for each user file."""
    articles = {VN.cluster_key(ref) for row in rows for ref in VN.refs_in_text(row[2])} | set(extra)
    lines = [(doc, f"doc-{slug}", f"{slug}.md") for doc, slug in DOCUMENTS.items()]
    for key in sorted(key for key in articles if "#" in key and key.split("#")[0] in DOCUMENTS):
        doc, path = key.split("#")
        lines.append((key, f"art-{DOCUMENTS[doc]}-{path}", f"{DOCUMENTS[doc]}-{path}.md"))
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows([("ref", "corpus_id", "name"), *lines, *USER_FILES])
    return out.getvalue()


def _row(sha: str, n: int) -> str:
    """The candidate import makes of question id n (the file's row n + 1)."""
    return "q-" + hashlib.sha256(f"{sha}\n{n + 1}".encode()).hexdigest()[:12]


def _turn(trace_id: str) -> str:
    """The candidate mine makes of a trace's last model call."""
    return "t-" + hashlib.sha256(f"{trace_id}\ngen-final".encode()).hexdigest()[:12]


def _answer(n: int, required: list[str], **expected) -> dict:
    return {"behavior": "answer", "evidence": {"required": required}, "reference_answer": QUESTIONS[n - 1][2],
            **expected}


def _imported(case_id: str, sha: str, n: int, domain: str, expected: dict, **more) -> dict:
    return {"case_id": case_id, "kind": "qa", "origin": "import", "from": _row(sha, n), "persona": "citizen",
            "domain": domain, "job": "ask", **more, "expected": expected}


def _cases(sha: str) -> list[dict]:
    return [
        {"case_id": "qa-land-0001", "kind": "qa", "origin": "import", "from": _row(sha, 1), "persona": "citizen",
         "domain": "land", "job": "ask",
         "expected": {"behavior": "answer", "evidence": {"required": ["31/2099/QH99#d7.k1"], "forbidden": ["05/2090/QH90#d7"]},
                      "reference_answer": ANSWER,
                      "rubric": [{"id": "r1", "text": "Nêu đúng 15 ngày làm việc", "weight": "essential", "veto": True}],
                      "checks": [{"id": "c1", "type": "tool_not_called", "name": "web_search", "at": "target"},
                                 {"id": "c2", "type": "must_not_contain", "list": "internal_names", "fold": "case"}]}},
        {"case_id": "qa-land-0002", "kind": "qa", "origin": "log", "from": _turn("more-2"), "persona": "citizen",
         "domain": "land", "job": "ask",
         "expected": {"behavior": "refer", "evidence": {}, "reference_answer": "Giá đất do Ủy ban nhân dân cấp tỉnh "
                                                                               "công bố; hãy xem bảng giá đất."}},
        _imported("qa-land-0003", sha, 9, "land", _answer(9, ["31/2099/QH99#d10.k1"])),
        _imported("qa-land-0004", sha, 10, "land", _answer(10, ["31/2099/QH99#d11"])),
        _imported("qa-land-0005", sha, 11, "land", _answer(11, ["31/2099/QH99#d12.k2"])),
        _imported("qa-land-0006", sha, 12, "land", _answer(12, ["31/2099/QH99#d9.k2"])),
        _imported("qa-land-0007", sha, 26, "land", _answer(26, ["31/2099/QH99#d14.k1"])),
        _imported("qa-land-0008", sha, 35, "land", _answer(35, ["31/2099/QH99#d17"])),
        _imported("qa-traffic-0001", sha, 4, "traffic", _answer(4, ["15/2099/NĐ-CP#d5.k2.a"])),
        _imported("qa-traffic-0002", sha, 13, "traffic", _answer(13, ["15/2099/NĐ-CP#d7.k3"])),
        _imported("qa-traffic-0003", sha, 14, "traffic", _answer(14, ["15/2099/NĐ-CP#d10.k1.b"])),
        _imported("qa-traffic-0004", sha, 15, "traffic", _answer(15, ["15/2099/NĐ-CP#d11"])),
        _imported("qa-civil-0001", sha, 32, "civil",
                  {"behavior": "refer", "evidence": {}, "reference_answer": "Hãy hỏi Ủy ban nhân dân cấp xã nơi cư "
                                                                            "trú: cần giấy chứng sinh và giấy tờ tùy "
                                                                            "thân của cha mẹ."}),
        {"case_id": "qa-fake-0001", "kind": "qa", "origin": "authored", "negative": "fake_doc", "persona": "lawyer",
         "domain": "land", "job": "ask", "question": "Nghị định 77/2099/ND-CP quy định gì về đất?",
         "expected": {"behavior": "abstain", "premise": "false", "evidence": {"forbidden": ["77/2099/NĐ-CP"]},
                      "reference_answer": "Không có Nghị định 77/2099/NĐ-CP: hãy kiểm tra lại số hiệu văn bản."}},
        _imported("qa-ascii-0001", sha, 21, "land", _answer(21, ["31/2099/QH99#d7.k1"], premise="ok"),
                  negative="held_ascii"),
        _imported("qa-unheld-0001", sha, 22, "land",
                  {"behavior": "partial", "premise": "false",
                   "evidence": {"required": ["31/2099/QH99#d7"], "forbidden": ["77/2099/NĐ-CP"]},
                   "reference_answer": QUESTIONS[21][2]}, negative="held_unheld"),
        _imported("qa-repealed-0001", sha, 23, "land",
                  _answer(23, ["31/2099/QH99#d7.k1"], premise="outdated") | {"evidence": {
                      "required": ["31/2099/QH99#d7.k1"], "forbidden": ["05/2090/QH90"]}}, negative="repealed_doc"),
        _imported("qa-future-0001", sha, 24, "land",
                  {"behavior": "partial", "premise": "false",
                   "evidence": {"required": ["31/2099/QH99#d10"], "forbidden": ["22/2099/QH99"]},
                   "reference_answer": QUESTIONS[23][2]}, negative="not_yet_in_force", as_of_mode="fixed"),
        _imported("qa-form-0001", sha, 25, "land", _answer(25, ["31/2099/QH99#d13"], premise="ok"),
                  negative="form_number"),
        {"case_id": "qa-docs-0001", "kind": "qa", "origin": "log", "from": _turn("file-3"), "persona": "lawyer",
         "domain": "land", "job": "ask", "documents": [KET_LUAN],
         "expected": {"behavior": "answer", "evidence": {"required": ["31/2099/QH99#d8"]},
                      "reference_answer": "Đúng: Điều 8 Luật 31/2099/QH99 quy định điều kiện tách thửa đất ở."}},
        {"case_id": "ret-land-0001", "kind": "retrieval", "origin": "authored", "domain": "land",
         "question": "Thời hạn cấp đổi giấy chứng nhận quyền sử dụng đất?",
         "expected": {"evidence": {"required": ["31/2099/QH99#d7.k1"]}}},
    ]


VARIANTS = [{"case_id": "qa-land-0001-colloquial", "kind": "qa", "origin": "variant", "variant_of": "qa-land-0001",
             "question": "Đổi sổ đỏ mất mấy ngày vậy bạn?", "slices": ["colloquial"]}]


def _plan() -> dict:
    plan = copy.deepcopy(PLAN)
    plan["agent"]["tools"] = [SEARCH, GET, WEB, DRAFT, *FILE_TOOLS]
    plan["users"]["domains"] = ["land", "traffic", "civil"]
    plan["kinds"] = ["qa", "retrieval", "conversation"]
    plan["targets"] = [{"id": "qa-test", "kind": "qa", "split": "test", "min": 4, "target": 6},
                       {"id": "conv-k5", "kind": "conversation", "split": "test", "min": 2, "target": 3, "k": 5},
                       {"id": "ret-test", "kind": "retrieval", "split": "test", "min": 3, "target": 5,
                        "derive_from": "qa"}]
    plan["sources"] = [{"use": "the agent's traces: questions, and histories to replay before them"},
                       {"use": "the lawyers' question set: questions with reference answers"}]
    plan["splits"] = {"dev": 0.3, "test": 0.5, "holdout": 0.2}     # the seed puts the conversations' cluster in test
    plan["labelling"] = {**plan["labelling"], "double_share": 0.2}
    plan["evidence"] = {"tools": [SEARCH, "read_file"], "id_pattern": ID_PATTERN}
    return plan


def _dump(value) -> str:
    return yaml.safe_dump(value, allow_unicode=True, sort_keys=False, width=1000)


LEAD_INS = [("Chào bạn.", "Chào bạn, tôi có thể giúp gì?"), ("Tôi có một câu hỏi pháp luật.", "Bạn cứ hỏi."),
            ("Tôi hỏi hơi dài, bạn chờ nhé.", "Vâng."), ("Tôi hỏi luôn đây.", "Mời bạn hỏi.")]


def _sampled(root: Path) -> str:
    """What `sample --cell conv-k5 --n 2` draws for this example, in a scratch set made as the walkthrough makes it,
    then a third conversation with its lead-ins written by hand."""
    with tempfile.TemporaryDirectory() as scratch:
        ws = Path(scratch) / "set"
        steps = [("init", ws, "--pack", "vn-legal", "--label", "Legal agent example"),
                 ("inputs", ws, root / "inputs" / "status.csv", "--kind", "status"),
                 ("inputs", ws, root / "inputs" / "corpus_map.csv", "--kind", "corpus_map"),
                 ("inputs", ws, root / "inputs" / "lists.yaml", "--kind", "lists"),
                 ("mine", ws, root / "traces" / "session-a.json", root / "traces" / "more.jsonl",
                  *sorted((root / "traces" / "one-per-file").glob("*.json"))),
                 ("import", ws, root / "questions.csv", "--map", MAP)]
        for n, step in enumerate(steps):
            if n == 1:
                shutil.copy(root / "plan.yaml", ws / "plan.yaml")
            run = cli(*step, env=ENV)
            if run.returncode != 0:
                raise SystemExit(f"making the example: {step[0]} failed: {run.stderr}")
        for name in ("qa.yaml", "variants.yaml"):
            shutil.copy(root / "cases" / name, ws / "cases" / name)
        run = cli("sample", ws, "--cell", "conv-k5", "--n", "2", env=ENV)
        if run.returncode != 0:
            raise SystemExit(f"making the example: sample failed: {run.stderr}")
        drawn = (ws / "cases" / "sampled-conv-k5.yaml").read_text(encoding="utf-8")
    taken = {talk["inherits"] for talk in yaml.safe_load(drawn)}
    parent = next(case for case in yaml.safe_load((root / "cases" / "qa.yaml").read_text(encoding="utf-8"))
                  if case["case_id"] not in taken and not case.get("negative") and not case.get("documents"))
    written = {"case_id": "conv-k5-0003", "kind": "conversation", "origin": "composed", "inherits": parent["case_id"],
               "persona": parent["persona"], "domain": parent["domain"], "job": parent["job"],
               "input": {"mode": "replay", "turns": [{"n": n, "user": {"text": asked}, "assistant": {"text": answered}}
                                                     for n, (asked, answered) in enumerate(LEAD_INS, 1)] + [{"n": 5}]}}
    return (drawn + "# Written by hand: the mined turns give no third history that keeps the conversations apart.\n"
            + _dump([written]))


def main(out: str) -> None:
    root = Path(out)
    for folder in ("traces/one-per-file", "inputs", "cases"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    (root / "traces" / "session-a.json").write_text(json.dumps(_session(), ensure_ascii=False, indent=1) + "\n",
                                                    encoding="utf-8")
    (root / "traces" / "more.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in _more()),
                                                encoding="utf-8")
    for n, trace in enumerate(_one_per_file(), 1):
        (root / "traces" / "one-per-file" / f"turn-{n}.json").write_text(
            json.dumps(trace, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    text = _csv(QUESTIONS)
    (root / "questions.csv").write_text(text, encoding="utf-8")
    (root / "questions.xlsx").write_bytes(_xlsx(QUESTIONS))
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    cases = _cases(sha)
    forbidden = [ref for case in cases for ref in (case["expected"].get("evidence") or {}).get("forbidden") or []]
    (root / "inputs" / "status.csv").write_text(STATUS, encoding="utf-8")
    (root / "inputs" / "corpus_map.csv").write_text(_corpus_map(QUESTIONS, forbidden), encoding="utf-8")
    (root / "inputs" / "lists.yaml").write_text("internal_names: [legal-research, mcp__law__search]\n", encoding="utf-8")
    (root / "plan.yaml").write_text(_dump(_plan()), encoding="utf-8")
    (root / "cases" / "qa.yaml").write_text(_dump(cases), encoding="utf-8")
    (root / "cases" / "variants.yaml").write_text(_dump(VARIANTS), encoding="utf-8")
    (root / "cases" / "conversations.yaml").write_text(_sampled(root), encoding="utf-8")
    shutil.copy(FILL, root / "fill_sheets.py")
    (root / "README.md").write_text(README, encoding="utf-8")
    (root / "walkthrough.md").write_text(WALKTHROUGH, encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
