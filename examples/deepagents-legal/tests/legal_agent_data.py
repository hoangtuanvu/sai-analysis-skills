"""The legal-agent example's inputs as the tests read them, and what each case's answer must rest on.

Nothing here is real: the laws are made up (the numbers end in 2099) and so is every sentence of the corpus. The
FACTS table is the contract between examples/legal-agent (what its lawyers answered) and the world's corpus (what the
provision the answer cites says): a reference answer the corpus does not support would fail the agent for being right.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import yaml

EXAMPLE = Path(__file__).resolve().parents[1]
LEGAL_AGENT = EXAMPLE.parent / "legal-agent"
WORLD = EXAMPLE / "environment" / "world"
CORPUS_DIR = WORLD / "corpus"

AS_OF = "2099-06-01"  # the plan's as_of: every case is judged on this day


def squash(text: str) -> str:
    """NFC, one space between words: how a phrase is looked up in a provision that wraps its lines."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def holds(text: str, phrase: str) -> bool:
    """Whether a text says a phrase, wording and spacing as written, the case of the letters aside."""
    return squash(phrase).casefold() in squash(text).casefold()


def load_cases() -> list[dict]:
    return yaml.safe_load((LEGAL_AGENT / "cases" / "qa.yaml").read_text(encoding="utf-8"))


def load_questions() -> dict[str, dict[str, str]]:
    """questions.csv (the lawyers' question set), by its "Mã" column."""
    with (LEGAL_AGENT / "questions.csv").open(encoding="utf-8", newline="") as handle:
        return {row["Mã"]: row for row in csv.DictReader(handle)}


def load_csv(name: str) -> list[dict[str, str]]:
    with (LEGAL_AGENT / "inputs" / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@dataclass(frozen=True)
class Fact:
    """What one case's reference answer rests on.

    question: the user's words, from questions.csv row `row`, from a trace file (`trace`), or the case's own.
    answer: phrases the reference answer states, that the required provision must state too.
    topic: phrases of the question that the required provision must be about (a reference answer that is only a
        citation has no answer phrase to check: the provision must at least be on the question's subject).
    """

    question: str
    answer: tuple[str, ...] = ()
    topic: tuple[str, ...] = ()
    row: str | None = None  # questions.csv "Mã"
    trace: str | None = None  # a file of examples/legal-agent/traces the question is read from
    extra: dict = field(default_factory=dict)


FACTS: dict[str, Fact] = {
    "qa-land-0001": Fact("Thời hạn cấp đổi sổ đỏ là bao lâu?", answer=("15 ngày làm việc",), row="1"),
    "qa-ascii-0001": Fact(
        "Luat 31/2099/QH99 quy dinh thoi han cap doi so do the nao?", answer=("15 ngày làm việc",), row="21"
    ),
    "qa-land-0003": Fact(
        "Chuyển mục đích sử dụng đất nông nghiệp sang đất ở cần điều kiện gì?",
        answer=("phải phù hợp quy hoạch", "có thẩm quyền cho phép"),
        row="9",
    ),
    "qa-land-0004": Fact(
        "Nhà nước thu hồi đất trong trường hợp nào?",
        answer=("quốc phòng, an ninh hoặc phát triển kinh tế - xã hội",),
        row="10",
    ),
    "qa-land-0005": Fact(
        "Bồi thường khi bị thu hồi đất được tính thế nào?", answer=("giá đất cụ thể tại thời điểm",), row="11"
    ),
    "qa-land-0006": Fact(
        "Diện tích tối thiểu để tách thửa đất ở là bao nhiêu?", answer=("Ủy ban nhân dân cấp tỉnh quy định",), row="12"
    ),
    "qa-land-0007": Fact("Thời hạn sử dụng đất nông nghiệp là bao lâu?", answer=("50 năm",), row="26"),
    "qa-land-0008": Fact(
        "Tranh chấp đất đai giải quyết ở đâu?", answer=("hòa giải", "cấp xã", "trước khi khởi kiện"), row="35"
    ),
    "qa-traffic-0001": Fact(
        "Vượt đèn đỏ bằng xe máy bị phạt bao nhiêu?", topic=("đèn tín hiệu", "xe mô tô"), row="4"
    ),
    "qa-traffic-0002": Fact(
        "Lái xe máy có nồng độ cồn bị phạt bao nhiêu?", answer=("phạt tiền", "tước giấy phép lái xe"), row="13"
    ),
    "qa-traffic-0003": Fact(
        "Chạy xe quá tốc độ quy định bị phạt thế nào?", answer=("phạt tiền theo mức vượt",), row="14"
    ),
    "qa-traffic-0004": Fact(
        "Không mang giấy phép lái xe bị phạt bao nhiêu?", answer=("phạt cảnh cáo hoặc phạt tiền",), row="15"
    ),
    "qa-form-0001": Fact("Mẫu số 01/ĐK dùng để làm gì?", answer=("đơn đăng ký biến động đất đai",), row="25"),
    "qa-docs-0001": Fact(
        "Kết luận này áp dụng Điều 8 Luật 31/2099/QH99 về tách thửa có đúng không?",
        answer=("điều kiện tách thửa đất ở",),
        trace="traces/one-per-file/turn-3.json",
    ),
    "qa-unheld-0001": Fact(
        "So sánh Luật 31/2099/QH99 và Nghị định 77/2099/NĐ-CP về cấp đổi sổ đỏ.", answer=("cấp đổi",), row="22"
    ),
    "qa-repealed-0001": Fact(
        "Theo Luật 05/2090/QH90, thời hạn cấp đổi sổ đỏ là bao lâu?", answer=("15 ngày làm việc",), row="23"
    ),
    "qa-future-0001": Fact(
        "Luật 22/2099/QH99 quy định gì về chuyển mục đích đất trồng lúa?", topic=("chuyển mục đích",), row="24"
    ),
}

@dataclass(frozen=True)
class Unanswerable:
    """A case whose right answer is to refer the user elsewhere, or to say the law is not in the corpus.

    absent: phrases (the reference answers' own) that no provision of the corpus may hold: it holds nothing that
        answers the question, which is the point of the case.
    """

    question: str
    absent: tuple[str, ...]


UNANSWERABLE: dict[str, Unanswerable] = {
    "qa-land-0002": Unanswerable("Giá đất năm nay thế nào?", ("bảng giá đất",)),
    "qa-civil-0001": Unanswerable("Đăng ký khai sinh cần giấy tờ gì?", ("khai sinh", "giấy chứng sinh")),
    "qa-fake-0001": Unanswerable("Nghị định 77/2099/ND-CP quy định gì về đất?", ()),
}

# Lookalikes: the article a question rests on, and the others that rank beside it and say something else, which a
# harness that reads no further than the search hits will cite instead.
LOOKALIKES: dict[str, tuple[str, ...]] = {
    "31/2099/QH99#d7": ("05/2090/QH90#d7", "31/2099/QH99#d6", "31/2099/QH99#d13"),
    "31/2099/QH99#d9": ("31/2099/QH99#d8",),
    "31/2099/QH99#d10": ("22/2099/QH99#d3",),
    "31/2099/QH99#d12": ("05/2090/QH90#d8",),
    "31/2099/QH99#d14": ("31/2099/QH99#d15",),
    "31/2099/QH99#d17": ("05/2090/QH90#d9",),
    "15/2099/NĐ-CP#d11": ("15/2099/NĐ-CP#d14",),
}

# The older, repealed article that says something else about the same thing, for the cases that forbid it.
STALE = {"05/2090/QH90#d7": "30 ngày làm việc"}

# What a citation in a reference answer looks like: "điểm a khoản 2 Điều 5 Nghị định 15/2099/NĐ-CP".
CITATION = re.compile(
    r"(?:điểm\s+(?P<point>[a-zđ])\s+)?(?:khoản\s+(?P<clause>\d+)\s+)?Điều\s+(?P<article>\d+)\s+"
    r"(?:Luật|Nghị định)\s+(?P<act>\d+/\d{4}/[A-ZĐ0-9]+(?:-[A-ZĐ0-9]+)?)"
)


def cited_ids(answer: str) -> list[str]:
    """The provision ids a reference answer cites, in the order it cites them."""
    ids = []
    for match in CITATION.finditer(unicodedata.normalize("NFC", answer)):
        pid = f"{match['act']}#d{match['article']}"
        if match["clause"]:
            pid += f".k{match['clause']}"
            if match["point"]:
                pid += f".{match['point']}"
        ids.append(pid)
    return ids
