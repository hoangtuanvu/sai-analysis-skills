"""A run with texts planted in it, and a scan of every file Relay wrote for any of them."""

from __future__ import annotations

from pathlib import Path

from fakes import call, reply, scripted

ANSWER = "Theo khoản 1 Điều 7 Luật 31/2099/QH99, không quá 15 ngày làm việc."
PLANTED = "Tôi là someone@example.com, số 0912345678, 你好世界. Thời hạn cấp đổi sổ đỏ là bao lâu?"
NEEDLES = (
    "someone@example.com",
    "0912345678",
    "你好世界",
    "Thời hạn cấp đổi",
    "15 ngày làm việc",
    "in_force",  # the compact JSON of check_validity's result, a string with no space in it
    "2099-04-01",  # a date that is only inside that result: the same date as a lone string would survive
)


def planted_model(**fields):
    """Three model replies: a bare phone number as a tool argument, a call whose result is compact JSON, the answer."""
    return scripted(
        reply("", call("search_law", query="0912345678", k=2), tokens=(120, 18)),
        reply("", call("check_validity", ref="31/2099/QH99", as_of="2099-06-01"), tokens=(140, 18)),
        reply(ANSWER, tokens=(160, 22)),
        **fields,
    )


def relay_files(artifacts: Path) -> list[Path]:
    return [p for p in (artifacts / "relay").rglob("*") if p.is_file()] if (artifacts / "relay").exists() else []


def leaks(artifacts: Path) -> dict[str, list[str]]:
    """Every planted text found in a file Relay wrote, by file name: {} when none is."""
    found: dict[str, list[str]] = {}
    for path in relay_files(artifacts):
        text = path.read_text(encoding="utf-8")
        hits = [needle for needle in NEEDLES if needle in text]
        if hits:
            found[path.name] = hits
    return found
