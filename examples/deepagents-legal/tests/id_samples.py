"""Identifiers shaped like the ones a trace carries, made up with a seeded generator: the false-positive samples.

The strip policy must never touch an identifier a trace is read by (a tool-call id, a session id, a date), and it
redacts every digit run that could be a phone number. Which ids survive is measured, not assumed: each family has a
thousand samples from a fixed seed, so the table in the README is reproducible and a test holds it.
"""

from __future__ import annotations

import random
import string

SEED = 2099
PER_FAMILY = 1000
HEX = "0123456789abcdef"
ALNUM = string.ascii_letters + string.digits


def _hex(rnd: random.Random, n: int) -> str:
    return "".join(rnd.choice(HEX) for _ in range(n))


def _alnum(rnd: random.Random, n: int) -> str:
    return "".join(rnd.choice(ALNUM) for _ in range(n))


def _uuid4(rnd: random.Random) -> str:
    h = _hex(rnd, 32)
    return f"{h[:8]}-{h[8:12]}-4{h[13:16]}-{rnd.choice('89ab')}{h[17:20]}-{h[20:]}"


def _uuid7(rnd: random.Random) -> str:
    ms = rnd.randrange(1_790_000_000_000, 1_830_000_000_000)  # 2026 to 2027, in milliseconds
    stamp = f"{ms:012x}"
    return f"{stamp[:8]}-{stamp[8:]}-7{_hex(rnd, 3)}-{rnd.choice('89ab')}{_hex(rnd, 3)}-{_hex(rnd, 12)}"


def _date(rnd: random.Random) -> str:
    return f"{rnd.randrange(2090, 2100)}-{rnd.randrange(1, 13):02d}-{rnd.randrange(1, 29):02d}"


def _time(rnd: random.Random) -> str:
    return f"{rnd.randrange(24):02d}:{rnd.randrange(60):02d}:{rnd.randrange(60):02d}"


def families() -> dict[str, list[str]]:
    """Family name -> its samples, in a fixed order."""
    rnd = random.Random(SEED)
    many = range(PER_FAMILY)
    return {
        "UUID v4": [_uuid4(rnd) for _ in many],
        "UUID v7 (session ids)": [_uuid7(rnd) for _ in many],
        "ISO date": [_date(rnd) for _ in many],
        "ISO timestamp, Z": [f"{_date(rnd)}T{_time(rnd)}Z" for _ in many],
        "ISO timestamp, offset and fraction": [
            f"{_date(rnd)}T{_time(rnd)}.{rnd.randrange(10**6):06d}+07:00" for _ in many
        ],
        "OpenAI tool-call id": [f"call_{_alnum(rnd, 24)}" for _ in many],
        "Anthropic tool-use id": [f"toolu_{_alnum(rnd, 24)}" for _ in many],
        "chat completion id": [f"chatcmpl-tool-{_hex(rnd, 32)}" for _ in many],
        "LangChain block id (lc_ + UUID)": [f"lc_{_uuid4(rnd)}" for _ in many],
        "LangChain message id (run-UUID-0)": [f"run-{_uuid4(rnd)}-0" for _ in many],
        "trace id (32 hex)": [_hex(rnd, 32) for _ in many],
        "span id (16 hex)": [_hex(rnd, 16) for _ in many],
        "short git sha (7 to 12 hex)": [_hex(rnd, rnd.randrange(7, 13)) for _ in many],
        "sha-1 (40 hex)": [_hex(rnd, 40) for _ in many],
        "sha-256 (64 hex)": [_hex(rnd, 64) for _ in many],
        "Harbor trial name": [f"qa-land-{rnd.randrange(1, 9999):04d}__{_alnum(rnd, 7)}" for _ in many],
        "provision id (ASCII act number)": [
            f"{rnd.choice(['31', '05', '22'])}/{rnd.choice(['2099', '2090'])}/QH{rnd.randrange(90, 100)}"
            f"#d{rnd.randrange(1, 21)}.k{rnd.randrange(1, 4)}"
            for _ in many
        ],
        "provision id (with Đ)": [
            f"{rnd.randrange(1, 99):02d}/2099/NĐ-CP#d{rnd.randrange(1, 21)}.k{rnd.randrange(1, 4)}" for _ in many
        ],
        "version, 3 parts": [f"{rnd.randrange(10)}.{rnd.randrange(100)}.{rnd.randrange(100)}" for _ in many],
        "version, 4 parts": [
            f"{rnd.randrange(10)}.{rnd.randrange(100)}.{rnd.randrange(100)}.{rnd.randrange(100)}" for _ in many
        ],
        "model name": [
            rnd.choice(["gpt-4o-mini-2024-07-18", "openai:gpt-4o", "nvidia/nemotron-3.5-super-vl", "claude-sonnet-5-5"])
            for _ in many
        ],
        "epoch seconds (10 digits)": [str(rnd.randrange(1_700_000_000, 1_900_000_000)) for _ in many],
        "epoch milliseconds (13 digits)": [str(rnd.randrange(1_700_000_000_000, 1_900_000_000_000)) for _ in many],
    }
