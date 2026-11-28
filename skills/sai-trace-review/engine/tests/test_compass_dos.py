"""A trace is a customer's data, and anyone who can put a string in one can put a hostile one: a hyphenated run, a run of
spaces, backslashes or base64url made the first versions of the finder and the gate take time that grew with the square of
its length (the round-2 review: a 60 KB run took 30 s through the real command, 100 KB 80 s, and a megabyte would take
hours), so any end user could stall a run. Each of those runs is a test here with a generous bound that only a finder
reading each character a bounded number of times meets, and every string longer than the cap is withheld whole instead of
read, with a placeholder that carries its length and sha256 (what cannot be read in bounded time cannot be vouched for).

Synthetic strings only."""

import base64
import hashlib
import json
import os
import random
import time

import pytest

from sai_trace import compass_mask, gate
from sai_trace.compass_mask import MAX_STRING, Masker
from sai_trace.egress import detect
from sai_trace.gate import Gate
from tests.compass_data import tiny

SIZE = 30_000
BOUND = 2.0                                  # seconds: a linear finder takes a few hundredths; a quadratic one, tens
random.seed(3)

RUNS = {
    "hyphens": lambda n: "The design is pinned. key " + "a-" * (n // 2),
    "dots": lambda n: "key " + "a." * (n // 2),
    "equals signs": lambda n: "key " + "a=" * (n // 2),
    "colons": lambda n: "key " + "a:" * (n // 2),
    "spaces after a label": lambda n: "password" + " " * n + "x",
    "spaces": lambda n: "Report:" + " " * n + "end",
    "backslashes": lambda n: "key " + "\\" * n,
    "base64url": lambda n: "key " + base64.urlsafe_b64encode(os.urandom(n * 3 // 4)).decode()[:n],
    "percent escapes": lambda n: "key " + "%41" * (n // 3),
    "a long local part": lambda n: "a." * (n // 2) + "@x.yy",
    "digits and spaces": lambda n: "key " + " ".join(str(random.randint(0, 9)) for _ in range(n // 2)),
    "brackets": lambda n: "key " + "(" * n,
    "angle tags": lambda n: "key " + "<a>" * (n // 3),
    "quotes": lambda n: "key " + '"a":"' * (n // 5),
    "flags in a row": lambda n: "run " + " --password x" * (n // 13),
    "short flags": lambda n: "mysql " + " -p" * (n // 3),
    "unclosed tags": lambda n: "<password>" * (n // 10),
    "a tag of many attributes": lambda n: "<a " + 'k="password" ' * (n // 14),
    "cells of one row": lambda n: "| password " * (n // 11),
    "csv with a header": lambda n: "password," * (n // 9) + "\n" + "x," * (n // 2),
    "a long csv": lambda n: "user,password\n" + "admin,x\n" * (n // 8),
    "a url path": lambda n: "https://a.test/" + "reset/" * (n // 6),
    "queries": lambda n: "https://a.test/?" + "code=abcdefgh1234&" * (n // 18),
    "labels in a row": lambda n: "password " * (n // 9),
    "identified by": lambda n: "identified by " * (n // 14),
    "sql columns": lambda n: "insert into t (" + "a," * (n // 4) + ") values (" + "1," * (n // 4) + ")",
    "random tokens": lambda n: " ".join(base64.urlsafe_b64encode(os.urandom(30)).decode() for _ in range(n // 41)),
    "keys in prose": lambda n: "the key is to ask good questions. " * (n // 34),
}


@pytest.mark.parametrize("name", RUNS)
def test_the_finder_reads_a_hostile_run_in_time_that_grows_with_its_length(name):
    text = RUNS[name](SIZE)
    started = time.perf_counter()
    detect(text)
    took = time.perf_counter() - started
    assert took < BOUND, f"{took:.1f} s for {len(text):,} characters of {name}"


@pytest.mark.parametrize("name", RUNS)
def test_the_gate_reads_a_hostile_run_in_time_that_grows_with_its_length(name):
    text = RUNS[name](SIZE)
    reader = Gate(["Orla Vandermeer"], [{"id": "t", "userId": "usr-0001-zz", "sessionId": "sess-0001-zz"}])
    started = time.perf_counter()
    reader._read(text)
    took = time.perf_counter() - started
    assert took < BOUND, f"{took:.1f} s for {len(text):,} characters of {name}"


@pytest.mark.parametrize("unit", ["pwd=", "token: ", "secret=\"", "key=", "password:"])
def test_a_run_of_assignments_with_no_end_is_read_in_time_that_grows_with_its_length(unit):
    """`pwd=pwd=pwd=...`: each value runs to the end of the text, so every match read it again, up to 16,384 characters
    each: 10 s for 160,000 characters, hours for a megabyte. A value read to its end now holds the matches inside it."""
    text = unit * (120_000 // len(unit))
    started = time.perf_counter()
    detect(text)
    took = time.perf_counter() - started
    assert took < 3.0, f"{took:.1f} s for {len(text):,} characters of {unit!r}"


def test_the_whole_masker_reads_the_reviewers_runs_through_a_trace_in_bounded_time():
    """The round-2 reproduction: one tool message holding a 60 KB hyphenated run, then 60 KB of spaces."""
    for text in ("The design is pinned. " + "a-" * 30_000, "Report:" + " " * 60_000 + "end"):
        raw = tiny("trace-0001", "s1", text=text)
        masker = Masker(bytes(range(32)))
        started = time.perf_counter()
        masker.trace(raw)
        assert time.perf_counter() - started < 5


# ---- the cap ------------------------------------------------------------------------------------------------------------

def test_a_string_longer_than_the_cap_is_withheld_whole_with_its_length_and_hash(monkeypatch):
    monkeypatch.setattr(compass_mask, "MAX_STRING", 1_000)
    text = "jane.roe@example.com " + "x" * 2_000
    masker = Masker(bytes(range(32)))
    out = masker.text(text)
    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    assert out == f"[media sha256:{digest} {len(text)} chars]"
    assert masker.cleared["text.withheld"] == 1 and "jane.roe" not in out
    assert masker.text("x" * 1_000) == "x" * 1_000                           # at the cap it is read


def test_a_string_in_a_trace_over_the_cap_is_withheld_and_the_gate_passes_the_placeholder(monkeypatch):
    monkeypatch.setattr(compass_mask, "MAX_STRING", 1_000)
    raw = tiny("trace-0001", "s1", text="long " * 400)
    masker = Masker(bytes(range(32)))
    out = masker.trace(raw)
    said = out["observations"][1]["input"]["messages"][0]["content"]
    assert said.startswith("[media sha256:") and said.endswith(" chars]")
    assert Gate(raw=[raw]).trace(out) == []


def test_a_json_string_over_the_cap_is_withheld_before_it_is_parsed(monkeypatch):
    monkeypatch.setattr(compass_mask, "MAX_STRING", 1_000)
    big = json.dumps({"rows": ["x" * 50] * 100})
    out = Masker(bytes(range(32))).content({"result": big})
    assert out["result"].startswith("[media sha256:")


def test_the_cap_is_documented_and_larger_than_any_ordinary_string():
    assert MAX_STRING >= 1_000_000
    assert "withheld" in (compass_mask.__doc__ or "") and gate.MAX_TEXT >= MAX_STRING


def test_the_gate_refuses_a_string_it_would_have_to_read_past_its_own_cap(monkeypatch):
    monkeypatch.setattr(gate, "MAX_TEXT", 1_000)
    found = Gate().text("x" * 2_000, "ETHOS.md")
    assert [f.kind for f in found] == ["unreadable"]
