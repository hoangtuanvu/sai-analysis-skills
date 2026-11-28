"""A gate that refuses benign traces gets switched off, and then it guards nothing (the round-2 review: 8 of 202 benign
realistic traces were refused). The cause was one finder rule: a UUID was skipped as a single run of digits, but not as a
chain of digit groups joined by its own hyphens, so 2.0 % of random UUIDv4 (399 of 20 000) were rewritten (`4d90f551-8568-
4935-821b…` lost `551-8568-4935-821` as a "number"), and what was left of the broken id read as a number to the gate.

The refusal rate is held to 0 on random UUIDs and on random 16 and 32 digit hex ids (what a span id and a trace id are), and
on a benign export of the kind the reviewer measured; when the gate does refuse, every refused trace is listed (not only the
first), with `--exclude LABEL` to leave them out and re-run. Synthetic data only."""

import json
import random
import secrets
import uuid

import pytest

from sai_trace import compass_mask, egress
from sai_trace.compass_input import BuildOptions, build
from sai_trace.compass_mask import Masker
from sai_trace.gate import Gate
from sai_trace.review import ReviewError
from tests.compass_data import tiny, write_json
from tests.test_compass_input import KEY, NOW, cli, lines, manifest

N = 20_000
RNG = random.Random(5)


def uuids(n: int) -> list[str]:
    return [str(uuid.UUID(int=RNG.getrandbits(128), version=4)) for _ in range(n)]


CONTEXTS = ('{u}', '"id": "{u}", "x": 1', "https://api.example.test/v1/items/{u}?page=2", "{u} {u}", "ref {U}",
            "order-{u}-final", "id={u}&sort=name-asc")


def in_context(i: int, u: str) -> str:
    return CONTEXTS[i % len(CONTEXTS)].format(u=u, U=u.upper())


def test_a_random_uuid_is_never_rewritten_by_the_finder_or_refused_by_the_gate():
    reader = Gate()
    rewritten, refused = [], []
    for i, u in enumerate(uuids(N)):
        text = in_context(i, u)
        if egress.detect(text):
            rewritten.append(text)
        if reader._read(text):
            refused.append(text)
    assert rewritten == [] and refused == [], (len(rewritten), len(refused), rewritten[:2], refused[:2])


@pytest.mark.parametrize("size", [8, 16, 20], ids=["span id (16 hex)", "trace id (32 hex)", "git sha (40 hex)"])
def test_a_random_hex_id_is_never_rewritten_by_the_finder_or_refused_by_the_gate(size):
    reader = Gate()
    bad = []
    for _ in range(N):
        value = secrets.token_hex(size)
        text = f'"id": "{value}"'
        if value.isdigit():
            continue                  # sixteen digits, no letter (1 id in 1 850): a card number, as far as anyone knows
        if egress.detect(text) or reader._read(text):
            bad.append(text)
    assert bad == [], (len(bad), bad[:3])


def test_an_all_digit_id_and_a_real_phone_number_are_still_found():
    """The skip is for hex ids with a letter in them and for UUIDs: a run of digits is a number, and a phone next to a uuid
    is a phone."""
    assert [s.kind for s in egress.detect("0123456789012345")] == ["long_number"]
    text = f"{uuid.uuid4()} 0912 345 678"
    assert [(s.kind, text[s.start:s.end]) for s in egress.detect(text)] == [("phone", "0912 345 678")]
    text = f"call 0912345678 then {uuid.uuid4()}"
    assert [s.kind for s in egress.detect(text)] == ["phone"]


# ---- a benign export ----------------------------------------------------------------------------------------------------

WORDS = ["agent", "tool", "call", "returned", "summary", "customer", "ticket", "order", "invoice", "refund", "policy",
         "status", "approved", "pending", "escalate", "database", "query", "result", "network", "timeout", "retry", "model",
         "latency", "token", "usage", "prompt", "response", "user", "assistant", "system", "document", "search", "index",
         "vector", "embedding", "rerank", "citation", "answer", "question", "context", "window", "memory", "plan", "step"]


def sentence(rng: random.Random, n: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(n)).capitalize() + "."


def tool_result(rng: random.Random) -> str:
    rows = [{"id": str(uuid.UUID(int=rng.getrandbits(128), version=4)), "name": sentence(rng, 3),
             "email": f"user{rng.randint(1, 10**6)}@example.com", "phone": f"09{rng.randint(10**7, 10**8 - 1)}",
             "amount": rng.randint(1000, 99999999), "note": sentence(rng, 8),
             "url": "https://api.example.test/v1/items/" + str(uuid.UUID(int=rng.getrandbits(128), version=4)) + "?page=2"}
            for _ in range(rng.randint(5, 25))]
    return json.dumps({"results": rows, "next": None})


def benign_trace(rng: random.Random, n: int) -> dict:
    def at(i: int) -> str:
        return f"2026-11-20T10:{(i // 60) % 60:02d}:{i % 60:02d}.000Z"
    observations = []
    for k in range(rng.randint(6, 14)):
        if k % 3 == 2:
            observations.append({"id": f"o{n}-{k}", "type": "TOOL", "name": "search_docs", "startTime": at(k),
                                 "endTime": at(k + 1), "level": "DEFAULT", "input": {"query": sentence(rng, 5), "limit": 10},
                                 "output": tool_result(rng), "metadata": {"attempt": 1}})
        else:
            observations.append({"id": f"o{n}-{k}", "type": "GENERATION", "name": "chat", "model": "gpt-x",
                                 "startTime": at(k), "endTime": at(k + 1), "level": "DEFAULT",
                                 "input": {"messages": [{"role": "system", "content": sentence(rng, 12)},
                                                        {"role": "user", "content": sentence(rng, 6)}]},
                                 "output": {"role": "assistant", "content": sentence(rng, 8)},
                                 "usageDetails": {"input": rng.randint(500, 3000), "output": rng.randint(50, 500)},
                                 "metadata": {"step": k}})
    return {"id": f"t{n:06d}", "name": "agent-run", "timestamp": at(0), "sessionId": f"s{n // 3:05d}",
            "userId": f"u{n % 97:03d}x", "input": {"q": sentence(rng, 5)}, "output": {"a": sentence(rng, 8)},
            "tags": ["prod"], "observations": observations}


def test_a_benign_export_of_tool_results_full_of_uuids_is_not_refused_by_the_gate(tmp_path):
    """The reviewer's measure, smaller: invented traces with prose, JSON tool results (uuids, e-mail addresses, phone numbers
    that are masked, urls) and usage counts. The bundle is built: no trace is refused."""
    rng = random.Random(7)
    traces = [benign_trace(rng, n) for n in range(1, 61)]
    export = write_json(tmp_path / "in", "benign.json", traces)
    result = build([export], tmp_path / "bundle", BuildOptions(key=KEY, now=NOW))
    assert result.manifest["traces"] == 60
    ids = {u for t in traces for o in t["observations"] if o["type"] == "TOOL" for u in
           (r["id"] for r in json.loads(o["output"])["results"])}
    text = "\n".join(json.dumps(b) for b in lines(tmp_path / "bundle"))
    assert all(u in text for u in list(ids)[:300])                              # the uuids are as they were


# ---- every refused trace is listed, and --exclude leaves them out -----------------------------------------------------

@pytest.fixture
def five(tmp_path):
    return write_json(tmp_path / "in", "five.json", [tiny(f"trace-{n:04d}", f"s{n}") for n in range(1, 6)])


def broken(monkeypatch, ids):
    """A masker that leaves a phone number in the traces whose id is in `ids` (a fault the gate must stop)."""
    real = Masker.trace

    def trace(self, raw):
        out = real(self, raw)
        if raw["id"] in ids:
            out["metadata"] = {"left": "call 0912 345 678"}
        return out

    monkeypatch.setattr(compass_mask.Masker, "trace", trace)


def test_every_trace_the_gate_refuses_is_listed_with_what_and_where_and_how_to_leave_them_out(five, tmp_path, monkeypatch):
    broken(monkeypatch, {"trace-0002", "trace-0004", "trace-0005"})
    with pytest.raises(ReviewError) as caught:
        build([five], tmp_path / "bundle", BuildOptions(key=KEY, now=NOW))
    message = str(caught.value)
    assert "3 traces" in message and all(f"five#{n}" in message for n in (2, 4, 5))
    assert "five#1" not in message and "five#3" not in message
    assert message.count("number") >= 3 and "metadata" in message and "--exclude" in message
    assert "0912" not in message and not (tmp_path / "bundle").exists()


def test_a_long_list_of_refused_traces_is_cut_and_says_how_many_more(tmp_path, monkeypatch):
    many = write_json(tmp_path / "in", "many.json", [tiny(f"trace-{n:04d}", f"s{n}") for n in range(1, 81)])
    broken(monkeypatch, {f"trace-{n:04d}" for n in range(1, 81)})
    with pytest.raises(ReviewError) as caught:
        build([many], tmp_path / "bundle", BuildOptions(key=KEY, now=NOW))
    message = str(caught.value)
    assert "80 traces" in message and "many#1" in message and "and 30 more" in message and "many#80" not in message


def test_exclude_leaves_the_named_traces_out_and_the_rest_is_a_bundle(five, tmp_path, monkeypatch):
    broken(monkeypatch, {"trace-0002", "trace-0004"})
    out = tmp_path / "bundle"
    result = build([five], out, BuildOptions(excluded=["five#2", "five#4"], key=KEY, now=NOW))
    assert [b["id"] for b in lines(out)] == ["trace-0001", "trace-0003", "trace-0005"] and result.manifest["traces"] == 3
    assert [(row["file"], row["n"]) for row in manifest(out)["index"]] == [(1, 1), (1, 3), (1, 5)]
    assert manifest(out)["sources"][0]["traces"] == 5                           # the file as given, not what was kept


def test_exclude_applies_after_trace_picks_and_refuses_what_it_cannot_do(five, tmp_path):
    out = tmp_path / "picked"
    build([five], out, BuildOptions(picked=["five#1", "five#2", "five#3"], excluded=["five#2"], key=KEY, now=NOW))
    assert [b["id"] for b in lines(out)] == ["trace-0001", "trace-0003"]
    for n, (opts, match) in enumerate(((BuildOptions(excluded=["five#9"]), "no trace"),
                                        (BuildOptions(excluded=["five#2", "five#2"]), "twice"),
                                        (BuildOptions(excluded=[]), "at least one"),
                                        (BuildOptions(excluded=[f"five#{i}" for i in range(1, 6)]), "every trace"),
                                        (BuildOptions(picked=["five#1"], excluded=["five#1"]), "every trace"))):
        with pytest.raises(ReviewError, match=match):
            build([five], tmp_path / f"bad{n}", BuildOptions(**{**opts.__dict__, "key": KEY, "now": NOW}))
        assert not (tmp_path / f"bad{n}").exists()


def test_the_command_takes_exclude_and_check_alone_refuses_it(five, tmp_path):
    done = cli("compass-input", five, "--out", tmp_path / "bundle", "--exclude", "five#2", "--exclude", "five#3")
    assert done.returncode == 0, done.stderr
    assert [b["id"] for b in lines(tmp_path / "bundle")] == ["trace-0001", "trace-0004", "trace-0005"]
    done = cli("compass-input", "--out", tmp_path / "bundle", "--check", "--exclude", "five#2")
    assert done.returncode == 2 and "--exclude" in done.stderr and "only shape a bundle" in done.stderr
