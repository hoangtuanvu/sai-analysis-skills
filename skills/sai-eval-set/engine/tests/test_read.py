"""Reading exports: a model call's answer text in every output shape, .json and .jsonl exports, and the sha256 of what
was read, pinned in the same pass."""

import hashlib
import io
import json
from datetime import date

import pytest
from sai_evalset.calls import output_calls, output_text
from sai_evalset.read import HashingReader, ReadStats, iter_traces
from sai_evalset.refusals import Refusal
from sai_evalset.workspace import Workspace

from tests.legal import legal_trace

CALL = {"id": "c1", "type": "function", "function": {"name": "search", "arguments": "{}"}}
FORMS = [
    ({"role": "assistant", "content": "Mười lăm ngày."}, [], "Mười lăm ngày."),
    ({"type": "ai", "content": [{"type": "text", "text": "Mười lăm ngày."}]}, [], "Mười lăm ngày."),
    ({"choices": [{"message": {"content": "Xem đã.", "tool_calls": [CALL]}}]}, [("search", "{}")], "Xem đã."),
    ("Mười lăm ngày.", [], "Mười lăm ngày."),
    (json.dumps({"content": "Mười lăm ngày."}), [], "Mười lăm ngày."),
]


@pytest.mark.parametrize(("out", "calls", "text"), FORMS)
def test_output_text_forms(out, calls, text):
    assert output_text(out) == (calls, text)


@pytest.mark.parametrize(("out", "calls", "text"), FORMS)
def test_output_calls_unchanged(out, calls, text):
    assert output_calls(out) == (calls, len(text))


def _jsonl(*lines: bytes) -> io.BytesIO:
    return io.BytesIO(b"\n".join(lines) + b"\n")


def test_iter_traces_jsonl_skips_bad_line():
    one = json.dumps(legal_trace(trace_id="t1", user="Hỏi?", answer="Đáp.")).encode()
    stats = ReadStats()
    traces = list(iter_traces("x.jsonl", _jsonl(one, b"not json", b"", one), stats))
    assert len(traces) == 2 and stats.traces == 2 and stats.skipped["bad-line"] == 1


def test_iter_traces_json_list_and_data_wrapper():
    trace = legal_trace(trace_id="t1", user="Hỏi?", answer="Đáp.")
    for data in ([trace, trace], {"data": [trace, trace]}):
        assert len(list(iter_traces("x.json", io.BytesIO(json.dumps(data).encode()), ReadStats()))) == 2


def test_hashing_reader_matches_sha256():
    data = b"line one\nline two\n" * 1000
    reader = HashingReader(io.BytesIO(data))
    assert b"".join(reader) == data and reader.hexdigest() == hashlib.sha256(data).hexdigest()


def test_json_over_cap_refused():
    with pytest.raises(Refusal) as caught:
        list(iter_traces("big.json", io.BytesIO(b"[]"), ReadStats(), max_json_mb=0))
    assert caught.value.key == "json-too-large" and "JSON Lines" in str(caught.value)


def test_unreadable_json_refused():
    with pytest.raises(Refusal) as caught:
        list(iter_traces("x.json", io.BytesIO(b"[{\"observations\": [\"o1\"]}]"), ReadStats()))
    assert caught.value.key == "trace-format" and "export them included" in str(caught.value)


def test_stream_source_checks_the_pin(tmp_path):
    ws = Workspace.create(tmp_path / "set", pack="vn-legal", label="Synthetic", seed=7, today=date(2099, 6, 1))
    path = tmp_path / "x.jsonl"
    path.write_bytes(b"one\ntwo\n")
    ws.add_source(path, kind="traces", sha256=hashlib.sha256(b"one\ntwo\n").hexdigest(), size=8)
    with ws.stream_source("S1") as reader:
        assert reader.readline() == b"one\n"
    path.write_bytes(b"one\nthree\n")
    with pytest.raises(Refusal) as caught, ws.stream_source("S1") as reader:
        reader.readline()
    assert caught.value.key == "source-changed"
