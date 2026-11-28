"""The gate in the build: a bundle is written only after a second, independent reader (gate.py) has found nothing in the exact
text that would be written. The reviewers found the first gate passing a bundle that held 37 of 43 planted leaks: it was the
masker's own detectors run again. These tests break the masker on purpose, in each of the ways a masker fails, and require
the build to refuse (exit 2, nothing written, and a message that names the kind and the field, never a value).

Synthetic traces only (compass_adversarial.py)."""

import json

import pytest

from sai_trace import compass_input, compass_mask, egress
from sai_trace.cli import main
from sai_trace.compass_input import build
from sai_trace.review import ReviewError
from tests.compass_adversarial import HIDE, MARKERS, SID, UID, adversarial_trace
from tests.compass_data import tiny, write_json
from tests.test_compass_input import KEY, NOW


@pytest.fixture
def export(tmp_path):
    return write_json(tmp_path / "in", "adv.json", [adversarial_trace()])


def refused(export, out, **kwargs) -> str:
    with pytest.raises(ReviewError) as caught:
        build([export], out, key=KEY, now=NOW, **kwargs)
    assert not out.exists(), "a refused bundle leaves nothing behind"
    return str(caught.value)


def assert_no_value(message: str) -> None:
    """A refusal names kinds and fields. It never repeats what it found."""
    assert [marker for _, marker in MARKERS if marker in message] == []
    assert UID not in message and SID not in message and not [name for name in HIDE if name in message]


def test_a_masker_that_finds_nothing_is_stopped_at_the_gate(tmp_path, export, monkeypatch):
    monkeypatch.setattr(compass_mask, "detect", lambda text, listed=None: [])
    message = refused(export, tmp_path / "bundle", hide=HIDE)
    assert "masking left" in message and "fault of the masker" in message and "--exclude" in message
    for kind in ("email", "number", "name"):
        assert kind in message
    assert_no_value(message)


def test_a_masker_that_forgets_the_names_and_ids_it_was_given_is_stopped_at_the_gate(tmp_path, export, monkeypatch):
    real = egress.Listed.spans
    monkeypatch.setattr(egress.Listed, "spans", lambda self, view: [s for s in real(self, view) if s.kind not in
                                                                    ("name", "session", "user")])
    message = refused(export, tmp_path / "bundle", hide=HIDE)
    assert "name" in message and "id" in message
    assert_no_value(message)


def test_a_masker_that_leaves_one_field_alone_is_stopped_at_the_gate(tmp_path, monkeypatch):
    """The reviewers' leaks were fields the masker did not walk. Here it skips one (the statusMessage), and a phone number
    in it is found, with the field named."""
    raw = tiny("trace-0001", "s1")
    raw["observations"][1]["statusMessage"] = "customer rang from 0912 345 678"
    export = write_json(tmp_path / "in", "one.json", [raw])
    real = compass_mask.Masker._trace_field

    def skip(self, key, value):
        return value if key == "observations" else real(self, key, value)

    monkeypatch.setattr(compass_mask.Masker, "_trace_field", skip)
    with pytest.raises(ReviewError) as caught:
        build([export], tmp_path / "bundle", key=KEY, now=NOW)
    assert "number" in str(caught.value) and "observations[1].statusMessage" in str(caught.value)
    assert "0912" not in str(caught.value)


def test_the_gate_reads_what_is_written_not_what_the_masker_returned(tmp_path, monkeypatch):
    """A fault after masking (in how a line is written) is a fault of the bundle all the same."""
    export = write_json(tmp_path / "in", "one.json", [tiny("trace-0001", "s1")])
    monkeypatch.setattr(compass_input, "_line", lambda body: json.dumps({**body, "metadata": {"leak": "0912 345 678"}}))
    with pytest.raises(ReviewError, match="masking left"):
        build([export], tmp_path / "bundle", key=KEY, now=NOW)
    assert not (tmp_path / "bundle").exists()


def test_the_ethos_file_is_read_by_the_gate_too(tmp_path, monkeypatch):
    export = write_json(tmp_path / "in", "one.json", [tiny("trace-0001", "s1")])
    ethos = tmp_path / "ethos.md"
    ethos.write_text("Agent for Orla Vandermeer. Escalate to jane.roe@example.com.\n", encoding="utf-8")
    monkeypatch.setattr(compass_mask, "detect", lambda text, listed=None: [])
    with pytest.raises(ReviewError) as caught:
        build([export], tmp_path / "bundle", ethos=ethos, hide=["Orla Vandermeer"], key=KEY, now=NOW)
    message = str(caught.value)
    assert "ETHOS" in message and "email" in message and "name" in message
    assert "jane.roe" not in message and "Orla" not in message
    assert not (tmp_path / "bundle").exists()


def test_the_command_refuses_with_exit_2_and_says_what_and_where_without_a_value(tmp_path, export, monkeypatch, capsys):
    monkeypatch.setattr(compass_mask, "detect", lambda text, listed=None: [])
    args = ["compass-input", str(export), "--out", str(tmp_path / "bundle"), "--endpoint-cleared"]
    for name in HIDE:
        args += ["--hide", name]
    assert main(args) == 2
    shown = capsys.readouterr()
    assert shown.err.startswith("error: ") and "masking left" in shown.err
    assert_no_value(shown.err + shown.out)
    assert not (tmp_path / "bundle").exists()


def test_the_real_masker_passes_the_gate_on_the_adversarial_export(tmp_path, export):
    out = tmp_path / "bundle"
    result = build([export], out, hide=HIDE, key=KEY, now=NOW)
    assert result.manifest["traces"] == 1 and (out / "traces.jsonl").exists()


def test_ids_that_one_trace_carries_are_looked_for_in_the_text_of_the_others(tmp_path, monkeypatch):
    """The gate learns the ids from every raw trace before it reads any: the first trace names the user the second one is."""
    mentions = tiny("trace-aaaa", session="s-one", text=f"please call {UID} back")
    owner = tiny("trace-bbbb", session=SID)
    owner["userId"] = UID
    export = write_json(tmp_path / "in", "two.json", [mentions, owner])
    real = egress.Listed.spans
    monkeypatch.setattr(egress.Listed, "spans", lambda self, view: [s for s in real(self, view) if s.kind != "user"])
    with pytest.raises(ReviewError) as caught:
        build([export], tmp_path / "bundle", key=KEY, now=NOW)
    assert "id" in str(caught.value) and UID not in str(caught.value)
