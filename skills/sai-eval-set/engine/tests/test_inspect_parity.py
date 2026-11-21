"""How the engine's loader classifies a trace file, held to fixed cases: each fixture, and the outcome it must have
(expected.json), a trace export it reads (and how many traces it holds) or one it refuses (and the words that say
why)."""

import json
from pathlib import Path

import pytest
from sai_evalset.load import TraceFormatError, load_file, normalize

FIXTURES = Path(__file__).parent / "fixtures" / "inspect"
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_loader_classifies_fixture(name):
    want = EXPECTED[name]
    try:
        traces = load_file(FIXTURES / name)
        for i, raw in enumerate(traces, 1):
            normalize(raw, f"t{i}", name)
    except TraceFormatError as exc:
        assert not want["ok"] and want["error"] in str(exc), (name, str(exc))
        return
    assert want["ok"] and len(traces) == want["traces"], name


def test_every_fixture_has_an_expectation():
    """A fixture without an entry in expected.json would never be read: none is."""
    assert {path.name for path in FIXTURES.glob("*.json")} - {"expected.json"} == set(EXPECTED)
