"""`sai-trace stacks [--problem <words>]`, pinned: what the command prints for a small made-up catalog
(fixtures/stacks/catalog.yaml), so that a change to where the problems' labels live, or to how a search reads them, can't
change what it prints without a test saying so. For each query, fixtures/stacks/output/<name>.txt is the whole of what the
command printed and fixtures/stacks/queries.json the ids of the stacks it found, for any other reader of the catalog
to check its own search against. After a deliberate change to what the command prints:
UPDATE_STACKS_FIXTURES=1 uv run pytest tests/test_stacks_parity.py, then review the diff of the fixtures."""

import contextlib
import io
import json
import os
import re
from pathlib import Path

import pytest
import yaml

from sai_trace import stacks
from sai_trace.cli import main

FIXTURES = Path(__file__).parent / "fixtures" / "stacks"
CATALOG = FIXTURES / "catalog.yaml"
OUTPUT = FIXTURES / "output"
QUERIES_JSON = FIXTURES / "queries.json"
# The words each run of the command has, by the name of its files; no words is `stacks` alone: the whole catalog. The
# first four are the ones whose answers once differed between the command and the page: each is found only through the
# label of a problem, or through its id, by some stack.
QUERIES = {
    "all": [],
    "guardrails": ["guardrails"],
    "quality": ["quality"],
    "latency": ["latency"],
    "retrieval-latency": ["retrieval", "latency"],
    "voice-agent": ["voice", "agent"],
    "reliability": ["reliability"],
    "kubernetes": ["kubernetes"],
    "tool-calling": ["tool", "calling"],
    "prefix-cache": ["prefix", "cache"],
    "old": ["old"],               # a substring of a word ("holds"), and the name of three retired products
    "nothing": ["zzzz"],          # no stack fits: the command says so, and lists the problems it knows
}
# Words found only through a problem's label, and the stacks that fit that problem and say none of them themselves.
BY_LABEL_ALONE = {
    "guardrails": {"delta-check"},
    "quality": {"beta-retrieve", "beta-index", "beta-rerank", "gamma-adapters"},
    "voice-agent": {"zeta-speech"},
    "reliability": {"epsilon-parse"},
}


def run_stacks(words: list[str]) -> str:
    """What the command prints for the fixture catalog."""
    out = io.StringIO()
    with pytest.MonkeyPatch.context() as patch, contextlib.redirect_stdout(out):
        patch.setattr(stacks, "STACKS_YAML", CATALOG)
        assert main(["stacks", "--problem", *words] if words else ["stacks"]) == 0
    return out.getvalue()


def stack_ids(stdout: str) -> list[str]:
    """The ids of the stacks the command listed, in the order it listed them: its rows, but not the retired products'."""
    return [line.split(" | ")[0] for line in stdout.splitlines() if re.match(r"[a-z0-9-]+ \| (?!retired)", line)]


@pytest.fixture(scope="module", autouse=True)
def fixtures_updated():
    """With UPDATE_STACKS_FIXTURES set, the files are written from what the command prints now, before the tests read them."""
    if not os.environ.get("UPDATE_STACKS_FIXTURES"):
        return
    OUTPUT.mkdir(exist_ok=True)
    found = {}
    for name, words in QUERIES.items():
        text = run_stacks(words)
        (OUTPUT / f"{name}.txt").write_text(text, encoding="utf-8")
        found[name] = {"words": words, "stacks": stack_ids(text)}
    lines = [f"  {json.dumps(name)}: {json.dumps(entry)}" for name, entry in found.items()]
    QUERIES_JSON.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")


def kept() -> dict:
    assert QUERIES_JSON.is_file(), "no fixtures/stacks/queries.json: run with UPDATE_STACKS_FIXTURES=1"
    return json.loads(QUERIES_JSON.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", sorted(QUERIES))
def test_stacks_prints_what_it_printed(name):
    words, printed = QUERIES[name], run_stacks(QUERIES[name])
    golden = OUTPUT / f"{name}.txt"
    assert golden.is_file(), f"no fixtures/stacks/output/{name}.txt: run with UPDATE_STACKS_FIXTURES=1"
    assert printed == golden.read_text(encoding="utf-8"), (
        f"`stacks` prints something else for {words}: if the change is meant, run with UPDATE_STACKS_FIXTURES=1 and "
        "review the diff of the fixtures")
    assert kept()[name] == {"words": words, "stacks": stack_ids(printed)}


def test_every_query_has_its_files_and_every_file_a_query():
    assert {path.stem for path in OUTPUT.glob("*.txt")} == set(QUERIES) == set(kept())


def test_some_words_are_found_through_a_problems_label_alone():
    """So that the pins say something about the labels: each word below is in the label of a problem, the stacks that fit
    that problem are found by it, and none of their own words (id, name, what, each fit's problem id, signal and how) has it."""
    data = yaml.safe_load(CATALOG.read_text(encoding="utf-8"))
    by_id = {entry["id"]: entry for entry in data["stacks"]}
    for name, ids in BY_LABEL_ALONE.items():
        assert ids <= set(kept()[name]["stacks"]), name
        for stack_id in ids:
            entry = by_id[stack_id]
            own = " ".join([entry["id"], entry["name"], entry["what"], *(
                text for fit in entry["fits"] for text in (fit["problem"], fit["signal"], fit["how"]))]).lower()
            assert not any(word in own for word in QUERIES[name]), f"{stack_id} says {QUERIES[name]} itself"
