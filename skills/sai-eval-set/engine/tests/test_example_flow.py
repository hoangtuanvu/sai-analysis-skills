"""The skill's flow, end to end, on the synthetic legal-agent example, run as a user runs it.

The first test runs init, then inputs, mine, import, build, check and card: check fails on coverage alone (no case is
eligible before its split and expert labels). The others run walkthrough.md's commands whole, the made-up experts'
fill_sheets.py run as an operator runs it: check reports 0 errors, the card says the gate passed, the four exports are
written and match their goldens (UPDATE_GOLDEN=1 writes them again, to be read before committing), no planted value is
in any file of the set, one seed gives the same bytes, and nothing is written outside the set and the fill folders.
"""

import csv
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import yaml
from sai_evalset.limits import LANGFUSE_ID_MAX

from sai_evalset.candidates import load_candidates, show
from sai_evalset.workspace import Workspace

from tests.examples import main as make_example
from tests.legal import leaked
from tests.traces import cli
from tests.xlsx import dump

ENV = {**os.environ, "SAI_TODAY": "2099-06-01"}
MAP = ("question=Câu hỏi,answer=Trả lời,id=Mã,topic=Lĩnh vực,answered_by=Người trả lời,answered_on=Ngày trả lời")


def ok(run):
    assert run.returncode == 0, run.stderr
    return run


def test_example_flow(tmp_path):
    example = tmp_path / "legal-agent"
    make_example(str(example))
    before = {path for path in tmp_path.rglob("*")}
    ws = tmp_path / "eval-sets" / "example"
    ok(cli("init", ws, "--pack", "vn-legal", "--label", "Legal agent example", env=ENV))
    shutil.copy(example / "plan.yaml", ws / "plan.yaml")
    for name, kind in (("status.csv", "status"), ("corpus_map.csv", "corpus_map"), ("lists.yaml", "lists")):
        ok(cli("inputs", ws, example / "inputs" / name, "--kind", kind, env=ENV))
    ok(cli("mine", ws, example / "traces" / "session-a.json", example / "traces" / "more.jsonl",
           *sorted((example / "traces" / "one-per-file").glob("*.json")), env=ENV))
    ok(cli("import", ws, example / "questions.csv", "--map", MAP, env=ENV))
    for path in (example / "cases").glob("*.yaml"):
        shutil.copy(path, ws / "cases" / path.name)
    ok(cli("build", ws, env=ENV))
    run = cli("check", ws, env=ENV)
    errors = {p["rule"] for p in json.loads((ws / "check.json").read_text())["problems"] if p["severity"] == "error"}
    assert run.returncode == 1 and errors == {"COV-below-min"}, run.stdout
    ok(cli("card", ws, env=ENV))
    assert (ws / "card.md").is_file()
    for path in ws.rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="ignore")
            assert not leaked(text), path
    opened = Workspace.open(ws)
    for ident, record in load_candidates(opened).items():
        assert not leaked(show(opened, ident)), ident
        for n in range(1, len(record.get("tools", [])) + 1):
            assert not leaked(show(opened, ident, part=f"tool-result:{n}")), (ident, n)
    created = {path for path in tmp_path.rglob("*")} - before
    assert all(path == ws or ws in path.parents or path == ws.parent for path in created)
    required = {ref for case in yaml.safe_load((example / "cases" / "qa.yaml").read_text(encoding="utf-8"))
                if case.get("origin") == "log" for ref in case["expected"].get("evidence", {}).get("required", [])}
    retrieved = {ref.split("@")[0] for record in load_candidates(opened).values() for ref in record.get("retrieved", [])}
    assert required and required <= retrieved, "the example's cases from traces require what no trace retrieved"


def test_example_status_table_can_back_every_negative_kind(tmp_path):
    make_example(str(tmp_path))
    with open(tmp_path / "inputs" / "status.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    starts: dict[str, str] = {}
    for row in rows:
        starts.setdefault(row["id"], row["effective_from"])          # a document's first version: when it began
    assert all(row["effective_to"] == starts[row["replaced_by"]] for row in rows if row["replaced_by"])
    as_of = str(yaml.safe_load((tmp_path / "plan.yaml").read_text(encoding="utf-8"))["as_of"])
    assert any(row["effective_from"] > as_of for row in rows), "no document a not_yet_in_force case can name"
    assert any(row["status"] == "repealed" and row["effective_to"] <= as_of for row in rows)


GOLDEN = Path(__file__).parent / "fixtures" / "example"
UPDATE = os.environ.get("UPDATE_GOLDEN") == "1"
FILL = Path(__file__).parent / "fill_sheets.py"
SET = Path("eval-sets") / "example"
FILLED = ("returned", "adjudicated")
EXPORTS = (("chat",), ("beir", "--level", "article"), ("langfuse",), ("rag-eval",))
# golden name: the file it pins, in the set (set.jsonl is build's, read before split).
GOLDENS = {"mined.jsonl": "candidates/mined.jsonl", "mine.md": "mine.md", "imported.jsonl": "candidates/imported.jsonl",
           "import.md": "import.md",
           **{f"release/{name}": f"release/v1/{name}" for name in (
               "chat/test.jsonl", "beir/article/queries.jsonl", "beir/article/qrels/test.tsv",
               "beir/article/forbidden.tsv", "langfuse/dataset.json", "langfuse/items.jsonl", "langfuse/items.csv",
               "rag-eval/train.json", "rag-eval/id_map.json")}}


def files_under(root: Path) -> set[Path]:
    return {path for path in root.rglob("*") if path.is_file()}


def walkthrough(root: Path) -> dict:
    """walkthrough.md's commands, run in `root` (the repository's root, as the walkthrough says) on a fresh example:
    {"ws", "check", "built" (build/set.jsonl as build wrote it), "before" (every path there before the first command)}."""
    example = root / "legal-agent"
    make_example(str(example))
    before = set(root.rglob("*"))
    ws = root / SET

    def run(*args):
        return ok(cli(*args, env=ENV, cwd=root))

    def fill(out):
        ok(subprocess.run([sys.executable, FILL, SET, out], capture_output=True, text=True, timeout=120, cwd=root,
                          check=False))
        return sorted((root / out).glob("*.xlsx"))

    run("init", SET, "--pack", "vn-legal", "--label", "Legal agent example")
    shutil.copy(example / "plan.yaml", ws / "plan.yaml")
    for name, kind in (("status.csv", "status"), ("corpus_map.csv", "corpus_map"), ("lists.yaml", "lists")):
        run("inputs", SET, example / "inputs" / name, "--kind", kind)
    run("mine", SET, example / "traces" / "session-a.json", example / "traces" / "more.jsonl",
        *sorted((example / "traces" / "one-per-file").glob("*.json")))
    run("import", SET, example / "questions.csv", "--map", MAP)
    for path in sorted((example / "cases").glob("*.yaml")):
        shutil.copy(path, ws / "cases" / path.name)
    run("build", SET)
    built = (ws / "build" / "set.jsonl").read_text(encoding="utf-8")
    run("split", SET)
    run("sheet", SET, "--task", "label", "--labellers", "L1,L2")
    run("sheet", SET, "--task", "confirm", "--labellers", "L1,L2")
    run("merge", SET, *fill(FILLED[0]))
    run("sheet", SET, "--task", "adjudicate", "--labellers", "L3")
    run("merge", SET, *fill(FILLED[1]))
    checked = cli("check", SET, env=ENV, cwd=root)
    run("card", SET)
    for args in EXPORTS:
        run("export", SET, "--format", *args)
    return {"ws": ws, "check": checked, "built": built, "before": before}


@pytest.fixture(scope="module")
def flow(tmp_path_factory):
    return walkthrough(tmp_path_factory.mktemp("flow"))


def golden(name: str, text: str) -> None:
    path = GOLDEN / name
    if UPDATE:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    assert path.is_file(), f"no golden {name}: write it with UPDATE_GOLDEN=1, then read it"
    assert text == path.read_text(encoding="utf-8"), name


def test_example_flow_reaches_the_gate(flow):
    ws, checked = flow["ws"], flow["check"]
    result = json.loads((ws / "check.json").read_text(encoding="utf-8"))
    assert checked.returncode == 0 and "check: 0 errors" in checked.stdout, checked.stdout[-2000:]
    assert not [p for p in result["problems"] if p["severity"] == "error"]
    assert "Gate: passed, κ on 3 pairs, no interval" in (ws / "card.md").read_text(encoding="utf-8").splitlines()
    release = ws / "release" / "v1"
    manifest = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
    assert all((release / path).is_file() for path in manifest["files"])
    train = json.loads((release / "rag-eval" / "train.json").read_text(encoding="utf-8"))
    assert train and all(type(row["id"]) is int for row in train)
    items = [json.loads(line) for line in (release / "langfuse" / "items.jsonl").read_text(encoding="utf-8").splitlines()]
    assert items and all(len(item["id"]) <= LANGFUSE_ID_MAX for item in items)
    qrels = (release / "beir" / "article" / "qrels" / "test.tsv").read_text(encoding="utf-8").splitlines()
    assert qrels[0] == "query-id\tcorpus-id\tscore" and len(qrels) > 1
    golden("set.jsonl", flow["built"])
    golden("label-L1-01.dump.txt", dump(ws / "sheets" / "issued" / "label-L1-01.xlsx") + "\n")
    for name, path in GOLDENS.items():
        golden(name, (ws / path).read_text(encoding="utf-8"))


def test_no_planted_value_anywhere(flow):
    ws = flow["ws"]
    for path in sorted(files_under(ws) | {p for out in FILLED for p in files_under(ws.parents[1] / out)}):
        texts = [path.read_text(encoding="utf-8", errors="ignore")]
        if path.suffix == ".xlsx":
            with zipfile.ZipFile(path) as book:
                texts = [book.read(part).decode("utf-8", errors="ignore") for part in book.namelist()]
        assert not [found for text in texts for found in leaked(text)], path
    opened = Workspace.open(ws)
    for ident, record in load_candidates(opened).items():
        assert not leaked(show(opened, ident)), ident
        for n in range(1, len(record.get("tools", [])) + 1):
            assert not leaked(show(opened, ident, part=f"tool-result:{n}")), (ident, n)
    for line in flow["built"].splitlines():
        case_id = json.loads(line)["case_id"]
        assert not leaked(show(opened, case_id)), case_id


def test_one_seed_gives_identical_bytes(flow, tmp_path):
    again = walkthrough(tmp_path)["ws"]
    first = {path.relative_to(flow["ws"]) for path in files_under(flow["ws"])}
    assert first == {path.relative_to(again) for path in files_under(again)}
    differ = [str(name) for name in sorted(first) if str(name) != "set.json"
              and (flow["ws"] / name).read_bytes() != (again / name).read_bytes()]
    assert not differ, differ


def test_nothing_written_outside_the_set(flow):
    ws = flow["ws"]
    root = ws.parents[1]
    made = set(root.rglob("*")) - flow["before"]
    allowed = (ws, *(root / out for out in FILLED))
    outside = [path for path in made if path != ws.parent and not any(path == folder or folder in path.parents
                                                                         for folder in allowed)]
    assert made and not outside, sorted(outside)
