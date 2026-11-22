"""The legal-agent example's data, checked where it is made (tests/examples.py): the question set in two formats, the
one-trace-a-file harness, the corpus map, the negative cases, the seeded split and the experts fill_sheets.py plays.
Every person, law and trace in it is made up (…/2099)."""

import ast
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from sai_evalset.build import build
from sai_evalset.imports import answered_on
from sai_evalset.merge import merge
from sai_evalset.packs import get_pack
from sai_evalset.packs.vn_legal.negatives import EXPECTED, negative_problems
from sai_evalset.sheets import issue
from sai_evalset.tables import read_table
from sai_evalset.workspace import Workspace

from tests.examples import main as make_example
from tests.flows import ENV, mixed, split_set
from tests.legal import FILE_TOOLS
from tests.plans import plan_data
from tests.traces import cli

FILL = Path(__file__).parent / "fill_sheets.py"
VN = get_pack("vn-legal")
MAP = "question=Câu hỏi,answer=Trả lời,id=Mã,topic=Lĩnh vực,answered_by=Người trả lời,answered_on=Ngày trả lời"


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    folder = tmp_path_factory.mktemp("example") / "legal-agent"
    make_example(str(folder))
    return folder


def ok(run):
    assert run.returncode == 0, run.stderr
    return run


def example_set(tmp_path, example):
    """The walkthrough's first steps: init, inputs, mine, import, the plan and cases, build and split."""
    ws = tmp_path / "eval-sets" / "example"
    ok(cli("init", ws, "--pack", "vn-legal", "--label", "Legal agent example", env=ENV))
    shutil.copy(example / "plan.yaml", ws / "plan.yaml")
    for name, kind in (("status.csv", "status"), ("corpus_map.csv", "corpus_map"), ("lists.yaml", "lists")):
        ok(cli("inputs", ws, example / "inputs" / name, "--kind", kind, env=ENV))
    traces = [example / "traces" / "session-a.json", example / "traces" / "more.jsonl",
              *sorted((example / "traces" / "one-per-file").glob("*.json"))]
    ok(cli("mine", ws, *traces, env=ENV))
    ok(cli("import", ws, example / "questions.csv", "--map", MAP, env=ENV))
    for path in (example / "cases").glob("*.yaml"):
        shutil.copy(path, ws / "cases" / path.name)
    ok(cli("build", ws, env=ENV))
    ok(cli("split", ws, env=ENV))
    return Workspace.open(ws)


def test_questions_csv_and_xlsx_hold_the_same_40_rows(example):
    def rows(name):
        table = read_table(name, (example / name).read_bytes())
        return [{**cells, "Ngày trả lời": answered_on(cells["Ngày trả lời"])} for _, cells in table.rows]
    assert len(rows("questions.csv")) == 40 and rows("questions.csv") == rows("questions.xlsx")


def test_the_xlsx_holds_number_ids_and_date_cells(example):
    import openpyxl
    sheet = openpyxl.load_workbook(example / "questions.xlsx").active
    assert sheet.cell(2, 1).value == 1 and type(sheet.cell(2, 1).value) in (int, float)     # a number, as saved
    assert all(type(sheet.cell(row, 6).value).__name__ == "datetime" for row in range(2, 42))


def test_one_per_file_traces_are_five_sessions(example):
    files = sorted((example / "traces" / "one-per-file").glob("*.json"))
    traces = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    assert len(files) == 6 and all(isinstance(trace, dict) for trace in traces)
    assert len({trace["sessionId"] for trace in traces}) == 5
    text = "".join(path.read_text(encoding="utf-8") for path in files)
    assert all(f'"{tool}"' in text for tool in FILE_TOOLS)
    assert "<context>" in text and "[media attached" in text


def test_corpus_map_names_every_cited_article(example):
    with open(example / "inputs" / "corpus_map.csv", encoding="utf-8") as handle:
        refs = {line.split(",")[0] for line in handle.read().splitlines()[1:]}
    cited = {VN.cluster_key(ref) for _, cells in read_table("questions.csv", (example / "questions.csv").read_bytes()).rows
             for ref in VN.refs_in_text(cells["Trả lời"] or "")}
    articles = {key for key in cited if "#" in key}
    held = {line.split(",")[0] for line in (example / "inputs" / "status.csv").read_text(encoding="utf-8").splitlines()[1:]}
    assert len(articles) >= 10 and articles <= refs
    assert {key.split("#")[0] for key in cited} & held <= refs     # a law that exists has a row; the made-up one none
    assert {"src:user-docs:ket-luan-01", "src:user-docs:bao-cao-2099"} <= refs


def test_cases_cover_every_negative_kind_as_expected(example):
    cases = yaml.safe_load((example / "cases" / "qa.yaml").read_text(encoding="utf-8"))
    for kind in EXPECTED:
        mine = [case for case in cases if case.get("negative") == kind]
        assert mine, kind
        assert all(negative_problems(case, case["case_id"], severity="error") == [] for case in mine), kind
    assert any(case.get("documents") for case in cases)


def test_the_example_holds_conversations_and_a_variant(example):
    talks = yaml.safe_load((example / "cases" / "conversations.yaml").read_text(encoding="utf-8"))
    assert len(talks) == 3 and all(talk["inherits"] and len(talk["input"]["turns"]) == 5 for talk in talks)
    variants = yaml.safe_load((example / "cases" / "variants.yaml").read_text(encoding="utf-8"))
    assert [variant["slices"] for variant in variants] == [["colloquial"]]


def test_the_split_puts_two_behaviours_in_test_and_holdout(tmp_path, example):
    ws = example_set(tmp_path, example)
    protected = [case for case in build(ws, write=False).cases if case.get("split") in ("test", "holdout")]
    assert len({(case.get("expected") or {}).get("behavior") for case in protected if case["kind"] == "qa"}) >= 2
    talks = [case for case in protected if case["kind"] == "conversation" and case.get("split") == "test"]
    assert len(talks) >= 2, "conv-k5 needs two conversations in test"


def test_fill_sheets_is_standalone():
    tree = ast.parse(FILL.read_text(encoding="utf-8"))
    imported = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import)
                for alias in node.names}
    imported |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
    assert imported <= {"openpyxl", "datetime", "io", "json", "re", "sys", "zipfile", "pathlib", "__future__"}, imported


def test_fill_sheets_plays_two_disagreements(tmp_path):
    ws = split_set(tmp_path, mixed(6), splits={"dev": 0.0, "test": 1.0, "holdout": 0.0},
                   labelling={**plan_data()["labelling"], "double_share": 1.0})
    issue(Workspace.open(ws.root), task="label", labellers=["L1", "L2"])
    out = tmp_path / "returned"
    ok(subprocess.run([sys.executable, str(FILL), str(ws.root), str(out)], capture_output=True, text=True))
    merge(Workspace.open(ws.root), sorted(out.glob("*.xlsx")))
    disputed = sorted((case["case_id"], item) for case in build(Workspace.open(ws.root), write=False).cases
                      for item, label in (case.get("labels") or {}).items() if label.get("disputed"))
    assert sorted(item for _, item in disputed) == ["evidence", "premise"], disputed
