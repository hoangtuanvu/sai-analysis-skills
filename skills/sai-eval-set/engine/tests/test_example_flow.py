"""The skill's flow, end to end, on the synthetic legal-agent example, run as a user runs it.

init, then inputs, mine, import, build, check and card. check fails on coverage alone (no case is eligible before its
split and expert labels), the card is written, no planted value is in any file of the set, and nothing is written
outside it.
"""

import csv
import json
import os
import shutil

import yaml

from sai_evalset.candidates import load_candidates, show
from sai_evalset.workspace import Workspace

from tests.examples import main as make_example
from tests.legal import leaked
from tests.traces import cli

ENV = {**os.environ, "SAI_TODAY": "2099-06-01"}
MAP = ("question=Câu hỏi,answer=Trả lời,id=Mã,topic=Lĩnh vực,labeller=Người trả lời,answered_on=Ngày trả lời")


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
    ok(cli("inputs", ws, example / "inputs" / "status.csv", "--kind", "status", env=ENV))
    ok(cli("inputs", ws, example / "inputs" / "lists.yaml", "--kind", "lists", env=ENV))
    ok(cli("mine", ws, example / "traces" / "session-a.json", example / "traces" / "more.jsonl", env=ENV))
    ok(cli("import", ws, example / "questions.csv", "--map", MAP, env=ENV))
    shutil.copy(example / "cases" / "qa.yaml", ws / "cases" / "qa.yaml")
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
                for ref in case["expected"].get("evidence", {}).get("required", [])}
    retrieved = {ref.split("@")[0] for record in load_candidates(opened).values() for ref in record.get("retrieved", [])}
    assert required and required <= retrieved, "the example's cases require what its traces' search never returns"


def test_example_status_table_can_back_every_negative_kind(tmp_path):
    make_example(str(tmp_path))
    with open(tmp_path / "inputs" / "status.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    starts = {row["id"]: row["effective_from"] for row in rows}
    assert all(row["effective_to"] == starts[row["replaced_by"]] for row in rows if row["replaced_by"])
    as_of = str(yaml.safe_load((tmp_path / "plan.yaml").read_text(encoding="utf-8"))["as_of"])
    assert any(row["effective_from"] > as_of for row in rows), "no document a not_yet_in_force case can name"
    assert any(row["status"] == "repealed" and row["effective_to"] <= as_of for row in rows)
