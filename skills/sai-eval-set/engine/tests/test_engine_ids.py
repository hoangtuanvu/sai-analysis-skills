"""The engine's own ids are never masked or scanned: list, show, sample's stubs, build's output and check print and read
them whole. The example's candidate q-12e16206baea holds what the vn-legal plate pattern matches ("12e16206"), so it is
the case in point. Every question and trace is synthetic."""

import json
import os
import shutil

import pytest
import yaml
from sai_evalset.candidates import load_candidates, one_line, show
from sai_evalset.sample import _pool
from sai_evalset.workspace import Workspace

from tests.examples import main as make_example
from tests.traces import cli

ENV = {**os.environ, "SAI_TODAY": "2099-06-01"}
MAP = "question=Câu hỏi,answer=Trả lời,id=Mã,topic=Lĩnh vực,answered_by=Người trả lời,answered_on=Ngày trả lời"
PLATE_LIKE = "q-12e16206baea"          # its "12e16206" reads as a plate to the vn-legal masker


def ok(run):
    assert run.returncode == 0, run.stderr
    return run


@pytest.fixture(scope="module")
def sourced(tmp_path_factory):
    """The example's set with its inputs, traces and questions in, and no case drafted yet."""
    root = tmp_path_factory.mktemp("ids")
    example = root / "legal-agent"
    make_example(str(example))
    ws = root / "set"
    ok(cli("init", ws, "--pack", "vn-legal", "--label", "Legal agent example", env=ENV))
    shutil.copy(example / "plan.yaml", ws / "plan.yaml")
    for name, kind in (("status.csv", "status"), ("corpus_map.csv", "corpus_map"), ("lists.yaml", "lists")):
        ok(cli("inputs", ws, example / "inputs" / name, "--kind", kind, env=ENV))
    ok(cli("mine", ws, example / "traces" / "session-a.json", example / "traces" / "more.jsonl",
           *sorted((example / "traces" / "one-per-file").glob("*.json")), env=ENV))
    ok(cli("import", ws, example / "questions.csv", "--map", MAP, env=ENV))
    return example, ws


def copy_of(sourced, tmp_path):
    example, ws = sourced
    shutil.copytree(ws, tmp_path / "set")
    return example, tmp_path / "set"


def test_the_example_holds_a_plate_like_id(sourced):
    opened = Workspace.open(sourced[1])
    assert PLATE_LIKE in load_candidates(opened)
    assert opened.masker().find(PLATE_LIKE)                      # what the brief's agents hit: the id reads as a plate


def test_list_prints_the_id_whole(sourced):
    run = ok(cli("list", sourced[1], "--kind", "question", env=ENV))
    assert f"{PLATE_LIKE} question row=" in run.stdout and "q-<plate>" not in run.stdout
    opened = Workspace.open(sourced[1])
    assert one_line(load_candidates(opened)[PLATE_LIKE], opened.masker()).startswith(PLATE_LIKE + " ")


def test_show_prints_the_id_whole_and_takes_it_back(sourced):
    run = ok(cli("show", sourced[1], PLATE_LIKE, env=ENV))
    assert json.loads(run.stdout)["id"] == PLATE_LIKE


def test_a_sample_stub_names_the_id_whole(sourced, tmp_path):
    _, ws = copy_of(sourced, tmp_path)
    opened = Workspace.open(ws)
    target = next(t for t in opened.plan()[0].targets if t.id == "qa-test")
    ok(cli("sample", ws, "--cell", "qa-test", "--n", len(_pool(opened, target, [])), env=ENV))
    froms = {stub["from"] for stub in yaml.safe_load((ws / "cases" / "sampled-qa-test.yaml").read_text("utf-8"))}
    assert PLATE_LIKE in froms


def test_build_and_check_carry_the_id_of_an_inherited_turn_unflagged(sourced, tmp_path):
    """A conversation inheriting the qa case drawn from the plate-like candidate: its last turn's source is that id,
    which check must not read as personal data (PRV-detector), or the gate could never pass."""
    example, ws = copy_of(sourced, tmp_path)
    shutil.copy(example / "cases" / "qa.yaml", ws / "cases" / "qa.yaml")
    parent = next(case["case_id"] for case in yaml.safe_load((ws / "cases" / "qa.yaml").read_text("utf-8"))
                  if case.get("from") == PLATE_LIKE)
    talk = {"case_id": "conv-k2-0001", "kind": "conversation", "origin": "composed", "inherits": parent,
            "persona": "citizen", "domain": "traffic", "job": "ask",
            "input": {"mode": "replay", "turns": [{"n": 1, "user": {"text": "Chào bạn, tôi hỏi về giao thông."},
                                                   "assistant": {"text": "Bạn cứ hỏi."}}, {"n": 2}]}}
    (ws / "cases" / "talk.yaml").write_text(yaml.safe_dump([talk], allow_unicode=True, sort_keys=False), "utf-8")
    ok(cli("build", ws, env=ENV))
    built = [json.loads(line) for line in (ws / "build" / "set.jsonl").read_text("utf-8").splitlines()]
    asked = next(case for case in built if case["case_id"] == "conv-k2-0001")["input"]["turns"][-1]["user"]
    assert asked["source"] == PLATE_LIKE
    cli("check", ws, env=ENV)
    flagged = [p for p in json.loads((ws / "check.json").read_text("utf-8"))["problems"]
               if p["rule"].startswith("PRV-") and p["where"] in (parent, "conv-k2-0001")]
    assert flagged == []
    assert json.loads(show(Workspace.open(ws), "conv-k2-0001"))["input"]["turns"][-1]["user"]["source"] == PLATE_LIKE
