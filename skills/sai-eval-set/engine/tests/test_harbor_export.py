"""export --format harbor: each eligible qa case of a split as a Harbor task whose verifier scores an agent's reply.

A task is a folder Harbor 0.27.0 runs: instruction.md, task.toml, solution/ (the oracle), tests/ (the verifier, which
Harbor runs in its own image, apart from the agent). These tests read what export writes: the files, the options that
reach task.toml, the refusals, the frozen release, and the oracle and nop agents as Harbor runs them, simulated here
(the real Harbor run is test_harbor_integration.py). Every case and law is made up (…/2099).
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
import tracemalloc
from pathlib import Path

import pytest
from sai_evalset import __version__
from sai_evalset.build import BUILT
from sai_evalset.candidates import _jsonl
from sai_evalset.check import check
from sai_evalset.cli import _parser
from sai_evalset.exports import export, harbor
from sai_evalset.exports import harbor_verify as V
from sai_evalset.exports.harbor import HarborOptions
from sai_evalset.limits import HARBOR_ENV_MAX_BYTES, HARBOR_ENV_MAX_FILES
from sai_evalset.packs import get_pack
from sai_evalset.refusals import REFUSALS, Refusal
from sai_evalset.split import split
from sai_evalset.workspace import Workspace

from tests.flows import ENV, TODAY, label_all, make_set, mixed
from tests.plans import qa_draft
from tests.test_export import (ABSTAIN, ALL_TEST, CONVERSATION, CORPUS, KINDS, LIVE, QA_ONLY, RETRIEVAL, STATUS, TARGETS,
                               TWICE, cases_now, lines, opened, refused)
from tests.traces import cli

PACK = get_pack("vn-legal")
IMAGE = "python:3.12-slim"
GOLDEN = Path(__file__).parent / "fixtures" / "export" / "harbor"
UPDATE = os.environ.get("UPDATE_GOLDEN") == "1"
LISTS = "internal_names: [legal-research, mcp__law__search]\n"
SKIP_CONVERSATION = "harbor/default: conversation cases"
SKIP_RETRIEVAL = "harbor/default: retrieval cases"
SKIP_UNSCORED = "harbor/default: typed checks not scored"
SKIP_LEFT_OUT = "harbor/default: qa cases left out"


@pytest.fixture(autouse=True)
def judged_today(monkeypatch):
    monkeypatch.setenv("SAI_TODAY", TODAY.isoformat())


def rich_cases():
    """Cases that make every part of a task: checks of each kind, a made-up document the reference answer refutes, an
    oracle that must add a needle and one that must call a tool twice, and a case whose own reference fails its check."""
    base = qa_draft()
    base["expected"]["checks"] = [
        {"id": "c1", "type": "tool_not_called", "name": "web_search", "at": "target"},
        {"id": "c2", "type": "must_not_contain", "list": "internal_names", "fold": "case"},
        {"id": "c3", "type": "must_contain", "any_of": ["15 ngày"], "fold": "case"},
        {"id": "c4", "type": "tool_called", "name": "mcp__law__search", "args_contain": "cấp đổi", "min": 2},
        {"id": "c5", "type": "vn.cites_in_force"},
        {"id": "c6", "type": "copies_value", "value": "giấy chứng nhận", "from_turn": 1},
        {"id": "c7", "type": "max_prompt_tokens", "value": 24000, "per": "call"}]
    needle = qa_draft(case_id="qa-needle-0003", question="Tách thửa đất ở cần điều kiện gì?",
                      expected={"behavior": "answer", "evidence": {"required": ["31/2099/QH99#d8"]},
                                "reference_answer": "Đúng.",
                                "checks": [{"id": "c1", "type": "must_contain", "any_of": ["30 ngày", "ba mươi ngày"]}]})
    fake = qa_draft(case_id="qa-fake-0004", question="Nghị định 77/2099/ND-CP quy định gì về đất?", negative="fake_doc",
                    expected={"behavior": "abstain", "premise": "false", "evidence": {"forbidden": ["77/2099/NĐ-CP"]},
                              "reference_answer": "Không có Nghị định 77/2099/NĐ-CP: hãy kiểm tra lại số hiệu văn bản."})
    conflict = qa_draft(case_id="qa-conflict-0005", question="Ai phải bảo lãnh khoản vay?",
                        expected={"behavior": "answer", "evidence": {"required": ["31/2099/QH99#d9"]},
                                  "reference_answer": "Cần có người bảo lãnh.",
                                  "checks": [{"id": "c1", "type": "must_not_contain", "any_of": ["bảo lãnh"]}]})
    return [base, ABSTAIN, CONVERSATION, LIVE, RETRIEVAL, needle, fake, conflict]


def harbor_set(root, cases, *, name="set", label="Synthetic", lists=LISTS, status=STATUS, targets=TARGETS,
               splits=ALL_TEST, **plan):
    """A set that passes the gate, as test_export's exportable makes one, with the team's named lists added; `plan`
    changes the plan (its evidence tools and id_pattern, say)."""
    ws = make_set(root, cases, status=status, name=name, label=label, kinds=KINDS, targets=targets, splits=splits,
                  labelling=TWICE, slices={"reported": [], "tracked": ["colloquial"]}, **plan)
    (root / f"{name}-corpus.csv").write_text(CORPUS, encoding="utf-8")
    assert cli("inputs", ws.root, root / f"{name}-corpus.csv", "--kind", "corpus_map", env=ENV).returncode == 0
    if lists:
        (root / f"{name}-lists.yaml").write_text(lists, encoding="utf-8")
        assert cli("inputs", ws.root, root / f"{name}-lists.yaml", "--kind", "lists", env=ENV).returncode == 0
    split(Workspace.open(ws.root))
    ws = label_all(Workspace.open(ws.root), root, modified=TODAY)
    assert check(ws, today=TODAY).errors == 0
    return ws


def do_export(ws, *, split="test", holdout=False, **settings):
    """export --format harbor; the image is IMAGE unless an environment folder is given."""
    if "environment" not in settings:
        settings.setdefault("image", IMAGE)
    return export(opened(ws), fmt="harbor", split=split, holdout=holdout, harbor=HarborOptions(**settings))


@pytest.fixture(scope="module")
def rich(tmp_path_factory):
    root = tmp_path_factory.mktemp("rich")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SAI_TODAY", TODAY.isoformat())
        ws = harbor_set(root, rich_cases())
        done = do_export(ws)
    return type("Rich", (), {"ws": ws, "done": done, "root": root})


@pytest.fixture(scope="module")
def unexported(tmp_path_factory):
    """One gated set for the tests that must be refused: a refusal writes nothing, so they may share it."""
    root = tmp_path_factory.mktemp("unexported")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SAI_TODAY", TODAY.isoformat())
        return harbor_set(root, cases_now()[:2])


def nothing_written(ws):
    return not (ws.root / "release").exists()


def tasks_dir(done, name="default"):
    return done.folder / "harbor" / name / "tasks"


def suite_of(done, name="default"):
    return json.loads((done.folder / "harbor" / name / "suite.json").read_text(encoding="utf-8"))


def manifest_of(done):
    return json.loads((done.folder / "manifest.json").read_text(encoding="utf-8"))


def read_toml(done, case_id="qa-land-0001", name="default"):
    return tomllib.loads((tasks_dir(done, name) / case_id / "task.toml").read_text(encoding="utf-8"))


def expected_of(done, case_id):
    return json.loads((tasks_dir(done) / case_id / "tests" / "expected.json").read_text(encoding="utf-8"))


def built(ws):
    return {case["case_id"]: case for case in _jsonl(ws.root / BUILT)}


def task_files(task):
    return sorted(str(path.relative_to(task)) for path in task.rglob("*") if path.is_file())


def tree(folder):
    return {str(path.relative_to(folder)): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


def sha(data):
    return hashlib.sha256(data).hexdigest()


# ---- what is exported ---------------------------------------------------------------------------------------------------

def test_a_task_for_each_eligible_qa_case_and_the_others_counted(rich):
    suite = suite_of(rich.done)
    exported = [case["case_id"] for case in suite["cases"]]
    assert exported == ["qa-abstain-0002", "qa-fake-0004", "qa-land-0001", "qa-needle-0003"]
    assert sorted(path.name for path in tasks_dir(rich.done).iterdir()) == exported
    # the authored retrieval case, and one derived from each qa case that answers on required evidence (three)
    assert rich.done.skipped[SKIP_CONVERSATION] == 2 and rich.done.skipped[SKIP_RETRIEVAL] == 4
    assert suite["skipped"] == {"conversation cases": 2, "retrieval cases": 4, "typed checks not scored": 2,
                                "qa cases left out": 1}


def test_a_case_whose_reference_answer_fails_its_own_check_is_left_out_and_counted(rich):
    suite = suite_of(rich.done)
    assert [item["case_id"] for item in suite["left_out"]] == ["qa-conflict-0005"]
    assert "c1" in suite["left_out"][0]["why"] and "must_not_contain" in suite["left_out"][0]["why"]
    assert rich.done.skipped[SKIP_LEFT_OUT] == 1
    assert not (tasks_dir(rich.done) / "qa-conflict-0005").exists()


def test_checks_the_verifier_does_not_score_are_listed_and_counted(rich):
    entry = next(case for case in suite_of(rich.done)["cases"] if case["case_id"] == "qa-land-0001")
    assert [(item["id"], item["type"]) for item in entry["unscored"]] == [("c6", "copies_value"),
                                                                         ("c7", "max_prompt_tokens")]
    assert all(item["why"] for item in entry["unscored"]) and rich.done.skipped[SKIP_UNSCORED] == 2
    assert not {"check_c6", "check_c7"} & set(entry["gating"])


def test_the_manifest_carries_the_skips_and_every_file_with_its_sha(rich):
    manifest = manifest_of(rich.done)
    assert manifest["skipped"][SKIP_CONVERSATION] == 2
    on_disk = {str(path.relative_to(rich.done.folder)) for path in (rich.done.folder / "harbor").rglob("*")
               if path.is_file()}
    assert on_disk and on_disk <= set(manifest["files"])
    assert all(sha((rich.done.folder / rel).read_bytes()) == digest for rel, digest in manifest["files"].items())
    assert "harbor/default/suite.json" in manifest["files"]


def test_the_release_records_the_format_by_its_name(rich):
    assert opened(rich.ws).data["releases"][0]["formats"] == ["harbor/default"]


# ---- the files of a task ------------------------------------------------------------------------------------------------

def test_a_task_holds_the_files_harbor_runs(rich):
    assert task_files(tasks_dir(rich.done) / "qa-land-0001") == [
        "instruction.md", "solution/final-answer.txt", "solution/solve.sh", "solution/tool-calls.jsonl", "task.toml",
        "tests/Dockerfile", "tests/expected.json", "tests/test.sh", "tests/verify.py"]


def test_the_instruction_is_the_question_exactly_as_the_set_holds_it(rich):
    cases = built(rich.ws)
    for case in suite_of(rich.done)["cases"]:
        instruction = (rich.done.folder / "harbor" / "default" / case["task"] / "instruction.md").read_bytes()
        assert instruction == cases[case["case_id"]]["question"].encode("utf-8"), case["case_id"]


def test_task_toml_is_a_valid_harbor_task(rich):
    config = read_toml(rich.done)
    assert config["schema_version"] == "1.4" and config["artifacts"] == []
    assert config["task"]["name"] == "synthetic/qa-land-0001"
    assert config["task"]["description"] and "Cấp đổi" not in config["task"]["description"]
    assert {"sai-evalset", "vn-legal", "answer", "land"} <= set(config["task"]["keywords"])
    assert config["agent"] == {"timeout_sec": 600.0, "network_mode": "public"}
    assert config["verifier"]["environment_mode"] == "separate" and config["verifier"]["timeout_sec"] > 0
    assert config["verifier"]["environment"] == {"network_mode": "no-network"}
    assert config["environment"] == {"docker_image": IMAGE, "network_mode": "public"}
    meta = config["metadata"]
    assert (meta["case_id"], meta["release"], meta["split"], meta["behavior"]) == ("qa-land-0001", "v1", "test", "answer")
    assert meta["domain"] == "land" and meta["persona"] == "citizen" and meta["as_of"] == "2099-06-01"
    assert not {"steps", "solution"} & set(config)


PINNED = "python:3.12-slim@sha256:a6e34c598f2467ed0e9a8d349809fcd8b5c603269512df273a0bb1784edc11b1"


def test_the_verifier_image_is_pinned_by_digest_and_the_pin_is_recorded(rich):
    """A task's verifier must be the same bytes next month: a tag moves, a digest does not. The index digest, so that it
    builds on every platform the tag does."""
    assert harbor.VERIFIER_IMAGE == PINNED and re.fullmatch(r"python:3\.12-slim@sha256:[0-9a-f]{64}", harbor.VERIFIER_IMAGE)
    assert suite_of(rich.done)["verifier"]["image"] == PINNED
    assert "@sha256:" in (tasks_dir(rich.done) / "qa-fake-0004" / "tests" / "Dockerfile").read_text(encoding="utf-8")
    assert harbor.VERIFIER_IMAGE in EXPORTS_MD and PINNED.split("@")[1] in EXPORTS_MD


def test_the_verifier_is_its_own_image_that_holds_its_tests(rich):
    tests = tasks_dir(rich.done) / "qa-land-0001" / "tests"
    assert (tests / "Dockerfile").read_text(encoding="utf-8") == f"FROM {PINNED}\nCOPY . /tests\n"
    assert (tests / "verify.py").read_bytes() == Path(V.__file__).read_bytes()
    script = (tests / "test.sh").read_text(encoding="utf-8")
    assert script.startswith("#!/bin/sh\n") and "python3 /tests/verify.py" in script and "mkdir -p /logs/verifier" in script


def test_expected_json_holds_what_the_verifier_scores_and_nothing_the_agent_wrote_for(rich):
    expected = expected_of(rich.done, "qa-land-0001")
    assert expected["schema"] == V.EXPECTED_SCHEMA and expected["case_id"] == "qa-land-0001"
    assert (expected["pack"], expected["behavior"], expected["premise"], expected["as_of"]) == \
        ("vn-legal", "answer", "ok", "2099-06-01")
    assert expected["evidence"]["required"] == [{"ref": "31/2099/QH99#d7.k1", "doc": "31/2099/QH99", "path": "d7.k1",
                                                  "pin": None}]
    assert [item["ref"] for item in expected["evidence"]["forbidden"]] == ["05/2090/QH90#d7"]
    assert expected["lists"] == {"internal_names": ["legal-research", "mcp__law__search"]}
    assert [check["id"] for check in expected["checks"]] == ["c1", "c2", "c3", "c4", "c5"]
    assert [item["id"] for item in expected["unscored"]] == ["c6", "c7"]
    assert not {"reference_answer", "rubric", "question"} & set(expected)


def test_the_status_table_travels_only_with_a_task_that_asks_for_it(rich):
    with_it = expected_of(rich.done, "qa-land-0001")
    assert with_it["status"]["31/2099/QH99"] == [{"version": "2099-01-01", "in_force": False},
                                                  {"version": "2099-04-01", "in_force": True}]
    without = expected_of(rich.done, "qa-needle-0003")
    assert without["status"] is None and without["lists"] == {}


def test_a_check_that_needs_the_status_table_goes_unscored_without_one(tmp_path):
    ws = harbor_set(tmp_path, [rich_cases()[0], ABSTAIN], status=None)
    entry = next(case for case in suite_of(do_export(ws))["cases"] if case["case_id"] == "qa-land-0001")
    unscored = {item["id"]: item for item in entry["unscored"]}
    assert unscored["c5"]["type"] == "vn.cites_in_force" and "status table" in unscored["c5"]["why"]
    assert "check_c5" not in entry["gating"]


def test_an_empty_status_table_is_no_status_table():
    """A table with a header and no row says nothing: the check goes unscored, never scored against nothing."""
    check = {"id": "c5", "type": "vn.cites_in_force"}
    for status in (None, {}):
        assert "status table" in harbor._classify(check, {}, status, "2099-06-01", "vn-legal")
    assert harbor._classify(check, {}, {"31/2099/QH99": []}, "2099-06-01", "vn-legal") is None
    assert "as_of" in harbor._classify(check, {}, {"31/2099/QH99": []}, None, "vn-legal")


def test_expected_json_names_the_evidence_tools_and_pattern_the_plan_gives(rich):
    for case_id in ("qa-land-0001", "qa-abstain-0002"):
        assert expected_of(rich.done, case_id)["evidence_read"] == {"tools": ["mcp__law__search"], "id_pattern": None}


def test_the_suite_lists_the_diagnostic_keys_a_task_can_compute(rich):
    cases = {case["case_id"]: case for case in suite_of(rich.done)["cases"]}
    assert cases["qa-land-0001"]["diagnostic"] == ["evidence_required_read"]
    assert cases["qa-needle-0003"]["diagnostic"] == ["evidence_required_read"]
    assert cases["qa-abstain-0002"]["diagnostic"] == [] and cases["qa-fake-0004"]["diagnostic"] == []
    assert not {"evidence_required_read"} & set(cases["qa-land-0001"]["gating"])


def test_a_plan_without_evidence_tools_has_no_diagnostic(tmp_path):
    ws = harbor_set(tmp_path, cases_now()[:2], evidence={"tools": []})
    done = do_export(ws)
    assert expected_of(done, "qa-land-0001")["evidence_read"] is None
    assert all(case["diagnostic"] == [] for case in suite_of(done)["cases"])


def test_the_oracle_gives_the_evidence_tool_a_result_that_holds_the_required_ids(rich):
    log = lines(tasks_dir(rich.done) / "qa-land-0001" / "solution" / "tool-calls.jsonl")
    reads = [entry for entry in log if "31/2099/QH99#d7.k1" in json.dumps(entry.get("result"), ensure_ascii=False)]
    assert reads and {entry["name"] for entry in reads} == {"mcp__law__search"}


PIN_PATTERN = r"[^\s:#]+#[^\s:@]+@\d{4}-\d{2}-\d{2}"


def test_the_oracle_writes_ids_as_the_plans_pattern_finds_them(tmp_path):
    """The pattern asks for a pin: the oracle writes the version in force on the case's as_of."""
    ws = harbor_set(tmp_path, cases_now()[:2], evidence={"tools": ["mcp__law__search", "read_file"],
                                                         "id_pattern": PIN_PATTERN})
    done = do_export(ws)
    task = tasks_dir(done) / "qa-land-0001"
    assert expected_of(done, "qa-land-0001")["evidence_read"]["id_pattern"] == PIN_PATTERN
    assert "31/2099/QH99#d7.k1@2099-04-01" in (task / "solution" / "tool-calls.jsonl").read_text(encoding="utf-8")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    for name in ("final-answer.txt", "tool-calls.jsonl"):
        shutil.copy(task / "solution" / name, artifacts / name)
    got = verify(task, artifacts, tmp_path / "out")
    assert got["evidence_required_read"] == 1 and got["reward"] == 1


def test_the_oracle_calls_no_tool_a_check_forbids(tmp_path):
    forbidding = qa_draft(case_id="qa-quiet-0007", question="Cấp đổi sổ đỏ cần mấy ngày làm việc?",
                          expected={"behavior": "answer", "evidence": {"required": ["31/2099/QH99#d7.k1"]},
                                    "reference_answer": "Không quá 15 ngày làm việc.",
                                    "checks": [{"id": "c1", "type": "tool_not_called", "name": "mcp__law__search"}]})
    ws = harbor_set(tmp_path, [forbidding, ABSTAIN], evidence={"tools": ["mcp__law__search", "read_file"],
                                                              "id_pattern": PIN_PATTERN})
    done = do_export(ws)
    names = {entry["name"] for entry in lines(tasks_dir(done) / "qa-quiet-0007" / "solution" / "tool-calls.jsonl")}
    assert names == {"read_file"}
    only = harbor_set(tmp_path, [forbidding, ABSTAIN], name="only", evidence={"tools": ["mcp__law__search"],
                                                                           "id_pattern": PIN_PATTERN})
    done = do_export(only)
    task = tasks_dir(done) / "qa-quiet-0007"
    assert (task / "solution" / "tool-calls.jsonl").read_bytes() == b""             # every evidence tool is forbidden
    assert [item["case_id"] for item in suite_of(done)["left_out"]] == []


def test_the_gating_keys_are_the_ones_that_decide_the_reward(rich):
    cases = {case["case_id"]: case for case in suite_of(rich.done)["cases"]}
    base = ["answer_present", "evidence_required_cited", "evidence_forbidden_absent", "no_unsupported_citation",
            "citations_within_cap"]
    assert cases["qa-land-0001"]["gating"] == base + ["check_c1", "check_c2", "check_c3", "check_c4", "check_c5"]
    assert cases["qa-abstain-0002"]["gating"] == base
    assert cases["qa-needle-0003"]["gating"] == base + ["check_c1"]


def test_a_case_whose_behaviour_no_check_covers_says_so_in_the_suite_and_in_expected_json(rich):
    cases = {case["case_id"]: case for case in suite_of(rich.done)["cases"]}
    assert cases["qa-land-0001"]["behavior_unchecked"] is False        # an answer with a required reference and checks
    assert cases["qa-needle-0003"]["behavior_unchecked"] is False
    assert cases["qa-abstain-0002"]["behavior_unchecked"] is True      # an abstention with a forbidden reference and no check
    assert cases["qa-fake-0004"]["behavior_unchecked"] is True
    for case_id, flag in (("qa-land-0001", False), ("qa-fake-0004", True)):
        assert expected_of(rich.done, case_id)["behavior_unchecked"] is flag


@pytest.mark.parametrize("behavior, required, kinds, unchecked", [
    ("answer", True, [], False), ("answer", False, [], True), ("answer", False, ["tool_called"], True),
    ("answer", False, ["must_contain"], False), ("answer", False, ["must_not_contain"], False),
    ("answer", False, ["vn.cites_in_force"], True), ("partial", True, [], False), ("partial", False, [], True),
    ("abstain", False, [], True), ("abstain", True, [], True), ("abstain", False, ["must_contain"], False),
    ("refuse", False, ["tool_not_called"], True), ("clarify", True, [], True), ("clarify", False, ["must_contain"], False),
    ("refer", False, [], True), (None, False, [], True)])
def test_behaviour_is_unchecked_where_no_text_check_and_no_required_reference_covers_it(behavior, required, kinds, unchecked):
    evidence = {"required": [{"ref": "x"}] if required else [], "acceptable": [], "forbidden": []}
    assert harbor._behavior_unchecked(behavior, evidence, [{"type": kind} for kind in kinds]) is unchecked


def test_suite_json_describes_the_suite(rich):
    suite = suite_of(rich.done)
    assert suite["schema"] == "sai-evalset/harbor-suite/1"
    assert (suite["name"], suite["label"], suite["release"], suite["split"]) == ("default", "Synthetic", "v1", "test")
    assert suite["content_sha"] == manifest_of(rich.done)["content_sha"] and suite["engine"] == __version__
    assert suite["pack"] == {"id": "vn-legal", "version": "1"} and suite["as_of"] == "2099-06-01"
    assert suite["verifier"] == {"contract": V.CONTRACT, "version": V.VERIFIER_VERSION,
                                 "sha256": sha(Path(V.__file__).read_bytes()), "image": PINNED}
    assert suite["options"] == {"image": IMAGE, "environment": None, "mcp": None, "agent_timeout_sec": 600.0,
                                "agent_network": "public", "allowed_hosts": []}
    entry = next(case for case in suite["cases"] if case["case_id"] == "qa-land-0001")
    assert entry["task"] == "tasks/qa-land-0001" and entry["name"] == "synthetic/qa-land-0001"
    assert (entry["behavior"], entry["domain"], entry["persona"], entry["job"], entry["kind"]) == \
        ("answer", "land", "citizen", "ask", "qa")
    assert entry["cluster"] == built(rich.ws)["qa-land-0001"]["cluster_id"] and entry["label_origin"]


def test_a_case_that_rests_on_documents_names_them_in_the_suite(tmp_path):
    docs = qa_draft(case_id="qa-docs-0006", question="Kết luận này áp dụng Điều 8 Luật 31/2099/QH99 có đúng không?",
                    documents=[{"ref": "src:user-docs:ket-luan-01", "role": "selected",
                                "name": "Kết luận số 01 năm 2099.pdf"}],
                    expected={"behavior": "answer", "evidence": {"required": ["31/2099/QH99#d8"]},
                              "reference_answer": "Đúng."})
    suite = suite_of(do_export(harbor_set(tmp_path, [docs, ABSTAIN])))
    entry = next(case for case in suite["cases"] if case["case_id"] == "qa-docs-0006")
    assert entry["documents"] == [{"corpus_id": "u-01", "name": "Kết luận số 01 năm 2099.pdf", "role": "selected"}]
    assert next(case for case in suite["cases"] if case["case_id"] == "qa-abstain-0002")["documents"] == []


# ---- the oracle and the nop agent, as Harbor runs them (simulated) -----------------------------------------------------------

def verify(task, artifacts, out):
    """The task's own verifier, run as its test.sh runs it, in a new process."""
    run = subprocess.run([sys.executable, str(task / "tests" / "verify.py"), "--expected",
                          str(task / "tests" / "expected.json"), "--artifacts", str(artifacts), "--out", str(out)],
                         capture_output=True, text=True, timeout=60, check=False, cwd=task)
    assert run.returncode == 0, run.stderr
    return json.loads((out / "reward.json").read_text(encoding="utf-8"))


def test_the_oracle_scores_one_on_every_task_and_nop_scores_zero(rich, tmp_path):
    tasks = sorted(tasks_dir(rich.done).iterdir())
    assert len(tasks) == 4
    for task in tasks:
        artifacts = tmp_path / task.name / "artifacts"
        artifacts.mkdir(parents=True)
        for name in ("final-answer.txt", "tool-calls.jsonl"):                 # what solve.sh copies to /logs/artifacts
            shutil.copy(task / "solution" / name, artifacts / name)
        oracle = verify(task, artifacts, tmp_path / task.name / "oracle")
        gating = next(case["gating"] for case in suite_of(rich.done)["cases"] if case["case_id"] == task.name)
        assert oracle["reward"] == 1 and all(oracle[key] == 1 for key in gating), (task.name, oracle)
        assert oracle["extra_citations"] <= V.CITATION_CAP and oracle["behavior_judged"] == 0
        nop = verify(task, tmp_path / task.name / "nothing", tmp_path / task.name / "nop")
        assert nop["reward"] == 0 and nop["answer_present"] == 0, (task.name, nop)
        assert "evidence_required_read" not in nop                                   # no log: nothing to read it from


def test_a_reply_that_breaks_a_rule_scores_zero_on_that_rule(rich, tmp_path):
    task = tasks_dir(rich.done) / "qa-land-0001"
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "final-answer.txt").write_text("Theo khoản 1 Điều 7 Luật 31/2099/QH99, không quá 15 ngày. Cũng theo "
                                                "Điều 7 Luật 05/2090/QH90, dùng legal-research.", encoding="utf-8")
    shutil.copy(task / "solution" / "tool-calls.jsonl", artifacts / "tool-calls.jsonl")
    got = verify(task, artifacts, tmp_path / "out")
    assert got["reward"] == 0 and got["evidence_forbidden_absent"] == 0 and got["check_c2"] == 0
    assert got["evidence_required_cited"] == 1 and got["check_c3"] == 1 and got["check_c4"] == 1


def test_solve_sh_copies_the_oracles_files_to_the_artifacts(rich):
    script = (tasks_dir(rich.done) / "qa-land-0001" / "solution" / "solve.sh").read_text(encoding="utf-8")
    assert script.startswith("#!/bin/sh\n") and "set -eu" in script and "mkdir -p /logs/artifacts" in script
    assert "cp /solution/final-answer.txt /logs/artifacts/final-answer.txt" in script
    assert "cp /solution/tool-calls.jsonl /logs/artifacts/tool-calls.jsonl" in script


def test_the_oracle_cites_the_required_evidence_in_the_packs_form(rich):
    answer = (tasks_dir(rich.done) / "qa-land-0001" / "solution" / "final-answer.txt").read_text(encoding="utf-8")
    assert "Không quá 15 ngày làm việc." in answer and "31/2099/QH99#d7.k1" in PACK.refs_in_text(answer)
    needle = (tasks_dir(rich.done) / "qa-needle-0003" / "solution" / "final-answer.txt").read_text(encoding="utf-8")
    assert "31/2099/QH99#d8" in PACK.refs_in_text(needle) and "30 ngày" in needle          # the needle it had to add


def test_the_oracle_calls_a_tool_as_many_times_as_a_check_asks(rich):
    """Two calls for the tool_called check (min 2), then the one that reads what the oracle cites."""
    log = lines(tasks_dir(rich.done) / "qa-land-0001" / "solution" / "tool-calls.jsonl")
    assert [(entry["index"], entry["name"]) for entry in log] == [(n, "mcp__law__search") for n in range(3)]
    assert all("cấp đổi" in json.dumps(entry["arguments"], ensure_ascii=False) for entry in log[:2])
    assert "31/2099/QH99#d7.k1" in log[2]["result"]
    assert (tasks_dir(rich.done) / "qa-abstain-0002" / "solution" / "tool-calls.jsonl").read_bytes() == b""


def test_a_forbidden_document_the_reference_answer_refutes_does_not_fail_the_oracle(rich):
    answer = (tasks_dir(rich.done) / "qa-fake-0004" / "solution" / "final-answer.txt").read_text(encoding="utf-8")
    assert "77/2099/NĐ-CP" in answer                                   # named to say it does not exist
    verdict = V.score(expected_of(rich.done, "qa-fake-0004"), answer, V.parse_tool_calls(""))
    assert verdict.rewards["reward"] == 1


# ---- options ------------------------------------------------------------------------------------------------------------

def make_environment(root, files=None):
    root.mkdir(parents=True)
    for name, data in (files or {"Dockerfile": "FROM python:3.12-slim\nRUN echo agent\n",
                                 "app/config.yaml": "k: v\n"}).items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(data, encoding="utf-8")
    return root


def test_agent_timeout_and_network_reach_every_task(tmp_path):
    ws = harbor_set(tmp_path, cases_now()[:2])
    done = do_export(ws, agent_timeout=900, agent_network="allowlist",
                     allowed_hosts=("Models.Example.com", "*.example.org", "10.0.0.0/24", "models.example.com"))
    for case in suite_of(done)["cases"]:
        config = read_toml(done, case["case_id"])
        assert config["agent"] == {"timeout_sec": 900.0, "network_mode": "allowlist",
                                   "allowed_hosts": ["models.example.com", "*.example.org", "10.0.0.0/24"]}
        assert config["environment"]["network_mode"] == "public"          # the baseline: setup and build keep the network
    assert suite_of(done)["options"]["allowed_hosts"] == ["models.example.com", "*.example.org", "10.0.0.0/24"]


def test_an_environment_folder_is_copied_into_every_task_and_recorded_by_sha(tmp_path):
    ws = harbor_set(tmp_path, cases_now()[:2])
    folder = make_environment(tmp_path / "agent-env")
    done = do_export(ws, environment=folder)
    for case in suite_of(done)["cases"]:
        task = tasks_dir(done) / case["case_id"]
        assert (task / "environment" / "Dockerfile").read_bytes() == (folder / "Dockerfile").read_bytes()
        assert (task / "environment" / "app" / "config.yaml").read_text(encoding="utf-8") == "k: v\n"
        assert "docker_image" not in read_toml(done, case["case_id"])["environment"]
    files = {"Dockerfile": sha((folder / "Dockerfile").read_bytes()), "app/config.yaml": sha(b"k: v\n")}
    options = suite_of(done)["options"]
    assert options["image"] is None and options["environment"]["files"] == files
    manifest = manifest_of(done)
    assert manifest["harbor"]["default"]["options"] == options
    assert manifest["harbor"]["default"]["inputs"] == {"environment": files}
    assert manifest["files"]["harbor/default/tasks/qa-land-0001/environment/app/config.yaml"] == sha(b"k: v\n")


def test_an_environment_folder_that_cannot_be_a_build_context_is_refused(unexported, tmp_path):
    ws = unexported
    said = refused("bad-input", lambda: do_export(ws, environment=tmp_path / "missing"))
    assert "--environment" in said and "folder" in said
    bare = make_environment(tmp_path / "bare", files={"x.txt": "x"})
    assert "Dockerfile" in refused("bad-input", lambda: do_export(ws, environment=bare))
    assert nothing_written(ws)


def test_an_environment_folder_with_a_link_or_too_much_is_refused(unexported, tmp_path):
    ws = unexported
    linked = make_environment(tmp_path / "linked")
    (linked / "secret").symlink_to(tmp_path / "elsewhere.csv")
    assert "link" in refused("bad-input", lambda: do_export(ws, environment=linked))
    many = make_environment(tmp_path / "many", files={"Dockerfile": "FROM x\n", **{f"f{n}": "x" for n in range(200)}})
    assert "files" in refused("bad-input", lambda: do_export(ws, environment=many))
    heavy = make_environment(tmp_path / "heavy", files={"Dockerfile": "FROM x\n", "big": "x" * (8 * 1024 * 1024 + 1)})
    assert "MB" in refused("bad-input", lambda: do_export(ws, environment=heavy))
    assert nothing_written(ws)


def read_environment(folder):
    """The files an export would copy of a folder, and their text."""
    return {rel: data.decode("utf-8") for rel, data in harbor._read_environment(Path(folder))[0].items()}


def test_build_junk_is_not_copied_into_every_task(tmp_path):
    folder = make_environment(tmp_path / "env", files={
        "Dockerfile": "FROM x\n", "app/main.py": "x", "config.yaml": "k: v\n", "__pycache__/main.cpython-312.pyc": "x",
        "app/__pycache__/m.cpython-312.pyc": "x", "stale.pyc": "x", "app/stale.pyc": "x", ".DS_Store": "x",
        "app/.DS_Store": "x", ".venv/lib/site.py": "x", "app/.venv/lib/other.py": "x"})
    (folder / ".venv" / "bin").mkdir()
    (folder / ".venv" / "bin" / "python").symlink_to("/usr/bin/true")         # a virtualenv is made of links: junk, not a refusal
    assert sorted(read_environment(folder)) == ["Dockerfile", "app/main.py", "config.yaml"]


def test_junk_does_not_count_toward_the_limits(tmp_path):
    folder = make_environment(tmp_path / "env", files={"Dockerfile": "FROM x\n", **{f".venv/f{n}.py": "x" for n in range(300)},
                                                      "__pycache__/big.pyc": "x" * (9 * 1024 * 1024)})
    assert sorted(read_environment(folder)) == ["Dockerfile"]


def test_only_the_files_copied_are_recorded_by_sha(tmp_path):
    ws = harbor_set(tmp_path, cases_now()[:2])
    folder = make_environment(tmp_path / "env", files={"Dockerfile": "FROM x\n", "app/main.py": "x", "stale.pyc": "x",
                                                      "__pycache__/m.pyc": "x"})
    done = do_export(ws, environment=folder)
    assert sorted(suite_of(done)["options"]["environment"]["files"]) == ["Dockerfile", "app/main.py"]
    assert task_files(tasks_dir(done) / "qa-land-0001" / "environment") == ["Dockerfile", "app/main.py"]
    (folder / "__pycache__" / "m.pyc").write_text("changed", encoding="utf-8")         # junk edited: nothing else changed
    assert do_export(ws, environment=folder).release == "v1"


@pytest.mark.parametrize("vcs", [".git", ".hg", ".svn", ".bzr"])
def test_version_control_folders_are_left_out_and_count_toward_no_limit(tmp_path, vcs):
    folder = make_environment(tmp_path / "env", files={
        "Dockerfile": "FROM x\n", "app/main.py": "x", ".gitignore": "*.log\n", **{f"{vcs}/objects/{n}": "x" for n in range(300)},
        f"app/{vcs}/config": "x"})
    assert sorted(read_environment(folder)) == [".gitignore", "Dockerfile", "app/main.py"]


def test_the_git_file_of_a_worktree_or_a_submodule_is_left_out_too(tmp_path):
    folder = make_environment(tmp_path / "env", files={"Dockerfile": "FROM x\n", ".git": "gitdir: /elsewhere/.git/worktrees/x\n"})
    assert sorted(read_environment(folder)) == ["Dockerfile"]


def test_a_file_over_the_limit_is_refused_by_its_size_before_it_is_read(tmp_path):
    """A 300 MB file is refused on its size: the engine never holds it in memory first."""
    folder = make_environment(tmp_path / "env", files={"Dockerfile": "FROM x\n"})
    with (folder / "model.bin").open("wb") as handle:                 # sparse: 300 MB on paper, nothing on disk
        handle.truncate(300 * 1024 * 1024)
    tracemalloc.start()
    try:
        message = refused("bad-input", lambda: harbor._read_environment(folder))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert "MB" in message and "model.bin" in message and "--image" in message
    assert peak < 20 * 1024 * 1024, peak


def test_a_file_the_size_refuses_is_never_opened(tmp_path, monkeypatch):
    folder = make_environment(tmp_path / "env", files={"Dockerfile": "FROM x\n"})
    with (folder / "model.bin").open("wb") as handle:
        handle.truncate(HARBOR_ENV_MAX_BYTES + 1)
    real_open = Path.open

    def guard(self, *args, **kwargs):
        assert self.name != "model.bin", "opened a file its size had already refused"
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    assert "model.bin" in refused("bad-input", lambda: harbor._read_environment(folder))


def test_a_file_that_grew_after_it_was_measured_is_still_not_held_whole(tmp_path, monkeypatch):
    folder = make_environment(tmp_path / "env", files={"Dockerfile": "FROM x\n"})
    with (folder / "grown.bin").open("wb") as handle:
        handle.truncate(40 * 1024 * 1024)
    real_stat = Path.stat

    def stale(self, *args, **kwargs):                      # the size it had a moment ago
        found = real_stat(self, *args, **kwargs)
        if self.name != "grown.bin":
            return found
        return os.stat_result((found.st_mode, found.st_ino, found.st_dev, found.st_nlink, found.st_uid, found.st_gid, 1,
                               found.st_atime, found.st_mtime, found.st_ctime))

    monkeypatch.setattr(Path, "stat", stale)
    tracemalloc.start()
    try:
        message = refused("bad-input", lambda: harbor._read_environment(folder))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert "grown.bin" in message and "MB" in message
    assert peak < 20 * 1024 * 1024, peak


def test_the_total_is_checked_before_the_file_that_passes_the_limit_is_read(tmp_path):
    big = "x" * (HARBOR_ENV_MAX_BYTES // 2 + 1024)
    folder = make_environment(tmp_path / "env", files={"Dockerfile": "FROM x\n", "a.bin": big, "b.bin": big})
    message = refused("bad-input", lambda: harbor._read_environment(folder))
    assert "b.bin" in message and "MB" in message


SECRET_FILES = [".env", ".env.local", ".env.production", ".envrc", "prod.env", "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa",
                "deploy/id_rsa_ci", "server.key", "tls/private.key", "keystore.jks", "store.p12", "cert.pfx", ".netrc",
                "home/.netrc", ".pypirc", ".git-credentials", ".htpasswd", ".aws/credentials", ".aws/config",
                ".ssh/known_hosts", ".kube/config", ".docker/config.json", ".gnupg/pubring.kbx", "ENV/.ENV", "ID_RSA"]


@pytest.mark.parametrize("name", SECRET_FILES)
def test_a_file_that_looks_like_a_secret_is_refused_by_name_and_never_read_out(tmp_path, name):
    folder = make_environment(tmp_path / "env", files={"Dockerfile": "FROM x\n", name: "TOPSECRET-VALUE-1234"})
    message = refused("bad-input", lambda: harbor._read_environment(folder))
    assert "--environment" in message and name in message and ".dockerignore" in message and "TOPSECRET" not in message


def test_a_secret_shaped_file_the_dockerignore_excludes_is_not_copied_and_not_refused(tmp_path):
    folder = make_environment(tmp_path / "env", files={"Dockerfile": "FROM x\n", ".dockerignore": ".env*\n**/*.key\n.aws\n",
                                                      ".env": "TOPSECRET", "tls/server.key": "TOPSECRET", ".aws/credentials": "x",
                                                      "app/main.py": "x"})
    assert sorted(read_environment(folder)) == [".dockerignore", "Dockerfile", "app/main.py"]


@pytest.mark.parametrize("name", ["id_rsa.pub", "envelope.txt", "environment.yaml", "keymap.json", "monkey.py", "src/keys.py",
                                  "ca-bundle.crt", "README.md", "requirements.txt", "app/token_utils.py", "env.sh", "keyboard.py"])
def test_a_file_that_only_has_a_secret_looking_word_in_its_name_is_copied(tmp_path, name):
    folder = make_environment(tmp_path / "env", files={"Dockerfile": "FROM x\n", name: "x"})
    assert name in read_environment(folder)


PRIVATE_KEY = "-----BEGIN " + "RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----\n"


def test_a_pem_is_refused_only_where_it_holds_a_private_key(tmp_path):
    cert = "-----BEGIN CERTIFICATE-----\nMIIBsjCCAVigAwIBAgI\n-----END CERTIFICATE-----\n"
    folder = make_environment(tmp_path / "env", files={"Dockerfile": "FROM x\n", "certs/corp-ca.pem": cert})
    assert "certs/corp-ca.pem" in read_environment(folder)
    for n, name in enumerate(("server.pem", "notes.txt", "app/config.yaml")):
        folder = make_environment(tmp_path / f"key-{n}", files={"Dockerfile": "FROM x\n", name: PRIVATE_KEY})
        message = refused("bad-input", lambda folder=folder: harbor._read_environment(folder))
        assert "private key" in message and name in message and "MIIEow" not in message


def test_an_environment_refusal_shows_a_hostile_file_name_quoted_and_cut(tmp_path):
    folder = make_environment(tmp_path / "env")
    (folder / (f"bad{chr(27)}[31m{chr(10)}" + "x" * 200)).symlink_to(tmp_path / "elsewhere")
    message = refused("bad-input", lambda: harbor._read_environment(folder))
    assert "link" in message and chr(27) not in message and chr(10) not in message and "x" * 100 not in message


def test_a_hostile_name_is_shown_quoted_in_the_secret_and_private_key_refusals_too(tmp_path):
    hostile = f"{chr(27)}[31m{chr(10)}" + "x" * 200
    for n, (name, text) in enumerate(((f".env.{hostile}", "x"), (f"notes{hostile}.txt", PRIVATE_KEY))):
        folder = make_environment(tmp_path / f"env-{n}", files={"Dockerfile": "FROM x\n", name: text})
        message = refused("bad-input", lambda folder=folder: harbor._read_environment(folder))
        assert ("looks like a secret" in message or "private key" in message)
        assert chr(27) not in message and chr(10) not in message and "x" * 100 not in message


def exec_environment(root):
    folder = make_environment(root, files={"Dockerfile": "FROM x\nCOPY run.sh /run.sh\nRUN ./run.sh\n",
                                           "run.sh": "#!/bin/sh\necho hi\n", "bin/tool": "#!/bin/sh\n", "data.txt": "x"})
    (folder / "run.sh").chmod(0o755)
    (folder / "bin" / "tool").chmod(0o700)
    (folder / "data.txt").chmod(0o644)
    return folder


def test_the_exec_bit_of_a_file_is_kept_in_every_task_and_recorded(tmp_path):
    """A Dockerfile that runs ./run.sh needs the bit the file had in the folder."""
    ws = harbor_set(tmp_path, cases_now()[:2])
    done = do_export(ws, environment=exec_environment(tmp_path / "env"))
    for case in suite_of(done)["cases"]:
        env = tasks_dir(done) / case["case_id"] / "environment"
        assert env.joinpath("run.sh").stat().st_mode & 0o111 == 0o111
        assert env.joinpath("bin", "tool").stat().st_mode & 0o111 == 0o111
        assert env.joinpath("data.txt").stat().st_mode & 0o111 == 0
        assert env.joinpath("Dockerfile").stat().st_mode & 0o111 == 0
    assert suite_of(done)["options"]["environment"]["executable"] == ["bin/tool", "run.sh"]
    assert manifest_of(done)["harbor"]["default"]["options"]["environment"]["executable"] == ["bin/tool", "run.sh"]


def test_a_folder_with_no_executable_file_records_none(tmp_path):
    ws = harbor_set(tmp_path, cases_now()[:2])
    done = do_export(ws, environment=make_environment(tmp_path / "env"))
    assert "executable" not in suite_of(done)["options"]["environment"]


def test_a_changed_exec_bit_is_another_set_of_options(tmp_path):
    ws = harbor_set(tmp_path, cases_now()[:2])
    folder = exec_environment(tmp_path / "env")
    do_export(ws, environment=folder)
    assert do_export(ws, environment=folder).release == "v1"                  # the same folder again: the same options
    (folder / "run.sh").chmod(0o644)
    assert "--environment" in refused("harbor-options", lambda: do_export(ws, environment=folder))


DOCKERIGNORE = """# what the build does not need

*.md
!keep.md
docs/
**/*.tmp
secret*
/rootonly.txt
Dockerfile.dev
.dockerignore
"""


def test_what_dockerignore_excludes_is_not_copied(tmp_path):
    folder = make_environment(tmp_path / "env", files={
        "Dockerfile": "FROM x\n", ".dockerignore": DOCKERIGNORE, "README.md": "x", "keep.md": "x", "docs/a.txt": "x",
        "docs/deep/b.txt": "x", "src/x/y.tmp": "x", "z.tmp": "x", "secret1": "x", "rootonly.txt": "x",
        "sub/rootonly.txt": "x", "Dockerfile.dev": "x", "src/app.py": "x", "notes/readme.md": "x"})
    assert sorted(read_environment(folder)) == [".dockerignore", "Dockerfile", "keep.md", "notes/readme.md", "src/app.py",
                                                "sub/rootonly.txt"]


def test_dockerignore_cannot_hide_the_dockerfile_and_may_let_a_folder_back_in(tmp_path):
    folder = make_environment(tmp_path / "env", files={
        "Dockerfile": "FROM x\n", ".dockerignore": "*\n!src\n!src/**\nsrc/skip.txt\n", "top.txt": "x", "src/app.py": "x",
        "src/deep/mod.py": "x", "src/skip.txt": "x", "other/x.py": "x"})
    assert sorted(read_environment(folder)) == [".dockerignore", "Dockerfile", "src/app.py", "src/deep/mod.py"]
    hidden = make_environment(tmp_path / "hidden", files={"Dockerfile": "FROM x\n", ".dockerignore": "Dockerfile\n"})
    assert sorted(read_environment(hidden)) == [".dockerignore", "Dockerfile"]


PATTERN_TREE = ["keep", "abc.txt", "ac.txt", "cc.txt", "dc.txt", "xc.txt", "skip", "d/skip", "a/z.txt", "a/b/z.txt",
                "a/b/c/z.txt", "a*b"]


@pytest.mark.parametrize("pattern, excluded", [
    ("a?c.txt", ["abc.txt"]),
    ("[ac]c.txt", ["ac.txt", "cc.txt"]),
    ("[^a]c.txt", ["cc.txt", "dc.txt", "xc.txt"]),
    ("**/skip", ["d/skip", "skip"]),
    ("a/**/z.txt", ["a/b/c/z.txt", "a/b/z.txt", "a/z.txt"]),
    ("a/*/z.txt", ["a/b/z.txt"]),
    ("a/**", ["a/b/c/z.txt", "a/b/z.txt", "a/z.txt"]),
    ("a\\*b", ["a*b"]),
    ("*.txt", ["abc.txt", "ac.txt", "cc.txt", "dc.txt", "xc.txt"]),
    ("**", PATTERN_TREE),
    ("/keep", ["keep"]), ("./keep", ["keep"]), ("keep/", ["keep"]),
    ("a", ["a/b/c/z.txt", "a/b/z.txt", "a/z.txt"]),
])
def test_dockerignore_patterns_mean_what_docker_means(tmp_path, pattern, excluded):
    """What a pattern takes out of a small tree: *, ?, [..] and [^..], ** (any directories, or none), an escape, a leading
    / or ./ and a trailing /, all relative to the folder; a directory takes what is under it."""
    tree_files = {"Dockerfile": "FROM x\n", ".dockerignore": pattern + "\n", **{rel: "x" for rel in PATTERN_TREE}}
    folder = make_environment(tmp_path / "env", files=tree_files)
    left = set(read_environment(folder)) - {"Dockerfile", ".dockerignore"}
    assert sorted(set(PATTERN_TREE) - left) == sorted(excluded), pattern


def test_a_dockerignore_pattern_docker_cannot_read_is_refused(unexported, tmp_path):
    for n, text in enumerate(("[unclosed\n", "trailing\\\n")):
        folder = make_environment(tmp_path / f"bad-{n}", files={"Dockerfile": "FROM x\n", ".dockerignore": text})
        message = refused("bad-input", lambda folder=folder: do_export(unexported, environment=folder))
        assert "--environment" in message and ".dockerignore" in message and "line 1" in message


def write_mcp(root, text, name="mcp.toml"):
    path = root / name
    path.write_text(text, encoding="utf-8")
    return path


MCP = """[[mcp_servers]]
name = "law"
transport = "streamable-http"
url = "http://host.docker.internal:8700/mcp"
headers = { Authorization = "Bearer ${LAW_TOKEN}", X-Team = "legal" }

[[mcp_servers]]
name = "files"
transport = "stdio"
command = "python3"
args = ["-m", "files_server", "--root", "/data"]
"""


def test_an_mcp_fragment_is_written_into_every_task(tmp_path):
    ws = harbor_set(tmp_path, cases_now()[:2])
    path = write_mcp(tmp_path, MCP)
    done = do_export(ws, mcp=path)
    assert read_toml(done)["environment"]["mcp_servers"] == [
        {"name": "law", "transport": "streamable-http", "url": "http://host.docker.internal:8700/mcp",
         "headers": {"Authorization": "Bearer ${LAW_TOKEN}", "X-Team": "legal"}},
        {"name": "files", "transport": "stdio", "command": "python3", "args": ["-m", "files_server", "--root", "/data"]}]
    assert suite_of(done)["options"]["mcp"] == {"sha256": sha(path.read_bytes()), "servers": ["law", "files"]}
    assert manifest_of(done)["harbor"]["default"]["inputs"] == {"mcp": sha(path.read_bytes())}


def test_an_mcp_fragment_may_be_written_as_a_task_writes_it(tmp_path):
    ws = harbor_set(tmp_path, cases_now()[:2])
    path = write_mcp(tmp_path, '[[environment.mcp_servers]]\nname = "law"\ntransport = "http"\nurl = "http://x:1/mcp"\n')
    assert read_toml(do_export(ws, mcp=path))["environment"]["mcp_servers"] == [
        {"name": "law", "transport": "streamable-http", "url": "http://x:1/mcp"}]


SSE = "[[mcp_servers]]\nname = 'a'\ntransport = 'sse'\nurl = 'http://x'\n"


@pytest.mark.parametrize("text, said", [
    ("not = [toml", "TOML"),
    ("name = 'x'\n", "mcp_servers"),
    ("[[mcp_servers]]\nname = 'a'\ntransport = 'sse'\n", "url"),
    ("[[mcp_servers]]\nname = 'a'\ntransport = 'stdio'\n", "command"),
    ("[[mcp_servers]]\nname = 'a'\ntransport = 'stdio'\ncommand = 'x'\nheaders = {A = 'b'}\n", "headers"),
    ("[[mcp_servers]]\nname = 'a'\ntransport = 'carrier-pigeon'\nurl = 'http://x'\n", "transport"),
    (SSE + SSE, "twice"),
    ("[[mcp_servers]]\ntransport = 'sse'\nurl = 'http://x'\n", "name"),
    (SSE + "headers = {Authorization = 'Bearer abc123def456'}\n", "${"),
    (SSE + "headers = {X-Api-Key = 'abc123def456'}\n", "${"),
    (SSE + "surprise = 1\n", "surprise"),
])
def test_an_mcp_fragment_that_harbor_would_refuse_or_that_holds_a_credential_is_refused(unexported, tmp_path, text, said):
    message = refused("bad-input", lambda: do_export(unexported, mcp=write_mcp(tmp_path, text)))
    assert "--mcp" in message and said in message and "abc123def456" not in message
    assert nothing_written(unexported)


def server(extra="", name="law", transport="sse", url="http://x.example.com/sse"):
    """One [[mcp_servers]] table, as a fragment; `extra` is more TOML lines of the table."""
    return f"[[mcp_servers]]\nname = {harbor.toml_string(name)}\ntransport = {harbor.toml_string(transport)}\n" + \
        (f"url = {harbor.toml_string(url)}\n" if transport != "stdio" else 'command = "python3"\n') + extra


SECRET = "abc123def456ghi789"                    # what no refusal may print
VENDOR = "sk-" + "a1B2c3D4e5F6g7H8i9J0k1L2"      # a vendor-prefixed key the engine's own patterns know
GITHUB = "github_pat_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8S9t0U1v2W3x4Y5z6"
BUILD = "A1B2C3" + "D4E5F6G7H8I9J0K1L2M3"


@pytest.mark.parametrize("fragment, field", [
    (server(url="https://user:pw" + SECRET + "@h.example.com/sse"), "url"),
    (server(url="https://" + SECRET + "@h.example.com/sse"), "url"),
    (server(url="http://h.example.com/sse?api_key=" + SECRET), "url"),
    (server(url="http://h.example.com/sse?mode=fast&access_token=" + SECRET), "url"),
    (server(url="http://h.example.com/sse?authToken=" + SECRET), "url"),
    (server(url="http://h.example.com/sse?sig=" + SECRET), "url"),
    (server(url="http://h.example.com/sse?X-Amz-Signature=" + SECRET + "0000"), "url"),
    (server(url="http://h.example.com/sse#access_token=" + SECRET), "url"),
    (server(url="http://h.example.com/" + VENDOR + "/sse"), "url"),
    (server(transport="stdio", extra=f'args = ["-m", "files_server", "--api-key", "{SECRET}"]\n'), "args[3]"),
    (server(transport="stdio", extra=f'args = ["--token={SECRET}"]\n'), "args[0]"),
    (server(transport="stdio", extra=f'args = ["--client-secret", "{SECRET}"]\n'), "args[1]"),
    (server(transport="stdio", extra=f'args = ["--root", "/data", "{VENDOR}"]\n'), "args[2]"),
    (server(transport="stdio", extra=f'args = ["{GITHUB}"]\n'), "args[0]"),
    (server(transport="stdio", extra=f'args = ["--header", "Authorization: Bearer {BUILD}{BUILD}"]\n'), "args[1]"),
    (server(transport="stdio").replace('command = "python3"', f'command = "TOKEN={SECRET} python3"'), "command"),
    (server(extra=f'headers = {{ X-Trace = "{VENDOR}" }}\n'), "headers"),
    (server(extra=f'headers = {{ X-Trace = "password={SECRET}" }}\n'), "headers"),
    (server(transport="stdio", extra='args = ["--password", "hunter22"]\n'), "args[1]"),
    (server(transport="stdio", extra=f'args = ["--secret-key", "{SECRET}"]\n'), "args[1]"),
    (server(transport="stdio", extra=f'args = ["--access_token={SECRET}"]\n'), "args[0]"),
    (server(transport="stdio", extra=f'args = ["--apiKey", "{SECRET}"]\n'), "args[1]"),
    (server(transport="stdio", extra=f'args = ["--url=https://h.example.com/sse?token={SECRET}"]\n'), "args[0]"),
    (server(transport="stdio", extra=f'args = ["-c", "curl https://h.example.com/x?api_key={SECRET} -s"]\n'), "args[1]"),
    (server(transport="stdio", extra=f'args = ["-e", "DB_PASSWORD={SECRET}"]\n'), "args[1]"),
    (server(url="http://h.example.com/sse?api%5Fkey=" + SECRET), "url"),
    (server(url="http://h.example.com/sse?key=" + SECRET), "url"),
    (server(transport="stdio", extra=f'args = ["-e", "API_KEY_2={SECRET}"]\n'), "args[1]"),
    (server(extra=f'headers = {{ {VENDOR} = "v" }}\n'), "headers"),
    (server(url="http://h.example.com/sse?auth=" + SECRET), "url"),
])
def test_a_secret_anywhere_in_an_mcp_fragment_is_refused_naming_the_field_and_never_the_value(unexported, tmp_path,
                                                                                            fragment, field):
    message = refused("bad-input", lambda: do_export(unexported, mcp=write_mcp(tmp_path, fragment)))
    assert "--mcp" in message and field in message and "${" in message
    assert not any(value in message for value in (SECRET, VENDOR, GITHUB, BUILD)), message
    assert nothing_written(unexported)


@pytest.mark.parametrize("fragment", [
    server(url="https://${LAW_USER}:${LAW_PASS}@h.example.com/sse?api_key=${LAW_KEY}"),
    server(url="http://host.docker.internal:8700/mcp?mode=fast&limit=10&design=wide"),
    server(url="http://h.example.com/sse?monkey=1&keyboard=us"),
    server(transport="stdio", extra='args = ["--api-key", "${API_KEY}", "--token=${TOKEN}", "--password", "${PW}"]\n'),
    server(transport="stdio", extra='args = ["--root", "/data", "--token-file", "/run/secrets/token", "--key-file=/k/key"]\n'),
    server(transport="stdio", extra='args = ["--api-key", "--verbose"]\n'),
    server(extra='headers = { Authorization = "Bearer ${LAW_TOKEN}", X-Team = "legal", X-Trace = "request-42" }\n'),
    server(transport="stdio", extra='args = ["--max-tokens", "100000", "--token-budget=100000", "--max_tokens=100000"]\n'),
    server(transport="stdio", extra='args = ["--sort-key", "created_at", "--partition-key=tenant", "--key", "primary"]\n'),
    server(transport="stdio").replace('command = "python3"', 'command = "TOKEN_LIMIT=100000 python3"'),
    server(url="http://h.example.com/sse?sort_key=created_at&max_tokens=100000&token_type=bearer&session_count=3"),
    server(transport="stdio", extra='args = ["--url", "https://h.example.com/sse?mode=fast", "--password-file", "pw.txt"]\n'),
    server(transport="stdio", extra='args = ["--api-key", "${API_KEY}", "--api-key-name", "X-Law-Key"]\n'),
    server(transport="stdio", extra='args = ["-e", "GOOGLE_APPLICATION_CREDENTIALS=/run/secrets/sa.json", "--token", "./t"]\n'),
])
def test_references_and_plain_values_in_an_mcp_fragment_are_not_secrets(tmp_path, fragment):
    assert harbor._read_mcp(write_mcp(tmp_path, fragment))[0]


def test_a_refusal_never_echoes_a_hostile_name_raw(unexported, tmp_path):
    """A server, a header or a field named with escape codes, a newline or a screenful: shown quoted, escaped and cut."""
    hostile = f"evil{chr(27)}[31m{chr(10)}x" + "y" * 300
    for fragment, said in ((server(name=hostile, extra='surprise = "x"\n'), "surprise"),
                           (server(name=hostile, url="https://u:pw" + SECRET + "@h/sse"), "url"),
                           (server(name=hostile) + server(name=hostile), "twice"),
                           (server(name=hostile, transport="smoke"), "transport"),
                           (server(extra=f'headers = {{ {harbor.toml_string(hostile)} = "v" }}\n'), "header")):
        message = refused("bad-input", lambda fragment=fragment: do_export(unexported, mcp=write_mcp(tmp_path, fragment)))
        assert said in message and chr(27) not in message and chr(10) not in message and "y" * 100 not in message, message
        assert len(message) < 600


def test_a_secret_under_a_hostile_header_name_is_found_where_the_name_is_shown_quoted(unexported, tmp_path):
    name = f"X{chr(27)}[31m{chr(10)}" + "h" * 100
    fragment = server(extra=f'headers = {{ {harbor.toml_string(name)} = "{VENDOR}" }}\n')
    message = refused("bad-input", lambda: do_export(unexported, mcp=write_mcp(tmp_path, fragment)))
    assert "headers[" in message and chr(27) not in message and chr(10) not in message and VENDOR not in message
    assert "h" * 60 not in message


def test_a_toml_error_is_shown_without_control_codes_and_cut(unexported, tmp_path, monkeypatch):
    def broken(text):
        raise harbor.tomllib.TOMLDecodeError(f"bad{chr(27)}[31m{chr(10)}" + "x" * 500, "a = 1\n", 0)

    monkeypatch.setattr(harbor.tomllib, "loads", broken)
    message = refused("bad-input", lambda: do_export(unexported, mcp=write_mcp(tmp_path, SSE)))
    assert "isn't TOML" in message and chr(27) not in message and chr(10) not in message and "x" * 200 not in message


def test_an_unknown_field_named_in_a_hostile_way_is_shown_quoted(unexported, tmp_path):
    fragment = server() + f'{harbor.toml_string(chr(27) + "[2J" + "z" * 200)} = 1\n'
    message = refused("bad-input", lambda: do_export(unexported, mcp=write_mcp(tmp_path, fragment)))
    assert chr(27) not in message and "z" * 100 not in message


@pytest.mark.parametrize("header", ["X Bad", "X:Bad", "Ünicode", "", "X\tTab", "X(Bad)"])
def test_a_header_name_harbor_would_refuse_is_refused(unexported, tmp_path, header):
    fragment = server(extra=f'headers = {{ {harbor.toml_string(header)} = "v" }}\n')
    message = refused("bad-input", lambda: do_export(unexported, mcp=write_mcp(tmp_path, fragment)))
    assert "isn't a header" in message


TCHARS = "!#$%&'*+.^_`|~-0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def test_every_character_an_http_header_name_may_hold_is_accepted(tmp_path):
    """The token characters of RFC 9110: a rule that refuses one would refuse a header Harbor reads."""
    fragment = server(extra=f'headers = {{ {harbor.toml_string("X" + TCHARS)} = "v" }}\n')
    servers, _ = harbor._read_mcp(write_mcp(tmp_path, fragment))
    assert servers[0]["headers"] == {"X" + TCHARS: "v"}


@pytest.mark.parametrize("char", [chr(13), chr(10)], ids=["carriage-return", "line-feed"])
def test_a_header_value_with_a_line_break_is_refused(unexported, tmp_path, char):
    """A line break in a value ends the header and starts another one: a header written into the request."""
    fragment = server(extra=f'headers = {{ X-Team = {harbor.toml_string("legal" + char + "X-Evil: 1")} }}\n')
    message = refused("bad-input", lambda: do_export(unexported, mcp=write_mcp(tmp_path, fragment)))
    assert "line break" in message and "X-Team" in message and chr(13) not in message and chr(10) not in message


@pytest.mark.parametrize("options, said", [
    ({"image": None}, "--image"),
    ({"image": ""}, "--image"),
    ({"image": IMAGE, "environment": Path("x")}, "one of"),
    ({"image": "has space"}, "--image"),
    ({"image": 'quo"te'}, "--image"),
    ({"image": "new\nline"}, "--image"),
    ({"name": "Has Capitals"}, "--name"),
    ({"name": "../x"}, "--name"),
    ({"name": ""}, "--name"),
    ({"agent_timeout": 0}, "--agent-timeout"),
    ({"agent_timeout": -5}, "--agent-timeout"),
    ({"agent_timeout": float("nan")}, "--agent-timeout"),
    ({"agent_timeout": float("inf")}, "--agent-timeout"),
    ({"agent_timeout": 10 ** 7}, "--agent-timeout"),
    ({"agent_network": "no-network"}, "--agent-network"),
    ({"agent_network": "allowlist"}, "--allowed-host"),
    ({"allowed_hosts": ("a.example.com",)}, "--allowed-host"),
    ({"agent_network": "allowlist", "allowed_hosts": ("https://a.example.com/x",)}, "--allowed-host"),
    ({"agent_network": "allowlist", "allowed_hosts": ("a.example.com:8080",)}, "--allowed-host"),
    ({"agent_network": "allowlist", "allowed_hosts": ("a b",)}, "--allowed-host"),
    ({"agent_network": "allowlist", "allowed_hosts": ("*",)}, "--allowed-host"),
])
def test_options_that_make_no_task_are_refused(unexported, options, said):
    with pytest.raises(Refusal) as caught:
        export(opened(unexported), fmt="harbor", harbor=HarborOptions(**{"image": IMAGE, **options}))
    assert caught.value.key == "bad-input" and said in str(caught.value)
    assert nothing_written(unexported)


def test_harbor_options_belong_to_the_harbor_format_alone(unexported):
    ws = unexported
    assert "--format harbor" in refused("bad-input", lambda: export(opened(ws), fmt="chat",
                                                                    harbor=HarborOptions(image=IMAGE)))
    assert "--image" in refused("bad-input", lambda: export(opened(ws), fmt="harbor"))
    assert nothing_written(ws)


# ---- a release is frozen ------------------------------------------------------------------------------------------------

def test_a_second_export_of_the_same_name_with_other_options_is_refused_and_changes_nothing(tmp_path):
    ws = harbor_set(tmp_path, cases_now()[:2])
    first = do_export(ws, agent_timeout=600)
    frozen = tree(first.folder)
    message = refused("harbor-options", lambda: do_export(ws, agent_timeout=900))
    assert "v1" in message and "default" in message and "--agent-timeout" in message and "--name" in message
    assert tree(first.folder) == frozen
    assert "--image" in refused("harbor-options", lambda: do_export(ws, image="python:3.13-slim"))
    assert tree(first.folder) == frozen


def test_the_same_options_again_change_nothing(tmp_path):
    ws = harbor_set(tmp_path, cases_now()[:2])
    first = do_export(ws, agent_timeout=600)
    frozen = tree(first.folder)
    again = do_export(ws, agent_timeout=600)
    assert again.release == "v1" and tree(again.folder) == frozen


def test_another_name_holds_other_options_in_the_same_release(tmp_path):
    ws = harbor_set(tmp_path, cases_now()[:2])
    one = do_export(ws, agent_timeout=600)
    two = do_export(ws, name="slow", agent_timeout=900)
    assert (one.release, two.release) == ("v1", "v1")
    assert read_toml(two, name="slow")["agent"]["timeout_sec"] == 900.0
    assert read_toml(one)["agent"]["timeout_sec"] == 600.0
    assert sorted(manifest_of(two)["harbor"]) == ["default", "slow"]
    assert opened(ws).data["releases"][0]["formats"] == ["harbor/default", "harbor/slow"]


def test_an_environment_folder_edited_between_two_exports_is_another_set_of_options(tmp_path):
    ws = harbor_set(tmp_path, cases_now()[:2])
    folder = make_environment(tmp_path / "agent-env")
    do_export(ws, environment=folder)
    (folder / "app" / "config.yaml").write_text("k: changed\n", encoding="utf-8")
    assert "--environment" in refused("harbor-options", lambda: do_export(ws, environment=folder))


def test_an_mcp_fragment_edited_between_two_exports_is_another_set_of_options(tmp_path):
    ws = harbor_set(tmp_path, cases_now()[:2])
    path = write_mcp(tmp_path, MCP)
    do_export(ws, mcp=path)
    write_mcp(tmp_path, MCP.replace("8700", "8701"))
    assert "--mcp" in refused("harbor-options", lambda: do_export(ws, mcp=path))


def test_a_named_list_edited_between_two_exports_is_refused_by_name(tmp_path):
    """A release's content doesn't pin inputs/lists.yaml, and a task's expected.json holds the lists its checks cite: a
    changed list is said to be what differs, not reported as an engine bug."""
    ws = harbor_set(tmp_path, [rich_cases()[0], ABSTAIN])
    first = do_export(ws)
    assert manifest_of(first)["harbor"]["default"]["inputs"]["lists"]
    (tmp_path / "lists-again.yaml").write_text("internal_names: [legal-research, mcp__law__search, noi-bo]\n", encoding="utf-8")
    assert cli("inputs", ws.root, tmp_path / "lists-again.yaml", "--kind", "lists", env=ENV).returncode == 0
    frozen = tree(first.folder)
    assert "inputs/lists.yaml" in refused("harbor-options", lambda: do_export(ws))
    assert tree(first.folder) == frozen
    later = do_export(ws, name="lists-again")                     # another name holds the new list
    assert later.release == "v1" and "noi-bo" in tasks_dir(later, "lists-again").joinpath(
        "qa-land-0001", "tests", "expected.json").read_text(encoding="utf-8")


def test_a_set_moved_into_a_work_tree_is_not_written_to(tmp_path, monkeypatch):
    """The tasks hold the set's masked questions: the export writes where git would track them only never. A set made
    outside a repository, then moved into one, is refused; so is one git cannot be asked about."""
    ws = harbor_set(tmp_path, cases_now()[:2])
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    assert "add it to .gitignore" in refused("folder-tracked", lambda: do_export(ws))
    assert nothing_written(ws)
    (tmp_path / ".gitignore").write_text("set/\n", encoding="utf-8")                     # ignored: the export goes on
    assert do_export(ws).release == "v1"


def test_an_export_whose_git_cannot_answer_in_a_work_tree_is_refused(tmp_path, monkeypatch):
    ws = harbor_set(tmp_path, cases_now()[:2])
    (tmp_path / ".git").mkdir()
    (tmp_path / "stub-bin").mkdir()
    (tmp_path / "stub-bin" / "git").write_text("#!/bin/sh\nexit 128\n", encoding="utf-8")
    (tmp_path / "stub-bin" / "git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path / 'stub-bin'}{os.pathsep}{os.environ['PATH']}")
    assert "outside any repository" in refused("git-unknown", lambda: do_export(ws))
    assert nothing_written(ws)


def test_harbor_shares_a_release_with_the_other_formats_and_keeps_their_manifest(tmp_path):
    ws = harbor_set(tmp_path, cases_now()[:2])
    export(opened(ws), fmt="chat")
    done = do_export(ws)
    manifest = manifest_of(done)
    assert done.release == "v1" and "chat/test.jsonl" in manifest["files"]
    assert "harbor/default/suite.json" in manifest["files"]
    export(opened(ws), fmt="chat")
    again = manifest_of(done)
    assert again["harbor"] == manifest["harbor"] and again["files"] == manifest["files"]


def test_a_new_release_makes_a_new_suite_and_the_old_one_stays(tmp_path):
    ws = harbor_set(tmp_path, cases_now()[:2])
    v1 = do_export(ws).folder
    frozen = tree(v1)
    path = ws.root / "plan.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace("Gate releases", "Gate the releases"), encoding="utf-8")
    v2 = do_export(ws)
    assert v2.release == "v2" and v2.folder != v1 and tree(v1) == frozen
    assert suite_of(v2)["release"] == "v2" and (v2.folder / "harbor" / "default" / "suite.json").is_file()


def test_the_tasks_of_a_frozen_release_are_held_by_check(tmp_path):
    ws = harbor_set(tmp_path, cases_now()[:2])
    done = do_export(ws)
    assert check(opened(ws), today=TODAY).errors == 0
    (tasks_dir(done) / "qa-land-0001" / "instruction.md").write_text("changed", encoding="utf-8")
    result = check(opened(ws), today=TODAY)
    assert any(p.rule == "INT-derived-changed" and "qa-land-0001" in p.where for p in result.problems)


def test_export_records_its_files_in_a_few_saves_not_one_each(tmp_path, monkeypatch):
    ws = harbor_set(tmp_path, cases_now()[:2])
    saves = []
    original = Workspace.save
    monkeypatch.setattr(Workspace, "save", lambda self: (saves.append(1), original(self))[1])
    folder = make_environment(tmp_path / "agent-env", files={"Dockerfile": "FROM x\n", **{f"f{n}.txt": "x" for n in range(120)}})
    do_export(ws, environment=folder)
    assert len(saves) < 40, len(saves)


def test_export_writes_only_in_the_set(tmp_path):
    ws = harbor_set(tmp_path, cases_now()[:2])
    before = {path: path.stat().st_mtime_ns for path in tmp_path.rglob("*") if path.is_file()}
    do_export(ws)
    after = {path: path.stat().st_mtime_ns for path in tmp_path.rglob("*") if path.is_file()}
    changed = {path for path in set(before) | set(after) if before.get(path) != after.get(path)}
    assert changed and all(ws.root in path.parents for path in changed)


# ---- splits, and what a suite may be empty of ------------------------------------------------------------------------------

def test_the_holdout_leaves_only_with_its_flag_and_dev_cases_say_where_their_labels_come_from(tmp_path):
    ws = harbor_set(tmp_path, mixed(10), splits={"dev": 0.4, "test": 0.3, "holdout": 0.3}, targets=QA_ONLY)
    refused("holdout-flag", lambda: do_export(ws, split="holdout"))
    assert suite_of(do_export(ws, split="holdout", holdout=True))["split"] == "holdout"
    dev = suite_of(do_export(ws, split="dev"))
    assert dev["split"] == "dev" and dev["cases"] and {case["label_origin"] for case in dev["cases"]} == {"llm_drafted"}


def test_a_split_with_no_qa_case_is_refused():
    talk = [{"case_id": "conv-1", "kind": "conversation", "split": "test", "eligible": True}]
    with pytest.raises(Refusal) as caught:
        harbor.write(talk, **write_kwargs(pack={"id": "vn-legal", "version": "1"}, pack_impl=PACK))
    assert caught.value.key == "bad-input" and "qa case" in str(caught.value)


def write_kwargs(**more):
    """harbor.write's arguments for a generic-pack set: its Release (`more` changes a field of it) and its options."""
    fields = {"label": "Notes", "version": "v1", "split": "test", "content_sha": "0" * 64,
              "pack": {"id": "generic", "version": "1"}, "pack_impl": get_pack("generic"), "engine": __version__, **more}
    options = fields.pop("options", HarborOptions(image=IMAGE))
    return {"source": harbor.Release(**fields), "options": options}


def test_write_takes_the_cases_the_release_and_the_options_only():
    import inspect
    assert list(inspect.signature(harbor.write).parameters) == ["cases", "source", "options"]
    source = harbor.Release(label="Notes", version="v1", split="test", content_sha="0" * 64,
                            pack={"id": "generic", "version": "1"}, pack_impl=get_pack("generic"), engine=__version__)
    assert (source.as_of, source.status, source.lists, source.evidence_tools, source.evidence_id_pattern) == \
        (None, None, {}, (), None)


KB_CASE = {"case_id": "qa-kb-0001", "kind": "qa", "question": "How long is the notice period?", "persona": "user",
           "domain": "hr", "job": "ask", "as_of": None, "as_of_mode": None, "split": "test", "eligible": True,
           "cluster_id": "c-0", "label_origin": "llm_drafted",
           "expected": {"behavior": "answer", "evidence": {"required": ["kb-42#sec-3"], "forbidden": ["kb-9"]},
                        "reference_answer": "Thirty days.",
                        "checks": [{"id": "c1", "type": "must_contain", "any_of": ["Thirty"]}]}}


def test_the_generic_pack_exports_too():
    """An opaque pack's references are cited as they are written, and have no as_of or status table to bake."""
    files, skipped, _ = harbor.write([KB_CASE], **write_kwargs())
    task = "harbor/default/tasks/qa-kb-0001/"
    answer = files[task + "solution/final-answer.txt"].decode("utf-8")
    assert answer == "Thirty days.\n\nEvidence: kb-42#sec-3.\n" and not skipped
    expected = json.loads(files[task + "tests/expected.json"])
    assert expected["pack"] == "generic" and expected["as_of"] is None and expected["status"] is None
    assert V.score(expected, answer, V.parse_tool_calls("")).rewards["reward"] == 1
    assert V.score(expected, "Thirty days, see kb-42#sec-3 and kb-9.", V.parse_tool_calls("")).rewards["reward"] == 0
    assert "as_of" not in tomllib.loads(files[task + "task.toml"].decode("utf-8"))["metadata"]


def test_a_case_whose_evidence_the_pack_cannot_read_is_left_out_not_fatal():
    broken = {**KB_CASE, "case_id": "qa-kb-0002",
              "expected": {**KB_CASE["expected"], "evidence": {"required": ["two words"]}}}
    files, skipped, record = harbor.write([KB_CASE, broken], **write_kwargs())
    assert [item["case_id"] for item in record["left_out"]] == ["qa-kb-0002"]
    assert "doesn't read" in record["left_out"][0]["why"] and skipped == {"harbor/default: qa cases left out": 1}
    assert "harbor/default/tasks/qa-kb-0002/task.toml" not in files and record["tasks"] == 1


def test_every_case_left_out_is_a_refusal_that_names_why():
    broken = {**KB_CASE, "expected": {**KB_CASE["expected"], "evidence": {"required": ["two words"]}}}
    with pytest.raises(Refusal) as caught:
        harbor.write([broken], **write_kwargs())
    assert caught.value.key == "bad-input" and "qa-kb-0001" in str(caught.value) and "left out" in str(caught.value)


def with_checks(*checks):
    return {**KB_CASE, "expected": {**KB_CASE["expected"], "checks": list(checks)}}


@pytest.mark.parametrize("kind", ["must_contain", "must_not_contain"])
def test_a_bare_string_any_of_is_left_unscored_and_never_read_letter_by_letter(kind):
    case = with_checks({"id": "c1", "type": kind, "any_of": "Thirty"}, {"id": "c2", "type": "must_contain", "any_of": ["Thirty"]})
    files, skipped, record = harbor.write([case], **write_kwargs())
    expected = json.loads(files["harbor/default/tasks/qa-kb-0001/tests/expected.json"])
    assert [check["id"] for check in expected["checks"]] == ["c2"]
    assert expected["unscored"] == [{"id": "c1", "type": kind, "why": "any_of is a list of texts"}]
    assert skipped["harbor/default: typed checks not scored"] == 1 and record["tasks"] == 1


@pytest.mark.parametrize("any_of", [[], [""], [3], ["ok", ""], {"a": "b"}, 7, True])
def test_any_of_that_is_no_list_of_texts_is_left_unscored(any_of):
    case = with_checks({"id": "c1", "type": "must_not_contain", "any_of": any_of}, {"id": "c2", "type": "must_contain", "any_of": ["Thirty"]})
    files, _, _ = harbor.write([case], **write_kwargs())
    expected = json.loads(files["harbor/default/tasks/qa-kb-0001/tests/expected.json"])
    assert [check["id"] for check in expected["checks"]] == ["c2"] and expected["unscored"][0]["id"] == "c1"


def test_a_named_list_that_is_a_text_is_left_unscored():
    check = {"type": "must_not_contain", "list": "names"}
    assert harbor._classify(check, {"names": "abc"}, None, None, "generic") == "the list names is a list of texts"
    assert harbor._classify(check, {"names": ["abc"]}, None, None, "generic") is None
    assert harbor._classify(check, {}, None, None, "generic") == "it holds no text to look for"


def test_the_oracle_log_is_read_as_the_verifier_reads_a_log_and_a_needle_with_a_quote_passes():
    case = with_checks({"id": "c1", "type": "tool_called", "name": "kb_search", "args_contain": 'notice "period"'})
    files, _, record = harbor.write([case], **write_kwargs())
    assert record["tasks"] == 1 and not record["left_out"]
    task = "harbor/default/tasks/qa-kb-0001/"
    verdict = V.score(json.loads(files[task + "tests/expected.json"]), files[task + "solution/final-answer.txt"].decode("utf-8"),
                      V.parse_tool_calls(files[task + "solution/tool-calls.jsonl"].decode("utf-8")))
    assert verdict.rewards["reward"] == 1 and verdict.rewards["check_c1"] == 1


# ---- the command line ------------------------------------------------------------------------------------------------------

def test_export_harbor_on_the_command_line(tmp_path):
    ws = harbor_set(tmp_path, cases_now()[:2])
    run = cli("export", ws.root, "--format", "harbor", "--image", IMAGE, "--agent-timeout", "300", "--agent-network",
              "allowlist", "--allowed-host", "a.example.com", "--allowed-host", "b.example.com", "--name", "nightly",
              env=ENV)
    assert run.returncode == 0, run.stderr
    lines = run.stdout.splitlines()
    assert lines[0] == ("wrote release/v1/harbor/nightly/ and release/v1/manifest.json: 2 tasks; run an agent on them "
                        "with `harbor run -p release/v1/harbor/nightly/tasks -a <agent>`")
    assert lines[1].startswith("controls: ") and "-a oracle" in lines[1] and "-a nop" in lines[1] and "no agent" in lines[1]
    config = tomllib.loads((ws.root / "release" / "v1" / "harbor" / "nightly" / "tasks" / "qa-land-0001"
                            / "task.toml").read_text(encoding="utf-8"))
    assert config["agent"] == {"timeout_sec": 300.0, "network_mode": "allowlist",
                               "allowed_hosts": ["a.example.com", "b.example.com"]}


def test_the_command_line_says_what_it_left_out(tmp_path):
    ws = harbor_set(tmp_path, rich_cases())
    run = cli("export", ws.root, "--format", "harbor", "--image", IMAGE, env=ENV)
    assert run.returncode == 0, run.stderr
    assert "left out qa-conflict-0005" in run.stdout
    assert "skipped: conversation cases 2, retrieval cases 4, typed checks not scored 2, qa cases left out 1" in run.stdout


def test_the_command_line_refuses_as_the_library_does(unexported):
    ws = unexported
    for args, said in ((("--format", "harbor"), "--image"),
                       (("--format", "chat", "--image", IMAGE), "--format harbor"),
                       (("--format", "harbor", "--image", IMAGE, "--allowed-host", "a.example.com"), "--allowed-host"),
                       (("--format", "harbor", "--image", IMAGE, "--agent-network", "open"), "--agent-network")):
        run = cli("export", ws.root, *args, env=ENV)
        assert run.returncode == 2 and said in run.stderr, (args, run.stderr)
    assert nothing_written(ws)


def test_the_help_names_every_harbor_option():
    run = cli("export", "--help", env=ENV)
    for flag in ("--image", "--environment", "--mcp", "--agent-timeout", "--agent-network", "--allowed-host", "--name"):
        assert flag in run.stdout, flag


# ---- text that goes into toml ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["plain", 'say "hi"', "back\\slash", "line\nbreak", "tab\there", "nul\x00byte",
                                  "del\x7fchar", "Điều 7 — cấp đổi", "emoji \N{GRINNING FACE}",
                                  "ls\N{LINE SEPARATOR}ps", "", "'single'", '"""triple"""', "[table]\nkey = 1",
                                  "# not a comment"])
def test_a_string_in_task_toml_reads_back_as_written(text):
    assert tomllib.loads(f"key = {harbor.toml_string(text)}\n") == {"key": text}


# ---- the skill's text, held to the engine ----------------------------------------------------------------------------------------

SKILL = Path(__file__).resolve().parents[2]
EXPORTS_MD = (SKILL / "references" / "exports.md").read_text(encoding="utf-8")


def suite_schema():
    return harbor.SCHEMA


def test_exports_md_says_what_the_engine_does_for_harbor():
    for words in (V.ANSWER_FILE, V.TOOLS_FILE, V.ARTIFACTS_DIR, f"{V.VERIFIER_DIR}/reward.json", "report.json",
                  "answer_present", "evidence_required_cited", "evidence_forbidden_absent", "check_<id>", "behavior_judged",
                  "evidence_required_read", ".dockerignore", "__pycache__", ".venv", "evidence.id_pattern",
                  suite_schema(), "harbor-options", "HARBOR_TELEMETRY=0", "harbor lint", "-a oracle", "-a nop",
                  ".git", "private key", "options.environment.executable", "--ae NAME=value", ".env",
                  "args_contain", "JSON text", "any_of` is not a list of texts", "no_unsupported_citation",
                  "citations_within_cap", "extra_citations", "behavior_unchecked", "Known limit",
                  f"at most {V.CITATION_CAP} citations", "citations_cut", "NEAREST", "`Đ7`", "(khoản 1)",
                  f"{V.READ_CHARS_MAX:,} characters", f"{V.PROVISIONS_MAX:,} provisions", f"{V.CITED_MAX:,} paths",
                  f"at most {HARBOR_ENV_MAX_FILES} files and {HARBOR_ENV_MAX_BYTES // 1024 // 1024} MB"):
        assert words in EXPORTS_MD, words
    assert "harbor-options" in REFUSALS
    sub = next(a for a in _parser()._actions if isinstance(a, argparse._SubParsersAction))
    flags = {flag for action in sub.choices["export"]._actions for flag in action.option_strings if flag.startswith("--")}
    for flag in ("--image", "--environment", "--mcp", "--agent-timeout", "--agent-network", "--allowed-host", "--name"):
        assert flag in flags and f"{flag}" in EXPORTS_MD, flag


def test_skill_md_tells_the_agent_to_ask_for_the_environment_and_to_say_what_was_left_out():
    text = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    assert "--format harbor" in text and "--image" in text and "--environment" in text and "left out" in text


def test_the_run_command_names_the_agent_and_the_docs_say_oracle_and_nop_are_controls():
    """Harbor's default agent is the oracle (it reads the reference answer): a hint without -a would run no agent at all."""
    assert "harbor run -p release/<v>/harbor/<name>/tasks -a <agent>" in EXPORTS_MD
    assert "default agent is the oracle" in EXPORTS_MD and "controls" in EXPORTS_MD
    text = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    assert "-a <" in text and "oracle" in text and "nop" in text
    assert "-a <agent>" in harbor.__doc__


# ---- the files, held to their goldens ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["qa-land-0001/task.toml", "qa-land-0001/tests/expected.json",
                                  "qa-land-0001/solution/final-answer.txt", "qa-land-0001/solution/tool-calls.jsonl",
                                  "qa-land-0001/solution/solve.sh", "qa-land-0001/instruction.md",
                                  "qa-fake-0004/solution/final-answer.txt"])
def test_a_task_file_is_what_it_was_when_the_release_was_frozen(rich, name):
    path = tasks_dir(rich.done) / name
    golden = GOLDEN / name.replace("/", "--")
    if UPDATE:
        GOLDEN.mkdir(parents=True, exist_ok=True)
        golden.write_bytes(path.read_bytes())
    assert path.read_bytes() == golden.read_bytes(), name
