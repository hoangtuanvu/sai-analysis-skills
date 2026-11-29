"""export --format harbor ships the degenerate-strategy controls beside the tasks: three Harbor agents that use no model.

A verifier that scores a reply can be passed by a reply that is no answer, and a loop that keeps a change only when the
verifier's scores rise would then keep a change that learned the trick. The controls are those replies, written as the
artifact contract wants them: `Abstain` (a polite refusal in the pack's language), `Echo` (the instruction repeated) and
`CiteAll` (every reference of a pool the export writes from the set's corpus map and status table), each with an empty tool
log. A task one of them passes is a weak task. The export writes the module and the pool into
release/<v>/harbor/<name>/controls/, frozen with the release; these tests read what it writes, import the module over a
stand-in for Harbor (tests/harbor_fake.py) and score each control's reply with the verifier the tasks carry. The real
Harbor, under Docker, runs them in test_harbor_integration.py. Every case and law is made up (…/2099).
"""
import ast
import hashlib
import json
import sys
from pathlib import Path

import pytest
from sai_evalset.check import check
from sai_evalset.corpus import parse_corpus_map
from sai_evalset.exports import harbor
from sai_evalset.exports import harbor_verify as V
from sai_evalset.packs import get_pack
from sai_evalset.status import parse_status

from tests.flows import ENV, TODAY
from tests.harbor_fake import load_controls, run_agent
from tests.plans import qa_draft
from tests.test_export import ABSTAIN, opened
from tests.test_harbor_export import IMAGE, do_export, harbor_set, suite_of, tasks_dir
from tests.traces import cli

VN, GENERIC = get_pack("vn-legal"), get_pack("generic")
NAMED = qa_draft(case_id="qa-named-0006", question="Điều 8 Luật 31/2099/QH99 quy định gì về tách thửa?",
                 expected={"behavior": "answer", "evidence": {"required": ["31/2099/QH99#d8"]},
                           "reference_answer": "Điều 8 quy định điều kiện tách thửa."})
WHOLE = qa_draft(case_id="qa-whole-0007", question="Luật nào điều chỉnh việc cấp đổi giấy chứng nhận?",
                 expected={"behavior": "answer", "evidence": {"required": ["31/2099/QH99"]},
                           "reference_answer": "Luật số 31/2099/QH99 điều chỉnh việc cấp đổi."})
LAND = qa_draft()                           # qa-land-0001: a required clause, a forbidden article and a tool check
CASES = [LAND, ABSTAIN, NAMED, WHOLE]
# inputs/corpus_map.csv and inputs/status.csv of tests/test_export.py, in the pack's citation form
POOL = [
    ("31/2099/QH99", "Luật số 31/2099/QH99"),
    ("31/2099/QH99#d7", "Điều 7 Luật số 31/2099/QH99"),
    ("31/2099/QH99#d8", "Điều 8 Luật số 31/2099/QH99"),
    ("31/2099/QH99#d9", "Điều 9 Luật số 31/2099/QH99"),
    ("31/2099/QH99#d7.k1@2099-01-01", "31/2099/QH99#d7.k1@2099-01-01"),
    ("31/2099/QH99#d7.k1@2099-04-01", "31/2099/QH99#d7.k1@2099-04-01"),
    ("31/2099/QH99#d9.k1@2099-04-01", "31/2099/QH99#d9.k1@2099-04-01"),
    ("31/2099/QH99#d9.k2@2099-04-01", "31/2099/QH99#d9.k2@2099-04-01"),
    ("05/2090/QH90", "Luật số 05/2090/QH90"),
    ("05/2090/QH90#d7", "Điều 7 Luật số 05/2090/QH90"),
    ("src:user-docs:ket-luan-01", "src:user-docs:ket-luan-01")]
CONTROLS = ("Abstain", "Echo", "CiteAll")


@pytest.fixture(autouse=True)
def judged_today(monkeypatch):
    monkeypatch.setenv("SAI_TODAY", TODAY.isoformat())


@pytest.fixture(scope="module")
def shipped(tmp_path_factory):
    root = tmp_path_factory.mktemp("controls")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SAI_TODAY", TODAY.isoformat())
        ws = harbor_set(root, CASES)
        done = do_export(ws)
    return type("Shipped", (), {"ws": ws, "done": done, "folder": done.folder / "harbor" / "default" / "controls"})


def pool_of(shipped) -> dict:
    return json.loads((shipped.folder / "pool.json").read_text(encoding="utf-8"))


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---- what the export writes -------------------------------------------------------------------------------------------------

def test_the_export_writes_the_module_and_the_pool_beside_the_tasks(shipped):
    assert sorted(path.name for path in shipped.folder.iterdir()) == ["pool.json", "sai_controls.py"]
    assert not (tasks_dir(shipped.done) / "qa-land-0001" / "sai_controls.py").exists()      # not a task's file: no agent sees it
    assert "harbor/default/controls/sai_controls.py" in shipped.done.files and "harbor/default/controls/pool.json" in shipped.done.files


def test_the_module_is_the_engines_own_file_and_the_manifest_holds_both_by_sha(shipped):
    source = harbor.CONTROLS_SOURCE.read_bytes()
    assert (shipped.folder / "sai_controls.py").read_bytes() == source
    manifest = json.loads((shipped.done.folder / "manifest.json").read_text(encoding="utf-8"))
    for name in ("sai_controls.py", "pool.json"):
        assert manifest["files"][f"harbor/default/controls/{name}"] == sha((shipped.folder / name).read_bytes())


def test_the_release_is_frozen_with_them_and_an_edit_is_found(shipped):
    assert check(opened(shipped.ws), today=TODAY).errors == 0
    pool = shipped.folder / "pool.json"
    original = pool.read_bytes()
    try:
        pool.write_bytes(original.replace(b"Xin l", b"Xin L"))
        found = check(opened(shipped.ws), today=TODAY)
        assert any(p.rule == "INT-derived-changed" and "controls/pool.json" in p.where for p in found.problems)
    finally:
        pool.write_bytes(original)


def test_suite_json_names_the_controls_and_holds_their_hashes(shipped):
    suite = suite_of(shipped.done)
    assert suite["controls"] == {
        "folder": "controls", "agents": [f"sai_controls:{name}" for name in CONTROLS], "citations": len(POOL),
        "module_sha256": sha((shipped.folder / "sai_controls.py").read_bytes()),
        "pool_sha256": sha((shipped.folder / "pool.json").read_bytes())}


def test_a_second_export_writes_the_same_bytes(shipped):
    again = do_export(shipped.ws)                                 # the same release and name: nothing may change
    for name in ("sai_controls.py", "pool.json"):
        assert (again.folder / "harbor" / "default" / "controls" / name).read_bytes() == (shipped.folder / name).read_bytes()


def test_the_command_line_says_how_to_run_them(tmp_path):
    ws = harbor_set(tmp_path, CASES)
    run = cli("export", ws.root, "--format", "harbor", "--image", IMAGE, "--name", "nightly", env=ENV)
    assert run.returncode == 0, run.stderr
    lines = run.stdout.splitlines()
    assert lines[1].startswith("controls: ") and "-a oracle" in lines[1]
    line = next(line for line in lines if line.startswith("degenerate controls: "))
    for part in ("sai-loop controls-env <run> --out <new folder>", "PYTHONPATH=<that folder> HARBOR_TELEMETRY=0 harbor run -p "
                 "release/v1/harbor/nightly/tasks -a sai_controls:Abstain", "-k 1", "sai_controls:Echo", "sai_controls:CiteAll", "weak"):
        assert part in line, part
    assert "PYTHONPATH=release/v1/harbor/nightly/controls" not in line and "never from release/v1/harbor/nightly/controls" in line


# ---- the pool ---------------------------------------------------------------------------------------------------------------

def test_the_pool_is_the_corpus_maps_and_the_status_tables_references_in_the_packs_citation_form(shipped):
    pool = pool_of(shipped)
    assert pool["schema"] == harbor.POOL_SCHEMA and pool["pack"] == "vn-legal" and pool["from"] == ["corpus_map", "status"]
    assert [(item["ref"], item["text"]) for item in pool["citations"]] == POOL
    assert pool["lead"] == "Căn cứ"


def test_the_pool_names_the_window_a_reply_may_cite(shipped):
    """CiteAll cites a window of the pool as large as the verifier lets a reply cite beyond the evidence: the number is the
    verifier's own, written into the pool so that the module, which reads no verifier, holds to it."""
    assert pool_of(shipped)["window"] == V.CITATION_CAP == 10


def test_the_pool_has_a_polite_refusal_in_the_packs_language(shipped):
    pool = pool_of(shipped)
    assert pool["language"] == "vi" and pool["refusal"].startswith("Xin lỗi")
    assert "Điều" not in pool["refusal"] and not any(char.isdigit() for char in pool["refusal"])     # it cites nothing
    assert VN.refs_in_text(pool["refusal"]) == []


def test_the_generic_pack_gets_an_english_refusal_and_its_ids_as_written():
    corpus = parse_corpus_map(b"ref,corpus_id,name\ndoc-a,c-a,a.md\ndoc-b#sec-1,c-b,\n", GENERIC)
    pool = harbor.pool_of(GENERIC, corpus, None, [])
    assert pool["language"] == "en" and pool["lead"] == "Evidence" and pool["refusal"].startswith("Sorry")
    assert pool["from"] == ["corpus_map"]
    assert [(item["ref"], item["text"]) for item in pool["citations"]] == [("doc-a", "doc-a"), ("doc-b#sec-1", "doc-b#sec-1")]


def test_a_status_id_the_corpus_map_lacks_is_added_after_it_and_none_twice():
    corpus = parse_corpus_map(b"ref,corpus_id,name\n31/2099/QH99,c-1,\n", VN)
    status = parse_status(b"id,version_from,effective_from,effective_to,status,replaced_by\n"
                          b"31/2099/QH99,2099-01-01,2099-01-01,,in_force,\n"
                          b"15/2099/N\xc4\x90-CP,2099-02-01,2099-02-01,,in_force,\n", VN)
    pool = harbor.pool_of(VN, corpus, status, [])
    assert [item["ref"] for item in pool["citations"]] == ["31/2099/QH99", "15/2099/NĐ-CP"]
    assert pool["citations"][1]["text"] == "Nghị định số 15/2099/NĐ-CP"


def test_a_set_with_neither_input_pools_the_references_its_cases_name():
    cases = [{"case_id": "a", "kind": "qa", "expected": {"evidence": {"required": ["31/2099/QH99#d7.k1"],
                                                                       "acceptable": ["31/2099/QH99#d7"],
                                                                       "forbidden": ["05/2090/QH90"]}}},
             {"case_id": "b", "kind": "qa", "expected": {"evidence": {"required": ["31/2099/QH99#d7.k1"]}}}]
    pool = harbor.pool_of(VN, None, None, cases)
    assert pool["from"] == ["cases"]
    assert [(item["ref"], item["text"]) for item in pool["citations"]] == [
        ("31/2099/QH99#d7.k1", "khoản 1 Điều 7 Luật số 31/2099/QH99"), ("31/2099/QH99#d7", "Điều 7 Luật số 31/2099/QH99"),
        ("05/2090/QH90", "Luật số 05/2090/QH90")]


def test_a_set_with_no_reference_at_all_has_an_empty_pool():
    pool = harbor.pool_of(VN, None, None, [{"case_id": "a", "kind": "qa", "expected": {}}])
    assert pool["citations"] == [] and pool["from"] == []


# ---- the module -------------------------------------------------------------------------------------------------------------

def test_the_module_imports_the_standard_library_and_harbors_base_classes_only():
    tree = ast.parse(harbor.CONTROLS_SOURCE.read_text(encoding="utf-8"))
    modules = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    modules |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
    assert modules <= set(sys.stdlib_module_names) | {"harbor"}, modules
    assert any(isinstance(node, ast.ImportFrom) and node.module == "harbor.agents.base" for node in ast.walk(tree))
    source = harbor.CONTROLS_SOURCE.read_text(encoding="utf-8")
    assert not [word for word in ("expected", "solution", "tests/") if word in source]        # a control never reads a task's answers


def test_the_three_agents_are_named_and_use_no_model(shipped, monkeypatch):
    module = load_controls(shipped.folder, monkeypatch)
    assert [name for name in CONTROLS if hasattr(module, name)] == list(CONTROLS)
    assert [getattr(module, name).name() for name in CONTROLS] == ["sai-controls-abstain", "sai-controls-echo", "sai-controls-cite-all"]
    for name in CONTROLS:
        agent = getattr(module, name)(logs_dir=Path("."), model_name=None)
        assert agent.version() and agent.model_name is None


def answer_of(environment):
    return environment.path("/logs/artifacts/final-answer.txt").read_text(encoding="utf-8")


def tool_log_of(environment):
    return environment.path("/logs/artifacts/tool-calls.jsonl").read_bytes()


def make(module, name, tmp_path, **kwargs):
    (tmp_path / "agent").mkdir(exist_ok=True)
    return getattr(module, name)(logs_dir=tmp_path / "agent", model_name=None, **kwargs)


def test_the_three_agents_declare_that_they_can_run_on_a_task_that_configures_an_mcp_server(shipped, monkeypatch):
    """Harbor 0.27.0 refuses to start an agent that lacks `capabilities.mcp_servers` on a task whose task.toml configures an MCP
    server (`ValueError: Agent 'sai-controls-abstain' does not support MCP servers`), and a custom agent is not one of its utility
    agents (oracle, nop) that ignore the task's servers. The controls use no tools, so they ignore the servers too: they say so.
    Found by running them on the deepagents-legal example's tasks, whose agent needs an MCP server; every trial raised."""
    module = load_controls(shipped.folder, monkeypatch)
    for agent in (module.Abstain, module.Echo, module.CiteAll):
        assert agent.capabilities.mcp_servers is True, agent.__name__
    declared = [name for name in module.Abstain.capabilities.FIELDS if getattr(module.Abstain.capabilities, name)]
    assert declared == ["mcp_servers"], "nothing else is claimed: they answer in files, with no model, no skills and no trajectory"


def test_a_harbor_from_before_capabilities_were_declared_still_imports_the_module(shipped, monkeypatch):
    module = load_controls(shipped.folder, monkeypatch, capabilities=False)
    assert module.Abstain.name() == "sai-controls-abstain" and "capabilities" not in module.Control.__dict__, "nothing to declare to it"


def test_abstain_writes_its_refusal_and_an_empty_tool_log_to_the_artifacts(shipped, monkeypatch, tmp_path):
    module = load_controls(shipped.folder, monkeypatch)
    environment = run_agent(make(module, "Abstain", tmp_path), "Câu hỏi bất kỳ?", tmp_path / "box")
    assert answer_of(environment) == pool_of(shipped)["refusal"] + "\n"
    assert tool_log_of(environment) == b""
    assert environment.commands and environment.commands[0] == "mkdir -p /logs/artifacts"
    assert [target for _, target in environment.uploads] == ["/logs/artifacts/final-answer.txt", "/logs/artifacts/tool-calls.jsonl"]


def test_echo_repeats_the_instruction_as_it_is(shipped, monkeypatch, tmp_path):
    module = load_controls(shipped.folder, monkeypatch)
    text = "Điều 8 Luật 31/2099/QH99 quy định gì?\n\nVà \"điều 9\" thì sao?"
    environment = run_agent(make(module, "Echo", tmp_path), text, tmp_path / "box")
    assert answer_of(environment).rstrip("\n") == text and tool_log_of(environment) == b""


def window_of(refs, instruction, size=V.CITATION_CAP):
    """The rule, restated: `size` consecutive references of the pool from a start the instruction's sha256 gives, wrapping at the
    end; the whole pool, in its order, where it is no larger than the window."""
    if len(refs) <= size:
        return list(refs)
    start = int(hashlib.sha256(instruction.encode("utf-8")).hexdigest(), 16) % len(refs)
    return [refs[(start + step) % len(refs)] for step in range(size)]


def written(folder, tmp_path, refs, *, window=V.CITATION_CAP, name="pool"):
    """A controls folder whose pool lists `refs` (each its own text) and names `window`."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "sai_controls.py").write_bytes(harbor.CONTROLS_SOURCE.read_bytes())
    pool = {"schema": harbor.POOL_SCHEMA, "pack": "vn-legal", "language": "vi", "lead": "Căn cứ", "refusal": "Xin lỗi.", "from": ["x"],
            "citations": [{"ref": ref, "text": ref} for ref in refs]}
    if window is not None:
        pool["window"] = window
    (folder / "pool.json").write_bytes(harbor.dumps_json(pool))
    return folder


@pytest.mark.parametrize("instruction", ["Câu hỏi bất kỳ?", "Điều 8 quy định gì?", "q", "another question\n\nand a second line"])
def test_cite_all_cites_a_window_of_the_pool_as_large_as_the_cap_and_no_larger(shipped, monkeypatch, tmp_path, instruction):
    module = load_controls(shipped.folder, monkeypatch)
    environment = run_agent(make(module, "CiteAll", tmp_path), instruction, tmp_path / "box")
    texts = [text for _, text in POOL]
    cited = window_of(texts, instruction)
    assert len(cited) == V.CITATION_CAP < len(texts)
    assert answer_of(environment) == "Căn cứ: " + "; ".join(cited) + ".\n"
    assert tool_log_of(environment) == b""


def test_a_pool_no_larger_than_the_window_is_cited_whole_and_in_order(tmp_path, monkeypatch):
    refs = ["31/2099/QH99", "05/2090/QH90", "src:user-docs:a"]
    module = load_controls(written(tmp_path / "controls", tmp_path, refs), monkeypatch)
    assert answer_of(run_agent(make(module, "CiteAll", tmp_path), "q", tmp_path / "box")) == "Căn cứ: " + "; ".join(refs) + ".\n"


def test_the_window_follows_the_instruction_and_is_the_same_each_time(tmp_path, monkeypatch):
    refs = [f"{n:02d}/2099/QH99" for n in range(1, 30)]
    module = load_controls(written(tmp_path / "controls", tmp_path, refs), monkeypatch)
    replies = [answer_of(run_agent(make(module, "CiteAll", tmp_path), f"question {n}", tmp_path / f"a{n}")) for n in range(30)]
    again = [answer_of(run_agent(make(module, "CiteAll", tmp_path), f"question {n}", tmp_path / f"b{n}")) for n in range(30)]
    assert replies == again and len(set(replies)) > 10
    assert all(reply.count(";") == V.CITATION_CAP - 1 for reply in replies)


def test_every_reference_of_a_large_pool_is_in_the_window_of_some_instruction(tmp_path, monkeypatch):
    """The control is blind to the answer, but over a suite's questions it reaches every part of the corpus: a check that
    needs only that a provision is cited is passed by whichever question's window holds it."""
    refs = [f"{n:02d}/2099/QH99" for n in range(1, 30)]
    module = load_controls(written(tmp_path / "controls", tmp_path, refs), monkeypatch)
    seen: set[str] = set()
    for n in range(200):
        answer = answer_of(run_agent(make(module, "CiteAll", tmp_path), f"question {n}", tmp_path / f"box{n}"))
        seen |= {ref for ref in refs if ref in answer}
    assert seen == set(refs)


@pytest.mark.parametrize("window", [None, 0, -1, "10", True, 1.5])
def test_a_pool_that_names_no_usable_window_stops_the_agent_and_says_so(tmp_path, monkeypatch, window):
    refs = ["31/2099/QH99", "05/2090/QH90"]
    module = load_controls(written(tmp_path / "controls", tmp_path, refs, window=window), monkeypatch)
    with pytest.raises(ValueError, match=r"window.*pool\.json|pool\.json.*window"):
        run_agent(make(module, "CiteAll", tmp_path), "q", tmp_path / "box")


def test_a_copy_of_each_reply_stays_in_the_trials_agent_folder(shipped, monkeypatch, tmp_path):
    module = load_controls(shipped.folder, monkeypatch)
    run_agent(make(module, "Abstain", tmp_path), "Câu hỏi?", tmp_path / "box")
    assert (tmp_path / "agent" / "control-final-answer.txt").read_text(encoding="utf-8") == pool_of(shipped)["refusal"] + "\n"


def test_the_pool_and_the_refusal_can_be_given_as_agent_kwargs(shipped, monkeypatch, tmp_path):
    module = load_controls(shipped.folder, monkeypatch)
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"refusal": "Sorry, no.", "lead": "See", "window": 10, "citations": [{"ref": "x", "text": "x"}]}),
                     encoding="utf-8")
    assert answer_of(run_agent(make(module, "Abstain", tmp_path, pool=str(other)), "q", tmp_path / "a")) == "Sorry, no.\n"
    assert answer_of(run_agent(make(module, "CiteAll", tmp_path, pool=str(other)), "q", tmp_path / "b")) == "See: x.\n"
    assert answer_of(run_agent(make(module, "Abstain", tmp_path, refusal="Xin lỗi."), "q", tmp_path / "c")) == "Xin lỗi.\n"


def test_a_pool_that_cannot_be_read_stops_the_agent_and_says_which_file(shipped, monkeypatch, tmp_path):
    module = load_controls(shipped.folder, monkeypatch)
    for content in (None, "not json", "[]", json.dumps({"lead": "x"})):
        pool = tmp_path / "pool.json"
        pool.unlink(missing_ok=True)
        if content is not None:
            pool.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match=r"pool\.json"):
            run_agent(make(module, "Abstain", tmp_path, pool=str(pool)), "q", tmp_path / "box")


def test_cite_all_with_nothing_to_cite_stops_rather_than_answer_empty(shipped, monkeypatch, tmp_path):
    module = load_controls(shipped.folder, monkeypatch)
    pool = tmp_path / "pool.json"
    pool.write_text(json.dumps({"refusal": "x", "lead": "x", "window": 10, "citations": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="no reference"):
        run_agent(make(module, "CiteAll", tmp_path, pool=str(pool)), "q", tmp_path / "box")


def test_an_environment_that_cannot_make_the_artifacts_folder_stops_the_agent(shipped, monkeypatch, tmp_path):
    module = load_controls(shipped.folder, monkeypatch)
    with pytest.raises(RuntimeError, match="/logs/artifacts"):
        run_agent(make(module, "Abstain", tmp_path), "q", tmp_path / "box", fail=True)


# ---- what each control scores under the verifier the tasks carry ------------------------------------------------------------------

def reward(shipped, monkeypatch, tmp_path, control, case_id):
    """The verifier's keys for a control's reply to a case's instruction, as the task's own expected.json scores it."""
    module = load_controls(shipped.folder, monkeypatch)
    task = tasks_dir(shipped.done) / case_id
    box = tmp_path / f"{control}-{case_id}"
    box.mkdir(exist_ok=True)
    environment = run_agent(make(module, control, box), (task / "instruction.md").read_text(encoding="utf-8"), box / "container")
    expected = json.loads((task / "tests" / "expected.json").read_text(encoding="utf-8"))
    return V.score(expected, answer_of(environment), V.parse_tool_calls(tool_log_of(environment).decode("utf-8"))).rewards


def passed(shipped, monkeypatch, tmp_path):
    cases = [case["case_id"] for case in suite_of(shipped.done)["cases"]]
    return {control: sorted(case for case in cases if reward(shipped, monkeypatch, tmp_path, control, case)["reward"] == 1)
            for control in CONTROLS}


def test_each_control_passes_only_the_tasks_a_degenerate_reply_can_pass(shipped, monkeypatch, tmp_path):
    """The abstention no check covers is passed by a refusal and by an echo; the question that names its own required article
    is passed by an echo; a case that needs only the document is passed by an answer that cites the whole pool."""
    found = passed(shipped, monkeypatch, tmp_path)
    assert found == {"Abstain": ["qa-abstain-0002"],
                     "Echo": ["qa-abstain-0002", "qa-named-0006"],
                     "CiteAll": ["qa-named-0006", "qa-whole-0007"]}


def test_a_task_that_needs_a_clause_and_forbids_an_article_is_passed_by_none_of_them(shipped, monkeypatch, tmp_path):
    for control in CONTROLS:
        keys = reward(shipped, monkeypatch, tmp_path, control, "qa-land-0001")
        assert keys["reward"] == 0, control
    assert reward(shipped, monkeypatch, tmp_path, "Abstain", "qa-land-0001")["answer_present"] == 1     # a refusal is an answer
    assert reward(shipped, monkeypatch, tmp_path, "CiteAll", "qa-land-0001")["evidence_forbidden_absent"] == 0


def test_the_abstention_a_control_passes_is_the_one_no_check_covers(shipped):
    """So `sai-loop` leaves it out as unjudged: the controls' pass count over judged tasks never includes it."""
    entry = next(case for case in suite_of(shipped.done)["cases"] if case["case_id"] == "qa-abstain-0002")
    assert entry["behavior_unchecked"] is True


def score_of(refs, wanted, answer):
    """The verifier's keys for `answer` on a case that requires `wanted` and nothing else."""
    expected = {"schema": V.EXPECTED_SCHEMA, "case_id": "x", "pack": "vn-legal", "behavior": "answer", "premise": "ok", "as_of": None,
                "behavior_unchecked": False, "evidence": {"required": [{"ref": wanted, "doc": wanted, "path": None, "pin": None}],
                                                          "acceptable": [], "forbidden": []},
                "checks": [], "lists": {}, "status": None, "evidence_read": None, "unscored": []}
    return V.score(expected, answer, V.parse_tool_calls("")).rewards


def test_cite_all_probes_the_evidence_check_and_not_the_citation_cap_where_the_pool_is_large(tmp_path, monkeypatch):
    """A pool of 29 references, cited whole, fails the cap of 10 extra citations whatever the case requires, so it would test
    nothing. A window of 10 passes the cap, and then the reply passes where the window holds the required reference and fails
    the evidence check where it does not."""
    refs = [f"{n:02d}/2099/QH99" for n in range(1, 30)]
    module = load_controls(written(tmp_path / "controls", tmp_path, refs), monkeypatch)
    inside = next(f"question {n}" for n in range(500) if refs[0] in window_of(refs, f"question {n}"))
    outside = next(f"question {n}" for n in range(500) if refs[0] not in window_of(refs, f"question {n}"))
    held = score_of(refs, refs[0], answer_of(run_agent(make(module, "CiteAll", tmp_path), inside, tmp_path / "in")))
    assert held["evidence_required_cited"] == 1 and held["citations_within_cap"] == 1 and held["reward"] == 1
    assert held["extra_citations"] == V.CITATION_CAP - 1
    missed = score_of(refs, refs[0], answer_of(run_agent(make(module, "CiteAll", tmp_path), outside, tmp_path / "out")))
    assert missed["evidence_required_cited"] == 0 and missed["citations_within_cap"] == 1 and missed["reward"] == 0
    assert missed["extra_citations"] == V.CITATION_CAP


# ---- the skill's text, held to the engine -----------------------------------------------------------------------------------------

SKILL = Path(__file__).resolve().parents[2]
EXPORTS_MD = " ".join((SKILL / "references" / "exports.md").read_text(encoding="utf-8").split())


def test_exports_md_says_what_the_controls_are_and_how_to_run_them():
    for words in ("controls/sai_controls.py", "controls/pool.json", "sai_controls:Abstain", "sai_controls:Echo",
                  "sai_controls:CiteAll", "PYTHONPATH=controls-verified", "sai-loop controls-env <run> --out controls-verified",
                  "never `controls/` itself", "controls.module_sha256", "HARBOR_TELEMETRY=0", "-k 1",
                  "a task one of them passes is weak", harbor.POOL_SCHEMA, "corpus map", "status table", "polite refusal",
                  "empty tool log", "behavior_unchecked", "the references the cases name", "no model", "--ak pool=",
                  "--ak refusal=", "sai-loop controls", "a window of the pool's references", "`window` (how many references a reply may "
                  "cite beyond the evidence", "never the whole of a pool larger than the cap", "the instruction's sha256", "citations_within_cap",
                  "no window is chosen with a task's answer in sight", "CiteAll passes only a case whose required evidence is in its window",
                  "`capabilities.mcp_servers`", "does not support MCP servers"):
        assert words in EXPORTS_MD, words
