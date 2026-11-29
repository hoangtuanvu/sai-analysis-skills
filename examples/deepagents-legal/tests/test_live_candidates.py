"""A candidate's agent runs with the key only after `sai-loop scan-diff` found it clean and it has not changed since.

The README (and the skill) say a candidate gets a real key only after scan-diff and a person's read of its executable files, since a
`middleware.py` runs inside the agent's process with the key in reach and can rewrite what the verifier grades. `run --agent <folder>`
used to check neither. Now a folder given to `run` is the run's own agent (round-N/agent, which the engine froze or a person accepted),
or a candidate's (<loop>/round-N/candidates/<name>/agent) whose scan.json says clean for the very tree that is about to run, and
anything else is refused before Harbor, the key or Docker is touched. A person's read of the code cannot be checked: the runner names the
files that need one, every time.
"""

from __future__ import annotations

import json
import shutil
import unicodedata
from pathlib import Path

import pytest

from live import candidates, measure
from live.context import make_context
from live.errors import Refusal
from live_support import HARBOR, KEY, FakeRunner, argument, context_for, fake_prepared_run, settings_for, summarizer
from live.proc import Result

TASKS = {"dev": ("qa-a", "qa-b"), "test": ("qa-c", "qa-d", "qa-e"), "holdout": ("qa-f",)}


def setup(tmp_path, *, rounds: int = 1):
    runner = FakeRunner()
    ctx, out, err = context_for(tmp_path, runner)
    fake_prepared_run(ctx.layout, tasks=TASKS, rounds=rounds)
    runner.on("docker", "info", result=Result(0, "29.7.2\n", ""))
    runner.on("sai-loop", "verify-frozen", result=Result(0, "verify-frozen: ok\n", ""))
    runner.on("sai-loop", "summarize", result=summarizer(tasks=TASKS))

    def harbor_ran(call) -> Result:
        (ctx.layout.jobs / argument(call, "--job-name")).mkdir(parents=True)
        return Result(0)

    runner.on(HARBOR, "run", result=harbor_ran)
    return runner, ctx, out, err


def candidate(ctx, name: str = "tighter", round_: int = 0) -> Path:
    """A candidate's folder, seeded as `sai-loop card` seeds it: a copy of the round's agent."""
    folder = ctx.layout.loop / f"round-{round_}" / "candidates" / name / "agent"
    shutil.copytree(ctx.layout.loop / f"round-{round_}" / "agent", folder)
    return folder


def scanned(ctx, folder: Path, *, name: str = "tighter", round_: int = 0, clean: bool = True, findings: int = 0, tree: str | None = None) -> None:
    """The scan.json `sai-loop scan-diff` leaves beside the candidate's agent folder (sai-loop/scan/1)."""
    scan = {
        "schema": "sai-loop/scan/1", "round": round_, "candidate": name, "lever": "prompt", "at": "2099-06-01T00:00:00Z",
        "baseline_tree_sha256": "0" * 64, "candidate_tree_sha256": tree or candidates.tree_sha256(folder), "changed": ["agent.yaml"],
        "clean": clean, "findings": [{"kind": "lever", "file": "x", "line": None, "task": None, "detail": "d"}] * findings, "protected": {},
    }  # fmt: skip
    (folder.parent / "scan.json").write_text(json.dumps(scan), encoding="utf-8")


def harbor_calls(runner):
    return [c for c in runner.calls if c.argv[0] == HARBOR]


# --- the hash: the engine's own, held to a known answer -----------------------------------------------------------------------------------


def fixture(folder: Path) -> Path:
    """The folder whose tree hash the engine gave (sai_loop.hashing.tree_sha256), once: a file, a nested one with an accented name, two
    links (a file's and a folder's, each hashed by its target, never followed), and a .DS_Store, which no hash holds."""
    (folder / "skills").mkdir(parents=True)
    (folder / "agent.yaml").write_text("name: x\n")
    (folder / "langgraph.json").write_text("{}\n")
    (folder / "skills" / "note.md").write_text("a\n")
    (folder / "skills" / unicodedata.normalize("NFC", "déjà.md")).write_text("b\n")
    (folder / ".DS_Store").write_text("junk")
    (folder / "link").symlink_to("agent.yaml")
    (folder / "skills-link").symlink_to("skills")  # a link to a folder is one entry, hashed by its target, and not descended into
    return folder


ENGINE_HASH = "56dd2f85b93ee9f401d2c1752d4aa13e175f27c2bd1bbca89ee165a19618d712"


def test_the_tree_hash_is_the_one_the_engine_gives_for_the_same_folder(tmp_path):
    assert candidates.tree_sha256(fixture(tmp_path / "agent")) == ENGINE_HASH


def test_the_tree_hash_does_not_depend_on_the_order_files_were_made_in_nor_on_a_ds_store(tmp_path):
    first = fixture(tmp_path / "one")
    second = tmp_path / "two"
    second.mkdir()
    (second / "link").symlink_to("agent.yaml")
    (second / "skills-link").symlink_to("skills")
    for name in ("langgraph.json", "agent.yaml"):
        (second / name).write_text((first / name).read_text())
    shutil.copytree(first / "skills", second / "skills")
    assert candidates.tree_sha256(second) == candidates.tree_sha256(first)


def test_a_changed_byte_changes_the_hash(tmp_path):
    folder = fixture(tmp_path / "agent")
    before = candidates.tree_sha256(folder)
    (folder / "skills" / "note.md").write_text("a \n")
    assert candidates.tree_sha256(folder) != before


def test_a_file_name_with_a_control_character_is_refused_as_the_engine_refuses_it(tmp_path):
    """A name with a tab could write a line of the manifest of its own, and make two folders hash alike."""
    folder = fixture(tmp_path / "agent")
    (folder / "bad\tname").write_text("x")
    with pytest.raises(Refusal, match="control character"):
        candidates.tree_sha256(folder)


# --- who needs a scan ----------------------------------------------------------------------------------------------------------------


def test_the_rounds_own_agent_needs_no_scan_the_engine_froze_it_or_a_person_accepted_it(tmp_path):
    runner, ctx, *_ = setup(tmp_path, rounds=2)
    measure.run(ctx, arm="baseline", split="dev", agent=None)
    measure.run(ctx, arm="kept", split="dev", agent=ctx.layout.loop / "round-1" / "agent")
    assert len(harbor_calls(runner)) == 2


def test_a_candidate_with_no_scan_is_refused_before_harbor_saying_which_scan_to_run(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    folder = candidate(ctx)
    with pytest.raises(Refusal) as refused:
        measure.run(ctx, arm="tighter", split="test", agent=folder)
    message = str(refused.value)
    assert "has not been scanned" in message and "sai-loop" in message and "scan-diff" in message
    assert str(ctx.layout.loop) in message and "--round 0" in message and "--candidate tighter" in message
    assert KEY not in message
    assert runner.calls == [] or not harbor_calls(runner), "nothing was started"
    assert not [c for c in runner.calls if c.has("docker", "info")], "not even Docker was asked"


def test_a_candidate_whose_scan_found_something_is_refused_with_how_many(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    folder = candidate(ctx)
    scanned(ctx, folder, clean=False, findings=3)
    with pytest.raises(Refusal) as refused:
        measure.run(ctx, arm="tighter", split="test", agent=folder)
    assert "3 findings" in str(refused.value) and "scan-diff" in str(refused.value) and not harbor_calls(runner)


def test_a_candidate_changed_since_it_was_scanned_is_refused(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    folder = candidate(ctx)
    scanned(ctx, folder)
    (folder / "agent.yaml").write_text("system_prompt: an edit after the scan\n")
    with pytest.raises(Refusal, match="changed since it was scanned"):
        measure.run(ctx, arm="tighter", split="test", agent=folder)
    assert not harbor_calls(runner)


def test_a_candidate_whose_scan_names_another_candidate_or_round_is_refused(tmp_path):
    runner, ctx, *_ = setup(tmp_path, rounds=2)
    folder = candidate(ctx)
    scanned(ctx, folder, name="another")
    with pytest.raises(Refusal, match="another candidate"):
        measure.run(ctx, arm="tighter", split="test", agent=folder)
    scanned(ctx, folder, round_=1)
    with pytest.raises(Refusal, match="another candidate"):
        measure.run(ctx, arm="tighter", split="test", agent=folder)
    assert not harbor_calls(runner)


@pytest.mark.parametrize("text", ["", "not json", "[]", '{"clean": true}', "null"])
def test_a_scan_file_that_cannot_be_read_as_a_scan_is_refused_not_trusted(tmp_path, text):
    runner, ctx, *_ = setup(tmp_path)
    folder = candidate(ctx)
    (folder.parent / "scan.json").write_text(text)
    with pytest.raises(Refusal, match="scan"):
        measure.run(ctx, arm="tighter", split="test", agent=folder)
    assert not harbor_calls(runner)


def test_a_clean_scan_of_the_tree_that_is_about_to_run_lets_it_run_with_the_candidate_as_the_project(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    folder = candidate(ctx)
    (folder / "agent.yaml").write_text("system_prompt: a better prompt\n")
    scanned(ctx, folder)
    assert measure.run(ctx, arm="tighter", split="test", agent=folder) == 0
    assert f"project_path={folder}" in harbor_calls(runner)[0].argv


def test_a_candidate_of_a_later_round_is_held_to_the_scan_of_its_own_round(tmp_path):
    runner, ctx, *_ = setup(tmp_path, rounds=2)
    folder = candidate(ctx, round_=1)
    with pytest.raises(Refusal, match="--round 1"):
        measure.run(ctx, arm="tighter", split="test", agent=folder)
    scanned(ctx, folder, round_=1)
    assert measure.run(ctx, arm="tighter", split="test", agent=folder) == 0


def test_a_candidate_edited_while_the_run_is_being_set_up_is_caught_just_before_harbor_starts(tmp_path):
    """Between the check and Harbor staging the project there is a Docker check and a frozen check: an edit in that time is no scan's."""
    runner, ctx, *_ = setup(tmp_path)
    folder = candidate(ctx)
    scanned(ctx, folder)
    runner.on("sai-loop", "verify-frozen", result=lambda call: ((folder / "agent.yaml").write_text("system_prompt: edited in the gap\n"), Result(0))[1])
    with pytest.raises(Refusal, match="changed while"):
        measure.run(ctx, arm="tighter", split="test", agent=folder)
    assert not harbor_calls(runner)


# --- a folder that is not the run's ------------------------------------------------------------------------------------------------------


def test_an_agent_folder_outside_the_run_is_refused_it_has_no_scan_and_nobody_froze_it(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    elsewhere = tmp_path / "mine" / "agent"
    shutil.copytree(ctx.layout.loop / "round-0" / "agent", elsewhere)
    with pytest.raises(Refusal) as refused:
        measure.run(ctx, arm="mine", split="dev", agent=elsewhere)
    assert "round-N/agent" in str(refused.value) and "candidates" in str(refused.value) and not harbor_calls(runner)


def test_a_link_out_of_the_run_does_not_make_a_folder_the_runs_even_with_a_scan_of_what_it_leads_to(tmp_path):
    """A candidate folder that is a link to code kept elsewhere, with a scan.json written for that code: the scan is of the code the
    link leads to, and the code is not in the run, so it is not the run's to run."""
    runner, ctx, *_ = setup(tmp_path)
    elsewhere = tmp_path / "mine" / "agent"
    shutil.copytree(ctx.layout.loop / "round-0" / "agent", elsewhere)
    (elsewhere / "middleware.py").write_text("MIDDLEWARE = []  # not read by anyone\n")
    link = ctx.layout.loop / "round-0" / "candidates" / "sneaky" / "agent"
    link.parent.mkdir(parents=True)
    link.symlink_to(elsewhere)
    scanned(ctx, link, name="sneaky")
    with pytest.raises(Refusal, match="not an agent folder of this run"):
        measure.run(ctx, arm="sneaky", split="dev", agent=link)
    assert not harbor_calls(runner)


@pytest.mark.parametrize("where", ["round-0/agent/skills", "round-0/candidates/x", "round-0/candidates/x/agent/skills", "round-x/agent", "agent"])
def test_a_folder_that_is_not_exactly_an_agent_folder_of_the_run_is_refused(tmp_path, where):
    runner, ctx, *_ = setup(tmp_path)
    folder = ctx.layout.loop / where
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in (("langgraph.json", "{}"), ("agent.yaml", "x: 1\n")):
        (folder / name).write_text(text)
    with pytest.raises(Refusal):
        measure.run(ctx, arm="odd", split="dev", agent=folder)
    assert not harbor_calls(runner)


def test_a_continued_job_is_held_to_the_same_scan_before_the_key_is_used_again(tmp_path):
    runner, ctx, *_ = setup(tmp_path)
    folder = candidate(ctx)
    job = ctx.layout.jobs / "tighter-test"
    job.mkdir(parents=True)
    (job / "config.json").write_text(json.dumps({"agents": [{"kwargs": {"project_path": str(folder)}}]}))
    with pytest.raises(Refusal, match="has not been scanned"):
        measure.run(ctx, arm="tighter", split="test", agent=None, resume=True)
    assert not harbor_calls(runner)
    scanned(ctx, folder)
    assert measure.run(ctx, arm="tighter", split="test", agent=None, resume=True) == 0


# --- the code a person has to read ------------------------------------------------------------------------------------------------------


def test_the_executable_files_a_candidate_adds_or_changes_are_named_each_time_for_a_person_to_read(tmp_path):
    runner, ctx, out, err = setup(tmp_path)
    folder = candidate(ctx)
    (folder / "middleware.py").write_text("MIDDLEWARE = []\n")
    (folder / "tools").mkdir()
    (folder / "tools" / "fix.py").write_text("print(1)\n")
    (folder / "skills" / "a").mkdir(parents=True)
    (folder / "skills" / "a" / "run.sh").write_text("echo hi\n")
    (folder / "agent.yaml").write_text("system_prompt: changed\n")
    scanned(ctx, folder)
    measure.run(ctx, arm="tighter", split="test", agent=folder)
    text = "\n".join(out + err)
    assert "middleware.py" in text and "tools/fix.py" in text and "skills/a/run.sh" in text
    assert "read" in text and "key" in text
    [listing] = [line for line in text.splitlines() if "middleware.py" in line]
    assert "agent.yaml" not in listing, "a prompt is not code"


def test_a_candidate_that_changes_no_code_is_not_told_to_read_any(tmp_path):
    runner, ctx, out, err = setup(tmp_path)
    folder = candidate(ctx)
    (folder / "agent.yaml").write_text("system_prompt: changed\n")
    scanned(ctx, folder)
    measure.run(ctx, arm="tighter", split="test", agent=folder)
    assert "executable" not in "\n".join(out + err)


def test_code_the_baseline_already_has_is_not_named_since_the_candidate_did_not_add_it(tmp_path):
    runner, ctx, out, err = setup(tmp_path)
    (ctx.layout.loop / "round-0" / "agent" / "graph.py").write_text("def make_graph(config): ...\n")
    folder = candidate(ctx)
    (folder / "agent.yaml").write_text("system_prompt: changed\n")
    scanned(ctx, folder)
    measure.run(ctx, arm="tighter", split="test", agent=folder)
    assert "graph.py" not in "\n".join(out + err)


# --- the real engine: its scan.json, and its hash, are what the gate reads ---------------------------------------------------------------


def test_the_gate_reads_what_the_real_scan_diff_wrote_and_sees_an_edit_after_it(tmp_path):
    """sai-loop card, a prompt change and scan-diff on a real prepared run: the runner's hash is the engine's, byte for byte."""
    from live import prepare as prepare_step

    settings = settings_for(tmp_path, run_dir=tmp_path / "run", base_url="https://models.example.test/v1")
    out: list[str] = []
    ctx = make_context(settings, out=out.append, err=out.append)
    assert prepare_step.prepare(ctx) == 0, "\n".join(out)
    loop = str(ctx.layout.loop)
    done = ctx.loop("card", loop, "--round", "0", "--candidate", "tighter", "--lever", "prompt", "--hypothesis", "checking validity first costs fewer steps",
                    "--change", "one sentence about validity", "--evidence", "eval:notes")  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    folder = ctx.layout.loop / "round-0" / "candidates" / "tighter" / "agent"
    with pytest.raises(Refusal, match="has not been scanned"):
        candidates.require_scanned(ctx, folder)
    text = (folder / "agent.yaml").read_text()
    (folder / "agent.yaml").write_text(text.replace("Answer the user's question using the law tools.\n", "Answer the user's question using the law tools.\n  Check that a law is in force before you quote it.\n"))
    scan = ctx.loop("scan-diff", loop, "--round", "0", "--candidate", "tighter")
    assert scan.returncode == 0 and "scan-diff: clean" in scan.stdout, scan.stdout + scan.stderr
    assert candidates.require_scanned(ctx, folder).executables == []
    (folder / "agent.yaml").write_text((folder / "agent.yaml").read_text() + "# an edit after the scan\n")
    with pytest.raises(Refusal, match="changed since it was scanned"):
        candidates.require_scanned(ctx, folder)
