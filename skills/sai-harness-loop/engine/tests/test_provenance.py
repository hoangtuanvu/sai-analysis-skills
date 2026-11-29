"""Where a summary came from, and what compare and final accept.

`summarize` registers each summary it writes in the run's ledger (ledger.jsonl): the summary's hash, the job's fingerprint, the
agent folder AS RUN (the copy Harbor's langgraph agent stages in every trial), the runner's model and endpoint and Harbor's version,
the content hash of each task, and the coverage of every task by every attempt the rules registered. compare and final accept only
a summary in the ledger, unchanged, whose agent is the folder it is compared against; a compare record is never replaced and is held
to its hash by accept; the ledger is one chain that verify-frozen holds. These tests give the loop fixture no help (strict_ledger):
they see the gate as a person does. The probes of the review (a copied trial folder, a third attempt, a job that claims fewer
trials than it ran, an edited summary, an edited compare record, a ledger cut short) are tests here.
"""
from __future__ import annotations

import json
import shutil

import pytest
from sai_loop import ledger
from sai_loop.harbor import job_fingerprint, read_job
from sai_loop.hashing import tree_sha256_as_run
from sai_loop.workspace import Run

from tests.harbor_jobs import job_from_summary, stage_project, write_job
from tests.helpers import TEST_ROLE, candidate_agent, edit, make_card, read_json, sha256_of, write
from tests.summaries import FIXTURES as SUMMARIES

pytestmark = pytest.mark.strict_ledger

OK = {"reward": 1, "cites_policy": 1, "answers_question": 1}


def summarize(loop, run, job, out, *, split="test", arm="baseline", agent=None, extra=()):
    argv = ["summarize", job, f"--run={run}", f"--split={split}", f"--arm={arm}", f"--out={out}", *extra]
    if agent is not None:
        argv.append(f"--agent={agent}")
    return loop(*argv)


def compare(loop, run, baseline, against, *extra, name="A"):
    return loop("compare", run, "--round=0", f"--candidate={name}", f"--baseline={baseline}", f"--against={against}", *extra)


def entries(run, kind=None):
    found = ledger.entries(Run.open(run))
    return [entry for entry in found if kind is None or entry["kind"] == kind]


def edited_candidate(loop, run, name="A"):
    """A candidate with a card and a change of its lever, the way a round makes one."""
    assert make_card(loop, run, name).code == 0
    write(candidate_agent(run, name) / "prompts" / f"{name}.md", "Keep answers short.\n")
    return candidate_agent(run, name)


@pytest.fixture
def pair(loop, run, tmp_path):
    """A baseline job that ran round-0/agent and a candidate job that ran the candidate's agent, both summarised as a person does."""
    candidate = edited_candidate(loop, run)
    base_job = stage_project(job_from_summary(tmp_path / "bj", SUMMARIES["baseline"], name="bj"), run / "round-0" / "agent")
    cand_job = stage_project(job_from_summary(tmp_path / "cj", SUMMARIES["keep"], name="cj"), candidate)
    assert summarize(loop, run, base_job, tmp_path / "b.json").code == 0
    assert summarize(loop, run, cand_job, tmp_path / "c.json", arm="A").code == 0
    return tmp_path / "b.json", tmp_path / "c.json", base_job, cand_job


# the ledger

def test_init_starts_the_ledger_and_verify_frozen_holds_it(loop, run):
    first = entries(run)
    assert len(first) == 1 and first[0]["kind"] == "init" and first[0]["n"] == 0 and first[0]["prev"] is None
    assert first[0]["rules_sha256"] == sha256_of(run / "frozen" / "rules.json")
    done = loop("verify-frozen", run)
    assert done.code == 0 and "ok      ledger" in done.out


def test_every_entry_names_the_line_before_it(loop, run, pair):
    lines = (run / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["n"] for line in lines] == list(range(len(lines))) and len(lines) == 3
    for before, line in zip(lines, lines[1:]):
        assert json.loads(line)["prev"] == ledger.line_sha256(before)
    assert ledger.problem(Run.open(run)) is None


def test_an_edited_entry_is_found(loop, run, pair):
    edit(run / "ledger.jsonl", '"arm":"baseline"', '"arm":"made-up"')
    done = loop("verify-frozen", run)
    assert done.code == 1 and "changed ledger (broken at entry 2)" in done.out            # the line after the edited one names another


def test_an_entry_taken_out_is_found(loop, run, pair):
    path = run / "ledger.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join([lines[0], lines[2]]) + "\n", encoding="utf-8")
    done = loop("verify-frozen", run)
    assert done.code == 1 and "changed ledger (broken at entry 1)" in done.out


def test_a_missing_ledger_is_found_and_stops_the_commands_that_trust_it(loop, run, pair):
    (run / "ledger.jsonl").unlink()
    assert "missing ledger" in loop("verify-frozen", run).out
    done = compare(loop, run, pair[0], pair[1])
    assert done.code == 2 and done.key == "frozen-changed" and "ledger" in done.err


def test_a_ledger_cut_short_is_found_by_the_decision_that_saw_more(loop, run, pair, tmp_path):
    assert loop("scan-diff", run, "--round=0", "--candidate=A").code == 0
    assert compare(loop, run, pair[0], pair[1]).code == 0
    assert loop("accept", run, "--round=0", "--candidate=A").code == 0
    path = run / "ledger.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[-1])["kind"] == "decision"
    path.write_text("\n".join(lines[:-2]) + "\n", encoding="utf-8")                 # the compare and the decision are gone
    done = loop("verify-frozen", run)
    assert done.code == 1 and "cut short" in done.out


# what summarize records

def test_summarize_registers_the_summary_and_where_it_came_from(loop, run, pair):
    base_file, _, base_job, _ = pair
    (entry,) = [item for item in entries(run, "summary") if item["arm"] == "baseline"]
    assert entry["summary_sha256"] == sha256_of(base_file) and entry["file"] == "b.json" and entry["split"] == "test"
    assert entry["job"] == "bj" and entry["job_fingerprint"] == job_fingerprint(read_job(base_job))
    assert entry["suite_sha256"] == read_json(base_file)["suite_sha256"]
    assert entry["runner"] == {"harbor": "0.27.0", "agent": "langgraph", "model": "synthetic-model",
                               "base_url": "http://models.example:8000"}
    assert entry["coverage"] == {"expected": 6, "tasks": 3, "attempts": 2, "trials": 6, "missing": [], "extra": {}}
    assert sorted(entry["task_digests"]) == ["test-001", "test-002", "test-003"] and all(entry["task_digests"].values())
    assert entry["attempts_override"] is None


def test_the_agent_is_the_copy_each_trial_holds_hashed_as_harbor_stages_it(loop, run, pair):
    base_file, _, _, _ = pair
    (entry,) = [item for item in entries(run, "summary") if item["arm"] == "baseline"]
    assert entry["agent"] == {"tree_sha256": tree_sha256_as_run(run / "round-0" / "agent"), "source": "as-run", "trials": 6}
    assert read_json(base_file)["agent_tree_sha256"] == entry["agent"]["tree_sha256"]


def test_the_command_says_where_the_agent_came_from(loop, run, tmp_path):
    job = stage_project(job_from_summary(tmp_path / "j", SUMMARIES["baseline"]), run / "round-0" / "agent")
    done = summarize(loop, run, job, tmp_path / "s.json")
    assert done.code == 0 and "ledger: entry 1" in done.out and "agent: as the job ran it" in done.out
    bare = job_from_summary(tmp_path / "j2", SUMMARIES["baseline"])
    done = summarize(loop, run, bare, tmp_path / "s2.json")
    assert "agent: not recorded" in done.out and "--agent" in done.out
    done = summarize(loop, run, bare, tmp_path / "s3.json", agent=run / "round-0" / "agent")
    assert "as named" in done.out and "your word, not Harbor's" in done.out


def test_a_job_that_ran_another_agent_than_the_one_named_is_refused(loop, run, tmp_path):
    job = stage_project(job_from_summary(tmp_path / "j", SUMMARIES["baseline"]), run / "round-0" / "agent")
    other = tmp_path / "other"
    shutil.copytree(run / "round-0" / "agent", other)
    write(other / "prompts" / "extra.md", "an agent that was not run\n")
    done = summarize(loop, run, job, tmp_path / "s.json", agent=other)
    assert done.code == 2 and done.key == "job-agent-differs" and not (tmp_path / "s.json").exists()


def test_what_harbor_leaves_out_of_the_copy_does_not_make_the_folder_another_agent(loop, run, tmp_path):
    agent = tmp_path / "agent-with-caches"
    shutil.copytree(run / "round-0" / "agent", agent)
    write(agent / "__pycache__" / "x.pyc", "bytes")
    write(agent / ".venv" / "lib.py", "installed")
    write(agent / ".env.local", "KEY=value\n")
    job = stage_project(job_from_summary(tmp_path / "j", SUMMARIES["baseline"]), agent)
    assert summarize(loop, run, job, tmp_path / "s.json", agent=agent).code == 0
    assert (job / next(p.name for p in job.iterdir() if "__" in p.name) / "agent" / "langgraph_project" / ".env.local").exists() is False


def test_trials_that_ran_different_versions_of_the_project_are_refused(loop, run, tmp_path):
    job = stage_project(job_from_summary(tmp_path / "j", SUMMARIES["baseline"]), run / "round-0" / "agent")
    trial = next(p for p in sorted(job.iterdir()) if "__" in p.name)
    write(trial / "agent" / "langgraph_project" / "prompts" / "late.md", "added after the others were staged\n")
    done = summarize(loop, run, job, tmp_path / "s.json")
    assert done.code == 2 and done.key == "job-mixed-agents" and "different versions" in done.err


def test_some_trials_without_the_copy_are_refused(loop, run, tmp_path):
    job = stage_project(job_from_summary(tmp_path / "j", SUMMARIES["baseline"]), run / "round-0" / "agent")
    trial = next(p for p in sorted(job.iterdir()) if "__" in p.name)
    shutil.rmtree(trial / "agent" / "langgraph_project")
    done = summarize(loop, run, job, tmp_path / "s.json")
    assert done.code == 2 and done.key == "job-mixed-agents" and "5 of its 6 trials hold the copy" in done.err


def test_a_task_that_ran_as_two_versions_is_refused(loop, run, tmp_path):
    specs = [{"task": "test-001", "attempt": 1, "rewards": OK}, {"task": "test-001", "attempt": 2, "rewards": OK, "task_checksum": "f" * 64}]
    job = write_job(tmp_path / "j", specs)
    done = summarize(loop, run, job, tmp_path / "s.json", agent=run / "round-0" / "agent")
    assert done.code == 2 and done.key == "job-mixed-tasks" and "test-001" in done.err


def test_two_folders_of_one_trial_are_refused(loop, run, tmp_path):
    """A passing trial copied under another name is not another attempt."""
    job = job_from_summary(tmp_path / "j", SUMMARIES["baseline"])
    first = next(p for p in sorted(job.iterdir()) if "__" in p.name)
    shutil.copytree(first, job / (first.name.split("__")[0] + "__0099Zq"))
    done = summarize(loop, run, job, tmp_path / "s.json", agent=run / "round-0" / "agent")
    assert done.code == 2 and done.key == "duplicate-trial" and first.name in done.err and "the same id" in done.err
    assert not (tmp_path / "s.json").exists()


def test_the_coverage_lists_every_trial_that_was_not_run(loop, run, tmp_path):
    specs = [{"task": task, "attempt": attempt, "rewards": OK} for task in ("test-001", "test-002") for attempt in (1, 2)]
    job = write_job(tmp_path / "j", specs)                                     # test-003 never ran, and says it expected 4
    assert summarize(loop, run, job, tmp_path / "s.json", agent=run / "round-0" / "agent").code == 0
    (entry,) = entries(run, "summary")
    assert entry["coverage"]["missing"] == [["test-003", 1], ["test-003", 2]] and entry["coverage"]["trials"] == 4
    assert read_json(tmp_path / "s.json")["missing"] == 2


def test_a_job_that_claims_fewer_trials_than_it_ran_cannot_hide_the_ones_it_did_not(loop, run, tmp_path):
    specs = [{"task": "test-001", "attempt": attempt, "rewards": OK} for attempt in (1, 2)]
    job = write_job(tmp_path / "j", specs, n_total=2)                          # "2 of 2 done": the run registered 6
    assert summarize(loop, run, job, tmp_path / "s.json", agent=run / "round-0" / "agent").code == 0
    assert read_json(tmp_path / "s.json")["missing"] == 4


def test_the_job_fingerprint_changes_when_the_job_does(loop, run, pair):
    _, _, base_job, _ = pair
    (entry,) = [item for item in entries(run, "summary") if item["arm"] == "baseline"]
    assert job_fingerprint(read_job(base_job)) == entry["job_fingerprint"]
    trial = next(p for p in sorted(base_job.iterdir()) if "__" in p.name)
    data = read_json(trial / "result.json")
    (trial / "result.json").write_text(json.dumps({**data, "edited": True}), encoding="utf-8")
    assert job_fingerprint(read_job(base_job)) != entry["job_fingerprint"]


def test_a_reward_that_is_not_a_number_from_zero_to_one_is_still_refused(loop, run, tmp_path):
    for number, reward in enumerate(('true', 'NaN', '"1"', '2')):
        job = write_job(tmp_path / f"j{number}", [{"task": "test-001", "attempt": 1, "rewards": {"reward": 1}}])
        trial = next(p for p in job.iterdir() if "__" in p.name)
        text = (trial / "result.json").read_text(encoding="utf-8")
        (trial / "result.json").write_text(text.replace('"reward": 1', f'"reward": {reward}'), encoding="utf-8")
        done = summarize(loop, run, job, tmp_path / f"s{number}.json", agent=run / "round-0" / "agent")
        assert done.code == 2 and done.key == "bad-input" and "isn't a number from 0 to 1" in done.err, reward


def test_a_job_of_another_split_is_still_refused(loop, run, tmp_path):
    job = write_job(tmp_path / "j", [{"task": "test-001", "attempt": 1, "rewards": OK}, {"task": "dev-001", "attempt": 1, "rewards": OK}])
    done = summarize(loop, run, job, tmp_path / "s.json", agent=run / "round-0" / "agent")
    assert done.code == 2 and "outside the test split" in done.err


# what compare accepts

def test_a_summary_nobody_registered_is_refused(loop, run, pair, tmp_path):
    forged = write(tmp_path / "forged.json", json.dumps({**read_json(pair[1]), "arm": "A"}))
    done = compare(loop, run, pair[0], forged)
    assert done.code == 2 and done.key == "summary-unregistered" and "forged.json" in done.err


def test_a_registered_summary_edited_afterwards_is_refused(loop, run, pair):
    data = read_json(pair[1])
    data["trials"][0]["reward"] = 0.0 if data["trials"][0]["reward"] == 1.0 else 1.0
    pair[1].write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    done = compare(loop, run, pair[0], pair[1])
    assert done.code == 2 and done.key == "summary-unregistered"


def test_the_same_summary_copied_to_another_name_is_still_the_registered_one(loop, run, pair, tmp_path):
    copy = tmp_path / "copy-of-c.json"
    shutil.copyfile(pair[1], copy)
    assert compare(loop, run, pair[0], copy).code == 0


def test_a_summary_of_the_wrong_agent_is_refused(loop, run, pair):
    done = compare(loop, run, pair[1], pair[0])                               # each against the other's folder
    assert done.code == 2 and done.key == "summary-agent" and "round-0/agent" in done.err


def test_a_summary_that_records_no_agent_is_refused(loop, run, tmp_path):
    candidate = edited_candidate(loop, run)
    base = summarize(loop, run, job_from_summary(tmp_path / "bj", SUMMARIES["baseline"]), tmp_path / "b.json",
                     agent=run / "round-0" / "agent")
    bare = summarize(loop, run, job_from_summary(tmp_path / "cj", SUMMARIES["keep"]), tmp_path / "c.json", arm="A")
    assert base.code == 0 and bare.code == 0
    done = compare(loop, run, tmp_path / "b.json", tmp_path / "c.json")
    assert done.code == 2 and done.key == "agent-unrecorded" and "c.json" in done.err and candidate.is_dir()


def test_a_job_with_trials_missing_gives_no_verdict_whatever_the_numbers(loop, run, tmp_path):
    candidate = edited_candidate(loop, run)
    base_job = stage_project(job_from_summary(tmp_path / "bj", SUMMARIES["baseline"]), run / "round-0" / "agent")
    cand_job = stage_project(job_from_summary(tmp_path / "cj", SUMMARIES["keep"]), candidate)
    shutil.rmtree(next(p for p in sorted(cand_job.iterdir()) if p.name.startswith("test-003__")))
    assert summarize(loop, run, base_job, tmp_path / "b.json").code == 0
    assert summarize(loop, run, cand_job, tmp_path / "c.json", arm="A").code == 0
    done = compare(loop, run, tmp_path / "b.json", tmp_path / "c.json")
    assert done.code == 1 and done.out.splitlines()[0] == "compare: INCOMPLETE" and "1 missing" in done.out


def test_two_jobs_that_ran_different_versions_of_a_task_are_refused(loop, run, tmp_path):
    candidate = edited_candidate(loop, run)
    base_job = stage_project(job_from_summary(tmp_path / "bj", SUMMARIES["baseline"]), run / "round-0" / "agent")
    specs = [{**spec, "task_checksum": "e" * 64} if spec["task"] == "test-002" else spec
             for spec in __import__("tests.harbor_jobs", fromlist=["specs_from_summary"]).specs_from_summary(SUMMARIES["keep"])]
    cand_job = stage_project(write_job(tmp_path / "cj", specs, name="cj"), candidate)
    assert summarize(loop, run, base_job, tmp_path / "b.json").code == 0
    assert summarize(loop, run, cand_job, tmp_path / "c.json", arm="A").code == 0
    done = compare(loop, run, tmp_path / "b.json", tmp_path / "c.json")
    assert done.code == 2 and done.key == "tasks-differ" and "test-002" in done.err


def test_a_candidate_measured_with_another_model_is_refused_unless_the_lever_is_the_model(loop, run, tmp_path):
    candidate = edited_candidate(loop, run)
    base_job = stage_project(job_from_summary(tmp_path / "bj", SUMMARIES["baseline"]), run / "round-0" / "agent")
    cand_job = stage_project(job_from_summary(tmp_path / "cj", SUMMARIES["keep"], model="another-model"), candidate)
    assert summarize(loop, run, base_job, tmp_path / "b.json").code == 0
    assert summarize(loop, run, cand_job, tmp_path / "c.json", arm="A").code == 0
    done = compare(loop, run, tmp_path / "b.json", tmp_path / "c.json")
    assert done.code == 2 and done.key == "runner-differs" and "another-model" in done.err and "synthetic-model" in done.err


def test_another_model_is_said_where_the_lever_is_the_model(loop, run, tmp_path):
    assert make_card(loop, run, "M", lever="model", approved=True).code == 0
    edit(candidate_agent(run, "M") / "agent.yaml", "model: synthetic-model-a", "model: synthetic-model-b")
    base_job = stage_project(job_from_summary(tmp_path / "bj", SUMMARIES["baseline"]), run / "round-0" / "agent")
    cand_job = stage_project(job_from_summary(tmp_path / "cj", SUMMARIES["keep"], model="another-model"), candidate_agent(run, "M"))
    assert summarize(loop, run, base_job, tmp_path / "b.json").code == 0
    assert summarize(loop, run, cand_job, tmp_path / "c.json", arm="M").code == 0
    done = compare(loop, run, tmp_path / "b.json", tmp_path / "c.json", name="M")
    assert done.code == 0 and "advisory: the two jobs ran with another model (baseline synthetic-model, candidate another-model)" in done.out


def test_another_endpoint_or_harbor_is_an_advisory_and_not_a_refusal(loop, run, tmp_path):
    candidate = edited_candidate(loop, run)
    base_job = stage_project(job_from_summary(tmp_path / "bj", SUMMARIES["baseline"]), run / "round-0" / "agent")
    cand_job = stage_project(job_from_summary(tmp_path / "cj", SUMMARIES["keep"], base_url="http://elsewhere.example/v1", harbor="0.28.0"),
                             candidate)
    assert summarize(loop, run, base_job, tmp_path / "b.json").code == 0
    assert summarize(loop, run, cand_job, tmp_path / "c.json", arm="A").code == 0
    done = compare(loop, run, tmp_path / "b.json", tmp_path / "c.json")
    assert done.code == 0 and "another endpoint" in done.out and "another Harbor version" in done.out


def test_a_base_url_is_recorded_as_a_host_and_never_with_its_key(loop, run, tmp_path):
    job = job_from_summary(tmp_path / "j", SUMMARIES["baseline"], base_url="https://user:sk-secret@models.example:9443/v1?key=abc")
    assert summarize(loop, run, job, tmp_path / "s.json", agent=run / "round-0" / "agent").code == 0
    (entry,) = entries(run, "summary")
    assert entry["runner"]["base_url"] == "https://models.example:9443" and "secret" not in (run / "ledger.jsonl").read_text(encoding="utf-8")


def runner_of(loop, run, tmp_path, **job):
    """The runner the ledger holds for a baseline job summarised with the config.json that `job` describes."""
    job_folder = job_from_summary(tmp_path / "j", SUMMARIES["baseline"], **job)
    assert summarize(loop, run, job_folder, tmp_path / "s.json", agent=run / "round-0" / "agent").code == 0
    (entry,) = entries(run, "summary")
    return entry["runner"]


def test_the_agents_options_are_recorded_by_name_and_never_by_value(loop, run, tmp_path):
    """An option can change what a control says (`--ak pool=` hands CiteAll another list of references), so the runner keeps the
    names of the agent's kwargs: a value may be a key, a path or a sentence, and is never kept."""
    runner = runner_of(loop, run, tmp_path, options={"kwargs": {"refusal": "sk-secret-words", "pool": "/private/one-ref.json"}})
    assert runner["agent_kwargs"] == ["pool", "refusal"]
    text = (run / "ledger.jsonl").read_text(encoding="utf-8")
    assert "secret" not in text and "one-ref" not in text


@pytest.mark.parametrize("options", [{}, {"kwargs": {}}, {"kwargs": None, "import_path": None}, {"kwargs": [], "import_path": ""}])
def test_a_job_with_no_option_records_none(loop, run, tmp_path, options):
    assert runner_of(loop, run, tmp_path, options=options) == {
        "harbor": "0.27.0", "agent": "langgraph", "model": "synthetic-model", "base_url": "http://models.example:8000"}


def test_an_import_path_is_recorded_beside_the_name(loop, run, tmp_path):
    """Harbor imports the class of `import_path` when it is set, whatever the name says (its factory takes a built-in name first,
    then the import path, and a name with a colon is an import path only where none is given), so the runner keeps both."""
    runner = runner_of(loop, run, tmp_path, agent="sai_controls:CiteAll", options={"import_path": "other_module:Agent"})
    assert runner["agent"] == "sai_controls:CiteAll" and runner["import_path"] == "other_module:Agent"


@pytest.mark.parametrize("kwargs", [["pool"], "pool=x", 7, {"a\nb": 1}, {"x" * 300: 1}])
def test_options_that_cannot_be_named_are_still_recorded_as_there(loop, run, tmp_path, kwargs):
    """Presence is never lost: kwargs that are no object, or have a name that is no plain line, read as the name `?`."""
    assert runner_of(loop, run, tmp_path, options={"kwargs": kwargs})["agent_kwargs"] == ["?"]


def test_a_long_list_of_options_is_cut_to_its_first_twenty_names(loop, run, tmp_path):
    names = runner_of(loop, run, tmp_path, options={"kwargs": {f"k{n:02d}": n for n in range(30)}})["agent_kwargs"]
    assert names == [f"k{n:02d}" for n in range(20)]


def test_an_import_path_that_is_no_plain_line_is_recorded_as_there(loop, run, tmp_path):
    assert runner_of(loop, run, tmp_path, options={"import_path": "a\nb"})["import_path"] == "?"


def test_an_attempts_override_is_said_in_the_compare(loop, run, tmp_path):
    candidate = edited_candidate(loop, run)

    def thrice(summary):
        return {**summary, "trials": [*summary["trials"], *({**t, "attempt": 3} for t in summary["trials"] if t["attempt"] == 2)]}
    base_job = stage_project(job_from_summary(tmp_path / "bj", thrice(SUMMARIES["baseline"])), run / "round-0" / "agent")
    cand_job = stage_project(job_from_summary(tmp_path / "cj", thrice(SUMMARIES["keep"])), candidate)
    for job, out, arm in ((base_job, "b", "baseline"), (cand_job, "c", "A")):
        done = summarize(loop, run, job, tmp_path / f"{out}.json", arm=arm, extra=("--attempts-override=three attempts were asked for",))
        assert done.code == 0, done.err
    done = compare(loop, run, tmp_path / "b.json", tmp_path / "c.json")
    assert done.code == 0 and "was made with --attempts-override: three attempts were asked for" in done.out


# a compare record is never replaced

def test_a_second_compare_needs_a_reason_and_keeps_the_first(loop, run, pair, tmp_path):
    from tests.helpers import record_clean_controls
    assert record_clean_controls(loop, run, tmp_path).code == 0         # recorded, so no compare is made without the controls
    done = compare(loop, run, pair[0], pair[1])
    assert done.code == 0
    first = (run / "round-0" / "compare-A.json").read_text(encoding="utf-8")
    again = compare(loop, run, pair[0], pair[1])
    assert again.code == 2 and again.key == "compare-exists" and "--again" in again.err and "--by" in again.err
    assert (run / "round-0" / "compare-A.json").read_text(encoding="utf-8") == first
    done = compare(loop, run, pair[0], pair[1], "--again=the first job lost a trial to the gateway")
    assert done.code == 0
    assert (run / "round-0" / "compare-A-1.json").read_text(encoding="utf-8") == first and (run / "round-0" / "compare-A-1.md").is_file()
    assert read_json(run / "round-0" / "compare-A.json")["again"] == "the first job lost a trial to the gateway"
    assert [entry["again"] for entry in entries(run, "compare")] == [None, "the first job lost a trial to the gateway"]
    assert [entry["by"] for entry in entries(run, "compare")] == [None, TEST_ROLE]
    log = (run / "LOG.md").read_text(encoding="utf-8")
    assert log.count("compare A:") == 2 and "again: the first job lost a trial to the gateway" in log


def test_a_compare_is_held_to_its_hash_by_accept(loop, run, pair):
    assert loop("scan-diff", run, "--round=0", "--candidate=A").code == 0
    assert compare(loop, run, pair[0], pair[1]).code == 0
    record = run / "round-0" / "compare-A.json"
    edit(record, '"decision": "KEEP"', '"decision": "KEEP", "edited": true')
    done = loop("accept", run, "--round=0", "--candidate=A")
    assert done.code == 2 and done.key == "compare-edited" and not (run / "round-1").exists()
    assert "isn't what `sai-loop compare` wrote" in loop("status", run).out
    again = compare(loop, run, pair[0], pair[1], "--again=the record was edited")
    assert again.code == 0 and loop("accept", run, "--round=0", "--candidate=A").code == 0


def test_a_drop_edited_into_a_keep_is_not_accepted(loop, run, pair, tmp_path):
    """The probe: change the record of a compare that said DROP so that it says KEEP."""
    assert loop("scan-diff", run, "--round=0", "--candidate=A").code == 0
    worse = job_from_summary(tmp_path / "wj", SUMMARIES["fewer-passes"], name="wj")
    stage_project(worse, candidate_agent(run))
    assert summarize(loop, run, worse, tmp_path / "w.json", arm="A").code == 0
    assert compare(loop, run, pair[0], tmp_path / "w.json").out.splitlines()[0] == "compare: DROP"
    edit(run / "round-0" / "compare-A.json", '"decision": "DROP"', '"decision": "KEEP"')
    done = loop("accept", run, "--round=0", "--candidate=A")
    assert done.code == 2 and done.key == "compare-edited"
    assert loop("accept", run, "--round=0", "--candidate=A", "--by-judgement=the person's reasons").key == "compare-edited"


def test_the_decision_records_the_compare_and_the_ledger_it_saw(loop, run, pair):
    assert loop("scan-diff", run, "--round=0", "--candidate=A").code == 0
    assert compare(loop, run, pair[0], pair[1]).code == 0
    assert loop("accept", run, "--round=0", "--candidate=A").code == 0
    decision = read_json(run / "round-0" / "decision.json")
    assert decision["compare_sha256"] == sha256_of(run / "round-0" / "compare-A.json")
    assert decision["ledger_head_sha256"] == ledger.head(Run.open(run))
    assert entries(run, "decision")[0]["compare_sha256"] == decision["compare_sha256"]


# what final accepts

def test_final_takes_only_registered_summaries_of_the_agents_the_holdout_names(loop, run, tmp_path):
    candidate = edited_candidate(loop, run)
    assert loop("accept", run, "--round=0", "--candidate=A", "--by-judgement=the person's call, for the test").code == 0
    assert loop("accept", run, "--round=1", "--none").code == 0
    assert loop("holdout", run, "--early=the test reads it before the loop is over").code == 0
    assert tree_sha256_as_run(run / "round-2" / "agent") == tree_sha256_as_run(candidate)
    assert tree_sha256_as_run(run / "round-2" / "agent") != tree_sha256_as_run(run / "round-0" / "agent")
    specs = [{"task": task, "attempt": attempt, "rewards": OK} for task in ("hold-001", "hold-002") for attempt in (1, 2, 3)]
    base_job = stage_project(write_job(tmp_path / "bj", specs, name="bj"), run / "round-0" / "agent")
    fin_job = stage_project(write_job(tmp_path / "fj", specs, name="fj"), run / "round-2" / "agent")
    assert summarize(loop, run, base_job, tmp_path / "b.json", split="holdout").code == 0
    assert summarize(loop, run, fin_job, tmp_path / "f.json", split="holdout", arm="final").code == 0
    forged = write(tmp_path / "forged.json", json.dumps({**read_json(tmp_path / "f.json"), "job": "forged"}))
    done = loop("final", run, f"--baseline={tmp_path / 'b.json'}", f"--final={forged}")
    assert done.code == 2 and done.key == "summary-unregistered"
    swapped = loop("final", run, f"--baseline={tmp_path / 'f.json'}", f"--final={tmp_path / 'b.json'}")
    assert swapped.code == 2 and swapped.key == "summary-agent" and "baseline agent" in swapped.err
    done = loop("final", run, f"--baseline={tmp_path / 'b.json'}", f"--final={tmp_path / 'f.json'}")
    assert done.code == 0, done.err
    assert not (run / "final-1.json").exists() and read_json(run / "final.json")["n"] == 1


def test_the_summary_contract_lets_a_trial_name_where_it_was_read():
    from sai_loop.summary import parse_summary
    data = {**SUMMARIES["baseline"], "trials": [{**SUMMARIES["baseline"]["trials"][0], "trial": "test-001__0011Zq"}]
            + SUMMARIES["baseline"]["trials"][1:]}
    assert parse_summary(data, "s").trials[0].trial == "test-001__0011Zq"
    data["trials"][0]["trial"] = "two\nlines"
    from sai_loop.refusals import Refusal
    with pytest.raises(Refusal):
        parse_summary(data, "s")


def test_the_whole_path_runs_on_what_summarize_registered(loop, run, pair):
    """Scan, compare and accept, with nothing registered but what summarize wrote."""
    assert loop("scan-diff", run, "--round=0", "--candidate=A").code == 0
    done = compare(loop, run, pair[0], pair[1])
    assert done.out.splitlines()[0] == "compare: KEEP"
    assert loop("accept", run, "--round=0", "--candidate=A").code == 0


def test_the_ledger_entries_are_documented_field_by_field(loop, run, pair):
    from tests.test_docs import documented
    assert loop("scan-diff", run, "--round=0", "--candidate=A").code == 0
    assert compare(loop, run, pair[0], pair[1]).code == 0
    assert loop("accept", run, "--round=0", "--candidate=A").code == 0
    from tests.helpers import record_clean_controls
    assert record_clean_controls(loop, run, run.parent / "controls-files").code == 0
    common = {"n", "at", "kind", "prev"}
    by_kind = {kind: set(entries(run, kind)[0]) - common for kind in ("init", "summary", "compare", "decision", "controls")}
    for kind, heading in (("init", "### An init entry"), ("summary", "### A summary entry"), ("compare", "### A compare entry"),
                          ("decision", "### A decision entry"), ("controls", "### A controls entry")):
        assert documented(heading) == by_kind[kind], kind


def test_summarize_needs_the_run_frozen_whole_not_only_its_rules(loop, run, world, tmp_path):
    """A task moved or changed after init would change which trials belong to which split: the freeze is checked, as traces does."""
    job = job_from_summary(tmp_path / "j", SUMMARIES["baseline"])
    write(world.test / "test-001" / "instruction.md", "A task that was changed after the run was made.\n")
    done = summarize(loop, run, job, tmp_path / "s.json", agent=run / "round-0" / "agent")
    assert done.code == 2 and done.key == "frozen-changed" and "tasks.test" in done.err and not (tmp_path / "s.json").exists()
