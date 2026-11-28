"""scan-diff: a candidate may change one lever's surfaces and nothing specific to a task. It compares round-N/agent with the
candidate's copy, and its report names the kind, the task and file:line of a finding, never the text it matched, because
the report may reach an experimenter who must not see the test or holdout tasks."""
from __future__ import annotations

import json
import shutil

import pytest
from sai_loop.hashing import tree_sha256

from tests.helpers import candidate_agent, edit, make_card, read_json, write

PROMPT_LINE = "  Ask one clarifying question when the request is ambiguous."
TEST_002 = "A buyer reports that a parcel shows as delivered but never arrived and asks how the shop handles lost parcels."


def scan(loop, run, name="A", round_=0):
    return loop("scan-diff", run, "--round", round_, "--candidate", name)


def prepared(loop, run, lever="prompt", **card_args):
    assert make_card(loop, run, lever=lever, **card_args).code == 0
    return candidate_agent(run)


def findings(done):
    return [line for line in done.out.splitlines() if line.split(" ")[0].rstrip(":") in (
        "lever", "unscoped", "no-change", "agent-yaml", "symlink", "unscannable", "task-id", "expected-value",
        "instruction-text")]


# one lever

def test_a_prompt_change_passes_for_the_prompt_lever(loop, run):
    agent = prepared(loop, run)
    edit(agent / "agent.yaml", PROMPT_LINE, PROMPT_LINE + "\n  Name the policy id in every answer.")
    done = scan(loop, run)
    assert done.code == 0, done.out + done.err
    assert "changed: agent.yaml" in done.out and done.out.splitlines()[-1] == "scan-diff: clean"


def test_a_new_prompt_file_passes_for_the_prompt_lever(loop, run):
    agent = prepared(loop, run)
    write(agent / "prompts" / "closing.md", "End by asking whether the answer helped.\n")
    assert scan(loop, run).code == 0


def test_removing_a_file_of_the_lever_passes(loop, run):
    agent = prepared(loop, run)
    (agent / "prompts" / "greeting.md").unlink()
    done = scan(loop, run)
    assert done.code == 0 and "changed: prompts/greeting.md" in done.out


def test_a_skill_edit_under_the_prompt_lever_is_a_finding(loop, run):
    agent = prepared(loop, run)
    edit(agent / "skills" / "clause-quote" / "SKILL.md", "in one sentence", "in two sentences")
    done = scan(loop, run)
    assert done.code == 1
    assert findings(done) == ["lever  skills/clause-quote/SKILL.md: belongs to skill, but the card says prompt"]
    assert done.out.splitlines()[-1] == "scan-diff: 1 findings"


def test_agent_yaml_is_checked_key_by_key(loop, run):
    agent = prepared(loop, run)
    edit(agent / "agent.yaml", PROMPT_LINE, PROMPT_LINE + "\n  Name the policy id in every answer.")
    edit(agent / "agent.yaml", "temperature: 0.2", "temperature: 0.9")
    done = scan(loop, run)
    assert done.code == 1
    assert findings(done) == ["unscoped  agent.yaml (key temperature): belongs to no lever"]            # unclassified, not context


@pytest.mark.parametrize("lever,path,old,new", [
    ("routing", "agent.yaml", "quote the clause you found.", "quote the clause and its policy id."),
    ("context", "agent.yaml", "summarize_after_turns: 12", "summarize_after_turns: 20"),
    ("skill", "skills/clause-quote/SKILL.md", "in one sentence", "in two sentences"),
    ("tool", "tools.yaml", "Search the shop's policy folder", "Search the shop's policy folder, newest first"),
    ("middleware", "middleware.py", "MIDDLEWARE: list = []", "MIDDLEWARE: list = []  # a hook goes here"),
    ("prompt", "prompts/greeting.md", "say you can help", "say that you can help"),
])
def test_each_lever_may_change_its_own_surface(loop, run, lever, path, old, new):
    agent = prepared(loop, run, lever)
    edit(agent / path, old, new)
    done = scan(loop, run)
    assert done.code == 0, done.out
    assert f"changed: {path}" in done.out


def test_a_new_skill_belongs_to_the_skill_lever(loop, run):
    agent = prepared(loop, run, "skill")
    write(agent / "skills" / "escalate" / "SKILL.md", "---\nname: escalate\n---\n\nHand over when the policy is silent.\n")
    assert scan(loop, run).code == 0


def test_the_model_lever_changes_the_model_key_and_the_name_is_a_label(loop, run):
    agent = prepared(loop, run, "model", approved=True)
    edit(agent / "agent.yaml", "model: synthetic-model-a", "model: synthetic-model-b")
    edit(agent / "agent.yaml", "name: helpdesk-agent", "name: helpdesk-agent-a")
    assert scan(loop, run).code == 0


def test_the_name_may_change_under_any_lever(loop, run):
    agent = prepared(loop, run)
    edit(agent / "agent.yaml", "name: helpdesk-agent", "name: helpdesk-agent-a")
    edit(agent / "agent.yaml", PROMPT_LINE, PROMPT_LINE + "\n  Name the policy id in every answer.")
    assert scan(loop, run).code == 0


def test_a_change_of_the_name_alone_changes_nothing(loop, run):
    agent = prepared(loop, run)
    edit(agent / "agent.yaml", "name: helpdesk-agent", "name: helpdesk-agent-a")
    done = scan(loop, run)
    assert done.code == 1 and findings(done)[0].startswith("no-change")


def test_the_model_key_under_the_prompt_lever_is_a_finding(loop, run):
    agent = prepared(loop, run)
    edit(agent / "agent.yaml", "model: synthetic-model-a", "model: synthetic-model-b")
    done = scan(loop, run)
    assert done.code == 1 and "agent.yaml (key model): belongs to model" in findings(done)[0]


def test_a_file_no_lever_owns_is_a_finding(loop, run):
    agent = prepared(loop, run)
    write(agent / "README.md", "Notes on this candidate.\n")
    done = scan(loop, run)
    assert done.code == 1 and findings(done) == ["unscoped  README.md: belongs to no lever"]


def test_a_candidate_with_no_change_is_a_finding(loop, run):
    prepared(loop, run)
    done = scan(loop, run)
    assert done.code == 1 and findings(done) == ["no-change: the candidate is the agent under study"]


def test_two_levers_changed_at_once_list_each_other_lever(loop, run):
    agent = prepared(loop, run, "skill")
    edit(agent / "skills" / "clause-quote" / "SKILL.md", "in one sentence", "in two sentences")
    edit(agent / "middleware.py", "MIDDLEWARE: list = []", "MIDDLEWARE: list = []  # hook")
    write(agent / "tools.yaml", "tools: []\n")
    done = scan(loop, run)
    assert done.code == 1
    assert findings(done) == ["lever  middleware.py: belongs to middleware, but the card says skill",
                              "lever  tools.yaml: belongs to tool, but the card says skill"]


def test_an_unreadable_agent_yaml_is_a_finding(loop, run):
    agent = prepared(loop, run)
    (agent / "agent.yaml").write_text("system_prompt: [unclosed\n", encoding="utf-8")
    done = scan(loop, run)
    assert done.code == 1 and findings(done)[0].startswith("agent-yaml")
    (agent / "agent.yaml").write_text("- just\n- a list\n", encoding="utf-8")
    assert findings(scan(loop, run))[0].startswith("agent-yaml")


def test_a_symlink_is_a_finding(loop, run, tmp_path):
    agent = prepared(loop, run, "skill")
    (agent / "skills" / "linked").symlink_to(tmp_path)
    done = scan(loop, run)
    assert done.code == 1 and findings(done) == ["symlink  skills/linked: a link can reach what the run must hide"]


def test_a_file_that_cannot_be_read_as_text_is_a_finding(loop, run):
    agent = prepared(loop, run, "skill")
    (agent / "skills" / "blob.bin").write_bytes(b"\xff\xfe\x00binary")
    done = scan(loop, run)
    assert done.code == 1 and findings(done) == ["unscannable  skills/blob.bin: not text, so it can't be checked"]


# nothing specific to a task

def test_a_held_back_task_id_in_an_added_line_is_a_finding_with_its_task_and_line(loop, run):
    agent = prepared(loop, run)
    edit(agent / "agent.yaml", PROMPT_LINE, PROMPT_LINE + "\n  Remember what went wrong in test-001.")
    added = next(number for number, line in enumerate((agent / "agent.yaml").read_text(encoding="utf-8").splitlines(), 1)
                 if "went wrong" in line)
    done = scan(loop, run)
    assert done.code == 1
    lines = [line for line in done.out.splitlines() if "test-001" in line]
    assert lines == [f"task-id  agent.yaml:{added}: task test-001"]


def test_an_expected_value_is_a_finding_without_its_text(loop, run):
    agent = prepared(loop, run)
    write(agent / "prompts" / "rules.md", "Be brief.\nA refund within 14 days of delivery is the rule.\n")
    done = scan(loop, run)
    assert done.code == 1 and "expected-value  prompts/rules.md:2: task test-001" in done.out
    assert "14 days" not in done.out and "refund within" not in done.out


def test_instruction_text_is_a_finding_without_its_text(loop, run):
    agent = prepared(loop, run)
    words = TEST_002.split()
    write(agent / "prompts" / "examples.md", "Examples\n" + " ".join(words[3:12]) + "\n")
    done = scan(loop, run)
    assert done.code == 1 and "instruction-text  prompts/examples.md:2: task test-002" in done.out
    assert "parcel" not in done.out and "carrier" not in done.out and "delivered" not in done.out


def test_a_dev_task_is_protected_too(loop, run):
    agent = prepared(loop, run)
    write(agent / "prompts" / "examples.md", "Someone asks whether a gift card can be exchanged for cash after the "
                                             "holiday sale has ended.\n")
    done = scan(loop, run)
    assert done.code == 1 and "task dev-002" in done.out


def test_a_wrapped_copy_is_found_on_its_first_added_line(loop, run):
    agent = prepared(loop, run)
    words = TEST_002.split()
    write(agent / "prompts" / "e.md", "intro\n" + " ".join(words[:5]) + "\n" + " ".join(words[5:11]) + "\n")
    done = scan(loop, run)
    assert done.code == 1 and "instruction-text  prompts/e.md:2: task test-002" in done.out


def test_a_task_id_in_the_name_of_a_new_file_is_a_finding(loop, run):
    agent = prepared(loop, run)
    write(agent / "prompts" / "test-003.md", "Be concise.\n")
    done = scan(loop, run)
    assert done.code == 1 and "task-id  prompts/test-003.md: task test-003" in done.out


def test_what_the_baseline_already_held_is_not_the_candidates(loop, run, world, tmp_path):
    edit(world.agent / "prompts" / "greeting.md", "Greet the customer", "Greet the customer (see test-001)")
    made = loop(*world.init_argv(tmp_path / "runs" / "dirty"))
    assert made.code == 0
    dirty = tmp_path / "runs" / "dirty"
    assert make_card(loop, dirty).code == 0
    write(candidate_agent(dirty) / "prompts" / "closing.md", "End by asking whether the answer helped.\n")
    assert scan(loop, dirty).code == 0
    edit(candidate_agent(dirty) / "prompts" / "greeting.md", "Greet the customer (see test-001)",
         "Greet the customer (see test-001 and test-002)")
    done = scan(loop, dirty)
    assert done.code == 1 and "task test-002" in done.out and "task test-001" not in done.out


def test_moving_a_line_adds_no_content(loop, run, world, tmp_path):
    edit(world.agent / "prompts" / "greeting.md", "Greet", "A note naming test-001.\nGreet")
    assert loop(*world.init_argv(tmp_path / "runs" / "moved")).code == 0
    moved = tmp_path / "runs" / "moved"
    make_card(loop, moved)
    greeting = candidate_agent(moved) / "prompts" / "greeting.md"
    lines = greeting.read_text(encoding="utf-8").splitlines()
    greeting.write_text("\n".join(reversed(lines)) + "\n", encoding="utf-8")
    assert scan(loop, moved).code == 0


def test_the_findings_shown_are_cut_with_a_count(loop, run):
    agent = prepared(loop, run)
    write(agent / "prompts" / "many.md", "".join(f"line {number} test-001\n" for number in range(60)))
    done = scan(loop, run)
    assert done.code == 1 and len(findings(done)) == 50 and "and 10 more findings" in done.out
    assert done.out.splitlines()[-1] == "scan-diff: 60 findings"


def test_the_report_states_what_was_protected_by_counts_only(loop, run):
    agent = prepared(loop, run)
    edit(agent / "agent.yaml", PROMPT_LINE, PROMPT_LINE + "\n  Name the policy id in every answer.")
    done = scan(loop, run)
    line = next(line for line in done.out.splitlines() if line.startswith("protected:"))
    assert "ids" in line and "expected values" in line and "too short" in line and "shingles" in line
    assert "left out as common" in line


# the record and the refusals

def test_scan_json_records_the_scan_without_text(loop, run):
    agent = prepared(loop, run)
    write(agent / "prompts" / "rules.md", "A refund within 14 days of delivery is the rule.\n")
    scan(loop, run)
    record = read_json(run / "round-0" / "candidates" / "A" / "scan.json")
    assert record["schema"] == "sai-loop/scan/1" and record["lever"] == "prompt" and record["clean"] is False
    assert record["candidate_tree_sha256"] == tree_sha256(agent)
    assert record["baseline_tree_sha256"] == tree_sha256(run / "round-0" / "agent")
    assert record["changed"] == ["prompts/rules.md"]
    assert {key for finding in record["findings"] for key in finding} == {"kind", "file", "line", "task", "detail"}
    assert "14 days" not in json.dumps(record)


def test_a_finding_on_a_key_names_the_key_in_the_record(loop, run):
    agent = prepared(loop, run)
    edit(agent / "agent.yaml", "temperature: 0.2", "temperature: 0.9")
    scan(loop, run)
    record = read_json(run / "round-0" / "candidates" / "A" / "scan.json")
    assert record["findings"] == [{"kind": "unscoped", "file": "agent.yaml", "line": None, "task": None,
                                   "detail": "key temperature: belongs to no lever"}]


def test_a_clean_scan_is_recorded_as_clean(loop, run):
    agent = prepared(loop, run)
    write(agent / "prompts" / "closing.md", "End by asking whether the answer helped.\n")
    scan(loop, run)
    record = read_json(run / "round-0" / "candidates" / "A" / "scan.json")
    assert record["clean"] is True and record["findings"] == []


def test_a_candidate_without_a_card_is_refused(loop, run):
    shutil.copytree(run / "round-0" / "agent", candidate_agent(run))
    done = scan(loop, run)
    assert done.code == 2 and done.key == "no-card" and "sai-loop card" in done.err


def test_a_card_without_its_agent_is_refused(loop, run):
    prepared(loop, run)
    shutil.rmtree(candidate_agent(run))
    done = scan(loop, run)
    assert done.code == 2 and done.key == "no-candidate-agent" and "round-0/candidates/A/agent" in done.err


def test_a_changed_frozen_item_stops_the_scan(loop, run, world):
    prepared(loop, run)
    write(world.test / "test-001" / "tests" / "expected.json", "{}")
    done = scan(loop, run)
    assert done.code == 2 and done.key == "frozen-changed" and "tasks.test" in done.err and "restore" in done.err
    assert not (run / "round-0" / "candidates" / "A" / "scan.json").exists()


def test_a_scan_does_not_change_the_agents(loop, run):
    agent = prepared(loop, run)
    write(agent / "prompts" / "closing.md", "End by asking whether the answer helped.\n")
    before = (tree_sha256(agent), tree_sha256(run / "round-0" / "agent"))
    scan(loop, run)
    assert (tree_sha256(agent), tree_sha256(run / "round-0" / "agent")) == before


@pytest.mark.parametrize("name", ["../x", "a/b", "", ".hidden"])
def test_every_command_that_takes_a_candidate_checks_its_name(loop, run, tmp_path, name):
    files = {"b": tmp_path / "b.json"}
    done = loop("scan-diff", run, "--round=0", f"--candidate={name}")
    assert done.code == 2 and done.key == "candidate-name"
    done = loop("compare", run, "--round=0", f"--candidate={name}", f"--baseline={files['b']}", f"--against={files['b']}")
    assert done.code == 2 and done.key == "candidate-name"
    done = loop("accept", run, "--round=0", f"--candidate={name}")
    assert done.code == 2 and done.key == "candidate-name"
