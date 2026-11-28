"""rescope: the one way to change which levers a candidate may use, and where each lever's surfaces are, once a run has
begun. It is the human's step: rules.yaml stays sealed, the new seal is recorded with an audit entry (old and new, the
reason, the hashes before and after), LOG.md says what changed, and nothing changes while a candidate waits to be measured."""
from __future__ import annotations

import json

import pytest
import yaml
from sai_loop import workspace
from sai_loop.hashing import sha256_text
from sai_loop.rules import DEFAULT_SURFACES

from tests.helpers import NOW, TEST_ROLE, candidate_agent, drive, make_card, read_json, read_yaml, write

REASON = "Tools are the data team's: this run changes prompts, skills and middleware only."


def rescope(loop, run, *levers, surfaces=None, reason=REASON):
    argv = ["rescope", run]
    if levers:
        argv += ["--lever", *levers]
    if surfaces is not None:
        argv.append(f"--surfaces={surfaces}")
    argv.append(f"--reason={reason}")
    return loop(*argv)


def history(run):
    return [json.loads(line) for line in (run / "frozen" / "rules-history.jsonl").read_text(encoding="utf-8").splitlines()]


def test_init_starts_the_history(run):
    (genesis,) = history(run)
    seal = sha256_text((run / "frozen" / "rules.json").read_text(encoding="utf-8"))
    assert genesis == {"n": 0, "at": NOW, "reason": "init", "before_sha256": None, "after_sha256": seal,
                       "change_scope": {}, "surfaces": {}, "gain_alpha": {}}


def test_the_whole_of_the_rules_is_sealed(run):
    sealed = read_json(run / "frozen" / "rules.json")
    assert set(sealed) == set(read_yaml(run / "rules.yaml"))
    assert sealed["change_scope"]["model"] == "with-approval" and sealed["surfaces"]["prompt"] == DEFAULT_SURFACES["prompt"]


def test_a_lever_is_turned_off_and_the_change_is_recorded(loop, run):
    done = rescope(loop, run, "tool=no", "model=yes")
    assert done.code == 0, done.err
    assert "rescoped: tool yes -> no; model with-approval -> yes" in done.out and "rules-history.jsonl entry 1" in done.out
    scope = read_yaml(run / "rules.yaml")["change_scope"]
    assert scope["tool"] == "no" and scope["model"] == "yes" and scope["prompt"] == "yes"
    assert loop("verify-frozen", run).code == 0
    old, new = history(run)
    seal = sha256_text((run / "frozen" / "rules.json").read_text(encoding="utf-8"))
    assert new == {"n": 1, "at": NOW, "reason": REASON, "by": TEST_ROLE, "before_sha256": old["after_sha256"], "after_sha256": seal,
                   "change_scope": {"model": {"old": "with-approval", "new": "yes"}, "tool": {"old": "yes", "new": "no"}},
                   "surfaces": {}, "gain_alpha": {}}
    assert seal != old["after_sha256"]


def test_the_log_says_old_and_new_and_why(loop, run):
    rescope(loop, run, "skill=with-approval")
    log = (run / "LOG.md").read_text(encoding="utf-8")
    assert f"- {NOW} [round 0] rescope: lever skill yes → with-approval; reason: {REASON}\n" in log


def test_a_new_scope_governs_the_next_card(loop, run):
    assert rescope(loop, run, "skill=no", "model=yes").code == 0
    assert make_card(loop, run, lever="skill").key == "lever-off"
    assert make_card(loop, run, lever="model").code == 0           # no longer with-approval: no --approved needed


def test_a_lever_made_with_approval_needs_it(loop, run):
    assert rescope(loop, run, "prompt=with-approval").code == 0
    assert make_card(loop, run, lever="prompt").key == "lever-approval"
    assert make_card(loop, run, lever="prompt", approved=True).code == 0


def test_levers_are_given_one_flag_or_several(loop, run):
    argv = ["rescope", run, "--lever", "tool=no", "--lever", "skill=no", f"--reason={REASON}"]
    assert loop(*argv).code == 0
    scope = read_yaml(run / "rules.yaml")["change_scope"]
    assert scope["tool"] == "no" and scope["skill"] == "no"


def test_surfaces_replace_those_of_the_levers_a_file_names(loop, run, tmp_path):
    file = write(tmp_path / "surfaces.yaml", "prompt:\n  - agent.yaml#system_prompt\n  - prompts/**\n  - docs/**\n"
                                             "tool: []\n")
    done = rescope(loop, run, surfaces=file)
    assert done.code == 0, done.err
    surfaces = read_yaml(run / "rules.yaml")["surfaces"]
    assert surfaces["prompt"] == ["agent.yaml#system_prompt", "prompts/**", "docs/**"] and surfaces["tool"] == []
    assert surfaces["skill"] == DEFAULT_SURFACES["skill"]
    assert loop("verify-frozen", run).code == 0
    entry = history(run)[-1]
    assert entry["surfaces"]["prompt"] == {"old": DEFAULT_SURFACES["prompt"], "new": surfaces["prompt"]}
    assert entry["change_scope"] == {} and "tool [tools.yaml, tools/**] → []" in (run / "LOG.md").read_text(encoding="utf-8")


def test_scan_diff_reads_the_new_surfaces(loop, run, tmp_path):
    make_card(loop, run)
    write(candidate_agent(run) / "docs" / "notes.md", "Keep answers short.\n")
    assert loop("scan-diff", run, "--round=0", "--candidate=A").code == 1          # docs/ belongs to no lever yet
    assert loop("accept", run, "--round=0", "--none").code == 0
    file = write(tmp_path / "surfaces.yaml", "prompt: [agent.yaml#system_prompt, prompts/**, docs/**]\n")
    assert rescope(loop, run, surfaces=file).code == 0
    make_card(loop, run, "B", round_=1)
    write(candidate_agent(run, "B", 1) / "docs" / "notes.md", "Keep answers short.\n")
    assert loop("scan-diff", run, "--round=1", "--candidate=B").code == 0


def test_a_surfaces_file_may_hold_the_section_under_its_name(loop, run, tmp_path):
    file = write(tmp_path / "rules-part.yaml", "surfaces:\n  skill: [skills/**, extra-skills/**]\n")
    assert rescope(loop, run, surfaces=file).code == 0
    assert read_yaml(run / "rules.yaml")["surfaces"]["skill"] == ["skills/**", "extra-skills/**"]


def test_levers_and_surfaces_in_one_entry(loop, run, tmp_path):
    file = write(tmp_path / "s.yaml", "skill: [skills/**, more/**]\n")
    assert rescope(loop, run, "tool=no", surfaces=file).code == 0
    (_, entry) = history(run)
    assert set(entry["change_scope"]) == {"tool"} and set(entry["surfaces"]) == {"skill"}


def test_two_rescopes_make_a_chain(loop, run):
    rescope(loop, run, "tool=no")
    rescope(loop, run, "tool=yes", reason="The data team agreed to tool changes after all.")
    entries = history(run)
    assert [entry["n"] for entry in entries] == [0, 1, 2]
    assert entries[1]["before_sha256"] == entries[0]["after_sha256"] and entries[2]["before_sha256"] == entries[1]["after_sha256"]
    assert loop("verify-frozen", run).code == 0


def test_the_other_sealed_fields_do_not_move(loop, run):
    before = {key: value for key, value in read_json(run / "frozen" / "rules.json").items()
              if key not in ("change_scope", "surfaces")}
    rescope(loop, run, "tool=no")
    after = {key: value for key, value in read_json(run / "frozen" / "rules.json").items()
             if key not in ("change_scope", "surfaces")}
    assert before == after


@pytest.mark.parametrize("levers,problem", [
    (("memory=no",), "isn't a lever"), (("tool",), "lever=scope"), (("tool=maybe",), "yes, no or with-approval"),
    (("tool=no", "tool=yes"), "twice"), (("=no",), "lever=scope"), (("tool=yes",), "changes nothing")])
def test_a_lever_argument_that_cannot_work_is_refused(loop, run, levers, problem):
    done = rescope(loop, run, *levers)
    assert done.code == 2 and done.key in ("bad-input", "unknown-lever") and problem in done.err
    assert len(history(run)) == 1 and read_yaml(run / "rules.yaml")["change_scope"]["tool"] == "yes"


def test_nothing_to_change_is_refused(loop, run):
    done = loop("rescope", run, f"--reason={REASON}")
    assert done.code == 2 and done.key == "bad-input" and "--lever" in done.err and "--surfaces" in done.err


@pytest.mark.parametrize("content", ["- a list\n", "memory: [x]\n", "prompt: x\n", "prompt: [1]\n", "prompt: ['/etc/**']\n",
                                     "prompt: ['../x/**']\n", "prompt: ['a/../b']\n", "prompt: ['#key']\n",
                                     "prompt: ['file#']\n", "prompt: ['']\n", "prompt: ['a\\b']\n", "{oops\n", "prompt: ['a b\\nc']\n"])
def test_surfaces_that_cannot_work_are_refused(loop, run, tmp_path, content):
    done = rescope(loop, run, surfaces=write(tmp_path / "s.yaml", content))
    assert done.code == 2 and done.key in ("bad-input", "unknown-lever")
    assert "--surfaces" in done.err or done.key == "unknown-lever"
    assert len(history(run)) == 1


def test_a_missing_surfaces_file_is_refused(loop, run, tmp_path):
    done = rescope(loop, run, surfaces=tmp_path / "nowhere.yaml")
    assert done.code == 2 and done.key == "bad-input" and "nowhere.yaml" in done.err


# while a candidate waits

def test_a_candidate_not_yet_measured_stops_it(loop, run, tmp_path):
    make_card(loop, run)
    done = rescope(loop, run, "tool=no")
    assert done.code == 2 and done.key == "rescope-unmeasured" and "A" in done.err and "round 0" in done.err
    assert read_yaml(run / "rules.yaml")["change_scope"]["tool"] == "yes" and len(history(run)) == 1


def test_a_candidate_compared_does_not(loop, run, tmp_path):
    drive(loop, run, tmp_path, outcome="drop")
    assert rescope(loop, run, "tool=no").code == 0


def test_an_incomplete_compare_still_stops_it(loop, run, tmp_path):
    drive(loop, run, tmp_path, outcome="void")
    assert rescope(loop, run, "tool=no").key == "rescope-unmeasured"


def test_a_candidate_edited_since_it_was_measured_stops_it(loop, run, tmp_path):
    drive(loop, run, tmp_path)
    write(candidate_agent(run) / "prompts" / "later.md", "Added after the measurement.\n")
    assert rescope(loop, run, "tool=no").key == "rescope-unmeasured"


def test_a_closed_round_does_not(loop, run, tmp_path):
    make_card(loop, run)
    assert loop("accept", run, "--round=0", "--none").code == 0
    assert rescope(loop, run, "tool=no").code == 0


def test_the_rule_looks_at_the_open_round_only(loop, run, tmp_path):
    drive(loop, run, tmp_path)
    assert loop("accept", run, "--round=0", "--candidate=A").code == 0
    make_card(loop, run, "B", round_=1)
    done = rescope(loop, run, "tool=no")
    assert done.key == "rescope-unmeasured" and "round 1" in done.err and "B" in done.err


# it never launders a change

def test_rules_edited_by_hand_are_not_sealed_over(loop, run):
    edited = (run / "rules.yaml").read_text(encoding="utf-8").replace("rounds: 6", "rounds: 60")
    (run / "rules.yaml").write_text(edited, encoding="utf-8")
    done = rescope(loop, run, "tool=no")
    assert done.code == 2 and done.key == "frozen-changed" and "rules" in done.err
    assert read_json(run / "frozen" / "rules.json")["budget"]["rounds"] == 6 and len(history(run)) == 1


def test_a_changed_task_stops_it(loop, run, world):
    write(world.test / "test-001" / "tests" / "expected.json", "{}")
    assert rescope(loop, run, "tool=no").key == "frozen-changed"


@pytest.mark.parametrize("reason", ["", "two\nlines", "x" * 601])
def test_the_reason_is_one_short_line(loop, run, reason):
    done = rescope(loop, run, "tool=no", reason=reason)
    assert done.code == 2 and done.key == "text" and "reason" in done.err


def test_the_reason_may_not_hold_a_held_back_task(loop, run):
    done = rescope(loop, run, "tool=no", reason="Because test-001 needs a tool we do not have.")
    assert done.code == 2 and done.key == "leak" and "test-001" not in done.err


def test_a_surface_that_names_a_held_back_task_is_refused(loop, run, tmp_path):
    done = rescope(loop, run, surfaces=write(tmp_path / "s.yaml", "skill: [skills/test-001/**]\n"))
    assert done.code == 2 and done.key == "leak"


def test_the_decision_is_what_the_human_gave(loop, run):
    rescope(loop, run, "tool=no")
    assert yaml.safe_load((run / "rules.yaml").read_text(encoding="utf-8"))["schema"] == "sai-loop/rules/1"


def test_a_folder_that_is_not_a_run_is_refused(loop, tmp_path):
    done = loop("rescope", tmp_path, "--lever", "tool=no", f"--reason={REASON}")
    assert done.code == 2 and done.key == "not-a-run"


# it is one step, or it can be finished: a stop between two of its files leaves no run nothing can repair

JOURNAL = "rescope.pending.json"


def stop_at(monkeypatch, step):
    """Make the process stop (a Ctrl-C, a kill, a full disk) as it reaches the `step`-th of the files a rescope writes, 1 being
    its journal, 2 rules.yaml, 3 the seal and 4 the history; 5 stops it as it adds its line to LOG.md, and 6 as it takes the
    journal away, when everything else is done."""
    if step == 5:
        def stop(path, line):
            raise KeyboardInterrupt
        monkeypatch.setattr(workspace, "append_line", stop)
        return
    if step == 6:
        unlink = workspace.Path.unlink

        def stop_unlink(self, *args, **kwargs):
            if self.name == JOURNAL:
                raise KeyboardInterrupt
            unlink(self, *args, **kwargs)
        monkeypatch.setattr(workspace.Path, "unlink", stop_unlink)
        return
    real, calls = workspace.atomic_write, []

    def write(path, text):
        calls.append(path.name)
        if len(calls) == step:
            raise KeyboardInterrupt
        real(path, text)

    monkeypatch.setattr(workspace, "atomic_write", write)


def rescope_that_stops(loop, run, monkeypatch, step):
    stop_at(monkeypatch, step)
    with pytest.raises(KeyboardInterrupt):
        rescope(loop, run, "tool=no")
    monkeypatch.undo()


def rescope_lines(run):
    return [line for line in (run / "LOG.md").read_text(encoding="utf-8").splitlines() if "rescope: lever" in line]


@pytest.mark.parametrize("step", [2, 3, 4, 5, 6])
def test_a_rescope_that_stopped_is_finished_by_the_next_command(loop, run, monkeypatch, step):
    rescope_that_stops(loop, run, monkeypatch, step)
    assert (run / "frozen" / JOURNAL).is_file()
    done = loop("status", run)
    assert done.code == 0, done.err
    assert not (run / "frozen" / JOURNAL).exists()
    assert read_yaml(run / "rules.yaml")["change_scope"]["tool"] == "no"
    assert loop("verify-frozen", run).code == 0
    old, new = history(run)
    assert new["n"] == 1 and new["reason"] == REASON and new["before_sha256"] == old["after_sha256"]
    assert new["after_sha256"] == sha256_text((run / "frozen" / "rules.json").read_text(encoding="utf-8"))
    assert len(rescope_lines(run)) == 1
    assert "rescope finished after it stopped part-way" in (run / "LOG.md").read_text(encoding="utf-8")


def test_a_rescope_that_stopped_before_it_wrote_anything_changed_nothing(loop, run, monkeypatch):
    before = {name: (run / name).read_bytes() for name in ("rules.yaml", "frozen/rules.json", "frozen/rules-history.jsonl", "LOG.md")}
    rescope_that_stops(loop, run, monkeypatch, 1)
    assert not (run / "frozen" / JOURNAL).exists()
    assert {name: (run / name).read_bytes() for name in before} == before
    assert loop("verify-frozen", run).code == 0
    assert rescope(loop, run, "tool=no").code == 0


def test_the_journal_holds_the_step_before_any_of_its_files_change(loop, run, monkeypatch):
    before = (run / "rules.yaml").read_bytes()
    rescope_that_stops(loop, run, monkeypatch, 2)
    assert (run / "rules.yaml").read_bytes() == before
    journal = read_json(run / "frozen" / JOURNAL)
    assert set(journal["files"]) == {"rules.yaml", "frozen/rules.json", "frozen/rules-history.jsonl"}
    assert yaml.safe_load(journal["files"]["rules.yaml"]["text"])["change_scope"]["tool"] == "no"
    assert journal["files"]["rules.yaml"]["before_sha256"] == sha256_text(before.decode("utf-8"))
    assert "rescope: lever tool yes \u2192 no" in journal["log"] and journal["round"] == 0


def test_a_finished_rescope_leaves_no_journal_and_one_line(loop, run):
    assert rescope(loop, run, "tool=no").code == 0
    assert not (run / "frozen" / JOURNAL).exists()
    assert len(rescope_lines(run)) == 1 and "after it stopped" not in (run / "LOG.md").read_text(encoding="utf-8")


def test_a_stopped_rescope_is_not_finished_over_a_file_edited_since(loop, run, monkeypatch):
    rescope_that_stops(loop, run, monkeypatch, 3)
    edited = (run / "rules.yaml").read_text(encoding="utf-8").replace("rounds: 6", "rounds: 60")
    (run / "rules.yaml").write_text(edited, encoding="utf-8")
    seal, entries = (run / "frozen" / "rules.json").read_bytes(), history(run)
    done = loop("status", run)
    assert done.code == 2 and done.key == "rescope-interrupted" and "rules.yaml" in done.err
    assert (run / "frozen" / JOURNAL).is_file() and (run / "frozen" / "rules.json").read_bytes() == seal
    assert history(run) == entries and (run / "rules.yaml").read_text(encoding="utf-8") == edited


@pytest.mark.parametrize("content", ["not json", "[]", '{"schema": "sai-loop/journal/1"}', '{"schema": "other", "files": {}, "log": "x"}'])
def test_a_journal_that_cannot_be_read_is_refused_and_changes_nothing(loop, run, content):
    (run / "frozen" / JOURNAL).write_text(content, encoding="utf-8")
    before = (run / "rules.yaml").read_bytes()
    done = loop("status", run)
    assert done.code == 2 and done.key == "rescope-interrupted" and "can't be read" in done.err
    assert (run / "rules.yaml").read_bytes() == before


@pytest.mark.parametrize("planted", ["instead", "besides"])
def test_a_journal_may_name_no_file_but_the_rules_the_seal_and_the_history(loop, run, tmp_path, planted):
    outside = tmp_path / "outside.txt"
    rules_text = (run / "rules.yaml").read_text(encoding="utf-8")
    files = {"../../outside.txt": {"before_sha256": None, "text": "planted"},
             "rules.yaml": {"before_sha256": sha256_text(rules_text), "text": "x: 1\n"}}
    if planted == "besides":
        for name in ("frozen/rules.json", "frozen/rules-history.jsonl"):
            text = (run / name).read_text(encoding="utf-8")
            files[name] = {"before_sha256": sha256_text(text), "text": text}
    journal = {"schema": "sai-loop/journal/1", "round": 0, "log": "- x", "files": files}
    (run / "frozen" / JOURNAL).write_text(json.dumps(journal), encoding="utf-8")
    done = loop("status", run)
    assert done.code == 2 and done.key == "rescope-interrupted"
    assert not outside.exists() and (run / "rules.yaml").read_text(encoding="utf-8") == rules_text
