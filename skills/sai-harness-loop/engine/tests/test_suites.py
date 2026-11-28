"""A run's suite is one file for each split's export.

The Harbor export writes a suite.json for each split it exports (dev, test and holdout are three exports), so `init` takes
`--suite` once for each file, freezes every one, and reads the ids and the `behavior_unchecked` flags of all of them: a flag in
the holdout's suite must reach the holdout's report, and a case id that only the holdout's suite lists must be protected from a
candidate as well as the others. A run with one suite file is as it was: `suite` in rules.yaml is the file's `{path, sha256}`,
and the suite's identity is the file's sha256; with several, `suite` is a list of them, and the identity is the sha256 of the
files' hashes, sorted, one a line, so the order they are given in changes nothing.
"""
from __future__ import annotations

import hashlib
import json

import pytest
from sai_loop.suite import task_lookup, unjudged_tasks
from sai_loop.workspace import Run

from tests.harbor_jobs import write_job
from tests.helpers import candidate_agent, make_card, read_json, read_yaml, sha256_of, write
from tests.summaries import BASE, KEEP, summary

SPLITS = (("dev", ("dev-001", "dev-002")), ("test", ("test-001", "test-002", "test-003")),
          ("holdout", ("hold-001", "hold-002")))
FLAGGED = {"test": ("test-003",), "holdout": ("hold-002",)}


def export_suite(folder, split, tasks, flagged=()):
    """One split's suite.json as the Harbor export writes it: its cases, each by a case id that is not a folder's name."""
    cases = [{"case_id": f"ref-{split[0]}{number}", "task_dir": task, "task_name": f"synthetic/{task}", "split": split,
              **({"behavior_unchecked": True} if task in flagged else {})} for number, task in enumerate(tasks, 1)]
    return write(folder / f"suite-{split}.json", json.dumps(
        {"schema": "sai-evalset/harbor-suite/1", "name": "synthetic-helpdesk", "split": split, "cases": cases}, indent=1))


@pytest.fixture
def suites(tmp_path):
    return {split: export_suite(tmp_path / "exports", split, tasks, FLAGGED.get(split, ())) for split, tasks in SPLITS}


def init_with(world, run, files):
    """The init command, given each suite file by its own --suite."""
    argv = world.init_argv(run)
    at = argv.index("--suite")
    argv[at:at + 2] = [part for file in files for part in ("--suite", str(file))]
    return argv


def combined(files):
    return hashlib.sha256("".join(sorted(f"{sha256_of(file)}\n" for file in files)).encode("utf-8")).hexdigest()


@pytest.fixture
def three(loop, world, tmp_path, suites):
    """A run made with the three suite files, and them."""
    run = tmp_path / "runs" / "three"
    files = [suites["holdout"], suites["dev"], suites["test"]]      # the holdout's first: a run that kept the last file alone fails
    made = loop(*init_with(world, run, files))
    assert made.code == 0, made.err
    return run, files


# freezing every file

def test_every_suite_file_is_frozen_and_listed(three, loop):
    run, files = three
    listed = [{"path": str(file), "sha256": sha256_of(file)} for file in files]
    assert read_yaml(run / "rules.yaml")["suite"] == listed
    assert read_json(run / "frozen" / "rules.json")["suite"] == listed
    done = loop("verify-frozen", run)
    assert done.code == 0, done.out
    assert all(f"ok      suite[{number}]" in done.out for number in (1, 2, 3))


def test_one_suite_file_is_listed_as_it_always_was(loop, world, tmp_path, suites):
    run = tmp_path / "runs" / "one"
    assert loop(*init_with(world, run, [suites["test"]])).code == 0
    assert read_yaml(run / "rules.yaml")["suite"] == {"path": str(suites["test"]), "sha256": sha256_of(suites["test"])}
    done = loop("verify-frozen", run)
    assert done.code == 0 and "ok      suite\n" in done.out and "suite[" not in done.out


def test_a_changed_suite_file_is_named_by_its_place(three, loop):
    run, files = three
    files[1].write_text(files[1].read_text(encoding="utf-8") + "\n", encoding="utf-8")
    done = loop("verify-frozen", run)
    assert done.code == 1 and "changed suite[2]" in done.out and "ok      suite[1]" in done.out and "ok      suite[3]" in done.out


def test_a_missing_suite_file_is_named_by_its_place(three, loop):
    run, files = three
    files[2].unlink()
    done = loop("verify-frozen", run)
    assert done.code == 1 and f"missing suite[3]: nothing at {files[2]}" in done.out


def test_the_same_file_twice_is_refused_and_nothing_is_made(loop, world, tmp_path, suites):
    run = tmp_path / "runs" / "twice"
    done = loop(*init_with(world, run, [suites["test"], suites["dev"], suites["test"]]))
    assert done.code == 2 and done.key == "bad-input" and "--suite" in done.err and "twice" in done.err
    assert not run.exists()


def test_a_second_suite_that_is_not_json_is_named(loop, world, tmp_path, suites):
    broken = write(tmp_path / "exports" / "broken.json", "{not json")
    run = tmp_path / "runs" / "broken"
    done = loop(*init_with(world, run, [broken, suites["test"]]))
    assert done.code == 2 and done.key == "bad-input" and "broken.json" in done.err and not run.exists()


# what is read from them

def test_each_split_is_judged_by_its_own_suite_file(three):
    run, _ = three
    run = Run.open(run)
    assert unjudged_tasks(run, "test") == {"test-003"}
    assert unjudged_tasks(run, "holdout") == {"hold-002"}
    assert unjudged_tasks(run, "dev") == frozenset()


def test_a_case_id_only_a_later_file_lists_is_a_name_for_its_task(three):
    run, _ = three
    lookup = task_lookup(Run.open(run))
    assert lookup["ref-h1"] == ("hold-001", "holdout") and lookup["synthetic/test-002"] == ("test-002", "test")


def test_a_holdout_job_says_what_the_holdouts_own_suite_flags(three, loop, tmp_path):
    run, _ = three
    job = write_job(tmp_path / "hold-job", [{"task": task, "attempt": attempt, "rewards": {"reward": 1}}
                                             for task in ("hold-001", "hold-002") for attempt in (1, 2, 3)], name="hold-job")
    done = loop("summarize", job, f"--run={run}", "--split=holdout", "--arm=baseline", f"--out={tmp_path / 'hold.json'}")
    assert done.code == 0, done.err
    assert "unjudged: 1 task; read their replies" in done.out


def test_an_id_only_a_later_file_lists_is_protected_from_a_candidate(three, loop):
    run, _ = three
    assert make_card(loop, run).code == 0
    write(candidate_agent(run) / "prompts" / "ref-h1.md", "Be concise.\n")
    done = loop("scan-diff", run, "--round=0", "--candidate=A")
    assert done.code == 1 and "task-id  prompts/ref-h1.md: task ref-h1" in done.out


def test_the_same_id_is_not_protected_where_its_suite_was_not_given(loop, world, tmp_path, suites):
    run = tmp_path / "runs" / "two"
    assert loop(*init_with(world, run, [suites["dev"], suites["test"]])).code == 0
    assert make_card(loop, run).code == 0
    write(candidate_agent(run) / "prompts" / "ref-h1.md", "Be concise.\n")
    assert loop("scan-diff", run, "--round=0", "--candidate=A").code == 0


# the suite's identity

def test_the_identity_is_one_files_hash_or_the_hash_of_their_hashes(loop, world, tmp_path, suites, three):
    _, files = three
    one = tmp_path / "runs" / "one"
    assert loop(*init_with(world, one, [suites["test"]])).code == 0
    assert Run.open(one).rules.suite_sha256 == sha256_of(suites["test"])
    assert Run.open(three[0]).rules.suite_sha256 == combined(files)
    reversed_ = tmp_path / "runs" / "reversed"
    assert loop(*init_with(world, reversed_, list(reversed(files)))).code == 0
    assert Run.open(reversed_).rules.suite_sha256 == combined(files)


def test_summarize_stamps_the_identity(three, loop, tmp_path):
    run, files = three
    job = write_job(tmp_path / "test-job", [{"task": "test-001", "attempt": 1, "rewards": {"reward": 1}}], name="test-job")
    out = tmp_path / "test.json"
    assert loop("summarize", job, f"--run={run}", "--split=test", "--arm=baseline", f"--out={out}").code == 0
    assert read_json(out)["suite_sha256"] == combined(files)


def test_compare_holds_a_summary_to_the_identity(three, loop, tmp_path):
    run, files = three
    assert make_card(loop, run).code == 0

    def measured(name, arm, trials, sha):
        return write(tmp_path / f"{name}.json", json.dumps(summary(arm, trials, suite_sha256=sha)))

    base, keep = measured("base", "baseline", BASE, combined(files)), measured("keep", "A", KEEP, combined(files))
    done = loop("compare", run, "--round=0", "--candidate=A", f"--baseline={base}", f"--against={keep}")
    assert done.code == 0 and "KEEP" in done.out, done.err
    first_only = measured("first", "A", KEEP, sha256_of(files[0]))
    refused = loop("compare", run, "--round=0", "--candidate=A", f"--baseline={base}", f"--against={first_only}")
    assert refused.code == 2 and refused.key == "suite-mismatch"
