"""What a hash of a frozen folder covers, and what it refuses to hash.

A tree hash is the sha256 of a manifest, one line `relpath TAB sha256` a file. Two things made it weaker than a freeze should be: it
left out `__pycache__`, `.git` and `*.pyc` (a compiled verifier replaced in a task's folder was not a change), and a file name that
holds a tab or a line break could write a line of its own (two different folders hashed alike). It now covers everything but
.DS_Store, and refuses a name with a control character and a symlink in a tasks folder, and what it can't read (a file or a
folder with no read permission): that was a raw OSError, and for a folder not even that, since a walk skips one it can't list,
so the hash was of less than the folder held. Probes of the review.
"""
from __future__ import annotations

import hashlib
import os

import pytest
from sai_loop.hashing import file_sha256, frozen_sha256, tree_entries, tree_sha256
from sai_loop.refusals import Refusal
from sai_loop.tasks import expected_strings, read_instruction, solution_texts

from tests.helpers import write


def make(root):
    write(root / "a.txt", "alpha")
    write(root / "sub" / "b.txt", "beta")
    return root


def test_only_ds_store_is_left_out_of_a_hash(tmp_path):
    root = make(tmp_path / "t")
    base = tree_sha256(root)
    write(root / ".DS_Store", "ds")
    write(root / "sub" / ".DS_Store", "ds")
    assert tree_sha256(root) == base and [rel for rel, _ in tree_entries(root)] == ["a.txt", "sub/b.txt"]
    for rel in ("__pycache__/m.cpython-312.pyc", "sub/__pycache__/n.pyc", "stray.pyc", ".git/HEAD", "tests/verify.pyc"):
        other = make(tmp_path / ("c-" + rel.replace("/", "-")))
        write(other / rel, "bytes")
        assert tree_sha256(other) != base, rel


def test_a_compiled_verifier_replaced_in_a_task_is_a_change_verify_frozen_names(loop, world, tmp_path):
    """The probe: tests/__pycache__/verify.cpython-312.pyc in a test task, replaced after the run was made."""
    pyc = world.test / "test-001" / "tests" / "__pycache__" / "verify.cpython-312.pyc"
    write(pyc, "the compiled verifier")
    run = tmp_path / "runs" / "pyc"
    assert loop(*world.init_argv(run)).code == 0
    assert loop("verify-frozen", run).code == 0
    pyc.write_text("a different compiled verifier", encoding="utf-8")
    done = loop("verify-frozen", run)
    assert done.code == 1 and "changed tasks.test" in done.out and "modified test-001/tests/__pycache__/verify.cpython-312.pyc" in done.out


def test_a_cache_in_the_agent_is_part_of_the_agent(loop, world, tmp_path):
    write(world.agent / "__pycache__" / "m.cpython-312.pyc", "x")
    run = tmp_path / "runs" / "a"
    assert loop(*world.init_argv(run)).code == 0
    assert (run / "round-0" / "agent" / "__pycache__" / "m.cpython-312.pyc").is_file()
    assert tree_sha256(run / "round-0" / "agent") == tree_sha256(world.agent)
    assert not (run / "round-0" / "agent" / ".DS_Store").exists()


def test_a_candidate_that_leaves_a_compiled_file_is_found_by_the_scan(loop, run):
    from tests.helpers import candidate_agent, make_card
    assert make_card(loop, run).code == 0
    write(candidate_agent(run) / "prompts" / "__pycache__" / "x.pyc", "\xff\xfe not text")
    (candidate_agent(run) / "prompts" / "__pycache__" / "x.pyc").write_bytes(b"\xff\xfe\x00 compiled")
    done = loop("scan-diff", run, "--round=0", "--candidate=A")
    assert done.code == 1 and "unscannable" in done.out and "__pycache__/x.pyc" in done.out


# a name with a control character

@pytest.mark.parametrize("name", ["a\tb.txt", "a\nb.txt", "a\rb.txt", "a\x1bb.txt", "a​b.txt", "x‮y.txt"])
def test_a_name_with_a_control_character_is_not_hashed(tmp_path, name):
    root = make(tmp_path / "t")
    write(root / name, "x")
    with pytest.raises(Refusal) as caught:
        tree_sha256(root)
    assert caught.value.key == "path-control" and "control character" in str(caught.value)


def test_two_different_folders_can_no_longer_hash_alike(tmp_path):
    """The probe: a file whose NAME is a second line of the first folder's manifest."""
    tree_a = tmp_path / "A"
    write(tree_a / "check.py", "print('verified')\n")
    write(tree_a / "expected.json", "{}\n")
    first = hashlib.sha256(b"print('verified')\n").hexdigest()
    tree_b = tmp_path / "B"
    write(tree_b / f"check.py\t{first}\nexpected.json", "{}\n")
    assert tree_sha256(tree_a)
    with pytest.raises(Refusal) as caught:
        tree_sha256(tree_b)
    assert caught.value.key == "path-control"


def test_init_refuses_a_name_with_a_control_character_in_the_tasks_or_the_agent(loop, world, tmp_path):
    write(world.test / "test-001" / "tests" / "odd\tname.json", "{}")
    done = loop(*world.init_argv(tmp_path / "runs" / "a"))
    assert done.code == 2 and done.key == "path-control" and not (tmp_path / "runs" / "a").exists()
    (world.test / "test-001" / "tests" / "odd\tname.json").unlink()
    write(world.agent / "prompts" / "odd\nname.md", "x")
    done = loop(*world.init_argv(tmp_path / "runs" / "b"))
    assert done.code == 2 and done.key == "path-control" and not (tmp_path / "runs" / "b").exists()


# a symlink in a frozen input

def test_a_symlink_in_a_tasks_folder_is_refused_at_init(loop, world, tmp_path):
    outside = tmp_path / "outside-verifier.py"
    outside.write_text("print('a verifier that can change behind the hash')\n", encoding="utf-8")
    (world.test / "test-001" / "tests" / "verify.py").symlink_to(outside)
    done = loop(*world.init_argv(tmp_path / "runs" / "a"))
    assert done.code == 2 and done.key == "symlink" and "verify.py" in done.err and not (tmp_path / "runs" / "a").exists()


def test_a_symlink_that_appears_in_a_tasks_folder_later_is_a_change(loop, run, world, tmp_path):
    (world.test / "test-001" / "tests" / "extra.json").symlink_to(tmp_path / "somewhere")
    done = loop("verify-frozen", run)
    assert done.code == 1 and "changed tasks.test" in done.out


# what a run can't read

def not_root():
    return pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads what a mode forbids")


@pytest.fixture
def no_access(request):
    """Take a path's permissions away for the test, and give them back at its end, so the temp folder can be cleaned."""
    taken = []

    def take(path):
        taken.append((path, path.stat().st_mode & 0o777))
        path.chmod(0)
        return path

    def give_back():
        for path, mode in reversed(taken):
            path.chmod(mode)
    request.addfinalizer(give_back)
    return take


@not_root()
def test_a_file_that_cannot_be_read_is_a_refusal_not_a_raw_error(tmp_path, no_access):
    root = make(tmp_path / "t")
    no_access(root / "sub" / "b.txt")
    with pytest.raises(Refusal) as caught:
        tree_entries(root)
    assert caught.value.key == "unreadable" and "b.txt" in str(caught.value) and "permission denied" in str(caught.value)
    assert "Errno" not in str(caught.value)
    with pytest.raises(Refusal) as alone:
        file_sha256(root / "sub" / "b.txt")
    assert alone.value.key == "unreadable"
    with pytest.raises(Refusal) as pinned:
        frozen_sha256(root / "sub" / "b.txt")
    assert pinned.value.key == "unreadable"


@not_root()
def test_a_folder_that_cannot_be_listed_is_a_refusal_and_never_hashed_as_empty(tmp_path, no_access):
    """A walk skips a folder it can't list, so the hash of the rest would have passed for the whole of the folder."""
    root = make(tmp_path / "t")
    no_access(root / "sub")
    with pytest.raises(Refusal) as caught:
        tree_sha256(root)
    assert caught.value.key == "unreadable" and str(root / "sub") in str(caught.value)


@not_root()
def test_a_readable_folder_is_hashed_as_before_the_permissions_came_back(tmp_path, no_access):
    root = make(tmp_path / "t")
    before = tree_sha256(root)
    path = no_access(root / "sub")
    path.chmod(0o755)
    assert tree_sha256(root) == before


@not_root()
def test_init_and_verify_frozen_refuse_what_cannot_be_read(loop, world, tmp_path, no_access):
    verifier = world.test / "test-001" / "tests" / "expected.json"
    no_access(verifier)
    done = loop(*world.init_argv(tmp_path / "runs" / "a"))
    assert done.code == 2 and done.key == "unreadable" and "Errno" not in done.err and not (tmp_path / "runs" / "a").exists()
    verifier.chmod(0o644)
    made = loop(*world.init_argv(tmp_path / "runs" / "b"))
    assert made.code == 0, made.err
    no_access(world.test / "test-002" / "tests")             # a folder a walk would skip, and so hash as if it were empty
    done = loop("verify-frozen", tmp_path / "runs" / "b")
    assert done.code == 2 and done.key == "unreadable" and "Errno" not in done.err and "Traceback" not in done.err


@not_root()
def test_the_files_the_engine_reads_of_a_task_refuse_too(tmp_path, no_access):
    tasks = tmp_path / "tasks"
    write(tasks / "t-1" / "instruction.md", "Do it.")
    write(tasks / "t-1" / "tests" / "expected.json", '{"a": "b"}')
    write(tasks / "t-1" / "solution" / "answer.txt", "x")
    readers = {"instruction.md": lambda: read_instruction(tasks, "t-1"),
               "tests/expected.json": lambda: expected_strings(tasks, "t-1"),
               "solution/answer.txt": lambda: solution_texts(tasks, "t-1")}
    for name, read in readers.items():
        assert read()
        path = no_access(tasks / "t-1" / name)
        with pytest.raises(Refusal) as caught:
            read()
        assert caught.value.key == "unreadable" and name in str(caught.value), name
        path.chmod(0o644)


@not_root()
@pytest.mark.parametrize("which", ["ethos", "suite"])
def test_init_refuses_an_ethos_or_a_suite_it_cannot_read(loop, world, tmp_path, no_access, which):
    no_access(getattr(world, which))
    done = loop(*world.init_argv(tmp_path / "runs" / "a"))
    assert done.code == 2 and done.key == "unreadable" and "Errno" not in done.err and not (tmp_path / "runs" / "a").exists()


@not_root()
def test_a_suite_that_cannot_be_read_is_not_a_suite_that_is_not_there(loop, run, world, no_access):
    """The protected words come from the suite: unreadable says so, and is not "nothing at" (frozen-changed)."""
    no_access(world.suite)
    done = loop("rescope", run, "--lever", "tool=no", "--reason=Tools are the data team's.")
    assert done.code == 2 and done.key == "unreadable" and "suite.json" in done.err
