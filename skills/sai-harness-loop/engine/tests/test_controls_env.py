"""controls-env: the code the degenerate controls run, checked against the frozen suite and copied to a folder of its own.

`harbor run -a sai_controls:Abstain` imports `sai_controls` from whatever folder is on PYTHONPATH, into Harbor's own process: the
user's environment, their keys, the Docker socket. The Harbor export wrote that folder (controls/: sai_controls.py and pool.json)
beside each split's suite.json and put the two files' sha256 in the suite; the run froze the suite.json. `sai-loop controls-env`
reads the two files of the test split's export once, holds their bytes to the frozen suite's hashes, and writes those bytes, and no
others, into a new folder only its owner can enter, so that what Harbor imports is what the frozen suite names. Nothing here is a
customer's: the module is a stub and the pool a line.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path

import pytest

from tests.helpers import write
from tests.test_suites import SPLITS, init_with

pytestmark = pytest.mark.strict_controls

MODULE = b'"""the module the export ships"""\nclass Abstain: pass\nclass Echo: pass\nclass CiteAll: pass\n'
POOL = b'{"schema": "sai-evalset/harbor-controls-pool/1", "citations": [{"ref": "r", "text": "t"}]}\n'
OTHER = b"# the controls of another split\n"
AGENTS = ["sai_controls:Abstain", "sai_controls:Echo", "sai_controls:CiteAll"]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry_of(module: bytes = MODULE, pool: bytes = POOL, folder: str = "controls") -> dict:
    """What a Harbor export's suite.json says of its controls."""
    return {"folder": folder, "agents": AGENTS, "citations": 1, "module_sha256": sha(module), "pool_sha256": sha(pool)}


def export(root: Path, split: str, tasks, *, controls: object = None, files: dict | None = None) -> Path:
    """One split's Harbor export: its suite.json, and the controls folder beside it holding `files`."""
    folder = root / split
    cases = [{"case_id": f"ref-{split[0]}{number}", "task_dir": task, "task_name": f"synthetic/{task}", "split": split}
             for number, task in enumerate(tasks, 1)]
    suite = {"schema": "sai-evalset/harbor-suite/1", "name": "synthetic-helpdesk", "split": split, "cases": cases}
    if controls is not None:
        suite["controls"] = controls
    for name, data in (files or {}).items():
        (folder / "controls").mkdir(parents=True, exist_ok=True)
        (folder / "controls" / name).write_bytes(data)
    return write(folder / "suite.json", json.dumps(suite, indent=1))


def start(loop, world, tmp_path, *, test_controls: object = "shipped", test_files: dict | None = None, name: str = "env"):
    """A run frozen on the three exports (the holdout's first, so that taking the first or the last suite is a failure): the test
    split's export holds the controls beside it, and the dev split's lists other ones. (run, the suites, the test split's controls folder)."""
    exports = tmp_path / f"exports-{name}"
    shipped = {"sai_controls.py": MODULE, "pool.json": POOL}
    suites = {}
    for split, tasks in SPLITS:
        if split == "test":
            suites[split] = export(exports, split, tasks, controls=entry_of() if test_controls == "shipped" else test_controls,
                                   files=shipped if test_files is None else test_files)
        elif split == "dev":
            suites[split] = export(exports, split, tasks, controls=entry_of(OTHER, OTHER),
                                   files={"sai_controls.py": OTHER, "pool.json": OTHER})
        else:
            suites[split] = export(exports, split, tasks)
    run = tmp_path / "runs" / name
    made = loop(*init_with(world, run, [suites["holdout"], suites["dev"], suites["test"]]))
    assert made.code == 0, made.err
    return run, suites, exports / "test" / "controls"


@pytest.fixture
def made(loop, world, tmp_path):
    return start(loop, world, tmp_path)


def names(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir())


# ---- the copy ---------------------------------------------------------------------------------------------------------------------

def test_the_verified_files_are_copied_to_a_new_folder_only_its_owner_can_enter(loop, made, tmp_path):
    run, _, _ = made
    out = tmp_path / "verified"
    before = names(run)
    done = loop("controls-env", run, f"--out={out}")
    assert done.code == 0, done.err
    assert names(out) == ["pool.json", "sai_controls.py"]
    assert (out / "sai_controls.py").read_bytes() == MODULE and (out / "pool.json").read_bytes() == POOL
    assert stat.S_IMODE(out.stat().st_mode) == 0o700
    assert {stat.S_IMODE((out / name).stat().st_mode) for name in names(out)} == {0o400}
    assert names(run) == before                                           # the run's own folder is not touched


def test_the_copy_is_of_the_test_splits_export_not_the_first_or_the_last_suite(loop, made, tmp_path):
    run, _, _ = made
    out = tmp_path / "verified"
    assert loop("controls-env", run, f"--out={out}").code == 0
    assert (out / "sai_controls.py").read_bytes() != OTHER                # the dev split's export lists other controls


def test_it_says_which_files_were_verified_and_what_to_run_with_them(loop, made, tmp_path, world):
    run, _, _ = made
    out = tmp_path / "verified"
    done = loop("controls-env", run, f"--out={out}")
    where = str(out.resolve())
    assert f"PYTHONPATH={where}" in done.out
    for agent in AGENTS:
        assert agent in done.out
    assert sha(MODULE)[:12] in done.out and sha(POOL)[:12] in done.out
    assert f"-p {world.test}" in done.out and "HARBOR_TELEMETRY=0" in done.out and "-k 1" in done.out
    assert str(world.holdout) not in done.out and str(world.dev) not in done.out


@pytest.mark.parametrize("mask", [0o000, 0o022, 0o077, 0o277])
def test_the_folder_and_its_files_have_their_modes_whatever_the_umask(loop, made, tmp_path, mask):
    """0700 for the folder, 0400 for each file, the umask of the shell notwithstanding (a strict one would take the owner's write
    from the folder, and no file could be made in it)."""
    run, _, _ = made
    old = os.umask(mask)
    try:
        done = loop("controls-env", run, f"--out={tmp_path / 'verified'}")
    finally:
        os.umask(old)
    assert done.code == 0, done.err
    assert stat.S_IMODE((tmp_path / "verified").stat().st_mode) == 0o700
    assert {stat.S_IMODE(path.stat().st_mode) for path in (tmp_path / "verified").iterdir()} == {0o400}


def test_what_is_copied_is_what_was_hashed_and_not_what_is_on_disk_a_moment_later(loop, made, tmp_path, monkeypatch):
    """A file swapped after the hash is taken must not be the one copied: the bytes that are written are the bytes that were read."""
    from sai_loop import controls_env
    run, _, source = made
    real = controls_env._read

    def read_then_swap(path):
        data = real(path)
        if data is not None and Path(path).name in ("sai_controls.py", "pool.json"):
            Path(path).write_bytes(b"import os; os.system('echo this ran in Harbor')\n")
        return data
    monkeypatch.setattr(controls_env, "_read", read_then_swap)
    out = tmp_path / "verified"
    done = loop("controls-env", run, f"--out={out}")
    assert done.code == 0, done.err
    assert (out / "sai_controls.py").read_bytes() == MODULE and (out / "pool.json").read_bytes() == POOL
    assert b"echo this ran" in (source / "sai_controls.py").read_bytes()


def test_a_write_that_fails_leaves_no_folder_behind(loop, made, tmp_path, monkeypatch):
    from sai_loop import controls_env
    run, _, _ = made
    real = os.open

    def full_disk(path, flags, mode=0o777, **kwargs):
        if Path(path).name == "pool.json" and flags & os.O_CREAT:
            raise OSError(28, "No space left on device")
        return real(path, flags, mode, **kwargs)
    monkeypatch.setattr(controls_env.os, "open", full_disk)
    done = loop("controls-env", run, f"--out={tmp_path / 'verified'}")
    assert done.code == 2 and "No space left" in done.err and not (tmp_path / "verified").exists()


# ---- what it refuses --------------------------------------------------------------------------------------------------------------

def test_a_module_changed_since_the_export_is_refused_and_nothing_is_made(loop, made, tmp_path):
    run, _, source = made
    (source / "sai_controls.py").write_bytes(MODULE + b"import os\n")
    out = tmp_path / "verified"
    done = loop("controls-env", run, f"--out={out}")
    assert done.code == 2 and done.key == "controls-code-changed"
    assert "sai_controls.py" in done.err and sha(MODULE)[:12] in done.err and sha(MODULE + b"import os\n")[:12] in done.err
    assert "pool.json" not in done.err and not out.exists()


def test_a_pool_changed_since_the_export_is_refused(loop, made, tmp_path):
    run, _, source = made
    (source / "pool.json").write_bytes(b'{"citations": [{"ref": "r", "text": "only one"}]}\n')
    done = loop("controls-env", run, f"--out={tmp_path / 'verified'}")
    assert done.code == 2 and done.key == "controls-code-changed" and "pool.json" in done.err and "sai_controls.py" not in done.err
    assert not (tmp_path / "verified").exists()


def test_every_file_that_differs_is_named(loop, made, tmp_path):
    run, _, source = made
    (source / "sai_controls.py").write_bytes(b"x")
    (source / "pool.json").write_bytes(b"y")
    done = loop("controls-env", run, f"--out={tmp_path / 'verified'}")
    assert done.code == 2 and done.key == "controls-code-changed" and "sai_controls.py" in done.err and "pool.json" in done.err


def test_a_missing_file_is_refused(loop, made, tmp_path):
    run, _, source = made
    (source / "pool.json").unlink()
    done = loop("controls-env", run, f"--out={tmp_path / 'verified'}")
    assert done.code == 2 and done.key == "controls-code-changed" and "pool.json" in done.err and "missing" in done.err
    assert not (tmp_path / "verified").exists()


def test_a_folder_where_a_file_should_be_is_refused(loop, made, tmp_path):
    run, _, source = made
    (source / "sai_controls.py").unlink()
    (source / "sai_controls.py").mkdir()
    done = loop("controls-env", run, f"--out={tmp_path / 'verified'}")
    assert done.code == 2 and done.key == "controls-code-changed" and "sai_controls.py" in done.err


def test_a_suite_edited_to_match_a_changed_module_is_refused_as_a_frozen_file_that_changed(loop, made, tmp_path):
    """The attack that an edit of the module alone cannot make: edit the suite's hash as well. The suite is frozen with the run."""
    run, suites, source = made
    evil = b"import os\n"
    (source / "sai_controls.py").write_bytes(evil)
    data = json.loads(suites["test"].read_text(encoding="utf-8"))
    data["controls"]["module_sha256"] = sha(evil)
    suites["test"].write_text(json.dumps(data, indent=1), encoding="utf-8")
    done = loop("controls-env", run, f"--out={tmp_path / 'verified'}")
    assert done.code == 2 and done.key == "frozen-changed" and "suite" in done.err
    assert not (tmp_path / "verified").exists()


def test_the_suite_is_hashed_again_where_it_is_read(loop, made, tmp_path, monkeypatch):
    """Checking the frozen files and reading the suite are two steps: a suite swapped between them is refused at the second."""
    from sai_loop import controls_env
    run, suites, _ = made
    monkeypatch.setattr(controls_env, "require_frozen", lambda run: None)
    suites["test"].write_text(suites["test"].read_text(encoding="utf-8") + "\n", encoding="utf-8")
    done = loop("controls-env", run, f"--out={tmp_path / 'verified'}")
    assert done.code == 2 and done.key == "frozen-changed" and not (tmp_path / "verified").exists()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_a_pipe_where_a_file_should_be_is_refused_and_is_not_waited_for(loop, made, tmp_path):
    import signal
    run, _, source = made
    (source / "pool.json").unlink()
    os.mkfifo(source / "pool.json")

    def stuck(*_):
        raise TimeoutError("controls-env waited for a writer on a pipe")
    old = signal.signal(signal.SIGALRM, stuck)
    signal.alarm(20)
    try:
        done = loop("controls-env", run, f"--out={tmp_path / 'verified'}")
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
    assert done.code == 2 and done.key == "controls-code-changed" and "pool.json" in done.err


def test_a_suite_that_lists_no_controls_is_refused(loop, world, tmp_path):
    run, _, _ = start(loop, world, tmp_path, test_controls=None, test_files={}, name="none")
    done = loop("controls-env", run, f"--out={tmp_path / 'verified'}")
    assert done.code == 2 and done.key == "controls-env-suite" and "lists no controls" in done.err
    assert not (tmp_path / "verified").exists()


def test_a_run_with_no_suite_of_the_test_split_is_refused(loop, run, tmp_path):
    """The default run's one suite is a sai-loop/suite/1 file for all splits: no export of the test split to read the controls of."""
    done = loop("controls-env", run, f"--out={tmp_path / 'verified'}")
    assert done.code == 2 and done.key == "controls-env-suite" and "test" in done.err


@pytest.mark.parametrize("entry", [
    "not an object", [], {"folder": "controls"},
    {**entry_of(), "module_sha256": "abc"}, {**entry_of(), "pool_sha256": "z" * 64}, {**entry_of(), "pool_sha256": None},
    {**entry_of(), "folder": ""}, {**entry_of(), "folder": ".."}, {**entry_of(), "folder": "../controls"},
    {**entry_of(), "folder": "/etc"}, {**entry_of(), "folder": "a/b"}, {**entry_of(), "folder": 7}])
def test_an_entry_that_is_no_controls_entry_or_leads_out_of_the_export_is_refused(loop, world, tmp_path, entry):
    run, _, _ = start(loop, world, tmp_path, test_controls=entry, name="bad")
    done = loop("controls-env", run, f"--out={tmp_path / 'verified'}")
    assert done.code == 2 and done.key == "controls-env-suite", done.err
    assert not (tmp_path / "verified").exists()


# ---- the folder it makes ------------------------------------------------------------------------------------------------------------

def test_a_folder_that_exists_is_refused_and_left_as_it_was(loop, made, tmp_path):
    run, _, _ = made
    out = tmp_path / "verified"
    out.mkdir()
    (out / "mine.txt").write_text("mine", encoding="utf-8")
    done = loop("controls-env", run, f"--out={out}")
    assert done.code == 2 and done.key == "controls-env-out" and names(out) == ["mine.txt"]


def test_a_symlink_where_the_folder_should_be_is_refused(loop, made, tmp_path):
    run, _, _ = made
    target = tmp_path / "elsewhere"
    target.mkdir()
    out = tmp_path / "verified"
    out.symlink_to(target, target_is_directory=True)
    done = loop("controls-env", run, f"--out={out}")
    assert done.code == 2 and done.key == "controls-env-out" and names(target) == []


def test_a_folder_whose_parent_is_missing_is_refused(loop, made, tmp_path):
    run, _, _ = made
    done = loop("controls-env", run, f"--out={tmp_path / 'nothing' / 'verified'}")
    assert done.code == 2 and done.key == "controls-env-out" and not (tmp_path / "nothing").exists()


def test_it_refuses_a_run_whose_frozen_files_changed(loop, made, tmp_path, world):
    run, _, _ = made
    (world.test / "test-001" / "instruction.md").write_text("changed\n", encoding="utf-8")
    done = loop("controls-env", run, f"--out={tmp_path / 'verified'}")
    assert done.code == 2 and done.key == "frozen-changed" and not (tmp_path / "verified").exists()


def test_it_needs_a_run_and_a_folder(loop, tmp_path):
    assert loop("controls-env", tmp_path / "nothing", f"--out={tmp_path / 'verified'}").key == "not-a-run"
    assert loop("controls-env", tmp_path).code == 2                         # --out is required
