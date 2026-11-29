"""Starting a process: its environment is the one it is given and no other, and a program that is not there is a refusal."""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

from live.errors import Refusal
from live.proc import Result, run_process


def test_a_captured_process_returns_its_exit_code_and_both_streams(tmp_path):
    done = run_process([sys.executable, "-c", "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)"],
                       env={"PATH": os.environ["PATH"]}, cwd=tmp_path, capture=True)
    assert done == Result(3, "out\n", "err\n")


def test_an_uncaptured_process_writes_to_the_callers_streams_and_returns_only_its_exit_code(tmp_path, capfd):
    done = run_process([sys.executable, "-c", "print('progress')"], env={"PATH": os.environ["PATH"]}, cwd=tmp_path)
    assert done == Result(0, "", "") and "progress" in capfd.readouterr().out


def test_the_child_sees_the_environment_it_was_given_and_not_the_callers(tmp_path, monkeypatch):
    monkeypatch.setenv("ONLY_IN_THE_CALLERS", "secret")
    code = "import os; print(sorted(k for k in os.environ if k.startswith(('ONLY_', 'GIVEN_'))))"
    done = run_process([sys.executable, "-c", code], env={"PATH": os.environ["PATH"], "GIVEN_X": "1"}, cwd=tmp_path, capture=True)
    assert done.stdout.strip() == "['GIVEN_X']"


def test_the_child_runs_in_the_folder_it_was_given(tmp_path):
    done = run_process([sys.executable, "-c", "import os; print(os.getcwd())"], env={"PATH": os.environ["PATH"]}, cwd=tmp_path, capture=True)
    assert Path(done.stdout.strip()).resolve() == tmp_path.resolve()


def test_a_program_that_is_not_there_is_a_refusal_naming_it(tmp_path):
    with pytest.raises(Refusal) as refused:
        run_process(["no-such-program-live", "--x"], env={"PATH": os.environ["PATH"]}, cwd=tmp_path, capture=True)
    assert "no-such-program-live" in str(refused.value)


def test_a_captured_process_that_prints_bytes_that_are_not_text_does_not_stop_the_runner(tmp_path):
    done = run_process([sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'ok \\xff\\xfe')"],
                       env={"PATH": os.environ["PATH"]}, cwd=tmp_path, capture=True)
    assert done.returncode == 0 and done.stdout.startswith("ok ")


def test_a_captured_process_that_never_ends_is_stopped_and_refused_naming_it(tmp_path, monkeypatch):
    """`docker info` against a Docker Desktop that is still starting can hang: a captured command has a limit, and is stopped."""
    from live import proc

    monkeypatch.setattr(proc, "CAPTURE_TIMEOUT", 1)
    with pytest.raises(Refusal) as refused:
        run_process([sys.executable, "-c", "import time; time.sleep(60)"], env={"PATH": os.environ["PATH"]}, cwd=tmp_path, capture=True)
    assert "did not finish" in str(refused.value) and Path(sys.executable).name in str(refused.value)


@pytest.mark.parametrize("capture", [False, True], ids=["streamed", "captured"])
def test_a_child_is_started_with_a_umask_of_077_so_what_it_writes_is_private_to_the_user(tmp_path, capture):
    """Harbor's transcripts of every prompt, tool result and reply were mode 644 in a 755 folder: anyone on the machine could read them."""
    made = tmp_path / "made.txt"
    code = f"import os; open({str(made)!r}, 'w').write('x'); os.mkdir({str(tmp_path / 'made-dir')!r})"
    run_process([sys.executable, "-c", code], env={"PATH": os.environ["PATH"]}, cwd=tmp_path, capture=capture)
    assert stat.S_IMODE(made.stat().st_mode) == 0o600 and stat.S_IMODE((tmp_path / "made-dir").stat().st_mode) == 0o700


def test_a_child_can_be_given_another_umask(tmp_path):
    made = tmp_path / "made.txt"
    run_process([sys.executable, "-c", f"open({str(made)!r}, 'w').write('x')"], env={"PATH": os.environ["PATH"]}, cwd=tmp_path, umask=0o022)
    assert stat.S_IMODE(made.stat().st_mode) == 0o644
