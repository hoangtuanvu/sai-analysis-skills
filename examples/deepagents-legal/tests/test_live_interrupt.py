"""Ctrl-C while Harbor runs: Harbor is given the time to tear its containers down, and is not killed a quarter of a second later.

`subprocess.run` kills its child on a KeyboardInterrupt, after waiting 0.25 s for it to exit. Harbor, interrupted, starts a teardown
(`docker compose down`) that takes seconds; killed in the middle of it, it leaves the task's containers running, and a container
that is still running goes on making model calls with the key. A security review saw it: two more keyed model calls after the Ctrl-C.

So the child is started in a process group of its own, which the terminal's Ctrl-C does not reach, and the runner forwards exactly one
SIGINT to that group, waits for the child to finish its own teardown (TEARDOWN_WAIT), and only then escalates: SIGTERM, a short wait,
SIGKILL. A second Ctrl-C does not wait longer, it stops the child now. SIGTERM and SIGHUP to the runner are the same interrupt.

Every test starts the runner as a process of its own and the child (a stand-in for Harbor) from that, and signals the runner as a
terminal or a supervisor would; a child that is still alive afterwards is killed by the test, whatever the result.

A terminal that goes away is the case a pipe cannot make. The kernel sends the runner SIGHUP, and from then on every write to the
terminal fails with EIO: a notice printed *before* the SIGINT was forwarded raised in the interrupt path, and Harbor was never signalled:
it was left running, launching trials, with the key (a security review's probe, on a pty whose master was closed). The signal goes first,
the notice after it, inside a suppress of OSError; the pty tests here make the runner's terminal its controlling one, close the master and
look at the child.

Run these in the foreground. A command a shell starts in the background has SIGINT ignored, and a child inherits that: Python then does
not turn a SIGINT into a KeyboardInterrupt, and an interrupt test waits for a runner that will never see it. The runners below reset
SIGINT to Python's own handler first, so that the tests do not depend on how pytest was started; a real run in the background cannot be
interrupted with Ctrl-C at all, and stops on SIGTERM, which the SIGTERM tests cover.
"""

from __future__ import annotations

import errno
import os
import pty
import select
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

PROLOGUE = """
import contextlib, os, signal, sys
from pathlib import Path

# Whatever SIGINT was when the test run started (a backgrounded run has it ignored), the runner turns it into a KeyboardInterrupt.
signal.signal(signal.SIGINT, signal.default_int_handler)
if os.isatty(0):  # a terminal given as input is this process's controlling terminal: it is its own session's leader
    import fcntl, termios
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)

from live import proc

proc.TEARDOWN_WAIT = float(os.environ["TEARDOWN_WAIT"])
proc.TERMINATE_WAIT = float(os.environ["TERMINATE_WAIT"])
folder = Path(sys.argv[1])
"""

# The runner that calls proc.run_process itself, and the one that goes through the command line's own main(), whose interrupt path
# prints "interrupted" to a terminal that may be dead.
RUNNER = PROLOGUE + """
try:
    done = proc.run_process([sys.executable, str(folder / "child.py"), str(folder), sys.argv[2]], env={"PATH": os.environ["PATH"]},
                            cwd=folder, capture=sys.argv[3] == "capture")
    print("returned", done.returncode, flush=True)
except KeyboardInterrupt:
    with contextlib.suppress(OSError):
        print("interrupted", flush=True)
    sys.exit(130)
"""

CLI_RUNNER = PROLOGUE + """
from live import cli

def dispatch(args):
    return proc.run_process([sys.executable, str(folder / "child.py"), str(folder), sys.argv[2]], env={"PATH": os.environ["PATH"]},
                            cwd=folder, capture=sys.argv[3] == "capture").returncode

cli.dispatch = dispatch
sys.exit(cli.main(["status"]))
"""

# The stand-in for Harbor. `teardown` takes a second over its own teardown after a SIGINT, as Harbor's docker compose down does and
# writes a file when it has finished; the others do not leave on a SIGINT, and differ in what they do on a SIGTERM.
CHILD = """
import os, signal, sys, time
from pathlib import Path

folder, mode = Path(sys.argv[1]), sys.argv[2]
count = 0

def on_sigint(signum, frame):
    global count
    count += 1
    (folder / "sigint-count").write_text(str(count))
    if mode == "teardown":
        time.sleep(1.0)
        (folder / "teardown-done").write_text("yes")
        os._exit(130)

signal.signal(signal.SIGINT, on_sigint)
if mode == "leaves-on-term":
    signal.signal(signal.SIGTERM, lambda *args: os._exit(143))
if mode == "unkillable-but-by-kill":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
if mode == "reads-input":
    (folder / "stdin").write_text(repr(sys.stdin.read()))
    sys.exit(0)
if mode == "reports-its-group":
    (folder / "own-group").write_text(str(os.getpgrp() == os.getpid()))
    sys.exit(0)
(folder / "ready").write_text(str(os.getpid()))
while True:
    time.sleep(0.05)
"""


class Run:
    """A runner process with a stand-in child, and what is left of them."""

    def __init__(self, folder: Path, mode: str, *, capture: bool = False, teardown_wait: float = 20, terminate_wait: float = 5,
                 terminal: bool = False, through_cli: bool = False) -> None:
        folder.mkdir(exist_ok=True)
        (folder / "child.py").write_text(textwrap.dedent(CHILD))
        (folder / "runner.py").write_text(textwrap.dedent(CLI_RUNNER if through_cli else RUNNER))
        self.folder = folder
        self.master: int | None = None
        env = {"PATH": os.environ["PATH"], "TEARDOWN_WAIT": str(teardown_wait), "TERMINATE_WAIT": str(terminate_wait)}
        command = [sys.executable, str(folder / "runner.py"), str(folder), mode, "capture" if capture else "stream"]
        if terminal:
            # a real pseudo-terminal as the runner's input and output: the runner leads a session of its own and takes it as its
            # controlling terminal (the prologue), so that closing the master hangs it up as closing a terminal window does
            master, slave = pty.openpty()
            self.runner = subprocess.Popen(command, env=env, stdin=slave, stdout=slave, stderr=slave, start_new_session=True)
            os.close(slave)
            self.master = master
            self._shown: list[bytes] = []
            self._pumping = threading.Event()
            self._pump = threading.Thread(target=self._read_terminal, args=(master,), daemon=True)
            self._pump.start()
        else:
            self.runner = subprocess.Popen(
                command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
            )  # fmt: skip
            # the runner's own input is a pipe nothing writes to and nothing closes: a child that inherited it would wait on it for ever

    def _read_terminal(self, master: int) -> None:
        """Keeps what is written to the terminal, until it is closed: a pty drops what nobody has read when its last user goes."""
        while not self._pumping.is_set():
            try:
                if not select.select([master], [], [], 0.1)[0]:
                    continue
                data = os.read(master, 4096)
            except (OSError, ValueError):
                return
            if not data:
                return
            self._shown.append(data)

    def hang_up(self) -> None:
        """The terminal goes away: the master is closed, the kernel sends SIGHUP to the runner, and writes to the terminal fail with EIO."""
        assert self.master is not None
        self._pumping.set()
        self._pump.join(5)
        os.close(self.master)
        self.master = None

    def type(self, data: bytes) -> None:
        assert self.master is not None
        os.write(self.master, data)

    def terminal_output(self) -> str:
        """What the runner and its child wrote to the terminal."""
        self._pump.join(2)
        return b"".join(self._shown).decode("utf-8", "replace")

    def wait_ready(self, seconds: float = 20) -> int:
        deadline = time.time() + seconds
        while time.time() < deadline:
            if (self.folder / "ready").exists():
                return int((self.folder / "ready").read_text())
            time.sleep(0.05)
        raise AssertionError("the child never started")

    def finish(self, seconds: float = 30) -> tuple[int, str, str]:
        if self.master is not None or self.runner.stdout is None:  # on a terminal there are no pipes: the exit code is what is left
            return self.runner.wait(timeout=seconds), "", ""
        out, err = self.runner.communicate(timeout=seconds)
        return self.runner.returncode, out, err

    def read(self, name: str) -> str | None:
        path = self.folder / name
        return path.read_text() if path.exists() else None

    def alive(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True

    def cleanup(self) -> None:
        for name in ("ready",):
            if (self.folder / name).exists():
                try:
                    os.kill(int((self.folder / name).read_text()), signal.SIGKILL)
                except (ProcessLookupError, ValueError):
                    pass
        if self.runner.poll() is None:
            self.runner.kill()
        if self.master is not None:
            self._pumping.set()
            self._pump.join(5)
            os.close(self.master)
            self.master = None


@pytest.fixture
def make(tmp_path):
    made: list[Run] = []

    def start(mode: str, **kwargs) -> Run:
        run = Run(tmp_path / f"run-{len(made)}", mode, **kwargs)
        made.append(run)
        return run

    yield start
    for run in made:
        run.cleanup()


# --- a graceful stop -----------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("capture", [False, True], ids=["streamed", "captured"])
def test_an_interrupted_child_finishes_its_own_teardown_before_the_runner_goes(make, capture):
    run = make("teardown", capture=capture)
    pid = run.wait_ready()
    os.kill(run.runner.pid, signal.SIGINT)
    code, out, _ = run.finish()
    assert run.read("teardown-done") == "yes", "the child was killed in the middle of its teardown"
    assert code == 130 and "interrupted" in out
    assert not run.alive(pid)


def test_the_terminals_ctrl_c_reaches_the_child_once_not_twice(make):
    """A Ctrl-C is a SIGINT to the terminal's foreground process group. The child is in a group of its own, so it is not hit by it, and
    the runner's forward is the only SIGINT it gets: a second one in the middle of a teardown can abort the teardown."""
    run = make("teardown")
    run.wait_ready()
    os.killpg(run.runner.pid, signal.SIGINT)  # the runner was started as the leader of its own group, as a shell makes a job's
    run.finish()
    assert run.read("sigint-count") == "1" and run.read("teardown-done") == "yes"


@pytest.mark.parametrize("sent", [signal.SIGTERM, signal.SIGHUP], ids=["SIGTERM", "SIGHUP"])
def test_a_terminate_or_a_hangup_of_the_runner_is_the_same_interrupt(make, sent):
    run = make("teardown")
    run.wait_ready()
    os.kill(run.runner.pid, sent)
    code, out, _ = run.finish()
    assert run.read("teardown-done") == "yes" and run.read("sigint-count") == "1"
    assert code == 130 and "interrupted" in out


def test_the_user_is_told_what_the_runner_is_waiting_for(make):
    run = make("teardown")
    run.wait_ready()
    os.kill(run.runner.pid, signal.SIGINT)
    _, _, err = run.finish()
    assert "tear" in err and "Ctrl-C again" in err


# --- a child that does not leave ------------------------------------------------------------------------------------------------------


def test_a_child_that_does_not_leave_on_the_interrupt_is_terminated_after_the_wait(make):
    run = make("leaves-on-term", teardown_wait=1, terminate_wait=5)
    pid = run.wait_ready()
    started = time.time()
    os.kill(run.runner.pid, signal.SIGINT)
    code, out, _ = run.finish()
    assert code == 130 and time.time() - started < 15
    assert not run.alive(pid), "SIGTERM ended it"


def test_a_child_that_ignores_the_terminate_too_is_killed_in_the_end(make):
    run = make("unkillable-but-by-kill", teardown_wait=1, terminate_wait=1)
    pid = run.wait_ready()
    os.kill(run.runner.pid, signal.SIGINT)
    code, _, _ = run.finish()
    assert code == 130
    time.sleep(0.3)
    assert not run.alive(pid), "SIGKILL ended it"


def test_a_second_interrupt_does_not_wait_the_rest_of_the_teardown_it_stops_the_child_now(make):
    run = make("leaves-on-term", teardown_wait=60, terminate_wait=5)
    pid = run.wait_ready()
    os.kill(run.runner.pid, signal.SIGINT)
    time.sleep(1.0)
    started = time.time()
    os.kill(run.runner.pid, signal.SIGINT)
    code, _, _ = run.finish(seconds=20)
    assert code == 130 and time.time() - started < 15, "not the sixty seconds of the wait"
    assert not run.alive(pid)


# --- how the child is started -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("capture", [False, True], ids=["streamed", "captured"])
def test_the_child_has_a_process_group_of_its_own(make, capture):
    run = make("reports-its-group", capture=capture)
    code, out, _ = run.finish()
    assert code == 0 and "returned 0" in out
    assert run.read("own-group") == "True"


@pytest.mark.parametrize("capture", [False, True], ids=["streamed", "captured"])
def test_the_child_has_no_terminal_input_so_a_background_group_is_never_stopped_for_reading_it(make, capture):
    """A process in a background group that reads the terminal is stopped (SIGTTIN): the child's input is /dev/null."""
    run = make("reads-input", capture=capture)
    # The runner's own input is an open pipe: a child that inherited it waits on it, and only the end of the test (communicate closes
    # the pipe) would let it go. A child with /dev/null reads its end at once.
    deadline = time.time() + 10
    while run.read("stdin") is None and time.time() < deadline:
        time.sleep(0.05)
    assert run.read("stdin") == "''", "the child waited on the runner's input"
    code, out, _ = run.finish()
    assert code == 0 and "returned 0" in out


def test_a_child_that_ends_by_itself_is_never_signalled(make):
    run = make("reports-its-group")
    run.finish()
    assert run.read("sigint-count") is None


# --- a terminal that has gone away ---------------------------------------------------------------------------------------------------------


class DeadTerminal:
    """What stderr is on a terminal that was hung up: every write and every flush fails with EIO."""

    def write(self, text: str) -> int:
        raise OSError(errno.EIO, "Input/output error")

    def flush(self) -> None:
        raise OSError(errno.EIO, "Input/output error")


def test_the_interrupt_is_forwarded_before_the_notice_is_printed_so_a_dead_terminal_cannot_keep_it_from_the_child(tmp_path, monkeypatch):
    """The notice used to be printed first: on a dead terminal it raised EIO, the SIGINT was never sent, and Harbor ran on."""
    from live import proc

    ready = tmp_path / "ready"
    code = (
        "import signal, sys, time\n"
        "signal.signal(signal.SIGINT, lambda *args: sys.exit(0))\n"
        f"open({str(ready)!r}, 'w').write('ready')\n"
        "time.sleep(60)\n"
    )
    child = subprocess.Popen([sys.executable, "-c", code], process_group=0)
    try:
        deadline = time.time() + 20
        while not ready.exists() and time.time() < deadline:
            time.sleep(0.05)
        assert ready.exists(), "the child never started"
        monkeypatch.setattr(sys, "stderr", DeadTerminal())
        proc._stop(child, graceful=True, name="harbor")  # must not raise
        assert child.poll() == 0, "the child left on the SIGINT it was sent"
    finally:
        if child.poll() is None:
            child.kill()
        child.wait()


@pytest.mark.parametrize(
    ("raised", "code"),
    [(KeyboardInterrupt(), 130), ("refusal", 2), (RuntimeError("a bug"), 2)],
    ids=["interrupt", "refusal", "bug"],
)
def test_the_command_line_ends_with_its_exit_code_even_when_it_cannot_say_why_to_a_dead_terminal(monkeypatch, raised, code):
    from live import cli
    from live.errors import Refusal

    error = Refusal("something to do first") if raised == "refusal" else raised

    def dispatch(args):
        raise error

    monkeypatch.setattr(cli, "dispatch", dispatch)
    monkeypatch.setattr(sys, "stderr", DeadTerminal())
    assert cli.main(["status"]) == code


@pytest.mark.parametrize("through_cli", [False, True], ids=["run_process", "cli.main"])
def test_a_terminal_that_is_hung_up_does_not_keep_the_interrupt_from_harbor(make, through_cli):
    """The case a pipe cannot make, and the existing SIGHUP test did not: the runner's own terminal goes away. The kernel sends it
    SIGHUP and every write to the terminal fails. The child must still get its one SIGINT and finish its own teardown."""
    run = make("teardown", terminal=True, through_cli=through_cli)
    pid = run.wait_ready()
    run.hang_up()
    code, _, _ = run.finish()
    assert run.read("sigint-count") == "1", "Harbor was never signalled: it would have gone on launching trials with the key"
    assert run.read("teardown-done") == "yes", "the child was killed in the middle of its teardown"
    assert code in (130, 120), "130, or 120 where Python cannot flush its output to the dead terminal on the way out"
    assert not run.alive(pid)


@pytest.mark.parametrize("through_cli", [False, True], ids=["run_process", "cli.main"])
def test_a_ctrl_c_typed_on_a_terminal_that_is_still_there_is_forwarded_once_and_said(make, through_cli):
    run = make("teardown", terminal=True, through_cli=through_cli)
    pid = run.wait_ready()
    run.type(b"\x03")  # the terminal's interrupt character: the line discipline sends SIGINT to the runner's group, not the child's
    code, _, _ = run.finish()
    shown = run.terminal_output()
    assert code == 130 and run.read("sigint-count") == "1" and run.read("teardown-done") == "yes"
    assert "interrupted" in shown and "Ctrl-C again" in shown
    assert not run.alive(pid)
