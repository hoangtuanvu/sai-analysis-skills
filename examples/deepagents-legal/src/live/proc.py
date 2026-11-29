"""Starting a process: the one place the runner does, so that a test can stand a fake in its place.

A process gets the environment it is handed and no other (never `os.environ` by default), so that what a child sees is written
down in commands.py, and a umask of 077 unless it is given another, so that what the engines write is private to the user. Harbor
is given 022 (context.HARBOR_UMASK): it uploads files it wrote on the host into the container with their modes, and the agent
runs there as an ordinary user, so a mode of 600 on `langgraph_runner.py` is a trial that dies on "Permission denied". What keeps
a run private is the 0700 folders above its files (the run's own, and its jobs/), which a transcript sits under whatever its mode. A captured process returns what it printed; an uncaptured one prints straight to the caller's streams,
which keeps Harbor's live progress table, and returns only its exit code.

An interrupt is Harbor's to finish. `subprocess.run` kills its child 0.25 s after a Ctrl-C, and Harbor, interrupted, is in the middle
of tearing its containers down: killed there, it leaves them running, and a container that is still running goes on making model calls
with the key (a security review saw two more, after the Ctrl-C). So the child is started in a process group of its own, which the
terminal's Ctrl-C does not reach, with no terminal input (a process in a background group that reads the terminal is stopped); an
interrupt of the runner (SIGINT, and SIGTERM and SIGHUP, which are the same to it) forwards exactly one SIGINT to that group and waits
for the child to leave by itself, up to TEARDOWN_WAIT. Only then does it escalate, to SIGTERM and after TERMINATE_WAIT to SIGKILL, and a
second interrupt does not wait: it escalates at once.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .errors import Refusal
from .notice import tell

CAPTURE_TIMEOUT = 1800  # seconds: a captured command (docker info, an engine step) that takes longer than half an hour is stopped
PRIVATE_UMASK = 0o077  # what every child writes (Harbor's transcripts, the engines' files) is for the user alone
TEARDOWN_WAIT = 120.0  # seconds a child that was interrupted is given to tear itself down: Harbor stops and removes its containers
TERMINATE_WAIT = 10.0  # seconds it is given after a SIGTERM, before a SIGKILL


@dataclass(frozen=True)
class Result:
    returncode: int
    stdout: str = ""
    stderr: str = ""


class Runner(Protocol):
    def __call__(self, argv: Sequence[str], *, env: Mapping[str, str], cwd: Path, capture: bool = False, umask: int = PRIVATE_UMASK) -> Result: ...


def _signal_group(child: subprocess.Popen[Any], signum: int) -> None:
    """A signal to the child's whole process group (the child leads it): Harbor, and the docker commands it started."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(child.pid, signum)


def _exited_within(child: subprocess.Popen[Any], seconds: float) -> bool:
    """Whether the child has exited by then; a further interrupt cuts the wait short and says no."""
    try:
        child.wait(timeout=seconds)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        return False
    return True


def _stop(child: subprocess.Popen[Any], *, graceful: bool, name: str) -> None:
    """Stop a child that must not go on. A graceful stop is an interrupt: one SIGINT, and the child's own teardown is waited for. Any
    other (a captured command that never ends) starts at SIGTERM. Either way it ends with a SIGKILL where nothing else did."""
    if child.poll() is not None:
        return
    if graceful:
        # The signal first, and the notice after it (notice.tell drops a write that fails): on a terminal that has been hung up a print
        # raises EIO, and one that came first ended the stop before the SIGINT, leaving Harbor running.
        _signal_group(child, signal.SIGINT)
        tell(f"interrupted: giving {name} up to {TEARDOWN_WAIT:g} s to tear down what it started (Ctrl-C again to stop it now)")
        if _exited_within(child, TEARDOWN_WAIT):
            return
    _signal_group(child, signal.SIGTERM)
    if _exited_within(child, TERMINATE_WAIT):
        return
    _signal_group(child, signal.SIGKILL)
    child.wait()


@contextlib.contextmanager
def _terminate_and_hangup_are_interrupts() -> Iterator[None]:
    """SIGTERM and SIGHUP to the runner (a supervisor stopping it, a closed terminal) are a Ctrl-C to it, so the child is stopped the same
    way. Only in the main thread, where Python lets a handler be set."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def interrupt(signum: int, frame: object) -> None:
        raise KeyboardInterrupt

    saved = {signum: signal.signal(signum, interrupt) for signum in (signal.SIGTERM, signal.SIGHUP)}
    try:
        yield
    finally:
        for signum, handler in saved.items():
            signal.signal(signum, handler if handler is not None else signal.SIG_DFL)


def run_process(argv: Sequence[str], *, env: Mapping[str, str], cwd: Path, capture: bool = False, umask: int = PRIVATE_UMASK) -> Result:
    name = Path(argv[0]).name
    if not Path(cwd).is_dir():
        raise Refusal(f"cannot start {name}: {cwd} is not a folder")
    sys.stdout.flush()
    sys.stderr.flush()
    options: dict[str, Any] = {"stdin": subprocess.DEVNULL, "process_group": 0, "umask": umask}
    if capture:
        options.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    try:
        child = subprocess.Popen(list(argv), env=dict(env), cwd=cwd, **options)
    except FileNotFoundError:
        raise Refusal(f"cannot start {argv[0]}: not found (is it installed, and on PATH?)") from None
    except PermissionError:
        raise Refusal(f"cannot start {argv[0]}: permission denied") from None

    with _terminate_and_hangup_are_interrupts():
        try:
            if capture:
                out, err = child.communicate(timeout=CAPTURE_TIMEOUT)
                return Result(child.returncode, out, err)
            return Result(child.wait())
        except subprocess.TimeoutExpired:
            _stop(child, graceful=False, name=name)
            child.communicate()
            raise Refusal(f"{argv[0]} did not finish in {CAPTURE_TIMEOUT} s and was stopped") from None
        except BaseException as stopped:
            _stop(child, graceful=isinstance(stopped, KeyboardInterrupt), name=name)
            if capture:
                with contextlib.suppress(Exception):
                    child.communicate()
            raise
