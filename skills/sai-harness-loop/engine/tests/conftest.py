"""Fixtures for the sai-loop engine's tests.

No test reaches the network: the engine never opens a connection, and any socket a test makes raises. The clock is
frozen (SAI_LOOP_NOW) so every timestamp is the same synthetic one.
"""
from __future__ import annotations

import socket
from dataclasses import dataclass

import pytest

from tests.helpers import NOW, World, make_world


class _NoNetwork(socket.socket):
    def __init__(self, *args, **kwargs):
        raise RuntimeError("network")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(socket, "socket", _NoNetwork)


@pytest.fixture(autouse=True)
def frozen_clock(monkeypatch):
    monkeypatch.setenv("SAI_LOOP_NOW", NOW)
    monkeypatch.delenv("SAI_DEBUG", raising=False)


@dataclass
class Result:
    code: int
    out: str
    err: str

    @property
    def key(self) -> str | None:
        """The refusal the error is (the key in refusals.py), or None."""
        from tests.helpers import key_of
        line = next((line for line in reversed(self.err.splitlines()) if line.startswith("error: ")), None)
        return key_of(line) if line else None


@pytest.fixture
def loop(capsys, request):
    """Run the command line in this process: loop("status", run) -> Result(code, out, err).

    Where the command is compare or final, the summary files it is given are first registered in the run's ledger, as
    `sai-loop summarize` would have, from a job that ran the agent the command names in full (tests/helpers.py,
    register_given_summaries), and a second compare of a candidate is given the --again it needs: most of these tests are about
    the keep rule and what follows, not about where a summary came from or the immutability of a compare.
    A test marked `strict_ledger` gets no such help, and sees the gate as a person does. Likewise the person's steps (accept,
    holdout, rescope, and a compare given --again) are given `--by` with a role where a test gives none, unless the test is marked
    `strict_roles`. A compare needs the run's controls recorded, or the person's `--without-controls`: where a test gives neither
    and the run has no controls, the compare is given the waiver, unless the test is marked `strict_controls`."""
    strict = request.node.get_closest_marker("strict_ledger") is not None
    roles = request.node.get_closest_marker("strict_roles") is None
    waived = request.node.get_closest_marker("strict_controls") is None

    def call(*argv) -> Result:
        from sai_loop import cli
        args = [str(item) for item in argv]
        if not strict and args and args[0] in ("compare", "final", "controls"):
            from tests.helpers import register_given_summaries
            args = register_given_summaries(args)
        if waived:
            from tests.helpers import with_waiver
            args = with_waiver(args)
        if roles:
            from tests.helpers import with_role
            args = with_role(args)
        code = cli.main(args)
        out, err = capsys.readouterr()
        return Result(code, out, err)
    return call


@pytest.fixture
def world(tmp_path) -> World:
    return make_world(tmp_path / "world")


@pytest.fixture
def run(tmp_path, world, loop):
    """A run made by `init` with every split, the ethos and the default budget."""
    folder = tmp_path / "runs" / "r1"
    made = loop(*world.init_argv(folder))
    assert made.code == 0, made.err
    return folder
