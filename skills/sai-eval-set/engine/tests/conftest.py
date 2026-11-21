"""Fixtures for the sai-evalset engine's tests (synthetic builders in traces.py and legal.py).

No test reaches the network: the engine never opens a connection, and any socket a test makes raises. Tests marked `slow`
(the time and memory budgets) run only with SAI_SLOW=1.
"""

import os
import socket

import pytest

from tests.traces import build_trace, harness_rows


class _NoNetwork(socket.socket):
    def __init__(self, *args, **kwargs):
        raise RuntimeError("network")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(socket, "socket", _NoNetwork)


def pytest_collection_modifyitems(config, items):
    if os.environ.get("SAI_SLOW") == "1":
        return
    skip = pytest.mark.skip(reason="a budget test: run it with SAI_SLOW=1")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def harness_trace() -> dict:
    return build_trace(harness_rows())
