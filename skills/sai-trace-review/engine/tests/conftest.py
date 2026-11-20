"""Fixtures for the agent-trace-review script's tests (builders in traces.py)."""

import os

import pytest
from sai_trace.practice_checks import STRICT_ENV

from tests.traces import (
    build_trace,
    busy_rows,
    clean_rows,
    flagged_rows,
    harness_rows,
)

# A check that raises fails the test, here and in the CLI's subprocesses, where in production its rule is only not seen.
os.environ[STRICT_ENV] = "1"


@pytest.fixture
def harness_trace() -> dict:
    return build_trace(harness_rows())


@pytest.fixture
def flagged_trace() -> dict:
    return build_trace(flagged_rows())


@pytest.fixture
def busy_trace() -> dict:
    return build_trace(busy_rows(), trace_id="trace-busy-0001", totalCost=0.04)


@pytest.fixture
def clean_trace() -> dict:
    return build_trace(clean_rows(), trace_id="trace-clean-001", totalCost=0.002, service="cafe-agent",
                       output={"output": "Three cafés nearby."})
