"""LangChain's own tracing: off for the run, whatever the shell exports.

Harbor forwards LANGSMITH_API_KEY, LANGSMITH_TRACING and the other LangSmith variables from the host into the agent's
container, and LangChain posts a full trace (every message, tool argument and result) to LangSmith when they are set.
That is a third party receiving the transcript, so the harness turns tracing off for the run unless LEGAL_LANGSMITH is
on, and the test points the endpoint at a collector on loopback.
"""

from __future__ import annotations

import pytest
from langchain_core.tracers.langchain import wait_for_all_tracers

import harness_run as hr
from agent_folders import write_agent
from fakes import reply, scripted
from otlp_collector import Collector

ANSWER = "Theo khoản 1 Điều 7: 15 ngày làm việc."


def forget_langsmiths_environment() -> None:
    """LangSmith keeps the environment variables it has read for the life of the process (functools.lru_cache), so a test
    that invoked a tool before this module set its own variables would leave this module the values it saw."""
    from langsmith import utils

    utils.get_env_var.cache_clear()
    utils.get_tracer_project.cache_clear()


@pytest.fixture(autouse=True)
def langsmith_in_the_shell(artifacts, monkeypatch):
    monkeypatch.delenv("LEGAL_LANGSMITH", raising=False)
    monkeypatch.setenv("LANGSMITH_API_KEY", "ls-test-not-a-key")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    # LangChain caches one LangSmith client, bound to the endpoint of the first run that used it: one per test here.
    monkeypatch.setattr("langsmith.run_trees._CLIENT", None)
    forget_langsmiths_environment()
    yield
    wait_for_all_tracers()
    monkeypatch.setattr("langsmith.run_trees._CLIENT", None)
    forget_langsmiths_environment()


def test_tracing_in_the_environment_sends_the_transcript_nowhere(tmp_path, monkeypatch):
    with Collector() as collector:
        monkeypatch.setenv("LANGSMITH_ENDPOINT", collector.endpoint)
        hr.run(write_agent(tmp_path), scripted(reply(ANSWER)), question="Câu hỏi riêng tư: someone@example.com")
        wait_for_all_tracers()
    assert collector.requests == []


@pytest.mark.parametrize("value", ["1", "true", "on"])
def test_legal_langsmith_is_the_explicit_opt_in_and_then_the_run_is_traced(value, tmp_path, monkeypatch):
    """The control: with the opt-in the collector is sent the run, so the test above can fail."""
    with Collector() as collector:
        monkeypatch.setenv("LANGSMITH_ENDPOINT", collector.endpoint)
        monkeypatch.setenv("LEGAL_LANGSMITH", value)
        hr.run(write_agent(tmp_path), scripted(reply(ANSWER)), question="Câu hỏi riêng tư: someone@example.com")
        wait_for_all_tracers()
    assert collector.requests, "LangChain traced the run to the endpoint it was given"
    assert collector.received("someone@example.com")


def test_a_value_that_is_not_a_flag_is_no_opt_in(tmp_path, monkeypatch):
    with Collector() as collector:
        monkeypatch.setenv("LANGSMITH_ENDPOINT", collector.endpoint)
        monkeypatch.setenv("LEGAL_LANGSMITH", "please")
        hr.run(write_agent(tmp_path), scripted(reply(ANSWER)))
        wait_for_all_tracers()
    assert collector.requests == []
