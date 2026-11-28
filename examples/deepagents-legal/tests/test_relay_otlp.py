"""Relay starts OTLP exporters on its own when OTEL_EXPORTER_OTLP_ENDPOINT is set, unless its config says it must not.

A shell that exports that variable for another tool would then send the run to its collector: in content mode, the
whole transcript in clear text. The harness's config carries an explicit `opentelemetry: {enabled: false}`, which
Relay reads as an opt-out of the automatic exporters.
"""

from __future__ import annotations

import nemo_relay
import pytest

import harness_run as hr
from agent_folders import write_agent
from legal_harness import graph, relay
from legal_harness.relay import relay_config
from otlp_collector import Collector
from relay_run import PLANTED, planted_model

pytestmark = pytest.mark.usefixtures("warm_imports")


@pytest.fixture(autouse=True)
def relay_content_on(artifacts, monkeypatch):
    """Content mode, the worst case: what would reach a collector is the transcript itself."""
    monkeypatch.setenv("LEGAL_RELAY", "1")
    monkeypatch.setenv("LEGAL_RELAY_CONTENT", "1")
    for name, value in (("OTEL_BSP_SCHEDULE_DELAY", "100"), ("OTEL_BLRP_SCHEDULE_DELAY", "100"), ("OTEL_METRIC_EXPORT_INTERVAL", "200")):
        monkeypatch.setenv(name, value)


@pytest.mark.parametrize("content", [False, True])
def test_the_config_opts_out_of_the_automatic_otlp_exporters(content, tmp_path):
    config = relay_config(tmp_path, agent_name="a", model_name="m", content=content)
    observability = next(c for c in config["components"] if c["kind"] == "observability")["config"]
    assert observability["opentelemetry"] == {"enabled": False}
    errors = [d for d in nemo_relay.plugin.validate(config)["config"]["diagnostics"] if d.get("level") == "error"]
    assert errors == []


def test_a_collector_in_the_environment_receives_nothing(tmp_path, artifacts, monkeypatch):
    with Collector() as collector:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", collector.endpoint)
        hr.run(write_agent(tmp_path), planted_model(), question=PLANTED)
    assert collector.requests == []


def test_the_same_collector_would_have_received_the_transcript_without_the_opt_out(tmp_path, artifacts, monkeypatch):
    """The control: take the section out and the run reaches the collector, so the test above can fail."""

    def without_the_section(*args, **kwargs):
        config = relay.relay_config(*args, **kwargs)
        next(c for c in config["components"] if c["kind"] == "observability")["config"].pop("opentelemetry")
        return config

    monkeypatch.setattr(graph, "relay_config", without_the_section)
    with Collector() as collector:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", collector.endpoint)
        hr.run(write_agent(tmp_path), planted_model(), question=PLANTED)
    assert collector.requests, "Relay exported on its own"
    assert collector.received("someone@example.com"), "and what it exported was the transcript"
