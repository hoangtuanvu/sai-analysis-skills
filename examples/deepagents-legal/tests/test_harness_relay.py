"""NeMo Relay in the harness: off unless asked, ATOF and ATIF under the artifacts, stripped unless content is asked for.

Spike S3's findings, held: the observability config is `version = 4`; Relay needs both its middleware and its
callback handler; the agent runs under no extra Agent scope (one trajectory per run). The policy that strips what
Relay publishes is tested apart (test_relay_policy.py).
"""

from __future__ import annotations

import json

import nemo_relay
import pytest

import harness_run as hr
from agent_folders import write_agent
from fakes import call, reply, scripted
from relay_run import PLANTED, leaks, planted_model, relay_files
from legal_harness.relay import relay_config, relay_enabled

pytestmark = pytest.mark.usefixtures("warm_imports")

ANSWER = "Theo khoản 1 Điều 7 Luật 31/2099/QH99, không quá 15 ngày làm việc."
QUESTION = "Tôi là someone@example.com. Thời hạn cấp đổi sổ đỏ là bao lâu?"


def model():
    return scripted(
        reply("", call("get_provision", provision_id="31/2099/QH99#d7.k1"), tokens=(120, 18)),
        reply(ANSWER, tokens=(160, 22)),
    )


def test_relay_is_off_unless_legal_relay_is_on(tmp_path, artifacts, monkeypatch):
    assert not relay_enabled({}) and not relay_enabled({"LEGAL_RELAY": "0"}) and not relay_enabled({"LEGAL_RELAY": "off"})
    assert relay_enabled({"LEGAL_RELAY": "1"}) and relay_enabled({"LEGAL_RELAY": "true"})
    hr.run(write_agent(tmp_path), model(), question=QUESTION)
    assert not (artifacts / "relay").exists()


@pytest.mark.parametrize("content", [False, True])
def test_the_config_is_valid_observability_version_4_and_always_has_the_policy(tmp_path, content):
    config = relay_config(tmp_path, agent_name="legal-assistant", model_name="openai:m", content=content)
    observability = next(c for c in config["components"] if c["kind"] == "observability")["config"]
    assert observability["version"] == 4
    assert observability["atof"]["sinks"][0]["output_directory"] == str(tmp_path / "atof")
    assert observability["atif"]["output_directory"] == str(tmp_path / "atif")
    validation = nemo_relay.plugin.validate(config)
    errors = [d for d in validation["config"]["diagnostics"] if d.get("level") == "error"]
    assert errors == []


def test_a_run_in_content_mode_writes_one_atof_file_and_one_atif_trajectory_with_the_content(tmp_path, artifacts, monkeypatch):
    monkeypatch.setenv("LEGAL_RELAY", "1")
    monkeypatch.setenv("LEGAL_RELAY_CONTENT", "1")
    hr.run(write_agent(tmp_path), model(), question=QUESTION)

    events = (artifacts / "relay" / "atof" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(events) > 4 and all(json.loads(line) for line in events)
    trajectories = sorted((artifacts / "relay" / "atif").glob("trajectory-*.json"))
    assert len(trajectories) == 1, "no extra wrapping Agent scope: one run is one trajectory"
    text = trajectories[0].read_text(encoding="utf-8")
    assert "get_provision" in text and "15 ngày làm việc" in text and "someone@example.com" in text
    assert (artifacts / "final-answer.txt").read_text(encoding="utf-8") == ANSWER, "the contract's files are still written"
    assert len(hr.read_calls(artifacts)) == 1


def test_relay_on_strips_by_default_and_keeps_names_and_token_counts(tmp_path, artifacts, monkeypatch):
    monkeypatch.setenv("LEGAL_RELAY", "1")
    hr.run(write_agent(tmp_path), model(), question=QUESTION)

    atof = (artifacts / "relay" / "atof" / "events.jsonl").read_text(encoding="utf-8")
    [trajectory] = (artifacts / "relay" / "atif").glob("trajectory-*.json")
    atif = trajectory.read_text(encoding="utf-8")
    for text in (atof, atif):
        assert "someone@example.com" not in text
        assert "15 ngày làm việc" not in text
        assert "Thời hạn cấp đổi" not in text
        assert "[REDACTED]" in text
        assert "get_provision" in text, "tool names are identifiers: they survive"
        assert "call_" in text, "tool-call ids survive"
    steps = json.loads(atif)["steps"]
    assert any(step.get("metrics", {}).get("prompt_tokens") for step in steps), "token metrics survive"
    # The contract's own files are the verifier's evidence, not telemetry: the policy is for what Relay publishes.
    assert "15 ngày làm việc" in (artifacts / "tool-calls.jsonl").read_text(encoding="utf-8")


def test_a_run_with_relay_on_leaves_none_of_the_planted_texts_in_any_relay_file(tmp_path, artifacts, monkeypatch):
    """Every leak shape the strip policy once let through, planted in one run: a bare phone number as a tool argument,
    compact JSON as a tool result, CJK text and Vietnamese prose in the question."""
    monkeypatch.setenv("LEGAL_RELAY", "1")
    hr.run(write_agent(tmp_path), planted_model(), question=PLANTED)

    files = relay_files(artifacts)
    assert {p.name for p in files} >= {"events.jsonl"} and any(p.name.startswith("trajectory-") for p in files)
    assert leaks(artifacts) == {}
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert "search_law" in text and "check_validity" in text, "the structure is there: the tool names"
    contract = (artifacts / "tool-calls.jsonl").read_text(encoding="utf-8")
    assert "0912345678" in contract and "in_force" in contract, "the verifier's own files are not stripped"
    assert "15 ngày làm việc" in (artifacts / "final-answer.txt").read_text(encoding="utf-8")


def test_the_same_run_in_content_mode_keeps_the_content_so_the_scan_above_can_fail(tmp_path, artifacts, monkeypatch):
    monkeypatch.setenv("LEGAL_RELAY", "1")
    monkeypatch.setenv("LEGAL_RELAY_CONTENT", "1")
    hr.run(write_agent(tmp_path), planted_model(), question=PLANTED)
    text = "".join(p.read_text(encoding="utf-8") for p in relay_files(artifacts))
    for needle in ("someone@example.com", "0912345678", "你好世界", "Thời hạn cấp đổi"):
        assert needle in text, needle
