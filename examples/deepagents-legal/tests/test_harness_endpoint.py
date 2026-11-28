"""The path the scripted chat model skips: the harness's real model client, talking to an OpenAI-compatible endpoint.

Under Harbor the model is `init_chat_model("openai:<id>", base_url=…)`, the key comes from OPENAI_API_KEY, and the
endpoint is whatever `--base-url` names. Here the endpoint is a script on localhost: no real model, but the real client.
"""

from __future__ import annotations

import pytest

import harness_run as hr
from agent_folders import write_agent
from fake_openai import FakeOpenAI, tool_call
from fakes import reply, scripted
from legal_harness import HarnessError

ANSWER = "Theo khoản 1 Điều 7 Luật 31/2099/QH99, không quá 15 ngày làm việc."
KEY = "sk-test-not-a-real-key"


def test_the_real_client_speaks_chat_completions_with_the_key_from_the_environment_and_the_tools(tmp_path, artifacts, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    with FakeOpenAI(
        {"content": None, "tool_calls": [tool_call("get_provision", {"provision_id": "31/2099/QH99#d7.k1"}, "call_a")]},
        {"content": ANSWER},
    ) as endpoint:
        config = hr.config_for()
        config["configurable"]["model_kwargs"] = {"base_url": endpoint.base_url}
        result = hr.run(write_agent(tmp_path), None, config=config, real_client=True)

    assert result["messages"][-1].content == ANSWER
    assert (artifacts / "final-answer.txt").read_text(encoding="utf-8") == ANSWER
    [call] = hr.read_calls(artifacts)
    assert call["name"] == "get_provision" and "15 ngày làm việc" in call["result"]

    first, second = endpoint.requests
    assert first["path"] == second["path"] == "/v1/chat/completions", "chat completions, not the Responses API"
    assert first["headers"]["authorization"] == f"Bearer {KEY}"
    body = first["body"]
    assert body["model"] == "fake-model", "the provider prefix (openai:) is not sent"
    assert body["messages"][0]["role"] == "system" and "You answer legal questions" in str(body["messages"][0]["content"])
    offered = {tool["function"]["name"] for tool in body["tools"]}
    assert {"search_law", "get_provision", "get_document", "check_validity", "task", "read_file"} <= offered
    follow_up = second["body"]["messages"][-1]
    assert follow_up["role"] == "tool" and "15 ngày làm việc" in str(follow_up["content"])

    everything_written = "".join(p.read_text(encoding="utf-8") for p in artifacts.iterdir())
    assert KEY not in everything_written


def test_the_key_never_comes_from_model_kwargs_which_harbor_writes_into_config_json(tmp_path, artifacts, monkeypatch):
    """Harbor records the run's kwargs and base_url in config.json beside the job: a key there is a key on disk."""
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    with FakeOpenAI({"content": ANSWER}) as endpoint:
        config = hr.config_for()
        config["configurable"]["model_kwargs"] = {"base_url": endpoint.base_url, "api_key": "sk-from-model-kwargs"}
        with pytest.raises(HarnessError, match="OPENAI_API_KEY") as refused:
            hr.run(write_agent(tmp_path), None, config=config, real_client=True)
    assert "api_key" in str(refused.value), "it names the key"
    assert "sk-from-model-kwargs" not in str(refused.value), "and never the value"
    assert endpoint.requests == [], "nothing was sent"


@pytest.mark.parametrize(
    ("model_kwargs", "named"),
    [
        ({"api_key": "VALUE-1"}, "api_key"),
        ({"openai_api_key": "VALUE-1"}, "openai_api_key"),
        ({"anthropic_api_key": "VALUE-1"}, "anthropic_api_key"),
        ({"api-key": "VALUE-1"}, "api-key"),
        ({"token": "VALUE-1"}, "token"),
        ({"client_secret": "VALUE-1"}, "client_secret"),
        ({"default_headers": {"Authorization": "Bearer VALUE-1"}}, "Authorization"),
        ({"extra_headers": {"X-Api-Key": "VALUE-1"}}, "X-Api-Key"),
        ({"base_url": "https://user:VALUE-1@h.example/v1"}, "base_url"),
        ({"base_url": "https://h.example/v1?api_key=VALUE-1"}, "base_url"),
    ],
)
def test_a_credential_anywhere_in_model_kwargs_is_refused_by_name_and_never_by_value(model_kwargs, named, tmp_path, artifacts):
    config = hr.config_for()
    config["configurable"]["model_kwargs"] = {"base_url": "http://model.invalid/v1", **model_kwargs}
    with pytest.raises(HarnessError) as refused:
        hr.run(write_agent(tmp_path), scripted(reply(ANSWER)), config=config)
    message = str(refused.value)
    assert named in message and "VALUE-1" not in message
    assert refused.value.__cause__ is None and "VALUE-1" not in repr(refused.value.__context__)


@pytest.mark.parametrize(
    "model_kwargs",
    [{"base_url": "http://model.invalid/v1"}, {"base_url": "https://h.example/v1?api-version=2024-02-01"}, {"timeout": 30, "max_retries": 1}, {"temperature": 0, "model_provider": "openai"}],
)
def test_ordinary_model_kwargs_are_accepted(model_kwargs, tmp_path, artifacts):
    config = hr.config_for()
    config["configurable"]["model_kwargs"] = model_kwargs
    hr.run(write_agent(tmp_path), scripted(reply(ANSWER)), config=config)


# --- credential names, whole: both directions -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model_kwargs", "named"),
    [
        ({"apikey": "VALUE-1"}, "apikey"),
        ({"apiKey": "VALUE-1"}, "apiKey"),
        ({"OPENAI_API_KEY": "VALUE-1"}, "OPENAI_API_KEY"),
        ({"access_token": "VALUE-1"}, "access_token"),
        ({"id_token": "VALUE-1"}, "id_token"),
        ({"password": "VALUE-1"}, "password"),
        ({"secret": "VALUE-1"}, "secret"),
        ({"private_key": "VALUE-1"}, "private_key"),
        ({"subscription_key": "VALUE-1"}, "subscription_key"),
        ({"authorization": "VALUE-1"}, "authorization"),
        ({"bearer": "VALUE-1"}, "bearer"),
        ({"cookie": "VALUE-1"}, "cookie"),
        ({"default_headers": {"Ocp-Apim-Subscription-Key": "VALUE-1"}}, "Ocp-Apim-Subscription-Key"),
        ({"default_headers": {"X-Gateway-Key": "VALUE-1"}}, "X-Gateway-Key"),
        ({"default_headers": {"Cookie": "VALUE-1"}}, "Cookie"),
        ({"default_headers": {"Set-Cookie": "VALUE-1"}}, "Set-Cookie"),
        ({"extra_headers": {"X-Auth": "VALUE-1"}}, "X-Auth"),
        ({"extra_headers": {"Proxy-Authorization": "VALUE-1"}}, "Proxy-Authorization"),
        ({"default_headers": {"x-amz-security-token": "VALUE-1"}}, "x-amz-security-token"),
    ],
)
def test_a_credential_named_in_any_of_its_usual_spellings_is_refused_by_name_and_never_by_value(model_kwargs, named):
    from legal_harness.graph import check_model_kwargs

    with pytest.raises(HarnessError) as refused:
        check_model_kwargs({"base_url": "http://model.invalid/v1", **model_kwargs})
    assert named in str(refused.value) and "VALUE-1" not in str(refused.value)


@pytest.mark.parametrize(
    "model_kwargs",
    [
        {"max_tokens": 256},
        {"max_completion_tokens": 512, "temperature": 0.2},
        {"tiktoken_model_name": "gpt-4o", "tiktoken_cache_dir": "/tmp/tiktoken"},
        {"reasoning_effort": "low", "service_tier": "auto", "seed": 7, "top_p": 0.9, "n": 1, "stop": ["END"]},
        {"extra_body": {"top_k": 20, "min_tokens": 1}},
        {"default_headers": {"X-Request-Id": "r-1", "User-Agent": "legal-harness", "Accept": "application/json", "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"}},
        {"organization": "to4", "default_query": {"api-version": "2024-02-01"}},
    ],
)
def test_a_count_of_tokens_and_an_ordinary_header_are_not_credentials(model_kwargs):
    """`max_tokens` is a limit, not a token: a name is a credential's when a word in it says so, and `tokens` does not."""
    from legal_harness.graph import check_model_kwargs

    check_model_kwargs({"base_url": "http://model.invalid/v1", **model_kwargs})


def test_a_run_with_max_tokens_in_its_model_kwargs_reaches_the_model(tmp_path, artifacts):
    config = hr.config_for()
    config["configurable"]["model_kwargs"] = {"base_url": "http://model.invalid/v1", "max_tokens": 256}
    hr.run(write_agent(tmp_path), scripted(reply(ANSWER)), config=config)
    assert (artifacts / "final-answer.txt").read_text(encoding="utf-8") == ANSWER


# --- credentials in the rest of the run's configurable (`--ak configurable=...`) -----------------------------------------------


@pytest.mark.parametrize(
    ("extra", "named"),
    [
        ({"api_key": "VALUE-1"}, "api_key"),
        ({"OPENAI_API_KEY": "VALUE-1"}, "OPENAI_API_KEY"),
        ({"access_token": "VALUE-1"}, "access_token"),
        ({"password": "VALUE-1"}, "password"),
        ({"headers": {"Authorization": "Bearer VALUE-1"}}, "Authorization"),
        ({"nested": {"deeper": {"client_secret": "VALUE-1"}}}, "client_secret"),
        ({"calls": [{"x-gateway-key": "VALUE-1"}]}, "x-gateway-key"),
    ],
)
def test_a_credential_anywhere_in_the_runs_configurable_is_refused_by_name_and_never_by_value(extra, named, tmp_path, artifacts):
    config = hr.config_for(**extra)
    model = scripted(reply(ANSWER))
    with pytest.raises(HarnessError) as refused:
        hr.run(write_agent(tmp_path), model, config=config)
    message = str(refused.value)
    assert "configurable" in message and named in message and "VALUE-1" not in message and "OPENAI_API_KEY" in message
    assert refused.value.__cause__ is None
    assert model.seen == [], "nothing was asked of the model"


def test_what_harbor_itself_puts_in_the_configurable_is_not_a_credential(tmp_path, artifacts, monkeypatch):
    """thread_id, skills_dir, model, model_kwargs and mcp_servers (whose headers hold a ${VAR} template, by design)."""
    monkeypatch.setenv("LEGAL_TEST_TOKEN", "from-the-environment")
    remote = {"name": "world", "transport": "stdio", "url": None, "command": hr.WORLD["command"], "args": hr.WORLD["args"],
              "headers": {"Authorization": "Bearer ${LEGAL_TEST_TOKEN}"}}
    config = hr.config_for(servers=(remote,), thread_id="trial-9", custom_setting="fine")
    hr.run(write_agent(tmp_path), scripted(reply(ANSWER)), config=config)
    assert (artifacts / "final-answer.txt").read_text(encoding="utf-8") == ANSWER
