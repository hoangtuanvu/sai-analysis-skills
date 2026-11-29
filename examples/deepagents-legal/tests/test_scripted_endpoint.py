"""The scripted endpoint the end-to-end test uses: a reply that depends on the request and not on the order requests arrive in."""

from __future__ import annotations

import json
import urllib.request

from scripted_endpoint import ANSWER, ScriptedEndpoint


def ask(endpoint: ScriptedEndpoint, messages: list[dict], key: str = "k") -> dict:
    request = urllib.request.Request(
        f"http://127.0.0.1:{endpoint.port}/v1/chat/completions",
        data=json.dumps({"model": "m/1", "messages": messages}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.loads(response.read())["choices"][0]["message"]


def test_each_conversation_gets_its_own_three_replies_whatever_the_order_the_requests_arrive_in():
    user = {"role": "user", "content": "q"}
    result = {"role": "tool", "content": "r", "tool_call_id": "x"}
    with ScriptedEndpoint() as endpoint:
        third = ask(endpoint, [user, result, result])  # a conversation that is further on arrives first
        first = ask(endpoint, [user])
        second = ask(endpoint, [user, result])
    assert third["content"] == ANSWER and not third.get("tool_calls")
    assert first["tool_calls"][0]["function"]["name"] == "search_law"
    assert second["tool_calls"][0]["function"]["name"] == "get_provision"


def test_it_records_the_path_the_key_and_the_model_of_every_request():
    with ScriptedEndpoint() as endpoint:
        ask(endpoint, [{"role": "user", "content": "q"}], key="nvapi-made-up")
        [seen] = endpoint.requests
    assert (seen.path, seen.authorization, seen.model) == ("/v1/chat/completions", "Bearer nvapi-made-up", "m/1")


def test_containers_reach_it_as_host_docker_internal():
    with ScriptedEndpoint() as endpoint:
        assert endpoint.container_url == f"http://host.docker.internal:{endpoint.port}/v1"
