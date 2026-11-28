"""A Relay failure in the middle of a run must not let the rest of the run reach ATOF and ATIF unredacted.

Relay tears its plugins down in the reverse of the order they were registered, and a teardown that goes wrong keeps
what it could not remove. With the exporters registered before the policy, the policy is removed first and the
exporters are left to publish whatever comes next: the rest of the run, unredacted. So the policy is listed first
(it is removed last), and nothing may emit into an activation that is closing: the run has ended and its callback
handler is detached before the activation is closed.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from uuid import uuid4

import nemo_relay
import pytest

import harness_run as hr
from agent_folders import write_agent
from legal_harness import make_graph, relay
from legal_harness.relay import relay_config
from relay_run import PLANTED, leaks, planted_model, relay_files

pytestmark = pytest.mark.usefixtures("warm_imports")


@pytest.fixture(autouse=True)
def relay_on(artifacts, monkeypatch):
    """Relay on for every test here. It asks for `artifacts` so that fixture, which clears the flags, runs first."""
    monkeypatch.setenv("LEGAL_RELAY", "1")


# --- the order --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("content", [False, True])
def test_the_policy_is_registered_before_the_exporters_so_that_it_is_removed_after_them(content, tmp_path):
    config = relay_config(tmp_path, agent_name="a", model_name="m", content=content)
    assert [c["kind"] for c in config["components"]] == ["pii_redaction", "observability"]


# --- nothing emits into a closing activation --------------------------------------------------------------------------


def test_a_detached_handler_drops_every_callback_it_is_given_afterwards(monkeypatch):
    from nemo_relay.integrations.deepagents import NemoRelayDeepAgentsCallbackHandler as Base

    seen: list[str] = []
    monkeypatch.setattr(Base, "on_tool_start", lambda self, *a, **k: seen.append("tool_start"))
    monkeypatch.setattr(Base, "on_llm_end", lambda self, *a, **k: seen.append("llm_end"))
    relay._handler_class.cache_clear()
    try:
        handler = relay.make_handler()
        handler.on_tool_start({}, "{}", run_id=uuid4())
        handler.detach()
        handler.on_tool_start({}, "{}", run_id=uuid4())
        handler.on_llm_end(None, run_id=uuid4())
    finally:
        relay._handler_class.cache_clear()
    assert seen == ["tool_start"]


def test_every_callback_the_relay_handler_has_is_guarded():
    from nemo_relay.integrations.deepagents import NemoRelayDeepAgentsCallbackHandler as Base

    handler_class = type(relay.make_handler())
    callbacks = [n for n in dir(Base) if n.startswith("on_") and callable(getattr(Base, n))]
    assert len(callbacks) >= 15
    assert [n for n in callbacks if getattr(handler_class, n) is getattr(Base, n)] == []
    assert issubclass(handler_class, Base) and handler_class.raise_error is Base.raise_error


class Spy:
    """Records the order of: the activation opening, the run ending, the handler detaching, the activation closing."""

    def __init__(self, monkeypatch):
        self.order: list[str] = []
        original = nemo_relay.plugin.activate

        @contextlib.asynccontextmanager
        async def activate(config, *args, **kwargs):
            async with original(config, *args, **kwargs) as activation:
                self.order.append("activated")
                self.activation = activation
                try:
                    yield activation
                finally:
                    self.order.append("closing")

        monkeypatch.setattr(nemo_relay.plugin, "activate", activate)
        make = relay.make_handler

        def make_handler():
            handler = make()
            detach = handler.detach
            handler.detach = lambda: (self.order.append("detached"), detach())[1]
            return handler

        monkeypatch.setattr(relay, "make_handler", make_handler)


async def invoke_with_spy(spy, tmp_path, model, *, cancel_after=None):
    async with make_graph(hr.config_for(), write_agent(tmp_path), model_factory=lambda name, **kw: model) as graph:
        original = graph.agent.ainvoke

        class Agent:
            async def ainvoke(self, *args, **kwargs):
                try:
                    return await original(*args, **kwargs)
                finally:
                    spy.order.append("run ended")

        graph.agent = Agent()
        task = asyncio.ensure_future(graph.ainvoke({"messages": [{"role": "user", "content": PLANTED}]}, hr.config_for()))
        if cancel_after is not None:
            await asyncio.sleep(cancel_after)
            task.cancel()
        return await task


def test_the_run_ends_and_the_handler_detaches_before_the_activation_closes(tmp_path, artifacts, monkeypatch):
    spy = Spy(monkeypatch)
    asyncio.run(invoke_with_spy(spy, tmp_path, planted_model()))
    assert spy.order == ["activated", "run ended", "detached", "closing"]


def test_also_when_the_run_fails(tmp_path, artifacts, monkeypatch):
    spy = Spy(monkeypatch)
    with pytest.raises(RuntimeError, match="model down"):
        asyncio.run(invoke_with_spy(spy, tmp_path, planted_model(fail_after=1)))
    assert spy.order == ["activated", "run ended", "detached", "closing"]


def test_also_when_the_run_is_cancelled_by_a_timeout(tmp_path, artifacts, monkeypatch):
    spy = Spy(monkeypatch)
    model = planted_model()
    slow = model._generate

    def slow_generate(*args, **kwargs):
        threading.Event().wait(1.5)
        return slow(*args, **kwargs)

    object.__setattr__(model, "_generate", slow_generate)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(invoke_with_spy(spy, tmp_path, model, cancel_after=0.4))
    assert spy.order == ["activated", "run ended", "detached", "closing"]


# --- the scan: whatever fails, no planted text is in a Relay file -----------------------------------------------------


def failing_handler(at: int):
    """A handler that raises from its `at`-th callback on, and lets LangChain's callback manager raise it."""
    base = type(relay.make_handler())

    class Failing(base):
        raise_error = True
        seen = 0

        def _count(self, name, *args, **kwargs):
            type(self).seen += 1
            if type(self).seen >= at:
                raise RuntimeError("relay failed")
            return getattr(super(), name)(*args, **kwargs)

    for name in ("on_chain_start", "on_chat_model_start", "on_llm_end", "on_tool_start", "on_tool_end", "on_chain_end"):
        setattr(Failing, name, lambda self, *args, _n=name, **kwargs: Failing._count(self, _n, *args, **kwargs))
    return Failing()


def run_and_scan(tmp_path, artifacts, model, *, expect_error: bool | None = None):
    try:
        hr.run(write_agent(tmp_path), model, question=PLANTED)
        failed = False
    except BaseException:
        failed = True
    if expect_error is not None:
        assert failed is expect_error
    return leaks(artifacts)


@pytest.mark.parametrize("fails_after", [0, 1, 2])
def test_the_model_failing_at_any_point_leaves_no_planted_text_in_relay_files(fails_after, tmp_path, artifacts):
    assert run_and_scan(tmp_path, artifacts, planted_model(fail_after=fails_after), expect_error=True) == {}
    assert (artifacts / "relay" / "atof" / "events.jsonl").exists(), "relay did record: the scan is not vacuous"


@pytest.mark.parametrize("at", [1, 3, 6, 9, 12])
def test_relay_failing_in_its_own_callbacks_at_any_point_leaves_no_planted_text(at, tmp_path, artifacts, monkeypatch):
    monkeypatch.setattr(relay, "make_handler", lambda: failing_handler(at))
    assert run_and_scan(tmp_path, artifacts, planted_model()) == {}


def test_a_flush_that_fails_leaves_no_planted_text(tmp_path, artifacts, monkeypatch):
    async def broken(*args, **kwargs):
        raise RuntimeError("flush failed")

    monkeypatch.setattr(nemo_relay.subscribers, "flush_async", broken)
    assert run_and_scan(tmp_path, artifacts, planted_model(), expect_error=True) == {}


@pytest.mark.parametrize("before_reply", [0, 1, 2])
def test_an_activation_torn_down_in_the_middle_of_the_run_leaves_no_planted_text(before_reply, tmp_path, artifacts, monkeypatch):
    """The failure the ordering is for: Relay closes (as its host does when something goes wrong) while the run goes on."""
    spy = Spy(monkeypatch)
    loop_box: dict = {}
    original = relay.relay_session

    @contextlib.asynccontextmanager
    async def remember_loop(config):
        loop_box["loop"] = asyncio.get_running_loop()
        async with original(config) as handler:
            yield handler

    monkeypatch.setattr("legal_harness.graph.relay_session", remember_loop)
    model = planted_model()
    generate = model._generate

    def tearing_generate(*args, **kwargs):
        if model.replies_given == before_reply and getattr(spy, "activation", None) is not None:
            asyncio.run_coroutine_threadsafe(spy.activation.close(), loop_box["loop"])  # not awaited: the run goes on
        return generate(*args, **kwargs)

    object.__setattr__(model, "_generate", tearing_generate)
    assert run_and_scan(tmp_path, artifacts, model) == {}


# --- the text of an exception, pinned: stripped like any string, with the type name published as it is ----------------------


class Down(RuntimeError):
    """A model client's own exception class."""


def failing_with(model, error):
    """The model answers once, then raises `error`."""
    generate = model._generate

    def fail(*args, **kwargs):
        if model.replies_given >= 1:
            raise error
        return generate(*args, **kwargs)

    object.__setattr__(model, "_generate", fail)
    return model


def relay_text(artifacts) -> str:
    return "".join(path.read_text(encoding="utf-8") for path in relay_files(artifacts))


def test_the_text_of_an_exception_is_stripped_like_any_string_and_its_type_name_is_published(tmp_path, artifacts):
    message = "model down: could not reach someone@example.com at 10.20.30.40"
    run_and_scan(tmp_path, artifacts, failing_with(planted_model(), Down(message)), expect_error=True)
    text = relay_text(artifacts)
    assert text, "relay did record: the scan is not vacuous"
    assert "someone@example.com" not in text and "10.20.30.40" not in text and "could not reach" not in text
    assert '"exception.type":"Down"' in text, "the type name is published as it is"


def test_an_exception_message_of_one_token_survives_the_policy_like_any_one_token_string(tmp_path, artifacts):
    run_and_scan(tmp_path, artifacts, failing_with(planted_model(), Down("Timeout")), expect_error=True)
    assert "Down('Timeout')" in relay_text(artifacts)


def test_the_scan_can_fail_it_finds_the_planted_texts_when_the_content_is_asked_for(tmp_path, artifacts, monkeypatch):
    monkeypatch.setenv("LEGAL_RELAY_CONTENT", "1")
    found = run_and_scan(tmp_path, artifacts, planted_model())
    assert found and any("someone@example.com" in hits for hits in found.values())
    assert relay_files(artifacts)
