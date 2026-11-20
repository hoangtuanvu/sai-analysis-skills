"""Model calls: one per framework call, usage counted once, and what each prompt is made of."""

import json

import pytest
from sai_trace.calls import messages_of, model_calls
from sai_trace.load import normalize
from sai_trace.tokens import get_tokenizer

from tests.traces import ESCAPED_RESULT, build_trace, usage


def calls_of(raw: dict) -> list[dict]:
    return model_calls(normalize(raw, "t1", "t1.json"), get_tokenizer("chars"))


def test_nested_generations_are_one_call(harness_trace):
    calls = calls_of(harness_trace)
    assert [c["id"] for c in calls] == ["gen-wrap-00001", "gen-wrap-00002"]
    assert calls[0]["inner_id"] == "gen-client-0001"
    assert calls[0]["prompt_tokens"] == 10000          # the wrapper's copy of the usage is not added again
    assert calls[0]["completion_tokens"] == 50


def test_usage_cache_and_rates(harness_trace):
    first = calls_of(harness_trace)[0]
    assert first["cached_tokens"] == 9900
    assert first["cache_ratio"] == pytest.approx(0.99)
    assert first["ttft_s"] == pytest.approx(0.47)
    assert first["decode_tps"] == pytest.approx(50.0, abs=0.1)
    assert first["model"] == "vendor/model-x"


def test_composition_with_escaped_results(harness_trace):
    msgs, tools = messages_of(harness_trace["observations"][14]["input"])
    tool_msg = next(m for m in msgs if m.role == "tool")
    assert tool_msg.kind == "stringified-blocks"
    assert tool_msg.escapes >= 50
    assert "ñandú" in tool_msg.decoded
    assert len(tools) == 2
    second = calls_of(harness_trace)[1]
    parts = second["composition"]
    assert parts["escape_overhead"] > 0
    assert parts["tool_results"] > 0
    total = sum(parts[k] for k in ("system", "tool_schemas", "conversation", "tool_results", "escape_overhead"))
    assert abs(total - second["prompt_tokens"]) <= 1
    assert parts["scale"] > 0 and "chars" in parts["method"]
    assert second["escaped_results"] == 1 and second["escapes"] == tool_msg.escapes


def test_params_and_tool_calls_out(harness_trace):
    first, second = calls_of(harness_trace)
    assert first["params"]["temperature"] == 1
    assert first["params"]["max_tokens"] == "Infinity"
    assert first["tool_calls_out"] == ["search"]
    assert first["finish_reason"] == "tool_calls"
    assert second["tool_calls_out"] == []
    assert second["text_out_chars"] == len("Three cafés are a short walk from the station.")


def test_langchain_style_input_without_graph():
    fields = {"input": [{"type": "system", "content": "You are a helpful assistant for the cafe guide."},
                        {"type": "human", "content": "Hi"}, {"type": "ai", "content": "Hello! How can I help?"}],
              "output": {"content": "Sure."}}
    fields.update(usage(300, 0, 5))
    rows = [("root-span-0001", None, "SPAN", "handle_message", 0.0, 2.0, {}),
            ("only-gen-00001", "root-span-0001", "GENERATION", "ChatModel", 0.1, 1.9, fields)]
    trace = normalize(build_trace(rows), "t", "t.json")
    assert [n.layer for n in trace.nodes] == ["harness", "llm"]
    calls = model_calls(trace, get_tokenizer("chars"))
    assert len(calls) == 1 and calls[0]["inner_id"] is None
    assert calls[0]["composition"]["system"] > 0
    assert calls[0]["messages_in"] == 3


def test_tokenizer_chars_formula():
    assert get_tokenizer("chars").count("abcd" * 8 + "é" * 12 + "\\u00e9" * 2) == 24


def test_auto_tokenizer_never_downloads(tmp_path, monkeypatch):
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))     # an empty cache: o200k is not on this machine
    assert get_tokenizer("auto").name == "chars"


def test_escaped_fixture_is_ascii():
    assert ESCAPED_RESULT.isascii() and json.loads(ESCAPED_RESULT)[0]["type"] == "text"


def test_no_decode_rate_for_a_few_tokens():
    fields = {"input": {"messages": [{"role": "user", "content": "ok"}]}, "timeToFirstToken": 1.3,
              "output": {"content": "Done."}}
    fields.update(usage(1000, 0, 12))
    rows = [("root-span-0001", None, "SPAN", "turn", 0.0, 2.0, {}),
            ("only-gen-00001", "root-span-0001", "GENERATION", "ChatModel", 0.1, 1.5, fields)]
    assert model_calls(normalize(build_trace(rows), "t", "t.json"), get_tokenizer("chars"))[0]["decode_tps"] is None


def test_escaped_plain_json_is_detected():
    escaped = json.dumps({"text": "Café ñandú " * 40, "source": "guide"})        # Python's default: ASCII escapes
    msgs, _ = messages_of({"messages": [{"role": "user", "content": "find"},
                                        {"role": "tool", "tool_call_id": "c1", "content": escaped}]})
    tool = msgs[1]
    assert tool.kind == "escaped-json" and "ñandú" in tool.decoded
    fields = {"input": {"messages": [{"role": "user", "content": "find"},
                                     {"role": "tool", "tool_call_id": "c1", "content": escaped}]}}
    fields.update(usage(2000, 0, 10))
    rows = [("root-span-0001", None, "SPAN", "turn", 0.0, 2.0, {}),
            ("only-gen-00001", "root-span-0001", "GENERATION", "ChatModel", 0.1, 1.9, fields)]
    call = model_calls(normalize(build_trace(rows), "t", "t.json"), get_tokenizer("chars"))[0]
    assert call["escaped_results"] == 1 and call["composition"]["escape_overhead"] > 0


# Ruling P22: the digest's cache numbers stay as usage_of read them at 97b0d9d (keys holding cache_read or cached); only
# a key that says the tokens weren't cached stops counting.
LANGFUSE = {"input": 2000, "input_cache_read": 12000, "output": 50}           # Langfuse's normalized usage


def node_with(details: dict, prompt: int | None = 14000):
    from sai_trace.load import Node

    raw = {"usageDetails": details} | ({} if prompt is None else {"promptTokens": prompt})
    return Node("g", None, "GENERATION", "g", 0.0, 1.0, "DEFAULT", None, "llm", {}, raw)


@pytest.mark.parametrize("key", ["input_cache_read", "cache_read_input_tokens", "input_cached_tokens", "cached_tokens"])
def test_usage_reads_the_cache_keys_it_always_read(key):
    from sai_trace.calls import usage_of

    assert usage_of(node_with({"input": 2000, key: 12000, "output": 50})) == (14000, 50, 12000)
    assert usage_of(node_with(LANGFUSE, prompt=None)) == (14000, 50, 12000)        # as at 97b0d9d


@pytest.mark.parametrize("key",
                         ["cacheReadInputTokens", "prompt_cache_hit_tokens", "cache_hit_tokens", "CachedTokens"])
def test_usage_leaves_a_vendors_other_names_for_cache_reads_unread(key):
    """Keys are read as written, as at 97b0d9d: CachedTokens isn't cached_tokens."""
    from sai_trace.calls import usage_of

    assert usage_of(node_with({"input": 2000, key: 12000, "output": 50}))[2] == 0


def test_usage_counts_a_cache_read_once_where_an_export_names_it_twice():
    """An export may carry Langfuse's normalized input_cache_read beside the vendor's own prompt_cache_hit_tokens, for
    the same reads: they count once."""
    from sai_trace.calls import usage_of

    assert usage_of(node_with(LANGFUSE | {"prompt_cache_hit_tokens": 12000})) == (14000, 50, 12000)


def test_usage_doesnt_read_uncached_tokens_as_cached():
    from sai_trace.calls import usage_of

    for key in ("input_uncached_tokens", "not_cached_tokens", "prompt_cache_miss_tokens",
                "cache_creation_input_tokens"):
        assert usage_of(node_with({"input": 2000, key: 12000, "output": 50}))[2] == 0, key


# Each synthetic fixture's model calls as 97b0d9d's digest gives them: (prompt tokens, cached tokens, cache ratio) per
# call, and whether the low-cache flag is raised.
AT_97B0D9D = {
    "harness": ([(10000, 9900, 0.99), (10400, 9900, 0.9519)], False),
    "flagged": ([(10000, 9900, 0.99), (10400, 9900, 0.9519)], False),
    "busy": ([(120000, 0, 0.0), (12000, 11000, 0.9167), (12500, 12000, 0.96), (13000, 12500, 0.9615)], True),
    "clean": ([(400, 300, 0.75)], False),
    "agent": ([(20100, 19000, 0.9453), (20200, 19000, 0.9406)], False),
    "session": ([(20100, 19000, 0.9453), (20200, 19000, 0.9406)], False),
    "other": ([(20100, 19000, 0.9453), (20200, 19000, 0.9406)], False)
}


def test_the_digests_cache_numbers_are_as_they_were_on_every_fixture():
    from sai_trace.digest import digest_trace

    from tests.traces import (agent_session_trace, agent_trace, busy_rows, clean_rows, flagged_rows, harness_rows,
                              other_agent_trace)

    fixtures = {"harness": build_trace(harness_rows()), "flagged": build_trace(flagged_rows()),
                "busy": build_trace(busy_rows(), trace_id="trace-busy-0001", totalCost=0.04),
                "clean": build_trace(clean_rows(), trace_id="trace-clean-001", totalCost=0.002, service="cafe-agent"),
                "agent": agent_trace(), "session": agent_session_trace(), "other": other_agent_trace()}
    for label, raw in fixtures.items():
        t = digest_trace(normalize(raw, label, f"{label}.json"), get_tokenizer("chars"))
        calls = [(c["prompt_tokens"], c["cached_tokens"], c["cache_ratio"]) for c in t["llm_calls"]]
        assert (calls, any(flag["code"] == "low-cache" for flag in t["flags"])) == AT_97B0D9D[label], label
