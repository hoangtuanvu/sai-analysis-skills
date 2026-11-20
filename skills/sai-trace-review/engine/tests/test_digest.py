"""Flags, the digest files, and the digest and show commands."""

import json

from sai_trace.digest import build, digest_trace, render_md, write
from sai_trace.flags import FLAG_CODES
from sai_trace.load import normalize
from sai_trace.tokens import get_tokenizer

from tests.traces import agent_trace, build_trace, cli


def codes(raw: dict) -> set[str]:
    return {f["code"] for f in digest_trace(normalize(raw, "t", "t.json"), get_tokenizer("chars"))["flags"]}


def test_every_flag_code_detected(flagged_trace, busy_trace):
    flagged, busy, agent = codes(flagged_trace), codes(busy_trace), codes(agent_trace())
    assert {"many-llm-calls", "prompt-heavy", "low-cache"} <= busy
    assert not {"many-llm-calls", "prompt-heavy", "low-cache"} & flagged
    assert flagged | busy | agent == set(FLAG_CODES)


def test_clean_trace_raises_no_content_flags(clean_trace):
    assert codes(clean_trace) <= {"unknown-service-name"}


def test_flag_evidence_names_observations(flagged_trace, busy_trace):
    for raw in (flagged_trace, busy_trace):
        trace = normalize(raw, "t", "t.json")
        for flag in digest_trace(trace, get_tokenizer("chars"))["flags"]:
            assert flag["evidence"], flag["code"]
            for item in flag["evidence"]:
                assert item["observation"] in trace.by_id, (flag["code"], item)
            assert flag["severity"] in ("high", "medium", "low") and flag["summary"]


def test_digest_md_is_masked(tmp_path, flagged_trace):
    source = tmp_path / "flagged.json"
    source.write_text(json.dumps(flagged_trace))
    digest = build([source], tokenizer="chars")
    write(digest, tmp_path / "out")
    for name in ("digest.md", "digest.json"):
        text = (tmp_path / "out" / name).read_text()
        assert "person@example.com" not in text and "0912345678" not in text, name
        assert str(tmp_path) not in text, name          # file names only, never local paths
    assert digest["traces"][0]["label"] == "flagged"
    assert digest["aggregate"]["traces"] == 1


def test_cli_digest_and_show(tmp_path, flagged_trace):
    source = tmp_path / "flagged.json"
    source.write_text(json.dumps(flagged_trace))
    out = tmp_path / "review"
    done = cli("digest", source, "--out", out, "--tokenizer", "chars")
    assert done.returncode == 0, done.stderr
    assert (out / "digest.md").is_file() and (out / "digest.json").is_file()
    shown = cli("show", out, "tool-sear", "--field", "output", "--max", "50")
    assert shown.returncode == 0, shown.stderr
    body, _, marker = shown.stdout.rstrip("\n").partition("… [")
    assert len(body) <= 50 and marker.endswith("more characters]")
    missing = cli("show", out, "zzzzzzzz")
    assert missing.returncode == 2 and "zzzzzzzz" in missing.stderr
    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    refused = cli("digest", broken, "--out", tmp_path / "broken-review")
    assert refused.returncode == 2 and "broken.json" in refused.stderr


def test_collapsed_tree():
    rows = [("root-span-0001", None, "SPAN", "root", 0.0, 1.0, {})] + [
        (f"mw-run-{i:07d}", "root-span-0001", "CHAIN", f"{name}Middleware.after_model", 0.1 + 0.01 * i,
         0.105 + 0.01 * i, {"metadata": {"langgraph_node": f"{name}Middleware.after_model"}})
        for i, name in enumerate(["Last", "HumanInTheLoop", "ClientTool", "Tooling", "TodoList"])]
    md = render_md({"schema": 1, "generated": "now", "tokenizer": "chars", "aggregate": {"traces": 1},
                    "traces": [digest_trace(normalize(build_trace(rows), "t", "t.json"), get_tokenizer("chars"))]})
    tree = md.split("### Span tree", 1)[1].split("###", 1)[0]
    lines = [line for line in tree.splitlines() if "after_model" in line]
    assert len(lines) == 1 and "×5" in lines[0]


def test_flag_summaries_count_in_english(flagged_trace):
    flags = {f["code"]: f for f in digest_trace(normalize(flagged_trace, "t", "t.json"), get_tokenizer("chars"))["flags"]}
    assert flags["escaped-tool-results"]["summary"].startswith("1 tool result reached")
    assert flags["tool-errors"]["summary"].startswith("1 tool call returned")
    assert flags["nested-generations"]["summary"].startswith("2 model calls recorded")


def test_composition_marks_an_unexplained_prompt(busy_trace, harness_trace):
    busy = digest_trace(normalize(busy_trace, "t", "t.json"), get_tokenizer("chars"))["llm_calls"]
    assert busy[0]["composition"]["reliable"] is False          # one short message can't explain 120,000 tokens
    harness = digest_trace(normalize(harness_trace, "t", "t.json"), get_tokenizer("chars"))["llm_calls"]
    assert all("reliable" in c["composition"] for c in harness)


COMPOSITION = ("system", "tool_schemas", "conversation", "tool_results", "escape_overhead")


def composition_rows(md: str) -> list[str]:
    """The lines of digest.md's table of what each call's context is made of, its head first."""
    return md.split("Context of each call", 1)[1].split("\n\n")[1].splitlines()


def test_digest_md_marks_an_estimated_composition(tmp_path, flagged_trace):
    """digest.md prints each call's context composition with the factor its parts were scaled by, to add up to the
    measured prompt tokens. Where the call's recorded input doesn't explain that prompt (composition.reliable false),
    the row is marked an estimate, its parts ~, and a note says what that means: they were cited as measured. The
    total of a scaled row is the measured prompt, and isn't marked."""
    source = tmp_path / "flagged.json"
    source.write_text(json.dumps(flagged_trace))
    digest = build([source], tokenizer="chars")
    first, second = (call["composition"] for call in digest["traces"][0]["llm_calls"])
    assert not first["reliable"] and first["scale"] > 2 and second["reliable"]
    md = render_md(digest)
    head, _, one, two = composition_rows(md)
    assert head == "| # | system | tool schemas | conversation | tool results | escape overhead | total | scaled |"
    assert one == ("| 1 | " + " | ".join(f"~{first[k]:,}" if first[k] else "0" for k in COMPOSITION)
                   + f" | {sum(first[k] for k in COMPOSITION):,} | ×{first['scale']:.2f}, an estimate |")
    assert two == ("| 2 | " + " | ".join(f"{second[k]:,}" for k in COMPOSITION)
                   + f" | {sum(second[k] for k in COMPOSITION):,} | ×{second['scale']:.2f} |")
    note = md.split(two, 1)[1].split("\n\n")[1]
    assert note.startswith("~ an estimate: ") and "×0.50–×2.00" in note and "not measures" in note, note


def test_digest_md_marks_an_unscaled_composition_as_an_estimate():
    """A call that records no prompt tokens has nothing to scale its parts to: they and their total are estimates."""
    rows = [("root-span-0001", None, "SPAN", "turn", 0.0, 1.0, {}),
            ("gen-bare-0001", "root-span-0001", "GENERATION", "ChatModel", 0.1, 0.9,
             {"input": {"messages": [{"role": "system", "content": "You help."}, {"role": "user", "content": "hi"}]}})]
    trace = digest_trace(normalize(build_trace(rows), "t", "t.json"), get_tokenizer("chars"))
    [parts] = [call["composition"] for call in trace["llm_calls"]]
    assert parts["scale"] is None and not parts["reliable"]
    md = render_md({"schema": 1, "generated": "now", "tokenizer": "chars", "aggregate": {"traces": 1},
                    "traces": [trace]})
    row = composition_rows(md)[2]
    assert row == ("| 1 | " + " | ".join(f"~{parts[k]:,}" if parts[k] else "0" for k in COMPOSITION)
                   + f" | ~{sum(parts[k] for k in COMPOSITION):,} | not scaled, an estimate |")


def test_escape_overhead_from_an_estimate_says_so(harness_trace, flagged_trace):
    """escaped-tool-results is raised on the escapes counted in what a call recorded, a measure, and keeps its
    severity; how many prompt tokens they cost is the call's composition. Where that is an estimate (the harness
    trace's second call is scaled ×10), the summary and the evidence say so, with the scale; where it isn't, they
    read as they did."""
    def escaped(raw: dict) -> tuple[dict, dict]:
        trace = digest_trace(normalize(raw, "t", "t.json"), get_tokenizer("chars"))
        [flag] = [f for f in trace["flags"] if f["code"] == "escaped-tool-results"]
        [call] = [c for c in trace["llm_calls"] if c["escapes"]]
        return flag, call

    flag, call = escaped(harness_trace)
    parts = call["composition"]
    assert not parts["reliable"] and flag["severity"] == "high"
    measured = (f"1 tool result reached the model as JSON strings full of \\uXXXX escapes: about "
                f"{parts['escape_overhead']:,} of {call['prompt_tokens']:,} prompt tokens are escape overhead")
    assert flag["summary"] == (f"{measured}, an estimate: the call's recorded input doesn't explain its measured "
                               f"prompt, so its parts are scaled ×{parts['scale']:.2f}")
    [evidence] = flag["evidence"]
    assert evidence["detail"] == (f"1 results, {call['escapes']:,} escapes, ~{parts['escape_overhead']:,} tokens "
                                  f"(an estimate, scaled ×{parts['scale']:.2f})")
    flag, call = escaped(flagged_trace)
    assert call["composition"]["reliable"] and flag["severity"] == "high"
    assert flag["summary"].endswith(f"about {call['composition']['escape_overhead']:,} of {call['prompt_tokens']:,} "
                                    "prompt tokens are escape overhead")
    assert flag["evidence"][0]["detail"].endswith("tokens")


def test_one_of_a_kind_reads_right(flagged_trace, tmp_path):
    flags = {f["code"]: f for f in digest_trace(normalize(flagged_trace, "t", "t.json"), get_tokenizer("chars"))["flags"]}
    assert "(largest cut: 1,234 characters)" in flags["truncated-tool-output"]["summary"]
    assert "1 e-mail address," in flags["pii-in-trace"]["summary"]
    assert "1 link that looks" in flags["public-links"]["summary"]
    source = tmp_path / "flagged.json"
    source.write_text(json.dumps(flagged_trace))
    md = render_md(build([source], tokenizer="chars"))
    assert "deepagents 0.0.1" in md and "{'deepagents'" not in md


def test_link_summary_names_no_host(flagged_trace):
    flags = {f["code"]: f for f in digest_trace(normalize(flagged_trace, "t", "t.json"), get_tokenizer("chars"))["flags"]}
    assert "files.example.com" not in flags["public-links"]["summary"]
    assert flags["public-links"]["metrics"]["hosts"] == ["files.example.com"]


def test_a_result_seen_twice_counts_once():
    result = "y" * 25000
    history = {"messages": [{"role": "user", "content": "go"},
                            {"role": "assistant", "content": "", "tool_calls": [
                                {"id": "c1", "type": "function", "function": {"name": "search", "arguments": "{}"}},
                                {"id": "c2", "type": "function", "function": {"name": "edit", "arguments": "{}"}}]},
                            {"role": "tool", "tool_call_id": "c1", "content": result},
                            {"role": "tool", "tool_call_id": "c2", "content": "Error: status_code: 400"}]}
    rows = [("root-span-0001", None, "SPAN", "turn", 0.0, 3.0, {}),
            ("tool-search-01", "root-span-0001", "TOOL", "search", 0.1, 0.5,
             {"output": {"content": result, "tool_call_id": "c1", "status": "success"}}),
            ("tool-edit-0001", "root-span-0001", "TOOL", "edit", 0.5, 0.6,
             {"output": {"content": "Error: status_code: 400", "tool_call_id": "c2", "status": "error"}}),
            ("gen-after-0001", "root-span-0001", "GENERATION", "ChatModel", 1.0, 2.0, {"input": history})]
    flags = {f["code"]: f for f in digest_trace(normalize(build_trace(rows), "t", "t.json"),
                                                get_tokenizer("chars"))["flags"]}
    assert flags["large-tool-result"]["summary"].startswith("1 tool result")
    assert flags["tool-errors"]["summary"].startswith("1 tool call")


def test_logged_credentials_raise_the_privacy_flag():
    rows = [("root-span-0001", None, "SPAN", "turn", 0.0, 1.0,
             {"input": {"headers": "Authorization: Bearer abcdefghijklmnopqrstuvwxyz123456"}})]
    flags = {f["code"]: f for f in digest_trace(normalize(build_trace(rows), "t", "t.json"),
                                                get_tokenizer("chars"))["flags"]}
    assert "credential" in flags["pii-in-trace"]["summary"]


def test_identity_fields_are_masked(tmp_path):
    raw = build_trace([("root-span-0001", None, "SPAN", "turn", 0.0, 1.0, {})],
                      userId="person@example.com", sessionId="+84 912 345 678")
    trace = digest_trace(normalize(raw, "t", "t.json"), get_tokenizer("chars"))
    assert trace["user_id"] == "<email>" and trace["session_id"] == "<phone>"
