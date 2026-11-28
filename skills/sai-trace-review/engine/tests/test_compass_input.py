"""`sai-trace compass-input <trace files…> --out <folder>`: the Langfuse exports the skill already reads, made into
input for NeMo Compass 0.2.2 (research preview): traces.jsonl (one completed, masked `traces get` body a line),
compass.yaml (the config Compass's own loader validated) and manifest.json (what was done), with the content masked,
because Compass sends trace content to its configured model and redacts nothing itself. Synthetic traces only
(compass_data.py)."""

import hashlib
import json
import re
import shutil
import subprocess
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from sai_trace.compass_input import (
    API_BASE_PLACEHOLDER,
    COMPASS_VERSION,
    MODEL_PLACEHOLDER,
    SCHEMA,
    build,
    read_hide_file,
)
from sai_trace.privacy import scan
from sai_trace.review import ReviewError
from tests.compass_data import (
    EMAIL,
    OTHER_EMAIL,
    PHONE,
    REPO,
    complete_trace,
    edge_trace,
    leaves,
    tiny,
    write_json,
    write_jsonl,
)
from tests.traces import CLI

KEY = bytes(range(32))
NOW = datetime(2026, 11, 27, 12, 0, 0, tzinfo=UTC)
TRACE_FIELDS = ("id", "timestamp", "tags", "public", "environment", "htmlPath", "scores", "observations")
OBSERVATION_FIELDS = ("id", "traceId", "type", "startTime", "environment", "input", "output", "modelParameters", "level",
                      "usage", "usageDetails", "costDetails")
FILL_TRACE = ("tags", "public", "environment", "htmlPath", "scores", "timestamp")
FILL_OBSERVATION = ("traceId", "environment", "modelParameters", "input", "output", "level", "usageDetails",
                    "costDetails", "usage")


def cli(*args, cwd=None, env=None, acknowledge=True) -> subprocess.CompletedProcess:
    """The command line, in a process of its own. `compass-input` builds only on --endpoint-cleared, which is added unless
    the test is about its absence (`acknowledge=False`)."""
    args = [*map(str, args)]
    if acknowledge and args[:1] == ["compass-input"] and "--endpoint-cleared" not in args:
        args.append("--endpoint-cleared")
    return subprocess.run([*CLI, *args], capture_output=True, text=True, timeout=300, check=False, cwd=cwd, env=env)


def lines(out: Path) -> list[dict]:
    return [json.loads(line) for line in (out / "traces.jsonl").read_text(encoding="utf-8").splitlines()]


def manifest(out: Path) -> dict:
    return json.loads((out / "manifest.json").read_text(encoding="utf-8"))


def config(out: Path) -> dict:
    return yaml.safe_load((out / "compass.yaml").read_text(encoding="utf-8"))


def bundle_text(out: Path) -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in sorted(out.iterdir()))


def raw_traces(path: Path) -> list[dict]:
    """The traces an export holds, read here independently of the engine: a trace, a list of them, or one a line."""
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    parsed = json.loads(text)
    return parsed if isinstance(parsed, list) else [parsed]


def expected_fills(raws) -> Counter:
    """What the export lacks of what Compass's loader needs, counted independently of the engine."""
    fills: Counter = Counter()
    for trace in raws:
        fills.update(f"trace.{key}" for key in FILL_TRACE if key not in trace)
        for obs in trace["observations"]:
            fills.update(f"obs.{key}" for key in FILL_OBSERVATION if key not in obs)
    return fills


@pytest.fixture
def exports(tmp_path) -> list[Path]:
    """Two exports: a (two traces of session A, one without a session) and b (one trace of session B)."""
    return [write_json(tmp_path / "in", "a.json", [edge_trace("edge-0001", "session-alpha"),
                                                    edge_trace("edge-0002", "session-alpha"),
                                                    edge_trace("edge-0003", None, user_id=None)]),
            write_json(tmp_path / "in", "b.json", edge_trace("edge-0004", "session-bravo", user_id=OTHER_EMAIL))]


# ---- the bundle -------------------------------------------------------------------------------------------------------

def test_a_bundle_is_three_files(exports, tmp_path):
    out = tmp_path / "bundle"
    result = build(exports, out, key=KEY, now=NOW)
    assert sorted(p.name for p in out.iterdir()) == ["compass.yaml", "manifest.json", "traces.jsonl"]
    assert result.path == out and result.manifest == manifest(out)
    assert all((out / name).stat().st_mode & 0o077 == 0 for name in ("traces.jsonl", "manifest.json", "compass.yaml"))


def test_every_trace_is_one_completed_body_with_the_fields_compass_reads(exports, tmp_path):
    out = tmp_path / "bundle"
    build(exports, out, key=KEY, now=NOW)
    bodies = lines(out)
    assert len(bodies) == 4 and len({b["id"] for b in bodies}) == 4
    for body in bodies:
        assert all(field in body for field in TRACE_FIELDS), body["id"]
        assert body["tags"] == [] and body["public"] is False and body["environment"] == "default"
        assert body["htmlPath"] == "" and body["scores"] == []
        for obs in body["observations"]:
            assert all(field in obs for field in OBSERVATION_FIELDS), obs["id"]
            assert obs["traceId"] == body["id"] and obs["environment"] == "default"
            assert all(isinstance(obs["usage"][k], int) for k in ("input", "output", "total"))
            assert all(isinstance(v, int) for v in obs["usageDetails"].values())
            assert all(isinstance(v, float) for v in obs["costDetails"].values())


def test_completion_fills_only_what_is_missing_and_says_so(exports, tmp_path):
    """The manifest counts each field filled, by `trace.<field>` and `obs.<field>`; a value the export recorded is never
    changed (a level of ERROR, the usage details, a cost of twelve fractional digits)."""
    raws = [t for path in exports for t in raw_traces(path)]
    out = tmp_path / "bundle"
    build(exports, out, key=KEY, now=NOW)
    assert manifest(out)["completed"] == dict(expected_fills(raws))
    first = lines(out)[0]
    tool = next(o for o in first["observations"] if o["id"] == "tool1-0001")
    gen = next(o for o in first["observations"] if o["id"] == "gen1-0001")
    assert tool["level"] == "ERROR" and tool["input"]["order_id"]
    assert gen["usageDetails"] == {"input": 120, "input_cache_read": 4000, "output": 30, "total": 4150}
    assert gen["costDetails"]["input"] == 0.000012345678 and gen["modelParameters"]["temperature"] == 0.2
    assert first["public"] is False and first["latency"] == 2.123456789


def test_an_export_that_is_already_complete_is_completed_with_nothing(tmp_path):
    path = write_json(tmp_path / "in", "full.json", complete_trace(edge_trace()))
    out = tmp_path / "bundle"
    build([path], out, key=KEY, now=NOW)
    assert manifest(out)["completed"] == {}


def test_usage_is_made_from_the_counts_the_export_records(tmp_path):
    """Compass reads `usageDetails`, never the legacy `usage`; the loader still needs it, so it is made from the legacy
    counts (promptTokens, completionTokens, totalTokens) or the usage details, and zeros where neither is recorded."""
    trace = tiny("trace-0001")
    gen = trace["observations"][1]
    root = trace["observations"][0]
    gen.update({"promptTokens": 1000, "completionTokens": 20, "totalTokens": 1020})
    root["usageDetails"] = {"input": 5, "output": 2}
    path = write_json(tmp_path / "in", "t.json", trace)
    out = tmp_path / "bundle"
    build([path], out, key=KEY, now=NOW)
    body = lines(out)[0]["observations"]
    assert body[1]["usage"] == {"input": 1000, "output": 20, "total": 1020}
    assert body[0]["usage"] == {"input": 5, "output": 2, "total": 7}
    assert body[0]["usageDetails"] == {"input": 5, "output": 2}


def test_times_without_a_zone_are_read_as_utc_as_the_engine_reads_them(tmp_path):
    """Compass refuses a time without a zone; the engine reads one as UTC, so the bundle says so: the instant is the same,
    and the manifest counts each one."""
    trace = tiny("trace-0001")
    trace["timestamp"] = "2026-01-05T09:00:00"
    trace["observations"][0]["startTime"] = "2026-01-05 09:00:00.250"
    trace["observations"][0]["endTime"] = "2026-01-05T16:00:02+07:00"           # a zone already: untouched
    trace["observations"][1]["startTime"] = "2026-01-05"
    path = write_json(tmp_path / "in", "t.json", trace)
    out = tmp_path / "bundle"
    build([path], out, key=KEY, now=NOW)
    body = lines(out)[0]
    assert body["timestamp"] == "2026-01-05T09:00:00Z"
    assert body["observations"][0]["startTime"] == "2026-01-05 09:00:00.250Z"
    assert body["observations"][0]["endTime"] == "2026-01-05T16:00:02+07:00"
    assert body["observations"][1]["startTime"] == "2026-01-05T00:00:00Z"
    assert manifest(out)["completed"]["time.zone_added"] == 3


def test_a_trace_without_a_timestamp_gets_its_earliest_start(tmp_path):
    trace = tiny("trace-0001")
    del trace["timestamp"]
    trace["observations"][1]["startTime"] = "2026-01-05T08:59:59.000Z"
    path = write_json(tmp_path / "in", "t.json", trace)
    out = tmp_path / "bundle"
    build([path], out, key=KEY, now=NOW)
    assert lines(out)[0]["timestamp"] == "2026-01-05T08:59:59.000Z"
    assert manifest(out)["completed"]["trace.timestamp"] == 1


def test_numbers_and_ids_survive_the_file(exports, tmp_path):
    out = tmp_path / "bundle"
    build(exports, out, key=KEY, now=NOW)
    body = lines(out)[0]
    assert body["latency"] == 2.123456789 and body["totalCost"] == 0.000123456789
    obs = {o["id"]: o for o in body["observations"]}
    assert obs["gen1-0001"]["timeToFirstToken"] == 0.123456789012
    assert obs["gen2-0001"]["parentObservationId"] == "root-0001" and obs["root-0001"]["parentObservationId"] is None
    assert obs["gen1-0001"]["startTime"] == "2026-01-05T09:00:00.100Z"


def test_a_line_stays_one_line_whatever_the_text_holds(tmp_path):
    """Compass splits the file with str.splitlines, which also breaks at U+2028, U+2029, U+0085, \\x0b, \\x0c and
    \\x1c-\\x1e: a raw one inside a JSON string would cut a trace in two. The file never holds one raw."""
    text = "a\u2028b\u2029c\u0085d\x0be\x0cf\x1cg\x1dh\x1ei\nj\rk end"
    traces = [edge_trace(f"edge-{n:04d}", f"session-{n}", user_text=text) for n in range(1, 4)]
    path = write_json(tmp_path / "in", "t.json", traces)
    out = tmp_path / "bundle"
    build([path], out, key=KEY, now=NOW)
    raw = (out / "traces.jsonl").read_bytes().decode("utf-8")
    assert len(raw.splitlines()) == 3 and raw.count("\n") == 3 and raw.endswith("\n")
    assert not any(ch in raw for ch in "\u2028\u2029\u0085\x0b\x0c\x1c\x1d\x1e\r")
    assert [b["id"] for b in lines(out)] == ["edge-0001", "edge-0002", "edge-0003"]
    assert lines(out)[0]["observations"][1]["input"]["messages"][1]["content"] == text


def test_a_lone_surrogate_is_written_escaped_so_the_file_stays_utf_8(tmp_path):
    """A JSON escape can name half of a surrogate pair, which UTF-8 can't write: that trace's line is written with its
    non-ASCII escaped, the value the same."""
    text = "before \ud800 after \u0110"
    traces = [edge_trace("edge-0001", "session-1", user_text=text), tiny("trace-0002", "session-2", "plain")]
    path = tmp_path / "t.json"
    path.write_text(json.dumps(traces))                                      # ASCII-escaped: a lone surrogate is fine here
    out = tmp_path / "bundle"
    build([path], out, key=KEY, now=NOW)
    (out / "traces.jsonl").read_bytes().decode("utf-8")                      # strict: raises on a lone surrogate
    assert lines(out)[0]["observations"][1]["input"]["messages"][1]["content"] == text


def test_conversations_are_counted_as_compass_merges_them(exports, tmp_path):
    """Traces that share a sessionId are one conversation; one without a session (or with an empty one) is a conversation
    of its own. max_traces in compass.yaml is that count, or Compass drops the oldest."""
    extra = write_json(tmp_path / "in", "c.json", [edge_trace("edge-0005", "", user_id=None),
                                                    edge_trace("edge-0006", None, user_id=None)])
    out = tmp_path / "bundle"
    build([*exports, extra], out, key=KEY, now=NOW)
    m = manifest(out)
    assert (m["traces"], m["conversations"]) == (6, 5)                       # alpha (2 traces), bravo, and three alone
    assert m["merged_sessions"] == 1 and m["sessions_across_files"] == 0
    assert config(out)["trace"]["max_traces"] == 5


def test_a_session_across_files_is_counted_and_warned_of(tmp_path):
    one = write_json(tmp_path / "in", "one.json", edge_trace("edge-0001", "session-alpha"))
    two = write_json(tmp_path / "in", "two.json", edge_trace("edge-0002", "session-alpha"))
    out = tmp_path / "bundle"
    result = build([one, two], out, key=KEY, now=NOW)
    assert (result.manifest["conversations"], result.manifest["sessions_across_files"]) == (1, 1)
    assert any("more than one file" in w for w in result.warnings)
    done = cli("compass-input", one, two, "--out", tmp_path / "again")
    assert done.returncode == 0 and "more than one file" in done.stderr


def test_the_manifest_says_what_was_done(exports, tmp_path):
    out = tmp_path / "bundle"
    build(exports, out, hide=["Jane Roe"], key=KEY, now=NOW)
    m = manifest(out)
    assert m["schema"] == SCHEMA == "sai-trace/compass-input/1"
    assert re.fullmatch(r"\d+\.\d+\.\d+.*", m["engine"]) and m["created"] == "2026-11-27T12:00:00Z"
    assert m["compass_version"] == COMPASS_VERSION == "0.2.2"
    assert m["sources"] == [{"file": i, "name_sha256": hashlib.sha256(p.name.encode()).hexdigest()[:16],
                             "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "traces": n}
                            for i, (p, n) in enumerate(zip(exports, (3, 1), strict=True), 1)]
    assert (m["traces"], m["conversations"], m["observations"]) == (4, 3, 16)
    assert set(m["masking"]) == {"email", "phone", "long_number", "secret", "name", "id", "media", "pii"}
    assert all(isinstance(n, int) for n in m["masking"].values()) and m["masking"]["email"] > 0
    assert m["ids_pseudonymized"] == {"session": 2, "user": 2, "id": 0}
    assert m["options"] == {"ethos": False, "hide_names": 1, "endpoint_cleared": False}
    assert [(row["file"], row["n"]) for row in m["index"]] == [(1, 1), (1, 2), (1, 3), (2, 1)]
    assert [row["id"] for row in m["index"]] == [b["id"] for b in lines(out)]
    assert m["cleared"] == {} and "ethos" not in m


def test_the_bundle_holds_no_personal_data_no_hidden_name_and_no_key(exports, tmp_path):
    out = tmp_path / "bundle"
    exports[0].write_text(exports[0].read_text().replace("You help customers.", "You help Jane Roe."))
    build(exports, out, hide=["Jane Roe"], key=KEY, now=NOW)
    text = bundle_text(out)
    for raw in (EMAIL, OTHER_EMAIL, PHONE, "0912345678", "0987654321", "session-alpha", "session-bravo", "Jane Roe",
                KEY.hex(), "hunter2hunter2", "tok_live_abcdefgh12345678"):
        assert raw not in text, raw
    assert not [s for s in leaves(lines(out)) if any(scan(s).values())]
    assert str(tmp_path) not in text and "in/a.json" not in text


def test_two_bundles_from_one_key_and_one_time_are_the_same_bytes(exports, tmp_path):
    build(exports, tmp_path / "one", key=KEY, now=NOW)
    build(exports, tmp_path / "two", key=KEY, now=NOW)
    for name in ("traces.jsonl", "compass.yaml", "manifest.json"):
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes(), name
    build(exports, tmp_path / "three", now=NOW)                              # no key given: a random one
    assert (tmp_path / "three" / "traces.jsonl").read_bytes() != (tmp_path / "one" / "traces.jsonl").read_bytes()
    assert [b["observations"][0]["id"] for b in lines(tmp_path / "three")] == \
        [b["observations"][0]["id"] for b in lines(tmp_path / "one")]


# ---- compass.yaml -----------------------------------------------------------------------------------------------------

def test_compass_yaml_is_the_validated_shape(exports, tmp_path):
    out = tmp_path / "bundle"
    build(exports, out, key=KEY, now=NOW)
    assert config(out) == {"output_path": "insights.yml", "max_tokens": 16384,
                           "model": MODEL_PLACEHOLDER, "api_base": API_BASE_PLACEHOLDER,
                           "trace": {"max_traces": 3, "langfuse_trace_export_file": {"api_version": "v3",
                                                                                      "path": "traces.jsonl"}},
                           "compass_signals": {"user_sentiment": False}}


def test_the_config_header_says_what_reaches_the_model(exports, tmp_path):
    out = tmp_path / "bundle"
    build(exports, out, key=KEY, now=NOW)
    text = (out / "compass.yaml").read_text(encoding="utf-8")
    header = text[:text.index("\noutput_path")]
    assert all(line.startswith("#") or not line.strip() for line in header.splitlines())
    flat = " ".join(header.replace("#", " ").split())
    for needle in ("api_base", "model", "policy", "traces.jsonl", "does no redaction", "0.2.2",
                   "compass --config compass.yaml", "OPENAI_API_KEY", ".env", "COMPASS_TELEMETRY_LANGSMITH_API_KEY",
                   "LangSmith", "embedding endpoint", "code_base", "unmasked", "holds no data", "fail closed",
                   "second reader", "shares no code", "media", "names you did not list", "--hide-file",
                   "not the control", "cleared for these traces unmasked", "refuses what it can see", "prose",
                   "command-line flags", "XML", "CSV", "SQL", "licence plates", "addresses", "dates of birth", "encoded"):
        assert needle in flat, needle
    assert "masking finds shapes, not meaning" in flat
    assert not re.search(r"found none|none of those left|nothing left", flat)           # the gate cannot say that
    assert not re.search(r"anonymi[sz]ed|de-identif|safe to send|removes? (all|every)|contains no personal data", flat)
    assert flat.index("api_base") < flat.index("masked") and flat.index("policy") < flat.index("masked")  # endpoint first


def manifest_without_ethos(exports, tmp_path) -> int:
    """The email count the traces alone give: the ETHOS file's own are counted apart."""
    out = tmp_path / "plain"
    build(exports, out, key=KEY, now=NOW)
    return manifest(out)["masking"]["email"]


def test_ethos_is_copied_in_masked_as_ETHOS_md(exports, tmp_path):
    ethos = tmp_path / "my-ethos.md"
    ethos.write_text(f"# Purpose\nHelp customers with orders.\nEscalate to {OTHER_EMAIL} when stuck.\n", encoding="utf-8")
    original = ethos.read_bytes()
    out = tmp_path / "bundle"
    build(exports, out, ethos=ethos, key=KEY, now=NOW)
    assert (out / "ETHOS.md").read_text(encoding="utf-8") == (
        "# Purpose\nHelp customers with orders.\nEscalate to <email> when stuck.\n")
    assert config(out)["ethos_path"] == "ETHOS.md" and ethos.read_bytes() == original
    m = manifest(out)
    assert m["ethos"] == {"sha256": hashlib.sha256((out / "ETHOS.md").read_bytes()).hexdigest(),
                          "masked": {"email": 1, "phone": 0, "long_number": 0, "secret": 0, "name": 0, "id": 0,
                                     "media": 0, "pii": 0}}
    assert hashlib.sha256(original).hexdigest() not in bundle_text(out)       # the hash of what was masked away is not kept
    assert m["options"]["ethos"] is True and m["masking"]["email"] == manifest_without_ethos(exports, tmp_path)


@pytest.mark.parametrize("content", [b"", b"  \n\t \n", b"\xff\xfe not utf-8 \x80"])
def test_an_ethos_compass_would_refuse_is_refused_here(exports, tmp_path, content):
    ethos = tmp_path / "ethos.md"
    ethos.write_bytes(content)
    with pytest.raises(ReviewError, match="ETHOS"):
        build(exports, tmp_path / "bundle", ethos=ethos, key=KEY, now=NOW)
    assert not (tmp_path / "bundle").exists()


def test_a_missing_ethos_is_refused(exports, tmp_path):
    with pytest.raises(ReviewError, match="no such file"):
        build(exports, tmp_path / "bundle", ethos=tmp_path / "nope.md", key=KEY, now=NOW)


# ---- names to hide ----------------------------------------------------------------------------------------------------

def test_hidden_names_are_masked_everywhere_text_is_and_counted(tmp_path):
    trace = edge_trace(user_text="Hi, this is Jane Roe, call me back")
    path = write_json(tmp_path / "in", "t.json", trace)
    out = tmp_path / "bundle"
    build([path], out, hide=["Jane Roe"], key=KEY, now=NOW)
    assert "Jane" not in bundle_text(out) and manifest(out)["masking"]["name"] >= 4


def test_a_hide_file_lists_one_name_a_line(tmp_path):
    names = tmp_path / "names.txt"
    names.write_text("# people the traces name\nJane Roe\n\n  Nguyễn Văn An  \n", encoding="utf-8")
    assert read_hide_file(names) == ["Jane Roe", "Nguyễn Văn An"]
    with pytest.raises(ReviewError, match="no such file"):
        read_hide_file(tmp_path / "nope.txt")
    names.write_bytes(b"\xff\xfe")
    with pytest.raises(ReviewError, match="UTF-8"):
        read_hide_file(names)


def test_a_name_too_short_to_hide_is_refused(exports, tmp_path):
    with pytest.raises(ReviewError, match="at least 2 characters"):
        build(exports, tmp_path / "bundle", hide=["A"], key=KEY, now=NOW)


# ---- refusals ---------------------------------------------------------------------------------------------------------

def test_out_must_be_a_new_or_an_empty_folder(exports, tmp_path):
    taken = tmp_path / "taken"
    taken.mkdir()
    (taken / "notes.txt").write_text("mine")
    with pytest.raises(ReviewError, match="isn't empty"):
        build(exports, taken, key=KEY, now=NOW)
    assert [p.name for p in taken.iterdir()] == ["notes.txt"]
    file = tmp_path / "a-file"
    file.write_text("x")
    with pytest.raises(ReviewError, match="is a file"):
        build(exports, file, key=KEY, now=NOW)
    empty = tmp_path / "empty"
    empty.mkdir()
    build(exports, empty, key=KEY, now=NOW)
    assert (empty / "traces.jsonl").is_file()
    with pytest.raises(ReviewError, match="isn't empty"):                    # a bundle is never written over another
        build(exports, empty, key=KEY, now=NOW)


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_out_inside_a_git_work_tree_is_refused_unless_git_ignores_it(exports, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    with pytest.raises(ReviewError, match="git"):
        build(exports, repo / "bundle", key=KEY, now=NOW)
    assert not (repo / "bundle").exists()
    (repo / ".gitignore").write_text("compass-bundles/\n")
    build(exports, repo / "compass-bundles" / "one", key=KEY, now=NOW)
    assert (repo / "compass-bundles" / "one" / "traces.jsonl").is_file()


def test_a_trace_id_given_twice_is_refused_by_label_never_by_value(tmp_path):
    one = write_json(tmp_path / "in", "one.json", [tiny("trace-0001"), tiny("trace-0002")])
    two = write_json(tmp_path / "in", "two.json", tiny("trace-0002"))
    with pytest.raises(ReviewError) as caught:
        build([one, two], tmp_path / "bundle", key=KEY, now=NOW)
    message = str(caught.value)
    assert "one#2" in message and "two" in message and "trace-0002" not in message
    assert not (tmp_path / "bundle").exists()
    inside = write_json(tmp_path / "in", "inside.json", [tiny("trace-0003"), tiny("trace-0003")])
    with pytest.raises(ReviewError, match=r"inside#1.*inside#2"):
        build([inside], tmp_path / "bundle2", key=KEY, now=NOW)


def test_a_file_named_for_a_person_is_refused_as_digest_refuses_it(tmp_path):
    named = write_json(tmp_path / "in", "jane.roe@example.com.json", tiny("trace-0001"))
    with pytest.raises(ReviewError, match="personal data"):
        build([named], tmp_path / "bundle", key=KEY, now=NOW)


def test_traces_are_picked_by_label_as_digest_picks_them_with_no_limit_of_ten(tmp_path):
    many = write_json(tmp_path / "in", "t.json", [tiny(f"trace-{n:04d}", f"session-{n}") for n in range(1, 25)])
    solo = write_json(tmp_path / "in", "solo.json", tiny("trace-0100"))
    out = tmp_path / "all"
    build([many, solo], out, key=KEY, now=NOW)
    assert manifest(out)["traces"] == 25                                     # a review stops at ten: a bundle doesn't
    out = tmp_path / "picked"
    build([many, solo], out, picked=["t#2", "solo", "t#24"], key=KEY, now=NOW)
    assert [b["id"] for b in lines(out)] == ["trace-0002", "trace-0024", "trace-0100"]
    assert [(row["file"], row["n"]) for row in manifest(out)["index"]] == [(1, 2), (1, 24), (2, 1)]
    assert manifest(out)["sources"][0]["traces"] == 24                       # the file as given, not the pick
    for n, (bad, match) in enumerate(((["t#99"], "no trace"), (["t#2", "t#2"], "twice"), ([], "at least one"))):
        with pytest.raises(ReviewError, match=match):
            build([many, solo], tmp_path / f"bad{n}", picked=bad, key=KEY, now=NOW)


def test_what_compass_would_refuse_is_refused_here_by_label(tmp_path):
    cases = {}
    no_id = tiny("trace-0001")
    del no_id["id"]
    cases["trace id"] = no_id
    no_start = tiny("trace-0002")
    del no_start["observations"][1]["startTime"]
    cases["startTime"] = no_start
    foreign = tiny("trace-0003")
    foreign["observations"][1]["traceId"] = "another-trace"
    cases["traceId"] = foreign
    dup = tiny("trace-0004")
    dup["observations"][1]["id"] = dup["observations"][0]["id"]
    cases["observation id"] = dup
    for n, (what, trace) in enumerate(cases.items()):
        path = write_json(tmp_path / "in", f"bad{n}.json", trace)
        with pytest.raises(ReviewError, match=f"bad{n}") as caught:
            build([path], tmp_path / f"bundle{n}", key=KEY, now=NOW)
        assert what in str(caught.value), what
        assert not (tmp_path / f"bundle{n}").exists()


def test_a_file_that_is_not_a_trace_export_is_refused_as_digest_refuses_it(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(ValueError, match="not readable JSON"):
        build([bad], tmp_path / "bundle", key=KEY, now=NOW)
    with pytest.raises(ReviewError, match="no such file"):
        build([tmp_path / "missing.json"], tmp_path / "bundle", key=KEY, now=NOW)


def test_a_masker_that_leaves_personal_data_stops_the_bundle_before_anything_is_written(exports, tmp_path, monkeypatch):
    """The gate after masking: whatever the cause (a shape of trace the masker does not know), a trace in which the engine's
    own detectors still find personal data is refused, every such trace listed by label with the kinds and counts and never
    the values, and nothing is written."""
    from sai_trace.compass_mask import Masker

    monkeypatch.setattr(Masker, "trace", lambda self, raw: raw)
    with pytest.raises(ReviewError) as caught:
        build(exports, tmp_path / "bundle", key=KEY, now=NOW)
    message = str(caught.value)
    assert message.startswith("masking left what the gate refuses in 4 traces: a#1 (") and "email" in message
    assert all(label in message for label in ("a#1", "a#2", "a#3", "b")) and "a fault of the masker" in message
    assert EMAIL not in message and PHONE not in message and not (tmp_path / "bundle").exists()


def test_a_failed_build_leaves_nothing_behind(exports, tmp_path, monkeypatch):
    """A file that can't be written is no half bundle: what the build made is removed, the folder it was given stays."""
    import os

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    out = tmp_path / "bundle"
    with pytest.raises(OSError, match="disk full"):
        build(exports, out, key=KEY, now=NOW)
    assert not out.exists()
    out.mkdir()
    with pytest.raises(OSError, match="disk full"):
        build(exports, out, key=KEY, now=NOW)
    assert list(out.iterdir()) == []                                         # the empty folder it was given, still empty


# ---- a jsonl export ---------------------------------------------------------------------------------------------------

def test_a_jsonl_export_is_read_a_line_a_trace(tmp_path):
    path = write_jsonl(tmp_path / "in", "page.jsonl", [tiny("trace-0001", "s1"), {"data": [tiny("trace-0002", "s1"),
                                                                                           tiny("trace-0003", "s2")]}])
    out = tmp_path / "bundle"
    build([path], out, key=KEY, now=NOW)
    assert [b["id"] for b in lines(out)] == ["trace-0001", "trace-0002", "trace-0003"]
    assert [(row["file"], row["n"]) for row in manifest(out)["index"]] == [(1, 1), (1, 2), (1, 3)]
    assert manifest(out)["conversations"] == 2
    (tmp_path / "in" / "bad.jsonl").write_text('{"id": "x"}\n')
    with pytest.raises(ValueError, match=r"bad\.jsonl, line 1"):
        build([tmp_path / "in" / "bad.jsonl"], tmp_path / "bundle2", key=KEY, now=NOW)


def test_a_jsonl_export_with_windows_line_ends_and_a_byte_order_mark_is_read(tmp_path):
    path = tmp_path / "in" / "page.jsonl"
    path.parent.mkdir()
    rows = [json.dumps(tiny("trace-0001", "s1")), "", json.dumps(tiny("trace-0002", "s2"))]
    path.write_bytes(b"\xef\xbb\xbf" + "\r\n".join(rows).encode("utf-8") + b"\r\n")
    out = tmp_path / "bundle"
    build([path], out, key=KEY, now=NOW)
    assert [b["id"] for b in lines(out)] == ["trace-0001", "trace-0002"]


def test_a_trace_without_observations_is_refused_as_digest_refuses_it(tmp_path):
    path = write_json(tmp_path / "in", "empty.json", {"id": "t", "observations": []})
    with pytest.raises(ValueError, match="a trace without observations"):
        build([path], tmp_path / "bundle", key=KEY, now=NOW)
    assert not (tmp_path / "bundle").exists()


# ---- the repository's examples ----------------------------------------------------------------------------------------

EXAMPLES = sorted([*(REPO / "examples" / "traces").glob("*.json"),
                   *(REPO / "examples" / "legal-agent" / "traces").rglob("*.json*")])


@pytest.mark.skipif(not EXAMPLES, reason="the repository's examples are not beside the skill")
def test_the_examples_become_a_bundle_with_every_conversation_Compass_will_read(tmp_path):
    raws = [t for path in EXAMPLES for t in raw_traces(path)]
    sessions = {t["sessionId"] for t in raws if t.get("sessionId")}
    alone = sum(1 for t in raws if not t.get("sessionId"))
    out = tmp_path / "bundle"
    result = build(EXAMPLES, out, key=KEY, now=NOW)
    m = result.manifest
    assert (m["traces"], m["conversations"]) == (len(raws), len(sessions) + alone) == (20, 11)
    assert m["completed"] == dict(expected_fills(raws))
    text = bundle_text(out)
    bodies = lines(out)
    raw_ids = {t.get(key) for t in raws for key in ("sessionId", "userId")} - {None, ""}
    assert not [v for body in bodies for v in (body.get("sessionId"), body.get("userId")) if v in raw_ids]
    assert "user-planted-0001" not in text and "user-synthetic" not in text
    bodies = lines(out)
    assert [b["latency"] for b in bodies] == [t["latency"] for t in raws]
    assert all(len(b["observations"]) == len(t["observations"]) for b, t in zip(bodies, raws, strict=True))


# ---- the command line -------------------------------------------------------------------------------------------------

def test_the_command_prints_what_it_made_and_what_to_do_next(exports, tmp_path):
    out = tmp_path / "bundle"
    done = cli("compass-input", *exports, "--out", out)
    assert done.returncode == 0, done.stderr
    head, masked, completed, *rest = done.stdout.splitlines()
    assert head == f"compass-input: 4 traces in 3 conversations → {out}"
    assert masked.startswith("masked: email ×") and "phone ×" in masked
    assert "ids pseudonymized: 2 sessions, 2 users" in masked
    assert completed.startswith("completed: ") and "obs.usage ×" in completed
    assert any("model" in line and "api_base" in line and "COMPASS_API_KEY" in line and "fail closed" in line
               for line in rest)
    assert EMAIL not in done.stdout + done.stderr


def test_the_command_takes_names_to_hide_and_a_file_of_them(exports, tmp_path):
    names = tmp_path / "names.txt"
    names.write_text("John Doe\n", encoding="utf-8")
    exports[0].write_text(exports[0].read_text().replace("You help customers.", "Ask Jane Roe or John Doe."))
    out = tmp_path / "bundle"
    done = cli("compass-input", *exports, "--out", out, "--hide", "Jane Roe", "--hide-file", names)
    assert done.returncode == 0, done.stderr
    assert "Jane" not in bundle_text(out) and "Doe" not in bundle_text(out)
    assert manifest(out)["options"]["hide_names"] == 2
    assert "Jane Roe" not in done.stdout + done.stderr


def test_the_command_takes_ethos_and_traces(exports, tmp_path):
    ethos = tmp_path / "e.md"
    ethos.write_text("Be useful.\n", encoding="utf-8")
    out = tmp_path / "bundle"
    done = cli("compass-input", *exports, "--out", out, "--ethos", ethos, "--trace", "a#1", "--trace", "b")
    assert done.returncode == 0, done.stderr
    assert manifest(out)["traces"] == 2 and (out / "ETHOS.md").read_text() == "Be useful.\n"
    assert "code_base" not in config(out)


def test_the_command_refuses_with_exit_2_and_a_message_that_says_what_to_do(exports, tmp_path):
    taken = tmp_path / "taken"
    taken.mkdir()
    (taken / "x").write_text("x")
    done = cli("compass-input", *exports, "--out", taken)
    assert done.returncode == 2 and done.stderr.startswith("error: ") and "isn't empty" in done.stderr
    assert done.stdout == ""
    done = cli("compass-input", "--out", tmp_path / "none")
    assert done.returncode == 2 and "trace files" in done.stderr
    done = cli("compass-input", tmp_path / "missing.json", "--out", tmp_path / "none")
    assert done.returncode == 2 and "no such file" in done.stderr
    assert not (tmp_path / "none").exists()


def test_the_command_is_in_the_parsers_help():
    done = cli("compass-input", "--help")
    assert done.returncode == 0
    for flag in ("--out", "--trace", "--ethos", "--hide", "--hide-file", "--check"):
        assert flag in done.stdout, flag
    assert "--code-base" not in done.stdout
    assert "compass-input" in cli("--help").stdout


# ---- scale ------------------------------------------------------------------------------------------------------------

def test_a_few_hundred_traces_are_masked_in_seconds(tmp_path):
    """Tool schemas and prompts repeat in every call: 300 traces of four calls, each carrying the same tool list."""
    traces = [edge_trace(f"edge-{n:04d}", f"session-{n % 50:04d}", user_text=f"Order {n:09d}, mail {EMAIL}")
              for n in range(1, 301)]
    path = write_json(tmp_path / "in", "many.json", traces)
    started = time.perf_counter()
    build([path], tmp_path / "bundle", key=KEY, now=NOW)
    assert time.perf_counter() - started < 20
    assert manifest(tmp_path / "bundle")["conversations"] == 50
