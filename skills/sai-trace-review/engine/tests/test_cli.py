"""The command line on plain trace files: `digest` makes a review folder (review.json, digest.json, digest.md) from the
trace files it is given, and `show`, `check`, `report` and `practices --review` read that folder. Exit codes: 0 ok, 1
check errors, 2 usage, format or path errors, with the message on stderr. Synthetic traces only."""

import copy
import hashlib
import json
import subprocess
from pathlib import Path

import pytest
import yaml

from tests.test_check_revisions import analysis as with_revisions
from tests.test_check_revisions import passage
from tests.traces import CLI, VALID, build_trace, write_analysis

SUMMARY_FILES = ("summary.md", "summary.json", "suggestions.json")


def cli(*args, cwd=None) -> subprocess.CompletedProcess:
    return subprocess.run([*CLI, *map(str, args)], capture_output=True, text=True, timeout=120, check=False, cwd=cwd)


def tiny(trace_id: str, content: str = "hello there") -> dict:
    """A trace of one model call whose user message is `content`: its observations' ids end as the trace's does."""
    end = trace_id[-4:]
    rows = [(f"root-span-{end}", None, "SPAN", "root", 0.0, 2.0, {}),
            (f"gen-call-{end}", f"root-span-{end}", "GENERATION", "call", 0.1, 1.0,
             {"model": "vendor/model-x", "input": {"messages": [{"role": "user", "content": content}]},
              "output": {"role": "assistant", "content": "hi"}})]
    return build_trace(rows, trace_id=trace_id)


def many(count: int, first: int = 1) -> dict:
    """An export of `count` traces, in the API's {"data": [...]} form: trace i says "turn i"."""
    return {"data": [tiny(f"trace-synthetic-{i:04d}", f"turn {i}") for i in range(first, first + count)]}


def files(folder: Path, **raws) -> list[Path]:
    """Each export written to <folder>/<stem>.json, in the order given."""
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for stem, raw in raws.items():
        path = folder / f"{stem}.json"
        path.write_text(json.dumps(raw))
        written.append(path)
    return written


def review_json(out: Path) -> dict:
    return json.loads((out / "review.json").read_text())


def digest_of(out: Path) -> dict:
    return json.loads((out / "digest.json").read_text())


def labels(out: Path) -> list[str]:
    return [trace["label"] for trace in digest_of(out)["traces"]]


def analysis(**changes) -> dict:
    """VALID with a documentation link for its NVIDIA pointer: the command line resolves no other kind."""
    data = copy.deepcopy(VALID)
    data["recommendations"][0]["nvidia"] = [{"url": "https://docs.nvidia.com/nim/x", "title": "NIM docs", "why": "fits"}]
    data.update(changes)
    return data


@pytest.fixture
def review(tmp_path, flagged_trace) -> Path:
    """A review folder `digest` made from one trace file, flagged.json."""
    out = tmp_path / "review"
    done = cli("digest", *files(tmp_path / "exports", flagged=flagged_trace), "--out", out, "--tokenizer", "chars")
    assert done.returncode == 0, done.stderr
    return out


# ---- digest: a review folder from trace files ------------------------------------------------------------------------

def test_digest_makes_a_review_folder(tmp_path):
    traces = files(tmp_path / "exports", a=tiny("trace-synthetic-0001"), b=many(2, first=2))
    out = tmp_path / "reviews" / "week-45"                          # made, with its parents
    done = cli("digest", *traces, "--out", out, "--tokenizer", "chars")
    assert done.returncode == 0, done.stderr
    assert review_json(out) == {"label": "week-45", "audience": "customer",
                                "files": [str(path) for path in traces],
                                "sha256": [hashlib.sha256(path.read_bytes()).hexdigest() for path in traces],
                                "select": None}
    sha_a, sha_b = review_json(out)["sha256"]                       # each trace's file, hashed as it was digested
    assert [trace["sha256"] for trace in digest_of(out)["traces"]] == [sha_a, sha_b, sha_b]
    assert (out / "digest.md").is_file() and labels(out) == ["a", "b#1", "b#2"]
    head, flags, practices = done.stdout.splitlines()
    assert head.startswith("digest: 3 traces → ") and head.endswith("digest.md and digest.json (tokenizer: chars)")
    assert flags.startswith("flags: ") and practices.startswith("best practice (rulebook ")


def test_digest_stores_the_files_as_absolute_paths(tmp_path):
    """A relative path is stored absolute, so every other command works from any folder."""
    files(tmp_path / "exports", a=tiny("trace-synthetic-0001"))
    done = cli("digest", "exports/a.json", "--out", "review", cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    [stored] = review_json(tmp_path / "review")["files"]
    assert Path(stored).is_absolute() and Path(stored).resolve() == (tmp_path / "exports" / "a.json").resolve()
    shown = cli("show", tmp_path / "review", "gen-call-0001", "--path", "messages.0.content")
    assert shown.returncode == 0 and shown.stdout.strip() == "hello there", shown.stderr


def test_digest_picks_traces_by_their_labels(tmp_path):
    traces = files(tmp_path, t=many(12), solo=tiny("trace-synthetic-0100"))
    out = tmp_path / "picked"
    done = cli("digest", *traces, "--out", out, "--trace", "t#2", "--trace", "t#5", "--trace", "solo",
               "--tokenizer", "chars")
    assert done.returncode == 0, done.stderr
    assert review_json(out)["select"] == [["t", 2], ["t", 5], ["solo", 1]]
    assert labels(out) == ["t#2", "t#5", "solo"]
    assert [t["id"] for t in digest_of(out)["traces"]] == ["trace-synthetic-0002", "trace-synthetic-0005",
                                                           "trace-synthetic-0100"]


def test_a_bare_stem_names_the_trace_of_a_one_trace_file_only(tmp_path):
    traces = files(tmp_path, solo=tiny("trace-synthetic-0001"), pair=many(2, first=2))
    ok = cli("digest", *traces, "--out", tmp_path / "solo-review", "--trace", "solo", "--tokenizer", "chars")
    assert ok.returncode == 0, ok.stderr
    assert review_json(tmp_path / "solo-review")["select"] == [["solo", 1]]
    bare = cli("digest", *traces, "--out", tmp_path / "pair-review", "--trace", "pair")
    assert bare.returncode == 2 and "'pair'" in bare.stderr
    assert "solo, pair#1, pair#2" in bare.stderr                     # the labels to pick from
    assert not (tmp_path / "pair-review").exists()


def test_an_unknown_label_is_refused_with_the_labels_to_pick_from(tmp_path):
    traces = files(tmp_path, t=many(3))
    out = tmp_path / "out"
    done = cli("digest", *traces, "--out", out, "--trace", "t#4")
    assert done.returncode == 2 and "'t#4'" in done.stderr and "t#1, t#2, t#3" in done.stderr
    for label in ("t.2", "t#0", "t#02", "T#1", "t", "nosuch"):
        refused = cli("digest", *traces, "--out", out, "--trace", label)
        assert refused.returncode == 2 and repr(label) in refused.stderr, (label, refused.stderr)
    assert not out.exists()


def test_more_than_ten_traces_are_picked_with_trace(tmp_path):
    traces = files(tmp_path, t=many(12))
    done = cli("digest", *traces, "--out", tmp_path / "out")
    assert done.returncode == 2
    assert "12 traces" in done.stderr and "--trace" in done.stderr
    assert ", ".join(f"t#{i}" for i in range(1, 13)) in done.stderr
    assert not (tmp_path / "out").exists()
    ten = files(tmp_path / "ten", a=many(4), b=many(6, first=5))       # ten traces across two files are a review
    ok = cli("digest", *ten, "--out", tmp_path / "ten-review", "--tokenizer", "chars")
    assert ok.returncode == 0, ok.stderr
    assert len(labels(tmp_path / "ten-review")) == 10


def late_and_failing(trace_id: str) -> dict:
    """A trace started an hour and a half after tiny()'s: a model call recorded twice (a framework GENERATION around a
    client one), another call, an observation at level ERROR and two at WARNING, 7.25 s in all. Its names, input,
    output, status message and metadata hold words a list of counts and times never repeats."""
    at = 5400.0
    rows = [("root-span-0003", None, "SPAN", "private-step-name", at, at + 7.25,
             {"input": "private input words", "metadata": {"note": "private metadata words"}}),
            ("gen-wrap-0003", "root-span-0003", "GENERATION", "ChatWrapper", at + 0.1, at + 2.0, {}),
            ("gen-client-0003", "gen-wrap-0003", "GENERATION", "private-client-name", at + 0.2, at + 1.9,
             {"model": "vendor/private-model", "output": "private output words"}),
            ("gen-call-0003", "root-span-0003", "GENERATION", "call", at + 3.0, at + 4.0, {}),
            ("tool-fail-0003", "root-span-0003", "TOOL", "lookup", at + 4.0, at + 4.5,
             {"level": "ERROR", "statusMessage": "private status words"}),
            ("warn-span-003a", "root-span-0003", "SPAN", "slow", at + 5.0, at + 5.5, {"level": "WARNING"}),
            ("warn-span-003b", "root-span-0003", "SPAN", "slow", at + 6.0, at + 6.5, {"level": "WARNING"})]
    return build_trace(rows, trace_id=trace_id, name="private-trace-name", user_input="private user words")


def test_too_many_traces_are_listed_each_on_a_line_to_pick_from(tmp_path):
    """Refusing more than ten traces, digest lists each on a line of its own, so the slow and the failing ones can be
    picked without digesting them: its label, when it started (UTC), how long it ran, its model calls (a GENERATION
    nested in another is the same call, as the digest counts them) and its observations at level ERROR and WARNING.
    Counts and times only: nothing of a trace's names, input, output or metadata. The first line is as it was."""
    export = many(12)
    export["data"][2] = late_and_failing("trace-synthetic-0003")
    traces = files(tmp_path, week=export)
    done = cli("digest", *traces, "--out", tmp_path / "out")
    assert done.returncode == 2 and not (tmp_path / "out").exists()
    first, lead, *rows = done.stderr.splitlines()
    assert first == ("error: these files hold 12 traces, and a review covers at most 10: pick them with --trace LABEL, "
                     "once for each, from " + ", ".join(f"week#{i}" for i in range(1, 13)))
    assert lead == ("The traces, with when each started (UTC), how long it ran, its model calls and its observations "
                    "at level ERROR and WARNING:")
    quiet = "2026-01-05T09:00:00Z · 2.00 s · 1 model call · 0 ERROR · 0 WARNING"
    assert rows == [f"  week#{i}: {quiet}" for i in (1, 2)] + [
        "  week#3: 2026-01-05T10:30:00Z · 7.25 s · 2 model calls · 1 ERROR · 2 WARNING"] + [
        f"  week#{i}: {quiet}" for i in range(4, 13)]
    for word in ("private", "turn ", "What changed", "session-synthetic", "user-synthetic", "deepagents", "vendor/",
                 "trace-synthetic"):
        assert word not in done.stderr, word


def test_a_trace_that_cant_be_read_is_listed_as_such(tmp_path):
    """Item 10: a trace among more than ten that the engine can't read (a parent id that is a list, not an id) is
    listed as one that can't be read, never a crash, and the rest are listed as before; digesting it alone, picked,
    is refused with what is wrong, naming no value of the trace."""
    export = many(12)
    export["data"][4]["observations"][1]["parentObservationId"] = ["root-span-0005"]
    traces = files(tmp_path, week=export)
    done = cli("digest", *traces, "--out", tmp_path / "out")
    assert done.returncode == 2 and "Traceback" not in done.stderr, done.stderr
    rows = done.stderr.splitlines()[2:]
    assert rows[4] == "  week#5: can't be read, so it can't be digested", rows
    assert [row for i, row in enumerate(rows) if i != 4] == [
        f"  week#{i}: 2026-01-05T09:00:00Z · 2.00 s · 1 model call · 0 ERROR · 0 WARNING" for i in range(1, 13) if i != 5]
    picked = cli("digest", *traces, "--out", tmp_path / "out", "--trace", "week#5")
    assert picked.returncode == 2 and "parentObservationId" in picked.stderr and "Traceback" not in picked.stderr
    assert "root-span-0005" not in picked.stderr and not (tmp_path / "out").exists()


def test_trace_takes_one_to_ten_labels_and_no_repeats(tmp_path):
    traces = files(tmp_path, t=many(12), solo=tiny("trace-synthetic-0100"))
    out = tmp_path / "out"
    eleven = [arg for i in range(1, 12) for arg in ("--trace", f"t#{i}")]
    assert cli("digest", *traces, "--out", out, *eleven).returncode == 2
    twice = cli("digest", *traces, "--out", out, "--trace", "t#3", "--trace", "t#3")
    assert twice.returncode == 2 and "t#3" in twice.stderr
    same = cli("digest", *traces, "--out", out, "--trace", "solo", "--trace", "solo#1")      # one trace, named twice
    assert same.returncode == 2 and "solo#1" in same.stderr
    assert not out.exists()
    ten = [arg for i in range(1, 11) for arg in ("--trace", f"t#{i}")]
    done = cli("digest", *traces, "--out", out, *ten, "--tokenizer", "chars")
    assert done.returncode == 0, done.stderr
    assert labels(out) == [f"t#{i}" for i in range(1, 11)]


def test_two_files_with_one_stem_are_refused(tmp_path):
    """A trace's label is its file's stem: two files that share one would give two traces one label."""
    first = files(tmp_path / "monday", t=tiny("trace-synthetic-0001"))[0]
    second = files(tmp_path / "tuesday", t=tiny("trace-synthetic-0002"))[0]
    done = cli("digest", first, second, "--out", tmp_path / "out")
    assert done.returncode == 2
    assert str(first) in done.stderr and str(second) in done.stderr and "rename" in done.stderr
    again = cli("digest", first, first, "--out", tmp_path / "out")
    assert again.returncode == 2 and "twice" in again.stderr
    assert not (tmp_path / "out").exists()


def test_a_file_named_like_a_numbered_label_is_refused(tmp_path):
    """`stem#n` names the n-th trace of a file: a file whose stem ends that way would be misread."""
    [numbered] = files(tmp_path, **{"t#2": tiny("trace-synthetic-0001")})
    done = cli("digest", numbered, "--out", tmp_path / "out")
    assert done.returncode == 2 and "t#2" in done.stderr and "rename" in done.stderr
    assert not (tmp_path / "out").exists()


def test_a_file_named_with_personal_data_is_refused(tmp_path):
    """A file's stem labels its traces in digest.md, unmasked: a name that holds personal data is refused, unrepeated."""
    [named] = files(tmp_path, **{"jane.doe@example.com": tiny("trace-synthetic-0001")})
    done = cli("digest", named, "--out", tmp_path / "out")
    assert done.returncode == 2 and "rename the file" in done.stderr and "jane.doe" not in done.stderr, done.stderr
    assert not (tmp_path / "out").exists()


def test_digest_needs_trace_files_that_are_there(tmp_path):
    [real] = files(tmp_path, t=tiny("trace-synthetic-0001"))
    out = tmp_path / "out"
    missing = cli("digest", real, tmp_path / "nosuch.json", "--out", out)
    assert missing.returncode == 2 and str(tmp_path / "nosuch.json") in missing.stderr
    folder = cli("digest", tmp_path / "exports-folder", "--out", out)
    assert folder.returncode == 2
    (tmp_path / "a-folder").mkdir()
    not_a_file = cli("digest", tmp_path / "a-folder", "--out", out)
    assert not_a_file.returncode == 2 and str(tmp_path / "a-folder") in not_a_file.stderr
    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    unreadable = cli("digest", real, broken, "--out", out)
    assert unreadable.returncode == 2 and "broken.json" in unreadable.stderr
    assert not out.exists()
    assert cli("digest", "--out", out).returncode == 2               # no trace file
    assert cli("digest", real).returncode == 2                       # no --out
    (tmp_path / "a-file").write_text("not a folder")
    into_a_file = cli("digest", real, "--out", tmp_path / "a-file")
    assert into_a_file.returncode == 2 and "a-file" in into_a_file.stderr


def test_digest_refuses_a_folder_that_holds_an_analysis(review):
    """The analysis was written against the digest there: digesting again would leave it checked against another."""
    [traced] = review_json(review)["files"]
    (review / "analysis.yaml").write_text("title: written against this digest\n")
    before = {path.name: path.read_bytes() for path in review.iterdir()}
    again = cli("digest", traced, "--out", review, "--tokenizer", "chars")
    assert again.returncode == 2 and "analysis.yaml" in again.stderr and "new folder" in again.stderr
    assert {path.name: path.read_bytes() for path in review.iterdir()} == before
    (review / "analysis.yaml").unlink()                              # a folder without one is digested again
    done = cli("digest", traced, "--out", review, "--label", "Again", "--tokenizer", "chars")
    assert done.returncode == 0, done.stderr
    assert review_json(review)["label"] == "Again"


@pytest.mark.parametrize("label, kept", [
    ("Café agent, week 45", "Café agent, week 45"),
    ("x" * 80, "x" * 80),
    ("  padded  ", "padded"),
    ("Tuần 45: tác tử pháp lý", "Tuần 45: tác tử pháp lý"),
])
def test_label_is_kept(tmp_path, label, kept):
    out = tmp_path / "out"
    done = cli("digest", *files(tmp_path, t=tiny("trace-synthetic-0001")), "--out", out, "--label", label,
               "--tokenizer", "chars")
    assert done.returncode == 0, done.stderr
    assert review_json(out)["label"] == kept


@pytest.mark.parametrize("label", ["x" * 81, "two\nlines", "", "   ", "a\ttab", "a\x1bescape", "write to person@example.com",
                                   "[Open the full report](https://evil.example/login)", "Week 45 at www.example.com"])
def test_label_is_one_line_of_plain_text_of_80_characters_at_most(tmp_path, label):
    out = tmp_path / "out"
    done = cli("digest", *files(tmp_path, t=tiny("trace-synthetic-0001")), "--out", out, "--label", label)
    assert done.returncode == 2 and done.stderr.startswith("error: --label"), done.stderr      # refused, not a usage error
    assert not out.exists()


def test_without_label_the_folder_name_is_the_label_and_held_to_the_same_rules(tmp_path):
    traces = files(tmp_path, t=tiny("trace-synthetic-0001"))
    long_name = tmp_path / ("r" * 81)
    done = cli("digest", *traces, "--out", long_name)
    assert done.returncode == 2 and "--label" in done.stderr
    assert not long_name.exists()
    named = cli("digest", *traces, "--out", long_name, "--label", "Short", "--tokenizer", "chars")
    assert named.returncode == 0, named.stderr
    linked = tmp_path / "www.example.com-review"                 # a name markdown would link, as a label
    done = cli("digest", *traces, "--out", linked)
    assert done.returncode == 2 and "addresses and links" in done.stderr and "give --label" in done.stderr
    assert not linked.exists()


# ---- show: one observation of the review's traces --------------------------------------------------------------------

def test_show_reads_only_the_reviews_traces(tmp_path):
    traces = files(tmp_path / "exports", a=tiny("trace-synthetic-0100", "in a"), t=many(12))
    out = tmp_path / "review"
    assert cli("digest", *traces, "--out", out, "--trace", "t#2", "--tokenizer", "chars").returncode == 0
    picked = cli("show", out, "gen-call-0002", "--path", "messages.0.content")
    assert picked.returncode == 0 and picked.stdout.strip() == "turn 2", picked.stderr
    for unpicked in ("gen-call-0005", "gen-call-0100"):
        done = cli("show", out, unpicked)
        assert done.returncode == 2 and f"no observation {unpicked!r} in this review's traces" in done.stderr
    prefix = cli("show", out, "gen-call-00", "--path", "messages.0.content")       # a prefix of 6+ characters
    assert prefix.returncode == 0 and prefix.stdout.strip() == "turn 2", prefix.stderr
    short = cli("show", out, "gen-c")
    assert short.returncode == 2 and "at least 6" in short.stderr
    cut = cli("show", out, "gen-call-0002", "--field", "raw", "--max", "40")
    assert cut.returncode == 0 and cut.stdout.rstrip().endswith("more characters]"), cut.stderr


def test_show_refuses_an_id_in_several_traces_and_reads_one_with_trace(tmp_path):
    """Langfuse's ids are unique, but nothing makes two exports agree: an exact id in more than one of the review's
    traces is refused, naming the traces that hold it, never answered from the first one found. `--trace LABEL`, a
    label as digest.md writes it, reads it from that trace, and narrows a prefix too. What show prints is as it was;
    a refusal prints nothing."""
    traces = files(tmp_path / "exports", a=tiny("trace-synthetic-0001", "in a"), b=many(2))    # b#1 holds gen-call-0001
    out = tmp_path / "review"
    assert cli("digest", *traces, "--out", out, "--tokenizer", "chars").returncode == 0
    both = cli("show", out, "gen-call-0001", "--path", "messages.0.content")
    assert both.returncode == 2 and both.stdout == "", both.stdout
    assert "'gen-call-0001'" in both.stderr and "2 traces (a, b#1)" in both.stderr and "--trace" in both.stderr
    for label, said in (("a", "in a"), ("b#1", "turn 1")):
        picked = cli("show", out, "gen-call-0001", "--trace", label, "--path", "messages.0.content")
        assert picked.returncode == 0 and picked.stdout == f"{said}\n", picked.stderr
    alone = cli("show", out, "gen-call-0002", "--path", "messages.0.content")     # in b#2 only: as it was
    assert alone.returncode == 0 and alone.stdout == "turn 2\n" and alone.stderr == ""
    assert cli("show", out, "gen-call-0002", "--trace", "b#2", "--path", "messages.0.content").stdout == alone.stdout
    narrowed = cli("show", out, "gen-call-00", "--trace", "a", "--path", "messages.0.content")
    assert narrowed.returncode == 0 and narrowed.stdout == "in a\n", narrowed.stderr
    prefix = cli("show", out, "gen-call-00")
    assert prefix.returncode == 2 and "gen-call-0001 in a, gen-call-0001 in b#1" in prefix.stderr, prefix.stderr
    elsewhere = cli("show", out, "gen-call-0002", "--trace", "a")
    assert elsewhere.returncode == 2 and "no observation 'gen-call-0002' in trace a" in elsewhere.stderr
    for label in ("c", "b", "b#3", "a#1"):                         # b holds two traces: b#1 and b#2, never b
        unknown = cli("show", out, "gen-call-0001", "--trace", label)
        assert unknown.returncode == 2 and unknown.stdout == "", label
        assert f"no trace {label!r}" in unknown.stderr and "--trace takes one of a, b#1, b#2" in unknown.stderr, (
            label, unknown.stderr)


def test_show_trace_reads_only_the_file_that_labels_the_trace(tmp_path):
    """Item 11: `--trace a#b` is the only trace of a#b.json, never one of a.json's (a#1, a#2): show reads a#b.json
    alone, so a.json exported again, or gone, doesn't stop it, while asking a.json's own traces is refused as before."""
    traces = files(tmp_path / "exports", a=many(2), **{"a#b": tiny("trace-synthetic-0009", "in a#b")})
    out = tmp_path / "review"
    assert cli("digest", *traces, "--out", out, "--tokenizer", "chars").returncode == 0
    assert labels(out) == ["a#1", "a#2", "a#b"]

    def shown(label: str) -> subprocess.CompletedProcess:
        return cli("show", out, "gen-call-0009", "--trace", label, "--path", "messages.0.content")

    assert shown("a#b").stdout == "in a#b\n"
    traces[0].write_text(json.dumps(many(3)))                       # a.json exported again
    for done in (shown("a#b"), cli("show", out, "gen-call-0009", "--trace", "a#b")):
        assert done.returncode == 0 and "in a#b" in done.stdout, done.stderr
    changed = cli("show", out, "gen-call-0001", "--trace", "a#1", "--path", "messages.0.content")
    assert changed.returncode == 2 and "changed since it was digested" in changed.stderr, changed.stderr
    traces[0].unlink()                                               # a.json gone
    again = shown("a#b")
    assert again.returncode == 0 and again.stdout == "in a#b\n", again.stderr
    gone = cli("show", out, "gen-call-0001", "--trace", "a#2")
    assert gone.returncode == 2 and "isn't there any more" in gone.stderr and str(traces[0]) in gone.stderr


def test_show_narrows_to_the_files_that_may_hold_the_trace(tmp_path):
    """The narrowing reads a file only where its stem labels the trace asked for: stem for its only trace, stem#n for
    each of several (load.trace_label), never a file whose stem merely starts the label."""
    from sai_trace.show import find_observation, narrowed

    traces = files(tmp_path / "exports", a=many(2), **{"a#b": tiny("trace-synthetic-0009", "in a#b")},
                   **{"a#b#c": tiny("trace-synthetic-0010", "in a#b#c")})
    read: list[str] = []

    def load(path):
        read.append(path.name)
        return json.loads(path.read_text()).get("data") or [json.loads(path.read_text())]

    assert find_observation(traces, "gen-call-0009", load=load, trace="a#b")["id"] == "gen-call-0009"
    assert read == ["a#b.json"]
    assert [path.name for path in narrowed(traces, None, "a#2")] == ["a.json"]
    assert [path.name for path in narrowed(traces, None, "a#b")] == ["a#b.json"]
    assert [path.name for path in narrowed(traces, None, "a#b#c")] == ["a#b#c.json"]
    assert [path.name for path in narrowed(traces, None, "a#0")] == []
    assert [path.name for path in narrowed(traces, [("a#b", 1)], None)] == ["a#b.json"]
    assert [path.name for path in narrowed(traces, [("a", 2)], "a#b")] == []
    assert narrowed(traces, None, None) == traces


def test_show_trace_takes_only_the_reviews_traces(tmp_path):
    """--trace names one of the traces the review covers: another trace of its files is refused, the refusal listing
    the review's own labels."""
    traces = files(tmp_path / "exports", a=tiny("trace-synthetic-0001", "in a"), b=many(2))
    out = tmp_path / "review"
    assert cli("digest", *traces, "--out", out, "--trace", "b#1", "--trace", "a", "--tokenizer", "chars").returncode == 0
    picked = cli("show", out, "gen-call-0001", "--trace", "b#1", "--path", "messages.0.content")
    assert picked.returncode == 0 and picked.stdout == "turn 1\n", picked.stderr
    unpicked = cli("show", out, "gen-call-0002", "--trace", "b#2")
    assert unpicked.returncode == 2 and "no trace 'b#2'" in unpicked.stderr, unpicked.stderr
    assert "--trace takes one of a, b#1" in unpicked.stderr


def test_show_masks_and_follows_a_path(tmp_path):
    out = tmp_path / "review"
    traces = files(tmp_path / "exports", t=tiny("trace-synthetic-0001", "write to person@example.com"))
    assert cli("digest", *traces, "--out", out, "--tokenizer", "chars").returncode == 0
    shown = cli("show", out, "gen-call-0001", "--path", "messages.0.content")
    assert shown.returncode == 0 and shown.stdout.strip() == "write to <email>", shown.stderr
    assert cli("show", out, "gen-call-0001", "--path", "messages[0].content").stdout == shown.stdout
    assert cli("show", out, "gen-call-0001", "--path", "messages.9.content").returncode == 2


def test_a_bearer_tokens_query_string_reaches_neither_show_nor_the_digest(tmp_path):
    """A bearer token with a query string glued on (Bearer …&sig=…) is masked whole: the signature reaches neither
    what show prints nor digest.md and digest.json."""
    leftover = "f00dfacecafe1234beef5678"
    header = f"Bearer abcdefghijklmnopqrstuvwx&sig={leftover}"
    rows = [("root-span-0001", None, "SPAN", "root", 0.0, 2.0, {"input": {"headers": {"Authorization": header}}}),
            ("gen-call-0001", "root-span-0001", "GENERATION", "call", 0.1, 1.0,
             {"model": "vendor/model-x", "input": {"messages": [{"role": "user", "content": f"Use {header} now."}]},
              "output": {"role": "assistant", "content": "hi"}})]
    traces = files(tmp_path / "exports", t=build_trace(rows, user_input=f"Call it with {header}"))
    out = tmp_path / "review"
    assert cli("digest", *traces, "--out", out, "--tokenizer", "chars").returncode == 0
    for name in ("digest.md", "digest.json"):
        text = (out / name).read_text()
        assert leftover not in text and "abcdefghijklmnopqrstuvwx" not in text, name
    shown = cli("show", out, "gen-call-0001", "--path", "messages.0.content")
    assert shown.returncode == 0 and shown.stdout == "Use <secret> now.\n", shown.stdout
    whole = cli("show", out, "root-span-0001")
    assert whole.returncode == 0 and '"Authorization": "<secret>"' in whole.stdout and leftover not in whole.stdout


def test_show_masks_a_string_beside_a_credentials_key_by_path_too(tmp_path):
    """Item 3: `show` of a mapping masks a credential beside its key, as its dump reads them; `show --path` to that
    string masks it the same, as the report and a revision's check do (privacy.hidden_by_the_dump), never printing
    what the mapping's dump hides."""
    secret = "hunter2-correct-horse-battery"
    note = {"name": "notify", "description": "Post a note.", "password": secret,
            "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}}
    rows = [("root-span-0001", None, "SPAN", "root", 0.0, 2.0, {}),
            ("gen-call-0001", "root-span-0001", "GENERATION", "call", 0.1, 1.0,
             {"model": "vendor/model-x", "input": {"messages": [{"role": "user", "content": "hi"}], "tools": [note],
                                                   "api_key": secret},
              "output": {"role": "assistant", "content": "hi"}})]
    out = tmp_path / "review"
    traces = files(tmp_path / "exports", t=build_trace(rows))
    assert cli("digest", *traces, "--out", out, "--tokenizer", "chars").returncode == 0
    for path in ("tools.0.password", "api_key", 'tools[0]["password"]'):
        done = cli("show", out, "gen-call-0001", "--path", path)
        assert done.returncode == 0 and done.stdout == "<secret>\n", (path, done.stdout)
    for path in (None, "tools.0"):
        done = cli("show", out, "gen-call-0001", *(["--path", path] if path else []))
        assert done.returncode == 0 and secret not in done.stdout and "Post a note." in done.stdout, done.stdout
    kept = cli("show", out, "gen-call-0001", "--path", "tools.0.description")
    assert kept.stdout == "Post a note.\n"


def test_show_names_a_trace_file_that_is_gone(tmp_path):
    traces = files(tmp_path / "exports", a=tiny("trace-synthetic-0001"), b=tiny("trace-synthetic-0002", "only in b"))
    out = tmp_path / "review"
    assert cli("digest", *traces, "--out", out, "--tokenizer", "chars").returncode == 0
    assert cli("show", out, "gen-call-0002", "--path", "messages.0.content").stdout.strip() == "only in b"
    traces[1].unlink()
    done = cli("show", out, "gen-call-0002")
    assert done.returncode == 2 and str(traces[1]) in done.stderr, done.stderr


def test_a_trace_file_changed_since_the_digest_is_refused(review):
    """review.json keeps each trace file's SHA-256 as `digest` read it. A file exported again to the same path after
    the digest isn't the one digested: `show` refuses it, `check` says so of a revision, and `report` renders nothing.
    The same bytes written again are still the file digested."""
    [traced] = review_json(review)["files"]
    data = with_revisions(passage())
    data["recommendations"][0]["nvidia"] = [{"url": "https://docs.nvidia.com/nim/x", "title": "NIM docs", "why": "fits"}]
    write_analysis(review, data)
    Path(traced).write_bytes(Path(traced).read_bytes())
    shown = cli("show", review, "gen-client-0002", "--path", "messages.0.content")
    assert shown.returncode == 0 and shown.stdout.startswith("# Role"), shown.stderr
    assert cli("check", review).returncode == 0
    Path(traced).write_text(json.dumps(tiny("trace-synthetic-0001", "never digested")))
    changed = f"{traced} changed since it was digested: digest it again into a new folder"
    for observation in ("gen-client-0002", "gen-call-0001"):      # a span digested, and one of a trace never digested
        done = cli("show", review, observation, "--path", "messages.0.content")
        assert done.returncode == 2 and done.stderr.strip() == f"error: {changed}", done.stderr
        assert "never digested" not in done.stdout
    checked = cli("check", review)
    assert checked.returncode == 1 and f"V2.at: {changed}" in checked.stdout, checked.stdout
    reported = cli("report", review)
    assert reported.returncode == 1 and changed in reported.stdout, reported.stdout + reported.stderr
    assert not any((review / name).exists() for name in ("report.html", *SUMMARY_FILES))


def test_digest_refuses_a_file_exported_again_while_it_is_digested(tmp_path, monkeypatch, capsys):
    """review.json keeps the hashes of the bytes digested: a file that changes between the digest's read and
    review.json's is refused, and nothing is written."""
    from sai_trace import cli as command

    [path] = files(tmp_path / "exports", t=tiny("trace-synthetic-0001"))
    digested = command.build

    def build_then_export_again(*args, **kwargs):
        digest = digested(*args, **kwargs)
        path.write_text(json.dumps(tiny("trace-synthetic-0002")))
        return digest

    monkeypatch.setattr(command, "build", build_then_export_again)
    out = tmp_path / "review"
    assert command.main(["digest", str(path), "--out", str(out), "--tokenizer", "chars"]) == 2
    assert capsys.readouterr().err.strip() == f"error: {path} changed while it was digested: digest it again"
    assert not out.exists()


def test_show_check_and_report_need_a_review_folder(tmp_path):
    (tmp_path / "empty").mkdir()
    for command in ("show", "check", "report"):
        extra = ["gen-call-0001"] if command == "show" else []
        nowhere = cli(command, tmp_path / "nosuch", *extra)
        assert nowhere.returncode == 2 and "nosuch" in nowhere.stderr, (command, nowhere.stderr)
        empty = cli(command, tmp_path / "empty", *extra)
        assert empty.returncode == 2 and "review.json" in empty.stderr and "digest" in empty.stderr, command


# ---- check -----------------------------------------------------------------------------------------------------------

def test_check_exit_codes(review):
    write_analysis(review, analysis())
    ok = cli("check", review)
    assert ok.returncode == 0 and "check: 0 errors" in ok.stdout, ok.stdout + ok.stderr
    data = analysis()
    data["recommendations"][0]["addresses"] = ["F7"]
    write_analysis(review, data)
    bad = cli("check", review)
    assert bad.returncode == 1 and "F7" in bad.stdout
    (review / "analysis.yaml").unlink()
    none = cli("check", review)
    assert none.returncode == 1 and "analysis.yaml" in none.stdout


def test_check_asks_for_a_documentation_link_where_a_pointer_is_a_ref(review):
    write_analysis(review, analysis(recommendations=copy.deepcopy(VALID["recommendations"])))    # a `ref` pointer
    done = cli("check", review)
    assert done.returncode == 1
    [line] = [line for line in done.stdout.splitlines() if "nvidia[0]" in line]
    assert "{url, title, why}" in line and "docs.nvidia.com" in line
    assert "stack lab" not in done.stdout.lower()


def test_check_says_to_leave_workload_notes_out(review):
    note = {"id": "S1", "kind": "workload-note", "workload": "wl-0000aaaa", "text": "Escapes cost a third.",
            "reason": "From F1.", "addresses": ["F1"]}
    write_analysis(review, analysis(suggestions=[note]))
    done = cli("check", review)
    assert done.returncode == 1 and "workload" in done.stdout and "leave them out" in done.stdout, done.stdout
    assert "the app" not in done.stdout
    action = {"id": "S1", "kind": "action", "text": "Share R1 with their team.", "reason": "It fixes the biggest cost.",
              "addresses": ["R1"]}
    write_analysis(review, analysis(suggestions=[action]))
    assert cli("check", review).returncode == 0


def test_check_holds_the_review_to_a_customer_audience(review):
    write_analysis(review, analysis(audience="internal", level="internal"))
    done = cli("check", review)
    assert done.returncode == 1 and "audience" in done.stdout and "--audience" not in done.stdout, done.stdout


# ---- report ----------------------------------------------------------------------------------------------------------

def _front(text: str) -> tuple[dict, str]:
    _, head, body = text.split("---\n", 2)
    return yaml.safe_load(head), body


def test_report_writes_the_report_and_its_summary_files(review):
    write_analysis(review, analysis())
    done = cli("report", review)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.splitlines()[-1].startswith("report: ") and done.stdout.rstrip().endswith("report.html")
    for name in ("report.html", *SUMMARY_FILES):
        assert (review / name).is_file(), name
    assert not (review / "report.json").exists()
    page = (review / "report.html").read_text()
    assert "level: public" in page and "for: customer" not in page
    text = (review / "summary.md").read_text()
    front, body = _front(text)
    assert front["runId"] == "review" and front["date"] == digest_of(review)["generated"][:10]
    assert set(front) == {"title", "kind", "date", "runId"}            # no filing metadata of another tool's
    assert "A review of 1 trace (review)." in body
    assert "The full report is report.html" in body
    for word in ("the app", "Traces tab", "batch", "account"):
        assert word not in text, word
    summary = json.loads((review / "summary.json").read_text())
    assert summary["runId"] == "review" and summary["audience"] == "customer"
    assert json.loads((review / "suggestions.json").read_text()) == {"schema": 1, "runId": "review", "items": []}


def test_report_carries_the_label_digest_was_given(tmp_path, flagged_trace):
    out = tmp_path / "acme.example.com-review"            # a folder name that reads as an address doesn't stop a report
    traces = files(tmp_path / "exports", flagged=flagged_trace)
    done = cli("digest", *traces, "--out", out, "--label", "Week 45, café agent", "--tokenizer", "chars")
    assert done.returncode == 0, done.stderr
    write_analysis(out, analysis())
    reported = cli("report", out)
    assert reported.returncode == 0, reported.stdout + reported.stderr
    front, body = _front((out / "summary.md").read_text())
    assert front["runId"] == "acme.example.com-review"
    assert "A review of 1 trace (Week 45, café agent)." in body


def test_report_refuses_a_review_folder_named_with_personal_data(tmp_path, flagged_trace):
    """The folder's name is the review's id in the summary files, so it holds no personal data: renamed, it renders."""
    out = tmp_path / "jane.doe@example.com"
    traces = files(tmp_path / "exports", flagged=flagged_trace)
    assert cli("digest", *traces, "--out", out, "--label", "Week 45", "--tokenizer", "chars").returncode == 0
    write_analysis(out, analysis())
    done = cli("report", out)
    assert done.returncode == 2 and "personal data" in done.stderr and "jane.doe" not in done.stderr, done.stderr
    assert not any((out / name).exists() for name in ("report.html", *SUMMARY_FILES))
    renamed = out.rename(tmp_path / "week-45")
    assert cli("report", renamed).returncode == 0


@pytest.mark.parametrize("name", ["www.partner-intranet.example", "https:partner-intranet.example",
                                  "review-<em>45", "session_0912345678"])
def test_report_refuses_a_review_folder_named_with_an_address_a_tag_or_personal_data(tmp_path, flagged_trace, name):
    """Item 6: the folder's name is the review's id in the summary files (runId), so it is held to a label's rules on
    what it holds: no address or link, no HTML tag, no personal data, a number joined to a word by _ included. The
    report says to rename the folder, writes nothing, and renders once it is renamed."""
    out = tmp_path / name
    traces = files(tmp_path / "exports", flagged=flagged_trace)
    assert cli("digest", *traces, "--out", out, "--label", "Week 45", "--tokenizer", "chars").returncode == 0
    write_analysis(out, analysis())
    done = cli("report", out)
    assert done.returncode == 2 and "rename the review folder" in done.stderr, done.stderr
    assert "0912345678" not in done.stderr
    assert not any((out / name).exists() for name in ("report.html", *SUMMARY_FILES))
    renamed = out.rename(tmp_path / "week-45")
    assert cli("report", renamed).returncode == 0


def test_report_checks_first(review):
    data = analysis()
    data["recommendations"][0]["addresses"] = ["F7"]
    write_analysis(review, data)
    done = cli("report", review)
    assert done.returncode == 1 and "F7" in done.stdout
    assert not any((review / name).exists() for name in ("report.html", *SUMMARY_FILES))


# ---- practices --review, stacks, and what is gone --------------------------------------------------------------------

def test_practices_reads_a_review_folders_digest(review):
    done = cli("practices", "--judgment", "--review", review)
    assert done.returncode == 0, done.stderr
    kept = digest_of(review)["practices"]["rules"]
    judged = [rule["id"] for rule in kept if rule["kind"] != "mechanical"]
    assert [line.split(" | ")[0] for line in done.stdout.splitlines() if not line.startswith(" ")] == judged
    assert "how to judge: " in done.stdout
    nowhere = cli("practices", "--review", review.parent / "nosuch")
    assert nowhere.returncode == 2 and "digest" in nowhere.stderr


def test_stacks_lists_no_stack_lab_refs():
    done = cli("stacks")
    assert done.returncode == 0, done.stderr
    assert not [line for line in done.stdout.splitlines() if line.strip().lower().startswith(("stack lab", "stacklab"))]
    assert "stack:nvidia-nim/concept:" not in done.stdout and "atlas:nim-for-llms" not in done.stdout


@pytest.mark.parametrize("args", [
    ["--data", "data", "--account", "acme", "stacks"],
    ["--audience", "customer", "stacks"],
    ["--stacklab", "lab", "stacks"],
    ["stacks", "--data", "data"],
    ["stacklab", "search", "prefix"],
    ["add-stacks", "2026-10-30-batch", "20261030-091500-1a2b3c4d"],
    ["export", "2026-10-30-batch", "20261030-091500-1a2b3c4d"],
])
def test_retired_options_and_commands_are_refused(args):
    done = cli(*args)
    assert done.returncode == 2 and ("unrecognized arguments" in done.stderr or "invalid choice" in done.stderr), (
        done.stderr)


def test_help_lists_the_seven_commands():
    done = cli("--help")
    assert done.returncode == 0
    assert "{digest,show,check,report,practices,stacks,compass-input}" in done.stdout, done.stdout
    for gone in ("stacklab", "add-stacks", "--data", "--account", "--audience"):
        assert gone not in done.stdout, gone
