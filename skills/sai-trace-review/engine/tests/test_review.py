"""The review folder (sai_trace.review): the trace files `digest` takes and the labels their traces get, the review.json
it writes, and what every other command reads back from it. Synthetic traces only."""

import hashlib
import json

import pytest

from sai_trace.digest import build
from sai_trace.review import (
    AUDIENCE,
    MAX_LABEL,
    MAX_TRACES,
    REVIEW_FILE,
    Review,
    ReviewError,
    check_label,
    load_review,
    select_traces,
    trace_counts,
    trace_files,
    trace_labels,
    write_review,
)
from tests.traces import build_trace


def trace(n: int) -> dict:
    return build_trace([(f"root-span-{n:04d}", None, "SPAN", "root", 0.0, 1.0, {})], trace_id=f"trace-synthetic-{n:04d}")


def exports(folder, **counts) -> list:
    """<folder>/<stem>.json for each stem, holding that many traces."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for stem, count in counts.items():
        path = folder / f"{stem}.json"
        path.write_text(json.dumps(trace(1) if count == 1 else {"data": [trace(i) for i in range(1, count + 1)]}))
        paths.append(path)
    return paths


def test_the_labels_are_the_ones_digest_gives(tmp_path):
    paths = exports(tmp_path, solo=1, t=3)
    counts = trace_counts(trace_files(paths))
    assert counts == {"solo": 1, "t": 3}
    assert trace_labels(counts) == ["solo", "t#1", "t#2", "t#3"]
    assert trace_labels(counts) == [t["label"] for t in build(paths, tokenizer="chars")["traces"]]


def test_trace_files_are_absolute_regular_files_with_stems_of_their_own(tmp_path, monkeypatch):
    [path] = exports(tmp_path / "exports", t=1)
    monkeypatch.chdir(tmp_path)
    assert trace_files(["exports/t.json"]) == [path]
    for bad, words in ((["exports/nosuch.json"], "nosuch.json"), (["exports"], "exports"),
                       (["exports/t.json", "exports/t.json"], "twice")):
        with pytest.raises(ReviewError, match=words):
            trace_files(bad)
    [other] = exports(tmp_path / "elsewhere", t=1)
    with pytest.raises(ReviewError, match="rename"):
        trace_files([path, other])
    [numbered] = exports(tmp_path / "numbered", **{"t#3": 1})
    with pytest.raises(ReviewError, match="rename"):
        trace_files([numbered])


def test_a_trace_file_named_with_personal_data_is_refused(tmp_path):
    """A file's name labels its traces (digest.md, the report): one that holds personal data or a credential is refused,
    the refusal naming it masked and saying to rename it."""
    for stem in ("jane.doe@example.com", "call 0912345678"):
        [named] = exports(tmp_path / stem.split()[0], **{stem: 1})
        with pytest.raises(ReviewError) as refused:
            trace_files([named])
        message = str(refused.value)
        assert "rename the file" in message and "labels its traces" in message, message
        assert "jane.doe" not in message and "0912345678" not in message, message


@pytest.mark.parametrize("stem", ["session_0912345678", "acct_123456789012", "trace_84912345678",
                                  "export_+84_912_345_678"])
def test_a_trace_files_name_with_a_number_joined_by_an_underscore_is_refused(tmp_path, stem):
    """Item 7: `_` joins words in a file's name, where privacy.find reads it as part of one: a number joined so is read
    on its own, in the files digest is given and in the review.json every command reads."""
    [named] = exports(tmp_path / "exports", **{stem: 1})
    with pytest.raises(ReviewError) as refused:
        trace_files([named])
    number = stem.split("_", 1)[1]
    assert "rename the file" in str(refused.value) and number not in str(refused.value), str(refused.value)
    (tmp_path / REVIEW_FILE).write_text(json.dumps({**GOOD, "files": [str(named), "/exports/t.json"]}))
    with pytest.raises(ReviewError, match="personal data"):
        load_review(tmp_path)


def test_a_trace_files_name_with_underscores_and_no_personal_data_is_kept(tmp_path):
    paths = exports(tmp_path / "exports", **{"week_45_export": 1, "agent_v2_trace_0001": 1})
    assert trace_files(paths) == paths


def test_select_traces(tmp_path):
    counts = {"solo": 1, "t": 12}
    assert select_traces({"solo": 1, "t": 9}, None) is None                  # ten traces: every one
    with pytest.raises(ReviewError, match="13 traces"):
        select_traces(counts, None)
    assert select_traces(counts, ["t#12", "solo", "t#1"]) == [("t", 12), ("solo", 1), ("t", 1)]
    assert select_traces(counts, ["solo#1"]) == [("solo", 1)]
    for labels in (["t"], ["t#13"], ["t#0"], ["nosuch"], [], ["t#1", "t#1"], ["solo", "solo#1"],
                   [f"t#{i}" for i in range(1, MAX_TRACES + 2)]):
        with pytest.raises(ReviewError):
            select_traces(counts, labels)


def test_too_many_traces_are_listed_with_their_counts_and_times(tmp_path):
    """Given the files, select_traces' refusal of too many traces lists each one under its first line, by label: when
    it started, how long it ran, its model calls and its observations at level ERROR and WARNING. A trace with no
    start time is listed as one that can't be digested."""
    paths = exports(tmp_path, solo=1, t=12)
    unstarted = json.loads(paths[1].read_text())
    unstarted["data"][1] = build_trace([("root-span-0002", None, "SPAN", "root", None, None, {})],
                                       trace_id="trace-synthetic-0002")
    paths[1].write_text(json.dumps(unstarted))
    counts = trace_counts(trace_files(paths))
    with pytest.raises(ReviewError) as without_files:
        select_traces(counts, None)
    assert "\n" not in str(without_files.value)                         # without the files, the first line alone
    with pytest.raises(ReviewError) as refused:
        select_traces(counts, None, paths)
    first, lead, *rows = str(refused.value).splitlines()
    assert first == str(without_files.value)
    assert lead.startswith("The traces, with when each started (UTC)")
    started = "2026-01-05T09:00:00Z \u00b7 1.00 s \u00b7 0 model calls \u00b7 0 ERROR \u00b7 0 WARNING"
    assert rows == [f"  {label}: {started}" for label in ("solo", "t#1")] + [
        "  t#2: no observation has a start time, so it can't be digested"] + [
        f"  t#{n}: {started}" for n in range(3, 13)]


@pytest.mark.parametrize("parent", [["root-span-0002"], {"id": "root-span-0002"}, 2])
def test_a_trace_that_cant_be_read_is_listed_as_one_and_never_stops_the_list(tmp_path, parent):
    """Item 10: the list of too many traces reads each one; a trace it can't read (here a parent id that isn't text) is
    listed as one that can't be read, and the others as before."""
    from sai_trace.review import trace_overview

    paths = exports(tmp_path, t=12)
    data = json.loads(paths[0].read_text())
    data["data"][1]["observations"][0]["parentObservationId"] = parent
    paths[0].write_text(json.dumps(data))
    rows = trace_overview(paths)
    assert len(rows) == 12 and rows[1] == "  t#2: can't be read, so it can't be digested", rows
    assert all(row.endswith("0 model calls \u00b7 0 ERROR \u00b7 0 WARNING") for i, row in enumerate(rows) if i != 1), rows


def test_any_error_reading_a_trace_lists_it_as_one_that_cant_be_read(tmp_path, monkeypatch):
    """Whatever stops a trace being read for the list, it is listed as one that can't be read: the refusal of too many
    traces always lists them all."""
    from sai_trace import review

    paths = exports(tmp_path, t=11)

    def fails(trace):
        raise ZeroDivisionError("a reader's own fault")

    monkeypatch.setattr(review, "outer_generations", fails)
    assert review.trace_overview(paths) == [f"  t#{n}: can't be read, so it can't be digested" for n in range(1, 12)]


def test_normalize_refuses_a_parent_id_that_isnt_text():
    """Item 10: a parent id is an observation's id, as text, or none: anything else isn't a Langfuse export the
    engine reads, and the refusal names neither the value nor the trace's text."""
    from sai_trace.load import TraceFormatError, normalize

    raw = trace(1)
    raw["observations"][0]["parentObservationId"] = ["root-span-0009"]
    with pytest.raises(TraceFormatError) as refused:
        normalize(raw, "t#2", "t.json")
    assert "parentObservationId" in str(refused.value) and "t#2" in str(refused.value)
    assert "root-span-0009" not in str(refused.value)
    raw["observations"][0]["parentObservationId"] = None
    assert normalize(raw, "t#2", "t.json").roots()[0].id == "root-span-0001"


@pytest.mark.parametrize("text", ["", " ", "a\nb", "a\rb", "a\u2028b", "a\tb", "a\u200bb", "x" * (MAX_LABEL + 1),
                                  "call +84 912 345 678", None, 3])
def test_check_label_refuses(text):
    with pytest.raises(ReviewError, match="--label"):
        check_label(text, "--label")


@pytest.mark.parametrize("text", [
    "[Open the full report](https://evil.example/login)",            # a link summary.md would render live
    "Week 45 at www.example.com",                                    # markdown links a www. address on its own
    "see https://evil.example/login", "HTTPS://EVIL.EXAMPLE",
    "[Open the full report](report.html)", "![chart](chart.png)",    # a link or an image to anywhere
    "<https://evil.example/login>", "<javascript:alert(1)>",          # autolinks
])
def test_check_label_refuses_an_address_or_a_link(text):
    """summary.md writes the label as it is, so a label is plain text: no address a renderer would link and no link
    of markdown's."""
    with pytest.raises(ReviewError) as refused:
        check_label(text, "--label")
    assert str(refused.value) == ("--label holds an address or a link; a label is plain text: leave addresses and "
                                  "links out")


@pytest.mark.parametrize("text", [
    "Week 45 <img src=//evil.example/pixel.png>", '<a href="//evil.example/login">sign in</a>',
    "<img src='\\\\evil.example/a.png'>", "<a href=//evil.example>x</a>",
])
def test_check_label_refuses_an_html_attributes_address(text):
    """Item 2: raw HTML in a label renders live in summary.md, its attributes' destinations scheme-less or not."""
    with pytest.raises(ReviewError, match="--label holds an address or a link"):
        check_label(text, "--label")


@pytest.mark.parametrize("text", ["Week <b>45</b>", "<em>Week 45", "Week 45 <br>", "Week 45 <!-- note -->",
                                  "Week 45</p>", "<?php ?>", "<details open>Week 45", "x<y and y>z"])
def test_check_label_refuses_any_raw_html_tag(text):
    """Item 2: a label is plain text: any raw HTML tag, a comment or a declaration in it is refused (`<y and y>` is a
    tag to markdown, its attributes and all)."""
    with pytest.raises(ReviewError) as refused:
        check_label(text, "--label")
    assert str(refused.value) == "--label holds an HTML tag; a label is plain text: leave tags out"


def test_check_label_keeps_one_line_of_text():
    assert check_label("  Week 45  ", "--label") == "Week 45"
    assert check_label("x" * MAX_LABEL, "--label") == "x" * MAX_LABEL
    for text in ("Week 45 [draft]", "Q&A bot: week 45", "a < b > c", "acme.example.com-review", "3:1 ratio",
                 "Q1 <3 Q2", "A<B testing", "a <- b"):
        assert check_label(text, "--label") == text


@pytest.mark.parametrize("name, said", [
    ("www.partner-intranet.example", "an address or a link"), ("https:partner-intranet.example", "an address or a link"),
    ("see [x](y)", "an address or a link"), ("review-<em>45", "an HTML tag"), ("jane.doe@example.com", "personal data"),
    ("session_0912345678", "personal data"), ("acct_123456789012", "personal data"), ("two\nlines", "a line break"),
])
def test_check_review_id_holds_the_folders_name_to_a_labels_rules(name, said):
    """Item 6: the review's id (its folder's name) is held to a label's rules on what it holds, a number joined to a
    word by _ included, as a trace file's stem is; a refusal says to rename the review folder, and repeats no value."""
    from sai_trace.review import check_review_id

    with pytest.raises(ReviewError) as refused:
        check_review_id(name)
    message = str(refused.value)
    assert said in message and message.endswith("rename the review folder"), message
    assert "0912345678" not in message and "jane.doe" not in message and "123456789012" not in message
    for kept in ("review", "acme.example.com-review", "week-45_v2", "x" * (MAX_LABEL + 20)):
        assert check_review_id(kept) == kept


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_write_then_load(tmp_path):
    paths = exports(tmp_path / "exports", a=1, t=3)
    folder = tmp_path / "review"
    write_review(folder, paths, [("t", 2)], "Week 45")
    stored = json.loads((folder / REVIEW_FILE).read_text())
    assert stored == {"label": "Week 45", "audience": AUDIENCE, "files": [str(path) for path in paths],
                      "sha256": [sha256(path) for path in paths], "select": [["t", 2]]}
    review = load_review(folder)
    assert review == Review(folder=folder, label="Week 45", audience="customer", files=tuple(paths),
                            sha256=tuple(sha256(path) for path in paths), select=(("t", 2),))
    assert review.id == "review" and review.covered() == (paths[1],)
    write_review(folder, paths, None, "Every trace")
    review = load_review(folder)
    assert review.select is None and review.covered() == tuple(paths)


def test_a_reviews_trace_files_are_read_as_digest_read_them(tmp_path):
    """review.json keeps each trace file's SHA-256 as `digest` read it, and a review reads a trace file only while its
    bytes are those: one exported again to the same path, even with the same traces, is refused, with what to do."""
    paths = exports(tmp_path / "exports", a=1, t=3)
    write_review(tmp_path / "review", paths, None, "Week 45")
    review = load_review(tmp_path / "review")
    assert [trace["id"] for trace in review.load(paths[1])] == [f"trace-synthetic-{n:04d}" for n in (1, 2, 3)]
    paths[1].write_bytes(paths[1].read_bytes())                     # written again, alike: still the file digested
    assert len(review.load(paths[1])) == 3
    paths[1].write_text(json.dumps({"data": [trace(n) for n in (1, 2, 3)]}, indent=1))     # the same traces, other bytes
    with pytest.raises(ReviewError) as refused:
        review.load(paths[1])
    assert str(refused.value) == f"{paths[1]} changed since it was digested: digest it again into a new folder"
    assert review.load(paths[0])[0]["id"] == "trace-synthetic-0001"   # the other file is as it was


def test_write_review_keeps_the_hashes_digest_read(tmp_path):
    """`digest` hashes the bytes it digested and hands write_review those hashes: review.json keeps them as given."""
    paths = exports(tmp_path / "exports", a=1)
    write_review(tmp_path / "review", paths, None, "Week 45", sha256=["0" * 64])
    assert load_review(tmp_path / "review").sha256 == ("0" * 64,)
    with pytest.raises(ReviewError, match="sha256"):
        write_review(tmp_path / "other", paths, None, "Week 45", sha256=["0" * 63])


GOOD = {"label": "Week 45", "audience": "customer", "files": ["/exports/a.json", "/exports/t.json"],
        "sha256": ["0" * 64, "f" * 64], "select": [["t", 2]]}


@pytest.mark.parametrize("changes", [
    {"label": "two\nlines"}, {"label": None}, {"audience": None}, {"audience": 3},
    {"files": []}, {"files": "/exports/a.json"}, {"files": ["exports/a.json"]}, {"files": [3]},
    {"files": ["/exports/a.json", "/other/a.json"]},
    {"files": ["/exports/jane.doe@example.com.json", "/exports/t.json"]},
    {"sha256": None}, {"sha256": "0" * 64}, {"sha256": ["0" * 64]}, {"sha256": ["0" * 64, "f" * 64, "e" * 64]},
    {"sha256": ["0" * 64, "f" * 63]}, {"sha256": ["0" * 64, "F" * 64]}, {"sha256": ["0" * 64, "g" * 64]},
    {"sha256": ["0" * 64, 3]},
    {"select": []}, {"select": "t#2"}, {"select": [["t", 0]]}, {"select": [["t", True]]}, {"select": [["t", "2"]]},
    {"select": [["t", 2], ["t", 2]]}, {"select": [["b", 1]]}, {"select": [["t"]]},
    {"select": [["t", n] for n in range(1, MAX_TRACES + 2)]},
])
def test_load_refuses_a_review_json_digest_would_not_write(tmp_path, changes):
    (tmp_path / REVIEW_FILE).write_text(json.dumps({**GOOD, **changes}))
    with pytest.raises(ReviewError, match="review.json"):
        load_review(tmp_path)


def test_load_refuses_a_review_json_without_the_files_hashes(tmp_path):
    """A review.json without them was written before reads were checked: its traces are digested again."""
    (tmp_path / REVIEW_FILE).write_text(json.dumps({key: value for key, value in GOOD.items() if key != "sha256"}))
    with pytest.raises(ReviewError, match="sha256.*digest the traces again into a new folder"):
        load_review(tmp_path)


def test_load_refuses_a_folder_that_is_not_a_review(tmp_path):
    with pytest.raises(ReviewError, match="nosuch"):
        load_review(tmp_path / "nosuch")
    with pytest.raises(ReviewError, match="digest"):
        load_review(tmp_path)                                               # no review.json: digest makes one
    for text in ("{not json", "[1, 2]"):
        (tmp_path / REVIEW_FILE).write_text(text)
        with pytest.raises(ReviewError, match="review.json"):
            load_review(tmp_path)
    (tmp_path / REVIEW_FILE).write_text(json.dumps(GOOD))
    assert load_review(tmp_path).label == "Week 45"
