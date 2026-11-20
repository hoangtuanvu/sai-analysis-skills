"""Who a review is for, the suggestions it makes, and the summary files `report` renders."""

import copy
import hashlib
import json

import pytest
import yaml
from sai_trace.check import check
from sai_trace.report import render
from sai_trace.stacks import load_catalog
from sai_trace.stacks import snapshot as catalog_snapshot
from sai_trace.summary import documentation_links, render_summary

from tests.traces import (FINDING_F2, LABEL, REVIEW, STACKS, VALID, cli, fake_resolve, make_review_run, make_run,
                          rewrite_stacks, stack_rec, write_analysis)

WORKLOADS = {"wl-0000aaaa"}


def errors(run, **kwargs) -> list[str]:
    return [p.message for p in check(run, fake_resolve, **kwargs) if p.level == "error"]


def analysis(**changes) -> dict:
    data = copy.deepcopy(VALID)
    data["recommendations"][0].pop("nvidia")
    data.update(changes)
    return data


def suggestion(**changes) -> dict:
    item = {"id": "S1", "kind": "action", "text": "Share R1 with their team.", "reason": "It fixes the biggest cost.",
            "addresses": ["R1"]}
    item.update(changes)
    return item


@pytest.fixture
def run(tmp_path, flagged_trace):
    return make_run(tmp_path, {"flagged": flagged_trace})


def test_partner_audience_refused(run):
    write_analysis(run, analysis(audience="partner"))
    assert any("customer or internal" in m for m in errors(run))


def test_customer_needs_public_level(run):
    write_analysis(run, analysis(level="nda"))
    assert any("public" in m and "customer report" in m for m in errors(run))
    write_analysis(run, analysis(level="nda", audience="internal"))
    assert errors(run) == []


def test_audience_must_match_review_json(tmp_path, flagged_trace):
    """review.json says whom the review is for (digest writes customer), and so does the command line: the analysis
    agrees with both."""
    review = make_review_run(tmp_path, {"flagged": flagged_trace})
    path = review.review_dir / "review.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "audience": "internal"}))
    write_analysis(review.review_dir, analysis())
    assert any("review.json" in m and "internal" in m for m in errors(review.review_dir))
    assert any("this review is for internal" in m for m in errors(review.review_dir, audience="internal"))
    done = cli("check", review.review_dir)
    assert done.returncode == 1 and "audience" in done.stdout


def test_workload_note_needs_known_workload(run):
    """A workload note names one of the workloads a library call gives; without them, as on the command line, it is
    refused, and an action is the way to suggest it."""
    write_analysis(run, analysis(suggestions=[suggestion(kind="workload-note", workload="wl-99999999")]))
    assert any("wl-99999999" in m for m in errors(run, workloads=WORKLOADS))
    write_analysis(run, analysis(suggestions=[suggestion(kind="workload-note", workload="wl-0000aaaa")]))
    assert errors(run, workloads=WORKLOADS) == []
    assert any("workload list" in m and "leave them out" in m for m in errors(run))
    write_analysis(run, analysis(suggestions=[suggestion(kind="workload-note")]))
    assert any("needs a workload" in m for m in errors(run, workloads=WORKLOADS))


def test_suggestion_addresses_must_exist(run):
    write_analysis(run, analysis(suggestions=[suggestion(addresses=["F99"])]))
    assert any("F99" in m for m in errors(run))
    write_analysis(run, analysis(suggestions=[suggestion(addresses=[])]))
    assert any("addresses" in m for m in errors(run))


def test_suggestion_with_email_refused(run):
    write_analysis(run, analysis(suggestions=[suggestion(text="Write to person@example.com about R1.")]))
    assert any("email" in m for m in errors(run))


def test_suggestion_shape(run):
    cases = [suggestion(kind="task"), suggestion(id="X1"), suggestion(text=""), suggestion(reason=None),
             suggestion(due="next week"), suggestion(due="2026-02-30")]
    for case in cases:
        write_analysis(run, analysis(suggestions=[case]))
        assert errors(run), case
    write_analysis(run, analysis(suggestions=[suggestion(), suggestion()]))
    assert any("S1" in m and "twice" in m for m in errors(run))
    write_analysis(run, analysis(suggestions=[suggestion(id=f"S{i}") for i in range(1, 22)]))
    assert any("20" in m for m in errors(run))
    write_analysis(run, analysis(suggestions=[suggestion(owner="Nguyen Van An", due="2026-11-06")]))
    assert errors(run) == []


def _front(text: str) -> tuple[dict, str]:
    _, head, body = text.split("---\n", 2)
    return yaml.safe_load(head), body


def test_report_writes_summary_files(tmp_path, flagged_trace):
    review = make_review_run(tmp_path, {"flagged": flagged_trace})
    data = analysis(suggestions=[suggestion(text="Cut the {{traces[0].timing.total|s}} turn.", owner="Vu",
                                            due="2026-11-06")])
    write_analysis(review.review_dir, data)
    done = cli("report", review.review_dir)
    assert done.returncode == 0, done.stdout + done.stderr
    front, body = _front((review.review_dir / "summary.md").read_text())
    day = json.loads((review.review_dir / "digest.json").read_text())["generated"][:10]       # the digest's day
    assert front == {"title": "Trace review: Synthetic harness review", "kind": "trace-review", "date": day,
                     "runId": REVIEW}
    assert body.startswith(f"\nA review of 1 trace ({LABEL}).\n")
    for heading in ("## Summary", "## Findings", "## Recommendations", "## Suggestions", "## What the traces can't show"):
        assert heading in body, heading
    assert "{{" not in body and "Send tool results as UTF-8 text" in body and "what happens before the graph starts" in body
    summary = json.loads((review.review_dir / "summary.json").read_text())
    assert summary["schema"] == 1 and summary["runId"] == REVIEW and summary["audience"] == "customer"
    assert summary["title"] == "Synthetic harness review" and summary["level"] == "public"
    assert summary["headline"][0] == VALID["summary"][0] and "{{" not in summary["headline"][1]
    assert " s; their goal" in summary["headline"][1]
    assert summary["findings"] == [{"id": "F1", "severity": "high", "title": "Tool results are sent escaped"}]
    assert summary["recommendations"] == [{"id": "R1", "priority": "now", "effort": "S",
                                          "title": "Send tool results as UTF-8 text"}]


def test_summary_names_its_report_and_records_its_analysis_and_links(tmp_path, flagged_trace):
    """summary.md names the report beside it, or links it where a link is given. summary.json records the analysis
    it was rendered from, so no one takes it for a summary of an analysis that changed since, and the documentation
    links, which only the user can open."""
    review = make_review_run(tmp_path, {"flagged": flagged_trace})
    data = analysis()
    data["recommendations"][0]["nvidia"] = [
        {"url": "https://docs.nvidia.com/nim/x", "title": "NIM docs", "why": "fits"},
        {"url": "https://docs.nvidia.com/nim/x", "title": "NIM docs again", "why": "fits"},
        {"url": "https://github.com/NVIDIA/TensorRT-LLM", "title": "TensorRT-LLM", "why": "fits"}]
    write_analysis(review.review_dir, data)
    done = cli("report", review.review_dir)
    assert done.returncode == 0, done.stdout + done.stderr
    _, body = _front((review.review_dir / "summary.md").read_text())
    assert body.endswith("\n\nThe full report is report.html, beside this summary.\n")
    digest = json.loads((review.review_dir / "digest.json").read_text())
    linked, _ = render_summary(digest, data, LABEL, REVIEW, report_link="https://reports.example/r")
    assert linked.endswith("\n\nThe full report: [Open the report](https://reports.example/r).\n")
    summary = json.loads((review.review_dir / "summary.json").read_text())
    assert summary["analysisSha256"] == hashlib.sha256((review.review_dir / "analysis.yaml").read_bytes()).hexdigest()
    assert summary["links"] == [{"title": "NIM docs", "url": "https://docs.nvidia.com/nim/x"},
                                {"title": "TensorRT-LLM", "url": "https://github.com/NVIDIA/TensorRT-LLM"}]


def test_suggestions_json_has_filled_text(tmp_path, flagged_trace):
    """An action as the command line renders it, and a workload note, which a library call with a workload list
    renders too."""
    review = make_review_run(tmp_path, {"flagged": flagged_trace})
    write_analysis(review.review_dir, analysis(suggestions=[
        suggestion(text="Cut the {{traces[0].timing.total|s}} turn.", owner="Vu", due="2026-11-06"),
        suggestion(id="S2", kind="workload-note", workload="wl-0000aaaa", text="Escapes cost a third.")]))
    render(review.review_dir, review_id=REVIEW, batch_label=LABEL, audience="customer", workloads=WORKLOADS)
    items = json.loads((review.review_dir / "suggestions.json").read_text())
    assert items["schema"] == 1 and items["runId"] == REVIEW
    first, second = items["items"]
    assert first["kind"] == "action" and "{{" not in first["text"] and first["text"].endswith(" s turn.")
    assert first["owner"] == "Vu" and first["due"] == "2026-11-06" and "workloadId" not in first
    assert second == {"id": "S2", "kind": "workload-note", "text": "Escapes cost a third.",
                      "reason": "It fixes the biggest cost.", "addresses": ["R1"], "workloadId": "wl-0000aaaa"}


def test_no_summary_files_when_check_fails(tmp_path, flagged_trace):
    review = make_review_run(tmp_path, {"flagged": flagged_trace})
    write_analysis(review.review_dir, analysis(suggestions=[suggestion(addresses=["F99"])]))
    done = cli("report", review.review_dir)
    assert done.returncode == 1
    assert not any((review.review_dir / name).exists() for name in ("summary.md", "summary.json", "suggestions.json"))


# ---- the NVIDIA stacks the review recommends ----------------------------------------------------------------------

def stack_review(tmp_path, flagged_trace, *recs, snapshot=STACKS, **changes):
    """A review whose digest keeps `snapshot` (the synthetic catalog; None leaves it out), reported with these
    recommendations and a second finding, F2, for them to address."""
    review = make_review_run(tmp_path, {"flagged": flagged_trace})
    rewrite_stacks(review.review_dir, snapshot)
    data = analysis(**changes)
    data["findings"].append(copy.deepcopy(FINDING_F2))
    data["recommendations"] = list(recs)
    write_analysis(review.review_dir, data)
    done = cli("report", review.review_dir)
    assert done.returncode == 0, done.stdout + done.stderr
    return review


def written(review) -> tuple[dict, list[str]]:
    """summary.json, and summary.md's body by line."""
    summary = json.loads((review.review_dir / "summary.json").read_text())
    return summary, _front((review.review_dir / "summary.md").read_text())[1].splitlines()


def test_summary_json_carries_the_stacks(tmp_path, flagged_trace):
    """Each stack the review recommends once, in the order its recommendations first name it, with the recommendations
    that carry it; a recommendation no stack fits carries none, and a review where none fits has an empty list."""
    review = stack_review(tmp_path / "fits", flagged_trace, stack_rec(1, "synthetic-serving", "synthetic-router"),
                        stack_rec(2, "synthetic-router", addresses=("F2",)), stack_rec(3, addresses=("F2",)))
    summary, _ = written(review)
    assert summary["stacks"] == [
        {"id": "synthetic-serving", "name": "Synthetic Serving", "recommendations": ["R1"]},
        {"id": "synthetic-router", "name": "Synthetic Router", "recommendations": ["R1", "R2"]}]
    assert list(summary).index("stacks") < list(summary).index("analysisSha256")
    none, _ = written(stack_review(tmp_path / "none", flagged_trace, stack_rec(1), stack_rec(2, addresses=("F2",))))
    assert none["stacks"] == []


def test_summary_md_names_them(tmp_path, flagged_trace):
    """One line under the recommendations, in summary.md: the stacks' names, or that none fit."""
    review = stack_review(tmp_path / "fits", flagged_trace, stack_rec(1, "synthetic-serving", "synthetic-router"),
                        stack_rec(2, "synthetic-router", addresses=("F2",)), stack_rec(3, addresses=("F2",)))
    _, body = written(review)
    end = body.index("## Suggestions")
    assert body[end - 3:end] == ["", "NVIDIA stacks recommended: Synthetic Serving, Synthetic Router", ""]
    assert body.index("## Recommendations") < body.index("| R3 | now | S | Fix number 3 | F2 |") < end - 3
    _, none = written(stack_review(tmp_path / "none", flagged_trace, stack_rec(1), stack_rec(2, addresses=("F2",))))
    assert "NVIDIA stacks recommended: none fit" in none and sum(line.startswith("NVIDIA stacks") for line in none) == 1


STACK_DOCS = [{"title": "Synthetic Serving documentation", "url": "https://docs.nvidia.com/synthetic/serving"},
              {"title": "Synthetic Router README", "url": "https://github.com/ai-dynamo/synthetic-router"}]


def test_summary_links_list_each_recommended_stacks_documentation(tmp_path, flagged_trace):
    """The report links each stack it names to the stack's documentation, beside the run's own claim of how the stack
    carries the fix: a claim no check can judge, so the user opens the page before sharing, as for every documentation
    link. So summary.json's links hold each such page, once, in the order the stacks are first named and after the
    pointers the run wrote; a recommendation no stack fits adds none."""
    pointed = stack_rec(1, "synthetic-serving", "synthetic-router")
    pointed["nvidia"] = [{"url": "https://docs.nvidia.com/nim/x", "title": "NIM docs", "why": "fits"}]
    review = stack_review(tmp_path / "fits", flagged_trace, pointed, stack_rec(2, "synthetic-router", addresses=("F2",)),
                        stack_rec(3, addresses=("F2",)))              # R2 shares R1's router, R3 names none
    summary, _ = written(review)
    assert summary["links"] == [{"title": "NIM docs", "url": "https://docs.nvidia.com/nim/x"}, *STACK_DOCS]
    none, _ = written(stack_review(tmp_path / "none", flagged_trace, stack_rec(1), stack_rec(2, addresses=("F2",))))
    assert none["links"] == []                                       # a `none` adds nothing


def test_a_stacks_page_the_run_also_points_to_is_listed_once(tmp_path, flagged_trace):
    """A page is one link, by its address, under the first title it has: the run's pointer comes first."""
    rec = stack_rec(1, "synthetic-serving")
    rec["nvidia"] = [{"url": STACK_DOCS[0]["url"], "title": "The run's title for it", "why": "fits"}]
    summary, _ = written(stack_review(tmp_path, flagged_trace, rec))
    assert summary["links"] == [{"title": "The run's title for it", "url": STACK_DOCS[0]["url"]}]


def test_the_links_stay_within_100_with_the_stacks_in(tmp_path):
    """summary.json lists at most 100 links, so the stacks' pages join a list that is cut there."""
    fits = [{"entry": {"id": f"s{n}", "doc": f"https://docs.nvidia.com/x/{n}", "doc_title": f"Page {n}"},
             "recommendations": ["R1"]} for n in range(150)]
    links = documentation_links({"recommendations": [{"id": "R1", "nvidia": [
        {"url": "https://docs.nvidia.com/nim/x", "title": "NIM docs"}]}]}, {"fits": fits})
    assert len(links) == 100 and links[0]["title"] == "NIM docs" and links[1] == {
        "title": "Page 0", "url": "https://docs.nvidia.com/x/0"}


def test_a_summary_of_a_digest_made_before_the_catalog_has_no_stacks(tmp_path, flagged_trace):
    """Review Focus 1: no snapshot, no stacks key, no line and no stack pages among the links, as before, even where
    the analysis names a stack."""
    plain = stack_rec(1)
    plain.pop("stack"), plain.pop("stack_why")
    for number, rec in enumerate((plain, stack_rec(1, "synthetic-serving")), 1):
        summary, body = written(stack_review(tmp_path / str(number), flagged_trace, rec, snapshot=None))
        assert "stacks" not in summary and not any("NVIDIA stacks" in line for line in body)
        assert summary["links"] == []


def test_a_hidden_label_is_hidden_in_a_stack_name(tmp_path, flagged_trace):
    """Every label the review hides is hidden in summary.md and summary.json, a stack's name too: here the catalog's
    name for the stack holds a word the review hides."""
    named = copy.deepcopy(STACKS)
    named["entries"][0]["name"] = "Synthetic lookup Serving"
    named["entries"][0]["doc_title"] = "Synthetic lookup Serving documentation"
    review = stack_review(tmp_path, flagged_trace, stack_rec(1, "synthetic-serving"), snapshot=named,
                        agent={"hide": ["lookup"]})
    summary, body = written(review)
    first = summary["stacks"][0]
    assert first["name"] == "Synthetic {hidden} Serving" and first["id"] == "synthetic-serving"
    assert "NVIDIA stacks recommended: Synthetic {hidden} Serving" in body
    assert summary["links"] == [{"title": "Synthetic {hidden} Serving documentation", "url": STACK_DOCS[0]["url"]}]


def test_every_stack_of_the_shipped_catalog_is_named_in_the_summary(tmp_path, flagged_trace):
    """The catalog's names pass the summary's gates (personal data, addresses) too, as the report's do, and the summary
    lists each once: here the digest keeps the shipped catalog, and a recommendation names each entry."""
    entries = load_catalog().entries
    review = make_review_run(tmp_path, {"flagged": flagged_trace})
    data = analysis()
    data["recommendations"] = [stack_rec(number, entry.id) for number, entry in enumerate(entries, 1)]
    write_analysis(review.review_dir, data)
    done = cli("report", review.review_dir)
    assert done.returncode == 0, done.stdout + done.stderr
    summary, body = written(review)
    assert [item["id"] for item in summary["stacks"]] == [entry.id for entry in entries]
    assert [item["name"] for item in summary["stacks"]] == [entry.name for entry in entries]
    assert f"NVIDIA stacks recommended: {', '.join(entry.name for entry in entries)}" in body
    pages: dict[str, str] = {}                                       # each page once: several entries share one
    for item in catalog_snapshot(load_catalog())["entries"]:
        pages.setdefault(item["doc"], item["doc_title"])
    assert summary["links"] == [{"title": title, "url": url} for url, title in pages.items()]
    assert 0 < len(summary["links"]) <= 100
