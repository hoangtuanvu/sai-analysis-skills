"""The best-practice rulebook (practices.yaml) a trace review holds an agent's harness up to: every rule cited from
sources that say what it says, each with its quote and how the research read its page; every engine check named; every
threshold credited to the source that gives it, or marked as ours; and a command that lists the rules without quoting
them. Rules and sources are public material: no trace is involved here."""

import json
import re
import subprocess
from collections import Counter
from pathlib import Path

import pytest
import yaml

from sai_trace.check import doc_url
from sai_trace.practices import SURFACES, load_rulebook, rule_urls, snapshot
from tests.traces import CLI

RETRIEVED = "2026-10-31"
NOT_VISIBLE = "not visible in traces"
RULE_FIELDS = {"id", "surface", "title", "practice", "why", "scope", "observe", "kind", "test", "criterion",
               "threshold", "threshold_source", "sources", "nvidia"}
SOURCE_FIELDS = {"title", "publisher", "url", "date", "retrieved", "quote", "read"}
READ_AS = {"page", "summary"}
# The research catalog's "Verify manually" item 19: these pages were read through a summarizing fetch, not as raw page
# text. The Gemini pages, which it doesn't classify, count with them.
SUMMARY_READ = {
    "https://www.anthropic.com/engineering/writing-tools-for-agents",
    "https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents",
    "https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus",
    "https://developers.openai.com/api/docs/guides/function-calling",
    "https://code.claude.com/docs/en/skills",
    "https://ai.google.dev/gemini-api/docs/generate-content/function-calling",
    "https://ai.google.dev/gemini-api/docs/function-calling",
}
# The catalog's practices left out: their only support is a search extract or inference, or (SP-06) their one quote
# doesn't carry them. The catalog has 65 practices.
LEFT_OUT = {"TD-03", "TD-12", "TR-05", "TR-07", "TR-08", "SP-03", "SP-04", "SP-06", "SP-09", "CX-04", "MC-01", "MC-02",
            "MC-03", "MC-04", "MC-07", "MC-08", "SF-01", "SF-02", "SF-05", "SF-06", "SF-07", "SF-09"}
CATALOG_PRACTICES = 65
# Judged by the run, not measured: candidates, and advice that is permissive or names nothing to measure.
JUDGED = ("TD-04", "TD-06", "TD-07", "TD-10", "TD-11", "SK-03", "CX-05", "SF-03")
KIND_COUNTS = {"mechanical": 20, "both": 8, "judgment": 15}


@pytest.fixture(scope="module")
def rulebook():
    return load_rulebook()


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([*CLI, *args], capture_output=True, text=True, timeout=120, check=False)


def listed(stdout: str) -> dict[str, tuple[str, str, str, str, list[str]]]:
    """The rows `practices` prints, id → (kind, scope, title, practice, the source lines under the row)."""
    rows: dict[str, tuple[str, str, str, str, list[str]]] = {}
    for line in stdout.splitlines():
        if " | " in line and not line.startswith(" "):
            rule_id, kind, scope, title, practice = line.split(" | ", 4)
            rows[rule_id] = (kind, scope, title, practice, [])
        elif line.startswith("    ") and rows and not line.startswith(("    how to judge: ", "    candidate")):
            rows[next(reversed(rows))][4].append(line)
    for rule_id, row in rows.items():
        assert row[4], f"no source lines under {rule_id}"
    return rows


def source_lines(rule) -> list[str]:
    """A rule's sources as `practices` lists them: one line each with publisher, title and URL, each page once, never
    the quote."""
    return list(dict.fromkeys(f"    {source.publisher}, {source.title}, {source.url}" for source in rule.sources))


def synthetic_rule(**changes) -> dict:
    """A rule that loads, for the loader's refusals: each test breaks one field of it."""
    rule = {"id": "TD-99", "surface": "TD", "title": "A synthetic rule", "practice": "Do the synthetic thing.",
            "why": "A synthetic page says so.", "scope": "all", "observe": "input.tools", "kind": "mechanical",
            "test": "td_synthetic_check", "criterion": "A synthetic tool with fewer than 3 parts is a gap.",
            "threshold": {"parts": 3}, "threshold_source": "Example",
            "sources": [{"title": "A synthetic page", "publisher": "Example", "url": "https://example.com/page",
                         "date": "living doc", "retrieved": RETRIEVED, "read": "page",
                         "quote": "Give every tool 3 parts."}],
            "nvidia": [{"title": "NIM", "url": "https://docs.nvidia.com/nim/", "why": "Serves the model."}]}
    rule.update(changes)
    return rule


def write_rulebook(tmp_path: Path, *rules: dict) -> Path:
    path = tmp_path / "practices.yaml"
    path.write_text(yaml.safe_dump({"version": RETRIEVED, "rules": list(rules)}, allow_unicode=True), encoding="utf-8")
    return path


def test_rulebook_loads_with_version_2026_10_31(rulebook):
    assert rulebook.version == "2026-10-31"
    assert SURFACES == {"TD": "Tool definitions", "TR": "Tool results", "SK": "Skills", "SP": "System prompt",
                        "CX": "Context", "MC": "Model configuration", "SF": "Safety"}
    assert {rule.surface for rule in rulebook.rules} == set(SURFACES)


def test_snapshot_is_json_ready_and_rule_urls_cover_every_source(rulebook):
    shot = snapshot(rulebook)
    assert json.loads(json.dumps(shot)) == shot
    assert shot["version"] == rulebook.version
    assert [rule["id"] for rule in shot["rules"]] == [rule.id for rule in rulebook.rules]
    for rule in shot["rules"]:
        assert set(rule) == RULE_FIELDS
        assert all(set(source) == SOURCE_FIELDS for source in rule["sources"])
    assert rule_urls(rulebook) == {source.url for rule in rulebook.rules for source in rule.sources}


def test_ids_are_unique_and_match_their_surface(rulebook):
    ids = [rule.id for rule in rulebook.rules]
    assert len(ids) == len(set(ids))
    for rule in rulebook.rules:
        assert re.fullmatch(r"[A-Z]{2}-\d{2}", rule.id), rule.id
        assert rule.surface in SURFACES and rule.id.startswith(f"{rule.surface}-"), rule.id


def test_practices_without_support_stay_out(rulebook):
    ids = {rule.id for rule in rulebook.rules}
    assert not ids & LEFT_OUT
    assert len(ids) + len(LEFT_OUT) == CATALOG_PRACTICES


def test_every_source_is_https_dated_retrieved_and_quoted(rulebook):
    for rule in rulebook.rules:
        assert rule.sources, f"{rule.id} has no source"
        for source in rule.sources:
            where = f"{rule.id} {source.url}"
            assert source.url.startswith("https://") and not re.search(r"\s", source.url), where
            assert source.title.strip() and source.publisher.strip() and source.date.strip(), where
            assert source.retrieved == RETRIEVED, where
            assert 1 <= len(source.quote.split()) <= 25, where


def test_every_source_says_how_its_page_was_read(rulebook):
    for rule in rulebook.rules:
        for source in rule.sources:
            assert source.read in READ_AS, f"{rule.id} {source.url}"
            assert (source.read == "summary") == (source.url in SUMMARY_READ), f"{rule.id} {source.url}"


def test_quotes_are_one_passage_cut_only_at_its_ends(rulebook):
    for rule in rulebook.rules:
        for source in rule.sources:
            inner = source.quote.strip("…")
            assert "…" not in inner and "..." not in inner, f"{rule.id} joins passages: {source.quote}"


def test_mechanical_rules_name_a_test_and_a_criterion(rulebook):
    checked = [rule for rule in rulebook.rules if rule.kind in ("mechanical", "both")]
    assert checked and len({rule.test for rule in checked}) == len(checked)
    for rule in rulebook.rules:
        assert rule.kind in ("mechanical", "judgment", "both"), rule.id
        if rule.kind == "judgment":
            assert (rule.test, rule.criterion, rule.threshold, rule.threshold_source) == (None,) * 4, rule.id
            continue
        assert re.fullmatch(rf"{rule.surface.lower()}(?:_[a-z0-9]+)+", rule.test or ""), rule.id
        assert rule.criterion and rule.criterion.endswith("."), rule.id
        assert rule.observe != NOT_VISIBLE, f"{rule.id}: an engine check needs something the traces show"


def test_candidates_and_permissive_advice_are_judged_not_measured(rulebook):
    """Where a measure would find only candidates (a constant argument, two tools always called in turn, a tool name's
    prefix), or the advice is permissive or names nothing to measure (examples for complex tools, clearing old results,
    a small skill catalog, validating results), the run judges the rule and the engine calls nothing a gap."""
    rules = {rule.id: rule for rule in rulebook.rules}
    assert {rule_id: rules[rule_id].kind for rule_id in JUDGED} == dict.fromkeys(JUDGED, "judgment")


def test_kinds_count_as_the_review_settled(rulebook):
    assert Counter(rule.kind for rule in rulebook.rules) == KIND_COUNTS


def test_the_reviews_rulings_on_single_rules_hold(rulebook):
    rules = {rule.id: rule for rule in rulebook.rules}
    broken = [ruling for ruling, holds in [
        ("CX-09's threshold is ours: Anthropic gives a typical size", rules["CX-09"].threshold_source == "reviewer-set"),
        ("CX-03 has no NVIDIA pointer: Dynamo's caveat is about another approach", rules["CX-03"].nvidia == ()),
        ("SK-05 measures only the table of contents", not re.search(r"head|offset|partial", rules["SK-05"].criterion)),
        ("SP-08 carries its verdict as its own quote",
         any(source.quote.strip("…").startswith("kills your cache hit rate") for source in rules["SP-08"].sources)),
        ("TD-11 is judged: a parameter named reasoning may ask for the explanation the rule advises (P17)",
         rules["TD-11"].kind == "judgment"
         and "thinking, thoughts, reasoning or chain_of_thought" in rules["TD-11"].observe),
        ("SP-08's criterion counts what its check does: a date and time or a time to the second that a label says is "
         "now, or a time that changes between calls (P34)",
         all(words in rules["SP-08"].criterion for words in ("a date and time", "to the second", "a label says is now",
                                                             "changes between"))),
        ("SF-04's criterion takes an approval before the call or first inside it, of a tool its definition marks (P34)",
         "before it or first inside it" in rules["SF-04"].criterion
         and "marked as one in its definition" in rules["SF-04"].criterion),
        ("TR-02's criterion is its check's gap: nothing beside the cut marker hints at a way on, nor names one anywhere "
         "(P34)", "beside its cut marker" in rules["TR-02"].criterion and "explicitly" in rules["TR-02"].criterion),
        ("TR-01's 25,000 tokens is Claude Code's default, and its criterion says so (M2)",
         "25,000 tokens (Claude Code's default limit)" in rules["TR-01"].criterion),
        ("TD-09's why attributes nothing its sources don't quote (M6)",
         not re.search(r"\balways\b|critical tools|Anthropic", rules["TD-09"].why)),
        ("CX-05 keeps a dropped web page's URL, as its source's example does, not any content's (M6)",
         "web page" in rules["CX-05"].practice and "any content" not in rules["CX-05"].practice),
        ("TD-05's criterion counts the tools at the start of a turn, deferred ones not (M6)",
         "at the start of a turn" in rules["TD-05"].criterion
         and "deferred tools aren't counted" in rules["TD-05"].criterion),
        ("SK-07's criterion is what its check measures, a cut activation result, not content lost at a compaction (M4)",
         "compaction" not in rules["SK-07"].criterion and "truncated-tool-output" in rules["SK-07"].criterion),
        ("TD-02 names only its source's example, user (I4)",
         "whose whole name is user, is a gap" in rules["TD-02"].criterion
         and not re.search(r"\bdata\b|\binput\b(?!\.tools)", rules["TD-02"].criterion)),
    ] if not holds]
    assert not broken


# A publisher as a rule's `why` names it: by its name, or by its product's (Claude Code is Anthropic's, Gemini Google's).
PUBLISHER_NAMES = {"Anthropic": ("Anthropic", "Claude Code"), "OpenAI": ("OpenAI",), "Google": ("Google", "Gemini"),
                   "MCP": ("MCP",), "Manus": ("Manus",), "Agent Skills": ("Agent Skills",)}


def test_a_rules_why_names_only_its_sources_publishers(rulebook):
    """M6: a rule's why says no more than its sources, so it names no publisher none of its sources is from."""
    assert {source.publisher for rule in rulebook.rules for source in rule.sources} == set(PUBLISHER_NAMES)
    for rule in rulebook.rules:
        mine = {source.publisher for source in rule.sources}
        named = {publisher for publisher, names in PUBLISHER_NAMES.items()
                 if any(re.search(rf"\b{re.escape(name)}\b", rule.why) for name in names)}
        assert named <= mine, f"{rule.id}'s why names {sorted(named - mine)}, none of its sources"


def test_thresholds_name_their_source_or_say_reviewer_set(rulebook):
    assert any(rule.threshold for rule in rulebook.rules)
    for rule in rulebook.rules:
        if rule.threshold is None:
            assert rule.threshold_source is None, rule.id
            continue
        publishers = {source.publisher for source in rule.sources}
        assert rule.threshold_source == "reviewer-set" or rule.threshold_source in publishers, rule.id
        for name, value in rule.threshold.items():
            forms = {f"{value:,}", str(value)}
            assert any(form in rule.criterion for form in forms), f"{rule.id}: the criterion doesn't say {name} {value}"
            if rule.threshold_source != "reviewer-set":
                quotes = [s.quote for s in rule.sources if s.publisher == rule.threshold_source]
                assert any(form in quote for quote in quotes for form in forms), (
                    f"{rule.id}: no {rule.threshold_source} quote gives {value}")


def test_nvidia_pointers_pass_doc_url(rulebook):
    pointers = [(rule.id, pointer) for rule in rulebook.rules for pointer in rule.nvidia]
    assert pointers
    for rule_id, pointer in pointers:
        assert doc_url(pointer["url"]), f"{rule_id}: {pointer['url']}"
        assert pointer["title"].strip() and pointer["why"].strip(), rule_id


def test_load_refuses_a_rule_without_a_source(tmp_path):
    assert load_rulebook(write_rulebook(tmp_path, synthetic_rule())).rules[0].id == "TD-99"
    unsourced = synthetic_rule()
    del unsourced["sources"]
    for rule in (unsourced, synthetic_rule(sources=[]), synthetic_rule(sources=None)):
        with pytest.raises(ValueError, match=r"TD-99 sources"):
            load_rulebook(write_rulebook(tmp_path, rule))


SOURCE = synthetic_rule()["sources"][0]


@pytest.mark.parametrize(("changes", "where"), [
    ({"id": "TD-1"}, "TD-1 id"),
    ({"surface": "TR"}, "TD-99 surface"),
    ({"scope": "everywhere"}, "TD-99 scope"),
    ({"kind": "manual"}, "TD-99 kind"),
    ({"test": "tr_synthetic_check"}, "TD-99 test"),
    ({"criterion": None}, "TD-99 criterion"),
    ({"observe": NOT_VISIBLE}, "TD-99 observe"),
    ({"threshold": {"parts": "three"}}, "TD-99 threshold"),
    ({"threshold_source": "Elsewhere"}, "TD-99 threshold_source"),
    ({"kind": "judgment"}, "TD-99 test"),
    ({"sources": [{**SOURCE, "url": "http://example.com/page"}]}, "TD-99 sources[0].url"),
    ({"sources": [{**SOURCE, "retrieved": "2026-10"}]}, "TD-99 sources[0].retrieved"),
    ({"sources": [{**SOURCE, "quote": " ".join(["word"] * 26)}]}, "TD-99 sources[0].quote"),
    ({"sources": [{key: value for key, value in SOURCE.items() if key != "read"}]}, "TD-99 sources[0].read"),
    ({"sources": [{**SOURCE, "read": "skimmed"}]}, "TD-99 sources[0].read"),
    ({"sources": [{**SOURCE, "page": 3}]}, "TD-99 sources[0].page"),
    ({"nvidia": [{"title": "Elsewhere", "url": "https://example.com/nim", "why": "No."}]}, "TD-99 nvidia[0].url"),
    ({"thresold": 3}, "TD-99 thresold"),
])
def test_load_names_the_rule_and_field_it_refuses(tmp_path, changes, where):
    with pytest.raises(ValueError, match=rf"{re.escape(where)}\b"):
        load_rulebook(write_rulebook(tmp_path, synthetic_rule(**changes)))


def test_load_refuses_a_duplicate_id(tmp_path):
    with pytest.raises(ValueError, match=r"TD-99 id"):
        load_rulebook(write_rulebook(tmp_path, synthetic_rule(), synthetic_rule(test="td_other_check")))


def test_cli_practices_lists_judgment_rules(rulebook):
    bare = run("practices", "--judgment")
    assert bare.returncode == 0, bare.stderr
    rows = listed(bare.stdout)
    judged = {rule.id: rule for rule in rulebook.rules if rule.kind != "mechanical"}
    assert judged and set(rows) == set(judged)
    for rule_id, (kind, scope, title, practice, sources) in rows.items():
        rule = judged[rule_id]
        assert kind in ("judgment", "both") and kind == rule.kind, rule_id
        assert (scope, title, practice, sources) == (rule.scope, rule.title, rule.practice, source_lines(rule)), rule_id


def test_cli_practices_shows_scope_and_sources_but_never_a_quote(rulebook):
    done = run("practices")
    assert done.returncode == 0, done.stderr
    assert done.stdout == "".join(f"{rule.id} | {rule.kind} | {rule.scope} | {rule.title} | {rule.practice}\n"
                                  + "".join(f"{line}\n" for line in source_lines(rule)) for rule in rulebook.rules)
    for rule in rulebook.rules:
        for source in rule.sources:
            assert source.quote.strip("…") not in done.stdout, f"{rule.id} prints a quote"


def test_cli_practices_filters_by_surface(rulebook):
    done = run("practices", "--surface", "SK")
    assert done.returncode == 0, done.stderr
    assert set(listed(done.stdout)) == {rule.id for rule in rulebook.rules if rule.surface == "SK"}
    assert run("practices", "--surface", "XX").returncode == 2
