"""The report's "Against best practice" section and the counts the summary carries: the scorecard after Inside the agent
(gaps, then met, a line of counts per surface, the sources each row links, what the traces can't show), the labels a
review hides, and a digest that predates the checks. Synthetic traces only: the digests are the engine's own, of the
synthetic agent."""

import copy
import json
import re
from collections import Counter
from html.parser import HTMLParser

from markupsafe import escape
from sai_trace.practices import SURFACES, load_rulebook, snapshot_urls
from sai_trace import report
from sai_trace.report import _visible_text, render
from sai_trace.summary import counts_text, practices_summary, render_summary

from tests.traces import AGENT_VALID, LABEL, REVIEW, UNJUDGED_NOTE, fake_resolve, make_agent_run, write_analysis

RULES = {rule.id: rule for rule in load_rulebook().rules}
HIDE = re.compile(r"(?<![A-Za-z0-9])(?:kb|lookup)(?![A-Za-z0-9])")
SOURCE = RULES["TD-01"].sources[0].url                      # a page the rulebook vets
OUTSIDE = 'target="_blank" rel="noopener noreferrer"'       # how the report opens a link to a page outside it


def link(url: str, text: str) -> str:
    """An outside link as the report writes it."""
    return f'<a href="{url}" {OUTSIDE}>{text}</a>'


def judged() -> dict:
    """The agent review with the run's judgments of the rulebook: a judgment gap with its evidence and a note, a met,
    and a not-seen with a note; a both rule the run reads another way than the engine does, each way (TD-01 is measured
    a gap here, SP-02 met); and a note on a mechanical rule, whose measure stands. write_analysis judges the rest."""
    data = copy.deepcopy(AGENT_VALID)
    data["practices"] = [
        {"id": "TD-06", "status": "gap", "note": f"Two tools read the same store; see [the guide]({SOURCE}).",
         "evidence": [{"trace": "agent", "observation": "gen-client-0001",
                       "note": "kb search and web search overlap"}]},
        {"id": "SP-01", "status": "met", "note": "Role, tools and limits are each said once."},
        {"id": "CX-07", "status": "not-seen", "note": "No notes file is written in these traces."},
        {"id": "TD-01", "status": "met", "note": "Short, but each says enough."},
        {"id": "SP-02", "status": "gap", "evidence": [{"trace": "agent", "observation": "gen-client-0001"}]},
        {"id": "TR-01", "note": "Results over 20,000 characters are cut by the harness."},
    ]
    return data


def digest_of(run) -> dict:
    return json.loads((run / "digest.json").read_text())


def rendered(run, **kwargs) -> str:
    return render(run, resolve=fake_resolve, **kwargs).read_text()


def scorecard(page: str) -> str:
    return re.search(r'<section id="practices">.*?</section>', page, re.DOTALL).group(0)


def row_of(part: str, title: str) -> str:
    """The table row of the rule with this title (as the page escapes it)."""
    return re.search(rf"<tr>(?:(?!</tr>).)*?{re.escape(str(escape(title)))}.*?</tr>", part, re.DOTALL).group(0)


def flat(html: str) -> str:
    """What a reader sees of some markup, on one line."""
    return " ".join(_visible_text(html).split())


def gaps_of(count: int) -> str:
    """How the counts say it: 1 gap, 2 gaps (and 0 gaps)."""
    return f"{count} {'gap' if count == 1 else 'gaps'}"


def engine_counts(digest: dict) -> dict[str, Counter]:
    """Each surface's statuses as the engine measured them, a rule the run never judged counting as not seen."""
    measured = {result["id"]: result["status"] for result in digest["practices"]["results"]}
    found: dict[str, Counter] = {}
    for rule in digest["practices"]["rules"]:
        found.setdefault(rule["surface"], Counter())[measured.get(rule["id"], "not-seen")] += 1
    return found


# ---- the section -------------------------------------------------------------------------------------------------

def test_report_shows_the_scorecard_after_inside_the_agent(tmp_path):
    run = make_agent_run(tmp_path)
    digest = digest_of(run)
    page = rendered(run)
    assert page.index('id="agent"') < page.index('id="practices"') < page.index('id="time"')
    part = scorecard(page)
    assert "<h2>Against best practice</h2>" in part
    assert re.search(rf"</h2>\s*<p[^>]*>Best practice as of {digest['practices']['version']}</p>", part)

    for surface, counts in engine_counts(digest).items():             # a line of counts under each surface's name
        line = f"{gaps_of(counts['gap'])}, {counts['met']} met, {counts['not-seen']} not seen in the traces."
        assert re.search(rf"<h3>{SURFACES[surface]}</h3>\s*<p[^>]*>{re.escape(line)}</p>", part), surface

    # Each table lists its gaps, then its met; one of them holds both, so the order is the table's choice.
    orders = [re.findall(r'class="pill (gap|met)"', table) for table in part.split("<table")[1:]]
    assert all(order == sorted(order, key=("gap", "met").index) for order in orders)
    assert any(set(order) == {"gap", "met"} for order in orders)

    # What was seen: each trace whose own status is the row's, with its measured line and its evidence spans.
    gap = next(r for r in digest["traces"][0]["practices"] if r["id"] == "TD-01")
    assert gap["status"] == "gap"
    row = flat(row_of(part, RULES["TD-01"].title))
    assert gap["measured"]["summary"] in row
    assert gap["evidence"][0]["observation"] in row and gap["evidence"][0]["detail"] in row
    assert flat(RULES["TD-01"].criterion) in row and "threshold: Anthropic" in row   # a source's threshold is credited
    assert "threshold set by this review, not by the sources" in flat(part)         # and a reviewer-set one is ours
    assert "{{" not in page


def test_report_links_only_rulebook_sources_in_the_scorecard(tmp_path):
    run = make_agent_run(tmp_path, judged())
    digest = digest_of(run)
    part = scorecard(rendered(run))
    hrefs = set(re.findall(r'href="([^"]*)"', part))
    assert hrefs and hrefs <= snapshot_urls(digest["practices"])        # nothing in it links anywhere else
    assert SOURCE in hrefs

    row = row_of(part, RULES["TD-01"].title)
    sources = RULES["TD-01"].sources
    for source in sources:                                              # publisher and title, linked
        assert link(source.url, f"{source.publisher}, {source.title}") in row
    assert row.count(f"{sources[0].publisher}, {sources[0].title}") == 1      # two quotes of one page: one source
    assert "<a " not in row.split("</td>")[1]                           # the evidence spans are text, never links
    text = flat(part)
    assert not any(source["quote"] in text for r in digest["practices"]["rules"] for source in r["sources"])


def test_hidden_labels_in_tool_names_are_hidden_in_the_scorecard(tmp_path):
    (tmp_path / "shown").mkdir()
    shown = flat(scorecard(rendered(make_agent_run(tmp_path / "shown"))))
    assert HIDE.search(shown)                                           # it names these tools: the rest holds
    data = copy.deepcopy(AGENT_VALID)
    data["agent"]["hide"] = ["kb", "lookup"]
    data["practices"] = [{"id": "TD-06", "status": "gap", "note": "The kb tools and lookup overlap.",
                          "evidence": [{"trace": "agent", "observation": "gen-client-0001",
                                        "note": "kb and lookup both read the store"}]}]
    (tmp_path / "hidden").mkdir()
    page = rendered(make_agent_run(tmp_path / "hidden", data))
    text = flat(scorecard(page))
    assert not HIDE.search(text) and not HIDE.search(flat(page))
    assert "mcp__{hidden}__search: 1 sentence" in text and "{hidden}: 1 sentence" in text     # the engine's evidence
    assert "The {hidden} tools and {hidden} overlap." in text and "{hidden} and {hidden} both read" in text  # the run's


def test_report_without_results_says_it_predates(tmp_path):
    run = make_agent_run(tmp_path)
    digest = digest_of(run)
    digest.pop("practices")                                             # a digest made before the checks
    for trace in digest["traces"]:
        trace.pop("practices")
    (run / "digest.json").write_text(json.dumps(digest))
    write_analysis(run, AGENT_VALID)                                    # no rulebook: no practices block to fill
    page = rendered(run, review_id=REVIEW, batch_label=LABEL, audience="customer")
    part = scorecard(page)
    assert "<h2>Against best practice</h2>" in part and "This review predates the best-practice checks." in part
    assert "<table" not in part and "Best practice as of" not in page
    assert page.index('id="agent"') < page.index('id="practices"') < page.index('id="time"')
    assert "practices" not in json.loads((run / "summary.json").read_text())
    assert "Best practice (as of" not in (run / "summary.md").read_text()


# ---- the run's judgment, and what the traces can't show -----------------------------------------------------------

def test_a_judgment_rule_shows_the_runs_evidence_and_note(tmp_path):
    part = scorecard(rendered(make_agent_run(tmp_path, judged())))
    row = row_of(part, RULES["TD-06"].title)
    text = flat(row)
    assert 'class="pill gap"' in row and "TD-06" in text
    assert "gen-client-0001" in text and "kb search and web search overlap" in text      # the run's evidence
    assert "Two tools read the same store; see" in text                                   # and its note, with its link
    assert link(SOURCE, "the guide") in row
    assert "threshold" not in text                                                       # a judgment rule has none
    # A both rule is a gap where either says so: TD-01 measured a gap and the run says met, SP-02 the other way round.
    assert 'class="pill gap"' in row_of(part, RULES["TD-01"].title)
    assert 'class="pill gap"' in row_of(part, RULES["SP-02"].title)
    # A mechanical rule keeps its measure, and the run's note shows beside it.
    row = row_of(part, RULES["TR-01"].title)
    assert 'class="pill met"' in row and "Results over 20,000 characters are cut by the harness." in flat(row)


def unseen_items(part: str) -> list[str]:
    """The items under "What the traces can't show", as a reader sees each."""
    shown = re.search(r"<h3>What the traces can't show</h3>\s*<ul>(.*?)</ul>", part, re.DOTALL).group(1)
    return [flat(item) for item in re.findall(r"<li>(.*?)</li>", shown, re.DOTALL)]


def test_what_the_traces_cant_show_lists_each_not_seen_rule_with_its_reason(tmp_path):
    run = make_agent_run(tmp_path, judged())
    digest = digest_of(run)
    part = scorecard(rendered(run))
    items = unseen_items(part)

    def item(title: str) -> str:
        return next(text for text in items if text.startswith(title))

    engine = next(r for r in digest["traces"][0]["practices"] if r["id"] == "TD-08")
    assert engine["status"] == "not-seen" and engine["measured"]["summary"].startswith("not applicable:")
    assert engine["measured"]["summary"] in item(RULES["TD-08"].title)                  # the engine's own reason
    assert "not visible in traces" in item(RULES["TD-13"].title)                         # a rule no trace can show
    assert "not applicable: no Claude model" in item(RULES["TD-11"].title)               # a platform no trace shows
    assert "No notes file is written in these traces." in item(RULES["CX-07"].title)    # the run's own reason
    assert not any(text.startswith((RULES["TD-06"].title, RULES["TR-01"].title)) for text in items)   # in its table


def test_every_rule_the_traces_cant_show_says_why(tmp_path):
    """I2 (ruling P33): each rule under "What the traces can't show" says why: the engine's own summary, the platform no
    trace shows, a rule no trace shows at all, or the run's note, which check requires on a not-seen it judges. check
    refuses an analysis that leaves out a judgment rule the traces can show (P34); were one left out, the report would
    still say why: not judged in this review."""
    run = make_agent_run(tmp_path, judged())
    items = unseen_items(scorecard(rendered(run)))
    assert items and all(re.fullmatch(r".+? [A-Z]{2}-\d{2} — \S.*", item) for item in items), items
    assert next(item for item in items if item.startswith(RULES["TD-04"].title)).endswith(f"TD-04 — {UNJUDGED_NOTE}")
    digest = digest_of(run)
    unseen = report._practices_context(digest, AGENT_VALID, practices_summary(digest, AGENT_VALID))["unseen"]
    assert next(item for item in unseen if item["id"] == "TD-04")["reason"] == "not judged in this review"


def test_summary_json_counts_practices(tmp_path):
    run = make_agent_run(tmp_path, judged())
    render(run, resolve=fake_resolve, review_id=REVIEW, batch_label=LABEL, audience="customer")
    digest = digest_of(run)
    summary = json.loads((run / "summary.json").read_text())
    assert set(summary) == {"schema", "runId", "title", "audience", "level", "headline", "findings", "recommendations",
                            "links", "stacks", "practices", "analysisSha256"}
    found = summary["practices"]
    rules = found["rules"]
    assert list(found) == ["version", "checked", "gaps", "met", "notSeen", "rules"]
    assert found["version"] == digest["practices"]["version"]
    assert list(rules) == [rule["id"] for rule in digest["practices"]["rules"]]    # every rule, in the rulebook's order
    tally = Counter(rules.values())
    assert (found["gaps"], found["met"], found["notSeen"]) == (tally["gap"], tally["met"], tally["not-seen"])
    assert found["gaps"] + found["met"] + found["notSeen"] == len(digest["practices"]["rules"])
    assert found["checked"] == found["gaps"] + found["met"] and found["gaps"] and found["met"] and found["notSeen"]
    # merged_status: a judgment rule takes the run's status, a mechanical rule the engine's, a both rule either's gap.
    assert (rules["TD-06"], rules["SP-01"], rules["CX-07"], rules["TD-04"]) == ("gap", "met", "not-seen", "not-seen")
    assert (rules["TD-05"], rules["TR-01"], rules["TD-08"]) == ("gap", "met", "not-seen")
    assert (rules["TD-01"], rules["SP-02"], rules["SP-08"]) == ("gap", "gap", "met")

    body = (run / "summary.md").read_text().split("---\n", 2)[2].splitlines()
    line = (f"Best practice (as of {found['version']}): {gaps_of(found['gaps'])}, {found['met']} met, "
            f"{found['notSeen']} not seen in the traces.")
    last = max(i for i, text in enumerate(body[:body.index("## Findings")]) if text.startswith("- "))
    assert body.index("## Summary") < last and body[last + 1:last + 5] == ["", line, "", "## Findings"]

    write_analysis(run, AGENT_VALID)                    # the judged rest only: the engine's measures, the rest unseen
    render(run, resolve=fake_resolve, review_id=REVIEW, batch_label=LABEL, audience="customer")
    plain = json.loads((run / "summary.json").read_text())["practices"]["rules"]
    assert plain["TD-06"] == "not-seen" and plain["TD-01"] == "gap" and plain["TR-01"] == "met"


# ---- a long scorecard, counts, and the rules a finding cites ---------------------------------------------------------

def test_the_scorecard_groups_traces_that_measured_the_same_and_caps_their_spans(tmp_path):
    """A rule measured the same in several traces is one line, "a, b: <measured line>", and each trace shows its first
    three evidence spans and what is left ("+5 more"): the digest holds them all, and `show` reads each."""
    run = make_agent_run(tmp_path)
    digest = digest_of(run)
    part = scorecard(rendered(run))

    def measured(rule_id: str) -> dict[str, dict]:
        return {t["label"]: next(r for r in t["practices"] if r["id"] == rule_id) for t in digest["traces"]}

    def shows(text: str, detail: str) -> bool:
        return bool(re.search(rf"(?<!\w){re.escape(detail)}", text))

    # TD-01 reads the same in all three traces, and each holds 8 spans: one line, 3 spans and "+5 more" in each.
    td = measured("TD-01")
    assert [r["status"] for r in td.values()] == ["gap"] * 3 and {len(r["evidence"]) for r in td.values()} == {8}
    assert len({r["measured"]["summary"] for r in td.values()}) == 1
    summary = td["agent"]["measured"]["summary"]
    row = row_of(part, RULES["TD-01"].title)
    text = flat(row)
    assert f"agent, session, other: {summary}" in text and text.count(summary) == 1
    assert row.count('<span class="k">observation</span>') == 9 and text.count("+5 more") == 3
    for label, found in td.items():
        assert text.count(f"trace {label} · observation") == 3
        assert all(shows(text, ev["detail"]) for ev in found["evidence"][:3])
        assert not any(shows(text, ev["detail"]) for ev in found["evidence"][3:])
    assert "+5 more in agent" in text                                   # a group says which trace the rest belong to

    # SP-05 reads two ways across the three traces: two lines, each naming its traces.
    readings: dict[str, list[str]] = {}
    for label, found in measured("SP-05").items():
        assert found["status"] == "gap"
        readings.setdefault(found["measured"]["summary"], []).append(label)
    assert len(readings) == 2
    text = flat(row_of(part, RULES["SP-05"].title))
    for reading, labels in readings.items():
        assert f"{', '.join(labels)}: {reading}" in text

    # A trace on its own has no group to name: its rest is just "+N more".
    (alone,) = (labels[0] for labels in readings.values() if len(labels) == 1)
    left = len(measured("SP-05")[alone]["evidence"]) - 3
    assert left > 0 and f"+{left} more</li>" in row_of(part, RULES["SP-05"].title)


def test_counts_pluralize_the_gaps(tmp_path):
    """One gap, two gaps (and no gaps), in the report's lines and in summary.md; met and not seen stay as they are."""
    assert counts_text(1, 1, 1) == "1 gap, 1 met, 1 not seen in the traces"
    assert counts_text(2, 0, 3) == "2 gaps, 0 met, 3 not seen in the traces"
    run = make_agent_run(tmp_path)
    digest = digest_of(run)
    lines = re.findall(r'<p class="small">(\d+) (gaps?), (\d+) met, (\d+) not seen in the traces\.</p>',
                       scorecard(rendered(run)))
    assert lines and all(word == ("gap" if count == "1" else "gaps") for count, word, *_ in lines)
    assert {(count == "1", word) for count, word, *_ in lines} >= {(True, "gap"), (False, "gaps")}

    for gaps in (0, 1, 2):
        changed = copy.deepcopy(digest)                                 # exactly this many measured gaps
        for i, result in enumerate(changed["practices"]["results"]):
            result["status"] = "gap" if i < gaps else "met"
        markdown, summary = render_summary(changed, AGENT_VALID, LABEL, REVIEW)
        assert summary["practices"]["gaps"] == gaps
        line = re.search(r"^Best practice \(as of [\d-]+\): (.*)$", markdown, re.MULTILINE).group(1)
        assert re.fullmatch(rf"{gaps_of(gaps)}, \d+ met, \d+ not seen in the traces\.", line), line


TAG = '<span class="tag">{}</span>'


def test_a_rule_of_one_platform_shows_its_scope_beside_its_title(tmp_path):
    """M3: a rule from one platform's guidance shows its scope as a tag beside its title, in its scorecard row, in the
    list of what the traces can't show and where a finding cites it, so it doesn't read as universal; a rule for all
    shows none. M2: TR-01's line is Claude Code's default, and its row says so beside its threshold's source."""
    data = copy.deepcopy(AGENT_VALID)
    data["findings"][0]["practices"] = ["SK-07", "TR-01"]
    run = make_agent_run(tmp_path, data)
    page = rendered(run)
    part = scorecard(page)
    for rule_id in ("SK-07", "SK-06"):                                   # a gap and a met of Agent Skills
        row = row_of(part, RULES[rule_id].title)
        assert re.search(rf"<strong>{re.escape(str(escape(RULES[rule_id].title)))}</strong> "
                         rf"{re.escape(TAG.format('Agent Skills'))}", row), rule_id
    tr01 = row_of(part, RULES["TR-01"].title)
    assert 'class="tag"' not in tr01
    assert "25,000 tokens (Claude Code's default limit) is a gap. (threshold: Anthropic)" in flat(tr01)
    unseen = re.search(r"<h3>What the traces can't show</h3>\s*<ul>(.*?)</ul>", part, re.DOTALL).group(1)
    td08 = next(item for item in re.findall(r"<li>.*?</li>", unseen, re.DOTALL) if RULES["TD-08"].title in item)
    assert TAG.format("Claude API") in td08
    finding = re.search(r'<article class="finding high" id="F1">.*?</article>', page, re.DOTALL).group(0)
    sk07, tr = re.findall(r'<p class="cite">.*?</p>', finding, re.DOTALL)
    assert TAG.format("Agent Skills") in sk07 and 'class="tag"' not in tr


def test_a_finding_shows_the_rules_it_cites_under_its_evidence(tmp_path):
    data = copy.deepcopy(AGENT_VALID)
    data["findings"][0]["practices"] = ["TR-02", "TR-01"]              # F1 cites a gap and a met
    data["recommendations"][0]["practices"] = ["TD-04"]                # R1 cites a rule the traces can't show
    data["agent"]["hide"] = ["kb"]
    run = make_agent_run(tmp_path, data)
    page = rendered(run)
    vetted = snapshot_urls(digest_of(run)["practices"])
    finding = re.search(r'<article class="finding high" id="F1">.*?</article>', page, re.DOTALL).group(0)
    rec = re.search(r'<article class="rec" id="R1">.*?</article>', page, re.DOTALL).group(0)

    lines = re.findall(r'<p class="cite">.*?</p>', finding, re.DOTALL)
    assert len(lines) == 2 and finding.index('<ul class="evidence">') < finding.index(lines[0])    # under its evidence
    for line, (rule_id, status) in zip(lines, [("TR-02", "gap"), ("TR-01", "met")], strict=True):    # cited order
        rule = RULES[rule_id]
        assert line.startswith('<p class="cite">Best practice: ') and f'class="pill {status}">{status}</span>' in line
        assert str(escape(rule.title)) in line and rule_id in line
        for publisher, title, url in dict.fromkeys((s.publisher, s.title, s.url) for s in rule.sources):
            assert link(url, f"{publisher}, {title}") in line                               # Publisher, Title, linked
        assert re.findall(r'href="([^"]*)"', line) and set(re.findall(r'href="([^"]*)"', line)) <= vetted

    (line,) = re.findall(r'<p class="cite">.*?</p>', rec, re.DOTALL)                   # a recommendation cites too
    assert 'class="pill not-seen">not seen</span>' in line and str(escape(RULES["TD-04"].title)) in line
    hrefs = {href for href in re.findall(r'href="([^"]*)"', finding + rec) if not href.startswith("#")}
    assert hrefs and hrefs <= vetted                                                    # nothing else is linked
    assert not re.search(r"(?<![A-Za-z0-9])kb(?![A-Za-z0-9])", flat(page))             # and a hidden label stays so


# ---- the links ----------------------------------------------------------------------------------------------------

class Anchors(HTMLParser):
    """The <a> tags of some markup, each as its attributes: the SVG badges' too, which are anchors of the page."""

    def __init__(self, markup: str):
        super().__init__()
        self.found: list[dict[str, str | None]] = []
        self.feed(markup)

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.found.append(dict(attrs))


def outside_links(markup: str) -> list[dict[str, str | None]]:
    return [a for a in Anchors(markup).found if (a.get("href") or "").startswith("https://")]


def test_every_outside_link_opens_in_a_new_tab_and_anchors_stay(tmp_path):
    """A page may show the report in a frame (a preview, say), which an outside site that forbids framing ("refused to
    connect") can't fill: so each link to a page outside the report, wherever the report writes one, opens a tab of
    its own, with no opener and no referrer. A link to an anchor of the page (a finding's, a recommendation's) stays as
    it is."""
    data = copy.deepcopy(AGENT_VALID)
    data["summary"] = ["Start with [the NIM docs](https://docs.nvidia.com/nim/), then the rest."]       # a link in prose
    data["findings"][0]["practices"] = ["TR-02"]                                # a cited rule, with its sources
    data["recommendations"][0]["nvidia"] = [{"url": "https://docs.nvidia.com/nim/x", "title": "NIM docs", "why": "fits"}]
    page = rendered(make_agent_run(tmp_path, data))

    def part(pattern: str) -> str:
        return re.search(pattern, page, re.DOTALL).group(0)

    places = {                                  # each place the report writes an outside link, reached by this test
        "a link in prose": part(r'<section id="summary">.*?</section>'),
        "a scorecard row's sources": scorecard(page),
        "a finding's cited rule": part(r'<article class="finding high" id="F1">.*?</article>'),
        "a recommendation's NVIDIA pointer": part(r'<article class="rec" id="R1">.*?</article>'),
    }
    for where, markup in places.items():
        assert outside_links(markup), where

    for a in Anchors(page).found:
        href = a.get("href") or ""
        if href.startswith("https://"):
            assert a.get("target") == "_blank", href
            assert {"noopener", "noreferrer"} <= set((a.get("rel") or "").split()), href
        else:
            assert href.startswith("#") and "target" not in a and "rel" not in a, a      # the page's own anchors
    anchors = {a["href"] for a in Anchors(page).found if (a.get("href") or "").startswith("#")}
    assert {"#F1", "#R1"} <= anchors                                            # and there are some, in the page
