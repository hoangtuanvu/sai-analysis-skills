"""The run's contract with the best-practice rulebook (spec §5–6): the practices block an analysis may carry, the rules
its findings and recommendations cite, the one status each rule ends with (merged_status), the links its prose may
hold, and the `practices` command the run reads the rules with. A review is held to the rulebook its digest keeps
(ruling P1). Synthetic traces only."""

import copy
import json
import re
import subprocess
from pathlib import Path

import pytest
import yaml
from sai_trace import check as check_module
from sai_trace import practices, report
from sai_trace.check import check
from sai_trace.practices import load_rulebook, rule_urls, snapshot

from tests.practice_traces import CLAUDE, ROOT, SEARCH, THREE, gen
from tests.traces import (CLI, LABEL, NO_STACK_WHY, REFERENCES, REVIEW, UNJUDGED_NOTE, VALID, build_trace,
                          fake_resolve, make_review_run, make_run, tool, write_analysis)

RULEBOOK = load_rulebook()
RULES = {rule.id: rule for rule in RULEBOOK.rules}
JUDGED = [rule.id for rule in RULEBOOK.rules if rule.kind != "mechanical"]
SOURCE = RULES["TD-06"].sources[0].url                 # a page the rulebook vets
PREDATES = ("this review's digest predates the best-practice checks: it has no rules to judge or cite, so leave "
            "practices out")
OUTSIDE = "{} isn't NVIDIA documentation or one of the rulebook's sources"
HTTP = "{} is plain http: link to NVIDIA's documentation or one of the rulebook's sources, over https"
# The flagged trace's own evidence: one of its model calls, and a flag it raises.
SEEN = {"trace": "flagged", "observation": "gen-client-0002"}
FLAGGED = {"trace": "flagged", "flag": "truncated-tool-output"}


@pytest.fixture
def run(tmp_path, flagged_trace) -> Path:
    """A review of the flagged trace: 26 thin tools (TD-05, a mechanical rule, is a gap; TD-01, a both rule, is a gap),
    no Claude model (TD-08 isn't seen), and a skill cut short."""
    run = make_run(tmp_path, {"flagged": flagged_trace})
    write_analysis(run, VALID)
    return run


def errors(run: Path, **kwargs) -> list:
    return [p for p in check(run, fake_resolve, **kwargs) if p.level == "error"]


def said(found: list) -> set[tuple[str, str]]:
    return {(p.where, p.message) for p in found}


def analysed(run: Path, judge_rest: bool = True, **changes) -> list:
    """The errors check finds in VALID with `changes` to its top-level fields, written as write_analysis writes it:
    by default with the judged rest filled in (P34), else as it is."""
    data = copy.deepcopy(VALID)
    data.update(copy.deepcopy(changes))
    write_analysis(run, data, judge_rest=judge_rest)
    return errors(run)


def rewrite_digest(run: Path, change) -> None:
    digest = json.loads((run / "digest.json").read_text())
    change(digest)
    (run / "digest.json").write_text(json.dumps(digest))


def without_practices(digest: dict) -> None:
    """A digest made before the best-practice checks: no rulebook, no results, no tool facts."""
    digest.pop("practices")
    for trace in digest["traces"]:
        trace.pop("practices")
        trace.pop("definitions", None)


# ---- the practices block ------------------------------------------------------------------------------------------

def test_accepts_a_judgment_gap_with_evidence(run):
    """A judgment rule takes the run's status; a gap shows what the run saw, as a finding's evidence does. A both rule
    is judged as well, and met and not-seen need no evidence."""
    block = [{"id": "TD-06", "status": "gap", "note": "Two tools look up the same guide.",
              "evidence": [{**SEEN, "note": "search and fetch both read the guide"}]},
             {"id": "SP-01", "status": "met"},
             {"id": "CX-07", "status": "not-seen", "note": "No turn is long enough to need notes."},
             {"id": "TR-02", "status": "gap", "evidence": [FLAGGED]}]
    assert analysed(run, practices=block) == []


def test_refuses_a_judgment_gap_without_evidence(run):
    assert said(analysed(run, practices=[{"id": "TD-06", "status": "gap"}])) == {
        ("TD-06", "a gap needs at least one piece of evidence")}
    assert said(analysed(run, practices=[{"id": "TD-06", "status": "gap", "evidence": []}])) == {
        ("TD-06", "a gap needs at least one piece of evidence")}
    # Evidence is held to the digest as a finding's is.
    found = analysed(run, practices=[{"id": "TD-06", "status": "gap", "evidence": [{"observation": "nosuchobs1"}]}])
    assert [p.where for p in found] == ["TD-06 evidence[0]"] and "no observation" in found[0].message


def test_refuses_an_unknown_rule(run):
    assert said(analysed(run, practices=[{"id": "XX-99", "status": "gap", "evidence": [SEEN]}])) == {
        ("practices[0]", "no rule XX-99 in the digest's rulebook")}


@pytest.mark.parametrize("block, where, message", [
    ({"id": "TD-06", "status": "met"}, "practices", "practices must be a list of {id, status, evidence, note}"),
    (["TD-06"], "practices[0]", "an entry is a mapping: {id, status, evidence, note}"),
    ([{"status": "met"}], "practices[0]", "needs an id: a rule id from the digest's rulebook, like TD-04"),
    ([{"id": "TD-06", "status": "met"}, {"id": "TD-06", "status": "gap", "evidence": [SEEN]}], "practices[1]",
     "TD-06 is given twice: one entry per rule"),
    ([{"id": "TD-06", "status": "maybe"}], "TD-06", "status must be one of gap, met, not-seen"),
    ([{"id": "TD-06", "status": ["gap"]}], "TD-06", "status must be one of gap, met, not-seen"),
    ([{"id": "TD-06", "note": "Looks fine."}], "TD-06", "needs a status: gap, met or not-seen"),
    ([{"id": "TD-01", "note": "Long enough."}], "TD-01", "needs a status: gap, met or not-seen"),    # a both rule
    ([{"id": "TD-06", "status": "met", "notes": "x"}], "TD-06", "notes: an entry takes id, status, evidence and note"),
    ([{"id": "TD-06", "status": "gap", "evidence": SEEN}], "TD-06",
     "evidence must be a list of {trace, observation, flag, metric}"),
    ([{"id": "TD-05", "note": "Generated.", "evidence": [SEEN]}], "TD-05",
     "TD-05 is measured by the engine, which gives its evidence: add a note, not evidence"),
])
def test_refuses_a_malformed_practices_block(run, block, where, message):
    assert (where, message) in said(analysed(run, practices=block))


def test_refuses_overturning_a_mechanical_status_but_takes_a_note(run):
    """The engine's measure stands: the run may annotate a mechanical rule, never give it another status, a gap no
    more than a met."""
    assert said(analysed(run, practices=[{"id": "TD-05", "status": "met"}])) == {
        ("TD-05", "TD-05 is measured by the engine (gap): add a note, not a status")}
    assert said(analysed(run, practices=[{"id": "TD-08", "status": "gap"}])) == {
        ("TD-08", "TD-08 is measured by the engine (not-seen): add a note, not a status")}
    assert analysed(run, practices=[{"id": "TD-05", "note": "The tools are generated, one per API endpoint."}]) == []
    assert analysed(run, practices=[{"id": "TD-05", "status": "gap", "note": "As measured."}]) == []


def test_a_both_rules_run_status_is_free(run):
    """A both rule's status from the run joins the engine's (merged_status): it may say met where the engine saw a
    gap, and the gap still stands in the report."""
    assert analysed(run, practices=[{"id": "TD-01", "status": "met", "note": "Short, but each says enough."}]) == []
    assert analysed(run, practices=[{"id": "SF-04", "status": "gap", "evidence": [SEEN]}]) == []


def test_a_note_is_prose_the_report_shows(run):
    """A note is held to what all prose is: no personal data, and text rather than a mapping."""
    found = analysed(run, practices=[{"id": "TD-05", "note": "Ask person@example.com why."},
                                     {"id": "SP-01", "status": "met", "note": {"Why": "a colon"}}])
    assert ("TD-05.note", "holds an email (values aren't repeated here): remove it") in said(found)
    assert any(p.where == "practices[1].note" and "found a mapping" in p.message for p in found)


def test_refuses_judgment_rules_left_without_an_entry(run):
    """I2 (ruling P33): a judgment rule's status comes from the run alone, so a practices block holds an entry for each
    one the traces can show; check names those it leaves out. A both rule keeps the engine's measure, and a rule no
    trace's scope shows (TD-11: no Claude model here) or one the traces never show (TD-13) has its reason already."""
    found = analysed(run, judge_rest=False, practices=[{"id": "TD-06", "status": "met"}])
    assert [p.where for p in found] == ["practices"]
    message = found[0].message
    assert message.startswith("no entry for TD-04, TD-07, TD-10, ") and message.endswith(
        ": each judgment rule the traces can show needs one: gap, met, or not-seen with a note on what the traces "
        "lack")
    for rule_id in ("TD-06", "TD-11", "TD-13", "TD-01", "TD-05"):
        assert rule_id not in message
    assert analysed(run, practices=[{"id": "TD-06", "status": "met"}]) == []      # the rest judged too
    assert check(run, fake_resolve) == []                                   # and no warning


def test_an_analysis_without_a_practices_block_is_refused_where_the_digest_lists_judgment_rules(run):
    """P34: the practices block is required where the digest's rulebook lists judgment rules the traces can show: an
    analysis with none reads as an empty block, so each such rule is named. A digest made before the checks asks for no
    block, and an analysis without one checks as before."""
    write_analysis(run, VALID, judge_rest=False)
    found = errors(run)
    assert [p.where for p in found] == ["practices"]
    assert found[0].message.startswith("no entry for TD-04, TD-06, TD-07, TD-10, ")
    rewrite_digest(run, without_practices)
    assert check(run, fake_resolve) == []


def test_refuses_a_not_seen_without_a_note_where_the_note_is_its_only_reason(run):
    """I2 (ruling P33): a judgment rule the traces can show that the run calls not seen needs a note saying what the
    traces lack, as the report lists it under "What the traces can't show" with that note as its reason. A rule whose
    scope no trace shows (TD-11), one the traces never show (TD-13) and a both rule (SF-04, the engine's measure) have
    a reason of their own."""
    bare = [{"id": "CX-07", "status": "not-seen"}, {"id": "SP-07", "status": "not-seen", "note": "  "}]
    assert said(analysed(run, practices=bare)) == {
        ("CX-07", "a not-seen needs a note: what the traces lack that the rule needs"),
        ("SP-07", "a not-seen needs a note: what the traces lack that the rule needs")}
    reasoned = [{"id": "TD-11", "status": "not-seen"}, {"id": "TD-13", "status": "not-seen"},
                {"id": "SF-04", "status": "not-seen"}, {"id": "CX-07", "status": "not-seen", "note": UNJUDGED_NOTE}]
    assert analysed(run, practices=reasoned) == []


def test_a_met_the_traces_cant_show_is_refused(run, tmp_path, harness_trace):
    """I1: a met, as a gap, is only what the traces can show: not where they never do (TD-13's observe), nor where no
    trace shows the rule's platform (TD-11: the Claude API; SK-03 and SK-08: Agent Skills, in a trace with no skill)."""
    found = analysed(run, practices=[{"id": "TD-13", "status": "met"}, {"id": "TD-11", "status": "met"}])
    assert said(found) == {
        ("TD-13", "the traces can't show TD-13 (not visible in traces), so its status is not-seen"),
        ("TD-11", "the traces can't show TD-11 (no Claude model, nor Anthropic-shaped tools on a call that names no "
                  "model), so its status is not-seen")}
    (tmp_path / "plain").mkdir()
    plain = make_run(tmp_path / "plain", {"harness": harness_trace})
    data = json.loads(json.dumps(VALID).replace('"flagged"', '"harness"'))
    data["findings"][0]["evidence"] = [{"trace": "harness", "observation": "gen-client-0002"}]
    data["practices"] = [{"id": "SK-03", "status": "met"}, {"id": "SK-08", "status": "met"}]
    write_analysis(plain, data)
    assert said(errors(plain)) == {
        ("SK-03", "the traces can't show SK-03 (no skill offered or loaded), so its status is not-seen"),
        ("SK-08", "the traces can't show SK-08 (no skill offered or loaded), so its status is not-seen")}


# ---- rules cited by findings and recommendations ------------------------------------------------------------------

def test_findings_may_cite_known_rules(run):
    data = copy.deepcopy(VALID)
    data["findings"][0]["practices"] = ["TD-01", "TD-05"]
    data["recommendations"][0]["practices"] = ["TD-01"]
    write_analysis(run, data)
    assert errors(run) == []
    data["findings"][0]["practices"] = ["TD-01", "XX-99"]
    data["recommendations"][0]["practices"] = "TD-01"
    write_analysis(run, data)
    assert said(errors(run)) == {
        ("F1", "no rule XX-99 in the digest's rulebook"),
        ("R1", "practices must be a list of rule ids from the digest's rulebook, like [TD-01, SK-07]")}


# ---- links --------------------------------------------------------------------------------------------------------

def test_refuses_a_prose_link_outside_nvidia_and_the_rulebook(run):
    """A link the run writes renders in the report whatever its host. In any text, for either audience, it goes to
    NVIDIA's documentation or to one of the sources of the rulebook the digest keeps."""
    data = copy.deepcopy(VALID)
    data["summary"] = ["See [a vendor's blog](https://example.com/blog) beside [NIM](https://docs.nvidia.com/nim/)."]
    data["findings"][0]["detail"] = "As [the docs](http://docs.nvidia.com/nim/) say."       # http isn't documentation
    data["recommendations"][0]["steps"] = ["Read [the guide](https://example.com/guide)."]
    data["suggestions"] = [{"id": "S1", "kind": "action", "text": "Send them [the deck](https://example.com/deck).",
                            "reason": "It helps.", "addresses": ["R1"]}]
    data["practices"] = [{"id": "SP-01", "status": "met", "note": "As [a forum](https://example.com/forum) "
                                                                         "says."}]
    write_analysis(run, data)
    expected = {("summary[0]", OUTSIDE.format("https://example.com/blog")),
                ("F1.detail", HTTP.format("http://docs.nvidia.com/nim/")),
                ("R1.steps[0]", OUTSIDE.format("https://example.com/guide")),
                ("suggestions[0].text", OUTSIDE.format("https://example.com/deck")),
                ("SP-01.note", OUTSIDE.format("https://example.com/forum"))}
    assert said(errors(run)) == expected
    data["audience"], data["level"] = "internal", "internal"
    write_analysis(run, data)
    assert said(errors(run)) == expected


def test_takes_a_rulebook_source_link_in_a_customer_report(run):
    data = copy.deepcopy(VALID)
    data["summary"] = [f"Anthropic's [guide to writing tools]({SOURCE}) asks more of each description."]
    data["findings"][0]["detail"] = ("See [NIM](https://docs.nvidia.com/nim/) and "
                                     "[its examples](https://github.com/NVIDIA/nim-examples).")
    write_analysis(run, data)
    assert errors(run, audience="customer") == []


def test_a_customer_report_cites_public_material_only(run):
    found = analysed(run, level="internal")
    assert said(found) == {("audience", "a customer report cites public material only (NVIDIA's documentation and the "
                                        "rulebook's public sources): set level to public")}


def test_links_and_rules_come_from_the_rulebook_the_digest_keeps(run):
    """Ruling P1: a review is held to the rulebook version its digest was made with, not the file as it is today. A
    source only the snapshot has may be linked, one only today's file has may not, and a rule the snapshot lacks can't
    be judged or cited."""
    def edit(digest: dict) -> None:
        rules = [rule for rule in digest["practices"]["rules"] if rule["id"] != "SP-01"]
        for rule in rules:
            vetted = {**rule["sources"][0], "url": "https://example.org/vetted-page"}
            rule["sources"] = [source for source in rule["sources"] if source["url"] != SOURCE]
            if rule["id"] == "TD-06":
                rule["sources"].append(vetted)
        digest["practices"]["rules"] = rules

    rewrite_digest(run, edit)
    data = copy.deepcopy(VALID)
    data["summary"] = ["[A page the review's rulebook vetted](https://example.org/vetted-page).",
                       f"[A page today's rulebook vets]({SOURCE})."]
    data["findings"][0]["practices"] = ["SP-01"]
    data["practices"] = [{"id": "SP-01", "status": "met"}]
    write_analysis(run, data)
    assert said(errors(run)) == {("summary[1]", OUTSIDE.format(SOURCE)),
                                 ("F1", "no rule SP-01 in the digest's rulebook"),
                                 ("practices[0]", "no rule SP-01 in the digest's rulebook")}


def test_a_link_is_judged_as_the_report_renders_it_with_its_placeholders_filled(run):
    """The report fills placeholders before it renders links, so a placeholder can't carry a link off NVIDIA's
    sites: here a trace name walks out of NVIDIA's organization on GitHub."""
    rewrite_digest(run, lambda digest: digest["traces"][0].update(name="../../another-org/repo"))
    found = analysed(run, summary=["See [the repo](https://github.com/NVIDIA/{{traces[0].name}})."])
    assert said(found) == {("summary[0]", OUTSIDE.format("https://github.com/NVIDIA/../../another-org/repo"))}


def test_a_link_that_holds_personal_data_isnt_repeated(run):
    found = analysed(run, summary=["Open [the file](https://example.com/share?to=person@example.com)."])
    assert said(found) == {
        ("summary[0]", "holds an email (values aren't repeated here): remove it"),
        ("summary[0]", OUTSIDE.format("an address that holds personal data"))}


def test_old_digest_without_practices_still_checks(run):
    """Review Focus 4: a review digested before the checks checks as it did, with links to NVIDIA's documentation
    only; a practices block, or a rule cited, says the digest predates the checks."""
    rewrite_digest(run, without_practices)
    write_analysis(run, VALID)                                  # no rulebook: no practices block to fill
    assert check(run, fake_resolve) == []                       # no error, no warning: as before
    data = copy.deepcopy(VALID)
    data["summary"] = [f"See [NIM](https://docs.nvidia.com/nim/) and [a guide]({SOURCE})."]
    data["findings"][0]["practices"] = ["TD-06"]
    data["practices"] = [{"id": "TD-06", "status": "gap", "evidence": [SEEN]}]
    write_analysis(run, data)
    assert said(errors(run)) == {("practices", PREDATES), ("F1", PREDATES), ("summary[0]", OUTSIDE.format(SOURCE))}


# ---- one status per rule ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind, engine, judged, merged", [
    # A mechanical rule takes the engine's status, whatever the run says.
    ("mechanical", "gap", None, "gap"), ("mechanical", "met", "gap", "met"),
    ("mechanical", "not-seen", "met", "not-seen"), ("mechanical", None, None, "not-seen"),
    # A judgment rule takes the run's.
    ("judgment", None, "gap", "gap"), ("judgment", None, "met", "met"), ("judgment", "met", "not-seen", "not-seen"),
    ("judgment", None, None, "not-seen"),
    # A both rule: a gap from either is a gap; else a met from either is met; else not seen.
    ("both", "gap", "met", "gap"), ("both", "met", "gap", "gap"), ("both", "gap", None, "gap"),
    ("both", None, "gap", "gap"), ("both", "not-seen", "gap", "gap"),
    ("both", "met", "not-seen", "met"), ("both", "not-seen", "met", "met"), ("both", "met", None, "met"),
    ("both", None, "met", "met"), ("both", "met", "met", "met"),
    ("both", "not-seen", "not-seen", "not-seen"), ("both", "not-seen", None, "not-seen"),
    ("both", None, None, "not-seen"),
])
def test_merged_status(kind, engine, judged, merged):
    assert practices.merged_status(kind, engine, judged) == merged


@pytest.mark.parametrize("kind, engine, judged", [
    ("vibes", "gap", None), ("both", "maybe", None), ("judgment", None, "probably"), ("mechanical", "", None)])
def test_merged_status_refuses_what_isnt_a_kind_or_a_status(kind, engine, judged):
    with pytest.raises(ValueError):
        practices.merged_status(kind, engine, judged)


def test_snapshot_urls_are_the_sources_of_the_rulebook_kept():
    assert practices.snapshot_urls(snapshot(RULEBOOK)) == rule_urls(RULEBOOK)
    assert practices.snapshot_urls(None) == practices.snapshot_urls({"version": "2026-10-31"}) == frozenset()


# ---- the practices command -------------------------------------------------------------------------------------------

def cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([*CLI, *args], capture_output=True, text=True, timeout=120, check=False)


def source_lines(rule) -> list[str]:
    """A rule's sources as `practices` prints them: one line each, publisher, title and URL, each page once."""
    return list(dict.fromkeys(f"    {source.publisher}, {source.title}, {source.url}" for source in rule.sources))


def blocks(stdout: str) -> dict[str, list[str]]:
    """The lines `practices` prints, by rule: its row, then the indented lines under it."""
    found: dict[str, list[str]] = {}
    for line in stdout.splitlines():
        if line.startswith(" "):
            found[next(reversed(found))].append(line)
        else:
            found[line.split(" | ", 1)[0]] = [line]
    return found


def test_cli_practices_judgment_says_how_to_judge_each_rule():
    """A judged rule's "how to judge" is its observe (carried from Task 1): --judgment prints it under the sources."""
    done = cli("practices", "--judgment")
    assert done.returncode == 0, done.stderr
    assert done.stdout == "".join(
        f"{rule.id} | {rule.kind} | {rule.scope} | {rule.title} | {rule.practice}\n"
        + "".join(f"{line}\n" for line in source_lines(rule)) + f"    how to judge: {rule.observe}\n"
        for rule in RULEBOOK.rules if rule.kind != "mechanical")


def test_cli_practices_for_a_review_lists_the_rules_its_digest_keeps_with_their_candidates(tmp_path):
    """With --review, the rules are the ones the review's digest keeps (the version check holds the analysis to), and
    under each judged rule is what digest.md says of it: the engine's candidates, or that no trace shows its scope."""
    act = tool("act", {"reasoning": {"type": "string", "description": "Why you act."}}, description=THREE)
    review = make_review_run(tmp_path, {"solo": build_trace([ROOT, gen(1, model=CLAUDE, tools=[SEARCH, act])])})

    def retitle(digest: dict) -> None:
        next(rule for rule in digest["practices"]["rules"] if rule["id"] == "TD-04")["title"] = "As the review had it"

    rewrite_digest(review.review_dir, retitle)
    done = cli("practices", "--judgment", "--review", review.review_dir)
    assert done.returncode == 0, done.stderr
    listed = blocks(done.stdout)
    assert list(listed) == JUDGED
    assert listed["TD-04"][0].split(" | ")[3] == "As the review had it"           # the digest's rulebook, not the file
    td11 = RULES["TD-11"]
    assert listed["TD-11"] == [f"TD-11 | judgment | Claude API | {td11.title} | {td11.practice}",
                               *source_lines(td11), f"    how to judge: {td11.observe}",
                               "    candidate: `gen-0001` tools[1] act: reasoning (name)"]
    assert listed["SK-02"][-1] == "    not in these traces: no skill offered or loaded"
    assert len(listed["SP-01"]) == 2 + len(source_lines(RULES["SP-01"]))     # no candidates the engine lists
    # Without --judgment, every rule the digest keeps, and still what the digest says under the judged ones.
    every = blocks(cli("practices", "--surface", "TD", "--review", review.review_dir).stdout)
    assert list(every) == [rule.id for rule in RULEBOOK.rules if rule.surface == "TD"]
    assert every["TD-11"][1:] == [*source_lines(td11), "    candidate: `gen-0001` tools[1] act: reasoning (name)"]
    assert every["TD-05"] == [every["TD-05"][0], *source_lines(RULES["TD-05"])]
    plain = make_review_run(tmp_path / "plain", {"plain": build_trace([ROOT, gen(1, model=CLAUDE, tools=[SEARCH])])})
    listed = blocks(cli("practices", "--judgment", "--review", plain.review_dir).stdout)
    assert listed["TD-11"][-1] == "    candidates: none in these traces"


def test_cli_practices_for_a_review_needs_a_digest_with_the_rulebook(tmp_path, flagged_trace):
    review = make_review_run(tmp_path, {"flagged": flagged_trace})
    unknown = cli("practices", "--review", tmp_path / "nosuch")
    assert unknown.returncode == 2 and "has no digest yet" in unknown.stderr, unknown.stderr
    rewrite_digest(review.review_dir, without_practices)
    old = cli("practices", "--judgment", "--review", review.review_dir)
    assert old.returncode == 2 and "predates the best-practice checks" in old.stderr, old.stderr


# ---- the skill's references ---------------------------------------------------------------------------------------

def test_the_references_practices_example_checks(tmp_path, flagged_trace):
    """analysis.md's example of the practices block, and of a finding that cites a rule, checks against a synthetic
    digest of the trace it names."""
    text = (REFERENCES / "analysis.md").read_text()
    example = yaml.safe_load(next(block for block in re.findall(r"```yaml\n(.*?)```", text, re.DOTALL)
                                  if block.startswith("practices:")))
    run = make_run(tmp_path, {"trace-02": flagged_trace})
    data = json.loads(json.dumps(VALID).replace('"flagged"', '"trace-02"'))
    data["practices"] = example["practices"]                            # write_analysis fills in the rest
    data["findings"] += example["findings"]
    data["recommendations"][0]["addresses"] += [finding["id"] for finding in example["findings"]]
    write_analysis(run, data)
    assert errors(run) == []
    assert {rule["kind"] for rule in snapshot(RULEBOOK)["rules"] if rule["id"] in
            {entry["id"] for entry in example["practices"]}} == {"mechanical", "judgment", "both"}


def test_the_skill_says_every_judgment_rule_the_traces_can_show_gets_an_entry():
    """I2 (ruling P33): the run is told what check refuses: a practices block with no entry for a judgment rule the
    traces can show, and a not-seen there without a note on what the traces lack."""
    skill = " ".join((REFERENCES.parent / "SKILL.md").read_text().split())
    guide = " ".join((REFERENCES / "analysis.md").read_text().split())
    for text in (skill, guide):
        assert "every judgment rule the traces can show" in text
        assert "a note saying what the traces lack" in text
        assert "`check` refuses a block that leaves one out" in text
    assert "warns about a judgment rule" not in skill and "`check` warns about it" not in guide


def test_the_guide_says_the_practices_block_is_required_where_the_digest_lists_judgment_rules():
    """P34: analysis.md's fields table says what check holds an analysis to: a practices block wherever the digest
    lists judgment rules, as every digest made with the rulebook does."""
    guide = (REFERENCES / "analysis.md").read_text()
    row = next(line for line in guide.splitlines() if line.startswith("| `practices` |"))
    assert row.split("|")[2].strip() == "yes, when the digest lists judgment rules"


def test_the_skill_says_what_a_customer_report_holds_as_check_does():
    """M1: SKILL.md's rule on public material says what its rule on NVIDIA pointers and check say: a report cites the
    rulebook's public sources too."""
    skill = " ".join((REFERENCES.parent / "SKILL.md").read_text().split())
    assert ("A report holds your own trace material, public NVIDIA pointers and the rulebook's public sources, nothing "
            "else.") in skill
    assert "public NVIDIA pointers, nothing else" not in skill


def test_the_checklist_says_which_dimension_each_rule_feeds():
    text = (REFERENCES / "checklist.md").read_text()
    section = text.split("## Best practice: which dimension each surface feeds", 1)[1]
    for rule in RULEBOOK.rules:
        assert re.search(rf"\b{rule.id}\b", section), rule.id


# ---- every address a review writes, in its fields and in what it renders (ruling P24) ------------------------------

PLANTED = "https://www.example.com/planted"
# The forms an address takes that markdown (summary.md, wherever it is rendered) links, or a reader sees, though the
# report's grammar renders only [text](https://…) as a link: check reads each.
FORMS = {
    "a link with a title": lambda url: f'See [the page]({url} "a title").',
    "a link in angle brackets": lambda url: f"See [the page](<{url}>).",
    "link text with brackets": lambda url: f"See [a [b] c]({url}).",
    "link text with an escaped bracket": lambda url: f"See [a\\]b]({url}).",
    "a reference link": lambda url: f"See [the page][1].\n\n[1]: {url}",
    "an autolink": lambda url: f"See <{url}>.",
    "a bare address": lambda url: f"See {url} for more.",
    "a www address": lambda url: f"See {url.removeprefix('https://')} for more.",
    "an upper-case scheme": lambda url: f"See [the page]({url.replace('https://', 'HTTPS://')}).",
    "a protocol-relative link": lambda url: f"See [the page]({url.removeprefix('https:')}).",
}


@pytest.mark.parametrize("form", FORMS)
def test_every_form_of_an_address_is_held_to_nvidia_and_the_rulebook(run, form):
    """Finding 2: whatever its form, an address off the list is refused, and the rulebook's own source (or NVIDIA's
    documentation) is taken."""
    found = analysed(run, summary=[FORMS[form](PLANTED)])
    assert [p.where for p in found] == ["summary[0]"], found
    assert found[0].message.endswith(" isn't NVIDIA documentation or one of the rulebook's sources"), found[0].message
    assert analysed(run, summary=[FORMS[form](SOURCE)]) == []
    assert analysed(run, summary=[FORMS[form]("https://docs.nvidia.com/nim/")]) == []


@pytest.mark.parametrize("text", [
    "See [the page](&#104;ttps://www.example.com/p).",        # a character reference markdown decodes
    "See [the page](https\\://www.example.com/p).",          # a backslash escape markdown drops
    "See [the page](irc://example.com/room).",               # a live scheme other than https links out too
    "See &#104;ttps://www.example.com/p for more.",
])
def test_an_address_markdown_would_decode_is_read_decoded(run, text):
    found = analysed(run, summary=[text])
    assert [p.where for p in found] == ["summary[0]"] and "isn't NVIDIA documentation" in found[0].message, found


def test_an_anchor_or_a_page_of_the_app_is_no_address(run):
    assert analysed(run, summary=["See [F1](#F1) and [the review](/accounts/acme/traces)."]) == []


def test_an_http_link_to_nvidias_docs_is_told_to_use_https(run):
    found = analysed(run, summary=["See [NIM](http://docs.nvidia.com/nim/) and http://docs.nvidia.com/nim/x."])
    assert said(found) == {("summary[0]", HTTP.format("http://docs.nvidia.com/nim/")),
                           ("summary[0]", HTTP.format("http://docs.nvidia.com/nim/x"))}


def plant(where: str):
    """Writes PLANTED, in a sentence, into the analysis field `where` names (as check names it)."""
    text = f"See {PLANTED} for more."

    def write(data: dict) -> None:
        harness, finding, rec = data["harness"], data["findings"][0], data["recommendations"][0]
        {"title": lambda: data.update(title=text),
         "summary[0]": lambda: data.update(summary=[text]),
         "questions[0]": lambda: data.update(questions=[text]),
         "harness.narrative": lambda: harness.update(narrative=text),
         "harness.lanes[0].name": lambda: harness["lanes"][0].update(name=text),
         "harness.lanes[0].steps[0].label": lambda: harness["lanes"][0]["steps"][0].update(label=text),
         "harness.lanes[0].steps[0].note": lambda: harness["lanes"][0]["steps"][0].update(note=text),
         "harness.components[0].evidence": lambda: harness.update(
             components=[{"name": "Plan engine", "layer": "harness", "evidence": text}]),
         "harness.unknowns[0]": lambda: harness.update(unknowns=[text]),
         "F1.title": lambda: finding.update(title=text),
         "F1.detail": lambda: finding.update(detail=text),
         "F1.evidence[0].note": lambda: finding["evidence"][0].update(note=text),
         "R1.title": lambda: rec.update(title=text),
         "R1.steps[0]": lambda: rec.update(steps=[text]),
         "R1.expected": lambda: rec.update(expected=text),
         "R1.nvidia[0].why": lambda: rec["nvidia"][0].update(why=text),
         "suggestions[0].text": lambda: data.update(suggestions=[{**SUGGESTION, "text": text}]),
         "suggestions[0].reason": lambda: data.update(suggestions=[{**SUGGESTION, "reason": text}]),
         "suggestions[0].owner": lambda: data.update(suggestions=[{**SUGGESTION, "owner": text}]),
         "agent.summary": lambda: data.update(agent={"summary": text}),
         "agent.notes.flows": lambda: data.update(agent={"notes": {"flows": text}}),
         "agent.unknowns[0]": lambda: data.update(agent={"unknowns": [text]}),
         "SP-01.note": lambda: data.update(practices=[{"id": "SP-01", "status": "met", "note": text}]),
         }[where]()
    return write


SUGGESTION = {"id": "S1", "kind": "action", "text": "Share R1.", "reason": "It helps.", "addresses": ["R1"]}
PROSE_FIELDS = ["title", "summary[0]", "questions[0]", "harness.narrative", "harness.lanes[0].name",
                "harness.lanes[0].steps[0].label", "harness.lanes[0].steps[0].note", "harness.components[0].evidence",
                "harness.unknowns[0]", "F1.title", "F1.detail", "F1.evidence[0].note", "R1.title", "R1.steps[0]",
                "R1.expected", "R1.nvidia[0].why", "suggestions[0].text", "suggestions[0].reason",
                "suggestions[0].owner", "agent.summary", "agent.notes.flows", "agent.unknowns[0]", "SP-01.note"]


@pytest.mark.parametrize("where", PROSE_FIELDS)
def test_an_address_planted_in_any_field_is_refused(run, where):
    data = copy.deepcopy(VALID)
    plant(where)(data)
    write_analysis(run, data)
    assert said(errors(run)) == {(where, OUTSIDE.format(PLANTED))}


def test_a_link_split_across_a_suggestions_fields_is_refused_at_report_time(tmp_path, flagged_trace):
    """Finding 1: summary.md writes a suggestion's text and reason on one line, so a link can start in one and end in
    the next. Where one field holds the address, check refuses it; where none does, report refuses the summary."""
    review = make_review_run(tmp_path, {"flagged": flagged_trace})
    data = copy.deepcopy(VALID)
    data["recommendations"][0].pop("nvidia")                   # no resolver for a ref on the command line
    data["suggestions"] = [{**SUGGESTION, "text": "Share the findings, see [the deck",
                            "reason": "](https://example.com/deck) for the numbers."}]
    write_analysis(review.review_dir, data)
    done = cli("report", review.review_dir)
    assert done.returncode == 1 and OUTSIDE.format("https://example.com/deck") in done.stdout, done.stdout
    data["suggestions"] = [{**SUGGESTION, "text": "Share the findings, see [the deck](",
                            "reason": "//example.com/deck) for the numbers."}]
    write_analysis(review.review_dir, data)
    assert errors(review.review_dir) == []                       # no one field holds an address
    done = cli("report", review.review_dir)
    assert done.returncode == 2 and "the summary would show or link //example.com/deck" in done.stderr, done.stderr
    assert not (review.review_dir / "summary.md").exists() and not (review.review_dir / "report.html").exists()


def unchecked(monkeypatch) -> None:
    """render's own gates on their own: check finds nothing, as if it had missed what the analysis holds."""
    monkeypatch.setattr(report, "check", lambda *args, **kwargs: [])


def test_render_refuses_a_report_that_links_or_shows_an_address_off_the_list(run, monkeypatch):
    unchecked(monkeypatch)
    for text, shown in (("See [a blog](https://example.com/blog).", "https://example.com/blog"),
                        ("See www.example.com/blog for more.", "www.example.com/blog")):
        data = copy.deepcopy(VALID)
        data["summary"] = [text]
        write_analysis(run, data)
        with pytest.raises(ValueError, match=f"the report would show or link {re.escape(shown)}"):
            report.render(run, resolve=fake_resolve)
        assert not (run / "report.html").exists()
    # A ref's title, as `describe` gives it, is no field of the analysis: only the gate reads it.
    monkeypatch.undo()
    write_analysis(run, VALID)
    with pytest.raises(ValueError, match="the report would show or link https://example.com/demo"):
        report.render(run, resolve=fake_resolve, describe=lambda ref: "A demo, at https://example.com/demo")
    data = copy.deepcopy(VALID)
    data["summary"] = [f"See [NIM](https://docs.nvidia.com/nim/) and [the guide]({SOURCE}), or [F1](#F1)."]
    write_analysis(run, data)
    assert report.render(run, resolve=fake_resolve).is_file()


def test_the_report_links_only_its_anchors_nvidias_docs_and_the_rulebooks_sources():
    """An href is held as written: an anchor of the page, or a listed address; a relative page's address is no
    exception."""
    page = (f'<a href="#F1">F1</a> <a href="https://docs.nvidia.com/nim/">NIM</a> <a href="{SOURCE}">guide</a> '
            "<a href='/accounts/acme'>app</a> <a href=\"https://example.com/x?a=1&amp;b=2\">x</a>")
    vetted = practices.snapshot_urls(snapshot(RULEBOOK))
    assert report._page_off_list(page, {"traces": []}, vetted) == ["/accounts/acme", "https://example.com/x?a=1&b=2"]


def test_render_refuses_a_summary_that_shows_or_links_an_address_off_the_list(run, monkeypatch):
    unchecked(monkeypatch)
    data = copy.deepcopy(VALID)
    data["suggestions"] = [{**SUGGESTION, "text": "See www.example.com/deck before the call."}]
    write_analysis(run, data)
    with pytest.raises(ValueError, match="the summary would show or link www.example.com/deck"):
        report.render(run, resolve=fake_resolve, review_id=REVIEW, batch_label=LABEL)
    assert not (run / "summary.md").exists() and not (run / "report.html").exists()


def test_render_keeps_the_traces_own_addresses(tmp_path, flagged_trace):
    """The gates hold what the review writes. An address in the traces' own names (a span named for its endpoint) is
    the customer's material: it doesn't stop the report. (The review's label is plain text, with no address in it:
    review.check_label refuses one.)"""
    endpoint = ("tool-endpoint-01", "root-span-0001", "TOOL", "https://api.example.com/search", 1.0, 2.0,
                {"output": {"content": "ok"}})
    review = make_review_run(tmp_path, {"named": build_trace([ROOT, gen(1, tools=[SEARCH]), endpoint])},
                            label="Export of the named trace")
    write_analysis(review.review_dir, {
        "title": "A review", "level": "public", "audience": "customer", "summary": ["One turn, one tool call."],
        "harness": {"lanes": [{"name": "Agent", "steps": [{"label": "Model"}]}]},
        "findings": [{"id": "F1", "title": "A tool named for its endpoint", "dimension": "tools", "severity": "low",
                      "confidence": "likely", "detail": "Its span carries the address.",
                      "evidence": [{"observation": "tool-endpoint-01"}]}],
        "recommendations": [{"id": "R1", "title": "Name the tool", "priority": "later", "effort": "S",
                             "addresses": ["F1"], "steps": ["Name the span for the tool."], "expected": "Clearer.",
                             "stack": "none", "stack_why": NO_STACK_WHY}]})
    done = cli("report", review.review_dir)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "https://api.example.com/search" in report._visible_text((review.review_dir / "report.html").read_text())
    assert "(Export of the named trace)" in (review.review_dir / "summary.md").read_text()


def test_a_gap_the_traces_cant_show_is_refused(run):
    """A judged rule is a gap only where the traces can show it: not where they never do (TD-13's observe), nor where
    no trace shows its platform (TD-11 is the Claude API's, and the flagged trace has no Claude model)."""
    found = analysed(run, practices=[{"id": "TD-13", "status": "gap", "evidence": [SEEN]},
                                     {"id": "TD-11", "status": "gap", "evidence": [SEEN]}])
    assert said(found) == {
        ("TD-13", "the traces can't show TD-13 (not visible in traces), so its status is not-seen"),
        ("TD-11", "the traces can't show TD-11 (no Claude model, nor Anthropic-shaped tools on a call that names no "
                  "model), so its status is not-seen")}
    assert analysed(run, practices=[{"id": "TD-13", "status": "not-seen"}, {"id": "TD-11", "status": "not-seen"}]) == []



# ---- every markdown form of an address, read once (ruling P25) ------------------------------------------------------

# The re-review's repros: an off-list link markdown renders live, which round 1's reader missed.
REPROS = {
    "(a) a backslash before the scheme": "See ](\\https://evil.example/p) now.",
    "(a) a bang before the scheme": "See ](!https://evil.example/p) now.",
    "(a) emphasis around the address": "See ](*https://evil.example/p*) now.",
    "(a) a second paren": "See [t]((https://evil.example/p now.",
    "(b) a definition on the next line": "See [the deck][r].\n\n[r]:\n//evil.example/deck",
    "(b) one slash on the next line": "See [the deck][r].\n\n[r]:\nhttps:/evil.example/deck",
    "(b) another scheme on the next line": "See [the deck][r].\n\n[r]:\nirc://evil.example/room",
    "(b) angle brackets on the next line": "See [the deck][r].\n\n[r]:\n<//evil.example/deck>",
    "(c) https without slashes": "See <https:evil.example/p> now.",
    "(c) an autolink of another scheme": "See <irc://evil.example/room> now.",
    "(d) www after a hyphen": "See x-www.evil.example/p now.",
    "(e) an address inside angle brackets": "See [x](<a https://evil.example/p>) now.",
}


@pytest.mark.parametrize("repro", REPROS)
def test_each_repro_is_refused_by_check_and_by_report(tmp_path, flagged_trace, monkeypatch, repro):
    review = make_review_run(tmp_path, {"flagged": flagged_trace})
    data = copy.deepcopy(VALID)
    data["recommendations"][0].pop("nvidia")
    data["summary"] = [REPROS[repro]]
    write_analysis(review.review_dir, data)
    found = errors(review.review_dir)
    assert [p.where for p in found] == ["summary[0]"], found
    done = cli("report", review.review_dir)
    assert done.returncode == 1 and "summary[0]" in done.stdout, done.stdout + done.stderr
    # And render's own gates, as if check had missed it.
    unchecked(monkeypatch)
    with pytest.raises(ValueError, match="would show or link"):
        report.render(review.review_dir, review_id=REVIEW, batch_label=LABEL)
    assert not (review.review_dir / "report.html").exists() and not (review.review_dir / "summary.md").exists()


def generated(seed: int, count: int) -> list[str]:
    """Markdown that holds an off-list address in a form a renderer links or a reader sees, in random combinations
    (seeded, so the same cases every run). A web address (https?: or www.) may stand anywhere, after any decoration or
    glued after a vetted link; a live scheme other than https, or a protocol-relative start (two / or \\ in any mix),
    only where markdown takes it as a link: a destination, a definition, or (with a scheme) an autolink. The forms
    carry the re-review's axes: lone CR line ends, a definition in a quote, labels with an escaped bracket or across
    lines, and a Unicode space in an autolink's body (ruling P27)."""
    import random

    rng = random.Random(seed)
    web = ["https://", "http://", "HTTPS://", "hTTpS://", "https:", "https:/", "www.", "WWW."]
    linked = ["//", "\\\\", "/\\", "\\/", "irc://", "ircs://", "xmpp:", "mailto:"]
    hosts = ["evil.example", "x.example.org/a/b", "evil.example:8443/p?q=1&r=2", "example.com/(x)"]
    before = ["", " ", "(", "*", "_", "~", "**", "!", "\\", "-", ".", "/", "[", "]", "\"", "'", "`", "x-"]
    glued = ["[the NIM docs](https://docs.nvidia.com/nim/),", "[the NIM docs](https://docs.nvidia.com/nim/)(",
             "https://docs.nvidia.com/nim/<", "[the NIM docs](https://docs.nvidia.com/nim/]((", "\""]
    after = ["", ")", ".", ",", ";", "*", ">", "'s", "...", "\"", "]", ")'s", "!", "?", "*)", "`"]
    links = [
        lambda u: f"[the page]({u})",
        lambda u: f'[the page]({u} "a title")',
        lambda u: f"[the page](<{u}>)",
        lambda u: f"[the page]( {u} )",
        lambda u: f"[the page](\n{u})",
        lambda u: f"![a chart]({u})",
        lambda u: f"[the page][r]\n\n[r]: {u}",
        lambda u: f"[the page][r]\n\n[r]:\n{u}",
        lambda u: f"[the page][r]\n\n- [r]: <{u}>",
        lambda u: f"[the page][r]\r\r[r]: {u}",
        lambda u: f"[the page][r]\n\n>   [r]: {u}",
        lambda u: f"[the page][a\\]b]\n\n[a\\]b]: {u}",
        lambda u: f"[the page][the\npage]\n\n[the\npage]: {u}",
    ]
    autolinks = [lambda u: f"<{u}>", lambda u: f"<{u}\u00a0>"]
    cases = []
    for _ in range(count):
        start = rng.choice(web + linked)
        address, prefix = start + rng.choice(hosts), ""
        if start in web:
            prefix = rng.choice(glued if start.lower() == "www." and rng.random() < 0.2 else before)
            if rng.random() < 0.15 and start[0] in "hH" and not prefix.endswith("\\"):
                address = "&#104;" + address[1:]                    # a character reference markdown decodes
        if rng.random() < 0.15 and ":" in start:
            address = address.replace(":", "\\:", 1)                 # a backslash escape markdown drops
        forms = [*links, *(autolinks if ":" in start and not prefix else [])]
        form = rng.choice([*forms, lambda u: u] if start in web else forms)
        cases.append(rng.choice(["", "See ", "Read: "]) + form(prefix + address + rng.choice(after))
                     + rng.choice(["", " now.", " for the numbers."]))
    return cases


def test_no_off_list_address_survives_the_reader_in_thousands_of_generated_cases():
    vetted = practices.snapshot_urls(snapshot(RULEBOOK))
    survived = [text for text in generated(20261101, 3000)
                if not any(check_module.off_list(address, vetted) for address in check_module.addresses(text))]
    assert survived == [], survived[:10]


@pytest.mark.parametrize("text", [
    "Index it as bar[0](b:2) in the config.",
    "The report lands in report.v2.md beside the trace.",
    "Every call runs on gpt-4.1-mini, through langgraph@0.2.1.",
    "[ERROR]: tool failed.",
    "Serve the API over https:// only.",
    "The model listens on localhost:8000/v1.",
    f"Follow [the guide]({SOURCE})'s advice, then [NIM](https://docs.nvidia.com/nim/)—the docs say why.",
])
def test_ordinary_prose_is_no_address(run, text):
    assert analysed(run, summary=[text]) == []


def test_html_text_is_unescaped_once(tmp_path):
    """The report's text is HTML, unescaped once: a span named for its endpoint keeps &region as it is (a second
    unescape would read ®ion), and the trace's own address stands."""
    name = "GET https://api.example.com/v1/items?id=1&region=us"
    endpoint = ("tool-endpoint-01", "root-span-0001", "TOOL", name, 1.0, 2.0, {"output": {"content": "ok"}})
    review = make_review_run(tmp_path, {"named": build_trace([ROOT, gen(1, tools=[SEARCH]), endpoint])})
    write_analysis(review.review_dir, ENDPOINT_REVIEW)
    done = cli("report", review.review_dir)
    assert done.returncode == 0, done.stdout + done.stderr
    assert name in report._visible_text((review.review_dir / "report.html").read_text())


ENDPOINT_REVIEW = {
    "title": "A review", "level": "public", "audience": "customer", "summary": ["One turn, one tool call."],
    "harness": {"lanes": [{"name": "Agent", "steps": [{"label": "Model"}]}]},
    "findings": [{"id": "F1", "title": "A tool named for its endpoint", "dimension": "tools", "severity": "low",
                  "confidence": "likely", "detail": "Its span carries the address.",
                  "evidence": [{"observation": "tool-endpoint-01"}]}],
    "recommendations": [{"id": "R1", "title": "Name the tool", "priority": "later", "effort": "S", "addresses": ["F1"],
                         "steps": ["Name the span for the tool."], "expected": "Clearer.", "stack": "none",
                         "stack_why": NO_STACK_WHY}]}


@pytest.mark.parametrize("label", ["tools", "agents", "docs", "claude", "en"])
def test_the_label_is_skipped_only_where_it_stands(tmp_path, flagged_trace, label):
    """The user's label is skipped where the summary writes it, not wherever its word appears: the vetted page of
    Anthropic's tool docs holds "tools", "agents", "docs", "claude" and "en"."""
    define_tools = RULES["TD-01"].sources[0].url
    review = make_review_run(tmp_path, {"flagged": flagged_trace}, label=label)
    data = copy.deepcopy(VALID)
    data["recommendations"][0].pop("nvidia")
    data["suggestions"] = [{**SUGGESTION, "text": f"Share [Anthropic's tool guide]({define_tools}) with the team."}]
    write_analysis(review.review_dir, data)
    done = cli("report", review.review_dir)
    assert done.returncode == 0, done.stdout + done.stderr
    assert define_tools in (review.review_dir / "summary.md").read_text()


def test_the_traces_own_addresses_are_found_once_not_per_address():
    """Ruling P25: the digest's addresses are read once, as a set, so many shown addresses against a large digest stay
    fast; and they excuse only the page's text, never a link."""
    import time

    digest = {"traces": [{"name": f"span {i} https://api.example.com/v1/items/{i}"} for i in range(5000)]
              + [{"note": "no address here at all"} for _ in range(100000)]}
    shown = " ".join(f"https://api.example.com/v1/items/{i}" for i in range(5000))
    page = f"<p>{shown}</p><a href=\"https://api.example.com/v1/items/1\">one</a>"
    started = time.perf_counter()
    found = report._page_off_list(page, digest, frozenset())
    assert time.perf_counter() - started < 3.0
    assert found == ["https://api.example.com/v1/items/1"]


# ---- the reader held to the reproduced classes, without false refusals, in linear time (ruling P27) -----------------

P27_REPROS = {
    # W: a www. glued after a vetted link or address is read (round 2 skipped it inside the address before it).
    "W after a link and a comma": "See [the NIM docs](https://docs.nvidia.com/nim/),www.evil.example/p now.",
    "W after a link and a paren": "See [the NIM docs](https://docs.nvidia.com/nim/)(www.evil.example/p now.",
    "W after a link and a quote": 'See [the NIM docs](https://docs.nvidia.com/nim/)"www.evil.example/p now.',
    "W after a link and brackets": "See [the NIM docs](https://docs.nvidia.com/nim/]((www.evil.example/p) now.",
    "W after an address and <": "See https://docs.nvidia.com/nim/<www.evil.example/p now.",
    # U: an autolink's body holds Unicode spaces; only ASCII controls, space, < and > end it.
    "U xmpp with a no-break space": "See <xmpp:evil.example/p > now.",
    "U irc with an em space": "See <irc://evil.example/room > now.",
    # A destination's body holds Unicode spaces too (CommonMark): it walks out of NVIDIA's organization here.
    "U a destination with a no-break space": "See [t](https://github.com/NVIDIA/x /../../evilorg) now.",
    # E: an email autolink's local part, as CommonMark has it.
    "E a # in the local part": "See <a#@evil.example> now.",
    # D: definitions with an escaped label, lone CR line ends, a quote's indent, and a label across lines.
    "D an escaped label": "See [the deck][a\\]b].\n\n[a\\]b]: //evil.example/deck \"t\"",
    "D lone CR line ends": "See [the deck][r].\r\r[r]: //evil.example/deck \"t\"",
    "D in a quote, indented": "See [the deck][r].\n\n>   [r]: //evil.example/deck",
    "D a label across lines": "See [the deck][the\ndeck].\n\n[the\ndeck]: //evil.example/deck",
}


@pytest.mark.parametrize("repro", P27_REPROS)
def test_each_reproduced_class_is_refused_by_check_and_by_report(tmp_path, flagged_trace, monkeypatch, repro):
    review = make_review_run(tmp_path, {"flagged": flagged_trace})
    data = copy.deepcopy(VALID)
    data["recommendations"][0].pop("nvidia")
    data["suggestions"] = [{**SUGGESTION, "text": P27_REPROS[repro]}]          # a field only summary.md shows
    write_analysis(review.review_dir, data)
    found = errors(review.review_dir)
    assert [p.where for p in found] == ["suggestions[0].text"], found
    done = cli("report", review.review_dir)
    assert done.returncode == 1 and "suggestions[0].text" in done.stdout, done.stdout + done.stderr
    unchecked(monkeypatch)
    with pytest.raises(ValueError, match="the summary would show or link"):
        report.render(review.review_dir, review_id=REVIEW, batch_label=LABEL)


@pytest.mark.parametrize("text", [
    # Version strings: an email's domain ends in a letter, read whole (GFM's findEmail), so none of these is one.
    "Pin mypkg@1.2.3-beta.4 until the fix lands.",
    "Use mypkg@2.0.0-rc.1, numpy@1.26.4rc1 and triton@24.05-py3.",
    "The agent runs agent@2024.10.post1 on cuda@12.4.1-devel-ubuntu22.04.",
    # Schemes a renderer doesn't keep live are text.
    "Call handlers[0](data: Buffer) once.",
    "The entry point is <file:main.py>.",
    "[Note]: data: the tool returns JSON",
    "Never [run](javascript:alert(1)) from a tool.",
    # A link whose text is its own vetted address.
    f"Source: [{SOURCE}]({SOURCE})",
])
def test_no_false_refusal_on_ordinary_content(run, text):
    assert analysed(run, summary=[text]) == []


@pytest.mark.parametrize("name", ["deploy mypkg@1.2.3-rc.1", "agent@2024.10.post1 run", "triton@24.05-py3 server",
                                  "deploy svc@build.x"])
def test_the_traces_own_version_strings_and_addresses_render(tmp_path, name):
    """A span name is the customer's material. A version string is no address, and a name GFM would read as an email
    (svc@build.x) is the digest's own reading, exempt in the report's text."""
    endpoint = ("tool-endpoint-01", "root-span-0001", "TOOL", name, 1.0, 2.0, {"output": {"content": "ok"}})
    review = make_review_run(tmp_path, {"named": build_trace([ROOT, gen(1, tools=[SEARCH]), endpoint])})
    write_analysis(review.review_dir, ENDPOINT_REVIEW)
    done = cli("report", review.review_dir)
    assert done.returncode == 0, done.stdout + done.stderr
    assert name in report._visible_text((review.review_dir / "report.html").read_text())


N = 200_000
SHAPES = {
    "spaces after a destination": "](" + " " * N + ")",
    "spaces after a definition": "[a]:" + " " * N,
    "www. repeated": "www." * (N // 4),
    "]( repeated": "](" * (N // 2),
    "dots in a path": "https://x.example/" + "." * N + "x",
    "parens after a host": "https://a" + ")" * N + "x",
    "https: repeated": "https:" * (N // 6),
    "[a]( repeated": "[a](" * (N // 4),
    "](https://a repeated, 1.6M characters": "](https://a" * (1_600_000 // 11),
}


@pytest.mark.parametrize("reader", ["check", "traced"])
@pytest.mark.parametrize("shape", SHAPES)
def test_the_reader_takes_linear_time_on_crafted_text(shape, reader):
    """The re-review's adversarial shapes, at 200,000 characters, through check's reader and the report's reading of
    the digest: each well under a second (round 2's took up to minutes)."""
    import time

    text = SHAPES[shape]
    started = time.perf_counter()
    if reader == "check":
        check_module.addresses(text)
    else:
        report._traced({"traces": [{"name": text}]})
    assert time.perf_counter() - started < 1.0


# ---- no regression against 831ad8b (ruling P28) ---------------------------------------------------------------------

P28_REPROS = {
    # A scheme glued after a letter is read (remark skips it, then links the www. inside).
    "a letter before https": ("See xhttps://www.evil.example/p now.", "www.evil.example/p"),
    "a word before https": ("See abchttps://www.evil.example/p now.", "www.evil.example/p"),
    "a letter before http": ("See fhttp://www.evil.example/p now.", "www.evil.example/p"),
    "upper case": ("See Xhttps://WWW.evil.example/p now.", "WWW.evil.example/p"),
    "in parentheses": ("See (xhttps://www.evil.example/p) now.", "www.evil.example/p"),
    "after a vetted link": ("See [NIM](https://docs.nvidia.com/nim/);xhttp://www.evil.example/p now.",
                            "www.evil.example/p"),
    # An email inside emphasis, whose closers end its domain.
    "an email in _": ("Ask _jane@evil.example_ for the export.", "mailto:_jane@evil.example"),
    "an email in __": ("Ask __jane@evil.example__ for the export.", "mailto:__jane@evil.example"),
    "an email in *_": ("Ask *_jane@evil.example_* for the export.", "mailto:_jane@evil.example"),
    "an email in ___": ("Ask ___jane@evil.example___ for the export.", "mailto:___jane@evil.example"),
    "an email in (_": ("Ask (_jane@evil.example_) for the export.", "mailto:_jane@evil.example"),
    "an email in **_": ("Ask **_jane@evil.example_** for the export.", "mailto:_jane@evil.example"),
    # An email's domain ends at a "." that no letter or digit follows.
    "an email's dot trail": ("Write to a@evil.example._1 today.", "mailto:a@evil.example"),
    # A label holds a backslash right before a line end, with LF, CR or CRLF.
    "a label's backslash before LF": ("See [the deck][x\\\ny].\n\n[x\\\ny]: //evil.example/deck\n\nMore.",
                                      "//evil.example/deck"),
    "a label's backslash before CR": ("See [the deck][x\\\ry].\r\r[x\\\ry]: //evil.example/deck\r\rMore.",
                                      "//evil.example/deck"),
    "a label's backslash before CRLF": ("See [the deck][x\\\r\ny].\r\n\r\n[x\\\r\ny]: //evil.example/deck\r\n\r\nMore.",
                                        "//evil.example/deck"),
}


@pytest.mark.parametrize("repro", P28_REPROS)
def test_each_round_3_regression_is_read_and_refused(tmp_path, flagged_trace, repro):
    text, address = P28_REPROS[repro]
    vetted = practices.snapshot_urls(snapshot(RULEBOOK))
    assert address in check_module.addresses(text) and check_module.off_list(address, vetted)
    review = make_review_run(tmp_path, {"flagged": flagged_trace})
    data = copy.deepcopy(VALID)
    data["recommendations"][0].pop("nvidia")
    data["suggestions"] = [{**SUGGESTION, "text": text}]                       # a field only summary.md shows
    write_analysis(review.review_dir, data)
    assert [p.where for p in errors(review.review_dir)] == ["suggestions[0].text"]
    done = cli("report", review.review_dir)
    assert done.returncode == 1 and "suggestions[0].text" in done.stdout, done.stdout + done.stderr


# ---- the last round: GFM's two email readers, and no letter-glued scheme (ruling P29) -------------------------------

P29_EMAILS = {
    # mdast's regex reads the whole run, where a label may start with _ or -.
    "a label after ._": ("Ask jane@mail._corp.evil-domain.com for the export.", "mail._corp.evil-domain.com"),
    "a DMARC-style label": ("Ask jane@mx._dmarc.evil-domain.org for the export.", "mx._dmarc.evil-domain.org"),
    "a digit before ._": ("Ask a@e.co1._x for the export.", "e.co1._x"),
    "a short ._ label": ("Ask ev@il._b for the export.", "il._b"),
    "a label after .-": ("Ask a@b.-c.d for the export.", "b.-c.d"),
    # An emphasis closer ends the domain, whatever follows it.
    "a closer then -": ("Ask _jane@evil-domain.com_- for the export.", "evil-domain.com"),
    "a closer then - in parentheses": ("Ask (_jane@evil-domain.com_-) for the export.", "evil-domain.com"),
    "a closer then -1": ("Ask _jane@evil-domain.com_-1 for the export.", "evil-domain.com"),
    "a closer then .1": ("Ask _jane@evil-domain.com_.1 for the export.", "evil-domain.com"),
    "a double closer then -": ("Ask __jane@evil-domain.com__- for the export.", "evil-domain.com"),
    "a closer then - in stars": ("Ask *_jane@evil-domain.com_-* for the export.", "evil-domain.com"),
}


@pytest.mark.parametrize("repro", P29_EMAILS)
def test_an_email_either_gfm_reader_links_is_read_and_refused(tmp_path, flagged_trace, repro):
    text, domain = P29_EMAILS[repro]
    vetted = practices.snapshot_urls(snapshot(RULEBOOK))
    read = [a for a in check_module.addresses(text) if a.startswith("mailto:") and a.endswith("@" + domain)]
    assert read and check_module.off_list(read[0], vetted), check_module.addresses(text)
    review = make_review_run(tmp_path, {"flagged": flagged_trace})
    data = copy.deepcopy(VALID)
    data["recommendations"][0].pop("nvidia")
    data["suggestions"] = [{**SUGGESTION, "text": text}]                       # a field only summary.md shows
    write_analysis(review.review_dir, data)
    assert [p.where for p in errors(review.review_dir)] == ["suggestions[0].text"]
    done = cli("report", review.review_dir)
    assert done.returncode == 1 and "suggestions[0].text" in done.stdout, done.stdout + done.stderr


@pytest.mark.parametrize("text", [
    "Pin aiohttp:3.9.1 in the image.",
    "Set fasthttp:true in the config.",
    "The client logs libhttps:handshake on each call.",
    "Build from myrepo/aiohttp:3.9 for now.",
    "The trace names the step xhttp:call.",
])
def test_a_letter_glued_scheme_is_no_address(run, text):
    """GFM links a scheme only after whitespace or punctuation: an identifier ending in http(s) is text."""
    assert analysed(run, summary=[text]) == []


# ---- raw HTML: an attribute that holds a destination is an address (item 2) -----------------------------------------

# summary.md carries the analysis' text as it is, and GitHub and GitLab render raw HTML in it: an attribute's
# destination is live, scheme or none, quoted or not, its character references decoded as a browser decodes them.
HTML_REPROS = {
    "an image's src, unquoted": ("Tool results are sent escaped <img src=//evil.example/pixel.png>",
                                 "//evil.example/pixel.png"),
    "a link's href, quoted": ('Details: <a href="//evil.example/login">sign in</a>', "//evil.example/login"),
    "a link's href, single-quoted": ("See <a href='//evil.example/login'>here</a>.", "//evil.example/login"),
    "a backslashed host": ('See <img src="\\\\evil.example/a.png">.', "\\\\evil.example/a.png"),
    "upper case, spaced": ('See <A HREF = "//evil.example/x">x</A>.', "//evil.example/x"),
    "a srcset's second candidate": ('<img srcset="pixel.png 1x, //evil.example/2x.png 2x">',
                                    "//evil.example/2x.png"),
    "a form's action": ('<form action="//evil.example/post"><button formaction=//evil.example/b>go</button></form>',
                        "//evil.example/post"),
    "a button's formaction": ("<button formaction=//evil.example/b>go</button>", "//evil.example/b"),
    "a video's poster": ("<video poster=//evil.example/p.png></video>", "//evil.example/p.png"),
    "an object's data": ('<object data="//evil.example/o.svg"></object>', "//evil.example/o.svg"),
    "a background": ("<table background=//evil.example/bg.png></table>", "//evil.example/bg.png"),
    "a quote's cite": ('<blockquote cite="//evil.example/q">A quote.</blockquote>', "//evil.example/q"),
    "character references": ('<img src="&#47;&#x2F;evil.example/r.png">', "//evil.example/r.png"),
    "a line end inside": ('<img src="/&#10;/evil.example/n.png">', "//evil.example/n.png"),
    "spaces around": ('<img src="  //evil.example/s.png ">', "//evil.example/s.png"),
    "a scheme written out": ('<img src="https://evil.example/w.png">', "https://evil.example/w.png"),
}


@pytest.mark.parametrize("repro", HTML_REPROS)
def test_an_html_attributes_destination_is_an_address(repro):
    text, address = HTML_REPROS[repro]
    vetted = practices.snapshot_urls(snapshot(RULEBOOK))
    found = check_module.addresses(text)
    assert address in found and check_module.off_list(address, vetted), found


@pytest.mark.parametrize("repro", HTML_REPROS)
def test_raw_html_with_an_off_list_destination_is_refused_by_check_and_by_report(tmp_path, flagged_trace,
                                                                               monkeypatch, repro):
    """Item 2: a finding's title and a summary line are where e10 planted raw HTML: check refuses the destination, as
    any off-list address, and render's own summary gate does too, as if check had missed it."""
    text, _ = HTML_REPROS[repro]
    review = make_review_run(tmp_path, {"flagged": flagged_trace})
    data = copy.deepcopy(VALID)
    data["recommendations"][0].pop("nvidia")
    data["findings"][0]["title"] = text
    data["summary"] = [*data["summary"], text]
    write_analysis(review.review_dir, data)
    found = errors(review.review_dir)
    assert sorted({p.where for p in found}) == ["F1.title", "summary[2]"], found
    unchecked(monkeypatch)
    with pytest.raises(ValueError, match="would show or link"):
        report.render(review.review_dir, review_id=REVIEW, batch_label=LABEL)
    assert not (review.review_dir / "summary.md").exists() and not (review.review_dir / "report.html").exists()


@pytest.mark.parametrize("text", [
    '<img src="pixel.png" alt="a chart">', "<a href='#F1'>F1</a>", '<a href="/accounts/acme">the app</a>',
    "Set data = 3 and src = the export.", '<img src="https://docs.nvidia.com/nim/a.png">', "<data value=//x>",
])
def test_an_html_attribute_with_no_address_or_a_listed_one_is_text(run, text):
    """A relative page, an anchor, prose, NVIDIA's documentation, and an attribute that holds no destination (value)
    are no off-list address."""
    vetted = practices.snapshot_urls(snapshot(RULEBOOK))
    assert not any(check_module.off_list(address, vetted) for address in check_module.addresses(text)), text


ATTRIBUTE_SHAPES = {
    "src=\" repeated, never closed": 'src="' * (N // 5),
    "href= repeated": "href=" * (N // 5),
    "srcset with many candidates": 'srcset="' + "a 1x, " * (N // 6) + '"',
    "a long unquoted value": "src=" + "/" * N,
    "data = with spaces": "data" + " " * N + "=",
}


@pytest.mark.parametrize("reader", ["check", "traced"])
@pytest.mark.parametrize("shape", ATTRIBUTE_SHAPES)
def test_the_attribute_reader_takes_linear_time(shape, reader):
    import time

    text = ATTRIBUTE_SHAPES[shape]
    started = time.perf_counter()
    if reader == "check":
        check_module.addresses(text)
    else:
        report._traced({"traces": [{"name": text}]})
    assert time.perf_counter() - started < 1.0
