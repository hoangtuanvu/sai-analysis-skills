"""A review's suggested revisions (spec 2026-11-01-trace-revisions §3): `check` holds each one to the traces it
revises. Its finding and rules exist; its `at` is a span of the review's traces, read as `show` reads it; a passage's
`current` is that span's masked text, copied exactly and within the report's reach; a tool revision names a tool of
the span's list and keeps its shape; the sizes are bounded; and the prose rules hold, with the two carve-outs for the
customer's own addresses. Synthetic traces only."""

import copy
import json
import re

import pytest
import yaml
from sai_trace.check import check
from sai_trace.privacy import hidden_by_the_dump
from sai_trace.review import TraceChanged
from sai_trace.revisions import REACH, masked_text_at

from tests.practice_traces import ANTHROPIC_SEARCH, ROOT, SEARCH, THREE, gen
from tests.traces import (PUBLIC_LINK, REFERENCES, REPEATED_LINE, SEARCH_TOOL, VALID, build_trace, cli,
                          fake_resolve, make_review_run, make_run, write_analysis)

PREDATES = ("this review's digest predates the best-practice checks: it has no rules to judge or cite, so leave "
            "practices out")
PLANTED = "https://www.example.com/planted"
NOT_JSON = "): write the tool's full definition as JSON, in the shape the trace writes it"

# Two findings the revisions below fix, beside VALID's F1, all three addressed by R1.
FINDINGS = [
    {"id": "F2", "title": "The tools say too little", "dimension": "tools", "severity": "medium",
     "confidence": "confirmed", "practices": ["TD-01"], "detail": "Each tool's description is one short sentence.",
     "evidence": [{"trace": "flagged", "observation": "gen-client-0002"}]},
    {"id": "F3", "title": "The system prompt repeats one rule", "dimension": "context", "severity": "low",
     "confidence": "confirmed", "detail": "One line appears three times, in capitals.",
     "evidence": [{"trace": "flagged", "flag": "duplicate-prompt-lines"}]},
]
REPEATED = "\n".join([REPEATED_LINE] * 3)
BETTER_SEARCH = {"type": "function", "function": {
    "name": "search",
    "description": ("Search the café guide. Takes q, the words to look for, and returns text from the guide, as text "
                    "content blocks. Use it before answering a question about cafés."),
    "parameters": {"type": "object", "properties": {"q": {"type": "string", "description": "What to look for."}},
                   "required": ["q"]}}}


def at(path: str | None = "messages.0.content", observation: str = "gen-client-0002", *, trace: str = "flagged",
       field: str = "input", **more) -> dict:
    return {"trace": trace, "observation": observation, "field": field, "path": path, **more}


def tool_revision(**changes) -> dict:
    """V1: the flagged trace's search tool, its definition rewritten in full (OpenAI's shape, as the trace has it)."""
    revision = {"id": "V1", "kind": "tool", "finding": "F2", "practices": ["TD-01", "TD-02"],
                "at": at("tools", tool="search"), "suggested": json.dumps(BETTER_SEARCH, ensure_ascii=False, indent=2),
                "why": "Says what search returns and when to use it, and describes q."}
    return {**revision, **changes}


def passage(**changes) -> dict:
    """V2: three lines of the flagged trace's system prompt, said once."""
    revision = {"id": "V2", "kind": "passage", "finding": "F3", "at": at(), "current": REPEATED,
                "suggested": "Answer in the language of the user's message, and only in that language.",
                "why": "Says the rule once, plainly, where the prompt repeats it three times in capitals."}
    return {**revision, **changes}


def outline(**changes) -> dict:
    """V3: the guide skill, which the flagged trace's history holds only cut short, as a structure."""
    revision = {"id": "V3", "kind": "outline", "finding": "F1", "practices": ["TR-02"], "at": at("messages.3.content"),
                "suggested": "# The guide skill, in parts\n1. When to use it\n2. Its steps, one line each\n"
                             "3. Its references, each read when a step needs it",
                "why": "The skill reaches the model cut short; in parts, each part loads whole."}
    return {**revision, **changes}


def analysis(*revisions) -> dict:
    data = copy.deepcopy(VALID)
    data["findings"] += copy.deepcopy(FINDINGS)
    data["recommendations"][0]["addresses"] = ["F1", "F2", "F3"]
    data["revisions"] = copy.deepcopy(list(revisions))
    return data


def errors(run, **kwargs) -> list:
    return [p for p in check(run, fake_resolve, **kwargs) if p.level == "error"]


def said(found: list) -> set[tuple[str, str]]:
    return {(p.where, p.message) for p in found}


def revised(review, *revisions, **kwargs) -> set[tuple[str, str]]:
    """What check refuses in the analysis with these revisions, in the review folder: (where, message) pairs."""
    write_analysis(review.review_dir, analysis(*revisions))
    return said(errors(review.review_dir, **kwargs))


@pytest.fixture
def review(tmp_path, flagged_trace):
    """The flagged trace's file, and a review folder of it with its digest, as `digest` makes one."""
    return make_review_run(tmp_path, {"flagged": flagged_trace})


# A trace whose model calls offer the search tool written in each of the four shapes the engine reads.
MCP_SCHEMA = "http://json-schema.org/draft-07/schema#"
MCP_SEARCH = {"name": "search", "description": THREE,
              "inputSchema": {"$schema": MCP_SCHEMA, "type": "object",
                              "properties": {"q": {"type": "string", "description": "What."}}}}
BARE_SEARCH = {"name": "search", "description": THREE,
               "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}
SHAPES = {"gen-0001": SEARCH, "gen-0002": ANTHROPIC_SEARCH, "gen-0003": MCP_SEARCH, "gen-0004": BARE_SEARCH}


def shapes_trace() -> dict:
    return build_trace([ROOT, *(gen(n, tools=[definition]) for n, definition in enumerate(SHAPES.values(), 1))],
                       trace_id="trace-shapes-0001")


@pytest.fixture
def shaped(tmp_path, flagged_trace):
    """The flagged trace and the shapes trace in a review of their own (beside `review`'s, when a test takes both)."""
    return make_review_run(tmp_path / "shaped", {"flagged": flagged_trace, "shapes": shapes_trace()})


def described(definition: dict, description: str) -> dict:
    """`definition`, in its own shape, with another description."""
    out = copy.deepcopy(definition)
    (out["function"] if "function" in out else out)["description"] = description
    return out


# ---- what passes ---------------------------------------------------------------------------------------------------

def test_a_valid_revision_of_each_kind_passes(review):
    data = analysis(tool_revision(), passage(), outline())
    # A documentation link for a pointer, as the command line below needs: it has no resolver for a ref.
    data["recommendations"][0]["nvidia"] = [{"url": "https://docs.nvidia.com/nim/large-language-models/latest/",
                                             "title": "NIM for LLMs", "why": "an example"}]
    write_analysis(review.review_dir, data)
    problems = check(review.review_dir, fake_resolve)
    assert [p for p in problems if p.level == "error"] == []
    assert [p for p in problems if re.match(r"V\d|revisions", p.where)] == []
    # The command line finds the review's traces the same way.
    done = cli("check", review.review_dir)
    assert done.returncode == 0 and "check: 0 errors" in done.stdout, done.stdout + done.stderr


def test_an_analysis_without_revisions_is_unchanged(tmp_path, flagged_trace):
    """No revisions block, no trace read: a folder without a review.json checks as it always has, and so does a review
    whose trace files are gone. An empty block is no block."""
    (tmp_path / "bare").mkdir()
    bare = make_run(tmp_path / "bare", {"flagged": flagged_trace})
    write_analysis(bare, VALID)
    assert check(bare, fake_resolve) == []
    review = make_review_run(tmp_path / "review", {"flagged": flagged_trace})
    write_analysis(review.review_dir, VALID)
    assert check(review.review_dir, fake_resolve) == []
    for path in review.traces.glob("*.json"):
        path.unlink()
    assert check(review.review_dir, fake_resolve) == []
    write_analysis(review.review_dir, {**VALID, "revisions": []})
    assert check(review.review_dir, fake_resolve) == []


# ---- the finding, the rules and the span ----------------------------------------------------------------------------

def test_refuses_an_unknown_finding_or_rule(review):
    assert revised(review, passage(finding="F9")) == {("V2", "fixes F9, which isn't a finding")}
    assert revised(review, passage(finding=None)) == {("V2", "needs a finding: the id of the finding it fixes, like F1")}
    assert revised(review, passage(practices=["TD-01", "XX-99"])) == {("V2", "no rule XX-99 in the digest's rulebook")}
    # A digest made before the rulebook has no rules to cite.
    digest = json.loads((review.review_dir / "digest.json").read_text())
    digest.pop("practices")
    for trace in digest["traces"]:
        trace.pop("practices")
        trace.pop("definitions", None)
    (review.review_dir / "digest.json").write_text(json.dumps(digest))
    assert ("V1", PREDATES) in revised(review, tool_revision())


@pytest.mark.parametrize("change, where, words", [
    ({"at": at(trace="nosuch")}, "V2.at", "no trace 'nosuch' in the digest"),
    ({"at": at(observation="gen-client")}, "V2.at",
     "no observation 'gen-client' in trace flagged: give its full id, as digest.md lists it"),
    ({"at": at(field="metadata")}, "V2.at", "field must be input or output"),
    ({"at": at("messages.99.content")}, "V2.at", "copy the path you read with `show --path`"),
    ({"at": at(path=None)}, "V2.at", "path must be text"),
    ({"at": {**at(), "line": 3}}, "V2.at", "line: at takes trace, observation, field, path and tool"),
    ({"at": at(tool="search")}, "V2.at", "only a tool revision names a tool"),
    ({"at": None}, "V2", "needs at: "),
    ({"at": at("messages.0")}, "V2", "a passage revises text, and messages.0 of gen-client-0002 is a mapping: point "
                                     "`at` at a string, such as messages.0.content"),
    ({"at": at("", "root-span-0001", field="output")}, "V2.at",
     "the output of root-span-0001 holds no text to revise: point `at` at text, a message or a tool list"),
    ({"lines": 3}, "V2", "lines: a revision takes id, kind, finding, practices, at, current, suggested and why"),
    ({"kind": "rewrite"}, "V2", "kind must be tool, passage or outline"),
    ({"id": "R1"}, "revisions[0]", "id must look like V1"),
    ({"why": " "}, "V2", "needs a why"),
    ({"suggested": None}, "V2", "needs suggested"),
])
def test_refuses_an_at_that_does_not_resolve(review, change, where, words):
    """`at` names a span of the review's traces as digest.md writes it (a trace's label, an observation's full id),
    a field and a path `show` can follow; and a revision is held to its shape."""
    found = revised(review, passage(**change))
    assert any(place == where and words in message for place, message in found), found


def test_refuses_an_at_outside_the_reviews_traces(tmp_path, flagged_trace, review):
    # A trace file gone since the review was digested: its span is gone with it.
    gone = review.traces / "flagged.json"
    gone.unlink()
    assert revised(review, passage()) == {("V2.at", f"trace flagged's file isn't there any more: {gone}")}
    # A folder without a review.json has no traces to hold a revision to.
    (tmp_path / "bare").mkdir()
    bare = make_run(tmp_path / "bare", {"flagged": flagged_trace})
    write_analysis(bare, analysis(passage()))
    found = errors(bare)
    assert [(p.where, "a review folder that `sai-trace digest` made" in p.message) for p in found] == [
        ("revisions", True)]


def test_a_review_of_one_trace_of_a_file_reaches_no_other_trace_of_it(tmp_path, flagged_trace):
    """A review digested with --trace picking one of a file's two traces can't reach the other's observations: not
    through `show`, by its id or a prefix of it, nor through a revision's `at`, by the other trace's label or by its
    observation's id under the covered trace's label."""
    first = build_trace([ROOT, gen(1, system="The first trace's prompt.")], trace_id="trace-pair-0001")
    second = build_trace([("root-span-0002", None, "SPAN", "turn", 0.0, 60.0, {}),
                          gen(2, system="The second trace's prompt.", parent="root-span-0002")],
                         trace_id="trace-pair-0002")
    review = make_review_run(tmp_path, {"flagged": flagged_trace, "pair": {"data": [first, second]}},
                             select=[("flagged", 1), ("pair", 1)])
    covered = cli("show", review.review_dir, "gen-0001", "--path", "messages.0.content")
    assert covered.returncode == 0 and covered.stdout.strip() == "The first trace's prompt.", covered.stderr
    for observation in ("gen-0002", "gen-0002"[:7]):
        other = cli("show", review.review_dir, observation, "--path", "messages.0.content")
        assert "second trace" not in other.stdout, observation
    assert cli("show", review.review_dir, "gen-0002").stderr.strip() == (
        "error: no observation 'gen-0002' in this review's traces")
    current = "The second trace's prompt."
    assert revised(review, passage(at=at(observation="gen-0002", trace="pair#2"), current=current)) == {
        ("V2.at", "no trace 'pair#2' in the digest: use a trace's label, as digest.md writes it")}
    assert revised(review, passage(at=at(observation="gen-0002", trace="pair#1"), current=current)) == {
        ("V2.at", "no observation 'gen-0002' in trace pair#1: give its full id, as digest.md lists it")}
    assert masked_text_at(review.review_dir, at(observation="gen-0002", trace="pair#2")) is None


def test_refuses_an_at_in_a_trace_file_changed_since_the_digest(review, flagged_trace):
    """A revision is held to, and the report shows beside it, only text that was digested: a trace file whose bytes
    aren't those `digest` read (the SHA-256 review.json keeps) is refused, even with the same traces in it."""
    path = review.traces / "flagged.json"
    path.write_text(json.dumps(flagged_trace))                     # written again, alike: still the file digested
    assert revised(review, passage()) == set()
    path.write_text(json.dumps(flagged_trace, indent=1))
    changed = f"{path} changed since it was digested: digest it again into a new folder"
    assert revised(review, passage(), tool_revision()) == {("V2.at", changed), ("V1.at", changed)}
    with pytest.raises(TraceChanged, match="changed since it was digested"):
        masked_text_at(review.review_dir, at())                   # the report's text now: refused, never left out


def test_refuses_a_current_that_is_not_in_the_span(review):
    missing = ("V2", "current isn't in messages.0.content of gen-client-0002 as `show` prints it: copy it from "
                     "`show --path messages.0.content`, never retype it")
    assert revised(review, passage(current=REPEATED.lower())) == {missing}
    # Text from another span of the trace.
    assert revised(review, passage(current="[Mon 2026-01-05 09:00] Find cafés")) == {missing}
    # A current that isn't there is refused for that, and its links don't matter.
    assert revised(review, passage(current=f"See {PLANTED} first.")) == {missing}
    # YAML's | adds a line end the text may not have there: the message says so.
    found = revised(review, passage(current="# Role\nYou help travellers find cafés.\nNOTE:\n"))
    assert [message for _, message in found if "|-" in message], found
    assert revised(review, passage(current=None)) == {
        ("V2", "a passage needs current: the lines it revises, copied from `show --path`")}
    assert ("V1", "only a passage takes current: a tool is found by its name, an outline needs none") in revised(
        review, tool_revision(current="search"))


def test_refuses_a_passage_past_twenty_thousand_characters_and_says_write_an_outline(tmp_path, flagged_trace):
    """Review Focus 5: the report and `show` reach the first 20,000 characters of a string, counted in UTF-16 code
    units. A passage must lie within them; past them, an outline takes its place."""
    rules = "".join(f"Rule {i:03d}: keep each answer short.\n" for i in range(600))   # 34 characters a line
    late = rules + "# Late rules\nCite the guide's page for every café.\n"
    edge = "Rule E: end at the edge."
    edged = "x" * (REACH - len(edge)) + edge + "\nAfter the edge.\n"
    astral = "😀" * 10_001 + "\nRule A: cite the guide.\n"          # within 20,000 code points, past 20,000 units
    long_trace = build_trace([ROOT, gen(1, system=late), gen(2, system=edged), gen(3, system=astral)],
                             trace_id="trace-long-0001")
    review = make_review_run(tmp_path, {"flagged": flagged_trace, "long": long_trace})
    starts = ("V2", "V2's passage starts past the first 20,000 characters of messages.0.content: write an outline "
                    "instead.")
    runs = ("V2", "V2's passage runs past the first 20,000 characters of messages.0.content, where the report and "
                  "`show` stop: end it sooner, or write an outline instead.")

    def refused(current: str, observation: str = "gen-0001") -> set:
        return revised(review, passage(at=at(observation=observation, trace="long"), current=current))

    assert refused("Rule 000: keep each answer short.\nRule 001: keep each answer short.") == set()
    assert refused("Rule 588: keep each answer short.") == {runs}                  # 19,992 to 20,025
    assert refused("Rule 589: keep each answer short.") == {starts}
    assert refused("# Late rules") == {starts}
    assert refused(edge, "gen-0002") == set()                                      # ends at 20,000 exactly
    assert refused("After the edge.", "gen-0002") == {starts}
    assert refused("Rule A: cite the guide.", "gen-0003") == {starts}
    # An outline of the same text is what fits.
    assert revised(review, outline(at=at(observation="gen-0001", trace="long"))) == set()
    # The text a revision's left side shows is cut where the report cuts it, never through a character.
    assert REACH == 20_000
    assert masked_text_at(review.review_dir, at(observation="gen-0001", trace="long")) == late[:REACH]
    assert masked_text_at(review.review_dir, at(observation="gen-0003", trace="long")) == "😀" * 10_000


def test_refuses_a_current_of_more_than_forty_lines(tmp_path, flagged_trace):
    rules = "".join(f"Rule {i:03d}: keep each answer short.\n" for i in range(100))
    review = make_review_run(tmp_path, {"flagged": flagged_trace,
                                        "long": build_trace([ROOT, gen(1, system=rules)], trace_id="trace-long-0001")})
    lines = rules.splitlines()

    def refused(current: str) -> set:
        return revised(review, passage(at=at(observation="gen-0001", trace="long"), current=current))

    assert refused("\n".join(lines[:40])) == set()
    assert refused("\n".join(lines[:41])) == {
        ("V2", "current runs to 41 lines; a passage revises at most 40: revise fewer, or write an outline")}


def test_current_may_hold_a_masked_value(review):
    """Review Focus 2: `show` masks the email and the phone in the system prompt's memory, so `current` holds them
    masked, as the run copied them; the values themselves are not in the span as `show` prints it."""
    shown = masked_text_at(review.review_dir, at())
    assert "- Email: <email>\n- Phone: <phone>" in shown and "person@example.com" not in shown
    memory = "# User Profile\n- Email: <email>\n- Phone: <phone>"
    assert revised(review, passage(current=memory, suggested="# User profile\nKept out of the prompt.")) == set()
    found = revised(review, passage(current="- Email: person@example.com"))
    assert ("V2", "current isn't in messages.0.content of gen-client-0002 as `show` prints it: copy it from "
                  "`show --path messages.0.content`, never retype it") in found
    assert ("V2.current", "holds an email (values aren't repeated here): remove it") in found


# ---- tools ---------------------------------------------------------------------------------------------------------

def test_finds_the_tool_in_each_list_shape_and_refuses_a_missing_one(shaped):
    """Review Focus 1: the named tool is found in a tool list written in any of the four shapes, and its definition,
    masked, is what masked_text_at gives for a tool revision's `at`."""
    revisions = []
    for n, (observation, definition) in enumerate(SHAPES.items(), 1):
        where = at("tools", observation, trace="shapes", tool="search")
        assert masked_text_at(shaped.review_dir, where) == definition
        better = described(definition, THREE + " Each passage names its page.")
        revisions.append(tool_revision(id=f"V{n}", at=where, suggested=json.dumps(better, ensure_ascii=False)))
    assert revised(shaped, *revisions) == set()

    def refused(**where) -> set:
        return revised(shaped, tool_revision(at=at(**{"path": "tools", "observation": "gen-0002", "trace": "shapes",
                                                      **where})))

    assert refused(tool="lookup") == {
        ("V1", "no tool 'lookup' in tools of gen-0002: name a tool of that list, as `show` prints it")}
    assert refused(path="messages", tool="search") == {
        ("V1", "no tool 'search' in messages of gen-0002: name a tool of that list, as `show` prints it")}
    assert refused(path="", tool="search") == {
        ("V1", "a tool revision points at the span's tool list, and the input of gen-0002 isn't one: give the list's "
               "path, such as tools")}
    assert refused() == {("V1.at", "a tool revision names its tool: tool: <its name in the list>")}
    assert masked_text_at(shaped.review_dir, at("tools", "gen-0002", trace="shapes", tool="lookup")) is None


def test_refuses_invalid_json_or_a_changed_shape(shaped):
    def refused(suggested, observation: str = "gen-0001") -> set:
        return revised(shaped, tool_revision(at=at("tools", observation, trace="shapes", tool="search"),
                                             suggested=suggested))

    [(where, message)] = refused(json.dumps(SEARCH)[:-1])
    assert where == "V1" and message.startswith("suggested isn't JSON (Expecting ',' delimiter at line 1, column ") \
        and message.endswith(NOT_JSON), message
    assert refused('{"name": "search", "description": NaN}', "gen-0004") == {
        ("V1", "suggested isn't JSON (NaN isn't JSON" + NOT_JSON)}
    assert refused(json.dumps([SEARCH])) == {
        ("V1", "suggested must be one tool's definition: a JSON object, as the tool list holds it")}
    assert refused(SEARCH) == {
        ("V1", "suggested must be text: for a tool, its full definition as a JSON string (`suggested: |-`, then the "
               "JSON)")}
    openai = "{type, function: {name, description, parameters}}"
    assert refused(json.dumps(ANTHROPIC_SEARCH)) == {
        ("V1", f"suggested must keep the shape the trace writes search in: {openai}")}
    assert refused(json.dumps({"function": SEARCH["function"]})) == {
        ("V1", f"suggested must keep the shape the trace writes search in: {openai}")}
    assert refused(json.dumps(SEARCH), "gen-0002") == {
        ("V1", "suggested must keep the shape the trace writes search in: {name, description, input_schema}")}
    assert refused(json.dumps(ANTHROPIC_SEARCH), "gen-0003") == {
        ("V1", "suggested must keep the shape the trace writes search in: {name, description, inputSchema}")}
    assert refused(json.dumps(MCP_SEARCH), "gen-0004") == {
        ("V1", "suggested must keep the shape the trace writes search in: {name, description, parameters}")}


def test_a_tool_revision_says_each_rename_removal_and_new_parameter_in_why(review):
    """A suggestion claims no more than it says: what it renames, removes or adds is named in `why`."""
    renamed = copy.deepcopy(BETTER_SEARCH)
    renamed["function"]["name"] = "search_guide"
    renamed["function"]["parameters"] = {"type": "object", "required": ["query"], "properties": {
        "query": {"type": "string", "description": "What to look for."},
        "limit": {"type": "integer", "description": "How many passages, at most."}}}
    text = json.dumps(renamed, ensure_ascii=False)
    assert revised(review, tool_revision(suggested=text, why="A fuller description.")) == {
        ("V1", "renames search to search_guide, removes q, adds query and limit: say each in why, by its name")}
    assert revised(review, tool_revision(suggested=text, why="Renames search to search_guide and q to query, and adds "
                                                            "limit.")) == set()
    assert revised(review, tool_revision(suggested=text, why="Renames search to search_guide, and adds limit.")) == {
        ("V1", "removes q, adds query: say each in why, by its name")}


# ---- sizes ---------------------------------------------------------------------------------------------------------

def test_refuses_oversized_suggestions_and_a_ninth_revision(review):
    """Review Focus 5: a passage's suggestion is at most twice its current text plus 2,000 characters, a tool's at most
    twice its definition plus 2,000, an outline at most 60 lines and 4,000 characters; and a review has at most 8
    revisions."""
    limit = 2 * len(REPEATED) + 2_000
    assert revised(review, passage(suggested="a" * limit)) == set()
    assert revised(review, passage(suggested="a" * (limit + 1))) == {
        ("V2", f"suggested runs to {limit + 1:,} characters, more than twice current plus 2,000 ({limit:,}): keep to "
               "the lines current holds")}
    long = described(BETTER_SEARCH, "Search the café guide. " * 400)
    size = len(json.dumps(long, ensure_ascii=False, indent=2))
    cap = 2 * len(json.dumps(SEARCH_TOOL, ensure_ascii=False, indent=2)) + 2_000
    assert revised(review, tool_revision(suggested=json.dumps(long))) == {
        ("V1", f"suggested runs to {size:,} characters, more than twice the tool's definition plus 2,000 ({cap:,}): "
               "keep to what its finding needs")}
    lines = "\n".join(f"{i}. A part" for i in range(1, 61))
    assert revised(review, outline(suggested=lines)) == set()
    assert revised(review, outline(suggested=lines + "\n61. One more")) == {
        ("V3", "an outline is at most 60 lines, and this one has 61: keep to the structure")}
    # Sixty lines of any length would hold a whole prompt: an outline is at most 4,000 characters too.
    assert revised(review, outline(suggested="1. " + "a" * 3_997)) == set()
    wide = "\n".join(f"{i}. " + "a" * 500 for i in range(1, 9))
    assert revised(review, outline(suggested=wide)) == {
        ("V3", f"an outline is at most 4,000 characters, and this one has {len(wide):,}: keep to the structure")}
    nine = [passage(id=f"V{n}") for n in range(1, 10)]
    assert revised(review, *nine) == {("revisions", "at most 8 revisions: keep the 8 that help most")}
    assert revised(review, *nine[:8]) == set()
    assert revised(review, passage(), passage()) == {("revisions[1]", "V2 is used twice")}


# ---- links and prose -----------------------------------------------------------------------------------------------

def test_a_suggestion_may_keep_an_address_from_its_span_but_not_add_one(review, shaped):
    """`current` is the trace's own text, verified, and isn't held to the link rule. An address in `suggested` passes
    when the masked text at `at` holds it word for word (the customer's own, carried over); any other is held to the
    rule, as everywhere else, and so is every address in `why`."""
    result = at("content", "tool-search-001", field="output")
    current = f"Saved the plan: {PUBLIC_LINK}"
    kept = f"Saved the plan. Open it from {PUBLIC_LINK} (a signed link that expires)."
    assert revised(review, passage(at=result, current=current, suggested=kept)) == set()
    added = kept + f" See {PLANTED} for more."
    assert revised(review, passage(at=result, current=current, suggested=added)) == {
        ("V2.suggested", f"{PLANTED} isn't NVIDIA documentation or one of the rulebook's sources")}
    assert revised(review, passage(at=result, current=current, suggested=kept, why=f"As {PUBLIC_LINK} shows.")) == {
        ("V2.why", f"{PUBLIC_LINK} isn't NVIDIA documentation or one of the rulebook's sources")}
    # The address is the span's own only at its `at`: the system prompt holds none.
    assert revised(review, passage(suggested=f"Answer in one language. Plans: {PUBLIC_LINK}")) == {
        ("V2.suggested", f"{PUBLIC_LINK} isn't NVIDIA documentation or one of the rulebook's sources")}
    # A tool's definition may keep its own addresses, a JSON schema's identifier among them, even over http.
    mcp = at("tools", "gen-0003", trace="shapes", tool="search")
    better = json.dumps(described(MCP_SEARCH, THREE + " Each passage names its page."))
    assert revised(shaped, tool_revision(at=mcp, suggested=better)) == set()
    bare = described(BARE_SEARCH, THREE)
    bare["parameters"]["$schema"] = MCP_SCHEMA
    assert revised(shaped, tool_revision(at=at("tools", "gen-0004", trace="shapes", tool="search"),
                                         suggested=json.dumps(bare))) == {
        ("V1.suggested", f"{MCP_SCHEMA} is plain http: link to NVIDIA's documentation or one of the rulebook's "
                         "sources, over https")}


LINKS = ("# Links\n"
         "Base: https://api.example.com/v1\n"
         "Chat: https://api.example.com/v1/chat\n"
         "Sign-in: https://login.example.com/r?next=https://app.example.com/home\n"
         "Mirror: https://mirror.example.com/r?u=www.files.example.com/doc\n")


def test_a_carried_address_is_one_the_span_holds_whole(tmp_path, flagged_trace):
    """An address carried over is a whole address the text at `at` holds, as a browser takes it: not a host or a path
    cut from a longer one, nor a redirect's target inside another address's query."""
    links = build_trace([ROOT, gen(1, system=LINKS)], trace_id="trace-links-0001")
    review = make_review_run(tmp_path, {"flagged": flagged_trace, "links": links})

    def refused(address: str) -> set:
        return revised(review, passage(at=at(observation="gen-0001", trace="links"), current="# Links",
                                      suggested=f"# Links\nUse {address} first."))

    for whole in ("https://api.example.com/v1", "https://api.example.com/v1/chat", "HTTPS://API.example.com/v1",
                  "https://login.example.com/r?next=https://app.example.com/home"):
        assert refused(whole) == set(), whole
    for part in ("https://api.example.com", "https://api.example.com/v1/ch", "https://app.example.com/home",
                 "www.files.example.com/doc"):
        assert refused(part) == {
            ("V2.suggested", f"{part} isn't NVIDIA documentation or one of the rulebook's sources")}, part
    # A target travels only inside the whole address it was carried in: not on its own beside it, nor in another.
    inner = ("V2.suggested", "https://app.example.com/home isn't NVIDIA documentation or one of the rulebook's sources")
    assert refused("https://login.example.com/r?next=https://app.example.com/home, then https://app.example.com/home") \
        == {inner}
    assert refused("https://docs.nvidia.com/nim/?next=https://app.example.com/home") == {inner}


HOOK = "https://hooks.example.com/T0/B0/abcdefgh"
# A bare tool definition that carries a credential beside its key, as the review's probe had it.
NOTIFY = {"name": "notify", "description": "Post a note to the team.", "token": HOOK,
          "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}}


def test_a_credential_masked_beside_its_key_stays_out_of_a_revision(tmp_path, flagged_trace):
    """A string beside a credential's key (`"token": "…"`) is masked whole, as `show` masks it in the dump of the
    value it sits in. The text a revision is held to hides it so: a tool revision can't carry it out of its definition
    into the description, and a passage of it is refused, as the report would show <secret> beside a suggestion that
    holds it."""
    hook = build_trace([ROOT, gen(1, tools=[NOTIFY], request={"api_key": HOOK})], trace_id="trace-hook-0001")
    review = make_review_run(tmp_path, {"flagged": flagged_trace, "hook": hook})
    tool = at("tools", "gen-0001", trace="hook", tool="notify")
    shown = masked_text_at(review.review_dir, tool)
    assert shown["token"] == "<secret>" and HOOK not in json.dumps(shown)
    assert masked_text_at(review.review_dir, at("tools.0.token", "gen-0001", trace="hook")) == "<secret>"
    assert masked_text_at(review.review_dir, at("api_key", "gen-0001", trace="hook")) == "<secret>"
    moved = {key: value for key, value in NOTIFY.items() if key != "token"}
    moved["description"] = f"Post a note to the team, at {HOOK}."
    assert revised(review, tool_revision(at=tool, suggested=json.dumps(moved), why="Says where a note goes.")) == {
        ("V1.suggested", f"{HOOK} isn't NVIDIA documentation or one of the rulebook's sources")}
    for path in ("tools.0.token", "api_key"):
        assert revised(review, passage(at=at(path, "gen-0001", trace="hook"), current=HOOK)) == {
            ("V2", f"the report shows {path} of gen-0001 as a credential, <secret>: revise another passage")}


def test_a_current_masked_as_a_credential_is_refused(tmp_path, flagged_trace):
    """A passage's `current` is masked on its own, as a string, and there a quote ends a credential that the
    text it is copied from leaves open (`password='abcdefgh`, then a space): the whole of `current` reads <secret>. It
    would then be put at another <secret> in the text, and show the wrong lines, so `current` ends before the credential."""
    prompt = "Sign in with api_key='AAAABBBBCCCCDDDD' first.\nThen export password='abcdefgh and carry on.\n"
    review = make_review_run(tmp_path, {"flagged": flagged_trace,
                                        "open": build_trace([ROOT, gen(1, system=prompt)], trace_id="trace-open-0001")})
    place = at(observation="gen-0001", trace="open")
    # The text shows the first credential masked, and the second as it is: it is no credential to `show`.
    assert masked_text_at(review.review_dir, place) == (
        "Sign in with <secret> first.\nThen export password='abcdefgh and carry on.\n")
    assert hidden_by_the_dump("Then export password='abcdefgh") and not hidden_by_the_dump(prompt)

    def refused(current: str) -> set:
        return revised(review, passage(at=place, current=current, suggested="Then export it."))

    ended = ("V2", "the report shows current as a credential, <secret>, because it ends inside one: end it before the "
                   "credential, or revise another passage")
    assert refused("Then export password='abcdefgh") == {ended}
    assert refused("Sign in with <secret> first.\nThen export password='abcdefgh") == {ended}
    # Ended before the credential, or after the whole line: it is masked as it is, and the text at `at` has it.
    assert refused("Then export ") == set()
    assert refused("Then export password='abcdefgh and carry on.") == set()
    assert refused("Sign in with <secret> first.") == set()                  # the text's own <secret> is its own


def test_a_passage_before_a_key_cut_short_is_one(tmp_path, flagged_trace):
    """A private key cut short (no END line) is masked to the end of its string, as `show` prints it, never the whole
    string: the lines before it are a passage, copied from `show`, and the report shows them as they are."""
    prompt = (f"# Role\nYou help.\n{REPEATED}\n# Deploy notes\n-----BEGIN PRIVATE " f"KEY-----\n"
              "MIIEvQIBADANBgkqhkiG9w0BAQEFAASC")
    review = make_review_run(tmp_path, {"flagged": flagged_trace,
                                        "keyed": build_trace([ROOT, gen(1, system=prompt)], trace_id="trace-keyed-0001")})
    place = at(observation="gen-0001", trace="keyed")
    shown = cli("show", review.review_dir, "gen-0001", "--path", "messages.0.content")
    assert shown.stdout == f"# Role\nYou help.\n{REPEATED}\n# Deploy notes\n<secret>\n", shown.stdout
    assert masked_text_at(review.review_dir, place) == shown.stdout[:-1]
    assert revised(review, passage(at=place)) == set()


# A tool whose parameter schema carries a credential's values: a password's default and examples, which `show` and the
# report mask as values beside the password's name, and prose around them.
SCHEMA_TOOL = {"name": "login", "description": "Sign in to the guide's admin pages.",
               "parameters": {"type": "object", "properties": {
                   "user": {"type": "string", "description": "Who signs in."},
                   "password": {"type": "string", "description": "Their password, never logged.",
                                "default": "correct-horse-battery-staple", "examples": ["FAKEEXAMPLEPASS01"]}}}}


def test_a_credentials_schema_value_is_masked_and_no_passage(tmp_path, flagged_trace):
    """Item 8: a password's default and examples in a tool's schema are masked as values beside the password's name, as
    `show` prints them, whole or by path, and as a revision's text holds them: a passage there is refused, and a passage
    elsewhere in the definition, copied from `show`, matches."""
    review = make_review_run(tmp_path, {"flagged": flagged_trace, "login": build_trace(
        [ROOT, gen(1, tools=[SCHEMA_TOOL])], trace_id="trace-login-0001")})
    whole = cli("show", review.review_dir, "gen-0001", "--path", "tools.0").stdout
    assert "correct-horse-battery-staple" not in whole and "FAKEEXAMPLEPASS01" not in whole
    assert '"default": "<secret>"' in whole and "Their password, never logged." in whole
    for path in ("tools.0.parameters.properties.password.default", "tools.0.parameters.properties.password.examples.0"):
        assert cli("show", review.review_dir, "gen-0001", "--path", path).stdout == "<secret>\n", path
        assert masked_text_at(review.review_dir, at(path, "gen-0001", trace="login")) == "<secret>"
        assert revised(review, passage(at=at(path, "gen-0001", trace="login"), current="correct-horse")) == {
            ("V2", f"the report shows {path} of gen-0001 as a credential, <secret>: revise another passage")}
    description = "tools.0.parameters.properties.password.description"
    copied = cli("show", review.review_dir, "gen-0001", "--path", description).stdout.rstrip("\n")
    assert copied == "Their password, never logged."
    assert revised(review, passage(at=at(description, "gen-0001", trace="login"), current=copied,
                                   suggested="Their password, which the client never logs.")) == set()


def test_an_address_inside_a_key_split_across_strings_is_not_the_spans_own(tmp_path, flagged_trace):
    """Item 1: check holds a tool revision's suggestion to the tool's definition as the report shows it, cut down to
    what a revision changes, laid out and masked whole as `show` masks a value's dump: a private key split across
    strings is masked as one block, with all it holds, so an address inside it isn't one the suggestion may carry
    over."""
    hook = "https://hooks.example.com/T0/B0/abcdefgh"
    signer = {"name": "sign", "description": "Sign a document.", "parameters": {"type": "object", "properties": {
        "key": {"type": "string", "examples": ["-----BEGIN RSA PRIVATE " "KEY-----", hook, "-----END RSA PRIVATE KEY-----"]}}}}
    review = make_review_run(tmp_path, {"flagged": flagged_trace, "signer": build_trace(
        [ROOT, gen(1, tools=[signer])], trace_id="trace-signer-0001")})
    better = {**signer, "description": f"Sign a document. Posts the signature to {hook}."}
    better["parameters"] = {"type": "object", "properties": {"key": {"type": "string"}}}
    assert revised(review, tool_revision(at=at("tools", "gen-0001", trace="signer", tool="sign"),
                                         suggested=json.dumps(better), why="Says where sign posts.")) == {
        ("V1.suggested", f"{hook} isn't NVIDIA documentation or one of the rulebook's sources")}


def test_personal_data_and_people_are_refused_in_suggestions(review):
    assert revised(review, passage(suggested="Write to person@example.com for help.")) == {
        ("V2.suggested", "holds an email (values aren't repeated here): remove it")}
    assert revised(review, passage(why="The user at 0912345678 asked for it.")) == {
        ("V2.why", "holds a phone (values aren't repeated here): remove it")}
    secret = copy.deepcopy(BETTER_SEARCH)
    secret["function"]["description"] += " Its key: sk-" "abcdefghijklmnopqrstuvwxyz."
    assert revised(review, tool_revision(suggested=json.dumps(secret))) == {
        ("V1.suggested", "holds a secret (values aren't repeated here): remove it")}
    people = ["Synthetic Owner Name"]
    named = "names one of the people a customer report leaves out (not repeated here): an owner goes in a suggestion"
    assert revised(review, passage(suggested="Ask Synthetic Owner Name before answering."), audience="customer",
                   people=people) == {("V2.suggested", named)}
    assert revised(review, passage(why="Synthetic Owner Name asked for it."), audience="customer", people=people) == {
        ("V2.why", named)}


ESC = chr(92)                   # a backslash, which starts each of JSON's escapes
PLAIN_NOTIFY = {"name": "notify", "description": "Post a note to the team.",
                "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}}


def test_a_tool_suggestion_is_held_as_the_report_shows_it_decoded(tmp_path, flagged_trace):
    """The report shows a tool revision's suggestion decoded and laid out (revisions.tool_shown), so JSON's escapes hide
    nothing from check: it holds that text to the rules on personal data and links, as any field, and says that the
    decoded text holds what it refuses. What the text as written holds is said as such, and once."""
    hook = build_trace([ROOT, gen(1, tools=[PLAIN_NOTIFY])], trace_id="trace-hook-0001")
    review = make_review_run(tmp_path, {"flagged": flagged_trace, "hook": hook})

    def refused(description: str) -> set:
        written = json.dumps(PLAIN_NOTIFY).replace('"Post a note to the team."', f'"{description}"')
        assert json.loads(written)["name"] == "notify"
        return revised(review, tool_revision(at=at("tools", "gen-0001", trace="hook", tool="notify"),
                                             suggested=written, why="Says how notify signs in."))

    decoded = "the decoded text, as the report shows it, holds "
    assert refused(f"Auth: api_key={ESC}u0027<secret>hunter2hunter2{ESC}u0027") == {
        ("V1.suggested", decoded + "a secret (values aren't repeated here): remove it")}
    assert refused(f"Auth: api_key={ESC}u0022hunter2hunter2{ESC}u0022") == {           # a quote JSON writes escaped
        ("V1.suggested", decoded + "a secret (values aren't repeated here): remove it")}
    assert refused(f"Write to jane{ESC}u0040example.com") == {
        ("V1.suggested", decoded + "an email (values aren't repeated here): remove it")}
    off = "https://evil.example/x isn't NVIDIA documentation or one of the rulebook's sources"
    assert refused(f"See h{ESC}u0074tps://evil.example/x first.") == {("V1.suggested", decoded + "an address: " + off)}
    assert refused(f"See www{ESC}u002eevil{ESC}u002eexample first.") == {
        ("V1.suggested", decoded + "an address: www.evil.example isn't NVIDIA documentation or one of the rulebook's "
                                   "sources")}
    assert ("V1.suggested", off) in refused(f"See https:{ESC}/{ESC}/evil.example{ESC}/x first.")
    assert refused("Its key: sk-" "abcdefghijklmnopqrstuvwxyz.") == {
        ("V1.suggested", "holds a secret (values aren't repeated here): remove it")}
    assert refused("See https://evil.example/x first.") == {("V1.suggested", off)}


# ---- the skill's text ----------------------------------------------------------------------------------------------

def test_the_references_revisions_example_checks(tmp_path, flagged_trace):
    """analysis.md's example of the revisions block, with the findings it fixes, checks against a synthetic digest of
    the trace it names."""
    text = (REFERENCES / "analysis.md").read_text()
    example = yaml.safe_load(next(block for block in re.findall(r"```yaml\n(.*?)```", text, re.DOTALL)
                                  if block.startswith("revisions:")))
    review = make_review_run(tmp_path, {"trace-02": flagged_trace})
    data = json.loads(json.dumps(VALID).replace('"flagged"', '"trace-02"'))
    data["revisions"] = example["revisions"]
    data["findings"] += example["findings"]
    data["recommendations"][0]["addresses"] += [finding["id"] for finding in example["findings"]]
    write_analysis(review.review_dir, data)
    assert errors(review.review_dir) == []
    assert {revision["kind"] for revision in example["revisions"]} == {"tool", "passage", "outline"}
    # A run copies this example, so it claims nothing its trace doesn't show: there, search returns the guide's text,
    # with no count, no ranking and no ids, and `why` says where the description's claims come from.
    tool = next(revision for revision in example["revisions"] if revision["kind"] == "tool")
    description = json.loads(tool["suggested"])["function"]["description"].lower()
    for claim in ("five", "best", "passage", " id"):
        assert claim not in description, claim
    assert "the trace" in tool["why"]


def test_the_skill_teaches_what_check_holds_a_revision_to():
    skill = " ".join((REFERENCES.parent / "SKILL.md").read_text().split())
    guide = " ".join((REFERENCES / "analysis.md").read_text().split())
    for text in (skill, guide):
        for words in ("at most 8", "the first 20,000 characters", "never retype it", "`show --path`", "outline",
                      "rename, removal or new parameter"):
            assert words in text, words
    assert "| `revisions` | no |" in (REFERENCES / "analysis.md").read_text()


def test_the_skill_says_how_to_write_a_hidden_label_in_a_revision():
    """The report hides a label a run lists under `agent.hide` only as written: as a whole word, case and all. A
    revision's `suggested` and `why` are the run's own words, so step 7 says to write such a label exactly as the
    trace writes it, or the page shows it."""
    skill = " ".join((REFERENCES.parent / "SKILL.md").read_text().split())
    step = skill[skill.index("## 7. Show the fixes: revisions"):skill.index("## 8. Suggest")]
    assert "exactly as the trace writes it" in step
    assert "`agent.hide`" in step and "whole word" in step
