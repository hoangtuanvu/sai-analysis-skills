"""The report shows each suggested revision beside the text it would replace: where the text is, the text now (read from
the review's traces and masked as `show` masks it), the suggestion, the changed lines marked, and why. An outline has no
text now, only the structure it suggests. summary.md lists the revisions. Synthetic traces only."""

import html
import json
import re

import pytest
from sai_trace import report

from tests.practice_traces import ROOT, gen
from tests.test_check_revisions import (
    HOOK,
    LINKS,
    NOTIFY,
    REPEATED_LINE,
    analysis,
    at,
    outline,
    passage,
    tool_revision,
)
from tests.traces import build_trace, cli, make_review_run, write_analysis

DOC = {"url": "https://docs.nvidia.com/nim/large-language-models/latest/", "title": "NIM for LLMs", "why": "an example"}


def rendered(review, data: dict) -> str:
    """report.html of the analysis `data`, rendered by the command line, which takes an NVIDIA pointer as a link to
    NVIDIA's documentation: the recommendation's pointer is one."""
    data["recommendations"][0]["nvidia"] = [dict(DOC)]
    write_analysis(review.review_dir, data)
    done = cli("report", review.review_dir)
    assert done.returncode == 0, done.stdout + done.stderr
    return (review.review_dir / "report.html").read_text(encoding="utf-8")


def article(page: str, ident: str) -> str:
    """One revision's article in the page."""
    found = re.search(rf'<article class="revision" id="{ident}">(.*?)</article>', page, re.S)
    assert found, f"no article for {ident}"
    return found.group(1)


def lines(block: str, mark: str) -> list[str]:
    """The text of the lines of `block` marked `mark` (del, add or same), unescaped once."""
    return [html.unescape(text) for text in re.findall(rf'<span class="line {mark}">(.*?)</span>', block, re.S)]


@pytest.fixture
def review(tmp_path, flagged_trace):
    return make_review_run(tmp_path, {"flagged": flagged_trace})


def test_each_revision_shows_beside_the_text_it_replaces(review):
    page = rendered(review, analysis(tool_revision(), passage(), outline()))
    section = re.search(r'<section id="revisions">(.*?)</section>', page, re.S)
    assert section and "Suggested revisions" in section.group(1)
    tool, text, shape = article(page, "V1"), article(page, "V2"), article(page, "V3")
    # Each says what it is, which finding it fixes, where its text is, and why.
    assert "Tool definition" in tool and 'href="#F2"' in tool and "search" in tool
    assert "Says what search returns and when to use it, and describes q." in tool
    assert "Passage" in text and 'href="#F3"' in text and "messages.0.content" in text and "gen-client-0002" in text
    assert "Outline" in shape and 'href="#F1"' in shape
    # A passage: the lines now, marked as replaced, and the suggestion, marked as new.
    assert lines(text, "del") == [REPEATED_LINE] * 3
    assert lines(text, "add") == ["Answer in the language of the user's message, and only in that language."]
    # A tool: its definition now, read from the trace, beside its whole new definition, laid out alike so that only
    # the lines that change are marked.
    now = "".join(lines(tool, "del") + lines(tool, "same"))
    assert '"description": "Search the café guide."' in now
    assert any("Use it before answering a question about cafés." in line for line in lines(tool, "add"))
    assert any('"name": "search"' in line for line in lines(tool, "same"))
    # An outline has no text now: only the structure it suggests.
    assert 'class="now"' not in shape and "When to use it" in shape


def test_a_report_without_revisions_has_no_revisions_section(review):
    page = rendered(review, analysis())
    assert 'id="revisions"' not in page


def test_a_revision_shows_its_spans_own_address_as_text_never_as_a_link(tmp_path, flagged_trace):
    """`current` is the trace's own text, and `suggested` may keep an address that text holds whole: the report shows
    them as text, which its address gate lets stand (the digest doesn't hold the system prompt's lines), and never as a
    link."""
    links = build_trace([ROOT, gen(1, system=LINKS)], trace_id="trace-links-0001")
    review = make_review_run(tmp_path, {"flagged": flagged_trace, "links": links})
    revision = passage(at=at(observation="gen-0001", trace="links"), current="Base: https://api.example.com/v1",
                       suggested="Base: https://api.example.com/v1 (every call goes here)")
    page = rendered(review, analysis(revision))
    assert "https://api.example.com/v1" in article(page, "V2")
    assert 'href="https://api.example.com' not in page


def test_a_held_address_stands_in_text_never_as_a_link():
    """The address gate lets an address the text a revision replaces holds stand in the page's text, never as a link:
    a link to it is refused all the same."""
    held = frozenset({"https://api.example.com/v1"})
    assert report._page_off_list('<a href="https://api.example.com/v1">x</a>', {"traces": []}, frozenset(), held) == [
        "https://api.example.com/v1"]
    assert report._page_off_list("<pre>Base: https://api.example.com/v1</pre>", {"traces": []}, frozenset(), held) == []


def test_a_credential_beside_its_key_is_left_out_with_its_key(tmp_path, flagged_trace):
    """A tool's definition now shows only what a revision changes: a token beside its key is no part of that, so
    neither the token nor its key is shown, masked or not."""
    hook = build_trace([ROOT, gen(1, tools=[NOTIFY])], trace_id="trace-hook-0001")
    review = make_review_run(tmp_path, {"flagged": flagged_trace, "hook": hook})
    better = {key: value for key, value in NOTIFY.items() if key != "token"}
    better["description"] = "Post a short note to the team. Takes text, the note."
    revision = tool_revision(at=at("tools", "gen-0001", trace="hook", tool="notify"), suggested=json.dumps(better),
                             why="Says what notify takes; its token stays in the client, out of the definition.")
    page = rendered(review, analysis(revision))
    tool = article(page, "V1")
    assert HOOK not in page and '"token"' not in html.unescape(tool) and "&lt;secret&gt;" not in tool
    assert lines(tool, "del") == [' "description": "Post a note to the team.",']


# A tool's definition as a trace may hold it: beside what a revision changes (its name, description and parameters),
# a private key, a header and an address of the customer's own. Synthetic: the key's body is base64 of plain words.
KEY_BODY = ("U3ludGhldGljIGtleSBib2R5LCBsaW5lIG9uZS4gTm90IGEgcmVhbCBrZXku",
            "U3ludGhldGljIGtleSBib2R5LCBsaW5lIHR3by4gTm90IGEgcmVhbCBrZXku")
PRIVATE_KEY = "-----BEGIN PRIVATE " "KEY-----\n" + "\n".join(KEY_BODY) + "\n-----END PRIVATE KEY-----\n"
HEADER_TOKEN = "abcdefghijklmnopqrstuvwx"
INTERNAL = "https://internal.example/api"
LEAKY = {"name": "notify", "description": "Post a note to the team.",
         "parameters": {"type": "object", "properties": {"text": {"type": "string", "description": "The note."}}},
         "private_key": PRIVATE_KEY, "headers": {"Authorization": f"Bearer {HEADER_TOKEN}"}, "url": INTERNAL}


def test_a_tool_revision_shows_only_the_name_description_and_parameters(tmp_path, flagged_trace):
    """What `mask` misses in a tool's definition never reaches the report: a tool revision shows, in both columns,
    only what it changes, in the trace's own shape. A private key's body and END line, a header and an address in
    any other key are left out."""
    leaky = build_trace([ROOT, gen(1, tools=[LEAKY])], trace_id="trace-leaky-0001")
    review = make_review_run(tmp_path, {"flagged": flagged_trace, "leaky": leaky})
    better = {"name": "notify", "description": "Post a short note to the team. Takes text, the note.",
              "parameters": LEAKY["parameters"]}
    revision = tool_revision(at=at("tools", "gen-0001", trace="leaky", tool="notify"), suggested=json.dumps(better),
                             why="Says what notify takes.")
    page = rendered(review, analysis(revision))
    for value in (*KEY_BODY, "END PRIVATE KEY", "BEGIN PRIVATE KEY", HEADER_TOKEN, "internal.example"):
        assert value not in page, value
    tool = html.unescape(article(page, "V1"))
    for key in ('"private_key"', '"headers"', '"Authorization"', '"url"'):
        assert key not in tool, key
    now = lines(article(page, "V1"), "del") + lines(article(page, "V1"), "same")
    assert ' "name": "notify",' in now and ' "description": "Post a note to the team.",' in now
    assert ' "parameters": {' in now and '    "description": "The note."' in now
    assert lines(article(page, "V1"), "add") == [' "description": "Post a short note to the team. Takes text, the note.",']


BEGIN, END = "-----BEGIN RSA PRIVATE " "KEY-----", "-----END RSA PRIVATE KEY-----"


def signer(key: dict) -> dict:
    """A bare tool definition whose parameter `key` is `key`: what a revision changes, all of it."""
    return {"name": "sign", "description": "Sign a document.",
            "parameters": {"type": "object", "properties": {"key": key, "text": {"type": "string"}}}}


@pytest.mark.parametrize("key", [
    {"type": "string", "examples": [[BEGIN, *KEY_BODY, END]]},                     # one line an item
    {"type": "string", "examples": [BEGIN, *KEY_BODY, END]},
    {"type": "string", "x-begin": BEGIN, "x-body": KEY_BODY[0], "x-more": KEY_BODY[1], "x-end": END},   # side by side
], ids=["items of a nested list", "items of a list", "a mapping's values"])
def test_a_private_key_split_across_strings_never_reaches_the_report(tmp_path, flagged_trace, key):
    """Item 1: a tool's parameters may hold a private key one line a string. The text now of a tool revision is its
    definition cut down to what a revision changes, laid out, then masked whole, as `show` masks the dump of a value:
    the block is masked from its BEGIN line to its END line, so neither its body nor its END line reaches the page."""
    tool = signer(key)
    review = make_review_run(tmp_path, {"flagged": flagged_trace, "signer": build_trace(
        [ROOT, gen(1, tools=[tool])], trace_id="trace-signer-0001")})
    better = signer({"type": "string", "description": "The signing key's name, never the key."})
    better["description"] = "Sign one document with the key the client holds."
    revision = tool_revision(at=at("tools", "gen-0001", trace="signer", tool="sign"), suggested=json.dumps(better),
                             why="Says whose key signs.")
    page = rendered(review, analysis(revision))
    for value in (*KEY_BODY, "END RSA PRIVATE KEY", "BEGIN RSA PRIVATE KEY"):
        assert value not in page, value
    shown = cli("show", review.review_dir, "gen-0001", "--path", "tools.0.parameters").stdout
    assert not any(value in shown for value in (*KEY_BODY, "END RSA")), shown
    now = "\n".join(lines(article(page, "V1"), "del") + lines(article(page, "V1"), "same"))
    assert '"name": "sign"' in now and "<secret>" in now and '"text": {' in now


# Credentials a parameter schema may hold inside what a revision changes: in a description, a default, an enum and
# examples, and a credential's own schema values (a password's default). Synthetic.
INSIDE = {"desc": "sk-" "abcdefghijklmnopqrstuvwxyz012345", "default": "abcdefghijklmnopqrstuvwxyz0123",
          "enum": "nvapi-" "abcdefghijklmnopqrstuvwxyz", "example": "plain-credential-value-77",
          "basic": "dXNlcjpwYXNzd29yZA==", "email": "jane.roe@example.com", "password": "correct-horse-battery-staple"}
CALL_API = {"name": "call_api", "description": f"Call the API with key {INSIDE['desc']}, or mail {INSIDE['email']}.",
            "parameters": {"type": "object", "properties": {
                "auth": {"type": "string", "description": f"Defaults to the key {INSIDE['desc']}.",
                         "default": f"Bearer {INSIDE['default']}", "enum": [INSIDE["enum"]],
                         "examples": [{"api_key": INSIDE["example"]}, f"Basic {INSIDE['basic']}"]},
                "password": {"type": "string", "default": INSIDE["password"]}}}}


def test_a_credential_inside_what_a_revision_changes_never_reaches_the_report(tmp_path, flagged_trace):
    """What a tool revision shows now is the tool's name, description and parameters, masked: a credential in the
    description, or in a parameter's description, default, enum or examples, and a credential's own schema values,
    never reach the page, nor does an email."""
    review = make_review_run(tmp_path, {"flagged": flagged_trace, "api": build_trace(
        [ROOT, gen(1, tools=[CALL_API])], trace_id="trace-api-0001")})
    better = {"name": "call_api", "description": "Call the API.", "parameters": {"type": "object", "properties": {
        "auth": {"type": "string"}}}}
    revision = tool_revision(at=at("tools", "gen-0001", trace="api", tool="call_api"), suggested=json.dumps(better),
                             why="Drops password from what call_api takes.")
    page = rendered(review, analysis(revision))
    visible = report._visible_text(page)
    assert [name for name, value in INSIDE.items() if value in page or value in visible] == []
    now = lines(article(page, "V1"), "del") + lines(article(page, "V1"), "same")
    assert ' "description": "Call the API with key <secret>, or mail <email>.",' in now
    assert '    "default": "<secret>"' in now                    # the password's, masked beside its name


def test_a_token_masked_in_part_never_reaches_the_report(tmp_path, flagged_trace):
    """`mask` hides a Bearer token whole, a query string glued on with &… included, and leaves what follows a
    character no token holds (?sig=…): the report shows none of it, as the token's key is no part of what a revision
    changes."""
    leftover = "f00dfacecafe1234beef5678"
    signed = {**NOTIFY, "token": f"Bearer abcdefghijklmnopqrstuvwx?sig={leftover}"}
    hook = build_trace([ROOT, gen(1, tools=[signed])], trace_id="trace-hook-0001")
    review = make_review_run(tmp_path, {"flagged": flagged_trace, "hook": hook})
    better = {key: value for key, value in NOTIFY.items() if key != "token"}
    better["description"] = "Post a short note to the team. Takes text, the note."
    revision = tool_revision(at=at("tools", "gen-0001", trace="hook", tool="notify"), suggested=json.dumps(better),
                             why="Says what notify takes; its token stays in the client, out of the definition.")
    page = rendered(review, analysis(revision))
    assert leftover not in page and "sig=" not in report._visible_text(page)


@pytest.mark.parametrize("text, held", [
    ('"token": "&lt;secret&gt;"', []),                 # a credential `show` hid whole beside its key: the mask's own
    ("api_key='&lt;secret&gt;'", []),
    ('"password": "&lt;number&gt;"', []),
    ("&lt;email&gt; and &lt;phone&gt;", []),
    ('"token": "&lt;secret&gt;&amp;sig=f00dfacecafe1234beef5678"', ["secret"]),     # masked in part: the rest shows
    ("api_key='&lt;secret&gt;hunter2hunter2'", ["secret"]),
    ("api_key='hunter2hunter2&lt;secret&gt;'", ["secret"]),
    ('"token": "&lt;secret&gt;&lt;secret&gt;"', ["secret"]),
    ("write to person@example.com", ["email"]),
])
def test_the_pages_gate_lets_through_only_a_value_that_is_one_placeholder(text, held):
    """The report's gate on personal data (report._page_personal) reads the page's visible text with privacy.find. A
    credential's key and a quoted value that is exactly one placeholder is what `mask` wrote, and passes; a value that
    holds a placeholder and more is a credential masked in part, and is refused."""
    assert report._page_personal(f'<pre class="diff"><span class="line same">{text}</span></pre>') == held


def test_the_gate_says_where_to_look(review, monkeypatch):
    """A refusal names where the page's text comes from: the digest, the analysis, or a revision's text now."""
    monkeypatch.setattr(report, "_page_personal", lambda page: ["secret"])
    data = analysis()
    data["recommendations"][0]["nvidia"] = [dict(DOC)]
    write_analysis(review.review_dir, data)
    with pytest.raises(ValueError, match="the digest, the analysis or a revision's text now"):
        report.render(review.review_dir, None, None, review_id="review", batch_label="Synthetic", audience="customer")
    assert not (review.review_dir / "report.html").exists()


def test_the_summary_lists_the_revisions(review):
    rendered(review, analysis(tool_revision(), passage()))
    summary = (review.review_dir / "summary.md").read_text(encoding="utf-8")
    assert "## Suggested revisions" in summary
    assert "- **V1** (tool definition, fixes F2): Says what search returns and when to use it, and describes q." \
        in summary
    assert "- **V2** (passage, fixes F3): " in summary
    rendered(review, analysis())
    assert "## Suggested revisions" not in (review.review_dir / "summary.md").read_text(encoding="utf-8")
