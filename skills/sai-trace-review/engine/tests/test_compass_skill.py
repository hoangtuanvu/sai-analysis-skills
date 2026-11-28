"""SKILL.md's section on many traces holds to what the engine does: the command and every flag its parser has, the Compass
version the bundle targets, the endpoint variables, and the privacy rule. A skill that says one thing while its engine does
another fails here (CONTRIBUTING.md)."""

import re

from sai_trace.cli import _parser
from sai_trace.compass_input import COMPASS_VERSION
from sai_trace.review import MAX_TRACES
from tests.traces import REFERENCES

SKILL = (REFERENCES.parent / "SKILL.md").read_text(encoding="utf-8")
FLAT = " ".join(SKILL.split())
START = SKILL.find("## 11. Many traces: NeMo Compass")
SECTION = SKILL[START:SKILL.index("## Revising a review")] if START >= 0 else ""      # empty: each test fails on its words
FLAT_SECTION = " ".join(SECTION.split())


def parser_flags() -> set[str]:
    sub = next(a for a in _parser()._actions if a.dest == "command")
    return {flag for action in sub.choices["compass-input"]._actions for flag in action.option_strings
            if flag.startswith("--") and flag != "--help"}


def test_the_section_is_the_next_numbered_step_after_the_hand_off():
    headings = re.findall(r"^## (\d+)\. ", SKILL, re.MULTILINE)
    assert headings == [str(n) for n in range(0, 12)]
    hand_off, many, revising = (SKILL.index(f"## {title}") for title in
                                ("10. Hand off", "11. Many traces: NeMo Compass", "Revising a review"))
    assert hand_off < many < revising


def test_the_commands_list_and_the_section_name_every_flag_the_parser_has():
    flags = parser_flags()
    assert flags == {"--out", "--trace", "--exclude", "--ethos", "--hide", "--hide-file", "--check", "--endpoint-cleared"}
    commands = SKILL[SKILL.index("## The commands"):SKILL.index("## 0. Say it once")]
    assert "- `compass-input " in commands
    for flag in flags:
        assert flag in commands and flag in SECTION, flag


def test_the_section_says_when_to_use_it_and_names_the_limit_of_a_review():
    assert f"{MAX_TRACES} traces" in FLAT_SECTION and "hundreds" in FLAT_SECTION
    assert "research preview" in FLAT_SECTION and COMPASS_VERSION in FLAT_SECTION


def test_the_section_states_the_privacy_rule():
    for needle in ("masked", "COMPASS_MODEL", "COMPASS_API_BASE", "policy", "Never run `compass`",
                   "never point it at an endpoint", "ETHOS.md", "does no redaction", "COMPASS_TELEMETRY_LANGSMITH_API_KEY"):
        assert needle in FLAT_SECTION, needle
    assert "code_base" in FLAT_SECTION and "unmasked" in FLAT_SECTION and "holds no data" in FLAT_SECTION
    assert "--code-base" not in SKILL                                    # the option is not in the command


def test_the_section_names_what_the_agent_reads_of_a_bundle():
    assert "manifest.json" in FLAT_SECTION and "never `traces.jsonl`" in FLAT_SECTION


def test_the_section_says_what_check_needs_and_what_it_exits_with():
    assert "uv" in FLAT_SECTION and "network" in FLAT_SECTION and "exits 2" in FLAT_SECTION
    assert "exits 1" in FLAT_SECTION


def test_the_privacy_rule_puts_the_endpoint_first_and_claims_only_what_masking_does():
    rule = FLAT_SECTION[FLAT_SECTION.index("**The privacy rule.**"):]
    assert rule.index("The user chooses where it goes") < rule.index("Use the masked bundle only")
    masked = FLAT_SECTION[FLAT_SECTION.index("**What is masked.**"):FLAT_SECTION.index("**`code_base`**")]
    for needle in ("shapes, not meaning", "only the names you list", "media", "not anonymous", "wherever"):
        assert needle in masked, needle
    claims = (r"anonymi[sz]ed|de-identif|safe to send|removes? (all|every)|contains no personal data"
              r"|all personal data (is|are)")
    assert not re.search(claims, FLAT_SECTION, re.I)                      # what it does not claim, it does not say


def test_the_section_prefers_a_hide_file_and_says_why():
    assert "prefer `--hide-file FILE`" in FLAT_SECTION
    assert "shell's history" in FLAT_SECTION and "process list" in FLAT_SECTION
    flags = {action.dest: action for action in next(a for a in _parser()._actions if a.dest == "command")
             .choices["compass-input"]._actions}
    assert "--hide-file" in flags["hide"].help and "history" in flags["hide"].help


def test_the_section_describes_the_gate_and_what_to_do_when_it_refuses():
    gate = FLAT_SECTION[FLAT_SECTION.index("**The gate.**"):FLAT_SECTION.index("**`code_base`**")]
    for needle in ("second reader", "shares no code with the masker", "exit 2", "never a value", "--exclude",
                   "fault of the masker", "is not proof that no personal data is left"):
        assert needle in gate, needle


def test_the_section_says_how_check_is_held_to_what_it_runs():
    check = FLAT_SECTION[FLAT_SECTION.index("**`--check`**"):FLAT_SECTION.index("**The privacy rule.**")]
    for needle in ("compass_requirements.txt", "--require-hashes", "never runs the bundle's `compass.yaml`",
                   "`model` and `api_base`", "validator crashed", "about a minute"):
        assert needle in check, needle


def test_the_section_says_the_manifest_holds_no_file_name():
    assert "`name_sha256`" in FLAT_SECTION and "never a file's name" in FLAT_SECTION
    assert "maps each to the label" not in FLAT_SECTION


def test_the_section_puts_the_endpoint_before_the_masking_and_names_the_flag():
    """The control is the endpoint, cleared for these traces unmasked; the flag is the user's word that it is."""
    assert "--endpoint-cleared" in FLAT_SECTION and "--endpoint-cleared" in SKILL[SKILL.index("## The commands"):
                                                                                SKILL.index("## 0. Say it once")]
    first = FLAT_SECTION.index("masking is not the control")
    assert first < FLAT_SECTION.index("**What is masked.**") and first < FLAT_SECTION.index("**The gate.**")
    for needle in ("cleared for these traces unmasked", "Ask", "only on their yes", "second line of defence",
                   "a model they host themselves"):
        assert needle in FLAT_SECTION, needle


def test_the_section_lists_what_masking_does_not_cover_and_claims_no_more_than_the_gate_can_see():
    uncovered = FLAT_SECTION[FLAT_SECTION.index("**What masking does not cover.**"):FLAT_SECTION.index("**The gate.**")]
    for needle in ("prose", "command-line flags", "XML", "CSV", "SQL", "licence plates", "addresses", "dates of birth",
                   "encoded", "names you did not list", "a form it was not written for"):
        assert needle in uncovered, needle
    gate = FLAT_SECTION[FLAT_SECTION.index("**The gate.**"):FLAT_SECTION.index("**`code_base`**")]
    assert "refuses what it can see" in gate and "none of the above" not in gate
    assert not re.search(r"found none|none of those left|nothing left", FLAT_SECTION)
