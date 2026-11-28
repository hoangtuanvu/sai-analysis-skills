"""Masking is defence in depth, not the control (the round-2 security review: regex masking cannot be complete, so it is
bounded, and said to be).

The control is where the traces go: Compass sends them, masked as far as the engine could, to the model endpoint the user
configures, and what masking misses goes with the rest. So `compass-input` builds a bundle only on an explicit
`--endpoint-cleared`, the user's word that the endpoint is one their organisation has cleared for these traces UNMASKED
(for example a model they host themselves); without it the command refuses, exit 2, and says why. The bundle's own words
(compass.yaml's header, SKILL.md step 11, the command's help) say what masking does not cover, and claim nothing the gate
cannot back: it refuses what it can see.

Synthetic traces only."""

import re

import pytest

from sai_trace.cli import _parser
from sai_trace.compass_input import ENDPOINT_RULE, NOT_COVERED, BuildOptions, build
from tests.compass_data import tiny, write_json
from tests.test_compass_input import KEY, NOW, cli, manifest

UNCOVERED = ("prose", "command-line flags", "XML", "CSV", "SQL", "licence plates", "addresses", "dates of birth", "encoded",
             "names you did not list")


@pytest.fixture
def export(tmp_path):
    return write_json(tmp_path / "in", "t.json", [tiny("trace-0001", "s1"), tiny("trace-0002", "s2")])


def test_a_bundle_is_not_built_without_the_acknowledgement_and_the_refusal_says_why(export, tmp_path):
    done = cli("compass-input", export, "--out", tmp_path / "bundle", acknowledge=False)
    assert done.returncode == 2 and done.stdout == "" and done.stderr.startswith("error: ")
    flat = " ".join(done.stderr.split())
    for needle in ("--endpoint-cleared", "second line of defence", "not the control", "cleared", "UNMASKED",
                   "model and api_base"):
        assert needle in flat, needle
    for needle in UNCOVERED:
        assert needle in flat, needle
    assert not (tmp_path / "bundle").exists()


def test_the_refusal_is_the_rule_the_engine_exports_and_the_bundles_header_and_the_skill_repeat():
    for needle in UNCOVERED:
        assert needle in NOT_COVERED, needle
    assert "UNMASKED" in ENDPOINT_RULE and "--endpoint-cleared" in ENDPOINT_RULE and NOT_COVERED in ENDPOINT_RULE


def test_with_the_acknowledgement_the_bundle_is_built_and_the_manifest_says_it_was_given(export, tmp_path):
    done = cli("compass-input", export, "--out", tmp_path / "bundle")                 # the helper adds --endpoint-cleared
    assert done.returncode == 0, done.stderr
    assert manifest(tmp_path / "bundle")["options"]["endpoint_cleared"] is True


def test_a_library_call_that_did_not_give_it_is_recorded_as_not_given(export, tmp_path):
    build([export], tmp_path / "a", key=KEY, now=NOW)
    build([export], tmp_path / "b", BuildOptions(endpoint_cleared=True), key=KEY, now=NOW)
    assert manifest(tmp_path / "a")["options"]["endpoint_cleared"] is False
    assert manifest(tmp_path / "b")["options"]["endpoint_cleared"] is True


def test_checking_a_bundle_already_made_needs_no_acknowledgement(tmp_path):
    """`--check` alone builds nothing: it must not ask for what only a build needs (it reaches its own refusals first)."""
    done = cli("compass-input", "--out", tmp_path / "nothing-here", "--check", acknowledge=False)
    assert done.returncode == 2 and "manifest.json" in done.stderr and "--endpoint-cleared" not in done.stderr


def test_the_flag_is_in_the_parser_and_its_help_says_what_it_means():
    sub = next(a for a in _parser()._actions if a.dest == "command").choices["compass-input"]
    flag = next(a for a in sub._actions if "--endpoint-cleared" in a.option_strings)
    flat = " ".join(flag.help.split())
    assert flag.nargs == 0 and flag.default is False
    for needle in ("cleared", "UNMASKED", "not the control"):
        assert needle in flat, needle
    assert re.search(r"only when|only once", flat)


def test_the_help_of_the_command_says_masking_does_not_cover_what_the_rule_lists():
    sub = next(a for a in _parser()._actions if a.dest == "command").choices["compass-input"]
    text = " ".join(sub.format_help().split())
    assert "second line of defence" in text and "--endpoint-cleared" in text
    for needle in UNCOVERED:
        assert needle in text, needle
