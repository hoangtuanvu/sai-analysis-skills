"""A flag that stands for a person must be written whole.

argparse takes any unambiguous prefix of a long option, so `sai-loop compare ... --with "x" --by "agent owner"` parses as
`--without-controls "x"`, and the ask rule of settings-orchestrator.json, which matches the full flag in the command's text, never
fires: the assistant would have gone ahead without the person's yes. `allow_abbrev=False` is not inherited by a subparser, so the
parser and every subparser carry it, and this file holds each flag the ask rules name to it: the whole flag parses, and no prefix
of it does (exit 2, nothing written). The ask rules are read from the shipped settings, so a rule added without its test here fails.
"""
from __future__ import annotations

import argparse
import re

import pytest
from sai_loop import cli as cli_module
from sai_loop.brief import orchestrator_settings

from tests.helpers import drive, summary_files

pytestmark = pytest.mark.strict_controls

# the arguments a command line needs besides the flag that is under test, and what the flag takes
BASE = {
    "init": ["init", "RUN", "--suite", "SUITE", "--agent", "AGENT"],
    "card": ["card", "RUN", "--round", "0", "--candidate", "A", "--lever", "prompt", "--hypothesis", "h", "--change", "c",
             "--evidence", "eval:1"],
    "compare": ["compare", "RUN", "--round", "0", "--candidate", "A", "--baseline", "B", "--against", "C"],
    "controls": ["controls", "RUN", "--summary", "oracle=ORACLE", "--by", "owner"],
    "final": ["final", "RUN", "--baseline", "B", "--final", "F"],
    "accept": ["accept", "RUN", "--round", "0", "--none", "--by", "owner"],
    "holdout": ["holdout", "RUN", "--by", "owner"],
    "summarize": ["summarize", "JOB", "--run", "RUN", "--split", "test", "--arm", "a", "--out", "OUT"],
    "traces": ["traces", "JOB", "--out", "OUT", "--run", "RUN"],
}
ASKED = {("card", "--approved"): [], ("accept", "--by-judgement"): ["a reason"], ("traces", "--endpoint-cleared"): [],
         ("summarize", "--attempts-override"): ["a reason"], ("compare", "--without-controls"): ["a reason"],
         ("compare", "--again"): ["a reason"], ("final", "--again"): ["a reason"], ("controls", "--again"): ["a reason"],
         ("holdout", "--early"): ["a reason"], ("init", "--controls-floor"): ["0.2"]}


def parsers() -> dict[str, argparse.ArgumentParser]:
    sub = next(a for a in cli_module._parser()._actions if isinstance(a, argparse._SubParsersAction))
    return dict(sub.choices)


def own_options(command: str) -> set[str]:
    return {opt for action in parsers()[command]._actions for opt in action.option_strings}


def prefixes(command: str, flag: str) -> list[str]:
    """Every shorter form of a long option argparse would take for it: `--a` to `--agai` for `--again`; a prefix that is another
    flag of the same command (`--by` of `--by-judgement`) is that flag, not an abbreviation."""
    return [short for short in (flag[:length] for length in range(3, len(flag))) if short not in own_options(command)]


def asked_by_the_rules() -> set[tuple[str, str]]:
    """The (command, flag) pairs the shipped ask rules name: `Bash(*--flag*)` for every command that has the flag, and
    `Bash(*sai-loop command*--flag*)` for that command."""
    found = set()
    for rule in orchestrator_settings()["permissions"]["ask"]:
        match = re.fullmatch(r"Bash\(\*(?:sai-loop ([\w-]+)\*)?(--[\w-]+)\*\)", rule)
        if match and match.group(2):
            command, flag = match.groups()
            found |= {(name, flag) for name, parser in parsers().items()
                      if (command is None or name == command)
                      and flag in {opt for action in parser._actions for opt in action.option_strings}}
    return found


def test_the_parser_and_every_subparser_refuse_an_abbreviation():
    assert cli_module._parser().allow_abbrev is False
    assert {name for name, parser in parsers().items() if parser.allow_abbrev} == set()


def test_every_flag_the_ask_rules_name_has_a_test_here():
    assert asked_by_the_rules() == set(ASKED), asked_by_the_rules() ^ set(ASKED)


@pytest.mark.parametrize("command,flag", sorted(ASKED))
def test_the_whole_flag_parses(command, flag):
    args = cli_module._parser().parse_args([*BASE[command], flag, *ASKED[(command, flag)]])
    assert args.command == command


@pytest.mark.parametrize("command,flag", sorted(ASKED))
def test_no_prefix_of_the_flag_parses(command, flag, capsys):
    for short in prefixes(command, flag):
        with pytest.raises(SystemExit) as caught:
            cli_module._parser().parse_args([*BASE[command], short, *ASKED[(command, flag)]])
        assert caught.value.code == 2, short
        assert "unrecognized arguments" in capsys.readouterr().err, short


@pytest.mark.parametrize("command,flag", sorted(ASKED))
def test_the_flag_with_an_equals_sign_is_the_flag(command, flag):
    value = ASKED[(command, flag)]
    argv = [*BASE[command], f"{flag}={value[0]}"] if value else [*BASE[command], flag]
    assert cli_module._parser().parse_args(argv).command == command


def test_a_compare_by_a_prefix_of_the_waiver_is_refused_and_writes_nothing(loop, run, tmp_path):
    """The bypass as it was reported: the person's `--without-controls` written `--with`."""
    drive(loop, run, tmp_path, outcome=None)
    files = summary_files(tmp_path)
    done = loop("compare", run, "--round=0", "--candidate=A", f"--baseline={files['baseline']}", f"--against={files['keep']}",
                "--with", "the owner says so", "--by", "agent owner")
    assert done.code == 2 and "unrecognized arguments" in done.err
    assert not (run / "round-0" / "compare-A.json").exists() and not (run / "controls.json").exists()


@pytest.mark.parametrize("short", ["--again", "--ag"])
def test_a_second_record_of_the_controls_needs_the_whole_flag(loop, run, tmp_path, short):
    """`--again` is what lets the controls be recorded again until they are clean: its prefix is not it."""
    from tests.helpers import control_files, controls_argv
    files = control_files(tmp_path / "c")
    assert loop(*controls_argv(run, files)).code == 0
    done = loop(*controls_argv(run, files, f"{short}=to look again"))
    assert (done.code == 0) == (short == "--again")
    if short != "--again":
        assert done.code == 2 and not (run / "controls-1.json").exists()


def test_the_init_floor_is_the_flag_whole_or_not_at_all(loop, world, tmp_path):
    done = loop(*world.init_argv(tmp_path / "runs" / "short", extra=("--controls-fl", "0.5")))
    assert done.code == 2 and not (tmp_path / "runs" / "short").exists()


def test_a_prefix_of_a_command_is_no_command(loop, run):
    done = loop("acc", run, "--round=0", "--none")
    assert done.code == 2 and "invalid choice" in done.err
