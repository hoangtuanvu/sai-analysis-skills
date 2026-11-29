"""A flag that stands for the owner's yes is written whole.

argparse takes any unambiguous prefix of a long option, so `export --split holdout --hold` would parse as `--holdout` and let the
holdout leave its custody on a word the owner never gave, and an agent that reads the command it was asked to run for the flag it
must not pass would not see it. `allow_abbrev=False` is not inherited by a subparser: the parser and each of its subparsers carry
it, and the flag that stands for a person is held to it here (the whole flag parses, no prefix of it does: exit 2).
"""
import argparse

import pytest
from sai_evalset import cli as cli_module


def parsers() -> dict[str, argparse.ArgumentParser]:
    sub = next(a for a in cli_module._parser()._actions if isinstance(a, argparse._SubParsersAction))
    return dict(sub.choices)


EXPORT = ["export", "SET", "--format", "chat", "--split", "holdout"]


def test_the_parser_and_every_subparser_refuse_an_abbreviation():
    assert cli_module._parser().allow_abbrev is False
    assert {name for name, parser in parsers().items() if parser.allow_abbrev} == set()


def test_the_whole_holdout_flag_parses_and_the_split_alone_does_not_take_it():
    assert cli_module._parser().parse_args([*EXPORT, "--holdout"]).holdout is True
    assert cli_module._parser().parse_args(EXPORT).holdout is False


@pytest.mark.parametrize("short", ["--ho", "--hol", "--hold", "--holdo"])
def test_no_prefix_of_the_holdout_flag_parses(short, capsys):
    with pytest.raises(SystemExit) as caught:
        cli_module._parser().parse_args([*EXPORT, short])
    assert caught.value.code == 2 and "unrecognized arguments" in capsys.readouterr().err


@pytest.mark.parametrize("short", ["--rebu", "--top", "--clea"])
def test_no_flag_of_the_other_commands_parses_by_a_prefix_either(short, capsys):
    argv = {"--rebu": ["merge", "SET"], "--top": ["sample", "SET", "--cell", "c"], "--clea": ["list", "SET"]}[short]
    with pytest.raises(SystemExit) as caught:
        cli_module._parser().parse_args([*argv, short])
    assert caught.value.code == 2 and "unrecognized arguments" in capsys.readouterr().err
