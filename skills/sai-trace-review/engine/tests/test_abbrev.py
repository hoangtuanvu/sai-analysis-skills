"""A flag that stands for the user's word is written whole.

`compass-input` builds a bundle only with `--endpoint-cleared`, the user's word that the endpoint Compass will run against is one
their organisation has cleared for these traces unmasked. argparse takes any unambiguous prefix of a long option, so `--endpoint-c`
would parse as that word, which the user never gave, and an agent told to ask before it passes the flag would not see it in the
command. `allow_abbrev=False` is not inherited by a subparser: the parser and each of its subparsers carry it, and the flag is held
to it here (the whole flag parses, no prefix of it does, and a bundle is not built by one). Synthetic traces only.
"""
import argparse
import subprocess

import pytest

from sai_trace import cli as cli_module
from tests.compass_data import tiny, write_json
from tests.traces import CLI


def parsers() -> dict[str, argparse.ArgumentParser]:
    sub = next(a for a in cli_module._parser()._actions if isinstance(a, argparse._SubParsersAction))
    return dict(sub.choices)


COMPASS = ["compass-input", "export.json", "--out", "bundle"]
FLAG = "--endpoint-cleared"


def test_the_parser_and_every_subparser_refuse_an_abbreviation():
    assert cli_module._parser().allow_abbrev is False
    assert {name for name, parser in parsers().items() if parser.allow_abbrev} == set()


def test_the_whole_flag_parses():
    assert cli_module._parser().parse_args([*COMPASS, FLAG]).endpoint_cleared is True
    assert cli_module._parser().parse_args(COMPASS).endpoint_cleared is False


@pytest.mark.parametrize("short", [FLAG[:length] for length in range(4, len(FLAG))])
def test_no_prefix_of_the_flag_parses(short, capsys):
    with pytest.raises(SystemExit) as caught:
        cli_module._parser().parse_args([*COMPASS, short])
    assert caught.value.code == 2 and "unrecognized arguments" in capsys.readouterr().err


def test_a_bundle_is_not_built_by_a_prefix_of_the_flag(tmp_path):
    export = write_json(tmp_path / "in", "one.json", [tiny("trace-0001", "s1")])
    bundle = tmp_path / "bundle"
    done = subprocess.run([*CLI, "compass-input", str(export), "--out", str(bundle), "--endpoint-c"], capture_output=True, text=True,
                          timeout=300, check=False)
    assert done.returncode == 2 and "unrecognized arguments" in done.stderr and not bundle.exists()
    again = subprocess.run([*CLI, "compass-input", str(export), "--out", str(bundle), FLAG], capture_output=True, text=True,
                           timeout=300, check=False)
    assert again.returncode == 0, again.stderr
    assert (bundle / "traces.jsonl").exists()
