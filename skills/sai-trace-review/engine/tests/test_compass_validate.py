"""The validator `--check` runs inside the isolated environment (sai_trace/compass_validate.py), tested without Compass and
without the network: stand-ins for `compass.cli.main`, `compass.version` and `trace_ingest.models` are put in sys.modules,
which is where the validator imports them from, so every branch of it runs in a default test run. The one test that runs it
against the real Compass is opt-in (test_compass_check.py, `-m compass_integration`).

What is held: the report it prints (one `COMPASS-INPUT-REPORT {json}` line, the engine reads it back), its counts (records,
conversations, observations, tool calls and definitions, losses by code, unresolved parents, truncation), and its three
refusals (usage, a config Compass rejects, traces Compass can't load), each an `error` with Compass's own words, cut to a
length that names the record and the field. Synthetic values only."""

import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from sai_trace import compass_check
from sai_trace.compass_validate import LIMIT, SENTINEL, main

UNSET = object()


class SetupError(Exception):
    """Compass's own error for a config it rejects."""


class Loader:
    """What `_configured_trace_loader` returns: it loads a snapshot of traces, and describes what it read."""

    def __init__(self, traces=(), description=None, error=None):
        self.traces = list(traces)
        self.error = error
        self.description = description or {}

    def load(self):
        if self.error is not None:
            raise self.error
        return self.traces

    def describe(self):
        return self.description


def span(definitions=UNSET, children=()):
    return SimpleNamespace(tool_definitions=definitions, children=list(children))


def trace(losses=(), roots=()):
    return SimpleNamespace(losses=[SimpleNamespace(code=code) for code in losses], root_spans=list(roots))


@pytest.fixture
def compass(monkeypatch, tmp_path):
    """Puts the stand-ins in sys.modules and returns what the validator asked of them."""
    asked: dict = {"config": [], "loader": []}
    state = SimpleNamespace(
        config=SimpleNamespace(compass_signals=[("tool_issues", object()), ("sentiment", None)], ethos_path=None,
                               trace=object()),
        setup_error=None, loader=Loader([trace()], {"export_trace_count": 1, "trace_count": 1, "observation_count": 2}))

    def get_config(argv):
        asked["config"].append(argv)
        if state.setup_error is not None:
            raise state.setup_error
        return state.config

    def configured_trace_loader(trace_config):
        asked["loader"].append(trace_config)
        return state.loader

    modules = {
        "compass": types.ModuleType("compass"), "compass.cli": types.ModuleType("compass.cli"),
        "compass.cli.main": types.SimpleNamespace(SetupError=SetupError, get_config=get_config,
                                                  _configured_trace_loader=configured_trace_loader),
        "compass.version": types.SimpleNamespace(__version__="0.2.2"),
        "trace_ingest": types.ModuleType("trace_ingest"), "trace_ingest.models": types.SimpleNamespace(UNSET=UNSET)}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delenv("LITELLM_LOCAL_MODEL_COST_MAP", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    state.asked = asked
    return state


def report_of(capsys) -> dict:
    """The one report line the validator printed, read back as the engine reads it."""
    out = capsys.readouterr().out
    assert out.count(SENTINEL) == 1 and out.endswith("\n") and out.count("\n") == 1
    report = compass_check.read_report(out)
    assert isinstance(report, dict)
    return report


# ---- usage -------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("arguments", [[], ["a.yaml", "b.yaml"]])
def test_without_exactly_one_config_it_says_so_and_never_imports_compass(arguments, capsys, monkeypatch):
    for name in [m for m in sys.modules if m.split(".")[0] in ("compass", "trace_ingest")]:
        monkeypatch.delitem(sys.modules, name)
    assert main(arguments) == 1
    assert report_of(capsys) == {"error": "usage: compass_validate.py <compass.yaml>"}
    assert not [m for m in sys.modules if m.split(".")[0] in ("compass", "trace_ingest")]


# ---- a bundle Compass reads --------------------------------------------------------------------------------------------

def test_it_reads_the_config_it_is_given_and_reports_what_compass_read(compass, capsys):
    compass.loader = Loader(
        [trace(losses=["merge_incomplete", "merge_incomplete", "turn_gap"],
               roots=[span([1, 2], children=[span(UNSET, children=[span([3])]), span([])])]),
         trace(roots=[span(UNSET)])],
        {"export_trace_count": 20, "trace_count": 11, "observation_count": 54, "call_count": 12,
         "unresolved_parent_count": 3, "truncated": True})
    assert main(["/tmp/elsewhere/compass.yaml"]) == 0
    assert compass.asked["config"] == [["--config", "/tmp/elsewhere/compass.yaml"]]
    assert report_of(capsys) == {
        "compass": "0.2.2", "signals": ["tool_issues"], "ethos": None, "records": 20, "conversations": 11,
        "observations": 54, "tool_calls": 12, "tool_definitions": 3, "unresolved_parents": 3, "truncated": True,
        "losses": {"merge_incomplete": 2, "turn_gap": 1}}


def test_tool_definitions_are_counted_through_every_level_of_spans(compass, capsys):
    deep = span([1], children=[span([1, 2], children=[span([1, 2, 3], children=[span(UNSET)])])])
    compass.loader = Loader([trace(roots=[deep, span([1])])], {})
    assert main(["compass.yaml"]) == 0
    assert report_of(capsys)["tool_definitions"] == 1 + 2 + 3 + 1


def test_the_ethos_path_and_only_the_signals_that_are_on_are_reported(compass, capsys):
    compass.config.ethos_path = Path("/bundle/ETHOS.md")
    compass.config.compass_signals = [("a", 1), ("b", None), ("c", False)]
    assert main(["compass.yaml"]) == 0
    report = report_of(capsys)
    assert report["ethos"] == "/bundle/ETHOS.md" and report["signals"] == ["a", "c"]


def test_nothing_in_the_report_needs_json_to_know_its_type(compass, capsys):
    compass.loader = Loader([trace(losses=[Path("/odd")])], {"export_trace_count": Path("/n")})
    assert main(["compass.yaml"]) == 0
    assert report_of(capsys)["records"] == "/n"                       # default=str: a value of another type is its text


def test_the_validator_asks_for_no_model_and_leaves_its_settings_for_no_fetch(compass, capsys):
    """litellm and the Hugging Face hub are told not to fetch, by default, before Compass is imported."""
    assert main(["compass.yaml"]) == 0
    assert os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] == "True" and os.environ["HF_HUB_OFFLINE"] == "1"
    capsys.readouterr()


def test_a_setting_the_caller_made_is_not_overridden(compass, capsys, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    assert main(["compass.yaml"]) == 0
    assert os.environ["HF_HUB_OFFLINE"] == "0"
    capsys.readouterr()


# ---- a bundle Compass refuses ------------------------------------------------------------------------------------------

def test_a_config_compass_rejects_is_an_error_in_its_words(compass, capsys):
    compass.setup_error = SetupError("trace.max_traces must be at least 1")
    assert main(["compass.yaml"]) == 1
    assert report_of(capsys) == {"compass": "0.2.2", "error": "CONFIG INVALID: trace.max_traces must be at least 1"}
    assert compass.asked["loader"] == []                              # it went no further


def test_traces_compass_cannot_load_are_an_error_with_the_type_and_the_message(compass, capsys):
    compass.loader = Loader(error=ValueError("record 3: scores.0.NUMERIC.timestamp Field required"))
    assert main(["compass.yaml"]) == 1
    report = report_of(capsys)
    assert report["error"] == "TRACES INVALID: ValueError: record 3: scores.0.NUMERIC.timestamp Field required"
    assert report["compass"] == "0.2.2" and report["signals"] == ["tool_issues"]


def test_an_error_is_cut_to_a_length_that_still_names_the_record(compass, capsys):
    compass.loader = Loader(error=ValueError("record 3: " + "x" * 10 * LIMIT))
    assert main(["compass.yaml"]) == 1
    error = report_of(capsys)["error"]
    assert len(error) == LIMIT and error.startswith("TRACES INVALID: ValueError: record 3: ")


def test_the_engines_reader_takes_the_last_report_line_among_noise(compass, capsys, monkeypatch):
    """Compass and uv may print to stdout too: the report is the last line that starts with the sentinel."""
    assert main(["compass.yaml"]) == 0
    line = capsys.readouterr().out
    noisy = f"a warning from litellm\n{SENTINEL} not json\n{line}trailing noise\n"
    assert compass_check.read_report(noisy)["compass"] == "0.2.2"
    assert compass_check.read_report("nothing here\n") is None
    assert compass_check.read_report(f"{SENTINEL} [1, 2]\n") is None
    assert json.loads(line.removeprefix(SENTINEL + " "))["compass"] == "0.2.2"
