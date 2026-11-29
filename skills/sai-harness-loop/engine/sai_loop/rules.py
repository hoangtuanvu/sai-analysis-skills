"""rules.yaml: what a run fixed before its first round, and what no round may change.

It holds the hash of each suite file, of each split's tasks, of the ethos and of the baseline agent; the budget (rounds, candidates a
round, the stop rule) and the attempts per task and split; the keep rule's alpha (the level a drop must reach to block), its
gain_alpha (the level a gain must reach for a KEEP) and the least number of judged tasks; the controls' floor (the share of
the judged tasks a degenerate control may pass before the suite is called gameable); the change scope (which levers a
candidate may use) and the surfaces that belong to each lever; and the keep rule's text. The engine writes it once, at init, and
seals all of it; the person who owns the run changes change_scope, surfaces and gain_alpha with `rescope`, which records why,
and nothing else changes.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .hashing import sha256_text
from .refusals import Refusal
from .yamlio import dump_yaml

SCHEMA = "sai-loop/rules/1"
RULES_FILE = "rules.yaml"
SPLITS = ("dev", "test", "holdout")
REQUIRED_SPLITS = ("dev", "test")
KEEP_SPLIT = "test"
LEVERS = ("prompt", "tool", "routing", "skill", "middleware", "model", "context")
APPROVAL = "with-approval"
SCOPE_VALUES = ("yes", "no", APPROVAL)
DEFAULT_ATTEMPTS = {"dev": 1, "test": 4, "holdout": 3}      # four on test: fewer give a real gain under an 80 % chance of a KEEP (power.py)
DEFAULT_ALPHA = 0.05
MAX_ALPHA = 0.2
DEFAULT_GAIN_ALPHA = 0.10
MAX_GAIN_ALPHA = 1.0                                     # 1 turns the gain test off: the rule is then the screen for harm alone
MIN_JUDGED_CAP = 10                                      # the default minimum of judged tasks is 10, or half of the test tasks
DEFAULT_CONTROLS_FLOOR = 0.10                            # a degenerate control may pass this share of the judged tasks, and no more
MAX_CONTROLS_FLOOR = 0.5                                 # a floor above it would let a control pass half the tasks: not a guard
DEFAULT_SCOPE = {"prompt": "yes", "tool": "yes", "routing": "yes", "skill": "yes", "middleware": "yes",
                 "context": "yes", "model": APPROVAL}
DEFAULT_SURFACES: dict[str, list[str]] = {
    "prompt": ["agent.yaml#system_prompt", "prompts/**"],
    "tool": ["tools.yaml", "tools/**"],
    "routing": ["agent.yaml#subagents", "routing.yaml"],
    "skill": ["skills/**"],
    "middleware": ["middleware.py", "middleware/**"],
    "model": ["agent.yaml#model"],
    "context": ["agent.yaml#context", "context.yaml"],             # no catch-all: a key no lever names is unclassified (scan-diff: unscoped)
}
# What init seals in frozen/rules.json, and verify-frozen holds rules.yaml to: all of it. `rescope` is the one way to change
# change_scope and surfaces, and it seals the new rules again and records the change in frozen/rules-history.jsonl.
SEALED = ("schema", "created", "engine", "suite", "ethos", "agent", "tasks", "budget", "attempts", "keep_split", "alpha",
          "gain_alpha", "min_judged_tasks", "controls_floor", "change_scope", "surfaces", "keep_rule")
SEAL_FILE = "rules.json"
HISTORY_FILE = "rules-history.jsonl"
MAX_ROUNDS = 50
MAX_CANDIDATES = 4
KEEP_RULE_TEXT = """\
KEEP a candidate only if, on the test split, with the same attempts per task for both agents and
at least min_judged_tasks judged tasks, (a) it passes more trials than the agent under study (or
as many trials and more checks), (b) no task and no check passes significantly fewer times: a
one-sided Fisher exact test of its passes against the agent under study's, task by task and check
by check, gives no p below alpha, and (c) its gain is shown: a one-sided Fisher exact test of its
total passes against the agent under study's, over all trials, gives a p below gain_alpha (a tie in
passes shows no gain, and gain_alpha 1 turns this test off). A drop that is not significant is
listed, to be read before anything is accepted, and does not block. Otherwise DROP.
A trial passes when its reward is 1. If either side has a void or a missing trial the result is
INCOMPLETE, and if the attempts per task differ between the two sides, fewer than
min_judged_tasks tasks are judged, or the run's controls are not recorded or say the suite is
gameable (a degenerate control passes more than controls_floor of the judged tasks, or as large a
share of them as the agent under study), there is NO DECISION: none of these is a verdict. The
person who owns the run may compare without the controls, with --without-controls and a reason,
which the record keeps. The splits, the attempts, alpha, min_judged_tasks, controls_floor, this
rule and the stop rule never change during a run, and gain_alpha changes only through rescope,
which records the old level, the new one and why.
"""


@dataclass(frozen=True)
class Item:
    """A frozen path and its hash: a file's sha256, or a folder's tree hash."""
    path: str
    sha256: str


@dataclass(frozen=True)
class TasksItem(Item):
    count: int = 0


@dataclass(frozen=True)
class Rules:
    created: str
    engine: str
    suites: tuple[Item, ...]                    # the suite.json of each export (the Harbor export writes one for each split)
    ethos: Item | None
    agent: Item
    tasks: dict[str, TasksItem]
    rounds: int
    candidates: int
    stop_after_no_keep: int
    attempts: dict[str, int]
    keep_split: str = KEEP_SPLIT
    alpha: float = DEFAULT_ALPHA
    min_judged_tasks: int = 1
    gain_alpha: float = DEFAULT_GAIN_ALPHA
    controls_floor: float = DEFAULT_CONTROLS_FLOOR
    change_scope: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_SCOPE))
    surfaces: dict[str, list[str]] = field(default_factory=lambda: {k: list(v) for k, v in DEFAULT_SURFACES.items()})
    keep_rule: str = KEEP_RULE_TEXT

    @property
    def suite_sha256(self) -> str:
        """The suite's identity, which every summary is stamped with: the file's sha256 where there is one file, else the sha256
        of the files' hashes, sorted, one a line, so that the order they were given in changes nothing."""
        if len(self.suites) == 1:
            return self.suites[0].sha256
        return sha256_text("".join(sorted(f"{item.sha256}\n" for item in self.suites)))

    def to_data(self) -> dict:
        def item(entry: Item) -> dict:
            return {"path": entry.path, "sha256": entry.sha256}

        return {
            "schema": SCHEMA, "created": self.created, "engine": self.engine,
            "suite": item(self.suites[0]) if len(self.suites) == 1 else [item(entry) for entry in self.suites],
            "ethos": item(self.ethos) if self.ethos else None,
            "agent": item(self.agent),
            "tasks": {split: {**item(entry), "tasks": entry.count} for split, entry in self.tasks.items()},
            "budget": {"rounds": self.rounds, "candidates": self.candidates,
                       "stop_after_no_keep": self.stop_after_no_keep},
            "attempts": dict(self.attempts),
            "keep_split": self.keep_split, "alpha": self.alpha, "gain_alpha": self.gain_alpha,
            "min_judged_tasks": self.min_judged_tasks, "controls_floor": self.controls_floor,
            "change_scope": dict(self.change_scope),
            "surfaces": {lever: list(patterns) for lever, patterns in self.surfaces.items()},
            "keep_rule": self.keep_rule,
        }


def sealed(rules: Rules) -> dict:
    """The parts of the rules that never change during a run, as plain JSON data."""
    data = rules.to_data()
    return {key: data[key] for key in SEALED}


def seal_text(rules: Rules) -> str:
    """The sealed rules as the text frozen/rules.json holds; its sha256 is what the history records."""
    return json.dumps(sealed(rules), indent=1, sort_keys=True) + "\n"


def dump_rules(rules: Rules) -> str:
    return dump_yaml(rules.to_data())


def _unreadable(folder: Path, problem: str) -> Refusal:
    return Refusal("rules-unreadable", path=folder, problem=problem)


def _mapping(folder: Path, data: object, name: str) -> Mapping:
    if not isinstance(data, Mapping):
        raise _unreadable(folder, f"{name} is not a mapping")
    return data


def _int(folder: Path, value: object, name: str, least: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise _unreadable(folder, f"{name} is not a whole number of at least {least}")
    return value


def _text(folder: Path, value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise _unreadable(folder, f"{name} is not text")
    return value


def _item(folder: Path, data: object, name: str) -> Item:
    data = _mapping(folder, data, name)
    return Item(_text(folder, data.get("path"), f"{name}.path"), _text(folder, data.get("sha256"), f"{name}.sha256"))


def _suites(folder: Path, data: object) -> tuple[Item, ...]:
    """`suite`: one file as {path, sha256}, or a list of two or more, one for each export."""
    if isinstance(data, list):
        if len(data) < 2:
            raise _unreadable(folder, "suite is a list of fewer than two files: write one file as {path, sha256}")
        return tuple(_item(folder, entry, f"suite[{number}]") for number, entry in enumerate(data, 1))
    return (_item(folder, data, "suite"),)


def _alpha(folder: Path, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= MAX_ALPHA:
        raise _unreadable(folder, f"alpha is not a number above 0 and at most {MAX_ALPHA}")
    return float(value)


def _gain_alpha(folder: Path, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= MAX_GAIN_ALPHA:
        raise _unreadable(folder, f"gain_alpha is not a number above 0 and at most {MAX_GAIN_ALPHA:g}")
    return float(value)


def _controls_floor(folder: Path, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= MAX_CONTROLS_FLOOR:
        raise _unreadable(folder, f"controls_floor is not a number from 0 to {MAX_CONTROLS_FLOOR:g}")
    return float(value)


def check_controls_floor(value: object, name: str = "--controls-floor") -> float:
    """The floor of the controls as a person gives it (init): from 0 to MAX_CONTROLS_FLOOR."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= MAX_CONTROLS_FLOOR:
        raise Refusal("bad-input", name=name,
                      problem=f"is {value}: give a number from 0 to {MAX_CONTROLS_FLOOR:g}, the share of the judged tasks a degenerate "
                              f"control may pass before the suite is called gameable ({DEFAULT_CONTROLS_FLOOR:g} by default; more than "
                              "half would not be a guard)")
    return float(value)


def check_gain_alpha(value: object, name: str = "--gain-alpha") -> float:
    """The level of the gain test as a person gives it (init, rescope): above 0 and at most 1, where 1 turns the test off."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= MAX_GAIN_ALPHA:
        raise Refusal("bad-input", name=name,
                      problem=f"is {value}: give a number above 0 and at most {MAX_GAIN_ALPHA:g}, the level the chance of a gain must be "
                              f"below for a KEEP ({DEFAULT_GAIN_ALPHA:g} by default; 1 turns the gain test off, and the rule is "
                              "then the screen for harm alone)")
    return float(value)


def default_min_judged(test_tasks: int) -> int:
    """The least number of judged tasks a compare needs: 10, or half of the test tasks where there are fewer than 20."""
    return max(1, min(MIN_JUDGED_CAP, -(-test_tasks // 2)))


def _scope_value(folder: Path, value: object, lever: str) -> str:
    if value is True:                                    # a person who writes `yes` unquoted gets a boolean from YAML
        return "yes"
    if value is False:
        return "no"
    if value not in SCOPE_VALUES:
        raise _unreadable(folder, f"change_scope.{lever} is not yes, no or {APPROVAL}")
    return value


def load_rules(folder: Path) -> Rules:
    """The rules of the run in `folder`."""
    folder = Path(folder)
    path = folder / RULES_FILE
    if not path.is_file():
        raise Refusal("not-a-run", path=folder)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise _unreadable(folder, f"not YAML: {type(exc).__name__}") from None
    data = _mapping(folder, data, "rules.yaml")
    if data.get("schema") != SCHEMA:
        raise _unreadable(folder, f"schema is {data.get('schema')!r}, not {SCHEMA}")
    tasks_data = _mapping(folder, data.get("tasks"), "tasks")
    tasks: dict[str, TasksItem] = {}
    for split in SPLITS:
        if split in tasks_data:
            entry = _item(folder, tasks_data[split], f"tasks.{split}")
            tasks[split] = TasksItem(entry.path, entry.sha256, _int(folder, tasks_data[split].get("tasks"),
                                                                    f"tasks.{split}.tasks", 0))
    if any(split not in tasks for split in REQUIRED_SPLITS):
        raise _unreadable(folder, "tasks lacks dev or test")
    budget = _mapping(folder, data.get("budget"), "budget")
    attempts = _mapping(folder, data.get("attempts"), "attempts")
    scope_data = _mapping(folder, data.get("change_scope"), "change_scope")
    scope = {lever: _scope_value(folder, scope_data.get(lever, "no"), lever) for lever in LEVERS}
    surfaces_data = data.get("surfaces")
    surfaces = {lever: list(patterns) for lever, patterns in DEFAULT_SURFACES.items()}
    if surfaces_data is not None:
        surfaces_data = _mapping(folder, surfaces_data, "surfaces")
        for lever, patterns in surfaces_data.items():
            if lever not in LEVERS or not isinstance(patterns, list) or not all(isinstance(p, str) for p in patterns):
                raise _unreadable(folder, f"surfaces.{lever} is not a list of patterns of a lever")
            surfaces[lever] = list(patterns)
    return Rules(
        created=_text(folder, data.get("created"), "created"), engine=_text(folder, data.get("engine"), "engine"),
        suites=_suites(folder, data.get("suite")),
        ethos=_item(folder, data["ethos"], "ethos") if data.get("ethos") else None,
        agent=_item(folder, data.get("agent"), "agent"), tasks=tasks,
        rounds=_int(folder, budget.get("rounds"), "budget.rounds"),
        candidates=_int(folder, budget.get("candidates"), "budget.candidates"),
        stop_after_no_keep=_int(folder, budget.get("stop_after_no_keep"), "budget.stop_after_no_keep"),
        attempts={split: _int(folder, attempts.get(split), f"attempts.{split}") for split in tasks},
        keep_split=_text(folder, data.get("keep_split", KEEP_SPLIT), "keep_split"),
        alpha=_alpha(folder, data.get("alpha")), gain_alpha=_gain_alpha(folder, data.get("gain_alpha")),
        min_judged_tasks=_int(folder, data.get("min_judged_tasks"), "min_judged_tasks"),
        controls_floor=_controls_floor(folder, data.get("controls_floor")),
        change_scope=scope, surfaces=surfaces, keep_rule=_text(folder, data.get("keep_rule"), "keep_rule"))


def parse_tasks(values: list[str]) -> dict[str, Path]:
    """--tasks split=folder, once for each split."""
    found: dict[str, Path] = {}
    for value in values:
        split, sep, folder = value.partition("=")
        if not sep or not split or not folder:
            raise Refusal("bad-tasks", problem=f"{value!r} isn't split=folder")
        if split not in SPLITS:
            raise Refusal("bad-tasks", problem=f"{split!r} isn't a split")
        if split in found:
            raise Refusal("bad-tasks", problem=f"gives {split} twice")
        found[split] = Path(folder)
    return found


def parse_attempts(text: str) -> dict[str, int]:
    """--attempts dev=1,test=2,holdout=3: the attempts per task of the splits named."""
    found: dict[str, int] = {}
    for pair in text.split(","):
        split, sep, number = pair.strip().partition("=")
        if not sep or split not in SPLITS or not number.strip().isdigit() or int(number) < 1 or split in found:
            raise Refusal("bad-input", name="--attempts",
                          problem=f"{pair.strip()!r} isn't a split and a number, once each: write split=number pairs, "
                                  "such as dev=1,test=2,holdout=3")
        found[split] = int(number)
    return found
