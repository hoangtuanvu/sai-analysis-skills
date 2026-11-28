"""The summary contract (sai-loop/summary/1): one agent's trials on one split, as compare reads them.

    {"schema": "sai-loop/summary/1", "job": "<the runner's job name>", "arm": "<a label: baseline, A, …>",
     "split": "dev|test|holdout", "suite_sha256": "<the suite.json's sha256>", "missing": <trials the runner never wrote>,
     "agent_tree_sha256": "<optional: the tree hash of the agent that was measured>",
     "trials": [{"task": "<id>", "attempt": <n>, "reward": 0..1, "void": false, "void_reason": null,
                 "checks": {"<name>": true}, "tokens": {"input": n, "cached": n, "output": n},
                 "tool_calls": n, "turns": n, "duration_s": n}]}

A void trial is one the infrastructure lost (a gateway down, a container that wouldn't start): it carries a reason and no
reward that counts. `build_summary` is the seam where a runner's own trial records become this dict: `sai-loop summarize`
reads a runner's job folder and hands its records to it, and nothing else in the engine knows a runner's layout.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from .refusals import Refusal
from .rules import SPLITS

SCHEMA = "sai-loop/summary/1"
TOKEN_KEYS = ("input", "cached", "output")
MAX_LABEL = 120
_SHA = re.compile(r"[0-9a-f]{64}\Z")


@dataclass(frozen=True)
class Trial:
    task: str
    attempt: int
    reward: float | None
    void: bool
    void_reason: str | None
    checks: dict[str, bool]
    tokens: dict[str, float | None]
    tool_calls: int | None
    turns: int | None
    duration_s: float | None
    trial: str | None = None                      # the runner's name for the trial (Harbor's trial folder): where to read it


@dataclass(frozen=True)
class Summary:
    job: str
    arm: str
    split: str
    suite_sha256: str
    missing: int
    trials: tuple[Trial, ...]
    agent_tree_sha256: str | None = None


def _label(value: object) -> bool:
    """One short line of plain text: compare prints it, so a runner's stack trace can't pass through."""
    return (isinstance(value, str) and 0 < len(value) <= MAX_LABEL
            and not any(unicodedata.category(ch)[0] == "C" for ch in value))


def _int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _optional_count(value: object, what: str, fail) -> int | None:
    if value is not None and not (_int(value) and value >= 0):
        fail(f"{what} isn't a whole number of at least 0")
    return value


def _trial(item: object, index: int, fail) -> Trial:
    where = f"trials[{index}]"
    if not isinstance(item, Mapping):
        fail(f"{where} isn't an object")
    task, attempt = item.get("task"), item.get("attempt")
    if not isinstance(task, str) or not task:
        fail(f"{where}.task isn't a name")
    if not _int(attempt) or attempt < 0:
        fail(f"{where}.attempt isn't a whole number of at least 0")
    void, reason, reward = item.get("void", False), item.get("void_reason"), item.get("reward")
    if not isinstance(void, bool):
        fail(f"{where}.void isn't true or false")
    if reason is not None and not _label(reason):
        fail(f"{where}.void_reason isn't one line of at most {MAX_LABEL} characters")
    if void and not reason:
        fail(f"{where} is void without a void_reason")
    if reward is None:
        if not void:
            fail(f"{where}.reward is missing, and the trial isn't void")
    elif not _number(reward) or not 0 <= reward <= 1:
        fail(f"{where}.reward isn't a number from 0 to 1")
    checks = item.get("checks", {})
    if not isinstance(checks, Mapping) or not all(isinstance(k, str) and isinstance(v, bool) for k, v in checks.items()):
        fail(f"{where}.checks isn't an object of check names and true or false")
    tokens = item.get("tokens") or {}
    if not isinstance(tokens, Mapping):
        fail(f"{where}.tokens isn't an object")
    counts: dict[str, float | None] = {}
    for key in TOKEN_KEYS:
        value = tokens.get(key)
        if value is not None and not (_number(value) and value >= 0):
            fail(f"{where}.tokens.{key} isn't a number of at least 0")
        counts[key] = value
    duration = item.get("duration_s")
    if duration is not None and not (_number(duration) and duration >= 0):
        fail(f"{where}.duration_s isn't a number of at least 0")
    name = item.get("trial")
    if name is not None and not _label(name):
        fail(f"{where}.trial isn't one line of at most {MAX_LABEL} characters")
    return Trial(task, attempt, None if reward is None else float(reward), void, reason, dict(checks), counts,
                 _optional_count(item.get("tool_calls"), f"{where}.tool_calls", fail),
                 _optional_count(item.get("turns"), f"{where}.turns", fail), duration, name)


def parse_summary(data: object, name: str) -> Summary:
    """The summary `data` holds; Refusal("summary-schema") where it breaks the contract."""
    def fail(problem: str):
        raise Refusal("summary-schema", name=name, problem=problem)

    if not isinstance(data, Mapping):
        fail("isn't an object")
    if data.get("schema") != SCHEMA:
        fail(f"schema is {data.get('schema')!r}")
    for key in ("job", "arm"):
        if not _label(data.get(key)):
            fail(f"{key} isn't a name of one line of at most {MAX_LABEL} characters")
    if data.get("split") not in SPLITS:
        fail(f"split isn't one of {', '.join(SPLITS)}")
    if not isinstance(data.get("suite_sha256"), str) or not _SHA.match(data["suite_sha256"]):
        fail("suite_sha256 isn't a sha256 in lower-case hex")
    agent = data.get("agent_tree_sha256")
    if agent is not None and not (isinstance(agent, str) and _SHA.match(agent)):
        fail("agent_tree_sha256 isn't a sha256 in lower-case hex")
    if not _int(data.get("missing")) or data["missing"] < 0:
        fail("missing isn't a whole number of at least 0")
    if not isinstance(data.get("trials"), list):
        fail("trials isn't a list")
    trials = tuple(_trial(item, index, fail) for index, item in enumerate(data["trials"]))
    if not trials and data["missing"] == 0:
        fail("holds no trials, and none are missing")
    if len({(trial.task, trial.attempt) for trial in trials}) != len(trials):
        fail("holds a task and attempt twice")
    return Summary(data["job"], data["arm"], data["split"], data["suite_sha256"], data["missing"], trials, agent)


def load_summary(path: Path) -> Summary:
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        raise Refusal("bad-input", name=path.name, problem=f"{path} can't be read: give the summary file the runner's "
                                                            "job was summarised into") from None
    except UnicodeDecodeError:
        raise Refusal("summary-schema", name=path.name, problem="isn't JSON") from None
    try:
        data = json.loads(text)
    except ValueError:
        raise Refusal("summary-schema", name=path.name, problem="isn't JSON") from None
    return parse_summary(data, path.name)


def _canonical(record: object) -> object:
    if not isinstance(record, Mapping):
        return record
    tokens = record.get("tokens") if isinstance(record.get("tokens"), Mapping) else {}
    reward = record.get("reward")
    return {"task": record.get("task"), "attempt": record.get("attempt"),
            "reward": float(reward) if _number(reward) else reward,
            "void": record.get("void", False), "void_reason": record.get("void_reason"),
            "checks": dict(record["checks"]) if isinstance(record.get("checks"), Mapping) else record.get("checks", {}),
            "tokens": {key: tokens.get(key) for key in TOKEN_KEYS},
            "tool_calls": record.get("tool_calls"), "turns": record.get("turns"), "duration_s": record.get("duration_s"),
            **({"trial": record["trial"]} if record.get("trial") is not None else {})}


def build_summary(records: Iterable[Mapping], *, job: str, arm: str, split: str, suite_sha256: str, missing: int = 0,
                  agent_tree_sha256: str | None = None) -> dict:
    """A summary of a runner's trial records, sorted by task and attempt. Each record is a mapping with task, attempt and
    reward (none for a void trial) and, where the runner knows them, void, void_reason, checks, tokens, tool_calls,
    turns and duration_s. Refused (summary-schema) where the result would break the contract."""
    data: dict = {"schema": SCHEMA, "job": job, "arm": arm, "split": split, "suite_sha256": suite_sha256,
                  "missing": missing, "trials": [_canonical(record) for record in records]}
    if agent_tree_sha256 is not None:
        data["agent_tree_sha256"] = agent_tree_sha256
    parse_summary(data, "the summary")
    data["trials"].sort(key=lambda item: (item["task"], item["attempt"]))
    return data
