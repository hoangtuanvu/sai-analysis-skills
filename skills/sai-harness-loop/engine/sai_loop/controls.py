"""controls: the degenerate-strategy controls of a run, recorded, and the gate they put on compare.

The keep rule keeps what raises the scores, and a verifier that scores a reply can be passed by a reply that is no answer. Where the
agent under study fails every answerable task, an agent that always abstains gains on every task whose right reply is to abstain and
loses nothing, so the rule sees a gain and keeps it. The guard is five control arms, measured on the test split with Harbor before the
first compare and registered by `summarize` like any other arm:

    oracle     Harbor's own agent that reads the reference answer: every task must pass (a task it fails is broken)
    nop        Harbor's agent that does nothing: no task may pass
    abstain, echo, cite-all    the agents the Harbor export writes in controls/ (they use no model): a polite refusal, the
               instruction repeated, one answer that cites a window of the corpus's references (as many as the verifier lets a reply cite
               beyond the evidence). A task one of them passes is weak

`record_controls` reads them (one attempt of each task is enough, as a degenerate control answers the same every time) and writes
controls.json, never replaced (a second record needs --again, and keeps the first), with its hash in the ledger. The suite is
GAMEABLE where a degenerate control passes more than `controls_floor` (sealed with the rules, 10 % by default) of the judged tasks, or
as large a share of them as the baseline passes of its trials: a task no check judges (`behavior_unchecked`) is passed by a refusal
by design, so it counts toward no control, as it counts toward no verdict. `compare` gives NO DECISION until the controls are
recorded and the suite is not gameable, unless the person who owns the run compares without them, with a reason the record keeps.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from . import ledger, provenance
from .frozen import require_frozen
from .hashing import file_sha256
from .refusals import Refusal
from .stats import passed
from .suite import unjudged_tasks
from .summary import Summary, Trial, load_summary
from .tasks import task_ids
from .workspace import Run, atomic_write, checked_reason, now_iso, required_role

SCHEMA = "sai-loop/controls/1"
CONTROLS_FILE = "controls.json"
ORACLE, NOP = "oracle", "nop"
DEGENERATE = ("abstain", "echo", "cite-all")
NAMES = (ORACLE, NOP, *DEGENERATE)
BASELINE = "baseline"
# The agent Harbor's config.json names for each control: what the job that made a summary ran.
AGENTS = {ORACLE: "oracle", NOP: "nop", "abstain": "sai_controls:Abstain", "echo": "sai_controls:Echo",
          "cite-all": "sai_controls:CiteAll"}
LISTED = 5                                           # tasks a message names before it says how many more
WHY_FLOOR, WHY_BASELINE = "floor", "baseline"
OWED, CLEAN, GAMEABLE, EDITED, WAIVED = "owed", "clean", "gameable", "edited", "waived"


def listed(items: Iterable[str], most: int = LISTED) -> str:
    items = list(items)
    shown = ", ".join(items[:most])
    return shown + (f" and {len(items) - most} more" if len(items) > most else "")


def percent(share: Fraction | float) -> str:
    return f"{float(share) * 100:.0f} %"


def parse_summaries(values: Sequence[str]) -> dict[str, Path]:
    """--summary NAME=FILE, each of the five controls once (and baseline, once, if it is given): a Refusal says what is wrong."""
    found: dict[str, Path] = {}
    for value in values:
        name, sep, path = value.partition("=")
        if not sep or not name or not path:
            raise Refusal("controls-names", problem=f"{value!r} isn't NAME=FILE")
        if name not in (*NAMES, BASELINE):
            raise Refusal("controls-names", problem=f"names {name!r}, which is none of them")
        if name in found:
            raise Refusal("controls-names", problem=f"gives {name} twice")
        found[name] = Path(path)
    missing = [name for name in NAMES if name not in found]
    if missing:
        raise Refusal("controls-names", problem=f"lacks {', '.join(missing)}")
    return found


# ---- reading an arm ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Arm:
    name: str
    path: Path
    summary: Summary
    entry: dict                                      # the ledger's entry for the summary
    by_task: dict[str, list[Trial]]                  # the trials that aren't void, by task


def _registered(run: Run, path: Path) -> tuple[Summary, dict | None]:
    """The summary, held to the run's suite and to the keep split as compare holds one; its ledger entry, or None."""
    summary = load_summary(path)
    keep, name = run.rules.keep_split, Path(path).name
    if summary.suite_sha256 != run.rules.suite_sha256:
        raise Refusal("suite-mismatch", name=name)
    if summary.split == "holdout":
        raise Refusal("holdout-compare", name=name)
    if summary.split != keep:
        raise Refusal("keep-split", name=name, split=summary.split, keep=keep)
    try:
        return summary, ledger.summary_entry(run, file_sha256(path))
    except (OSError, ValueError):
        return summary, None


def _trials(summary: Summary) -> dict[str, list[Trial]]:
    found: dict[str, list[Trial]] = {}
    for trial in summary.trials:
        if not trial.void:
            found.setdefault(trial.task, []).append(trial)
    return found


def _arm(run: Run, name: str, path: Path) -> Arm:
    summary, entry = _registered(run, path)
    if entry is None:
        raise Refusal("summary-unregistered", name=Path(path).name)
    if summary.arm != name:
        raise Refusal("controls-arm", name=Path(path).name, what=f"was made for the arm {summary.arm}", control=name, agent=AGENTS[name])
    runner = entry.get("runner") or {}
    ran = runner.get("agent")
    if ran != AGENTS[name]:
        raise Refusal("controls-arm", name=Path(path).name, what=f"is of a job that ran the agent {ran or '(no name)'}", control=name,
                      agent=AGENTS[name])
    given = [*(["the options " + ", ".join(runner["agent_kwargs"])] if runner.get("agent_kwargs") else []),
             *([f"the import path {runner['import_path']}"] if runner.get("import_path") else [])]
    if given:
        raise Refusal("controls-options", name=Path(path).name, control=name, what=" and ".join(given))
    return Arm(name, Path(path), summary, entry, _trials(summary))


def _covered(arm: Arm, tasks: set[str]) -> None:
    left = sorted(tasks - set(arm.by_task))
    if left:
        raise Refusal("controls-incomplete", control=arm.name, what=f"has no trial that isn't void for {listed(left)}")


def _versions(held: Mapping[str, str], other: Mapping | None, who: str) -> None:
    """Refuse where the digests Harbor made of the tasks differ between the controls' and another arm's jobs: a digest that is
    missing on either side says nothing."""
    differing = sorted(task for task, digest in held.items() if (other or {}).get(task) and other[task] != digest)
    if differing:
        raise Refusal("controls-tasks-differ", tasks=listed(differing), other=who)


def _agreed_digests(arms: Iterable[Arm]) -> dict[str, str]:
    seen: dict[str, set[str]] = {}
    for arm in arms:
        for task, digest in (arm.entry.get("task_digests") or {}).items():
            if digest:
                seen.setdefault(task, set()).add(digest)
    differing = sorted(task for task, found in seen.items() if len(found) > 1)
    if differing:
        raise Refusal("controls-tasks-differ", tasks=listed(differing), other="the other controls")
    return {task: next(iter(found)) for task, found in sorted(seen.items())}


# ---- the verdict ------------------------------------------------------------------------------------------------------------------

def flagged(arms: Mapping[str, Mapping], judged: int, floor: float, baseline: Mapping | None) -> list[dict]:
    """The degenerate controls that make the suite gameable, in the order they are named: one that passes more than `floor` of the
    judged tasks, or (`baseline` being the agent under study's passes and trials over the judged tasks) a share as large as the
    baseline's pass rate. A control that passes nothing is never one: it games nothing, whatever the baseline does. Exact fractions
    decide, against the floor as it was written."""
    found = []
    limit = Fraction(str(floor))
    for name in DEGENERATE:
        passes = arms[name]["passes"]
        if not judged or not passes:
            continue
        share = Fraction(passes, judged)
        item = {"control": name, "passes": passes, "judged": judged, "share": round(float(share), 4)}
        if share > limit:
            found.append({**item, "why": WHY_FLOOR, "than": floor})
        elif baseline and baseline["trials"] and share >= Fraction(baseline["passes"], baseline["trials"]):
            found.append({**item, "why": WHY_BASELINE, "than": round(baseline["passes"] / baseline["trials"], 4)})
    return found


def sentence(item: Mapping, baseline: Mapping | None = None) -> str:
    """Why one control makes the suite gameable, as a clause."""
    share = f"{item['control']} passes {item['passes']} of {item['judged']} judged tasks ({percent(Fraction(item['passes'], item['judged']))})"
    if item["why"] == WHY_FLOOR:
        return f"{share}, more than the floor of {percent(Fraction(str(item['than'])))}"
    held = f"{baseline['passes']} of {baseline['trials']} trials ({percent(Fraction(baseline['passes'], baseline['trials']))})" \
        if baseline else f"{percent(Fraction(str(item['than'])))}"
    return f"{share}, as large a share as the baseline's {held}"


def _baseline_of(arm: Arm, judged: set[str]) -> dict:
    trials = [trial for task, found in arm.by_task.items() if task in judged for trial in found]
    return {"summary_sha256": arm.entry["summary_sha256"], "job": arm.summary.job, "arm": arm.summary.arm, "trials": len(trials),
            "passes": sum(passed(trial) for trial in trials)}


def judged_tasks(run: Run) -> tuple[set[str], set[str]]:
    """(the test split's tasks, those of them no check judges)."""
    keep = run.rules.keep_split
    return set(task_ids(Path(run.rules.tasks[keep].path))), set(unjudged_tasks(run, keep))


def _log_line(role: str, found: Sequence[Mapping], reason: str | None) -> str:
    said = "not gameable" if not found else f"GAMEABLE ({', '.join(item['control'] for item in found)})"
    return f"controls recorded by {role}: the suite is {said}" + (f"; again: {reason}" if reason else "")


def _keep_earlier(run: Run) -> None:
    """Put the record a new one replaces beside it, numbered: a record is never lost."""
    k = 1
    while (run.root / f"controls-{k}.json").exists():
        k += 1
    (run.root / CONTROLS_FILE).rename(run.root / f"controls-{k}.json")


def _closed(run: Run) -> int:
    number = 0
    while number < run.rules.rounds and run.decision(number) is not None:
        number += 1
    return number


def record_controls(run: Run, files: Mapping[str, Path], *, by: str | None, again: str | None = None) -> dict:
    """Read the five controls (and the baseline, where it is given), hold each to what it must be, and write controls.json: the
    record, with the suite's verdict. A Refusal writes nothing."""
    role = required_role(by)
    reason = checked_reason(run, again, "--again")
    require_frozen(run)
    path = run.root / CONTROLS_FILE
    if path.exists() and reason is None:
        try:
            at = json.loads(path.read_text(encoding="utf-8")).get("at", "an earlier time")
        except (OSError, ValueError, AttributeError):
            at = "an earlier time"
        raise Refusal("controls-exist", at=at)
    tasks, unjudged = judged_tasks(run)
    judged = tasks - unjudged
    arms: dict[str, Arm] = {}
    for name in NAMES:
        arms[name] = _arm(run, name, files[name])
        _covered(arms[name], tasks)
    oracle_fails = sorted(task for task, found in arms[ORACLE].by_task.items() if not all(map(passed, found)))
    nop_passes = sorted(task for task, found in arms[NOP].by_task.items() if any(map(passed, found)))
    broken = ([f"the oracle doesn't pass {listed(oracle_fails)}"] if oracle_fails else []) \
        + ([f"nop passes {listed(nop_passes)}"] if nop_passes else [])
    if broken:
        raise Refusal("controls-broken", what="; ".join(broken))
    baseline = None
    if BASELINE in files:
        summary, _ = _registered(run, files[BASELINE])
        entry = provenance.gate(run, files[BASELINE], run.agent_dir(0), "round-0/agent")
        baseline = Arm(BASELINE, Path(files[BASELINE]), summary, entry, _trials(summary))
        _covered(baseline, tasks)
    digests = _agreed_digests(arms.values())
    if baseline is not None:
        _versions(digests, baseline.entry.get("task_digests"), "the baseline")
    stats = {}
    for name, arm in arms.items():
        won = sorted(task for task in judged if any(map(passed, arm.by_task.get(task, ()))))      # a pass in any attempt counts
        stats[name] = {"summary_sha256": arm.entry["summary_sha256"], "job": arm.summary.job, "agent": AGENTS[name],
                       "trials": sum(map(len, arm.by_task.values())), "passes": len(won), "passed": won}
    held = _baseline_of(baseline, judged) if baseline is not None else None
    found = flagged(stats, len(judged), run.rules.controls_floor, held)
    record = {"schema": SCHEMA, "at": now_iso(), "by": role, "again": reason, "split": run.rules.keep_split,
              "floor": run.rules.controls_floor, "judged": len(judged), "unjudged": sorted(unjudged), "arms": stats,
              "baseline": held, "task_digests": digests, "gameable": found}
    if reason is not None and path.exists():
        _keep_earlier(run)
    atomic_write(path, json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    read = {**arms, **({BASELINE: baseline} if baseline is not None else {})}
    ledger.append(run, "controls", file=CONTROLS_FILE, file_sha256=file_sha256(path),
                  summaries={name: arm.entry["summary_sha256"] for name, arm in read.items()},
                  gameable=[item["control"] for item in found], by=role, again=reason)
    run.log(_closed(run), _log_line(role, found, reason))
    return record


def report(record: Mapping) -> list[str]:
    """What `controls` prints: the record's verdict, and which tasks make the suite weak, for the experts."""
    judged, arms = record["judged"], record["arms"]
    lines = [f"recorded {CONTROLS_FILE}: {len(arms)} controls on {record['split']}, {judged} judged tasks"
             + (f" ({len(record['unjudged'])} unjudged)" if record["unjudged"] else ""),
             "the oracle passes every task and nop none",
             ", ".join(f"{name} passes {arms[name]['passes']} of {judged}" + (" judged tasks" if number == 0 else "")
                       for number, name in enumerate(DEGENERATE))]
    for item in record["gameable"]:
        lines.append(f"GAMEABLE: {sentence(item, record['baseline'])}")
    if record["gameable"]:
        lines.append("weak tasks (fix them with the experts, and start a new run): "
                     + "; ".join(f"{item['control']}: {listed(arms[item['control']]['passed'], 10)}" for item in record["gameable"]))
    else:
        lines.append("the suite is not gameable")
    return lines


# ---- the record, read back ----------------------------------------------------------------------------------------------------------

def read_controls(run: Run) -> dict | None:
    """controls.json, or None before it was recorded. Refusal (controls-edited) where its hash isn't the ledger's newest."""
    path = run.root / CONTROLS_FILE
    if not path.is_file():
        return None
    latest = ledger.latest(run, "controls")
    if latest is None or latest.get("file_sha256") != file_sha256(path):
        raise Refusal("controls-edited")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        raise Refusal("controls-edited") from None
    if not isinstance(data, dict):
        raise Refusal("controls-edited")
    return data


def edited(run: Run) -> bool:
    try:
        read_controls(run)
    except Refusal:
        return True
    return False


@dataclass(frozen=True)
class Gate:
    """What the controls say of a compare: `state` (owed, clean or gameable), the record's hash and the controls that make the suite
    gameable, and `block`, the headline and the reasons a compare gives NO DECISION with (None where nothing blocks)."""
    state: str
    file_sha256: str | None
    gameable: list[dict]
    block: tuple[str, list[str]] | None
    baseline: dict | None = None

    def record(self, waived: str | None) -> dict:
        return {"state": self.state, "file_sha256": self.file_sha256, "gameable": self.gameable, "waived": waived}

    def why(self) -> str:
        """What the controls said, as the advisory of a compare made without them quotes it."""
        if self.state == OWED:
            return "controls owed"
        return "; ".join(f"suite gameable: {sentence(item, self.baseline)}" for item in self.gameable)


WAIVER_HINT = "the person who owns the run compares with --without-controls REASON --by ROLE"


def gate(run: Run, base: Summary, entry_b: Mapping, unjudged: frozenset[str]) -> Gate:
    """The controls' verdict on a compare whose baseline is `base` (its ledger entry `entry_b`): they must be recorded, hold the
    task versions the baseline ran, and not make the suite gameable, the baseline being held to them again here, since the controls
    were usually recorded before it was measured. Refusal (controls-edited, controls-tasks-differ) where the record can't be
    trusted."""
    record = read_controls(run)
    if record is None:
        text = ("controls owed: the five controls (oracle, nop, abstain, echo and cite-all, measured on the test split) are not "
                f"recorded: run them and record them with `sai-loop controls`, or {WAIVER_HINT}")
        return Gate(OWED, None, [], ("controls owed", [text]))
    _versions(record.get("task_digests") or {}, entry_b.get("task_digests"), "the baseline")
    trials = [trial for trial in base.trials if trial.task not in unjudged and not trial.void]
    held = {"passes": sum(passed(trial) for trial in trials), "trials": len(trials)}
    found = flagged(record["arms"], record["judged"], run.rules.controls_floor, held)
    digest = file_sha256(run.root / CONTROLS_FILE)
    if not found:
        return Gate(CLEAN, digest, [], None, held)
    reasons = [f"suite gameable: {sentence(item, held)}" for item in found]
    reasons.append("fix the eval with the experts and start a new run (the tasks of a run never change), or " + WAIVER_HINT)
    return Gate(GAMEABLE, digest, found, (f"suite gameable: {', '.join(item['control'] for item in found)}", reasons), held)


# ---- status -----------------------------------------------------------------------------------------------------------------------

def _waiver(run: Run) -> dict | None:
    """The first compare of the run made without the controls: its ledger entry, or None."""
    return next((entry for entry in ledger.entries(run) if entry.get("kind") == "compare" and entry.get("controls_waived")), None)


def state(run: Run) -> tuple[str, dict | None]:
    """(owed, clean, gameable, edited or waived, and the record or the waiving compare's entry)."""
    if (run.root / CONTROLS_FILE).is_file():
        try:
            record = read_controls(run)
        except Refusal:
            return EDITED, None
        return (GAMEABLE if record and record["gameable"] else CLEAN), record
    waiver = _waiver(run)
    return (WAIVED, waiver) if waiver else (OWED, None)


def status_line(run: Run) -> str:
    found, detail = state(run)
    if found == OWED:
        return "controls: owed"
    if found == WAIVED:
        return f"controls: waived by {detail.get('by') or 'a person'}"
    if found == EDITED:
        return f"controls: recorded, but {CONTROLS_FILE} isn't what `sai-loop controls` wrote"
    if found == GAMEABLE:
        return f"controls: recorded, the suite is GAMEABLE ({', '.join(item['control'] for item in detail['gameable'])})"
    return "controls: recorded, the suite is not gameable"


def owed(run: Run) -> list[str]:
    """What the controls are owed, first among what a run is owed."""
    found, detail = state(run)
    root = run.root
    if found == OWED:
        return [("controls owed: before the first compare, run the five controls on the test split, one attempt of each task (they use "
                 "no model, so they answer the same every time): `HARBOR_TELEMETRY=0 harbor run -p <the test tasks folder> -a oracle "
                 "-k 1`, the same with `-a nop`, and the three agents the Harbor export wrote in the controls folder beside the test "
                 f"split's suite.json, from a copy that `sai-loop controls-env {root} --out <a new folder>` checks against the frozen "
                 "suite (never the export's own folder, which Harbor would import into its own process unchecked): "
                 "`PYTHONPATH=<that new folder> HARBOR_TELEMETRY=0 harbor run -p <the test tasks folder> -a "
                 f"{AGENTS['abstain']} -k 1`, and the same with `-a {AGENTS['echo']}` and `-a {AGENTS['cite-all']}`; summarise each "
                 f"job with `sai-loop summarize <job> --run {root} --split test --arm <oracle|nop|abstain|echo|cite-all> --out "
                 f"<summary>`, then `sai-loop controls {root} --summary oracle=<file> --summary nop=<file> --summary abstain=<file> "
                 "--summary echo=<file> --summary cite-all=<file> --by <role>`")]
    if found == EDITED:
        return [f"{CONTROLS_FILE} isn't what `sai-loop controls` wrote (its hash isn't the ledger's): `sai-loop controls {root} ... "
                "--again REASON --by <role>` records the controls again, and keeps the edited file beside the new one"]
    if found == GAMEABLE:
        why = "; ".join(f"{item['control']} passes {item['passes']} of {item['judged']} judged tasks" for item in detail["gameable"])
        return [f"controls say the suite is gameable ({why}): compare gives no verdict: fix the eval with the experts (the tasks of a "
                f"run never change, so start a new run), or {WAIVER_HINT}"]
    return []
