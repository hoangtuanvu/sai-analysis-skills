"""compare: the keep rule, applied to two summaries of the same tasks measured the same way.

    KEEP         the candidate passes more trials (or as many and more checks); no task and no check passes SIGNIFICANTLY
                 fewer times (a one-sided Fisher exact test of its passes against the baseline's, task by task and check by
                 check, gives no p below alpha, 0.05 by default); and its gain is shown (the same test of its total passes
                 over all trials gives a p below gain_alpha, 0.10 by default; 1 turns this test off)
    DROP         anything else
    INCOMPLETE   either side has a void or a missing trial: re-run those first (no verdict)
    NO DECISION  the attempts per task differ between the sides, or fewer tasks than min_judged_tasks are judged, or the run's
                 controls are owed or say the suite is gameable (controls.py), unless the person compares without them (no verdict)

This is the keep rule of NVIDIA's FreeCAD harness-optimization example (more runs passed, or as many and more checks) with two
tests added. A test of the drops in place of "no check passes fewer times": a rule that no task may pass even once fewer was nearly
unreachable for a stochastic agent (30 tasks, two attempts, a true gain of 15 points: P(more passes) 86 %, P(KEEP) 1.2 %), so a
drop blocks only where chance does not explain it. And a test of the gain: the screen for harm alone kept a change that does
nothing about as often as a coin lands heads, so a KEEP needs evidence of a gain too. A drop that does not block is listed, with
the trials of every task that flipped, for a person to read before accepting. A trial passes when its reward is 1. The Wilson
intervals, pass@k, pass^k and the medians are reported beside the verdict and never change it.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import controls, ledger, provenance
from .card import load_card
from .frozen import require_frozen
from .hashing import file_sha256, tree_sha256
from .refusals import Refusal
from .rules import DEFAULT_ALPHA, DEFAULT_GAIN_ALPHA
from .stats import arm_stats, fisher_less, passed, significant_drop, significant_gain
from .suite import unjudged_tasks
from .summary import Summary, Trial, load_summary
from .workspace import Run, atomic_write, checked_reason, checked_role, now_iso, required_role

SCHEMA = "sai-loop/compare/2"
KEEP, DROP, INCOMPLETE, NO_DECISION = "KEEP", "DROP", "INCOMPLETE", "NO DECISION"


@dataclass
class Comparison:
    decision: str
    headline: str
    reasons: list[str]
    baseline: dict
    candidate: dict
    flipped: dict[str, list[dict]] = field(default_factory=lambda: {"gained": [], "lost": []})   # tasks whose passes differ
    check_changes: list[dict] = field(default_factory=list)                                         # checks whose passes differ
    improvement_p: float | None = None                       # the chance of a gain this large if the agents were the same
    gain_shown: bool | None = None                           # whether it is below gain_alpha; None where it was not tested
    alpha: float = DEFAULT_ALPHA
    gain_alpha: float = DEFAULT_GAIN_ALPHA
    min_judged: int = 1
    judged_tasks: int = 0
    incomplete: dict[str, dict] = field(default_factory=dict)
    attempts_differ: dict[str, tuple[int, int]] = field(default_factory=dict)     # task: (baseline trials, candidate's)
    advisory: list[str] = field(default_factory=list)
    unjudged: dict = field(default_factory=lambda: {"tasks": [], "trials": {"baseline": 0, "candidate": 0}})

    @property
    def blocking(self) -> list[dict]:
        """The significant drops, in tasks and in checks: what stops a KEEP."""
        return [item for item in (*self.flipped["lost"], *self.check_changes) if item.get("significant")]


_GAIN = "the chance of a gain in total passes this large if the two agents were the same"


def _incomplete(summary: Summary) -> dict:
    return {"void": [(t.task, t.attempt, t.void_reason) for t in summary.trials if t.void], "missing": summary.missing}


def _interval_note(base: dict, cand: dict) -> list[str]:
    low_b, high_b = base["wilson95"] or (None, None)
    low_c, high_c = cand["wilson95"] or (None, None)
    if low_b is None or low_c is None or max(low_b, low_c) > min(high_b, high_c):
        return []
    return [f"the 95 % Wilson intervals of the pass rates overlap (baseline {low_b:.2f} to {high_b:.2f}, candidate "
            f"{low_c:.2f} to {high_c:.2f}): the verdict stands, but at this many trials the two pass rates are not separated, so "
            "it is weak evidence. The attempts of one task are alike, so more tasks separate them better than more attempts"]


def _rows(trials: list[Trial]) -> list[dict]:
    return [{"attempt": t.attempt, "reward": t.reward, "trial": t.trial} for t in sorted(trials, key=lambda t: t.attempt)]


def _flipped(judged_b: list[Trial], judged_c: list[Trial], alpha: float) -> dict[str, list[dict]]:
    """The tasks whose passes differ, each with its p-value and the trials of both sides, for a person to read."""
    by_b, by_c = defaultdict(list), defaultdict(list)
    for trial in judged_b:
        by_b[trial.task].append(trial)
    for trial in judged_c:
        by_c[trial.task].append(trial)
    found: dict[str, list[dict]] = {"gained": [], "lost": []}
    for task in sorted(by_b):
        trials_b, trials_c = by_b[task], by_c.get(task, [])
        b, c, n_b, n_c = sum(map(passed, trials_b)), sum(map(passed, trials_c)), len(trials_b), len(trials_c)
        if c == b or not n_c:
            continue
        item = {"task": task, "baseline": b, "candidate": c, "attempts": n_b}
        if c < b:
            p, significant = significant_drop(c, n_c, b, n_b, alpha)
            item |= {"p_drop": p, "significant": significant}
            found["lost"].append(item | {"trials": {"baseline": _rows(trials_b), "candidate": _rows(trials_c)}})
        else:
            item |= {"p_gain": fisher_less(b, n_b, c, n_c)}
            found["gained"].append(item | {"trials": {"baseline": _rows(trials_b), "candidate": _rows(trials_c)}})
    return found


def _check_changes(base: dict, cand: dict, alpha: float) -> list[dict]:
    """The checks whose passes differ (a check the candidate never reports has none), each with its p-value."""
    n_b, n_c = base["trials"], cand["trials"]
    found = []
    for name in sorted(base["per_check"].keys() | cand["per_check"].keys()):
        b, c = base["per_check"].get(name, 0), cand["per_check"].get(name, 0)
        if c == b or not n_b or not n_c:
            continue
        item = {"check": name, "baseline": b, "candidate": c, "trials": n_b}
        if c < b:
            p, significant = significant_drop(c, n_c, b, n_b, alpha)
            item |= {"direction": "lost", "p_drop": p, "significant": significant}
        else:
            item |= {"direction": "gained", "p_gain": fisher_less(b, n_b, c, n_c)}
        found.append(item)
    return found


def compare_summaries(baseline: Summary, candidate: Summary, *, unjudged: frozenset[str] = frozenset(),
                      alpha: float = DEFAULT_ALPHA, gain_alpha: float = DEFAULT_GAIN_ALPHA, min_judged: int = 1,
                      controls_block: tuple[str, list[str]] | None = None) -> Comparison:
    """The keep rule on two summaries (as parsed); the sides' suite, split and agent are the caller's to check.

    A KEEP needs the candidate to be better (more passes, or as many and more checks), no significant drop in a task or a
    check (at `alpha`), and a gain shown: the chance of a gain in total passes this large, if the two agents were the same, below
    `gain_alpha` (a tie in passes shows none; `gain_alpha` 1 turns the test off, and the rule is the screen for harm alone).

    The tasks in `unjudged` (their suite cases are `behavior_unchecked`: no deterministic check covers them, and a confident
    wrong reply passes) are left out of the passes, the checks, both tests of the drops and the statistics, so they can neither
    make a KEEP nor stop one; they are reported, and a void trial or unequal attempts of one still stop a verdict. Fewer than
    `min_judged` judged tasks is NO DECISION, and so is any comparison `controls_block` (a headline and the reasons) blocks: the
    controls are owed or the suite is gameable, which no verdict on these trials can be trusted to the contrary of."""
    judged_b = [t for t in baseline.trials if t.task not in unjudged]
    judged_c = [t for t in candidate.trials if t.task not in unjudged]
    base, cand = arm_stats(judged_b), arm_stats(judged_c)
    present = sorted(unjudged & {t.task for t in (*baseline.trials, *candidate.trials)})
    cases = {"tasks": present, "trials": {"baseline": sum(t.task in unjudged for t in baseline.trials),
                                          "candidate": sum(t.task in unjudged for t in candidate.trials)}}
    incomplete = {"baseline": _incomplete(baseline), "candidate": _incomplete(candidate)}
    shared = dict(alpha=alpha, gain_alpha=gain_alpha, min_judged=min_judged, unjudged=cases)
    if any(side["void"] or side["missing"] for side in incomplete.values()):
        voids = sum(len(side["void"]) for side in incomplete.values())
        gone = sum(side["missing"] for side in incomplete.values())
        return Comparison(INCOMPLETE, f"{voids} void, {gone} missing",
                          ["re-run the void and missing trials first, then compare again"], base, cand,
                          incomplete=incomplete, **shared)
    counts_b, counts_c = Counter(t.task for t in baseline.trials), Counter(t.task for t in candidate.trials)
    differ = {task: (counts_b[task], counts_c[task]) for task in sorted(counts_b.keys() | counts_c.keys())
              if counts_b[task] != counts_c[task]}
    if differ:
        return Comparison(NO_DECISION, f"attempts differ on {len(differ)} tasks",
                          ["the attempts per task differ between the sides, so the counts can't be compared"], base, cand,
                          attempts_differ=differ, **shared)
    judged_tasks = len({t.task for t in judged_b} | {t.task for t in judged_c})
    if present and not judged_tasks:
        return Comparison(NO_DECISION, "every task is unjudged",
                          ["every task here is unjudged: no deterministic check decides any of them, so read their replies"],
                          base, cand, **shared)
    if judged_tasks < min_judged:
        what = f"only {judged_tasks} judged task{'s' if judged_tasks != 1 else ''} decide{'' if judged_tasks != 1 else 's'}, and " \
               f"this run needs at least {min_judged} (min_judged_tasks in rules.yaml)"
        return Comparison(NO_DECISION, f"{judged_tasks} judged tasks, {min_judged} needed", [what], base, cand,
                          judged_tasks=judged_tasks, **shared)
    if controls_block is not None:
        headline, reasons = controls_block
        return Comparison(NO_DECISION, headline, list(reasons), base, cand, judged_tasks=judged_tasks, **shared)
    passes_b, passes_c = base["passes"], cand["passes"]
    checks_b, checks_c = base["checks"], cand["checks"]
    better = passes_c > passes_b or (passes_c == passes_b and checks_c > checks_b)
    if passes_c != passes_b:
        reasons = [f"passes {passes_c} vs {passes_b}"]
    else:
        tie = f"passes {passes_c} vs {passes_b} (a tie); checks {checks_c} vs {checks_b}"
        reasons = [tie if checks_c > checks_b else f"{tie}: not better"]
    flipped = _flipped(judged_b, judged_c, alpha)
    check_changes = _check_changes(base, cand, alpha)
    result = Comparison(DROP, f"passes {passes_c} vs {passes_b}", reasons, base, cand, flipped=flipped,
                        check_changes=check_changes, judged_tasks=judged_tasks, **shared)
    gain_tested = gain_alpha < 1
    if base["trials"] and cand["trials"] and passes_c > passes_b:
        result.improvement_p, shown = significant_gain(passes_c, cand["trials"], passes_b, base["trials"], gain_alpha)
        result.gain_shown = shown if gain_tested else None
    for item in flipped["lost"]:
        if item["significant"]:
            reasons.append(f"task {item['task']} passes significantly fewer times ({item['candidate']} of {item['attempts']} vs "
                           f"{item['baseline']} of {item['attempts']}, one-sided p = {item['p_drop']:.3g}, below alpha {alpha:g})")
    for item in check_changes:
        if item.get("significant"):
            reasons.append(f"check {item['check']} passes significantly fewer times ({item['candidate']} of {item['trials']} vs "
                           f"{item['baseline']} of {item['trials']}, one-sided p = {item['p_drop']:.3g}, below alpha {alpha:g})")
    if better and gain_tested:
        if passes_c == passes_b:
            result.gain_shown = False
            reasons.append(f"no gain shown: the passes tie, so there is no gain in total passes to test (gain_alpha {gain_alpha:g})")
        elif result.gain_shown:
            reasons.append(f"gain shown: {_GAIN} is p = {result.improvement_p:.3g}, below gain_alpha {gain_alpha:g}")
        else:
            reasons.append(f"no gain shown: {_GAIN} is p = {result.improvement_p:.3g}, not below gain_alpha {gain_alpha:g}")
    if better and not result.blocking and (not gain_tested or result.gain_shown):
        result.decision = KEEP
        reasons.append(f"no task and no check passes significantly fewer times (alpha {alpha:g})")
    if not better and passes_c < passes_b:
        reasons.append("not better: it passes fewer trials than the agent under study")
    for what, items in (("task", [i["task"] for i in flipped["lost"] if not i["significant"]]),
                        ("check", [i["check"] for i in check_changes if i["direction"] == "lost" and not i["significant"]])):
        if items:
            reasons.append(f"{len(items)} {what}{'s' if len(items) != 1 else ''} pass{'' if len(items) != 1 else 'es'} fewer times, not "
                           f"significantly ({', '.join(items)}): read {'them' if len(items) != 1 else 'it'} before you accept")
    result.advisory = _interval_note(base, cand)
    return result


# the report

def _table(base: dict, cand: dict, base_label: str, cand_label: str) -> list[str]:
    def pair(key, text=str):
        return text(base[key]), text(cand[key])

    def interval(stats):
        return "-" if stats["wilson95"] is None else f"{stats['wilson95'][0]:.2f} to {stats['wilson95'][1]:.2f}"

    def rate(stats):
        return "-" if stats["pass_rate"] is None else f"{stats['pass_rate']:.2f}"

    def of(stats, key):
        return f"{stats[key]['tasks']} of {stats[key]['of']}"

    def med(stats, key):
        return "-" if stats["medians"][key] is None else f"{stats['medians'][key]:g}"

    def tokens(stats):
        return " / ".join(med(stats, key) for key in ("input", "cached", "output"))

    rows = [("trials", *pair("trials")), ("void trials", *pair("void")), ("passes", *pair("passes")),
            ("pass rate", rate(base), rate(cand)), ("Wilson 95 % interval", interval(base), interval(cand)),
            ("checks passed", *pair("checks")), ("pass@k (tasks with a pass)", of(base, "pass_at_k"), of(cand, "pass_at_k")),
            ("pass^k (every attempt passed)", of(base, "pass_pow_k"), of(cand, "pass_pow_k")),
            ("median tokens (input / cached / output)", tokens(base), tokens(cand)),
            ("median tool calls", med(base, "tool_calls"), med(cand, "tool_calls")),
            ("median turns", med(base, "turns"), med(cand, "turns")),
            ("median duration (s)", med(base, "duration_s"), med(cand, "duration_s"))]
    lines = [f"| | {base_label} | {cand_label} |", "|---|---|---|"]
    return lines + [f"| {name} | {left} | {right} |" for name, left, right in rows]


def markdown(number: int, name: str, comparison: Comparison, base: Summary, cand: Summary, lever: str,
             state: dict | None = None) -> str:
    sections = [[f"# Round {number}, candidate {name}: {comparison.decision}"],
                ["For the orchestrator and the person who owns the run: this report names tasks of the test split, so "
                 "never show it to the experimenter."],
                [f"Lever: {lever}. Baseline arm {base.arm} (job {base.job}), candidate arm {cand.arm} (job {cand.job}), "
                 f"split {cand.split}."],
                _table(comparison.baseline, comparison.candidate, "baseline", "candidate")]
    tasks = comparison.unjudged["tasks"]
    if tasks:
        sections.append([f"These counts are of the judged tasks only: {len(tasks)} unjudged "
                         f"task{'s are' if len(tasks) != 1 else ' is'} left out of them (below)."])
    sections.append([f"## Decision: {comparison.decision}", "", *[f"- {reason}" for reason in comparison.reasons]])
    if state is not None:
        held = {"owed": "not recorded", "clean": "recorded, the suite is not gameable",
                "gameable": "recorded, the suite is GAMEABLE"}[state["state"]]
        sections.append(["## Controls", "", f"The controls are {held}."]
                        + ([f"Compared without the controls: {state['waived']}"] if state["waived"] else []))
    if comparison.decision in (KEEP, DROP):
        sections += _read_first(comparison)
    detail = _incomplete_lines(comparison, "- ") + _differ_lines(comparison, "- ")
    if detail:
        sections.append(["## What to re-run" if comparison.decision == INCOMPLETE else "## Attempts that differ", "",
                         *detail])
    if tasks:
        def passes(summary: Summary, task: str) -> str:
            own = [t for t in summary.trials if t.task == task and not t.void]
            return f"{sum(passed(t) for t in own)} of {len(own)}"
        sections.append(["## Unjudged", "",
                         "These tasks' expected behaviour (abstain, clarify, refuse, refer) has no deterministic check, so a "
                         "confident wrong reply passes them. They are left out of every count above and no verdict rests on "
                         "them: read their replies.", "", "| task | baseline passes | candidate passes |", "|---|---|---|",
                         *[f"| {task} | {passes(base, task)} | {passes(cand, task)} |" for task in tasks]])
    if comparison.advisory:
        sections.append(["## Advisory", "", *[f"- {note}" for note in comparison.advisory]])
    return "\n\n".join("\n".join(section) for section in sections) + "\n"


def _rows_text(rows: list[dict]) -> str:
    return ", ".join(f"attempt {row['attempt']} {'pass' if row['reward'] == 1 else 'fail'}"
                     + (f" ({row['trial']})" if row.get("trial") else "") for row in rows)


def _read_first(comparison: Comparison) -> list[list[str]]:
    """What a person reads before accepting: every task whose passes differ, with its p-value and its trials, and every check."""
    lost, gained = comparison.flipped["lost"], comparison.flipped["gained"]
    sections: list[list[str]] = []
    if lost or gained:
        sections.append([f"## Read before you accept: {len(lost)} task{'s' if len(lost) != 1 else ''} passed fewer times, "
                         f"{len(gained)} passed more times",
                         "", f"A drop blocks a KEEP only where its one-sided Fisher exact p is below alpha = {comparison.alpha:g}: "
                         "at a few attempts a task can lose every pass by chance, so a drop that does not block is still the "
                         "first thing to read. Read the replies of these trials."])
        for title, items, key in (("Tasks that passed fewer times", lost, "p_drop"), ("Tasks that passed more times", gained, "p_gain")):
            if items:
                sections.append([f"### {title}", "", "| task | baseline | candidate | p | blocks | baseline trials | candidate trials |",
                                 "|---|---|---|---|---|---|---|",
                                 *[f"| {item['task']} | {item['baseline']} of {item['attempts']} | {item['candidate']} of "
                                   f"{item['attempts']} | {item[key]:.3g} | {'yes' if item.get('significant') else 'no'} | "
                                   f"{_rows_text(item['trials']['baseline'])} | {_rows_text(item['trials']['candidate'])} |"
                                   for item in items]])
    changes = comparison.check_changes
    if changes:
        sections.append(["## Checks whose passes differ", "", "| check | baseline | candidate | p of a drop | blocks |",
                         "|---|---|---|---|---|",
                         *[f"| {item['check']} | {item['baseline']} of {item['trials']} | {item['candidate']} of {item['trials']} | "
                           f"{item['p_drop']:.3g} | {'yes' if item.get('significant') else 'no'} |" if item["direction"] == "lost"
                           else f"| {item['check']} | {item['baseline']} of {item['trials']} | {item['candidate']} of "
                                f"{item['trials']} | (more) | no |" for item in changes]])
    if not (lost or gained or changes):
        sections.append(["## Read before you accept", "", "No task and no check changed its passes."])
    if comparison.improvement_p is not None:
        if comparison.gain_alpha < 1:
            sections.append([f"The chance of a gain in total passes this large if the two agents were the same (one-sided Fisher exact "
                             f"test over all trials): p = {comparison.improvement_p:.3g}. KEEP needs it below gain_alpha = "
                             f"{comparison.gain_alpha:g}."])
        else:
            sections.append([f"The chance of a gain in total passes this large if the two agents were the same (one-sided Fisher exact "
                             f"test over all trials; advisory, since gain_alpha is 1 and the gain test is off): p = "
                             f"{comparison.improvement_p:.3g}."])
    return sections


def _incomplete_lines(comparison: Comparison, bullet: str = "") -> list[str]:
    lines = []
    for side, found in comparison.incomplete.items():
        voids = "; ".join(f"{task} attempt {attempt}: {reason}" for task, attempt, reason in found["void"])
        lines.append(f"{bullet}{side}: {len(found['void'])} void" + (f" ({voids})" if voids else "")
                     + f", {found['missing']} missing")
    return lines


def _differ_lines(comparison: Comparison, bullet: str = "") -> list[str]:
    return [f"{bullet}{task}: {b} in the baseline, {c} in the candidate" for task, (b, c) in
            comparison.attempts_differ.items()]


def console(comparison: Comparison) -> list[str]:
    """What the command prints, after the first line."""
    if comparison.decision == INCOMPLETE:
        return ["no verdict yet: re-run what is void or missing, then compare again:", *_incomplete_lines(comparison)]
    if comparison.decision == NO_DECISION:
        if comparison.attempts_differ:
            return ["no verdict: the attempts per task differ between the sides, so the counts can't be compared:",
                    *_differ_lines(comparison)]
        return [f"no verdict: {reason}" for reason in comparison.reasons]
    base, cand = comparison.baseline, comparison.candidate
    lines = list(comparison.reasons)
    lost, gained = comparison.flipped["lost"], comparison.flipped["gained"]
    if lost or gained:
        shown = "; ".join(f"{item['task']} {item['candidate']} of {item['attempts']} vs {item['baseline']} of {item['attempts']} "
                          f"(p = {item['p_drop']:.2g})" for item in lost[:5])
        lines.append(f"tasks that passed fewer times: {len(lost)}" + (f" ({shown}{', …' if len(lost) > 5 else ''})" if lost else "")
                     + f"; more times: {len(gained)}: read these trials before you accept (compare-NAME.md lists them)")
    if comparison.improvement_p is not None and comparison.gain_alpha >= 1:
        lines.append("chance of a gain this large if the agents were the same (advisory, since the gain test is off): "
                     f"p = {comparison.improvement_p:.2g}")
    if base["wilson95"] and cand["wilson95"]:
        lines.append(f"pass rate (Wilson 95 %): baseline {base['pass_rate']:.2f} [{base['wilson95'][0]:.2f}, "
                     f"{base['wilson95'][1]:.2f}], candidate {cand['pass_rate']:.2f} [{cand['wilson95'][0]:.2f}, "
                     f"{cand['wilson95'][1]:.2f}]")
    return lines


# the command

def attempt_notes(run: Run, base: Summary, cand: Summary) -> list[str]:
    """An advisory where the attempts per task are not those rules.yaml registered. The rule is applied as it stands."""
    expected = run.rules.attempts.get(cand.split)
    held = {label: sorted(set(Counter(t.task for t in summary.trials).values()))
            for label, summary in (("baseline", base), ("candidate", cand))}
    if expected is None or all(counts == [expected] for counts in held.values()):
        return []
    shown = " and ".join(f"the {label} has {' or '.join(map(str, counts)) or 'none'}" for label, counts in held.items())
    return [f"rules.yaml fixes {expected} attempts per task on the {cand.split} split, and {shown}: the rule is applied as "
            "it stands, but the run was not measured as registered"]


def read_compare(run: Run, number: int, name: str) -> dict | None:
    """round-N/compare-<name>.json, or None before the candidate was compared."""
    path = run.round_dir(number) / f"compare-{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def compare_edited(run: Run, number: int, name: str) -> bool:
    """Whether round-N/compare-<name>.json is not the file `compare` wrote: its hash isn't the ledger's newest for it."""
    path = run.round_dir(number) / f"compare-{name}.json"
    if not path.is_file():
        return False
    try:
        entry = ledger.latest(run, "compare", round=number, candidate=name)
    except ValueError:
        return True
    return entry is None or entry.get("file_sha256") != file_sha256(path)


def _keep_earlier(run: Run, number: int, name: str) -> None:
    """Put the compare record a new one replaces beside it, numbered: a compare is never lost."""
    folder = run.round_dir(number)
    k = 1
    while (folder / f"compare-{name}-{k}.json").exists():
        k += 1
    for suffix in ("json", "md"):
        if (folder / f"compare-{name}.{suffix}").is_file():
            (folder / f"compare-{name}.{suffix}").rename(folder / f"compare-{name}-{k}.{suffix}")


def run_compare(run: Run, number: int, name: str, baseline_path: Path, against_path: Path, *, again: str | None = None,
                by: str | None = None, without_controls: str | None = None) -> Comparison:
    """Compare a candidate's summary against the baseline's, record it in round-N/compare-<name>.json and .md and in the ledger.
    A second compare of the candidate needs `again`, a reason, and keeps the first beside it; it is the person's call, since a
    candidate measured again until it is kept is likelier kept by chance, so it needs `by`, the role of the person who asks. So is a
    compare `without_controls` (a reason): the controls must be recorded and the suite not gameable, or the person says why not."""
    run.require_round(number)
    run.require_open(number)
    card = load_card(run, number, name)
    base_dir, cand_dir = run.agent_dir(number), run.candidate_dir(number, name) / "agent"
    if not base_dir.is_dir():
        raise Refusal("no-round-agent", round=number, path=f"round-{number}/agent", previous=number - 1)
    if not cand_dir.is_dir():
        raise Refusal("no-candidate-agent", path=f"round-{number}/candidates/{name}/agent")
    reason = checked_reason(run, again, "--again")
    waiver = checked_reason(run, without_controls, "--without-controls")
    role = required_role(by, "with --again or --without-controls") if reason is not None or waiver is not None else checked_role(by)
    folder = run.round_dir(number)
    if (folder / f"compare-{name}.json").exists() and reason is None:
        raise Refusal("compare-exists", round=number, name=name)
    require_frozen(run)
    base, cand = load_summary(baseline_path), load_summary(against_path)
    unjudged = unjudged_tasks(run, run.rules.keep_split)
    keep = run.rules.keep_split
    for summary, path in ((base, baseline_path), (cand, against_path)):
        if summary.suite_sha256 != run.rules.suite_sha256:
            raise Refusal("suite-mismatch", name=Path(path).name)
        if summary.split == "holdout":
            raise Refusal("holdout-compare", name=Path(path).name)
        if summary.split != keep:
            raise Refusal("keep-split", name=Path(path).name, split=summary.split, keep=keep)
    entry_b = provenance.gate(run, baseline_path, base_dir, f"round-{number}/agent")
    entry_c = provenance.gate(run, against_path, cand_dir, f"round-{number}/candidates/{name}/agent")
    notes = provenance.cross_checks(entry_b, entry_c, card.lever)
    # the ledger's coverage, not the summary's own word for it, says whether every task was run as often as registered
    base = replace(base, missing=max(base.missing, len(entry_b["coverage"]["missing"])))
    cand = replace(cand, missing=max(cand.missing, len(entry_c["coverage"]["missing"])))
    verdict = controls.gate(run, base, entry_b, unjudged)
    if waiver is not None and verdict.state == controls.CLEAN:
        raise Refusal("bad-input", name="--without-controls",
                      problem="the controls are recorded and the suite isn't gameable: leave it out")
    comparison = compare_summaries(base, cand, unjudged=unjudged, alpha=run.rules.alpha, gain_alpha=run.rules.gain_alpha,
                                   min_judged=run.rules.min_judged_tasks, controls_block=None if waiver else verdict.block)
    if comparison.decision in (KEEP, DROP):
        comparison.advisory += attempt_notes(run, base, cand)
    comparison.advisory += notes
    if waiver is not None:
        comparison.advisory.append(f"compared without the controls ({verdict.why()}): {waiver}")
    if reason is not None:
        _keep_earlier(run, number, name)
    record = {
        "schema": SCHEMA, "round": number, "candidate": name, "lever": card.lever, "split": cand.split,
        "decision": comparison.decision, "reasons": comparison.reasons, "alpha": comparison.alpha,
        "gain_alpha": comparison.gain_alpha, "min_judged_tasks": comparison.min_judged, "judged_tasks": comparison.judged_tasks,
        "flipped": comparison.flipped, "check_changes": comparison.check_changes, "improvement_p": comparison.improvement_p,
        "gain_shown": comparison.gain_shown,
        "incomplete": comparison.incomplete, "attempts_differ": comparison.attempts_differ,
        "arms": {"baseline": {"job": base.job, "arm": base.arm, "stats": comparison.baseline},
                 "candidate": {"job": cand.job, "arm": cand.arm, "stats": comparison.candidate}},
        "summaries": {"baseline": entry_b["summary_sha256"], "candidate": entry_c["summary_sha256"]}, "again": reason, "by": role,
        "unjudged": comparison.unjudged, "controls": verdict.record(waiver), "advisory": comparison.advisory,
        "baseline_tree_sha256": tree_sha256(base_dir), "candidate_tree_sha256": tree_sha256(cand_dir), "at": now_iso()}
    text = json.dumps(record, indent=1, ensure_ascii=False) + "\n"
    atomic_write(folder / f"compare-{name}.json", text)
    atomic_write(folder / f"compare-{name}.md", markdown(number, name, comparison, base, cand, card.lever, record["controls"]))
    ledger.append(run, "compare", round=number, candidate=name, decision=comparison.decision, file=f"compare-{name}.json",
                  file_sha256=file_sha256(folder / f"compare-{name}.json"), baseline_summary_sha256=entry_b["summary_sha256"],
                  candidate_summary_sha256=entry_c["summary_sha256"], candidate_tree_sha256=record["candidate_tree_sha256"],
                  again=reason, by=role, controls_waived=waiver)
    said = f"; again: {reason}; by {role}" if reason else f"; by {role}" if role else ""
    said += f"; without the controls: {waiver}" if waiver else ""
    run.log(number, f"compare {name}: {comparison.decision}{said}")                                       # no count: LOG.md is read
    return comparison
