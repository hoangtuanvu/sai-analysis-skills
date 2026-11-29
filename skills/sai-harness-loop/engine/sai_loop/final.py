"""final: the final agent against the baseline on the holdout, once.

The holdout is read once, after the loop ends (`holdout` records the read). This is its report: the same statistics as compare for
each of the two agents and the differences between them, the passes of each judged task, and nothing that decides: no KEEP or
DROP, since the keep rule is for choosing between candidates during the loop and the holdout never chooses. It is written once:
a second report needs a reason, and the earlier one is kept as final-N.json and final-N.md.

It is refused, and spends nothing, where the measurement is incomplete (a void or missing trial, unequal attempts, or every task
unjudged): re-run what is missing and run it again. Unjudged tasks (their suite case is behavior_unchecked) are left out and said,
as in compare. The summaries must be of the holdout, of the run's suite and, where they name the agent they measured, of the agents
the holdout read recorded.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from . import provenance
from .compare import INCOMPLETE, NO_DECISION, attempt_notes, compare_summaries
from .frozen import require_frozen
from .refusals import Refusal
from .rounds import holdout_reads
from .suite import unjudged_tasks
from .summary import Summary, load_summary
from .workspace import Run, atomic_write, checked_reason, now_iso

SCHEMA = "sai-loop/final/1"
FINAL_JSON, FINAL_MD = "final.json", "final.md"


def _gap(old: float | None, new: float | None) -> float | None:
    return None if old is None or new is None else round(new - old, 4)


def _differences(base: dict, fin: dict) -> dict:
    return {"passes": fin["passes"] - base["passes"], "pass_rate": _gap(base["pass_rate"], fin["pass_rate"]),
            "checks": fin["checks"] - base["checks"],
            "pass_at_k": fin["pass_at_k"]["tasks"] - base["pass_at_k"]["tasks"],
            "pass_pow_k": fin["pass_pow_k"]["tasks"] - base["pass_pow_k"]["tasks"],
            "medians": {key: _gap(base["medians"][key], fin["medians"][key]) for key in base["medians"]}}


def _overlap_note(base: dict, fin: dict) -> list[str]:
    low_b, high_b = base["wilson95"] or (None, None)
    low_f, high_f = fin["wilson95"] or (None, None)
    if low_b is None or low_f is None or max(low_b, low_f) > min(high_b, high_f):
        return []
    return [f"the 95 % Wilson intervals of the pass rates overlap (baseline {low_b:.2f} to {high_b:.2f}, final agent "
            f"{low_f:.2f} to {high_f:.2f}): with this many trials the difference may be chance, and more attempts would say"]


def _signed(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:+g}" if value else "0"


def markdown(record: dict, base: Summary, fin: Summary) -> str:
    stats_b, stats_f, diff = record["arms"]["baseline"]["stats"], record["arms"]["final"]["stats"], record["differences"]

    def number(stats: dict, key: str) -> str:
        return "-" if stats[key] is None else f"{stats[key]:g}"

    def interval(stats: dict) -> str:
        return "-" if stats["wilson95"] is None else f"{stats['wilson95'][0]:.2f} to {stats['wilson95'][1]:.2f}"

    def med(stats: dict, key: str) -> str:
        return "-" if stats["medians"][key] is None else f"{stats['medians'][key]:g}"

    rows = [("trials", stats_b["trials"], stats_f["trials"], ""), ("void trials", stats_b["void"], stats_f["void"], ""),
            ("passes", stats_b["passes"], stats_f["passes"], _signed(diff["passes"])),
            ("pass rate", number(stats_b, "pass_rate"), number(stats_f, "pass_rate"), _signed(diff["pass_rate"])),
            ("Wilson 95 % interval", interval(stats_b), interval(stats_f), ""),
            ("checks passed", stats_b["checks"], stats_f["checks"], _signed(diff["checks"])),
            ("pass@k (tasks with a pass)", stats_b["pass_at_k"]["tasks"], stats_f["pass_at_k"]["tasks"],
             _signed(diff["pass_at_k"])),
            ("pass^k (every attempt passed)", stats_b["pass_pow_k"]["tasks"], stats_f["pass_pow_k"]["tasks"],
             _signed(diff["pass_pow_k"])),
            ("median tokens (input / cached / output)", " / ".join(med(stats_b, k) for k in ("input", "cached", "output")),
             " / ".join(med(stats_f, k) for k in ("input", "cached", "output")), ""),
            ("median tool calls", med(stats_b, "tool_calls"), med(stats_f, "tool_calls"),
             _signed(diff["medians"]["tool_calls"])),
            ("median turns", med(stats_b, "turns"), med(stats_f, "turns"), _signed(diff["medians"]["turns"])),
            ("median duration (s)", med(stats_b, "duration_s"), med(stats_f, "duration_s"),
             _signed(diff["medians"]["duration_s"]))]
    changes = record["task_changes"]
    sections = [
        ["# The final agent against the baseline, on the holdout"],
        ["For the report, and for the person who owns the run: this names tasks of the holdout split, so never show it to the "
         "experimenter. It describes and decides nothing: no verdict. The keep rule chooses between candidates during the loop; "
         "the holdout never chooses."],
        [f"Final agent: round-{record['final_round']}/agent (arm {fin.arm}, job {fin.job}). Baseline: round-0/agent "
         f"(arm {base.arm}, job {base.job}). Report {record['n']}" + (f", written again because: {record['reason']}"
                                                                      if record["reason"] else "") + "."],
        ["| | baseline | final agent | difference |", "|---|---|---|---|",
         *[f"| {name} | {left} | {right} | {gap} |" for name, left, right, gap in rows]]]
    if record["unjudged"]["tasks"]:
        sections.append([f"These counts are of the judged tasks only: {len(record['unjudged']['tasks'])} unjudged "
                         f"task{'s are' if len(record['unjudged']['tasks']) != 1 else ' is'} left out of them (below)."])
    sections.append([f"## Tasks: {changes['better']} better, {changes['worse']} worse, {changes['same']} the same", "",
                     "| task | baseline passes | final agent passes |", "|---|---|---|",
                     *[f"| {task} | {row['baseline']} of {row['of']} | {row['final']} of {row['of']} |"
                       for task, row in record["tasks"].items()]])
    if record["unjudged"]["tasks"]:
        def passes(summary: Summary, task: str) -> str:
            own = [t for t in summary.trials if t.task == task and not t.void]
            return f"{sum(t.reward == 1 for t in own)} of {len(own)}"
        sections.append(["## Unjudged", "",
                         "These tasks' expected behaviour (abstain, clarify, refuse, refer) has no deterministic check, so a "
                         "confident wrong reply passes them. They are left out of every count above: read their replies.", "",
                         "| task | baseline passes | final agent passes |", "|---|---|---|",
                         *[f"| {task} | {passes(base, task)} | {passes(fin, task)} |" for task in record["unjudged"]["tasks"]]])
    if record["advisory"]:
        sections.append(["## Advisory", "", *[f"- {note}" for note in record["advisory"]]])
    return "\n\n".join("\n".join(section) for section in sections) + "\n"


def _waived_keeps(run: Run, final_round: int) -> list[dict]:
    """The rounds before the final agent's whose kept candidate rests on a compare made without the controls: round, candidate, the
    reason and the role of the person who gave it. The final agent carries each of those changes."""
    found = []
    for number in range(final_round):
        decision = run.decision(number) or {}
        if decision.get("controls_waived"):
            found.append({"round": number, "candidate": decision["candidate"], **decision["controls_waived"]})
    return found


def run_final(run: Run, baseline_path: Path, final_path: Path, *, again: str | None) -> dict:
    """Write the holdout report of the final agent against the baseline; the record, as final.json holds it."""
    rules = run.rules
    if "holdout" not in rules.tasks:
        raise Refusal("holdout-none")
    reads = holdout_reads(run)
    if not reads:
        raise Refusal("final-before-holdout")
    reason = checked_reason(run, again, "reason")
    previous = run.final_report()
    if previous is not None and reason is None:
        raise Refusal("final-done", at=previous["at"])
    require_frozen(run)
    base, fin = load_summary(baseline_path), load_summary(final_path)
    for summary, path in ((base, baseline_path), (fin, final_path)):
        if summary.suite_sha256 != rules.suite_sha256:
            raise Refusal("suite-mismatch", name=Path(path).name)
        if summary.split != "holdout":
            raise Refusal("final-split", name=Path(path).name, split=summary.split)
    read = reads[-1]
    entry_b = provenance.gate(run, baseline_path, run.agent_dir(0), "the baseline agent (round-0/agent)")
    entry_f = provenance.gate(run, final_path, run.agent_dir(read["final_round"]),
                              f"the final agent (round-{read['final_round']}/agent)")
    notes = provenance.cross_checks(entry_b, entry_f, "model")             # the final agent may be a change of the model
    base = replace(base, missing=max(base.missing, len(entry_b["coverage"]["missing"])))
    fin = replace(fin, missing=max(fin.missing, len(entry_f["coverage"]["missing"])))
    unjudged = unjudged_tasks(run, "holdout")
    comparison = compare_summaries(base, fin, unjudged=unjudged)
    if comparison.decision in (INCOMPLETE, NO_DECISION):
        what = (f"the summaries are incomplete ({comparison.headline})" if comparison.decision == INCOMPLETE
                else comparison.reasons[0])
        raise Refusal("final-incomplete", what=what)
    sides = comparison.unjudged["trials"]
    judged_tasks = Counter(t.task for t in base.trials if not t.void and t.task not in unjudged)
    tasks = {task: {"baseline": comparison.baseline["per_task"].get(task, 0),
                    "final": comparison.candidate["per_task"].get(task, 0), "of": judged_tasks[task]}
             for task in sorted(judged_tasks)}
    waived = _waived_keeps(run, read["final_round"])
    advisory = (attempt_notes(run, base, fin) + _overlap_note(comparison.baseline, comparison.candidate) + notes
                + [f"the final agent carries the change of round {item['round']} ({item['candidate']}), kept on a compare made "
                   f"without the controls by {item['by']}: {item['reason']}" for item in waived])
    record = {
        "schema": SCHEMA, "n": previous["n"] + 1 if previous else 1, "at": now_iso(), "reason": reason, "split": "holdout",
        "holdout_read": read["n"], "final_round": read["final_round"], "baseline_tree_sha256": read["baseline_tree_sha256"],
        "final_agent_tree_sha256": read["final_agent_tree_sha256"],
        "arms": {"baseline": {"job": base.job, "arm": base.arm, "stats": comparison.baseline},
                 "final": {"job": fin.job, "arm": fin.arm, "stats": comparison.candidate}},
        "differences": _differences(comparison.baseline, comparison.candidate), "tasks": tasks,
        "task_changes": {"better": sum(row["final"] > row["baseline"] for row in tasks.values()),
                         "worse": sum(row["final"] < row["baseline"] for row in tasks.values()),
                         "same": sum(row["final"] == row["baseline"] for row in tasks.values())},
        "unjudged": {"tasks": comparison.unjudged["tasks"], "trials": {"baseline": sides["baseline"], "final": sides["candidate"]}},
        "controls_waived": waived, "advisory": advisory}
    if previous is not None:                               # the earlier report is kept, numbered
        (run.root / FINAL_JSON).rename(run.root / f"final-{previous['n']}.json")
        if (run.root / FINAL_MD).exists():
            (run.root / FINAL_MD).rename(run.root / f"final-{previous['n']}.md")
    atomic_write(run.root / FINAL_JSON, json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    atomic_write(run.root / FINAL_MD, markdown(record, base, fin))
    run.log(read["final_round"], f"final report {record['n']} written (final.md): descriptive, no verdict")
    return record
