"""The loop's state and its two human steps, all read from the run's files.

status    where the run is, what it has spent, what was decided and what is owed next; STOP after the round budget, or after
          stop-after-no-keep rounds in a row in which no candidate was accepted
accept    close round N: carry a candidate's agent, or the round's own (--none), into round N+1. Only where compare said KEEP
          and the scan is clean and current, or the person who owns the run gives a reason, which is logged
holdout   record the holdout's single read

A round is closed by its decision.json, and never reopened: its files are the record of what was decided.
"""
from __future__ import annotations

import json
import shutil
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from .card import card_names, load_card
from . import controls, ledger, power
from .compare import compare_edited, read_compare
from .frozen import require_frozen
from .hashing import manifest_text, symlinks_in, tree_entries, tree_sha256
from .refusals import Refusal
from .scan import read_scan
from .suite import judged_count
from .workspace import Run, atomic_write, checked_reason, copy_agent, now_iso, required_role

DECISION_SCHEMA = "sai-loop/decision/1"
HOLDOUT_SCHEMA = "sai-loop/holdout/1"
HOLDOUT_FILE = "holdout.json"


@dataclass(frozen=True)
class CandidateState:
    name: str
    lever: str
    scan: str                       # none | clean | dirty | stale
    compare: str                    # none | KEEP | DROP | INCOMPLETE | NO DECISION | stale


@dataclass(frozen=True)
class RoundState:
    number: int
    candidates: tuple[CandidateState, ...]
    decision: dict | None


@dataclass(frozen=True)
class Status:
    root: Path
    budget: int
    closed: int
    current: int | None
    stop: str | None
    streak: int
    carded: int
    rounds: tuple[RoundState, ...]
    holdout: str
    final_round: int | None
    owed: tuple[str, ...]


def _hash(folder: Path) -> str | None:
    return tree_sha256(folder) if folder.is_dir() else None


def _scan_state(run: Run, number: int, name: str, current: str | None) -> str:
    scan = read_scan(run, number, name)
    if scan is None:
        return "none"
    if scan.get("candidate_tree_sha256") != current:
        return "stale"
    return "clean" if scan.get("clean") else "dirty"


def _compare_state(run: Run, number: int, name: str, current: str | None) -> str:
    record = read_compare(run, number, name)
    if record is None:
        return "none"
    if compare_edited(run, number, name):
        return "edited"
    return "stale" if record.get("candidate_tree_sha256") != current else record["decision"]


def _candidates(run: Run, number: int) -> tuple[CandidateState, ...]:
    states = []
    for name in card_names(run, number):
        current = _hash(run.candidate_dir(number, name) / "agent")
        states.append(CandidateState(name, load_card(run, number, name).lever, _scan_state(run, number, name, current),
                                     _compare_state(run, number, name, current)))
    return tuple(states)


def _final_round(run: Run) -> int | None:
    found = [number for number in range(run.rules.rounds + 1) if run.agent_dir(number).is_dir()]
    return max(found) if found else None


def holdout_reads(run: Run) -> list[dict]:
    path = run.root / HOLDOUT_FILE
    return json.loads(path.read_text(encoding="utf-8"))["reads"] if path.is_file() else []


def _owed_open_round(run: Run, number: int, candidates: tuple[CandidateState, ...]) -> list[str]:
    rules, where = run.rules, str(run.root)
    attempts = rules.attempts[rules.keep_split]
    hint = (f"e.g. `HARBOR_TELEMETRY=0 harbor run -p <the {rules.keep_split} tasks folder> -a <agent> -k {attempts}`, naming your "
            "agent with -a (Harbor's default is the oracle, which solves every task) and keeping its telemetry off, then "
            "`sai-loop summarize <job> --run "
            f"{where} --split {rules.keep_split} --arm <label> --out <summary>`")
    if not candidates:
        return [f"measure round-{number}/agent on {rules.keep_split} ({attempts} attempts per task): the baseline of this "
                f"round, which a candidate kept last round brings with it; {hint}",
                f"the experimenter reads LOG.md, ETHOS.md and the dev results, then proposes at most {rules.candidates} "
                "candidates: write each one's `sai-loop card` first"]
    owed = []
    for state in candidates:
        base = f"--round {number} --candidate {state.name}"
        if state.scan == "none":
            owed.append(f"scan {state.name}: `sai-loop scan-diff {where} {base}`")
        elif state.scan == "dirty":
            owed.append(f"fix what scan-diff found in {state.name}, then `sai-loop scan-diff {where} {base}` again")
        elif state.scan == "stale":
            owed.append(f"{state.name} changed since it was scanned: `sai-loop scan-diff {where} {base}` again")
        if state.compare == "none":
            owed.append(f"measure {state.name} on {rules.keep_split}, {attempts} attempts per task ({hint}), then "
                        f"`sai-loop compare {where} {base} --baseline <summary> --against <summary>`")
        elif state.compare == "stale":
            owed.append(f"{state.name} changed since it was measured: measure it again, then `sai-loop compare`")
        elif state.compare == "edited":
            owed.append(f"{state.name}'s compare record isn't what `sai-loop compare` wrote (its hash isn't the ledger's): "
                        "`sai-loop compare` it again with --again REASON --by ROLE")
        elif state.compare in ("INCOMPLETE", "NO DECISION"):
            owed.append(f"re-run {state.name}'s void or missing trials (or the attempts that differ), then `sai-loop "
                        "compare` again")
    if owed:
        return owed
    kept = [state.name for state in candidates if state.compare == "KEEP" and state.scan == "clean"]
    close = f"`sai-loop accept {where} --round {number} --none --by <role>`"
    for name in kept:
        owed.append(f"accept (the person who owns the run decides): `sai-loop accept {where} --round {number} "
                    f"--candidate {name} --by <role>`")
    room = len(candidates) < rules.candidates
    if room and not kept:
        owed.append(f"add another candidate: write its `sai-loop card` (a round holds at most {rules.candidates})")
    owed.append(f"{'or close' if kept or room else 'close'} the round without a keep: {close}")
    return owed


def compute_status(run: Run) -> Status:
    rules = run.rules
    closed = 0
    while closed < rules.rounds and run.decision(closed) is not None:
        closed += 1
    streak = 0
    while streak < closed and (run.decision(closed - 1 - streak) or {}).get("outcome") == "none":
        streak += 1
    stop = None
    if closed >= rules.rounds:
        stop = f"the round budget is used: {rules.rounds} of {rules.rounds} rounds"
    elif streak >= rules.stop_after_no_keep:
        stop = f"{rules.stop_after_no_keep} rounds in a row without a keep"
    current = None if closed >= rules.rounds else closed
    rounds = [RoundState(number, (), run.decision(number)) for number in range(closed)]
    candidates: tuple[CandidateState, ...] = ()
    if current is not None:
        candidates = _candidates(run, current)
        rounds.append(RoundState(current, candidates, None))
    reads = holdout_reads(run)
    holdout = ("none" if "holdout" not in rules.tasks else "not read" if not reads else
               "read once" if len(reads) == 1 else f"read {len(reads)} times")
    final = _final_round(run)
    carded = sum(len(card_names(run, number)) for number in range(rules.rounds))
    if stop is None:
        owed = [*controls.owed(run), *_owed_open_round(run, closed, candidates)]
    else:
        owed = []
        report = run.final_report() if "holdout" in rules.tasks else None
        if "holdout" in rules.tasks and not reads:
            owed.append(f"read the holdout once: `sai-loop holdout {run.root} --by <role>`, then measure round-{final}/agent (the final "
                        f"agent) and round-0/agent (the baseline) on it, {rules.attempts['holdout']} attempts per task each")
        elif "holdout" in rules.tasks and report is None:
            attempts = rules.attempts["holdout"]
            owed.append(f"measure round-{final}/agent (the final agent) and round-0/agent (the baseline) on the holdout, "
                        f"{attempts} attempts per task each (e.g. `HARBOR_TELEMETRY=0 harbor run -p <the holdout tasks folder> -a <agent> "
                        f"-k {attempts}`, naming your agent with -a: Harbor's default is the oracle), summarise both with "
                        f"`sai-loop summarize <job> --run {run.root} --split holdout --arm <label> --out <summary>`, then "
                        f"`sai-loop final {run.root} --baseline <summary> --final <summary>`")
        owed.append("write the report: the rounds' decisions are in LOG.md, the measurements in round-N/compare-*.md"
                    + (", the holdout in final.md" if report is not None else ""))
    return Status(run.root, rules.rounds, closed, current, stop, streak, carded, tuple(rounds), holdout, final,
                  tuple(owed))


def format_status(status: Status, run: Run) -> list[str]:
    rules = run.rules
    lines = [f"run: {status.root}", "state: " + ("GO" if status.stop is None else f"STOP ({status.stop})"),
             f"round: {status.closed} of {status.budget} ({'open' if status.stop is None else 'stopped'})",
             f"budget: {status.closed} of {status.budget} rounds closed, {status.carded} candidates carded; rounds "
             f"without a keep in a row {status.streak} of {rules.stop_after_no_keep}"]
    lines += [f"note: {note}" for note in power.notes(rules, judged_count(run, rules.keep_split))]
    reads = holdout_reads(run)
    lines.append("holdout: " + status.holdout + (f" (at {reads[0]['at']})" if len(reads) == 1 else ""))
    if "holdout" in rules.tasks:
        report = run.final_report()
        lines.append("final report: " + ("not written" if report is None else f"written ({report['n']})"))
    if status.stop is not None and status.final_round is not None:
        lines.append(f"final agent: round-{status.final_round}/agent")
    lines.append(controls.status_line(run))
    lines.append("decisions:")
    for state in status.rounds:
        if state.decision is not None:
            lines.append(f"- round {state.number}: " + _decision_text(state.decision))
        elif state.candidates:
            shown = "; ".join(f"{c.name} ({c.lever}) scan {c.scan}, compare {c.compare}" for c in state.candidates)
            lines.append(f"- round {state.number} (open): {shown}")
        else:
            lines.append(f"- round {state.number} (open): no candidate yet")
    lines.append("owed:")
    lines += [f"- {item}" for item in status.owed]
    return lines


def waiver_text(waived: dict | None) -> str:
    """What a keep that rests on a compare made without the controls adds to the line that says it was kept."""
    return f"; compared without the controls by {waived['by']}: {waived['reason']}" if waived else ""


def _decision_text(decision: dict) -> str:
    if decision["outcome"] == "none":
        return "closed without a keep" + (f": {decision['by_judgement']}" if decision.get("by_judgement") else "")
    compare = decision.get("compare") or "none"
    waived = waiver_text(decision.get("controls_waived"))
    if decision.get("by_judgement"):
        return f"kept {decision['candidate']} by judgement (compare {compare}): {decision['by_judgement']}{waived}"
    return f"kept {decision['candidate']} (compare {compare}){waived}"


# accept

def accept_round(run: Run, number: int, *, candidate: str | None, none: bool, judgement: str | None,
                 by: str | None = None) -> dict:
    """Close round `number`, carrying a candidate's agent (or, with `none`, the round's own) into the next round. The
    decision recorded, with the role of the person who took the step where one was given."""
    role = required_role(by)
    if (candidate is None) == (not none):
        raise Refusal("bad-input", name="accept", problem="takes --candidate NAME or --none, not both and not neither: "
                                                          "name the candidate to carry on, or --none to close the round "
                                                          "without a keep")
    run.require_round(number)
    run.require_open(number)
    source = run.agent_dir(number)
    if not source.is_dir():
        raise Refusal("no-round-agent", round=number, path=f"round-{number}/agent", previous=number - 1)
    reason = checked_reason(run, judgement, "judgement")
    require_frozen(run)
    compare_label, scan_label, lever, carried, waived = None, None, None, source, None
    if candidate is not None:
        card = load_card(run, number, candidate)
        carried = run.candidate_dir(number, candidate) / "agent"
        if not carried.is_dir():
            raise Refusal("no-candidate-agent", path=f"round-{number}/candidates/{candidate}/agent")
        links = symlinks_in(carried)                 # a link can reach what the next round must not: no reason carries one
        if links:
            raise Refusal("symlink", path=f"round-{number}/candidates/{candidate}/agent", where=links[0])
        current = tree_sha256(carried)
        record = read_compare(run, number, candidate)
        if record is not None and compare_edited(run, number, candidate):
            raise Refusal("compare-edited", name=candidate)
        if record is not None and record["candidate_tree_sha256"] != current:
            raise Refusal("candidate-changed", name=candidate, when="measured")
        scan = read_scan(run, number, candidate)
        scan_label = ("missing" if scan is None else "stale" if scan["candidate_tree_sha256"] != current else
                      "clean" if scan["clean"] else "dirty")
        if record is None and reason is None:
            raise Refusal("no-compare", name=candidate, round=number)
        if record is not None and record["decision"] != "KEEP" and reason is None:
            raise Refusal("not-kept", name=candidate, round=number, decision=record["decision"])
        if scan_label != "clean" and reason is None:
            why = {"missing": "was never run", "dirty": "found something", "stale": "is out of date, since the candidate "
                                                                                    "changed after it"}[scan_label]
            raise Refusal("scan-needed", name=candidate, why=why)
        lever = card.lever
        compare_label = record["decision"] if record else None
        if record is not None and (record.get("controls") or {}).get("waived"):      # the change rests on a compare made without the controls
            waived = {"reason": record["controls"]["waived"], "by": record.get("by")}
    target = run.agent_dir(number + 1)
    if target.exists():
        raise Refusal("bad-input", name=f"round-{number + 1}/agent", problem="exists already though round "
                                                                              f"{number} is open: remove it, or ask who made it")
    try:
        copy_agent(carried, target)
        entries = tree_entries(target)
        sha = tree_sha256(target)
        if sha != tree_sha256(carried):
            raise Refusal("bad-input", name=str(carried), problem="changed while it was copied: stop what writes there, "
                                                                  "then accept again")
        atomic_write(run.root / "frozen" / f"round-{number + 1}-agent.tsv", manifest_text(entries))
        decision = {"schema": DECISION_SCHEMA, "round": number, "outcome": "none" if candidate is None else "kept",
                    "candidate": candidate, "lever": lever, "compare": compare_label, "by_judgement": reason,
                    "controls_waived": waived, "scan": scan_label, "next_agent_tree_sha256": sha, "by": role, "at": now_iso()}
        compared = ledger.latest(run, "compare", round=number, candidate=candidate) if candidate is not None else None
        decision["compare_sha256"] = compared["file_sha256"] if compared else None
        ledger.append(run, "decision", round=number, outcome=decision["outcome"], candidate=candidate,
                      compare_sha256=decision["compare_sha256"], by_judgement=reason, controls_waived=waived and waived["reason"],
                      by=role, next_agent_tree_sha256=sha)
        decision["ledger_head_sha256"] = ledger.head(run)
        atomic_write(run.round_dir(number) / "decision.json", json.dumps(decision, indent=1) + "\n")
    except BaseException:                           # a copy that failed closes nothing and leaves nothing
        shutil.rmtree(target, ignore_errors=True)
        with suppress(OSError):
            target.parent.rmdir()
        (run.root / "frozen" / f"round-{number + 1}-agent.tsv").unlink(missing_ok=True)
        raise
    if candidate is None:
        run.log(number, "closed without a keep" + (f": {reason}" if reason else ""))
    elif reason:
        run.log(number, f"accepted {candidate} by judgement (compare {compare_label or 'none'}): {reason}{waiver_text(waived)}")
    else:
        run.log(number, f"accepted {candidate} (compare {compare_label}){waiver_text(waived)}")      # no count: LOG.md is read
    return decision


# holdout

def record_holdout(run: Run, *, again: str | None, early: str | None, by: str | None = None) -> dict:
    """Record a read of the holdout: the one, after the loop ends; a later one needs `again`, one before the end `early`. `by` is
    the role of the person who opened it."""
    role = required_role(by)
    if "holdout" not in run.rules.tasks:
        raise Refusal("holdout-none")
    again_reason = checked_reason(run, again, "reason")
    early_reason = checked_reason(run, early, "reason")
    status = compute_status(run)
    reads = holdout_reads(run)
    if reads and again_reason is None:
        raise Refusal("holdout-read", at=reads[-1]["at"])
    if status.stop is None and early_reason is None:
        raise Refusal("holdout-open", state=f"round {status.closed} of {status.budget} is open")
    require_frozen(run)
    final = status.final_round if status.final_round is not None else 0
    read = {"n": len(reads) + 1, "at": now_iso(), "reason": again_reason, "early": early_reason, "by": role, "final_round": final,
            "final_agent_tree_sha256": tree_sha256(run.agent_dir(final)), "baseline_tree_sha256": run.rules.agent.sha256,
            "attempts": run.rules.attempts["holdout"]}
    atomic_write(run.root / HOLDOUT_FILE, json.dumps({"schema": HOLDOUT_SCHEMA, "reads": [*reads, read]}, indent=1) + "\n")
    note = f"holdout read #{read['n']}: the final agent is round-{final}/agent"
    if early_reason:
        note += f"; read before the loop ended: {early_reason}"
    if again_reason:
        note += f"; read again: {again_reason}"
    run.log(final, note)
    return read
