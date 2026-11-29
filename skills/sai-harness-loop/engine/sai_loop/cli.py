"""The sai-loop command line: keep or drop each change to an agent's harness, measured on frozen tasks.

Each subcommand is one step of the sai-harness-loop skill. Exit codes: 0 done, 1 the command found a problem it reports
(verify-frozen found a change, scan-diff a finding, compare no verdict), 2 refused or a usage error (stderr says what to
do instead).
"""
from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import __version__, controls_env, ledger, power
from .brief import build_brief
from .card import write_card
from .compare import DROP, KEEP, console, run_compare
from .controls import parse_summaries, record_controls, report as controls_report
from .final import run_final
from .frozen import check_frozen
from .protect import guard_texts
from .refusals import Refusal
from .rescope import parse_levers, read_surfaces, rescope_run
from .rounds import accept_round, compute_status, format_status, record_holdout
from .rules import DEFAULT_CONTROLS_FLOOR, MAX_CONTROLS_FLOOR, parse_attempts, parse_tasks
from .scan import kinds_line, report, scan_candidate, write_scan
from .start import init_run
from .suite import judged_count
from .summarize import summarize_job
from .traces import build_traces, telemetry_warning
from .workspace import Run, check_text


class _Parser(argparse.ArgumentParser):
    """A parser that takes a long option whole. argparse takes any unambiguous prefix of one, so `compare ... --with x` would be
    `--without-controls x`, and an ask rule, which matches the whole flag in the command's text, would never fire for it: a flag
    that stands for a person is written out. `allow_abbrev` is not inherited by a subparser, but the class is (`add_subparsers`
    makes each subparser of its parent's class), so no command is left out."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **{**kwargs, "allow_abbrev": False})


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="sai-loop", description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--version", action="version", version=f"sai-loop {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="command")

    init = sub.add_parser("init", help="make a run's folder: rules.yaml, LOG.md and the baseline agent, freezing the "
                                       "suite, the tasks and the ethos")
    init.add_argument("run", type=Path, help="the run's folder, new or empty, and out of git")
    init.add_argument("--suite", required=True, action="append", type=Path, metavar="FILE",
                      help="the suite.json the tasks were exported with; the Harbor export writes one for each split, so give "
                           "each once")
    init.add_argument("--tasks", action="append", default=[], metavar="SPLIT=DIR",
                      help="a split's tasks folder; give dev and test, and holdout if the run has one")
    init.add_argument("--agent", required=True, type=Path, help="the baseline agent's folder")
    init.add_argument("--ethos", type=Path, help="the ETHOS.md the run is held to")
    init.add_argument("--rounds", type=int, default=6, help="the round budget (default 6)")
    init.add_argument("--candidates", type=int, default=2, help="candidates a round, at most (default 2)")
    init.add_argument("--stop-after-no-keep", type=int, default=2, dest="stop_after_no_keep",
                      help="stop after this many rounds in a row without a keep (default 2)")
    init.add_argument("--attempts", help="attempts per task, by split (default dev=1,test=4,holdout=3)")
    init.add_argument("--alpha", type=float, default=0.05,
                      help="the level at which a drop in a task or a check blocks a KEEP (one-sided Fisher exact p below it; "
                           "default 0.05)")
    init.add_argument("--gain-alpha", type=float, default=0.10, dest="gain_alpha",
                      help="the level the chance of a gain in total passes must be below for a KEEP (a one-sided Fisher exact p; "
                           "default 0.10; 1 turns the gain test off, and the rule is then the screen for harm alone)")
    init.add_argument("--controls-floor", type=float, default=DEFAULT_CONTROLS_FLOOR, dest="controls_floor",
                      help="the share of the judged tasks a degenerate control (abstain, echo or cite-all) may pass before the suite is "
                           f"called gameable, from 0 to {MAX_CONTROLS_FLOOR:g} (default {DEFAULT_CONTROLS_FLOOR:g}; sealed with the rules)")
    init.add_argument("--min-judged-tasks", type=int, dest="min_judged_tasks",
                      help="the judged tasks a compare needs before it gives a verdict (default 10, or half of the test tasks "
                           "where there are fewer than 20)")

    frozen = sub.add_parser("verify-frozen", help="recompute every frozen hash and name what changed")
    frozen.add_argument("run", type=Path)

    carded = sub.add_parser("card", help="pre-register a candidate: one lever, a hypothesis, the evidence")
    carded.add_argument("run", type=Path)
    carded.add_argument("--round", required=True, type=int, dest="round")
    carded.add_argument("--candidate", required=True, help="the candidate's name: letters, digits, . _ -")
    carded.add_argument("--lever", required=True, action="append", default=[],
                        help="the one lever it changes: prompt, tool, routing, skill, middleware, model or context")
    carded.add_argument("--hypothesis", required=True, help="what the change should do and why, at most 600 characters")
    carded.add_argument("--change", required=True, help="what the candidate changes, in one line")
    carded.add_argument("--evidence", required=True, nargs="+", metavar="KIND:REF",
                        help="what it rests on: compass, review, trace or eval, and an id")
    carded.add_argument("--approved", action="store_true", help="a human approved this with-approval lever")

    scanned = sub.add_parser("scan-diff", help="hold a candidate's changes to its lever and to the tasks")
    scanned.add_argument("run", type=Path)
    scanned.add_argument("--round", required=True, type=int, dest="round")
    scanned.add_argument("--candidate", required=True)

    compared = sub.add_parser("compare", help="apply the keep rule to a candidate's summary and the baseline's")
    compared.add_argument("run", type=Path)
    compared.add_argument("--round", required=True, type=int, dest="round")
    compared.add_argument("--candidate", required=True)
    compared.add_argument("--baseline", required=True, type=Path, help="the summary of the agent under study, on test")
    compared.add_argument("--against", required=True, type=Path, help="the summary of the candidate, on test")
    compared.add_argument("--again", metavar="REASON",
                          help="compare this candidate again, and say why: a compare record is never replaced, so the first is kept "
                               "beside the new one; it is the person's call, so it needs --by")
    compared.add_argument("--without-controls", metavar="REASON", dest="without_controls",
                          help="compare though the controls are owed or the suite is gameable, and say why: the person's call, so it "
                               "needs --by, and the record, the ledger and every report say it")
    compared.add_argument("--by", metavar="ROLE",
                          help="the role of the person asking for another compare or for one without the controls, such as 'agent "
                               "owner': needed with --again or --without-controls, and recorded")

    controlled = sub.add_parser("controls", help="record the controls (oracle, nop, abstain, echo and cite-all, measured on test) and "
                                                 "whether they make the suite gameable")
    controlled.add_argument("run", type=Path)
    controlled.add_argument("--summary", required=True, action="append", default=[], metavar="NAME=FILE",
                            help="a control's summary on the test split, from `summarize`: give oracle, nop, abstain, echo and "
                                 "cite-all once each, and baseline (the agent under study's) if you have it")
    controlled.add_argument("--by", required=True, metavar="ROLE",
                            help="the role of the person recording the controls, such as 'agent owner': required, and recorded")
    controlled.add_argument("--again", metavar="REASON",
                            help="record the controls again, and say why: a record is never replaced, so the first is kept beside it")

    envd = sub.add_parser("controls-env", help="check the code of the three degenerate controls against the run's frozen suite and "
                                               "copy it to a new folder of its own: the PYTHONPATH to run them with")
    envd.add_argument("run", type=Path)
    envd.add_argument("--out", required=True, type=Path, metavar="DIR",
                      help="a folder that does not exist yet: it is made new, mode 0700, and holds the two verified files")

    status = sub.add_parser("status", help="where the run is, what is decided, what is owed, and whether to STOP")
    status.add_argument("run", type=Path)

    accepted = sub.add_parser("accept", help="the human's step: close a round, carrying a candidate (or none) on")
    accepted.add_argument("run", type=Path)
    accepted.add_argument("--round", required=True, type=int, dest="round")
    which = accepted.add_mutually_exclusive_group(required=True)
    which.add_argument("--candidate", help="the candidate whose agent becomes the next round's")
    which.add_argument("--none", action="store_true", help="close the round without a keep")
    accepted.add_argument("--by", required=True, metavar="ROLE",
                          help="the role of the person taking this step, such as 'agent owner': required, and recorded")
    accepted.add_argument("--by-judgement", dest="by_judgement", metavar="REASON",
                          help="accept against the rule (a compare that did not say KEEP, an unmeasured candidate, a "
                               "scan that is not clean), or say why nothing was kept; the reason is logged")

    held = sub.add_parser("holdout", help="record the holdout's single read")
    held.add_argument("run", type=Path)
    held.add_argument("--by", required=True, metavar="ROLE",
                      help="the role of the person opening the holdout, such as 'holdout owner': required, and recorded")
    held.add_argument("--again", metavar="REASON", help="read it again, and say why")
    held.add_argument("--early", metavar="REASON", help="read it before the loop ends, and say why")

    rescoped = sub.add_parser("rescope", help="the human's step: change which levers a candidate may use, or where their "
                                              "surfaces are; the rules are sealed again, with an audit entry")
    rescoped.add_argument("run", type=Path)
    rescoped.add_argument("--lever", action="extend", nargs="+", default=[], metavar="LEVER=SCOPE",
                          help="a lever's new scope: yes, no or with-approval")
    rescoped.add_argument("--surfaces", type=Path, metavar="FILE",
                          help="a YAML file mapping a lever to its new list of surface patterns (levers it doesn't name keep theirs)")
    rescoped.add_argument("--gain-alpha", type=float, dest="gain_alpha", metavar="P",
                          help="the keep rule's new gain level: the chance of a gain in total passes must be below it for a KEEP "
                               "(above 0 and at most 1; 1 turns the gain test off)")
    rescoped.add_argument("--reason", required=True, help="why, in one line of at most 600 characters")
    rescoped.add_argument("--by", required=True, metavar="ROLE",
                          help="the role of the person changing the rules, such as 'agent owner': required, and recorded")

    summarized = sub.add_parser("summarize", help="a Harbor job folder made into the summary that compare reads")
    summarized.add_argument("job", type=Path, help="the Harbor job folder (result.json, config.json, a folder for each trial)")
    summarized.add_argument("--run", required=True, type=Path, help="the run: its tasks name the trials' tasks, its suite is the summary's")
    summarized.add_argument("--split", required=True, choices=("dev", "test", "holdout"), help="the split the job ran")
    summarized.add_argument("--arm", required=True, help="a label for the agent measured: baseline, or a candidate's name")
    summarized.add_argument("--agent", type=Path, help="the agent folder that was measured: its tree hash goes in the summary")
    summarized.add_argument("--out", required=True, type=Path, help="the summary file to write; never one that exists")
    summarized.add_argument("--attempts-override", dest="attempts_override", metavar="REASON",
                            help="count a task's trials though there are more than rules.yaml registers, and say why: recorded in "
                                 "the ledger, and said in every compare")

    finished = sub.add_parser("final", help="the holdout report: the final agent against the baseline, once, descriptive only")
    finished.add_argument("run", type=Path)
    finished.add_argument("--baseline", required=True, type=Path, help="the baseline agent's summary, on the holdout")
    finished.add_argument("--final", required=True, type=Path, help="the final agent's summary, on the holdout")
    finished.add_argument("--again", metavar="REASON", help="write a second report, and say why")

    traced = sub.add_parser("traces", help="the scored dev trajectories of a Harbor job made into input for NeMo Compass")
    traced.add_argument("job", type=Path, help="the Harbor job folder of the baseline's runs on the dev tasks")
    traced.add_argument("--out", required=True, type=Path, help="the folder to write: new or empty, and out of git")
    traced.add_argument("--split", choices=("dev",), default="dev", help="dev only: the experimenter sees nothing else")
    traced.add_argument("--run", type=Path, help="the run, required: a trial of a task that isn't one of its dev tasks refuses the "
                                                 "whole job, and its ethos is the default")
    traced.add_argument("--endpoint-cleared", action="store_true", dest="endpoint_cleared",
                        help="your word that the model endpoint Compass will run against is cleared by your organisation for "
                             "these trajectories UNMASKED: sai-loop masks nothing. Give it only when that is so; nothing is "
                             "written without it")
    traced.add_argument("--ethos", type=Path, help="the ETHOS.md Compass checks the trajectories against (copied into the folder)")

    briefed = sub.add_parser("brief", help="a standalone folder of copies for the experimenter, outside the run")
    briefed.add_argument("run", type=Path)
    briefed.add_argument("--round", required=True, type=int, dest="round")
    briefed.add_argument("--out", required=True, type=Path, help="the folder to make: new or empty, outside the run and out of git")
    briefed.add_argument("--candidate", help="a candidate with a card: its agent folder is the copy to edit, and its card is in the folder")
    briefed.add_argument("--insights", type=Path, help="the Compass insights on the dev trajectories, a text file outside the run")
    briefed.add_argument("--review", type=Path, help="the trace review the team chose, a text file outside the run")

    logged = sub.add_parser("log", help="add a note to LOG.md")
    logged.add_argument("run", type=Path)
    logged.add_argument("--round", required=True, type=int, dest="round")
    logged.add_argument("--note", required=True)
    return parser


def _init(args: argparse.Namespace) -> int:
    rules = init_run(args.run, suite=args.suite, tasks=parse_tasks(args.tasks), agent=args.agent, ethos=args.ethos,
                     rounds=args.rounds, candidates=args.candidates, stop_after_no_keep=args.stop_after_no_keep,
                     attempts=parse_attempts(args.attempts) if args.attempts else None, alpha=args.alpha,
                     gain_alpha=args.gain_alpha, min_judged_tasks=args.min_judged_tasks, controls_floor=args.controls_floor)
    counts = ", ".join(f"{split} {entry.count}" for split, entry in rules.tasks.items())
    print(f"made {os.path.abspath(args.run)}: rules.yaml, LOG.md, frozen/ and round-0/agent/")
    print(f"frozen: the suite, tasks ({counts}), the ethos and the baseline agent; the engine checks them on every "
          "command that reads the tasks")
    for note in power.notes(rules, judged_count(Run(Path(os.path.abspath(args.run)), rules), rules.keep_split)):
        print(f"note: {note}")
    print("next: measure round-0/agent on dev and test, then `sai-loop status` says what is owed")
    return 0


def _verify_frozen(args: argparse.Namespace) -> int:
    run = Run.open(args.run)
    results = check_frozen(run)
    for result in results:
        print(result.line())
    changed = sum(result.state != "ok" for result in results)
    print("verify-frozen: ok" if not changed else f"verify-frozen: {changed} changed")
    return 1 if changed else 0


def _card(args: argparse.Namespace) -> int:
    run = Run.open(args.run)
    card, seeded = write_card(run, number=args.round, name=args.candidate, levers=args.lever,
                              hypothesis=args.hypothesis, change=args.change, evidence=args.evidence,
                              approved=args.approved)
    folder = f"round-{card.round}/candidates/{card.candidate}"
    print(f"wrote {folder}/card.yaml and " + (f"seeded {folder}/agent/ from round-{card.round}/agent/" if seeded
                                              else f"kept the existing {folder}/agent/"))
    print(f"next: change the {card.lever} surface of the copy and nothing else, then `sai-loop scan-diff "
          f"{args.run} --round {card.round} --candidate {card.candidate}`")
    return 0


def _scan_diff(args: argparse.Namespace) -> int:
    run = Run.open(args.run)
    result = scan_candidate(run, args.round, args.candidate)
    write_scan(run, result)
    for line in report(result):
        print(line)
    run.log(args.round, f"scan {result.candidate} (lever {result.lever}): "
                        + ("clean" if result.clean else f"{len(result.findings)} findings ({kinds_line(result)})"))
    return 0 if result.clean else 1


def _compare(args: argparse.Namespace) -> int:
    run = Run.open(args.run)
    comparison = run_compare(run, args.round, args.candidate, args.baseline, args.against, again=args.again, by=args.by,
                             without_controls=args.without_controls)
    print(f"compare: {comparison.decision}")
    for line in console(comparison):
        print(line)
    if comparison.unjudged["tasks"]:
        print(f"unjudged: {_plural(len(comparison.unjudged['tasks']), 'task', 'tasks')}; read their replies")
    for note in comparison.advisory:
        print(f"advisory: {note}")
    print(f"wrote round-{args.round}/compare-{args.candidate}.json and round-{args.round}/compare-{args.candidate}.md")
    return 0 if comparison.decision in (KEEP, DROP) else 1


def _controls(args: argparse.Namespace) -> int:
    files = parse_summaries(args.summary)
    run = Run.open(args.run)
    record = record_controls(run, files, by=args.by, again=args.again)
    for line in controls_report(record):
        print(line)
    print(f"next: `sai-loop status {args.run}` says what is owed")
    return 1 if record["gameable"] else 0


def _controls_env(args: argparse.Namespace) -> int:
    run = Run.open(args.run)
    verified = controls_env.verify(run)
    out = controls_env.make_copy(verified, args.out)
    for line in controls_env.report(verified, out):
        print(line)
    return 0


def _status(args: argparse.Namespace) -> int:
    run = Run.open(args.run)
    for line in format_status(compute_status(run), run):
        print(line)
    return 0


def _accept(args: argparse.Namespace) -> int:
    run = Run.open(args.run)
    decision = accept_round(run, args.round, candidate=args.candidate, none=args.none, judgement=args.by_judgement,
                            by=args.by)
    following = f"round-{args.round + 1}/agent"
    if decision["outcome"] == "kept":
        print(f"accepted {decision['candidate']}: {following} is the agent under study now (tree hash "
              f"{decision['next_agent_tree_sha256'][:12]})")
        times = ledger.count(run, "compare", round=args.round, candidate=decision["candidate"])
        print(f"compared {_plural(times, 'time', 'times')}" + (
            ": a candidate measured again is likelier kept by chance; the earlier records are "
            + ", ".join(f"round-{args.round}/compare-{decision['candidate']}-{k}.json" for k in range(1, times)) if times > 1 else ""))
    else:
        print(f"closed round {args.round} without a keep: {following} is round-{args.round}/agent carried on")
    print(f"next: `sai-loop status {args.run}` says what is owed")
    return 0


def _holdout(args: argparse.Namespace) -> int:
    run = Run.open(args.run)
    read = record_holdout(run, again=args.again, early=args.early, by=args.by)
    print(f"holdout read #{read['n']} recorded: measure round-{read['final_round']}/agent (the final agent) and "
          f"round-0/agent (the baseline) on {run.rules.tasks['holdout'].path}, {read['attempts']} attempts per task each, "
          "and report both; the holdout is not read through compare")
    return 0


def _rescope(args: argparse.Namespace) -> int:
    run = Run.open(args.run)
    entry = rescope_run(run, levers=parse_levers(args.lever),
                        surfaces=read_surfaces(args.surfaces) if args.surfaces else {}, reason=args.reason, by=args.by,
                        gain_alpha=args.gain_alpha)
    changes = [f"{lever} {c['old']} -> {c['new']}" for lever, c in entry["change_scope"].items()]
    changes += [f"surfaces of {lever} changed" for lever in entry["surfaces"]]
    if entry["gain_alpha"]:
        changes.append(f"gain_alpha {entry['gain_alpha']['old']:g} -> {entry['gain_alpha']['new']:g}")
    print(f"rescoped: {'; '.join(changes)}")
    print(f"the rules are sealed again: frozen/rules-history.jsonl entry {entry['n']}; `sai-loop verify-frozen` holds them now")
    return 0


def _final(args: argparse.Namespace) -> int:
    run = Run.open(args.run)
    record = run_final(run, args.baseline, args.final, again=args.again)
    base, fin = record["arms"]["baseline"]["stats"], record["arms"]["final"]["stats"]
    print(f"final: wrote final.json and final.md (report {record['n']}): the final agent, round-{record['final_round']}/agent, "
          "against the baseline on the holdout; descriptive, no verdict")
    print(f"passes {fin['passes']} vs {base['passes']} (final agent vs baseline); tasks {record['task_changes']['better']} "
          f"better, {record['task_changes']['worse']} worse, {record['task_changes']['same']} the same")
    if record["unjudged"]["tasks"]:
        print(f"unjudged: {_plural(len(record['unjudged']['tasks']), 'task', 'tasks')}; read their replies")
    for note in record["advisory"]:
        print(f"advisory: {note}")
    return 0


def _traces(args: argparse.Namespace) -> int:
    if args.run is None:                                    # asked for before anything is read, and said with its reason
        raise Refusal("traces-needs-run")
    if not args.endpoint_cleared:
        raise Refusal("endpoint-not-cleared")
    run = Run.open(args.run)
    warning = telemetry_warning(dict(os.environ))
    if warning:
        print(f"WARNING: {warning}", file=sys.stderr)
    r = build_traces(args.job, args.out, run=run, ethos=args.ethos, endpoint_cleared=True)
    print(f"wrote traces.jsonl, compass.yaml and manifest.json to {r.out}: {_plural(r.traces, 'trajectory', 'trajectories')} "
          f"({r.scored} scored) from job {r.job}")
    if r.excluded:
        print("left out: " + ", ".join(f"{reason} {count}" for reason, count in sorted(r.excluded.items())))
    print(f"next: cd {r.out} and run `compass --config compass.yaml`; Compass sends the trajectories and the ethos to the model it "
          "is configured with, so read the header of compass.yaml first")
    return 0


def _plural(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def _brief(args: argparse.Namespace) -> int:
    run = Run.open(args.run)
    r = build_brief(run, args.round, args.out, candidate=args.candidate, insights=args.insights, review=args.review)
    print(f"made {r.out}: a copy of the {'candidate ' + r.candidate + chr(39) + 's' if r.candidate else 'round ' + str(r.round)} agent, "
          f"the instructions of {_plural(r.dev_tasks, 'dev task', 'dev tasks')} (nothing else of them), ETHOS.md, LOG.md ({r.log_lines} "
          "candidates, no count or score), BRIEF.md and .claude/settings.json" + (f", and {', '.join(r.given)}" if r.given else ""))
    if r.notes_left_out:
        print(f"left out of its log: {_plural(r.notes_left_out, 'note', 'notes')} that hold a number, which could be a score: write "
              "it without one to have it read")
    print("next: start the experimenter with this folder as its working folder, so that its settings apply; the run's folder is "
          "outside it, and denied")
    return 0


def _summarize(args: argparse.Namespace) -> int:
    run = Run.open(args.run)
    r = summarize_job(run, args.job, split=args.split, arm=args.arm, agent=args.agent, out=args.out,
                      attempts_override=args.attempts_override)
    print(f"wrote {r.path}: {r.trials} trials of {r.tasks} tasks on {r.split} (arm {r.arm}, job {r.job}); "
          f"{sum(r.void.values())} void, {r.missing} missing")
    if r.void:
        print("void: " + ", ".join(f"{reason} {count}" for reason, count in sorted(r.void.items())))
    if r.job_missing:
        print(f"the job expected {r.expected} trials and wrote {r.written}")
    if r.design_missing > r.job_missing:
        print(f"the run registers {r.attempts} attempts of each of the {r.split_tasks} tasks on {r.split}, and the job "
              f"wrote {r.written} trials")
    if r.unreadable:
        print(f"{_plural(r.unreadable, 'trial result', 'trial results')} couldn't be read: counted as missing")
    if r.unjudged:
        print(f"unjudged: {_plural(r.unjudged, 'task', 'tasks')}; read their replies")
    print(f"ledger: entry {r.entry} holds this summary's hash, the job's fingerprint, the runner's model and Harbor's version")
    if r.agent_source == "as-run":
        print(f"agent: as the job ran it, {r.agent_hash[:12]} (the copy of the project in each trial)")
    elif r.agent_source == "named":
        print(f"agent: {r.agent_hash[:12]}, as named: the job holds no copy of the project, so this is your word, not Harbor's")
    else:
        print("agent: not recorded (the job holds no copy of the project and --agent was not given): compare will refuse this "
              "summary until you summarise the job again with --agent <the folder>")
    if r.override:
        print(f"attempts override: {r.override}")
    if r.no_trajectory:
        verb = "has" if r.no_trajectory == 1 else "have"
        print(f"{_plural(r.no_trajectory, 'trial', 'trials')} {verb} no readable trajectory: tokens, tool calls and turns are "
              "unknown for them")
    return 0


def _log(args: argparse.Namespace) -> int:
    run = Run.open(args.run)
    note = check_text(args.note, "note")
    run.require_round(args.round, last=run.rules.rounds)
    guard_texts(run.rules, {"note": note})
    run.log(args.round, f"note: {note}")
    return 0


COMMANDS: dict[str, Callable[[argparse.Namespace], int]] = {"init": _init, "verify-frozen": _verify_frozen,
                                                             "card": _card, "scan-diff": _scan_diff, "compare": _compare,
                                                             "status": _status, "accept": _accept, "holdout": _holdout,
                                                             "rescope": _rescope, "summarize": _summarize, "final": _final, "traces": _traces, "brief": _brief,
                                                             "log": _log, "controls": _controls,
                                                             "controls-env": _controls_env}


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:                      # argparse: 0 for --help and --version, 2 for a usage error
        return exc.code if isinstance(exc.code, int) else 2
    if args.command is None:
        parser.print_usage(sys.stderr)
        return 2
    try:
        return COMMANDS[args.command](args)
    except Refusal as refusal:
        print(f"error: {refusal}", file=sys.stderr)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
    except Exception as exc:                       # an engine bug: never exit 1, and its message, which may quote data, stays out
        if os.environ.get("SAI_DEBUG"):
            raise
        print(f"error: sai-loop {args.command} failed ({type(exc).__name__}): run it again with SAI_DEBUG=1 to see "
              "where, and report it", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
