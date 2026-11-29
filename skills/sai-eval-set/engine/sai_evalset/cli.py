"""The sai-evalset command line: prepare, check and document an agent's evaluation set.

Each subcommand is one step of the sai-eval-set skill, and SKILL.md says when to run which. Exit codes: 0 done, 1 `check`
found errors, 2 a usage, format or refusal error (stderr says what to do instead).
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from . import __version__
from .candidates import load_candidates, one_line, page_of, sampled, select, show
from .limits import MAX_TRACES_CAP, MAX_TRACES_DEFAULT, PAGE_SIZE, SHOW_MAX, WARNING_EXAMPLES, WARNINGS_LISTED
from .load import TraceFormatError
from .build import build
from .card import card
from .check import check
from .corpus import parse_corpus_map
from .exports import FORMATS, LEVELS, export, format_folder
from .exports.harbor import NETWORKS, HarborOptions
from .imports import FIELDS, import_table
from .mine import mine
from .model import SPLITS
from .packs import PACKS, get_pack
from .rules import RULES, format_problem
from .sample import sample
from .merge import merge, rebuild
from .sheets import TASKS, issue
from .split import split
from .tables import column_summary, read_table
from .refusals import Refusal
from .status import parse_status
from .workspace import Workspace, atomic_write, sha256_bytes, today_for

INPUT_FILES = {"status": "status.csv", "corpus_map": "corpus_map.csv", "lists": "lists.yaml"}


class _Parser(argparse.ArgumentParser):
    """A parser that takes a long option whole. argparse takes any unambiguous prefix of one, so `export ... --hold` would be
    `--holdout`, the owner's word that the holdout may leave its custody: a flag that stands for a person is written out.
    `allow_abbrev` is not inherited by a subparser, but the class is (`add_subparsers` makes each subparser of its parent's
    class), so no command is left out."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **{**kwargs, "allow_abbrev": False})


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="sai-evalset", description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--version", action="version", version=f"sai-evalset {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="command")
    init = sub.add_parser("init", help="make an eval set's folder: set.json, a plan.yaml skeleton and privacy.yaml")
    init.add_argument("set", type=Path, help="the set's folder, new or empty, and out of git")
    init.add_argument("--pack", required=True, help=f"the domain pack: {', '.join(PACKS)}")
    init.add_argument("--label", required=True, help="one line naming the set")
    init.add_argument("--seed", type=int, default=7, help="the seed every draw of the set uses")
    inputs = sub.add_parser("inputs", help="add the team's status table, corpus map or named lists, pinned")
    inputs.add_argument("set", type=Path)
    inputs.add_argument("file", type=Path)
    inputs.add_argument("--kind", required=True, choices=tuple(INPUT_FILES))
    mined = sub.add_parser("mine", help="Langfuse trace exports (.json or .jsonl) → masked turn and session candidates")
    mined.add_argument("set", type=Path)
    mined.add_argument("files", type=Path, nargs="+")
    mined.add_argument("--max-traces", type=_traces_cap, default=MAX_TRACES_DEFAULT,
                       help=f"stop after this many traces (default {MAX_TRACES_DEFAULT}, at most {MAX_TRACES_CAP})")
    imported = sub.add_parser("import", help="a question set (CSV, XLSX or JSONL) → masked question candidates")
    imported.add_argument("set", type=Path)
    imported.add_argument("file", type=Path)
    how = imported.add_mutually_exclusive_group(required=True)
    how.add_argument("--columns", action="store_true", help="list the columns, how many rows fill each, and a masked "
                                                            "preview, and import nothing")
    how.add_argument("--map", help=f"field=column pairs, the fields being {', '.join(FIELDS)} (question required)")
    imported.add_argument("--sheet", help="the workbook's sheet (the first one by default)")
    listed = sub.add_parser("list", help="the candidates, one masked line each, a page at a time")
    listed.add_argument("set", type=Path)
    listed.add_argument("--kind", choices=("turn", "session", "question"))
    listed.add_argument("--grep", help="words the candidate holds, accents and case ignored")
    listed.add_argument("--tool", help="turns that called this tool")
    listed.add_argument("--min-turns", type=int, help="sessions with at least this many turns")
    listed.add_argument("--clean", action="store_true", help="only text the masker found nothing in")
    listed.add_argument("--sample", type=int, help="this many, drawn with the set's seed")
    listed.add_argument("--page", type=int, default=1)
    shown = sub.add_parser("show", help="one candidate, a session's turns, or a built case, masked")
    shown.add_argument("set", type=Path)
    shown.add_argument("id")
    shown.add_argument("--part", help="answer, or tool-result:N, re-read from the pinned source")
    shown.add_argument("--max", type=int, default=SHOW_MAX, help=f"cut each text longer than this, marking the cut (default {SHOW_MAX})")
    sampler = sub.add_parser("sample", help="draw case stubs for one of the plan's targets into cases/sampled-<target>.yaml")
    sampler.add_argument("set", type=Path)
    sampler.add_argument("--cell", required=True, help="the target's id in plan.yaml")
    sampler.add_argument("--n", type=int, help="how many (the target's count less those drafted, by default)")
    sampler.add_argument("--top-up", action="store_true", help="one stub for each retired case, from its stratum")
    builder = sub.add_parser("build", help="compile cases/*.yaml into build/set.jsonl, reporting every problem")
    builder.add_argument("set", type=Path)
    sheeted = sub.add_parser("sheet", help="issue XLSX sheets for experts: label or confirm, one per labeller")
    sheeted.add_argument("set", type=Path)
    sheeted.add_argument("--task", required=True, choices=TASKS)
    sheeted.add_argument("--labellers", required=True, help="the plan's labeller ids, comma-separated: L1,L2")
    sheeted.add_argument("--double", type=float, help="the blind double share (the plan's double_share by default)")
    sheeted.add_argument("--dev-share", type=float, default=0.0, help="the share of dev cases to label too (default 0)")
    merger = sub.add_parser("merge", help="merge returned sheets into labels.jsonl, all or none")
    merger.add_argument("set", type=Path)
    merger.add_argument("files", nargs="*", type=Path, help="the returned .xlsx files")
    merger.add_argument("--rebuild", action="store_true", help="make labels.jsonl again from sheets/returned/")
    splitter = sub.add_parser("split", help="assign every case to dev, test or holdout by whole clusters, seeded")
    splitter.add_argument("set", type=Path)
    splitter.add_argument("--reconcile", action="store_true",
                          help="move a cluster that came to span splits whole, never out of holdout or a release")
    checker = sub.add_parser("check", help="the gate: build, every rule, coverage against the plan, and what is owed")
    checker.add_argument("set", type=Path)
    carded = sub.add_parser("card", help="the dataset card, card.md and card.json, stating the gate")
    carded.add_argument("set", type=Path)
    exporter = sub.add_parser("export", help="freeze a release of one split in a format a runner reads; nothing is sent")
    exporter.add_argument("set", type=Path)
    exporter.add_argument("--format", required=True, choices=FORMATS)
    exporter.add_argument("--split", default="test", choices=SPLITS)
    exporter.add_argument("--holdout", action="store_true", help="let the holdout leave its custody: only if its owner "
                                                                 "agreed")
    exporter.add_argument("--level", choices=LEVELS, help="beir: the unit your corpus.jsonl holds")
    exporter.add_argument("--image", help="harbor: the agent's Docker image, the environment of every task (this or "
                                          "--environment)")
    exporter.add_argument("--environment", type=Path, help="harbor: a folder with the agent's Dockerfile, copied into "
                                                          "every task but for build junk and what its .dockerignore "
                                                          "excludes (this or --image)")
    exporter.add_argument("--mcp", type=Path, help="harbor: a TOML file of [[mcp_servers]] the agent may use")
    exporter.add_argument("--agent-timeout", type=float, help="harbor: the agent's time to answer, in seconds "
                                                              "(default 600)")
    exporter.add_argument("--agent-network", choices=NETWORKS, help="harbor: the agent's network while it runs "
                                                                    "(default public)")
    exporter.add_argument("--allowed-host", action="append", dest="allowed_hosts", metavar="HOST",
                          help="harbor: a host the agent may reach, with --agent-network allowlist (repeat it)")
    exporter.add_argument("--name", help="harbor: the suite's name, its folder release/<v>/harbor/<name>/ (default: "
                                         "default)")
    return parser


def _card(args: argparse.Namespace) -> int:
    ws = Workspace.open(args.set)
    markdown, _ = card(ws, today=ws.today)
    print(f"wrote {markdown.name} and card.json: read them before you share the set")
    return 0


def _harbor_options(args: argparse.Namespace) -> HarborOptions | None:
    """The harbor options the command line gives: None when it gives none, and the format isn't harbor (export refuses a
    harbor option beside another format)."""
    given = (args.image, args.environment, args.mcp, args.agent_timeout, args.agent_network, args.name)
    if args.format != "harbor" and not any(value is not None for value in given) and not args.allowed_hosts:
        return None
    return HarborOptions(name="default" if args.name is None else args.name, image=args.image,
                         environment=args.environment, mcp=args.mcp,
                         agent_timeout=600.0 if args.agent_timeout is None else args.agent_timeout,
                         agent_network=args.agent_network or "public", allowed_hosts=tuple(args.allowed_hosts or ()))


def _export(args: argparse.Namespace) -> int:
    ws = Workspace.open(args.set)
    options = _harbor_options(args)
    done = export(ws, fmt=args.format, split=args.split, holdout=args.holdout, level=args.level, harbor=options)
    folder = f"release/{done.release}/{format_folder(args.format, args.level, options.name if options else None)}"
    if args.format != "harbor":
        print(f"wrote {folder}/ and release/{done.release}/manifest.json: upload them yourself")
        return 0
    print(f"wrote {folder}/ and release/{done.release}/manifest.json: {done.tasks} task{'' if done.tasks == 1 else 's'}; "
          f"run an agent on them with `harbor run -p {folder}/tasks -a <agent>`")
    print("controls: -a oracle must score 1 on every task and -a nop 0; Harbor's default agent is the oracle, so a run "
          "without -a tests no agent")
    print("degenerate controls: Harbor imports their code into its own process, so run them from a copy that was checked against "
          f"the frozen suite, `sai-loop controls-env <run> --out <new folder>`, and never from {folder}/controls itself: "
          f"PYTHONPATH=<that folder> HARBOR_TELEMETRY=0 harbor run -p {folder}/tasks -a sai_controls:Abstain -k 1 (the same with "
          "sai_controls:Echo and sai_controls:CiteAll; they use no model, and a task one of them passes is weak)")
    for item in done.left_out:
        print(f"left out {item['case_id']}: {item['why']}")
    prefix = f"{folder.split('/', 2)[2]}: "
    counts = [f"{key[len(prefix):]} {n}" for key, n in done.skipped.items() if key.startswith(prefix)]
    if counts:
        print(f"skipped: {', '.join(counts)}")
    return 0


def _problem_lines(problems: list) -> list[str]:
    """Each problem a line, but a warning rule found more than WARNINGS_LISTED times once, with its count and a few of
    where it was found, so a warning on every case doesn't bury the rest. Errors are listed in full; check.json keeps
    every problem."""
    counts = Counter(p.rule for p in problems if p.severity == "warning")
    lines, done = [], set()
    for found in problems:
        if found.severity != "warning" or counts[found.rule] <= WARNINGS_LISTED:
            lines.append(format_problem(found))
        elif found.rule not in done:
            done.add(found.rule)
            alike = [p for p in problems if p.rule == found.rule]
            where = sorted(p.where for p in alike)
            messages = {p.message for p in alike}
            said = messages.pop() if len(messages) == 1 and found.message else RULES[found.rule].text
            lines.append(f"warning {found.rule} on {len(alike)} cases ({', '.join(where[:WARNING_EXAMPLES])} and "
                         f"{len(alike) - WARNING_EXAMPLES} more): {said}")
    return lines


def _check(args: argparse.Namespace) -> int:
    ws = Workspace.open(args.set)
    result = check(ws, today=ws.today)
    for line in _problem_lines(result.problems):
        print(line)
    if result.coverage:
        print("\ntarget | facet | kind | split | min | target | drafted | in split | eligible | clusters | needs")
        for row in result.coverage:
            print(f"{row['target']} | {row['facet'] or '-'} | {row['kind']} | {row['split']} | {row['min']} | "
                  f"{row['target_n']} | {row['drafted']} | {row['in_split']} | {row['eligible']} | "
                  f"{row['eligible_clusters']} | {row['required_n']}")
    if any(counts["cases"] for counts in result.by_split.values()):
        print("\nSplits:")
        for name, counts in result.by_split.items():
            kinds = ", ".join(f"{kind} {n}" for kind, n in counts["kinds"].items())
            print(f"- {name}: {counts['cases']} cases in {counts['clusters']} clusters" + (f" ({kinds})" if kinds else ""))
    if result.owed:
        print("\nOwed:")
        for line in result.owed:
            print(f"- {line}")
    print(f"\ncheck: {result.errors} errors, {result.warnings} warnings")
    return 1 if result.errors else 0


def _merge(args: argparse.Namespace) -> int:
    ws = Workspace.open(args.set)
    if args.rebuild == bool(args.files):
        raise Refusal("bad-input", name="merge", problem="takes one of two: the returned .xlsx files, or --rebuild alone")
    if args.rebuild:
        print(f"merge: labels.jsonl made again from the returned sheets, {rebuild(ws)} events")
        return 0
    reports = merge(ws, args.files)
    for report in reports:
        print(f"merged {report.sheet_id} ({report.labeller}): {report.cases} cases, {report.events} events")
    if reports[-1].pairs:
        value = reports[-1].kappa
        print(f"κ on the double share: {'undefined (one label, the same, from both)' if value is None else f'{value:.3f}'}"
              f" over {reports[-1].pairs} pairs")
    print("next: `check` lists what is still owed")
    return 0


def _sheet(args: argparse.Namespace) -> int:
    issued = issue(Workspace.open(args.set), task=args.task, labellers=[s.strip() for s in args.labellers.split(",")],
                   double=args.double, dev_share=args.dev_share)
    for sheet in issued:
        print(f"wrote sheets/issued/{sheet.path.name} for {sheet.labeller}: {len(sheet.cases)} cases, "
              f"{len(sheet.blind)} of them blind")
    print(f"sheet: {len(issued)} sheets: send each to its labeller, then `merge` what comes back" if issued else
          "sheet: no case needs this sheet now")
    return 0


def _split(args: argparse.Namespace) -> int:
    ws = Workspace.open(args.set)
    report = split(ws, reconcile=args.reconcile)
    plan, _ = ws.plan()
    print(f"split: dev {report.counts['dev']}, test {report.counts['test']}, holdout {report.counts['holdout']} (plan "
          f"{' '.join(f'{plan.splits[name]:g}' for name in SPLITS)}, now "
          f"{' '.join(f'{report.shares[name]:.2f}' for name in SPLITS)}) in {report.clusters} clusters; "
          f"{len(report.moved)} moved")
    return 0


def _sample(args: argparse.Namespace) -> int:
    path, count = sample(Workspace.open(args.set), cell=args.cell, n=args.n, top_up=args.top_up)
    print(f"wrote {count} stubs to cases/{path.name}: fill them in, then `build`")
    return 0


def _build(args: argparse.Namespace) -> int:
    result = build(Workspace.open(args.set))
    for found in sorted(result.problems):
        print(format_problem(found))
    errors = sum(p.severity == "error" for p in result.problems)
    skipped = ", ".join(f"{why} {n}" for why, n in sorted(result.skipped.items())) or "none"
    print(f"build: {len(result.cases)} cases in build/set.jsonl; skipped {skipped}; {errors} errors")
    return 1 if errors else 0


def _list(args: argparse.Namespace) -> int:
    ws = Workspace.open(args.set)
    chosen = select(load_candidates(ws).values(), kind=args.kind, grep=args.grep, tool=args.tool,
                    min_turns=args.min_turns, clean=args.clean, fold=ws.pack.fold)
    if args.sample:
        chosen = sampled(chosen, args.sample, ws.data["seed"])
    pages = max(1, -(-len(chosen) // PAGE_SIZE))
    print(f"candidates {len(chosen)}, page {args.page} of {pages}")
    masker = ws.masker()
    for record in page_of(chosen, args.page):
        print(one_line(record, masker))
    return 0


def _show(args: argparse.Namespace) -> int:
    print(show(Workspace.open(args.set), args.id, part=args.part, most=args.max))
    return 0


def _import(args: argparse.Namespace) -> int:
    ws = Workspace.open(args.set)
    if args.columns:
        masker = ws.masker()
        try:
            table = read_table(args.file.name, args.file.read_bytes(), sheet=args.sheet)
            summary = column_summary(table, masker)
        except ValueError as exc:
            raise Refusal("bad-input", name=args.file.name, problem=masker.mask(str(exc))) from None
        print("column | rows filled | first value (masked)")
        for header, filled, preview in summary:                    # a file with no header row: its first row
            print(f"{masker.mask(header)} | {filled} | {preview}")
        return 0
    report = import_table(ws, args.file, args.map, sheet=args.sheet)
    if report.already:
        print(f"already imported, with the same map: {args.file.name} ({report.source})")
        return 0
    print(f"imported {args.file.name} as {report.source}: {report.rows} questions ({report.duplicates} duplicates "
          f"after folding, {report.empty} rows without a question)")
    print("next: read import.md, then `list --kind question`")
    return 0


def _traces_cap(text: str) -> int:
    value = int(text)
    if not 1 <= value <= MAX_TRACES_CAP:
        raise argparse.ArgumentTypeError(f"between 1 and {MAX_TRACES_CAP}")
    return value


def _mine(args: argparse.Namespace) -> int:
    ws = Workspace.open(args.set)
    report = mine(ws, args.files, max_traces=args.max_traces)
    for name in report.already:
        print(f"already mined, with the same settings: {name}")
    print(f"mined {', '.join(report.added) or 'nothing new'}: {report.traces} traces read; "
          f"candidates/mined.jsonl holds {report.turns} turns in {report.sessions} sessions")
    if report.stopped_at is not None:
        print(f"stopped at {report.stopped_at} traces: raise --max-traces to read the rest")
    print("next: read mine.md, then `list` and `show`")
    return 0


def _init(args: argparse.Namespace) -> int:
    try:
        pack = get_pack(args.pack)
    except KeyError:
        raise Refusal("unknown-pack", pack=args.pack, packs=", ".join(PACKS)) from None
    ws = Workspace.create(args.set, pack=args.pack, label=args.label, seed=args.seed, today=today_for(pack))
    print(f"made {ws.root}: set.json, plan.yaml (replace every TODO), privacy.yaml, cases/ and inputs/")
    print("next: see what your sources hold (`import --columns`), then write plan.yaml")
    return 0


def _check_lists(data: bytes) -> None:
    lists = yaml.safe_load(data.decode("utf-8"))
    if not isinstance(lists, dict) or not all(
            isinstance(name, str) and isinstance(items, list) and all(isinstance(item, str) for item in items)
            for name, items in lists.items()):
        raise ValueError("named lists are a mapping of a name to a list of texts")


def _inputs(args: argparse.Namespace) -> int:
    ws = Workspace.open(args.set)
    data = args.file.read_bytes()
    try:
        if args.kind == "status":
            parse_status(data, ws.pack)
        elif args.kind == "corpus_map":
            parse_corpus_map(data, ws.pack)
        else:
            _check_lists(data)
    except (ValueError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise Refusal("bad-input", name=args.file.name, problem=f"{exc}: fix it and add it again") from None
    target = ws.root / "inputs" / INPUT_FILES[args.kind]
    atomic_write(target, data)
    pinned = {"sha256": sha256_bytes(data), "bytes": len(data), "added": ws.today.isoformat(), "name": args.file.name,
              "path": f"inputs/{INPUT_FILES[args.kind]}"}          # the set's own copy, wherever the set moves
    existing = next((entry for entry in ws.data["sources"] if entry["kind"] == args.kind), None)
    if existing is not None:
        existing.update(pinned)           # a newer table takes the place of the old one, pinned again
    else:
        ws.add_source(target, kind=args.kind, sha256=pinned["sha256"], size=len(data),
                      extra={"name": args.file.name, "path": pinned["path"]})
    ws.save()
    print(f"added {args.file.name} as inputs/{INPUT_FILES[args.kind]}, pinned by its sha256")
    return 0


COMMANDS: dict[str, Callable[[argparse.Namespace], int]] = {"init": _init, "inputs": _inputs, "mine": _mine,
                                                             "import": _import, "list": _list, "show": _show,
                                                             "sample": _sample, "build": _build, "split": _split,
                                                             "sheet": _sheet, "merge": _merge, "check": _check,
                                                             "card": _card, "export": _export}


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_usage(sys.stderr)
        return 2
    try:
        return COMMANDS[args.command](args)
    except Refusal as refusal:
        print(f"error: {refusal}", file=sys.stderr)
    except (TraceFormatError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
    except Exception as exc:              # an engine bug: never exit 1, and its message, which may quote data, stays out
        if os.environ.get("SAI_DEBUG"):
            raise
        print(f"error: sai-evalset {args.command} failed ({type(exc).__name__}): run it again with SAI_DEBUG=1 to see "
              "where, and report it", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
