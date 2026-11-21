"""The sai-evalset command line: prepare, check and document an agent's evaluation set.

Each subcommand is one step of the sai-eval-set skill, and SKILL.md says when to run which. Exit codes: 0 done, 1 `check`
found errors, 2 a usage, format or refusal error (stderr says what to do instead).
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import sys
from collections.abc import Callable
from pathlib import Path

import yaml

from . import __version__
from .candidates import load_candidates, one_line, page_of, sampled, select, show
from .limits import MAX_TRACES_CAP, MAX_TRACES_DEFAULT, PAGE_SIZE, SHOW_MAX
from .load import TraceFormatError
from .build import build
from .card import card
from .check import check
from .imports import FIELDS, import_table
from .mine import mine
from .packs import PACKS, Pack, RefError, get_pack
from .rules import format_problem
from .sample import sample
from .tables import column_summary, read_table
from .refusals import Refusal
from .status import parse_status
from .workspace import Workspace, atomic_write, sha256_bytes, today_for

INPUT_FILES = {"status": "status.csv", "corpus_map": "corpus_map.csv", "lists": "lists.yaml"}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sai-evalset", description=(__doc__ or "").splitlines()[0])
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
    shown.add_argument("--max", type=int, default=SHOW_MAX, help=f"cut what is printed here (default {SHOW_MAX})")
    sampler = sub.add_parser("sample", help="draw case stubs for one of the plan's targets into cases/sampled-<target>.yaml")
    sampler.add_argument("set", type=Path)
    sampler.add_argument("--cell", required=True, help="the target's id in plan.yaml")
    sampler.add_argument("--n", type=int, help="how many (the target's count less those drafted, by default)")
    builder = sub.add_parser("build", help="compile cases/*.yaml into build/set.jsonl, reporting every problem")
    builder.add_argument("set", type=Path)
    checker = sub.add_parser("check", help="the gate: build, every rule, coverage against the plan, and what is owed")
    checker.add_argument("set", type=Path)
    carded = sub.add_parser("card", help="the dataset card, card.md and card.json, stating the gate")
    carded.add_argument("set", type=Path)
    return parser


def _card(args: argparse.Namespace) -> int:
    ws = Workspace.open(args.set)
    markdown, _ = card(ws, today=ws.today)
    print(f"wrote {markdown.name} and card.json: read them before you share the set")
    return 0


def _check(args: argparse.Namespace) -> int:
    ws = Workspace.open(args.set)
    result = check(ws, today=ws.today)
    for found in result.problems:
        print(format_problem(found))
    if result.coverage:
        print("\ntarget | facet | kind | split | min | target | drafted | eligible | needs")
        for row in result.coverage:
            print(f"{row['target']} | {row['facet'] or '-'} | {row['kind']} | {row['split']} | {row['min']} | "
                  f"{row['target_n']} | {row['drafted']} | {row['eligible']} | {row['required_n']}")
    if result.owed:
        print("\nOwed:")
        for line in result.owed:
            print(f"- {line}")
    print(f"\ncheck: {result.errors} errors, {result.warnings} warnings")
    return 1 if result.errors else 0


def _sample(args: argparse.Namespace) -> int:
    path, count = sample(Workspace.open(args.set), cell=args.cell, n=args.n)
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


def _check_corpus_map(data: bytes, pack: Pack) -> None:
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    if not {"ref", "corpus_id"} <= set(reader.fieldnames or []):
        raise ValueError("a corpus map has the columns ref and corpus_id")
    for n, row in enumerate(reader, start=2):
        try:
            pack.parse_ref((row.get("ref") or "").strip())
        except RefError as exc:
            raise ValueError(f"row {n}: {exc}") from None
        if not (row.get("corpus_id") or "").strip():
            raise ValueError(f"row {n}: corpus_id is empty")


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
            _check_corpus_map(data, ws.pack)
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
                                                             "sample": _sample, "build": _build, "check": _check,
                                                             "card": _card}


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
