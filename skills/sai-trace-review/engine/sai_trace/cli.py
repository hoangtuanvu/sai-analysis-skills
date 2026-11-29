"""The command line, on plain trace files (Langfuse exports):

    sai-trace digest <trace files…> --out <review folder> [--trace LABEL …] [--label TEXT] [--tokenizer auto|o200k|chars]
    sai-trace show <review folder> <observation id or a unique 6+ character prefix> [--trace LABEL] [--field F]
                   [--path P] [--max N]
    sai-trace check <review folder>
    sai-trace report <review folder> [--pdf]
    sai-trace practices [--surface XX] [--judgment] [--review <review folder>]
    sai-trace stacks [--problem WORD …]
    sai-trace compass-input <trace files…> --out <bundle folder> --endpoint-cleared [--trace LABEL …] [--exclude LABEL …]
                            [--ethos FILE] [--hide NAME …] [--hide-file FILE] [--check]

`digest` makes the review folder (review.py: review.json beside digest.json and digest.md) from the trace files it is
given: every trace in them, or the ones --trace picks, ten at most. show, check and report read that folder, and so
does practices with --review. practices lists the best-practice rulebook a review checks the harness against, and stacks
the NVIDIA stack catalog it weighs for every recommendation. A review here is for the customer (review.AUDIENCE): check
holds the analysis to that audience.

`compass-input` is for many traces, past a review's ten: it makes the same exports into input for NeMo Compass (a bundle:
traces.jsonl masked by field, compass.yaml, manifest.json; compass_input.py says what is in it) and only on
--endpoint-cleared: masking is a second line of defence, and the control is an endpoint cleared for these traces unmasked.
With --check it has Compass's own loaders read the bundle in an isolated environment (compass_check.py). Exit codes: 0 ok,
1 check errors, 2 usage, format or path errors, a refusal of the gate, a build with no --endpoint-cleared (and a --check
that can't run, with no uv or no network), with the message on stderr."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .check import check
from .compass_check import check_bundle
from .compass_input import ENDPOINT_RULE, NOT_COVERED, BuildOptions, read_hide_file
from .compass_input import build as build_bundle
from .digest import build, judged_notes, write
from .flags import plural
from .load import TraceFormatError
from .practices import SURFACES, load_rulebook, snapshot
from .report import render, to_pdf
from .review import (
    AUDIENCE,
    MAX_LABEL,
    MAX_TRACES,
    ReviewError,
    check_label,
    load_review,
    select_traces,
    sha256_of,
    trace_counts,
    trace_files,
    write_review,
)
from .revisions import key_of_label
from .show import FIELDS, narrowed, show
from .stacks import Retired, Stack, load_catalog
from .tokens import CHOICES


class _Parser(argparse.ArgumentParser):
    """A parser that takes a long option whole. argparse takes any unambiguous prefix of one, so `compass-input ... --endpoint-c`
    would be `--endpoint-cleared`, the user's word that the endpoint is cleared, and a rule that asks for it by name would never
    see it: a flag that stands for a person is written out. `allow_abbrev` is not inherited by a subparser, but the class is
    (`add_subparsers` makes each subparser of its parent's class), so no command is left out."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **{**kwargs, "allow_abbrev": False})


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="sai-trace",
                     description="Digest an agent's trace files (Langfuse exports) into a review "
                                 "folder, check an analysis against the digest, render a report.")
    sub = parser.add_subparsers(dest="command", required=True)
    digest = sub.add_parser("digest", help="trace files → a review folder: review.json, digest.json and digest.md")
    digest.add_argument("files", nargs="+", type=Path, metavar="TRACE_FILE",
                        help="a Langfuse trace export (JSON); its traces are labelled by its name: stem, or stem#n "
                             "where it holds several")
    digest.add_argument("--out", type=Path, required=True, metavar="FOLDER",
                        help="the review folder, made if missing; one that holds an analysis.yaml is refused")
    digest.add_argument("--trace", action="append", metavar="LABEL",
                        help=f"a trace the review covers, by its label; once for each, at most {MAX_TRACES}. "
                             f"Without it, every trace in the files, if they hold at most {MAX_TRACES}")
    digest.add_argument("--label", metavar="TEXT",
                        help=f"the review's label in its summary: one line, at most {MAX_LABEL} characters "
                             "(default: the folder's name)")
    digest.add_argument("--tokenizer", choices=CHOICES, default="auto",
                        help="auto: o200k only if already cached, else a character estimate; o200k may download")
    shown = sub.add_parser("show", help="one observation's field, masked and cut, from the review's traces")
    shown.add_argument("review", type=Path, metavar="FOLDER", help="the review folder")
    shown.add_argument("observation", help="an observation id, or a unique prefix of 6+ characters")
    shown.add_argument("--trace", metavar="LABEL",
                       help="read it from this trace only, by its label as digest.md writes it (stem, or stem#n): for "
                            "an id that is in more than one of the review's traces, or to narrow a prefix")
    shown.add_argument("--field", choices=FIELDS, default="input")
    shown.add_argument("--path", help="a path inside the field, e.g. messages.3.content")
    shown.add_argument("--max", type=int, default=4000, help="characters to print")
    checked = sub.add_parser("check", help="check the review's analysis.yaml against its digest")
    checked.add_argument("review", type=Path, metavar="FOLDER", help="the review folder")
    report = sub.add_parser("report", help="render report.html, summary.md, summary.json and suggestions.json from a "
                                           "checked analysis (and report.pdf with --pdf)")
    report.add_argument("review", type=Path, metavar="FOLDER", help="the review folder")
    report.add_argument("--pdf", action="store_true",
                        help="also print report.pdf with headless Chrome (SAI_CHROME names the browser to use)")
    rules = sub.add_parser("practices", help="the best-practice rulebook: id | kind | scope | title | practice, then "
                                             "each source's publisher, title and URL")
    rules.add_argument("--surface", type=str.upper, choices=list(SURFACES),
                       help="only this surface's rules: " + ", ".join(f"{k} {v.lower()}" for k, v in SURFACES.items()))
    rules.add_argument("--judgment", action="store_true",
                       help="only the rules the review run judges, each with how to judge it")
    rules.add_argument("--review", type=Path, metavar="FOLDER",
                       help="a review folder: the rulebook its digest keeps, and under each judged rule the candidates "
                            "the digest lists for it")
    catalog = sub.add_parser("stacks", help="the NVIDIA stack catalog: id | maturity | owner | name, then what each "
                                            "is, its fits, what it doesn't fit and its sources")
    catalog.add_argument("--problem", nargs="+", metavar="WORD",
                         help="only the stacks that fit these words, and the retired products they name: every word "
                              "is somewhere in a stack, in its id, name or what or in its fits (problem, signal or "
                              "how), not all in one fit")
    compass = sub.add_parser(
        "compass-input", help="trace files → masked input for NeMo Compass: a folder with traces.jsonl, compass.yaml and "
                              "manifest.json (needs --endpoint-cleared)",
        description="Masks Langfuse trace exports for NeMo Compass, as far as the engine can. Masking is a second line of "
                    "defence, not the control: the control is that the endpoint Compass runs against is one your "
                    "organisation has cleared for these traces UNMASKED. Masking does not cover " + NOT_COVERED + ". A "
                    "bundle is built only with --endpoint-cleared.")
    compass.add_argument("files", nargs="*", type=Path, metavar="TRACE_FILE",
                         help="a Langfuse trace export (JSON, or JSONL with a trace a line); with --check and no file, "
                              "the bundle already in --out is checked")
    compass.add_argument("--out", type=Path, required=True, metavar="FOLDER",
                         help="the bundle's folder: new or empty, and one git would not track (it holds the traces' "
                              "masked text)")
    compass.add_argument("--trace", action="append", metavar="LABEL",
                         help="a trace to bundle, by its label as digest.md writes it (stem, or stem#n); once for each. "
                              "Without it, every trace in the files, with no limit of ten")
    compass.add_argument("--exclude", action="append", metavar="LABEL",
                         help="a trace to leave out, by its label as digest.md writes it (stem, or stem#n); once for each, "
                              "after --trace picks: for the traces the gate refused, and a bundle without them")
    compass.add_argument("--ethos", type=Path, metavar="FILE",
                         help="the agent's ETHOS file, copied into the bundle as ETHOS.md (masked) for Compass's ETHOS "
                              "divergence")
    compass.add_argument("--hide", action="append", metavar="NAME",
                         help="a name to mask wherever a string is, as a whole word in any case, with or without "
                              "accents; once for each, at least 2 characters (a name can't be found by its shape). The "
                              "names stay in the shell's history and the process list: prefer --hide-file")
    compass.add_argument("--hide-file", type=Path, metavar="FILE", dest="hide_file",
                         help="names to hide, one a line (blank lines and lines starting with # are skipped); keep the "
                              "file outside the bundle and the repository. Preferred to --hide: no name is left in the "
                              "shell's history")
    compass.add_argument("--endpoint-cleared", action="store_true", dest="endpoint_cleared",
                         help="your word that the model endpoint Compass will run against is cleared by your organisation "
                              "for these traces UNMASKED: masking is not the control. Give it only when that is so; a "
                              "bundle is not built without it. Not needed to --check a bundle already made")
    compass.add_argument("--check", action="store_true",
                         help="have NeMo Compass's own loaders read the bundle, in an isolated environment (uv, and the "
                              "network the first time), and hold what they read to the manifest: exit 1 on an error, "
                              "exit 2 where uv or the network is missing")
    return parser


def _compass_input(args: argparse.Namespace) -> int:
    """Makes the bundle (every check passes before anything is written) and says what it holds, and with --check has
    Compass read it. With no file, --check alone checks the bundle already in --out, and refuses a flag that only
    shapes a new one (it would be ignored, and a --hide the user trusted would mask nothing)."""
    files, out, check = args.files, args.out, args.check
    if not files:
        if not check:
            raise ReviewError("give the trace files (Langfuse exports) to make a bundle from, or --check to check the "
                              "bundle already in --out")
        shaping = [flag for flag, given in (("--trace", args.trace), ("--exclude", args.exclude), ("--ethos", args.ethos),
                                            ("--hide", args.hide), ("--hide-file", args.hide_file)) if given]
        if shaping:
            raise ReviewError(f"{' and '.join(shaping)} only shape a bundle that is being built, and --check alone checks "
                              "the one already in --out: give the trace files to build a bundle, or leave "
                              f"{'it' if len(shaping) == 1 else 'them'} out")
        return _compass_check(out)
    if not args.endpoint_cleared:
        raise ReviewError(ENDPOINT_RULE)
    names = [*(args.hide or []), *(read_hide_file(args.hide_file) if args.hide_file is not None else [])]
    bundle = build_bundle(files, out, BuildOptions(picked=args.trace, excluded=args.exclude, hide=names, ethos=args.ethos,
                                                         endpoint_cleared=True))
    m = bundle.manifest
    print(f"compass-input: {plural(m['traces'], 'trace')} in {plural(m['conversations'], 'conversation')} → {bundle.path}")
    ids = m["ids_pseudonymized"]
    print("masked: " + ", ".join(f"{kind} ×{n}" for kind, n in m["masking"].items())
          + f"; ids pseudonymized: {plural(ids['session'], 'session')}, {plural(ids['user'], 'user')}, "
            f"{plural(ids['id'], 'other id')}")
    print("completed: " + (", ".join(f"{field} ×{n}" for field, n in m["completed"].items())
                            or "nothing (the export had every field Compass reads)"))
    if "ethos" in m:
        print("ethos: copied as ETHOS.md, masked: " + ", ".join(f"{kind} ×{n}" for kind, n in m["ethos"]["masked"].items()))
    for warning in bundle.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    print(f"next: cd {shlex.quote(str(bundle.path))}, replace model and api_base in compass.yaml with the ones your "
          "organisation's policy allows for this data (they fail closed until you do, and compass.yaml says why), set "
          "COMPASS_API_KEY, and run `compass --config compass.yaml`")
    return _compass_check(bundle.path, said=bundle.warnings) if check else 0


def _compass_check(folder: Path, said: list[str] | None = None) -> int:
    """The bundle in `folder` read by Compass's own loaders and held to its manifest, as `check` prints its problems:
    errors and warnings, then how many of each. A check that can't run (no uv, no network, a package whose hash is not
    the lock's) or whose validator crashed is a refusal, exit 2, with its own message. A warning already `said` (by the
    build, just before) is counted but not printed again."""
    result = check_bundle(folder)
    if result.status in ("unavailable", "crashed"):
        raise ReviewError(result.message)
    report = result.report or {}
    for message in result.errors:
        print(f"error: {message}")
    for message in result.warnings:
        if message not in (said or ()):
            print(f"warning: {message}")
    if result.status == "ok":
        print(f"check: Compass {report['compass']} reads {plural(report['conversations'], 'conversation')} from "
              f"{plural(report['records'], 'trace')} ({plural(report['observations'], 'observation')}, "
              f"{plural(report['tool_definitions'], 'tool definition')})")
    print(f"check: {len(result.errors)} errors, {len(result.warnings)} warnings")
    return 1 if result.errors else 0


def _check(run: Path) -> int:
    problems = check(run, None, audience=AUDIENCE, workloads=None, people=None)
    for problem in sorted(problems, key=lambda p: p.level != "error"):
        print(f"{problem.level:7} {problem.where}: {problem.message}")
    errors = sum(p.level == "error" for p in problems)
    print(f"check: {errors} errors, {len(problems) - errors} warnings")
    return 1 if errors else 0


def _report(folder: Path, pdf: bool) -> int:
    review = load_review(folder)
    if _check(review.folder):
        return 1
    html = render(review.folder, None, None, review_id=review.id, batch_label=review.label, audience=AUDIENCE,
                  workloads=None, people=None, report_link=None)
    print(f"report: {html}")
    if pdf:
        printed = to_pdf(html)
        if printed:
            print(f"pdf: {printed}")
        else:
            print("PDF skipped: no Chrome here (set SAI_CHROME) or Chrome failed; print the HTML from a browser",
                  file=sys.stderr)
    return 0


def _digest(paths: list[Path], out: Path, picked: list[str] | None, label: str | None, tokenizer: str) -> int:
    """Digests the traces of `paths`, every one or the ones `picked` names, into the review folder `out`, and writes its
    review.json. Everything is checked before anything is written."""
    out = Path(os.path.abspath(out))
    if out.exists() and not out.is_dir():
        raise ReviewError(f"--out {out} is a file: give a folder for the review")
    if (out / "analysis.yaml").exists():
        raise ReviewError(f"{out} already holds an analysis.yaml, written against the digest there: digest into a new "
                          "folder (--out), and write the analysis against that digest")
    if label is not None:
        name = check_label(label, "--label")
    else:
        try:
            name = check_label(out.name, f"the folder's name, {out.name!r},")
        except ReviewError as exc:
            raise ReviewError(f"{exc} (it labels the review where --label isn't given: give --label)") from None
    files = trace_files(paths)
    select = select_traces(trace_counts(files), picked, files)
    digest = build(files, tokenizer, select=select)
    hashes = [sha256_of(path) for path in files]
    _as_digested(digest, files, hashes)
    write(digest, out)
    write_review(out, files, select, name, hashes)
    flags = digest["aggregate"]["flags"]
    print(f"digest: {plural(len(digest['traces']), 'trace')} → {out / 'digest.md'} and digest.json "
          f"(tokenizer: {digest['tokenizer']})")
    print("flags: " + (", ".join(f"{code} ×{n}" for code, n in sorted(flags.items())) or "none"))
    statuses = Counter(result["status"] for result in digest["practices"]["results"])
    print(f"best practice (rulebook {digest['practices']['version']}): {plural(statuses['gap'], 'gap')}, "
          f"{statuses['met']} met, {statuses['not-seen']} not seen")
    return 0


def _as_digested(digest: dict, files: list[Path], hashes: list[str]) -> None:
    """Each digested trace's file still holds the bytes it was digested from (the SHA-256 the digest keeps of each
    trace's file), so that the hashes review.json keeps are of those bytes: a ReviewError names a file exported again
    while it was digested."""
    by_stem = dict(zip((path.stem for path in files), zip(files, hashes, strict=True), strict=True))
    for trace in digest["traces"]:
        path, sha = by_stem[key_of_label(trace["label"])[0]]
        if trace["sha256"] != sha:
            raise ReviewError(f"{path} changed while it was digested: digest it again")


def _show(folder: Path, observation: str, field: str, path: str | None, most: int, trace: str | None = None) -> int:
    """One observation of the review's traces, as show.show prints it, from the files review.json lists, each read
    only while it holds the bytes digested (review.Review.load); in the trace labelled `trace` only, where given. A file
    that is gone is refused only where show would read it (show.narrowed): one that can't hold the trace asked for is
    never read."""
    review = load_review(folder)
    files = list(review.covered())
    select = None if review.select is None else list(review.select)
    gone = [file for file in narrowed(files, select, trace) if not file.is_file()]
    if gone:
        raise ReviewError(f"{gone[0]} isn't there any more: review.json lists it among the review's trace files; put "
                          "it back, or digest the traces again into a new folder")
    print(show(files, observation, field, path, most, select, load=review.load, trace=trace))
    return 0


def _review_digest(folder: Path) -> dict:
    """The digest in the review folder `folder`."""
    path = Path(folder) / "digest.json"
    try:
        digest = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"{folder} has no digest yet: run digest first") from None
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path} can't be read: {exc}") from None
    if not isinstance(digest, dict):
        raise ValueError(f"{path} isn't a digest")
    return digest


def _practices(surface: str | None, judgment: bool, digest: dict | None = None) -> int:
    """Each rule with its scope, then each source on a line, publisher, title and URL (the addresses a review may link
    besides NVIDIA's documentation): never a quote, which may need re-reading.
    With `judgment`, only the rules the run judges, each with how to judge it (its observe: where a trace shows it).
    With a review's `digest`, the rules are the rulebook that digest keeps, the version check holds the review to, and
    under each judged rule is what digest.md says of it: that no trace shows its platform, or the candidates the engine
    lists for it, one a line."""
    if digest is None:
        rules, traces = snapshot(load_rulebook())["rules"], None
    else:
        kept = digest.get("practices")
        if not isinstance(kept, dict) or not isinstance(kept.get("rules"), list):
            raise ValueError("this review's digest predates the best-practice checks: there are no rules to judge, "
                             "so its analysis has no practices block")
        rules, traces = kept["rules"], digest.get("traces") or []
    for rule in rules:
        if (surface and rule["surface"] != surface) or (judgment and rule["kind"] == "mechanical"):
            continue
        print(f"{rule['id']} | {rule['kind']} | {rule['scope']} | {rule['title']} | {rule['practice']}")
        for line in dict.fromkeys(f"    {source['publisher']}, {source['title']}, {source['url']}"
                                  for source in rule["sources"]):
            print(line)
        if judgment:
            print(f"    how to judge: {rule['observe']}")
        if traces is None or rule["kind"] == "mechanical":
            continue
        absent, found = judged_notes(rule, traces)
        if absent:
            print(f"    not in these traces: {absent}")
        elif found is not None:
            print("\n".join(f"    candidate: {line}" for line in found) if found
                  else "    candidates: none in these traces")
    return 0


def _said(words: list[str], *texts: str) -> bool:
    haystack = " ".join(texts).lower()
    return all(word in haystack for word in words)


def _fits(entry: Stack, words: list[str], problems: Mapping[str, str]) -> bool:
    """An entry fits `words` when every one is somewhere in it: in its id, name or what, or in any of its fits' problem
    (its id and its label, which the catalog's `problems` gives), signal or how. The words needn't share a fit:
    "retrieval latency" finds a stack whose retrieval and whose latency come from different fits."""
    return _said(words, entry.id, entry.name, entry.what, *(
        text for fit in entry.fits for text in (fit.problem, problems[fit.problem], fit.signal, fit.how)))


def _named(item: Retired, words: list[str]) -> bool:
    return _said(words, item.id, item.name, item.note)


def _use(ids: tuple[str, ...]) -> str:
    """What a retired product's row says to do: use these, or that NVIDIA names no replacement."""
    if not ids:
        return "no replacement named"
    return "use " + (ids[0] if len(ids) == 1 else f"{', '.join(ids[:-1])} or {ids[-1]}")


def _stacks(problem: list[str] | None) -> int:
    """The NVIDIA stack catalog the package ships. Each entry is a row, id | maturity | owner | name, with under it, one
    to a line: what it is, its documentation page, each fit (the problem, the signal in a trace that points to it, how
    it helps), what it doesn't fit, and its sources as `practices` lists a rule's. Then each retired product, with what
    to use instead, if NVIDIA names anything. With `problem`, only the entries that fit those words, each whole, and the
    retired products the words name."""
    catalog = load_catalog()
    words = " ".join(problem or []).lower().split()
    entries = [entry for entry in catalog.entries if not words or _fits(entry, words, catalog.problems)]
    gone = [item for item in catalog.retired if not words or _named(item, words)]
    head = f"NVIDIA stack catalog {catalog.version} (sources reviewed {catalog.reviewed}): "
    if words:
        print(f"{head}{len(entries)} of {plural(len(catalog.entries), 'stack')} fit \"{' '.join(words)}\""
              + (f", and {plural(len(gone), 'retired product')} it names" if gone else ""))
    else:
        print(f"{head}{plural(len(catalog.entries), 'stack')} and {plural(len(catalog.retired), 'retired product')}")
    print("A signal is our own heuristic over the digest, not NVIDIA's words: judge it against the trace's own "
          "numbers. Maturity is NVIDIA's own label; unlabeled means none was found.")
    if not entries and not gone:
        print(f"no stack fits \"{' '.join(words)}\": try other words, or a problem: {', '.join(catalog.problems)}")
    for entry in entries:
        print(f"{entry.id} | {entry.maturity} | {entry.owner} | {entry.name}")
        if entry.component_of:
            print(f"    component of: {entry.component_of}")
        print(f"    what: {entry.what}")
        print(f"    doc: {entry.doc}")
        for fit in entry.fits:
            print(f"    fit: {catalog.problems[fit.problem]} ({fit.problem})")
            print(f"        signal: {fit.signal}")
            print(f"        how: {fit.how}")
        for line in entry.not_for:
            print(f"    not for: {line}")
        for source in entry.sources:
            print(f"    source: {source.publisher}, {source.title}, {source.url}")
    for item in gone:
        print(f"{item.id} | retired | {_use(item.replaced_by)} | {item.name}")
        print(f"    {item.note}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "stacks":
            return _stacks(args.problem)
        if args.command == "practices":
            return _practices(args.surface, args.judgment, None if args.review is None else _review_digest(args.review))
        if args.command == "compass-input":
            return _compass_input(args)
        if args.command == "digest":
            return _digest(args.files, args.out, args.trace, args.label, args.tokenizer)
        if args.command == "check":
            return _check(load_review(args.review).folder)
        if args.command == "report":
            return _report(args.review, args.pdf)
        return _show(args.review, args.observation, args.field, args.path, args.max, args.trace)
    except KeyError as exc:
        print(f"error: {exc.args[0] if exc.args else exc}", file=sys.stderr)
    except (TraceFormatError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
