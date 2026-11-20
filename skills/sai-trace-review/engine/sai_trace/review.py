"""A review folder: what `sai-trace digest` makes of plain trace files, and what every other command reads.

    <folder>/review.json     the review: its label, its audience, the trace files it covers and which of their traces
    <folder>/digest.json     the digest, and digest.md beside it (digest.write)
    <folder>/analysis.yaml   the run's analysis, which `check` holds to the digest
    <folder>/report.html     what `report` renders, with summary.md, summary.json and suggestions.json

review.json is {"label", "audience", "files", "sha256", "select"}: `files` are the trace files' absolute paths, in the
order `digest` was given them, `sha256` each one's SHA-256 as `digest` read it, in that order, and `select` the traces
of theirs the review covers, [stem, n] pairs (the n-th trace of <stem>.json, counted from 1), or null for every trace. A
command reads a trace file only while its bytes are the ones digested (Review.load). A trace's label is its file's
stem, `stem#n` where the file holds several (digest.build), so no two files may share a stem, no stem may end the way a
numbered label does, and none may hold personal data or a credential."""
from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC
from pathlib import Path
from typing import NoReturn

from .calls import outer_generations
from .check import AUTOLINK, EMAIL_AUTOLINK, addresses
from .flags import plural
from .load import NUMBERED, TraceFormatError, load_bytes, load_file, normalize, parse_time, trace_label
from .privacy import find, find_name, mask_name

REVIEW_FILE = "review.json"
AUDIENCE = "customer"                           # whom a review is for: `check` holds the analysis to it
MAX_TRACES = 10
MAX_LABEL = 80
OVERVIEW_LEAD = ("The traces, with when each started (UTC), how long it ran, its model calls and its observations at "
                 "level ERROR and WARNING:")
UNREADABLE = "can't be read, so it can't be digested"     # a trace the list of them can't read, for whatever reason
NUMBERED_STEM = re.compile(r".*#[0-9]+")        # a stem that would read as a numbered label (load.NUMBERED)
# Raw HTML, which markdown renders as it is: a tag or a closing tag, a comment, a declaration or an instruction, whole.
HTML_TAG = re.compile(r"<[A-Za-z/!?][^<>]*>")
SHA256 = re.compile(r"[0-9a-f]{64}")            # a file's SHA-256, as hashlib's hexdigest writes it
LINE_BREAKS = "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"


class ReviewError(ValueError):
    """A trace file, a pick of traces, a label or a review folder refused: the message says what to do instead."""


class TraceChanged(ReviewError):
    """One of a review's trace files no longer holds the bytes `digest` read: the message names it, and what to do."""


@dataclass(frozen=True)
class Review:
    """A review folder, as its review.json describes it."""
    folder: Path                                    # absolute
    label: str
    audience: str
    files: tuple[Path, ...]                         # absolute, in the order digest was given them
    sha256: tuple[str, ...]                         # each file's SHA-256 as digest read it, in the order of `files`
    select: tuple[tuple[str, int], ...] | None      # (stem, n) pairs; None: every trace in the files

    @property
    def id(self) -> str:
        """The folder's name, which names the review in its summary files."""
        return self.folder.name

    def covered(self) -> tuple[Path, ...]:
        """The files that hold the review's traces, in review.json's order: all of them where it covers every trace."""
        if self.select is None:
            return self.files
        stems = {stem for stem, _ in self.select}
        return tuple(path for path in self.files if path.stem in stems)

    def load(self, path: Path) -> list[dict]:
        """The traces in `path`, one of the review's trace files, as load.load_file reads them, from bytes read once and
        held to the SHA-256 review.json keeps for the file: a TraceChanged where they aren't the bytes `digest` read (the
        file was exported again to the same path, say), so that nothing shows or checks a trace that wasn't digested."""
        path = Path(path)
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise TraceFormatError(f"{path.name}: not readable ({exc})") from exc
        if hashlib.sha256(data).hexdigest() != self.sha256[self.files.index(path)]:
            raise TraceChanged(f"{path} changed since it was digested: digest it again into a new folder")
        return load_bytes(data, path.name)


# ---- what digest is given ----------------------------------------------------------------------------------------------

def trace_files(paths: Iterable[str | os.PathLike]) -> list[Path]:
    """Each path, made absolute, in the order given: a file (or a link to one) whose stem no other file shares, which
    doesn't end the way a numbered label does, and which holds no personal data or credential, read as its words
    (privacy.find_name: `_` joins them), as its stem labels its traces, in digest.md and the report. A ReviewError names
    the path it refuses, masked, and why."""
    files: list[Path] = []
    by_stem: dict[str, Path] = {}
    for given in paths:
        path = Path(os.path.abspath(given))
        if not path.exists():
            raise ReviewError(f"no such file: {path}")
        if not path.is_file():
            raise ReviewError(f"not a file: {path}: give trace files, each a Langfuse export")
        if path in files:
            raise ReviewError(f"{path} is given twice")
        held = sorted({kind.replace("_", " ") for kind, _ in find_name(path.stem)})
        if held:
            raise ReviewError(f"{mask_name(str(path))}: its name holds personal data or a credential "
                              f"({', '.join(held)}), and a trace file's name labels its traces: rename the file")
        if NUMBERED_STEM.fullmatch(path.stem):
            raise ReviewError(f"{path}: its name, {path.stem}, ends the way a trace's label does (stem#n is a file's "
                              "n-th trace), so its traces would be misread: rename the file")
        if path.stem in by_stem:
            raise ReviewError(f"{by_stem[path.stem]} and {path} share the name {path.stem}: a trace is labelled by its "
                              "file's name, so rename one of them")
        by_stem[path.stem] = path
        files.append(path)
    return files


def trace_counts(files: Iterable[Path]) -> dict[str, int]:
    """How many traces each file holds, by its stem, as load.load_file reads it: a TraceFormatError names a file that
    isn't a trace export."""
    return {Path(path).stem: len(load_file(path)) for path in files}


def trace_overview(files: Iterable[Path]) -> list[str]:
    """Each trace in the files on a line of its own, by its label, to pick from: when it started (UTC), how long it ran
    (as the digest times it), its model calls (calls.outer_generations: a GENERATION nested in another is the same
    call) and its observations at level ERROR and at WARNING. Counts and times only: nothing of a trace's names, input,
    output or metadata. Read from the traces as loaded, without digesting them: a trace that can't be read is listed
    as one (UNREADABLE), never stopping the list."""
    lines = []
    for path in map(Path, files):
        raws = load_file(path)
        for n, raw in enumerate(raws, 1):
            label = trace_label(path.stem, n, len(raws))
            lines.append(f"  {label}: {_overview(raw, label, path.name)}")
    return lines


def _overview(raw: dict, label: str, name: str) -> str:
    """One trace's line of trace_overview, after its label: the start is its earliest observation's, from which the
    digest times it. Whatever error reading the trace meets, it is listed as one that can't be read, and nothing of it
    is said."""
    try:
        starts = [t for o in raw["observations"] if (t := parse_time(o.get("startTime")))]
        if not starts:
            return "no observation has a start time, so it can't be digested"
        trace = normalize(raw, label, name)
        levels = Counter(node.level for node in trace.nodes)
        return (f"{min(starts).astimezone(UTC):%Y-%m-%dT%H:%M:%SZ} · {trace.total:.2f} s · "
                f"{plural(len(outer_generations(trace)), 'model call')} · {levels['ERROR']} ERROR · "
                f"{levels['WARNING']} WARNING")
    except Exception:                   # any error: the refusal of too many traces lists every one of them
        return UNREADABLE


def trace_labels(counts: Mapping[str, int]) -> list[str]:
    """Every trace's label as digest.build gives it: a file's stem for its only trace, `stem#n` for each of several."""
    return [trace_label(stem, n, count) for stem, count in counts.items() for n in range(1, count + 1)]


def _pair(label: str, counts: Mapping[str, int]) -> tuple[str, int] | None:
    """The trace a label names, as (stem, n): `stem#n`, or a bare `stem` for a one-trace file. None for no trace."""
    if counts.get(label) == 1:
        return label, 1
    numbered = NUMBERED.fullmatch(label)
    if numbered and 1 <= int(numbered.group(2)) <= counts.get(numbered.group(1), 0):
        return numbered.group(1), int(numbered.group(2))
    return None


def select_traces(counts: Mapping[str, int], labels: Sequence[str] | None,
                  files: Iterable[Path] | None = None) -> list[tuple[str, int]] | None:
    """The traces `digest --trace` picks, as (stem, n) pairs in the order given (_pair reads each label), 1 to
    MAX_TRACES of them and none twice. Without labels, None, for every trace, where the files hold at most MAX_TRACES.
    A ReviewError lists the labels to pick from; given the trace `files` (those `counts` counts), the refusal of too
    many traces also lists each one under its first line, with its counts and times (trace_overview)."""
    available = ", ".join(trace_labels(counts))
    if labels is None:
        total = sum(counts.values())
        if total > MAX_TRACES:
            refusal = (f"these files hold {total} traces, and a review covers at most {MAX_TRACES}: pick them with "
                       f"--trace LABEL, once for each, from {available}")
            if files is not None:
                refusal = "\n".join([refusal, OVERVIEW_LEAD, *trace_overview(files)])
            raise ReviewError(refusal)
        return None
    if not labels or len(labels) > MAX_TRACES:
        raise ReviewError(f"--trace is given {len(labels)} times: a review covers 1 to {MAX_TRACES} traces")
    picked: dict[tuple[str, int], str] = {}
    for label in labels:
        pair = _pair(label, counts)
        if pair is None:
            raise ReviewError(f"no trace {label!r} in these files: --trace takes one of {available}")
        if pair in picked:
            first = picked[pair]
            raise ReviewError(f"--trace {label} is given twice" if first == label
                              else f"--trace {label} and --trace {first} name the same trace")
        picked[pair] = label
    return list(picked)


def check_label(text: object, what: str) -> str:
    """`text` as a review's label, trimmed: one line of plain text, at most MAX_LABEL characters, holding no personal
    data or credential, no web address or link (summary.md writes it as it is, where markdown would link one: any
    address check.addresses reads, a link's or an image's `](`, an autolink) and no raw HTML tag (HTML_TAG), which
    markdown renders as it is. `what` names it in a refusal, such as --label."""
    if not isinstance(text, str):
        raise ReviewError(f"{what} must be text")
    label = text.strip()
    if not label:
        raise ReviewError(f"{what} is empty: give the review a label")
    odd = _odd(label)
    if odd is not None:
        raise ReviewError(f"{what} is one line of plain text, and this one holds {odd}")
    if len(label) > MAX_LABEL:
        raise ReviewError(f"{what} is {len(label)} characters long: at most {MAX_LABEL}")
    held = sorted({kind.replace("_", " ") for kind, _ in find(label)})
    if held:
        raise ReviewError(f"{what} holds personal data or a credential ({', '.join(held)}): the summary files carry "
                          "the label, so give one without")
    if _linked(label):
        raise ReviewError(f"{what} holds an address or a link; a label is plain text: leave addresses and links out")
    if HTML_TAG.search(label):
        raise ReviewError(f"{what} holds an HTML tag; a label is plain text: leave tags out")
    return label


def check_review_id(name: object) -> str:
    """The review's id, its folder's name, as the summary files carry it (runId): held to a label's rules on what it
    holds (check_label), but not to its length: one line of plain text, with no personal data or credential (read as a
    file's name is, `_` joining words: privacy.find_name), no address or link, and no HTML tag. A ReviewError says to
    rename the review folder, and repeats no value of it."""
    what, rename = "the review's name (its folder's)", "the summary files carry it, so rename the review folder"
    if not isinstance(name, str) or not name.strip():
        raise ReviewError(f"{what} is empty: rename the review folder")
    odd = _odd(name)
    if odd is not None:
        raise ReviewError(f"{what} holds {odd}: {rename}")
    held = sorted({kind.replace("_", " ") for kind, _ in find_name(name)})
    if held:
        raise ReviewError(f"{what} holds personal data or a credential ({', '.join(held)}): {rename}")
    if _linked(name):
        raise ReviewError(f"{what} holds an address or a link: {rename}")
    if HTML_TAG.search(name):
        raise ReviewError(f"{what} holds an HTML tag: {rename}")
    return name


def _odd(text: str) -> str | None:
    """What keeps `text` from being one line of plain text, named (a line break, a tab, another control or format
    character), or None."""
    odd = next((ch for ch in text if unicodedata.category(ch)[0] == "C" or ch in LINE_BREAKS), None)
    if odd is None:
        return None
    return "a line break" if odd in LINE_BREAKS else "a tab" if odd == "\t" else f"the character U+{ord(odd):04X}"


def _linked(text: str) -> bool:
    """Whether markdown would link something in `text`: an address check.addresses reads (an HTML attribute's
    destination among them), a link's or an image's `](`, or an autolink."""
    return bool(addresses(text) or "](" in text or AUTOLINK.search(text) or EMAIL_AUTOLINK.search(text))


# ---- review.json -------------------------------------------------------------------------------------------------------

def sha256_of(path: str | os.PathLike) -> str:
    """A file's SHA-256, as review.json keeps it for each trace file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_review(folder: str | os.PathLike, files: Sequence[str | os.PathLike],
                 select: Sequence[tuple[str, int]] | None, label: str, sha256: Sequence[str] | None = None) -> Path:
    """Writes review.json in `folder` (made if need be), as `digest` does beside the digest, and returns its path.
    `sha256` is each file's SHA-256, in the order of `files`, as `digest` read it (each file is hashed here where it
    isn't given). It holds what load_review reads back: a ReviewError refuses anything else."""
    folder = Path(os.path.abspath(folder))
    path = folder / REVIEW_FILE
    data = {"label": label, "audience": AUDIENCE, "files": [os.path.abspath(file) for file in files],
            "sha256": [sha256_of(file) for file in files] if sha256 is None else list(sha256),
            "select": None if select is None else [[stem, n] for stem, n in select]}
    data["label"] = _review(data, folder, path).label
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path


def load_review(folder: str | os.PathLike) -> Review:
    """The review in `folder`, from its review.json, held to what `digest` writes there: a ReviewError says what is
    wrong, and what to do. The trace files it lists aren't opened: a command that reads one says so when it's gone, or
    changed since it was digested (Review.load)."""
    folder = Path(os.path.abspath(folder))
    if not folder.is_dir():
        raise ReviewError(f"no review folder {folder}: make one with `sai-trace digest <trace files> --out {folder}`")
    path = folder / REVIEW_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ReviewError(f"{folder} has no {REVIEW_FILE}: digest the traces into it first "
                          f"(`sai-trace digest <trace files> --out {folder}`)") from None
    except (OSError, ValueError) as exc:
        raise ReviewError(f"{path} can't be read: {exc}") from None
    return _review(data, folder, path)


def _review(data: object, folder: Path, path: Path) -> Review:
    def refuse(message: str) -> NoReturn:
        raise ReviewError(f"{path}: {message}")

    if not isinstance(data, dict):
        refuse("not a review: a JSON object was expected")
    try:
        label = check_label(data.get("label"), "the label")
    except ReviewError as exc:
        refuse(str(exc))
    audience = data.get("audience")
    if not isinstance(audience, str) or not audience:
        refuse("the audience must be text, such as customer")
    listed = data.get("files")
    if not isinstance(listed, list) or not listed or not all(isinstance(f, str) and os.path.isabs(f) for f in listed):
        refuse("files must list the trace files' absolute paths")
    files = tuple(Path(file) for file in listed)
    stems = [file.stem for file in files]
    if len(set(stems)) != len(stems) or any(NUMBERED_STEM.fullmatch(stem) for stem in stems):
        refuse("each trace file needs a name of its own that doesn't end like a trace's label (stem#n)")
    if any(find_name(stem) for stem in stems):
        refuse("a trace file's name holds personal data or a credential, and it labels the file's traces: rename the "
               "file, and digest the traces again into a new folder")
    hashes = data.get("sha256")
    if (not isinstance(hashes, list) or len(hashes) != len(files)
            or not all(isinstance(sha, str) and SHA256.fullmatch(sha) for sha in hashes)):
        refuse("sha256 must give each trace file's SHA-256 as `digest` read it, in the order of files: digest the "
               "traces again into a new folder")
    return Review(folder=folder, label=label, audience=audience, files=files, sha256=tuple(hashes),
                  select=_select(data.get("select"), stems, refuse))


def _select(value: object, stems: list[str], refuse) -> tuple[tuple[str, int], ...] | None:
    """review.json's `select`: null, or 1 to MAX_TRACES [stem, n] pairs of the listed files, none twice."""
    if value is None:
        return None
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_TRACES:
        refuse(f"select must be null (every trace) or 1 to {MAX_TRACES} [stem, n] pairs")
    pairs: list[tuple[str, int]] = []
    for item in value:
        if (not isinstance(item, list) or len(item) != 2 or not isinstance(item[0], str) or item[0] not in stems
                or not isinstance(item[1], int) or isinstance(item[1], bool) or item[1] < 1):
            refuse(f"select names {item!r}: a pair is [the stem of a listed file, n counted from 1]")
        pair = (item[0], item[1])
        if pair in pairs:
            refuse(f"select names [{item[0]!r}, {item[1]}] twice")
        pairs.append(pair)
    return tuple(pairs)
