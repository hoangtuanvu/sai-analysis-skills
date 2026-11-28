"""What a candidate must not copy: the content of the tasks it will be measured on.

A change must help tasks the agent has never seen, so nothing specific to a task may go into the agent. The protected strings
are, for every task of every split:
- the task's id, and the ids and case ids the suite lists (4 characters or more);
- the strings among the values of tests/expected.json (8 characters or more; one of 8 words or more is protected as
  8-word shingles, like an instruction);
- the 8-word shingles of instruction.md, except those that most tasks share (boilerplate that the agent may repeat).

Text is compared as words (letters and digits), NFC-normalised and case-folded, so a copy that wraps lines, changes case or
composes its accents differently is still found. A hit names its kind, task, split and line, and never the text it matched:
a report of hits may reach an experimenter who must not see the test or holdout tasks.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import html
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from .refusals import Refusal, readable
from .rules import Rules
from .tasks import expected_strings, read_instruction, solution_texts, task_ids

KIND_ID = "task-id"
KIND_EXPECTED = "expected-value"
KIND_INSTRUCTION = "instruction-text"
KIND_SOLUTION = "solution-text"
SHINGLE = 8
MIN_ID_CHARS = 4
MIN_EXPECTED_CHARS = 8
COMMON_SHARE = 0.5
COMMON_MIN_TASKS = 3
HIDDEN_SPLITS = frozenset({"test", "holdout"})           # what an experimenter must not see; dev tasks are shown to it
ID_KEYS = ("id", "task", "task_id", "task_dir", "task_name", "case", "case_id")
WORD = re.compile(r"[^\W_]+")                          # letters and digits: an underscore is a separator, as a hyphen is
BASE64 = re.compile(r"[A-Za-z0-9+/_-]{16,}={0,2}")
ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})|\\x([0-9a-fA-F]{2})")
MAX_DECODED = 20                                        # base64 candidates tried in a line
SEPARATOR = "\x00"                                      # between a text and what it decodes to: never part of a protected string


def _split_words(text: str) -> str:
    """Spaces at the joins of snake_case, camelCase and letters and digits: refundWithin14Days is refund Within 14 Days."""
    out: list[str] = []
    for char in text:
        if out:
            before = out[-1]
            if (before.islower() and char.isupper()) or (before.isalpha() and char.isdigit()) or (before.isdigit() and char.isalpha()):
                out.append(" ")
        out.append(char)
    return "".join(out)


def tokens(text: str) -> list[str]:
    """The words of a text: runs of letters and digits, NFKC-normalised (fullwidth letters and ligatures become the letters), with
    format characters (zero-width and bidi marks, soft hyphens) removed, split where snake_case, camelCase or digits join, and
    case-folded, so the same words written another way are the same words."""
    text = "".join(char for char in unicodedata.normalize("NFKC", text) if unicodedata.category(char) != "Cf")
    return WORD.findall(_split_words(text).casefold())


def decoded(line: str) -> list[str]:
    """What a line says once its encodings are undone, where it changes: a `\\uXXXX` or `\\xXX` escape, an HTML entity, and each
    run that looks like base64 (standard or URL-safe) and decodes to UTF-8 text. A candidate may write a held-back text this way;
    other transforms (ROT13, hex, compression, a translation, a paraphrase) are not tried."""
    found = []
    unescaped = ESCAPE.sub(lambda m: chr(int(m.group(1) or m.group(2), 16)), line)
    unescaped = html.unescape(unescaped)
    if unescaped != line:
        found.append(unescaped)
    for blob in BASE64.findall(line)[:MAX_DECODED]:
        padded = blob.rstrip("=").replace("-", "+").replace("_", "/")
        try:
            raw = base64.b64decode(padded + "=" * (-len(padded) % 4), validate=True)
            text = raw.decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
        if len(text) >= 8 and sum(char.isprintable() or char in "\n\t" for char in text) >= 0.95 * len(text):
            found.append(text)
    return found


def _digest(words: Sequence[str]) -> int:
    return int.from_bytes(hashlib.blake2b("\x1f".join(words).encode("utf-8"), digest_size=8).digest(), "big")


class Source(NamedTuple):
    kind: str
    task: str
    split: str | None


@dataclass(frozen=True)
class Hit:
    """A protected string found: what kind, in which task of which split, on which line (0: in a file's name)."""
    kind: str
    task: str
    split: str | None
    line: int


class _Match(NamedTuple):
    key: tuple
    source: Source
    first: int
    last: int


class Protected:
    """The protected strings of a run, and the means to find them in text."""

    def __init__(self) -> None:
        self._phrases: dict[tuple[str, ...], set[Source]] = {}
        self._shingles: dict[int, set[Source]] = {}
        self._lengths: list[int] = []
        self.stats = {"ids": 0, "ids_skipped": 0, "expected": 0, "expected_skipped": 0, "expected_shared": 0, "shingles": 0,
                      "shingles_common": 0}

    # building

    def _add_phrase(self, words: tuple[str, ...], source: Source) -> bool:
        sources = self._phrases.setdefault(words, set())
        if source in sources:
            return False
        sources.add(source)
        if len(words) not in self._lengths:
            self._lengths = sorted([*self._lengths, len(words)])
        return True

    def add_id(self, ident: str, task: str, split: str | None) -> None:
        words = tuple(tokens(ident))
        if len(ident.strip()) < MIN_ID_CHARS or not words:
            self.stats["ids_skipped"] += 1
        elif self._add_phrase(words, Source(KIND_ID, task, split)):
            self.stats["ids"] += 1

    def add_expected(self, text: str, task: str, split: str | None) -> None:
        words = tokens(text)
        source = Source(KIND_EXPECTED, task, split)
        if len(words) >= SHINGLE:                                  # a long answer is protected like an instruction
            for start in range(len(words) - SHINGLE + 1):
                self._shingles.setdefault(_digest(words[start:start + SHINGLE]), set()).add(source)
            self.stats["expected"] += 1
        elif len(text.strip()) < MIN_EXPECTED_CHARS or not words:
            self.stats["expected_skipped"] += 1
        elif self._add_phrase(tuple(words), source):
            self.stats["expected"] += 1

    def add_instruction_shingles(self, digests: Mapping[int, list[tuple[str, str]]], common_at: int, kind: str = KIND_INSTRUCTION) -> None:
        """The shingles of the instructions (or, with `kind`, of the solutions), except those that `common_at` tasks or more share."""
        for digest, owners in digests.items():
            if len(owners) >= common_at:
                self.stats["shingles_common"] += 1
                continue
            self.stats["shingles"] += 1
            self._shingles.setdefault(digest, set()).update(Source(kind, task, split) for task, split in owners)

    # finding

    def _matches(self, lines: Sequence[str]) -> tuple[list[_Match], list[int]]:
        words: list[str] = []
        numbers: list[int] = []
        for number, line in enumerate(lines, 1):
            for word in tokens(line):
                words.append(word)
                numbers.append(number)
        for number, line in enumerate(lines, 1):             # what the lines say once decoded, each apart: no run crosses from one to another
            for text in decoded(line):
                words.append(SEPARATOR)
                numbers.append(number)
                for word in tokens(text):
                    words.append(word)
                    numbers.append(number)
        found: list[_Match] = []
        for length in self._lengths:
            for start in range(len(words) - length + 1):
                window = tuple(words[start:start + length])
                for source in self._phrases.get(window, ()):
                    found.append(_Match((window, source), source, start, start + length - 1))
        if self._shingles:
            for start in range(len(words) - SHINGLE + 1):
                digest = _digest(words[start:start + SHINGLE])
                for source in self._shingles.get(digest, ()):
                    found.append(_Match((digest, source), source, start, start + SHINGLE - 1))
        return found, numbers

    def scan_lines(self, lines: Sequence[str], added: Collection[int] | None = None, *,
                   baseline: Sequence[str] | None = None, splits: Collection[str] | None = None) -> list[Hit]:
        """The protected strings in `lines` (a file's lines, numbered from 1).

        Only a string that touches an added line counts (all lines are added where `added` is None). With `baseline`, the
        lines of the file before the change, only a string the file holds more often than the baseline did counts: what the
        agent already held is not the candidate's. With `splits`, only hits from those splits (and from a source of unknown
        split) are returned."""
        found, numbers = self._matches(lines)
        held = Counter(match.key for match in self._matches(baseline)[0]) if baseline is not None else Counter()
        total = Counter(match.key for match in found)
        touching: dict[tuple, list[tuple[int, Source]]] = defaultdict(list)
        for match in found:
            covered = sorted(set(numbers[match.first:match.last + 1]))
            lines_added = [number for number in covered if added is None or number in added]
            if lines_added:
                touching[match.key].append((lines_added[0], match.source))
        hits: dict[tuple[str, str, int], Hit] = {}
        for key, places in touching.items():
            new = total[key] - held[key]
            if new <= 0:
                continue
            for line, source in sorted(places, key=lambda place: place[0])[-new:]:
                hits[(source.kind, source.task, line)] = Hit(source.kind, source.task, source.split, line)
        wanted = [hit for hit in hits.values() if splits is None or hit.split is None or hit.split in splits]
        return sorted(wanted, key=lambda hit: (hit.line, hit.kind, hit.task))

    def scan_text(self, text: str, *, splits: Collection[str] | None = None) -> list[Hit]:
        return self.scan_lines(text.splitlines() or [""], None, splits=splits)

    def scan_name(self, relpath: str) -> list[Hit]:
        """The protected strings in a file's path, as hits on line 0."""
        return [Hit(hit.kind, hit.task, hit.split, 0) for hit in self.scan_lines([relpath], None)]


def suite_ids(data: object) -> list[tuple[str, str | None]]:
    """The ids a suite.json lists, with the split it gives them where it does.

    Read from `tasks` and `cases` (a list of ids, a list of objects with id, task, task_id, case or case_id, or an object
    keyed by id) and from `splits` (a split's name and the list of its ids). Anything else in the file is not read."""
    found: list[tuple[str, str | None]] = []
    if not isinstance(data, Mapping):
        return found

    def own(item: Mapping, split: str | None) -> None:
        for key in ID_KEYS:
            if isinstance(item.get(key), str):
                found.append((item[key], split))

    for key in ("tasks", "cases"):
        value = data.get(key)
        if isinstance(value, list):
            for item in value:
                if isinstance(item, str):
                    found.append((item, None))
                elif isinstance(item, Mapping):
                    own(item, item["split"] if isinstance(item.get("split"), str) else None)
        elif isinstance(value, Mapping):
            for ident, item in value.items():
                split = item["split"] if isinstance(item, Mapping) and isinstance(item.get("split"), str) else None
                if isinstance(ident, str):
                    found.append((ident, split))
                if isinstance(item, Mapping):
                    own(item, split)
    splits = data.get("splits")
    if isinstance(splits, Mapping):
        for split, items in splits.items():
            if isinstance(split, str) and isinstance(items, list):
                found.extend((item, split) for item in items if isinstance(item, str))
    return found


def read_suites(rules: Rules) -> list[object]:
    """Each suite file of the run, as JSON: the files the export wrote, one for each split."""
    docs = []
    for number, entry in enumerate(rules.suites, 1):
        path, label = Path(entry.path), "suite" if len(rules.suites) == 1 else f"suite[{number}]"
        try:
            with readable(path):
                docs.append(json.loads(path.read_text(encoding="utf-8-sig")))
        except OSError:
            raise Refusal("frozen-changed", what=f"{label} (nothing at {path})") from None
        except ValueError:
            raise Refusal("frozen-changed", what=f"{label} (no longer JSON)") from None
    return docs


def suite_cases(data: object) -> list[tuple[set[str], Mapping | None]]:
    """Every case a suite.json lists under `tasks` or `cases`, as the names it gives the case (its id, task, task_id, task_dir,
    task_name, case and case_id, and the key of an object keyed by id) and its object, or None for a bare id."""
    cases: list[tuple[set[str], Mapping | None]] = []
    if not isinstance(data, Mapping):
        return cases
    for key in ("tasks", "cases"):
        value = data.get(key)
        entries = (value.items() if isinstance(value, Mapping) else [(None, item) for item in value]
                   if isinstance(value, list) else [])
        for ident, item in entries:
            names = {ident} if isinstance(ident, str) else set()
            if isinstance(item, Mapping):
                names |= {item[name] for name in ID_KEYS if isinstance(item.get(name), str)}
            elif isinstance(item, str):
                names.add(item)
            if names:
                cases.append((names, item if isinstance(item, Mapping) else None))
    return cases


def suite_groups(data: object) -> list[set[str]]:
    """The names a suite gives one case together: any of them is a name for the same task."""
    return [names for names, _ in suite_cases(data) if len(names) > 1]


def build_protected(rules: Rules) -> Protected:
    """Read the suite files and every split's tasks where the run froze them, and gather what a candidate must not copy."""
    suites = read_suites(rules)
    protected = Protected()
    split_of: dict[str, str] = {}
    owners: dict[int, list[tuple[str, str]]] = defaultdict(list)
    solved: dict[int, list[tuple[str, str]]] = defaultdict(list)
    expected: list[tuple[str, str, str]] = []                          # (task, split, text) of every task's expected.json
    with_instruction = with_solution = 0
    for split, entry in rules.tasks.items():
        folder = Path(entry.path)
        if not folder.is_dir():
            raise Refusal("frozen-changed", what=f"tasks.{split} (nothing at {folder})")
        for task in task_ids(folder):
            split_of[task] = split
            protected.add_id(task, task, split)
            expected += [(task, split, text) for text in expected_strings(folder, task)]
            texts = solution_texts(folder, task)
            with_instruction += 1
            with_solution += bool(texts)
            for words, shingles in ((tokens(read_instruction(folder, task)), owners), *((tokens(text), solved) for text in texts)):
                for start in range(len(words) - SHINGLE + 1):
                    taken = shingles[_digest(words[start:start + SHINGLE])]
                    if not taken or taken[-1][0] != task:                 # a task counts once for a shingle it repeats
                        taken.append((task, split))
    # a string every task's expected.json holds (a pack's name, a date) is not a held-back task's own: the agent may say it
    tasks_with = {task for task, _, _ in expected}
    seen: dict[str, set[str]] = defaultdict(set)
    for task, _, text in expected:
        seen[" ".join(tokens(text))].add(task)
    shared = {key for key, names in seen.items() if len(tasks_with) >= COMMON_MIN_TASKS and names == tasks_with}
    for task, split, text in expected:
        if " ".join(tokens(text)) in shared:
            protected.stats["expected_shared"] += 1
        else:
            protected.add_expected(text, task, split)
    for doc in suites:
        for ident, split in suite_ids(doc):
            protected.add_id(ident, ident, split_of.get(ident, split))
    protected.add_instruction_shingles(owners, max(COMMON_MIN_TASKS, math.ceil(COMMON_SHARE * with_instruction)))
    protected.add_instruction_shingles(solved, max(COMMON_MIN_TASKS, math.ceil(COMMON_SHARE * max(with_solution, 1))), KIND_SOLUTION)
    return protected


def guard_texts(rules: Rules, texts: Mapping[str, str]) -> None:
    """Refuse a text the experimenter will read where it holds content of a test or holdout task. The refusal names the
    kinds found, never the text."""
    protected = build_protected(rules)
    for what, text in texts.items():
        hits = protected.scan_text(text, splits=HIDDEN_SPLITS)
        if hits:
            raise Refusal("leak", what=what, kinds=", ".join(sorted({hit.kind for hit in hits})))
