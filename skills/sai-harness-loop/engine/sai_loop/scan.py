"""scan-diff: what a candidate changed, held to its card and to the tasks.

It compares the round's agent with the candidate's copy and reports a finding wherever
- a changed file, or a changed top-level key of a YAML file read key by key (agent.yaml), belongs to another lever than the
  card's, or to none;
- an added line holds content of a task (an id, an expected value, 8 words of an instruction): nothing specific to a task may
  go into the agent;
- the candidate holds a symlink, a file that isn't text (it can't be checked), an agent.yaml that can't be read, or no change.

A finding names its kind, its file and line and, for content of a task, the task: never the text it matched, because the
report may reach an experimenter who must not see the test or holdout tasks. The scan is recorded in scan.json, against the
hash of the candidate it scanned, so that accept can tell a later edit.
"""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

from .card import load_card
from .frozen import require_frozen
from .hashing import manifest_text, sha256_text, tree_entries
from .protect import KIND_EXPECTED, KIND_ID, KIND_INSTRUCTION, KIND_SOLUTION, Protected, build_protected
from .refusals import Refusal
from .surfaces import IDENTITY_KEYS, Surfaces
from .workspace import Run, atomic_write, now_iso

SCHEMA = "sai-loop/scan/1"
SCAN_FILE = "scan.json"
FINDING_KINDS = ("lever", "unscoped", "no-change", "agent-yaml", "symlink", "unscannable", KIND_ID, KIND_EXPECTED,
                 KIND_INSTRUCTION, KIND_SOLUTION)
MAX_SHOWN = 50
MAX_CHANGED_SHOWN = 10
_MISSING = object()


@dataclass(frozen=True)
class Finding:
    kind: str
    file: str | None
    line: int | None
    task: str | None
    detail: str
    key: str | None = None

    def render(self) -> str:
        if self.file is None:
            return f"{self.kind}: {self.detail}"
        where = f"{self.file} (key {self.key})" if self.key else f"{self.file}:{self.line}" if self.line else self.file
        return f"{self.kind}  {where}: {self.detail}"

    def to_data(self) -> dict:
        detail = f"key {self.key}: {self.detail}" if self.key else self.detail
        return {"kind": self.kind, "file": self.file, "line": self.line, "task": self.task, "detail": detail}


@dataclass
class ScanResult:
    number: int
    candidate: str
    lever: str
    changed: list[str]
    findings: list[Finding]
    stats: dict[str, int]
    baseline_sha256: str
    candidate_sha256: str

    @property
    def clean(self) -> bool:
        return not self.findings


def added_lines(lines: list[str], baseline: list[str]) -> set[int]:
    """The numbers (from 1) of the lines that hold something the baseline file didn't: a line already there, in any place,
    is not new."""
    held = Counter(line.strip() for line in baseline)
    added = set()
    for number, line in enumerate(lines, 1):
        key = line.strip()
        if held[key] > 0:
            held[key] -= 1
        else:
            added.add(number)
    return added


def _text_lines(path: Path) -> list[str] | None:
    """A file's lines, or None where it isn't UTF-8 text."""
    try:
        return path.read_bytes().decode("utf-8").splitlines()
    except UnicodeDecodeError:
        return None


def _mapping(path: Path) -> Mapping:
    """A YAML file's top-level mapping; empty where the file isn't there. ValueError where it can't be read."""
    if not path.is_file():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise ValueError(type(exc).__name__) from None
    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise ValueError("not a mapping")
    return data


def _lever_finding(rel: str, key: str | None, levers: set[str], lever: str) -> Finding:
    if levers:
        return Finding("lever", rel, None, None, f"belongs to {', '.join(sorted(levers))}, but the card says {lever}", key)
    return Finding("unscoped", rel, None, None, "belongs to no lever", key)


def _check_keyed(rel: str, before: Path, after: Path, lever: str, surfaces: Surfaces) -> tuple[list[Finding], bool]:
    """The findings of a YAML file read key by key, and whether it changed any behaviour (anything but a label)."""
    try:
        old, new = _mapping(before), _mapping(after)
    except ValueError:
        return [Finding("agent-yaml", rel, None, None, "can't be read as a YAML mapping: fix it before it is measured")], True
    found, behaviour = [], False
    for key in sorted(set(old) | set(new), key=str):
        if old.get(key, _MISSING) == new.get(key, _MISSING) or str(key) in IDENTITY_KEYS.get(rel, ()):
            continue
        behaviour = True
        levers = surfaces.key_levers(rel, str(key))
        if lever not in levers:
            found.append(_lever_finding(rel, str(key), levers, lever))
    return found, behaviour


def _check_content(rel: str, before: Path, after: Path, protected: Protected) -> list[Finding]:
    """The findings in what a changed file adds: the task content in its added lines, and in a new file's name."""
    lines = _text_lines(after)
    if lines is None:
        return [Finding("unscannable", rel, None, None, "not text, so it can't be checked")]
    old = _text_lines(before) if before.is_file() and not before.is_symlink() else None
    found = [Finding(hit.kind, rel, hit.line, hit.task, f"task {hit.task}")
             for hit in protected.scan_lines(lines, added_lines(lines, old or []), baseline=old)]
    if old is None:                                          # a new file: its name is added too
        found += [Finding(hit.kind, rel, None, hit.task, f"task {hit.task}") for hit in protected.scan_name(rel)]
    return found


def scan_candidate(run: Run, number: int, name: str) -> ScanResult:
    run.require_round(number)
    run.require_open(number)
    card = load_card(run, number, name)
    before_dir, after_dir = run.agent_dir(number), run.candidate_dir(number, name) / "agent"
    if not before_dir.is_dir():
        raise Refusal("no-round-agent", round=number, path=f"round-{number}/agent", previous=number - 1)
    if not after_dir.is_dir():
        raise Refusal("no-candidate-agent", path=f"round-{number}/candidates/{name}/agent")
    require_frozen(run)
    protected = build_protected(run.rules)
    surfaces = Surfaces(run.rules.surfaces)
    before, after = dict(tree_entries(before_dir)), dict(tree_entries(after_dir))
    changed = sorted(rel for rel in before.keys() | after.keys() if before.get(rel) != after.get(rel))
    findings: list[Finding] = []
    behaviour = False
    for rel in changed:
        old_path, new_path = before_dir / rel, after_dir / rel
        if new_path.is_symlink():
            findings.append(Finding("symlink", rel, None, None, "a link can reach what the run must hide"))
            behaviour = True
            continue
        if surfaces.keyed(rel):
            found, moved = _check_keyed(rel, old_path, new_path, card.lever, surfaces)
            findings += found
            behaviour |= moved
        else:
            behaviour = True
            levers = surfaces.file_levers(rel)
            if card.lever not in levers:
                findings.append(_lever_finding(rel, None, levers, card.lever))
        if new_path.is_file():
            findings += _check_content(rel, old_path, new_path, protected)
    if not behaviour:
        findings.append(Finding("no-change", None, None, None, "the candidate is the agent under study"))
    findings.sort(key=lambda f: (f.file or "", f.line or 0, f.kind, f.key or ""))
    return ScanResult(number, name, card.lever, changed, findings, dict(protected.stats),
                      sha256_text(manifest_text(sorted(before.items()))), sha256_text(manifest_text(sorted(after.items()))))


def write_scan(run: Run, result: ScanResult) -> Path:
    path = run.candidate_dir(result.number, result.candidate) / SCAN_FILE
    atomic_write(path, json.dumps({
        "schema": SCHEMA, "round": result.number, "candidate": result.candidate, "lever": result.lever, "at": now_iso(),
        "baseline_tree_sha256": result.baseline_sha256, "candidate_tree_sha256": result.candidate_sha256,
        "changed": result.changed, "clean": result.clean, "findings": [f.to_data() for f in result.findings],
        "protected": result.stats}, indent=1, ensure_ascii=False) + "\n")
    return path


def read_scan(run: Run, number: int, name: str) -> dict | None:
    path = run.candidate_dir(number, name) / SCAN_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def report(result: ScanResult) -> list[str]:
    """The lines the command prints."""
    shown = result.changed[:MAX_CHANGED_SHOWN]
    if len(result.changed) > MAX_CHANGED_SHOWN:
        shown.append(f"and {len(result.changed) - MAX_CHANGED_SHOWN} more")
    stats = result.stats
    lines = [f"changed: {', '.join(shown) or 'nothing'}",
             f"protected: {stats['ids']} ids, {stats['expected']} expected values ({stats['expected_skipped']} too short "
             f"to scan" + (f", {stats['expected_shared']} shared by every task, which the agent may say" if stats["expected_shared"] else "")
             + f"), {stats['shingles']} shingles ({stats['shingles_common']} left out as common)"]
    lines += [finding.render() for finding in result.findings[:MAX_SHOWN]]
    if len(result.findings) > MAX_SHOWN:
        lines.append(f"and {len(result.findings) - MAX_SHOWN} more findings")
    lines.append("scan-diff: clean" if result.clean else f"scan-diff: {len(result.findings)} findings")
    return lines


def kinds_line(result: ScanResult) -> str:
    counts = Counter(finding.kind for finding in result.findings)
    return ", ".join(f"{kind} {count}" for kind, count in sorted(counts.items()))
