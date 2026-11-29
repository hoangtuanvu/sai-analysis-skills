"""brief: a standalone folder of COPIES for the experimenter, so that what it must not see is not within its reach.

The experimenter is told, in a prompt, to read only some files of the run. That is advice. A folder is a fact: `brief` builds one outside
the run, with copies of what the experimenter may read, and the experimenter works with that folder as its working folder, under settings
that deny the run's own folder, the folders of the dev, test and holdout tasks and the suite files that rules.yaml names, and the
engine (a `.claude/settings.json` that `brief` writes into it; the same rules, with placeholders for the folders and the file, are
shipped in references/settings-experimenter.json). Those deny rules bind the assistant's tool calls and not every way a shell can
reach a path: a sandbox that leaves the run and the tasks outside its policy is the stronger control.

    agent/            a copy of round-N/agent/ (with --candidate, of that candidate's agent folder: the copy to edit)
    dev-tasks/<id>/   each dev task's instruction.md and nothing else: no tests/, no solution/, no verifier, even for dev
    ETHOS.md          the run's ethos
    LOG.md            decisions, levers and hypotheses of the rounds before, and notes that hold no number; never a count or a score
    CARD.md           with --candidate: its lever, hypothesis, change and evidence, and the surfaces of its lever
    insights/, review/   the Compass insights on dev trajectories and the trace review the team chose (--insights, --review)
    BRIEF.md          what to do, and what not to
    .claude/settings.json

It refuses a file given with --insights or --review that lies inside the run (a compare, a scan, rules.yaml...), one that holds the
text of a test or holdout task, and a folder inside the run, and it leaves nothing behind. It needs the run frozen and the round open.
"""
from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .card import card_names, load_card
from .compare import read_compare
from .frozen import require_frozen
from .protect import HIDDEN_SPLITS, build_protected
from .refusals import Refusal
from .rules import Rules
from .tasks import read_instruction, task_ids
from .workspace import Run, copy_agent, git_tracked

MAX_FILE = 2_000_000
RUN_FILE = re.compile(r"^(rules\.(yaml|json)|rules-history\.jsonl|scan\.json|compare-.*|decision\.json|holdout\.json|final(-\d+)?\.(json|md)"
                      r"|controls(-\d+)?\.json|ledger\.jsonl|LOG\.md|card\.yaml)$", re.IGNORECASE)
NOTE = re.compile(r"^- \S+ \[round (\d+)\] note: (.*)$")

BRIEF_TEXT = """\
# Your brief

You change one lever of an agent's harness, to fix one failure the evidence shows. This folder is all you have, and all you need.

- `agent/` is the agent: change it only where the brief for a candidate says (`CARD.md`). Until a card exists you propose, and edit nothing.
- `dev-tasks/` holds the instructions of the development tasks: what the agent is asked. There are no answers here.
- `ETHOS.md` says what the agent is for and how it should behave. `LOG.md` says what earlier rounds tried and decided.
- `insights/` and `review/`, where there are any, say what went wrong in the development runs and what a review of production traces found.

Do not look for anything outside this folder, run no program of the engine, and put nothing specific to a case into the agent: no
task id, no expected value, no sentence of a task's instruction. A rule that must always hold belongs in middleware (code), not in a
prompt. When you propose, give each change its lever, its hypothesis (what it should do, and why), the change in one line, and the
evidence that says so. Answer in a few lines.
"""


def withheld(rules: Rules) -> tuple[list[str], list[str]]:
    """The folders and the files rules.yaml names that the experimenter must not reach, outside the run: the tasks' folders (the test
    and holdout tasks, and the dev tasks' tests and solutions: the brief carries a copy of each dev instruction) and the suite
    files, which list the cases of every split. Each under the name rules.yaml holds and under its real path, once."""
    def both(path: str) -> list[str]:
        return list(dict.fromkeys([path.rstrip("/"), os.path.realpath(path)]))

    folders = list(dict.fromkeys(name for entry in rules.tasks.values() for name in both(entry.path)))
    files = list(dict.fromkeys(name for entry in rules.suites for name in both(entry.path)))
    return folders, files


def experimenter_settings(run_root: str, folders: Sequence[str] = (), files: Sequence[str] = ()) -> dict:
    """Claude Code settings for the experimenter's session: it may not read, write or name the run's folder, the other folders given
    (the tasks') and the files given (the suite's), and may not run the engine. (`Read` and `Edit` rules are absolute with a
    leading `//`; a Bash rule is matched against the command text.) They bind the assistant's tool calls, and not every way a shell
    can reach a path: a sandbox is the stronger control."""
    places = list(dict.fromkeys([run_root.rstrip("/"), *(folder.rstrip("/") for folder in folders)]))
    named = list(dict.fromkeys(file.rstrip("/") for file in files))
    deny = [rule for place in places for rule in (f"Read(/{place}/**)", f"Edit(/{place}/**)")]
    deny += [rule for name in named for rule in (f"Read(/{name})", f"Edit(/{name})")]
    deny += [f"Bash(*{place}*)" for place in (*places, *named)]
    return {"permissions": {"deny": [*deny, "Bash(*sai-loop*)"]}}


def orchestrator_settings() -> dict:
    """Claude Code settings for the session that drives the loop: the steps and the flags that stand for a person are asked of the
    person at the prompt, so that the agent does not take them on its own."""
    return {"permissions": {"ask": [
        "Bash(*sai-loop accept*)", "Bash(*sai-loop holdout*)", "Bash(*sai-loop rescope*)", "Bash(*sai-loop compare*--again*)",
        "Bash(*sai-loop controls*--again*)", "Bash(*sai-loop final*--again*)", "Bash(*--approved*)", "Bash(*--by-judgement*)",
        "Bash(*--endpoint-cleared*)", "Bash(*--attempts-override*)", "Bash(*--without-controls*)", "Bash(*--controls-floor*)",
        "Bash(*--early*)"]}}


@dataclass(frozen=True)
class BriefReport:
    out: Path
    round: int
    candidate: str | None
    dev_tasks: int
    log_lines: int
    notes_left_out: int
    given: tuple[str, ...]                       # the files given, by the name they have in the folder


def _within(path: Path, folder: Path) -> bool:
    return path == folder or folder in path.parents


def experimenter_log(run: Run, number: int) -> tuple[str, int, int]:
    """(the log the experimenter reads, its lines, the notes left out). It is made from the cards and the decisions, never from
    LOG.md's own lines: the levers, the hypotheses and what was decided, and notes that hold no digit (the orchestrator, who has seen
    the test results, writes them: a number in one could be a score)."""
    lines = ["# Run log", "", "What earlier rounds tried, and what was decided. No count and no score is here, by design.", ""]
    count, left_out = 0, 0
    notes: dict[int, list[str]] = {}
    path = run.root / "LOG.md"
    for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else []:
        found = NOTE.match(line)
        if found and int(found.group(1)) <= number:
            if re.search(r"\d", found.group(2)):
                left_out += 1
            else:
                notes.setdefault(int(found.group(1)), []).append(found.group(2))
    for n in range(number + 1):
        names = card_names(run, n)
        decision = run.decision(n)
        if not (names or decision or n in notes):
            continue
        lines.append(f"## Round {n}")
        for name in names:
            card = load_card(run, n, name)
            record = read_compare(run, n, name)
            verdict = f" Compare: {record['decision']}." if record else ""
            lines.append(f"- candidate {name} (lever {card.lever}): {card.hypothesis} Change: {card.change}.{verdict}")
            count += 1
        if decision:
            lines.append("- decision: " + (f"kept {decision['candidate']}" if decision["outcome"] == "kept"
                                          else "closed without a keep"))
        lines += [f"- note: {note}" for note in notes.get(n, [])]
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n", count, left_out


def _card_text(run: Run, number: int, name: str) -> str:
    card = load_card(run, number, name)
    surfaces = ", ".join(f"`{pattern}`" for pattern in run.rules.surfaces[card.lever])
    evidence = ", ".join(f"{kind}:{ref}" for kind, ref in card.evidence) or "none"
    return (f"# Candidate {name}, round {number}\n\nlever: {card.lever}\nhypothesis: {card.hypothesis}\nchange: {card.change}\n"
            f"evidence: {evidence}\n\nMake this change in `agent/`, and only on the surfaces of the lever: {surfaces}. Say in one line what "
            "you changed.\n")


def _given(path: Path, what: str, root: Path) -> tuple[str, str]:
    """(the name the file has in the folder, its text) of a file given by the team: outside the run, plain UTF-8 text."""
    path = Path(path)
    if not path.is_file():
        raise Refusal("bad-input", name=what, problem=f"{path} isn't a file: give the file the team chose")
    if _within(Path(os.path.realpath(path)), root) or RUN_FILE.match(path.name):
        raise Refusal("brief-source", path=str(path))
    if path.stat().st_size > MAX_FILE:
        raise Refusal("bad-input", name=what, problem=f"{path.name} is over {MAX_FILE:,} bytes: the experimenter reads a summary, "
                                                      "not a dump")
    try:
        return path.name, path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise Refusal("bad-input", name=what, problem=f"{path.name} isn't UTF-8 text: the engine can't check what it holds, so "
                                                      "give it as text") from None


def build_brief(run: Run, number: int, out: Path, *, candidate: str | None = None, insights: Path | None = None,
                review: Path | None = None) -> BriefReport:
    """Make the experimenter's folder in `out`; Refusal where anything would be unsafe, in which case nothing is left."""
    run.require_round(number)
    run.require_open(number)
    rules = run.rules
    out = Path(os.path.abspath(out))
    root = Path(os.path.realpath(run.root))
    if _within(Path(os.path.realpath(out)), root) or _within(root, Path(os.path.realpath(out))):
        raise Refusal("brief-source", path=str(out))
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise Refusal("folder-not-empty", path=out)
    if git_tracked(out):
        raise Refusal("folder-tracked", path=out)
    if candidate is not None:
        load_card(run, number, candidate)
        source = run.candidate_dir(number, candidate) / "agent"
        if not source.is_dir():
            raise Refusal("no-candidate-agent", path=f"round-{number}/candidates/{candidate}/agent")
    else:
        source = run.agent_dir(number)
        if not source.is_dir():
            raise Refusal("no-round-agent", round=number, path=f"round-{number}/agent", previous=number - 1)
    require_frozen(run)
    supplied = {folder: _given(path, f"--{folder}", root) for folder, path in (("insights", insights), ("review", review))
                if path is not None}
    staging = out.parent / f".{out.name}.partial"
    if staging.exists():
        raise Refusal("folder-not-empty", path=staging)
    created = not out.exists()
    try:
        staging.mkdir(parents=True)
        copy_agent(source, staging / "agent")
        dev = Path(rules.tasks["dev"].path)
        ids = task_ids(dev)
        for task in ids:
            (staging / "dev-tasks" / task).mkdir(parents=True)
            (staging / "dev-tasks" / task / "instruction.md").write_text(read_instruction(dev, task), encoding="utf-8")
        if rules.ethos is not None:
            shutil.copyfile(rules.ethos.path, staging / "ETHOS.md")
        text, count, left_out = experimenter_log(run, number)
        (staging / "LOG.md").write_text(text, encoding="utf-8")
        if candidate is not None:
            (staging / "CARD.md").write_text(_card_text(run, number, candidate), encoding="utf-8")
        (staging / "BRIEF.md").write_text(BRIEF_TEXT, encoding="utf-8")
        for folder, (name, content) in supplied.items():
            (staging / folder).mkdir()
            (staging / folder / name).write_text(content, encoding="utf-8")
        (staging / ".claude").mkdir()
        folders, suites = withheld(rules)
        (staging / ".claude" / "settings.json").write_text(
            json.dumps(experimenter_settings(str(root), folders, suites), indent=1) + "\n", encoding="utf-8")
        protected = build_protected(rules)                        # nothing of a test or holdout task, in a name or in a text
        for path in sorted(staging.rglob("*")):
            relative = path.relative_to(staging).as_posix()
            kinds = {hit.kind for hit in protected.scan_lines([relative], None, splits=HIDDEN_SPLITS)}
            if path.is_file() and not kinds:
                kinds = {hit.kind for hit in protected.scan_text(path.read_text(encoding="utf-8", errors="ignore"),
                                                                 splits=HIDDEN_SPLITS)}
            if kinds:
                raise Refusal("leak", what=relative, kinds=", ".join(sorted(kinds)))
        if out.exists():
            out.rmdir()
        staging.rename(out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        if created:
            shutil.rmtree(out, ignore_errors=True)
        raise
    return BriefReport(out, number, candidate, len(ids), count, left_out, tuple(f"{folder}/{name}" for folder, (name, _) in supplied.items()))
