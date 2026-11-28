"""Builders for the engine's tests, on synthetic data only: a world (a suite, tasks in three splits, an agent folder and an
ethos), runs made by `init`, candidates edited from a round's agent, and the command line run as a user runs it."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures"
CLI = [sys.executable, "-m", "sai_loop.cli"]
NOW = "2099-06-01T12:00:00Z"


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


SUITE_SHA = sha256_of(FIXTURES / "suite.json")


@dataclass(frozen=True)
class World:
    """What a team brings to `init`: copies of the fixtures, which a test may change."""
    root: Path

    @property
    def suite(self) -> Path:
        return self.root / "suite.json"

    @property
    def ethos(self) -> Path:
        return self.root / "ethos" / "ETHOS.md"

    @property
    def agent(self) -> Path:
        return self.root / "agent"

    @property
    def dev(self) -> Path:
        return self.root / "tasks" / "dev"

    @property
    def test(self) -> Path:
        return self.root / "tasks" / "test"

    @property
    def holdout(self) -> Path:
        return self.root / "tasks" / "holdout"

    def init_argv(self, run: Path, *, holdout: bool = True, ethos: bool = True, extra: tuple = (),
                  pinned: bool = True) -> list[str]:
        """`init`'s arguments. A run made this way is `pinned` to what the tests' fixtures measure: two attempts on test, as the
        summaries and jobs here hold, and the keep rule's screen for harm alone (`--gain-alpha 1`), since six trials a side can't
        show a gain; `extra` comes last and overrides either. `pinned=False` gives the engine's own defaults."""
        argv = ["init", str(run), "--suite", str(self.suite), "--tasks", f"dev={self.dev}", "--tasks",
                f"test={self.test}"]
        if holdout:
            argv += ["--tasks", f"holdout={self.holdout}"]
        argv += ["--agent", str(self.agent)]
        if ethos:
            argv += ["--ethos", str(self.ethos)]
        if pinned:
            argv += ["--attempts", "dev=1,test=2" + (",holdout=3" if holdout else ""), "--gain-alpha", "1"]
        return argv + [str(item) for item in extra]


def screen(baseline, candidate, **kwargs):
    """`compare_summaries` with the gain test off: the screen for harm alone (more passes, and no task and no check that passes
    significantly fewer times), which most tests of the rule are about. test_gain.py is about the gain test."""
    from sai_loop.compare import compare_summaries
    return compare_summaries(baseline, candidate, **{"gain_alpha": 1.0, **kwargs})


def make_world(root: Path) -> World:
    root.mkdir(parents=True, exist_ok=True)
    shutil.copy(FIXTURES / "suite.json", root / "suite.json")
    shutil.copytree(FIXTURES / "tasks", root / "tasks")
    shutil.copytree(FIXTURES / "agent", root / "agent")
    shutil.copytree(FIXTURES / "ethos", root / "ethos")
    return World(root)


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def read_yaml(path: Path) -> dict:
    import yaml
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cli(*args, env=None, cwd=None) -> subprocess.CompletedProcess:
    """The command line, run as a user runs it: python -m sai_loop.cli <args>."""
    return subprocess.run([*CLI, *map(str, args)], capture_output=True, text=True, timeout=120, check=False, env=env,
                          cwd=cwd)


HYPOTHESIS = "Answers skip the policy id because the prompt never asks for it; naming the id raises citations."
CHANGE = "Add one sentence to the system prompt: always name the policy id used."


def make_card(loop, run, name="A", *, round_=0, lever="prompt", hypothesis=HYPOTHESIS, change=CHANGE,
              evidence=("compass:insight-3",), approved=False, levers=None):
    """`sai-loop card`, as a user runs it: a Result."""
    argv = ["card", run, f"--round={round_}", f"--candidate={name}", f"--hypothesis={hypothesis}",
            f"--change={change}"]
    for given in levers or [lever]:
        argv += [f"--lever={given}"]
    argv += ["--evidence", *evidence]
    if approved:
        argv.append("--approved")
    return loop(*argv)


def candidate_agent(run: Path, name: str = "A", round_: int = 0) -> Path:
    return Path(run) / f"round-{round_}" / "candidates" / name / "agent"


def edit(path: Path, old: str, new: str) -> None:
    """Replace `old` by `new` in a file, which must hold `old`."""
    text = Path(path).read_text(encoding="utf-8")
    assert old in text, f"{old!r} is not in {path}"
    Path(path).write_text(text.replace(old, new), encoding="utf-8")


def key_of(message: str) -> str | None:
    """The refusal a message is: the key of the template it matches (the most specific first), or None."""
    from sai_loop.refusals import REFUSALS

    def pattern(template: str) -> re.Pattern:
        return re.compile(".*?".join(re.escape(part) for part in re.split(r"\{[^}]*\}", template)), re.DOTALL)

    for key in sorted(REFUSALS, key=lambda k: -len(re.sub(r"\{[^}]*\}", "", REFUSALS[k]))):
        if pattern(REFUSALS[key]).fullmatch(message.removeprefix("error: ").strip()):
            return key
    return None


def summary_files(tmp_path: Path) -> dict[str, Path]:
    """Summary files on disk: the baseline, a keep, a drop, an incomplete one."""
    from tests.summaries import BASE, FEWER, KEEP, VOID, summary

    folder = tmp_path / "summaries"
    folder.mkdir(exist_ok=True)
    made = {}
    for name, arm, trials in (("baseline", "baseline", BASE), ("keep", "A", KEEP), ("drop", "A", FEWER),
                              ("void", "A", VOID)):
        made[name] = folder / f"{name}.json"
        made[name].write_text(json.dumps(summary(arm, trials)), encoding="utf-8")
    return made


def drive(loop, run: Path, tmp_path: Path, number: int = 0, name: str = "A", outcome: str | None = "keep",
          lever: str = "prompt") -> None:
    """One candidate's way through a round, as its person would take it: a card, a change of its lever's surface, a clean
    scan, and (for outcome keep, drop or void) a compare against the baseline."""
    assert make_card(loop, run, name, round_=number, lever=lever).code == 0
    surface = {"prompt": "prompts", "skill": "skills/extra"}[lever]
    write(candidate_agent(run, name, number) / surface / f"note-{number}-{name}.md",
          f"Round {number}, {name}: keep answers short.\n")
    scanned = loop("scan-diff", run, f"--round={number}", f"--candidate={name}")
    assert scanned.code == 0, scanned.out + scanned.err
    if outcome:
        files = summary_files(tmp_path)
        done = loop("compare", run, f"--round={number}", f"--candidate={name}", f"--baseline={files['baseline']}",
                    f"--against={files[outcome]}")
        assert done.code == (1 if outcome == "void" else 0), done.out + done.err


TEST_ROLE = "the test's owner"


def with_role(args: list[str]) -> list[str]:
    """The person's steps (accept, holdout, rescope, and a compare that is given --again) each need `--by ROLE`, and most tests are
    about something else: where a step is given none, this one is. A test marked `strict_roles` gets no such help."""
    command = args[0] if args else None
    needs = command in ("accept", "holdout", "rescope") or (command == "compare" and _option(args, "--again") is not None)
    return [*args, f"--by={TEST_ROLE}"] if needs and _option(args, "--by") is None else args


def _option(args: list[str], name: str) -> str | None:
    for number, item in enumerate(args):
        if item == name and number + 1 < len(args):
            return args[number + 1]
        if item.startswith(name + "="):
            return item.split("=", 1)[1]
    return None


def register_given_summaries(args: list[str]) -> list[str]:
    """Register in the run's ledger each summary file a compare or final command is given, as a `summarize` of a job that ran
    exactly the agent the command names it against would have: its agent hash is its own `agent_tree_sha256` where it has one,
    else the hash of that agent's folder (so a summary that names another agent is still refused); it covers what it holds."""
    from sai_loop import provenance
    from sai_loop.hashing import tree_sha256_as_run
    from sai_loop.summary import load_summary
    from sai_loop.workspace import Run

    try:
        run = Run.open(args[1])
    except Exception:                                          # not a run: the command will say so
        return args
    number = _option(args, "--round")
    name = _option(args, "--candidate")
    holdout = Path(run.root) / "holdout.json"
    final_round = json.loads(holdout.read_text(encoding="utf-8"))["reads"][-1]["final_round"] if holdout.is_file() else 0
    if args[0] == "compare" and number is not None and name:
        folders = {"--baseline": run.agent_dir(int(number)), "--against": run.candidate_dir(int(number), name) / "agent"}
    else:
        folders = {"--baseline": run.agent_dir(0), "--final": run.agent_dir(final_round)}
    for option, folder in folders.items():
        path = _option(args, option)
        if path is None or not Path(path).is_file():
            continue
        try:
            summary = load_summary(Path(path))
            placed: dict[str, list] = {}
            for trial in summary.trials:
                placed.setdefault(trial.task, []).append(trial)
            attempts = run.rules.attempts.get(summary.split, 1)
            # it covers what it holds (a summary says what it lacks in its own `missing`); more attempts than registered carry an override
            coverage = {**provenance.coverage(attempts, sorted(placed), placed), "missing": []}
            agent = summary.agent_tree_sha256 or (tree_sha256_as_run(folder) if folder.is_dir() else None)
            provenance.register(run, Path(path), summary, fingerprint=None, job_path=None,
                                agent={"tree_sha256": agent, "source": "named" if agent else None, "trials": 0}, runner={},
                                digests={}, coverage_=coverage, override="the test's job has more attempts than registered"
                                if coverage["extra"] else None)
        except Exception:                                      # a summary the command refuses for its own reasons
            continue
    if (args[0] == "compare" and number is not None and name and _option(args, "--again") is None
            and (run.round_dir(int(number)) / f"compare-{name}.json").exists()):
        args = [*args, "--again=a second compare in the test"]
    return args
