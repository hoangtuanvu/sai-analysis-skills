"""What the live runner's tests share: a fake process runner, and a Context built on it.

A fake runner records every process the runner would start (the argv, the environment, the folder), answers from routes the
test gives and otherwise says "exit 0, no output", so that a step's whole sequence of commands can be read without starting
uv, Harbor or Docker. The real engines and the real Harbor are used where a test says so.
"""

from __future__ import annotations

import json
import shlex
import stat
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from live.context import Context
from live.layout import RunLayout
from live.proc import Result
from live.repo import Repo
from live.secret import Secret
from live.settings import DEFAULT_BASE_URL, DEFAULT_MODEL, Settings

KEY = "nvapi-" "TEST-not-a-real-key-0123456789abcdef"
UV = "/fake/bin/uv"
HARBOR = "/fake/bin/harbor"


@dataclass(frozen=True)
class Call:
    argv: list[str]
    env: dict[str, str]
    cwd: Path
    capture: bool
    umask: int = 0o077

    @property
    def line(self) -> str:
        return shlex.join(self.argv)

    def has(self, *words: str) -> bool:
        """Whether the argv holds these words, in this order (not necessarily next to each other)."""
        it = iter(self.argv)
        return all(any(word == arg for arg in it) for word in words)


Route = tuple[Callable[[Call], bool], Callable[[Call], Result]]


class FakeRunner:
    def __init__(self) -> None:
        self.calls: list[Call] = []
        self.routes: list[Route] = []

    def on(self, *words: str, result: Result | Callable[[Call], Result] = Result(0, "", "")) -> None:
        """Answer every call that holds these words (in order) with `result`: a Result, or a function of the call. The route
        added last wins, so that a test can change what a helper set up."""
        self.on_call(lambda call, w=words: call.has(*w), result)

    def on_call(self, matches: Callable[[Call], bool], result: Result | Callable[[Call], Result]) -> None:
        answer = result if callable(result) else (lambda call, r=result: r)
        self.routes.insert(0, (matches, answer))

    def __call__(self, argv: Sequence[str], *, env: Mapping[str, str], cwd: Path, capture: bool = False, umask: int = 0o077) -> Result:
        call = Call(list(argv), dict(env), cwd, capture, umask)
        self.calls.append(call)
        for matches, answer in self.routes:
            if matches(call):
                return answer(call)
        return Result(0, "", "")

    def where(self, *words: str) -> list[Call]:
        return [call for call in self.calls if call.has(*words)]


def settings_for(tmp_path: Path, *, key: str | None = KEY, base_url: str = DEFAULT_BASE_URL, concurrency: int = 2,
                 model: str = DEFAULT_MODEL, run_dir: Path | None = None) -> Settings:
    return Settings(
        env_file=tmp_path / "live.env",
        api_key=Secret(key) if key else None,
        key_state="ok" if key else "no-file",
        model=model,
        base_url=base_url,
        concurrency=concurrency,
        run_dir=run_dir if run_dir is not None else tmp_path / "run",
        harbor_bin=None,
    )


def context_for(tmp_path: Path, runner: FakeRunner, *, settings: Settings | None = None, harbor: str | None = HARBOR,
                environ: Mapping[str, str] | None = None) -> tuple[Context, list[str], list[str]]:
    """A Context on the fake runner, and the lines it printed to stdout and to stderr."""
    out: list[str] = []
    err: list[str] = []
    settings = settings or settings_for(tmp_path)
    ctx = Context(
        settings=settings,
        repo=Repo.find(),
        layout=RunLayout(settings.run_dir),
        run=runner,
        uv=UV,
        harbor=harbor,
        environ=dict(environ if environ is not None else {"PATH": "/fake/bin:/usr/bin", "HOME": str(tmp_path), "VIRTUAL_ENV": "/x/.venv"}),
        out=out.append,
        err=err.append,
    )
    return ctx, out, err


# --- a prepared run, as sai-loop init leaves it, without the engines --------------------------------------------------------


def fake_prepared_run(layout: RunLayout, *, tasks: Mapping[str, Sequence[str]] | None = None, attempts: Mapping[str, int] | None = None,
                      host: str = "integrate.api.nvidia.com", rounds: int = 1) -> dict[str, Path]:
    """The files of a prepared run that the runner reads: frozen/rules.json, each split's tasks (task.toml with the network
    allowlist) and round-N/agent. Returns each split's tasks folder."""
    tasks = tasks or {"dev": ("qa-a", "qa-b"), "test": ("qa-c", "qa-d", "qa-e"), "holdout": ("qa-f",)}
    attempts = attempts or {"dev": 1, "test": 4, "holdout": 3}
    folders: dict[str, Path] = {}
    rules: dict[str, dict] = {}
    for number, (split, names) in enumerate(tasks.items(), 1):
        folder = layout.eval_set / "release" / f"v{number}" / "harbor" / "live" / "tasks"
        for name in names:
            (folder / name).mkdir(parents=True)
            (folder / name / "task.toml").write_text(
                f'[agent]\ntimeout_sec = 600.0\nnetwork_mode = "allowlist"\nallowed_hosts = ["{host}"]\n', encoding="utf-8")
        folders[split] = folder
        rules[split] = {"path": str(folder), "sha256": "0" * 64, "tasks": len(names)}
    (layout.loop / "frozen").mkdir(parents=True)
    (layout.loop / "rules.yaml").write_text("schema: sai-loop/rules/1\n", encoding="utf-8")
    (layout.loop / "frozen" / "rules.json").write_text(json.dumps({"tasks": rules, "attempts": dict(attempts)}), encoding="utf-8")
    for number in range(rounds):
        agent = layout.loop / f"round-{number}" / "agent"
        agent.mkdir(parents=True)
        (agent / "langgraph.json").write_text('{"graphs": {"agent": "./graph.py:make_graph"}}', encoding="utf-8")
        (agent / "agent.yaml").write_text("system_prompt: x\n", encoding="utf-8")
    return folders


# --- the engine's summaries, as `sai-loop summarize` writes them -----------------------------------------------------------------


def summary_text(arm: str, split: str, rewards: Mapping[str, float | None], *, job: str = "job") -> str:
    """A summary file as the engine writes it (sai-loop/summary/1): one trial a task, void where the reward is None."""
    trials = [
        {"task": task, "attempt": 1, "reward": reward, "void": reward is None, "void_reason": None if reward is not None else "RuntimeError",
         "checks": {}, "tokens": {"input": None, "cached": None, "output": None}, "tool_calls": None, "turns": None, "duration_s": 1.0}
        for task, reward in rewards.items()
    ]  # fmt: skip
    return json.dumps({"schema": "sai-loop/summary/1", "job": job, "arm": arm, "split": split, "suite_sha256": "0" * 64, "missing": 0,
                       "trials": trials}, indent=1) + "\n"


def argument(call: Call, flag: str) -> str:
    """The word after a flag in a call's argv."""
    return call.argv[call.argv.index(flag) + 1]


# What each of the five controls must score on a sound suite (the oracle 1, the rest 0), and the order `sai-loop controls` is given them in.
CONTROL_ARMS = ("oracle", "nop", "abstain", "echo", "cite-all")
CONTROL_REWARDS = {"oracle": 1.0, "nop": 0.0, "abstain": 0.0, "echo": 0.0, "cite-all": 0.0}
# The two files `sai-loop controls-env` copies out of the export's controls/ folder, after holding them to the frozen suite's hashes.
CONTROLS_FILES = ("sai_controls.py", "pool.json")


def controls_env_makes(call: Call) -> Result:
    """The engine's `controls-env`: a new folder at --out (mode 0700; the engine refuses one that exists) holding the two files."""
    out = Path(argument(call, "--out"))
    out.mkdir(mode=0o700)  # FileExistsError where it exists, as the engine refuses one
    for name in CONTROLS_FILES:
        (out / name).write_text(f"# the verified {name}\n", encoding="utf-8")
    return Result(0, f"verified against suite.json, which the run froze:\ncopied to {out} (mode 0700, the two files read-only)\n", "")


def summarizer(scenario: Callable[[str, str], Mapping[str, float | None]] | None = None, *, tasks: Mapping[str, Sequence[str]]) -> Callable[[Call], Result]:
    """The engine's `summarize`: writes the summary a job of this arm and split would give. By default the oracle scores 1 on every
    task and nop and the three agents that use no model 0; a scenario(arm, split) gives other rewards. Any other arm scores 0.5 (an
    agent under study)."""

    def default(arm: str, split: str) -> dict[str, float | None]:
        return {task: CONTROL_REWARDS.get(arm, 0.5) for task in tasks[split]}

    def write(call: Call) -> Result:
        arm, split, out = argument(call, "--arm"), argument(call, "--split"), Path(argument(call, "--out"))
        rewards = (scenario or default)(arm, split)
        out.write_text(summary_text(arm, split, rewards, job=Path(call.argv[call.argv.index("summarize") + 1]).name), encoding="utf-8")
        return Result(0, f"wrote {out}: {len(rewards)} trials of {len(rewards)} tasks on {split} (arm {arm}); 0 void, 0 missing\n", "")

    return write


# --- the two engines' answers to `prepare`, as far as it reads them --------------------------------------------------------------


def engines_say(runner: FakeRunner, layout: RunLayout) -> None:
    """What the two engines would answer and leave, as far as prepare reads it."""
    runner.on("sai-evalset", "init", result=lambda call: (layout.eval_set / "cases").mkdir(parents=True) or Result(0, "made\n", ""))
    counter = iter(range(1, 4))

    def exported(call) -> Result:
        number = next(counter)
        name = call.argv[call.argv.index("--name") + 1]
        folder = layout.eval_set / "release" / f"v{number}" / "harbor" / name
        (folder / "tasks" / f"qa-{number}").mkdir(parents=True)
        (folder / "suite.json").write_text("{}", encoding="utf-8")
        return Result(0, f"wrote release/v{number}/harbor/{name}/ and release/v{number}/manifest.json: 1 task\n", "")

    def filled(call) -> Result:
        sheets = Path(call.argv[-1])
        sheets.mkdir(parents=True, exist_ok=True)
        (sheets / "sheet-1.xlsx").write_bytes(b"x")
        return Result(0, f"{sheets / 'sheet-1.xlsx'}\n", "")

    runner.on_call(lambda call: any(arg.endswith("fill_sheets.py") for arg in call.argv), filled)
    runner.on("sai-evalset", "export", result=exported)
    runner.on("sai-loop", "init", result=lambda call: Result(0, "made loop\nfrozen: the suite, tasks (dev 1, test 1, holdout 1)\n", ""))


# What the legal-agent example's eval set holds, as `prepare` splits and exports it: the README's cost paragraph quotes these, and
# the test that runs prepare on the real engines holds them to what it makes.
EVAL_SET_TASKS = {"dev": 14, "test": 18, "holdout": 8}


class CwdWatch:
    """What a process's working folder held at the moment it was started: the folder, its entries and its mode. Harbor loads
    <cwd>/.env.local into its own environment (cli/jobs.py, Harbor 0.27.0) and its langgraph agent forwards LANGSMITH_*,
    ANTHROPIC_API_KEY and more by name from it into the agent's container, so what its folder holds is what the container may get."""

    def __init__(self) -> None:
        self.seen: list[tuple[Path, list[str], int]] = []

    def __call__(self, call: Call) -> None:
        self.seen.append((call.cwd, sorted(p.name for p in call.cwd.iterdir()), stat.S_IMODE(call.cwd.stat().st_mode)))
