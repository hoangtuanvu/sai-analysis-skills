"""prepare: the legal-agent example's eval set, the Harbor tasks of each split, and a frozen sai-loop run, in one folder.

It runs the commands of examples/legal-agent/walkthrough.md up to `card` (WALKTHROUGH below, which a test holds to the document),
with the example's made-up experts filling in their sheets, then exports each split as Harbor tasks with this example's task
environment and MCP server, and freezes them with `sai-loop init`, with the example's own agent as the baseline and the controls floor
this example seals (commands.CONTROLS_FLOOR). Nothing here needs Docker, Harbor or a key; it makes a few hundred files and takes
about fifteen seconds once the engines' environments exist.
"""

from __future__ import annotations

import glob
import os
import re
import shlex
import shutil
from pathlib import Path
from typing import TextIO

from . import commands
from .context import TASKS_UMASK, Context
from .errors import Refusal
from .layout import MARKER, SPLITS, delete_advice, ensure_new_run, ensure_untracked
from .proc import Result
from .settings import KEY_NAME

# The walkthrough's commands, in its order: (tool, arguments...), the run's folders as <set>, <returned> and <adjudicated>, and
# paths of the repository relative to its root. `cp` is the walkthrough's own. tests/test_live_prepare.py parses walkthrough.md and
# holds this to it, so that a step added to the document or changed in it fails there until it is changed here.
WALKTHROUGH: tuple[tuple[str, ...], ...] = (
    ("sai-evalset", "init", "<set>", "--pack", "vn-legal", "--label", "Legal agent example"),
    ("cp", "examples/legal-agent/plan.yaml", "<set>/plan.yaml"),
    ("sai-evalset", "inputs", "<set>", "examples/legal-agent/inputs/status.csv", "--kind", "status"),
    ("sai-evalset", "inputs", "<set>", "examples/legal-agent/inputs/corpus_map.csv", "--kind", "corpus_map"),
    ("sai-evalset", "inputs", "<set>", "examples/legal-agent/inputs/lists.yaml", "--kind", "lists"),
    ("sai-evalset", "mine", "<set>", "examples/legal-agent/traces/session-a.json", "examples/legal-agent/traces/more.jsonl",
     "examples/legal-agent/traces/one-per-file/*.json"),
    ("sai-evalset", "import", "<set>", "examples/legal-agent/questions.csv", "--map",
     "question=Câu hỏi,answer=Trả lời,id=Mã,topic=Lĩnh vực,answered_by=Người trả lời,answered_on=Ngày trả lời"),
    ("cp", "examples/legal-agent/cases/*.yaml", "<set>/cases/"),
    ("sai-evalset", "build", "<set>"),
    ("sai-evalset", "split", "<set>"),
    ("sai-evalset", "sheet", "<set>", "--task", "label", "--labellers", "L1,L2"),
    ("sai-evalset", "sheet", "<set>", "--task", "confirm", "--labellers", "L1,L2"),
    ("python", "examples/legal-agent/fill_sheets.py", "<set>", "<returned>"),
    ("sai-evalset", "merge", "<set>", "<returned>/*.xlsx"),
    ("sai-evalset", "sheet", "<set>", "--task", "adjudicate", "--labellers", "L3"),
    ("python", "examples/legal-agent/fill_sheets.py", "<set>", "<adjudicated>"),
    ("sai-evalset", "merge", "<set>", "<adjudicated>/*.xlsx"),
    ("sai-evalset", "check", "<set>"),
    ("sai-evalset", "card", "<set>"),
)
NAME = "live"  # the --name of the three exports: release/vN/harbor/live/
_WROTE = re.compile(rf"wrote (release/v\d+/harbor/{NAME})/")
TAIL_LINES = 25


def _tokens(template: tuple[str, ...], ctx: Context) -> list[str]:
    """A template's arguments with the run's folders put in for the placeholders, the repository's paths made absolute and each
    glob expanded the way a shell sorts it, at the moment the step runs (a glob of sheets names the sheets that exist by then)."""
    folders = {"<set>": ctx.layout.eval_set, "<returned>": ctx.layout.returned, "<adjudicated>": ctx.layout.adjudicated}
    out: list[str] = []
    for token in template[1:]:
        for placeholder, folder in folders.items():
            if token.startswith(placeholder):
                token = str(folder) + token[len(placeholder):]
                break
        else:
            if token.startswith("examples/"):
                token = str(ctx.repo.root / token)
        if "*" in token:
            matches = sorted(glob.glob(token))
            if not matches:
                raise Refusal(f"{token} matches no file: the walkthrough's step cannot run")
            out.extend(matches)
        else:
            out.append(token)
    return out


def _label(template: tuple[str, ...]) -> str:
    """What a step is called in the progress lines: the tool and its command, and what tells it from another of the same command."""
    if template[0] == "cp":
        return f"cp {Path(template[1]).parent.name}/{Path(template[1]).name}"
    if template[0] == "python":
        return f"python {Path(template[1]).name} (the experts' sheets, to {template[-1].strip('<>')}/)"
    detail = ""
    if "--task" in template:
        detail = f" --task {template[template.index('--task') + 1]}"
    elif template[1] in ("inputs", "mine", "import"):
        detail = f" {Path(template[3]).name}"
    return f"{template[0]} {template[1]}{detail}"


class _Log:
    """prepare.log: each command as it was written, and what it said. The engines are given no key, so none is in it."""

    def __init__(self, handle: TextIO) -> None:
        self.handle = handle

    def command(self, line: str, result: Result | None = None) -> None:
        self.handle.write(f"$ {line}\n")
        if result is not None:
            self.handle.write(result.stdout + result.stderr + f"[exit {result.returncode}]\n")
        self.handle.write("\n")
        self.handle.flush()


def _failed(ctx: Context, label: str, result: Result) -> Refusal:
    said = (result.stdout + result.stderr).strip().splitlines()[-TAIL_LINES:]
    return Refusal(f"{label} failed (exit {result.returncode}):\n" + "\n".join(f"    {line}" for line in said) + "\n"
                   f"the whole of what every command said is in {ctx.layout.prepare_log}. The run folder {ctx.layout.root} is half made: "
                   f"{delete_advice(ctx.layout, ctx.layout.root)} and run `python -m live prepare` again")


def _copy(template: tuple[str, ...], ctx: Context, log: _Log) -> None:
    *sources, target = _tokens(template, ctx)
    log.command(f"cp {' '.join(shlex.quote(s) for s in sources)} {shlex.quote(target)}")
    for source in sources:
        shutil.copy2(source, target)


def prepare(ctx: Context) -> int:
    layout = ctx.layout
    ensure_untracked(layout.root)
    ensure_new_run(layout)
    layout.root.mkdir(mode=0o700, parents=True, exist_ok=True)
    layout.root.chmod(0o700)  # also where an empty folder was already there, with a wider mode: the run holds transcripts
    (layout.root / MARKER).write_text("made by `python -m live prepare`: a run folder of the live runner\n", encoding="utf-8")
    (layout.root / MARKER).chmod(0o600)

    total = len(WALKTHROUGH) + len(SPLITS) + 1
    step = 0

    def announce(label: str) -> None:
        nonlocal step
        step += 1
        ctx.out(f"[{step:>2}/{total}] {label}")

    with os.fdopen(os.open(layout.prepare_log, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600), "a", encoding="utf-8") as handle:
        log = _Log(handle)
        for template in WALKTHROUGH:
            announce(_label(template))
            if template[0] == "cp":
                _copy(template, ctx, log)
                continue
            args = _tokens(template, ctx)
            result = ctx.evalset_python(*args) if template[0] == "python" else ctx.evalset(*args)
            log.command(shlex.join([template[0], *args]), result)
            if result.returncode != 0:
                raise _failed(ctx, _label(template), result)

        suites: dict[str, Path] = {}
        tasks: dict[str, Path] = {}
        for split in SPLITS:
            announce(f"sai-evalset export --split {split} (Harbor tasks, network allowlist: {ctx.settings.host})")
            args = commands.export_args(split, eval_set=layout.eval_set, environment=ctx.repo.environment, mcp=ctx.repo.mcp,
                                        host=ctx.settings.host, name=NAME)
            result = ctx.evalset(*args, umask=TASKS_UMASK)  # the containers read what it writes
            log.command(shlex.join(["sai-evalset", *args]), result)
            if result.returncode != 0:
                raise _failed(ctx, f"sai-evalset export ({split})", result)
            wrote = _WROTE.search(result.stdout)
            if wrote is None:
                raise Refusal(f"sai-evalset export ({split}) did not say where it wrote the tasks (looked for \"wrote release/vN/harbor/"
                              f"{NAME}/\" in its output): the engine's output may have changed. See {layout.prepare_log}")
            folder = layout.eval_set / wrote.group(1)
            if not (folder / "suite.json").is_file() or not (folder / "tasks").is_dir():
                raise Refusal(f"sai-evalset export ({split}) said it wrote {wrote.group(1)}/, which has no suite.json and tasks/ in it")
            suites[split], tasks[split] = folder / "suite.json", folder / "tasks"

        announce("sai-loop init (freezes the suites, the tasks, the ethos and the baseline agent)")
        args = commands.init_args(layout.loop, suites=suites, tasks=tasks, agent=ctx.repo.agent, ethos=ctx.repo.ethos)
        result = ctx.loop(*args)
        log.command(shlex.join(["sai-loop", *args]), result)
        if result.returncode != 0:
            raise _failed(ctx, "sai-loop init", result)

    counts = ", ".join(f"{split} {sum(1 for p in tasks[split].iterdir() if p.is_dir())}" for split in SPLITS)
    ctx.out(f"prepared {layout.root}")
    ctx.out(f"  tasks: {counts} (frozen by sai-loop init in {layout.loop})")
    ctx.out(f"  sealed rules: controls floor {commands.CONTROLS_FLOOR:g} (the engine's default is 0.10; the README says why this example's is "
            "higher)")
    ctx.out(f"  the eval set and its card: {layout.eval_set}; what every command said: {layout.prepare_log}")
    if ctx.settings.api_key is None:
        ctx.out(f"  note: {KEY_NAME} is not set in {ctx.settings.env_file}: `run` will need it (`controls` does not)")
    ctx.out("next:")
    ctx.out("  python -m live controls                          Harbor's oracle and nop on every split (every task must score 1 and 0),")
    ctx.out("                                                   and three agents that use no model on test; add --by \"<your role>\"")
    ctx.out("                                                   to record the five controls, which is a person's step")
    ctx.out("  python -m live run --arm baseline --split dev    the agent under study, on the dev tasks")
    return 0
