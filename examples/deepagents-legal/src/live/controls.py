"""controls: Harbor's oracle and nop on every split's tasks, summarized by the engine, and the verdict on them.

The oracle solves every task from its reference, so each must score 1; nop does nothing, so each must score 0. A task that fails
one is broken (a verifier that cannot be satisfied, or one that passes an answer that is no answer), and the loop is never run on a
broken task: fix it in the eval set and prepare a new run. Neither control calls a model, so no key is given to Harbor and the
trials run four at a time whatever CONCURRENCY says (which is about a hosted model's rate limit).

Two things beyond that are looked for, since they are not in every checkout of the engines. Where sai-eval-set's Harbor export
shipped agents that use no model beside the tasks (controls/sai_controls.py: Abstain, Echo and CiteAll), they run on the test
split too, and a task one of them passes is named as weak. Where `sai-loop` has a `controls` command, which records the five
controls and gates the keep rule on them, the command is shown for the person to take: recording is the person's step, so the
runner takes it only when they give their role with --by.
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path

from . import commands
from .context import Context
from .errors import Refusal
from .layout import SPLITS, delete_advice
from .rules import SplitRules, read_rules, verify_frozen

CONCURRENCY = 4
ARMS = ("oracle", "nop")
WANTED = {"oracle": 1.0, "nop": 0.0}
DEGENERATE = (("abstain", "Abstain"), ("echo", "Echo"), ("cite-all", "CiteAll"))  # the arm's label, and its class in sai_controls
RECORDED = (*ARMS, *(arm for arm, _ in DEGENERATE))  # the five controls `sai-loop controls` records, on the test split


def _shown(reward: float) -> str:
    return f"{reward:g}"


def _trials(summary: Path) -> list[dict]:
    try:
        trials = json.loads(summary.read_text(encoding="utf-8"))["trials"]
        if not isinstance(trials, list):
            raise TypeError
    except (OSError, ValueError, KeyError, TypeError):
        raise Refusal(f"{summary} cannot be read as a summary: delete it and run controls again") from None
    return trials


def judge(arm: str, split: str, rules: SplitRules, summary: Path) -> tuple[int, list[str]]:
    """How many of the split's tasks behaved as the control must, and a line for each that did not."""
    by_task: dict[str, list[dict]] = {}
    for trial in _trials(summary):
        by_task.setdefault(str(trial.get("task")), []).append(trial)
    names = sorted(p.name for p in rules.path.iterdir() if p.is_dir())
    behaved, problems = 0, []
    for name in names:
        found = by_task.get(name)
        if not found:
            problems.append(f"{arm} on {split}: {name} has no trial")
            continue
        bad = []
        for trial in found:
            reward = trial.get("reward")
            if trial.get("void") or reward is None:
                bad.append(f"has no grade (the trial was lost: {trial.get('void_reason') or 'no reason given'})")
            elif reward != WANTED[arm]:
                bad.append(f"scored {_shown(reward)} (must score {_shown(WANTED[arm])})")
        problems.extend(f"{arm} on {split}: {name} {why}" for why in bad)
        behaved += not bad
    return behaved, problems


def passed(summary: Path) -> list[str]:
    """The tasks a control passed: any attempt with a reward of 1."""
    return sorted({str(trial.get("task")) for trial in _trials(summary) if not trial.get("void") and trial.get("reward") == 1})


def _measure(ctx: Context, harbor: str, rules: SplitRules, *, arm: str, agent: str, pythonpath: Path | None = None) -> None:
    """One control on one split: Harbor, then the engine's summary of the job. Skipped where its summary is already in."""
    layout = ctx.layout
    name = f"control-{arm}-{rules.split}"
    job, summary = layout.jobs / name, layout.summaries / f"{name}.json"
    if summary.exists():
        ctx.out(f"{name}: already summarized, skipping")
        return
    if job.exists():
        raise Refusal(f"{job} exists but was never summarized (an interrupted run?): {delete_advice(layout, job)} and run controls again")
    ctx.out(f"harbor -a {agent} on the {rules.split} tasks ({rules.tasks} trials, {CONCURRENCY} at a time)")
    argv = commands.harbor_control(harbor, tasks=rules.path, arm=agent, concurrency=CONCURRENCY, jobs=layout.jobs, job_name=name)
    ran = ctx.harbor_run(argv, key=None, pythonpath=pythonpath)
    if ran.returncode != 0:
        raise Refusal(f"harbor exited {ran.returncode} for {name}: see what it said above; delete {job} and run controls again")
    done = ctx.loop("summarize", str(job), "--run", str(layout.loop), "--split", rules.split, "--arm", arm, "--out", str(summary))
    if done.returncode != 0:
        raise Refusal(f"sai-loop summarize refused {name} (exit {done.returncode}): {done.stderr.strip() or done.stdout.strip()}")


def _record(ctx: Context, by: str | None) -> int:
    """The five controls to `sai-loop controls`, where the engine has the command (asked with --help first): shown for the person to
    take, or taken with their role. Returns 1 where the engine says the suite is gameable."""
    if ctx.loop("controls", "--help").returncode != 0:
        return 0
    layout = ctx.layout
    files = {arm: layout.summaries / f"control-{arm}-test.json" for arm in RECORDED}
    missing = [arm for arm, path in files.items() if not path.is_file()]
    if missing:
        ctx.out(f"`sai-loop controls` records five controls on test (oracle, nop, abstain, echo, cite-all), and they are not recorded "
                f"here: there is no summary of {', '.join(missing)} (the export shipped no agents that use no model, in a controls/ folder "
                "beside the test tasks): export again with a sai-eval-set that ships them")
        return 0
    pairs = [part for arm, path in files.items() for part in ("--summary", f"{arm}={path}")]
    if by is None:
        shown = shlex.join(commands.loop(ctx.uv, ctx.repo.loop_engine, "controls", str(layout.loop), *pairs, "--by", "<your role>"))
        ctx.out("sai-loop records the five controls on test, which is a person's step, so it is not taken for you. To record them:")
        ctx.out(f"  {shown}")
        return 0
    done = ctx.loop("controls", str(layout.loop), *pairs, "--by", by)
    for line in done.stdout.splitlines():
        ctx.out(line)
    if done.returncode == 2:
        raise Refusal(f"sai-loop controls refused (exit 2): {done.stderr.strip() or done.stdout.strip()}")
    if done.returncode == 1:
        ctx.out("controls: FAILED (sai-loop controls reports the suite as gameable, above)")
    return 1 if done.returncode == 1 else 0


def controls(ctx: Context, by: str | None = None) -> int:
    layout = ctx.layout
    layout.require_prepared()
    rules = read_rules(layout)
    harbor = ctx.harbor_path()
    ctx.require_docker()
    verify_frozen(ctx)
    layout.jobs.mkdir(mode=0o700, parents=True, exist_ok=True)
    layout.summaries.mkdir(mode=0o700, parents=True, exist_ok=True)

    splits = [split for split in SPLITS if split in rules]
    for split in splits:
        for arm in ARMS:
            _measure(ctx, harbor, rules[split], arm=arm, agent=arm)
    shipped = rules["test"].path.parent / "controls" if "test" in rules else None
    has_degenerate = shipped is not None and (shipped / "sai_controls.py").is_file()
    if has_degenerate:
        for arm, cls in DEGENERATE:
            _measure(ctx, harbor, rules["test"], arm=arm, agent=f"sai_controls:{cls}", pythonpath=shipped)

    ctx.out("controls: the oracle must score 1 on every task and nop 0")
    ctx.out(f"  {'split':<9}{'tasks':>6}  {'oracle scored 1':<17}{'nop scored 0':<14}")
    problems: list[str] = []
    for split in splits:
        row = {}
        for arm in ARMS:
            behaved, found = judge(arm, split, rules[split], layout.summaries / f"control-{arm}-{split}.json")
            row[arm] = f"{behaved} of {rules[split].tasks}"
            problems.extend(found)
        ctx.out(f"  {split:<9}{rules[split].tasks:>6}  {row['oracle']:<17}{row['nop']:<14}")
    if has_degenerate:
        ctx.out("agents that use no model, on test: a task one of them passes is weak, so read it with the experts")
        for arm, _ in DEGENERATE:
            found = passed(layout.summaries / f"control-{arm}-test.json")
            ctx.out(f"  {arm} passes {len(found)} of {rules['test'].tasks}" + (f": {', '.join(found)}" if found else ""))

    gameable = False if problems else _record(ctx, by) == 1  # a broken suite is not recorded as anything
    if problems:
        ctx.out(f"controls: FAILED ({len(problems)} findings)")
        for line in problems:
            ctx.out(f"  {line}")
        ctx.out("a task that fails a control is broken: fix it in the eval set and prepare a new run; never change the run")
    elif not gameable:
        ctx.out("controls: ok")
        ctx.out("next: python -m live run --arm baseline --split dev")
    return 1 if problems or gameable else 0
