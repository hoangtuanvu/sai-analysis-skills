"""controls: the five controls of the run, summarized by the engine, judged, and (by the person's word) recorded.

Harbor's oracle solves every task from its reference, so each must score 1; nop does nothing, so each must score 0. Both run on every
split. A task that fails one is broken (a verifier that cannot be satisfied, or one that passes an answer that is no answer), and the
loop is never run on a broken task: fix it in the eval set and prepare a new run. Neither calls a model, so no key is given to Harbor
and the trials run four at a time whatever CONCURRENCY says (which is about a hosted model's rate limit).

Three agents the Harbor export ships beside the test tasks, which use no model either, run on the test split as well: Abstain (a polite
refusal), Echo (the question given back) and CiteAll (a window of the corpus's references). A task one of them passes is weak: a
verifier that a reply that is no answer can satisfy. Harbor imports them into its own process, so they are run only from the copy
`sai-loop controls-env` made after holding their two files to the hashes of the run's frozen suite (`Context.verified_controls`), never
from the export's own folder.

`sai-loop controls` records the five (one attempt each) in controls.json and says whether the suite is gameable, at the floor sealed
by `init` (commands.CONTROLS_FLOOR). Recording is the person's step, so the runner takes it only when they give their role with --by,
and otherwise shows the command. Until it is recorded `sai-loop compare` gives no verdict.
"""

from __future__ import annotations

import contextlib
import json
import shlex
from pathlib import Path

from . import commands
from .context import Context
from .errors import Refusal
from .layout import SPLITS, delete_advice
from .rules import SplitRules, read_rules, verify_frozen

CONCURRENCY = 4
ARMS = ("oracle", "nop")  # Harbor's own agents: on every split
WANTED: dict[str, float | None] = {"oracle": 1.0, "nop": 0.0, "abstain": None, "echo": None, "cite-all": None}  # None: any grade, but a grade
DEGENERATE = (("abstain", "Abstain"), ("echo", "Echo"), ("cite-all", "CiteAll"))  # the arm's label, and its class in sai_controls
RECORDED = (*ARMS, *(arm for arm, _ in DEGENERATE))  # the five controls `sai-loop controls` records, in the order it is given them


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
    """How many of the split's tasks behaved as the control must, and a line for each that did not. The oracle must score 1 and nop 0; the
    agents that use no model may score anything (a task one of them passes is weak), but every task must have a trial that was graded:
    real Harbor exits 0 when every trial of a job raised, and a control that measured nothing is no control."""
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
        wanted = WANTED[arm]
        for trial in found:
            reward = trial.get("reward")
            if trial.get("void") or reward is None:
                bad.append(f"has no grade (the trial was lost: {trial.get('void_reason') or 'no reason given'})")
            elif wanted is not None and reward != wanted:
                bad.append(f"scored {_shown(reward)} (must score {_shown(wanted)})")
        problems.extend(f"{arm} on {split}: {name} {why}" for why in bad)
        behaved += not bad
    return behaved, problems


def passed(summary: Path) -> list[str]:
    """The tasks a control passed: any attempt with a reward of 1."""
    return sorted({str(trial.get("task")) for trial in _trials(summary) if not trial.get("void") and trial.get("reward") == 1})


def _summary_of(ctx: Context, arm: str, split: str) -> Path:
    return ctx.layout.summaries / f"control-{arm}-{split}.json"


def _measure(ctx: Context, harbor: str, rules: SplitRules, *, arm: str, agent: str, pythonpath: Path | None = None) -> None:
    """One control on one split: Harbor, then the engine's summary of the job. Skipped where its summary is already in."""
    layout = ctx.layout
    name = f"control-{arm}-{rules.split}"
    job, summary = layout.jobs / name, _summary_of(ctx, arm, rules.split)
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
    """The five controls to `sai-loop controls`: shown for the person to take, or taken with their role. Returns 1 where the engine
    says the suite is gameable."""
    layout = ctx.layout
    pairs = [part for arm in RECORDED for part in ("--summary", f"{arm}={_summary_of(ctx, arm, 'test')}")]
    if by is None:
        shown = shlex.join(commands.loop(ctx.uv, ctx.repo.loop_engine, "controls", str(layout.loop), *pairs, "--by", "<your role>"))
        ctx.out("sai-loop records the five controls on test, which is a person's step, so it is not taken for you; until it is "
                "recorded, `compare` gives no verdict. To record them:")
        ctx.out(f"  {shown}")
        return 0
    done = ctx.loop("controls", str(layout.loop), *pairs, "--by", by)
    for line in done.stdout.splitlines():
        ctx.out(line)
    if done.returncode not in (0, 1):
        raise Refusal(f"sai-loop controls refused (exit {done.returncode}): {done.stderr.strip() or done.stdout.strip() or 'it said nothing'}")
    return done.returncode


def controls(ctx: Context, by: str | None = None) -> int:
    layout = ctx.layout
    layout.require_prepared()
    rules = read_rules(layout)
    if "test" not in rules:
        raise Refusal(f"this run has no test tasks (it has {', '.join(rules)}): the controls are recorded on test")
    harbor = ctx.harbor_path()
    ctx.require_docker()
    verify_frozen(ctx)
    layout.jobs.mkdir(mode=0o700, parents=True, exist_ok=True)
    layout.summaries.mkdir(mode=0o700, parents=True, exist_ok=True)

    splits = [split for split in SPLITS if split in rules]
    owed = [arm for arm, _ in DEGENERATE if not _summary_of(ctx, arm, "test").exists()]
    with contextlib.ExitStack() as stack:
        # the engine checks the three agents before the long runs begin, and only where one of them is still to run
        copy = stack.enter_context(ctx.verified_controls()) if owed else None
        for split in splits:
            for arm in ARMS:
                _measure(ctx, harbor, rules[split], arm=arm, agent=arm)
        for arm, cls in DEGENERATE:
            _measure(ctx, harbor, rules["test"], arm=arm, agent=f"sai_controls:{cls}", pythonpath=copy)

    ctx.out("controls: the oracle must score 1 on every task and nop 0")
    ctx.out(f"  {'split':<9}{'tasks':>6}  {'oracle scored 1':<17}{'nop scored 0':<14}")
    problems: list[str] = []
    for split in splits:
        row = {}
        for arm in ARMS:
            behaved, found = judge(arm, split, rules[split], _summary_of(ctx, arm, split))
            row[arm] = f"{behaved} of {rules[split].tasks}"
            problems.extend(found)
        ctx.out(f"  {split:<9}{rules[split].tasks:>6}  {row['oracle']:<17}{row['nop']:<14}")
    for arm, _ in DEGENERATE:
        problems.extend(judge(arm, "test", rules["test"], _summary_of(ctx, arm, "test"))[1])
    ctx.out("agents that use no model, on test: a task one of them passes is weak, so read it with the experts")
    for arm, _ in DEGENERATE:
        found = passed(_summary_of(ctx, arm, "test"))
        ctx.out(f"  {arm} passes {len(found)} of {rules['test'].tasks}" + (f": {', '.join(found)}" if found else ""))

    if problems:  # a broken suite, or a control that measured nothing, is not recorded as anything
        ctx.out(f"controls: FAILED ({len(problems)} findings)")
        for line in problems:
            ctx.out(f"  {line}")
        ctx.out("a task that fails a control is broken: fix it in the eval set and prepare a new run; never change the run")
        if any("has no grade" in line or "has no trial" in line for line in problems):
            ctx.out("a trial that has no grade is Harbor's, not the task's: read the trial's log in jobs/, delete the job's folder there and "
                    "its summary in summaries/, and run controls again")
        return 1
    if _record(ctx, by) == 1:
        ctx.out("controls: FAILED (sai-loop controls says the suite is gameable, above)")
        ctx.out("a task a control passes is weak: fix it with the experts and prepare a new run (the tasks of a run never change); "
                "`compare` gives no verdict on this run until then, unless the person who owns it compares with --without-controls "
                "REASON --by ROLE")
        return 1
    ctx.out("controls: ok (recorded)" if by is not None else "controls: ok so far (the five are not recorded yet)")
    ctx.out("next: python -m live run --arm baseline --split dev")
    return 0
