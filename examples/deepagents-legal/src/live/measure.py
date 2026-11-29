"""run: measure an agent on a split with Harbor, then have the engine make and register the summary.

Harbor's langgraph agent runs the agent folder as a project, on the split's tasks, with the model and endpoint in the settings and
the key by name (commands.harbor_agent). The attempts are the run's own: what `sai-loop init` registered for the split (1 on dev, 4
on test). A job is measured once under its name, <arm>-<split>: a second measurement of the same agent is a new arm, since a
summary is evidence and the engine never overwrites one.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path

from . import candidates, commands
from .context import Context
from .errors import Refusal
from .layout import delete_advice
from .rules import check_agent, check_host, latest_agent, read_rules, verify_frozen
from .secret import files_holding

CALLS_PER_TRIAL = (4, 12)  # a rough range for a Deep Agents run on one legal question: a plan, a search or two, a provision, the answer


def _plural(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def _result_line(summary: Path, arm: str, split: str) -> tuple[str, int]:
    """What the summary holds, for one line: trials, passes (reward 1) and the trials the infrastructure lost."""
    try:
        trials = json.loads(summary.read_text(encoding="utf-8"))["trials"]
    except (OSError, ValueError, KeyError, TypeError):
        return f"{arm} on {split}: summary written ({summary})", 0
    void = sum(1 for trial in trials if trial.get("void"))
    graded = [trial for trial in trials if not trial.get("void")]
    passed = sum(1 for trial in graded if trial.get("reward") == 1)
    share = f" ({100 * passed / len(graded):.0f}%)" if graded else ""
    return f"{arm} on {split}: {_plural(len(trials), 'trial', 'trials')}, {passed} passed{share}, {void} void; summary {summary}", void


def trial_errors(job: Path) -> tuple[int, Counter[str], Path | None]:
    """The trials of a job, those that ended with an exception and its type (never its message, which may quote a request), and the log
    of one of them. An agent that cannot reach its model exits with an error in each trial, and Harbor counts that as the agent failing
    its task: no trial is void, and every reward is 0."""
    total = 0
    kinds: Counter[str] = Counter()
    example: Path | None = None
    for result in sorted(job.glob("*/result.json")):
        total += 1
        try:
            info = json.loads(result.read_text(encoding="utf-8"))["exception_info"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        kind = info.get("exception_type") if isinstance(info, dict) else None
        if isinstance(kind, str) and kind:
            kinds[re.sub(r"[^\w.-]", "?", kind)[:80]] += 1
            example = example or result.parent / "agent" / "langgraph-run.log"
    return total, kinds, example


def _job_agent(job: Path) -> Path:
    """The agent folder a job ran, from its config.json (Harbor writes the agent's kwargs there): what a continued job is summarized as."""
    try:
        project = json.loads((job / "config.json").read_text(encoding="utf-8"))["agents"][0]["kwargs"]["project_path"]
        if not isinstance(project, str) or not project:
            raise TypeError
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        raise Refusal(f"{job / 'config.json'} does not say which agent the job ran (agents[0].kwargs.project_path), so the job cannot be "
                      f"continued by guessing: delete {job} and run the step again") from None
    return Path(project)


def run(ctx: Context, *, arm: str, split: str, agent: Path | None, resume: bool = False) -> int:
    key = ctx.require_key()
    layout = ctx.layout
    layout.require_prepared()
    rules = read_rules(layout)
    if split not in rules:
        raise Refusal(f"this run has no {split} tasks: it has {', '.join(rules)}")
    split_rules = rules[split]

    job_name = f"{arm}-{split}"
    job, summary = layout.jobs / job_name, layout.summaries / f"{job_name}.json"
    if summary.exists():
        raise Refusal(f"{job_name} was measured already ({summary}): a summary is evidence and is never overwritten, so give another "
                      "--arm name for another measurement of the same agent")
    if resume:
        if agent is not None:
            raise Refusal("--agent is not given with --resume: the job's own config.json says which agent it ran")
        if not job.is_dir():
            raise Refusal(f"there is no job {job_name} to continue ({job}): run the step without --resume to measure it")
        folder = _job_agent(job)
    else:
        if job.exists():
            raise Refusal(f"{job_name} was measured already ({job}): another measurement of the same agent is another --arm name, and a "
                          "job that was stopped part-way is continued with --resume")
        # Harbor runs from the repository's root, so a folder given relative to where the command was typed is made absolute here
        folder = Path(os.path.abspath(agent)) if agent is not None else latest_agent(layout)
    check_agent(folder)
    cleared = candidates.require_scanned(ctx, folder)  # a candidate gets the key only after a clean scan of this very tree
    if cleared.executables:
        ctx.out("this candidate adds or changes executable files, which run inside the agent's process with the key in reach: scan-diff "
                "holds a candidate to its lever, and cannot say that code is safe, so read each one before this run: "
                + ", ".join(cleared.executables))
    check_host(ctx, split_rules)
    harbor = ctx.harbor_path()
    docker = ctx.require_docker()
    if "Docker Desktop" in docker:
        ctx.out(f"note: this Docker is Docker Desktop, which cannot enforce Harbor's per-container network rules, so the agent's network "
                f"allowlist ({ctx.settings.host}) is not enforced here: the container can reach any host. Colima, or a Linux Docker host, "
                "can enforce it")
    verify_frozen(ctx)
    layout.jobs.mkdir(mode=0o700, parents=True, exist_ok=True)
    layout.summaries.mkdir(mode=0o700, parents=True, exist_ok=True)

    trials = split_rules.tasks * split_rules.attempts
    low, high = (trials * n for n in CALLS_PER_TRIAL)
    verb = "continuing" if resume else "measuring"
    ctx.out(f"{verb} {arm} on {split}: {_plural(split_rules.tasks, 'task', 'tasks')} x {_plural(split_rules.attempts, 'attempt', 'attempts')} "
            f"= {_plural(trials, 'trial', 'trials')}, {ctx.settings.concurrency} at a time; agent {folder}")
    ctx.out(f"  model {ctx.settings.model} at {ctx.settings.host}: each trial makes several model calls (about {CALLS_PER_TRIAL[0]} to "
            f"{CALLS_PER_TRIAL[1]}), so roughly {low} to {high} model calls; a hosted endpoint may limit the rate, and CONCURRENCY in "
            f"{ctx.settings.env_file} is the knob")
    if resume:
        argv = commands.harbor_resume(harbor, job)
    else:
        argv = commands.harbor_agent(harbor, tasks=split_rules.path, agent=folder, model=ctx.settings.model, base_url=ctx.settings.base_url,
                                     attempts=split_rules.attempts, concurrency=ctx.settings.concurrency, jobs=layout.jobs, job_name=job_name)
    cleared.check_unchanged()
    ran = ctx.harbor_run(argv, key)

    leaks = files_holding(layout.root, key)
    if leaks:
        names = ", ".join(str(path.relative_to(layout.root)) for path in leaks[:5]) + (f" and {len(leaks) - 5} more" if len(leaks) > 5 else "")
        raise Refusal(f"your key is in {len(leaks)} file(s) of the run ({names}): treat it as exposed, rotate it, and delete those "
                      "files before the run goes anywhere; nothing more is made of this job")
    if ran.returncode != 0:
        raise Refusal(f"harbor exited {ran.returncode} for {job_name}: see what it said above. The job's folder is {job}: continue it with "
                      "--resume, or delete it and run the step again, or give another --arm name")

    total, kinds, example = trial_errors(job)
    failed = sum(kinds.values())
    said = (f"{failed} of {total} trials ended with an error in the agent ({', '.join(f'{kind} {n}' for kind, n in kinds.most_common())}): "
            f"a wrong key, a model id the endpoint does not know or an endpoint that cannot be reached looks like this. Read one trial's "
            f"log: {example}")
    if total and failed == total:
        ctx.out(said)
        ctx.out(f"measured nothing, so no summary is made of it: check NVIDIA_API_KEY, MODEL and BASE_URL in {ctx.settings.env_file}, then "
                f"{delete_advice(layout, job)} and run the step again")
        return 1

    done = ctx.loop("summarize", str(job), "--run", str(layout.loop), "--split", split, "--arm", arm, "--agent", str(folder), "--out", str(summary))
    for line in done.stdout.splitlines():
        ctx.out(line)
    if done.returncode != 0:
        raise Refusal(f"sai-loop summarize refused the job (exit {done.returncode}): {done.stderr.strip() or done.stdout.strip()}")

    line, void = _result_line(summary, arm, split)
    ctx.out(line)
    if failed:
        ctx.out(f"warning: {said}")
    if void:
        ctx.out(f"{_plural(void, 'trial was', 'trials were')} lost to the infrastructure and count for nothing: compare gives no verdict "
                "until none is void, so measure again under a new --arm name")
    ctx.out("next: python -m live status")
    return 0
