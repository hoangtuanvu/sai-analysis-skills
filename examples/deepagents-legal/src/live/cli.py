"""The command line: `python -m live <step>`.

    prepare    build the eval set, export the Harbor tasks, freeze the loop's run folder
    controls   the five controls: Harbor's oracle and nop on every split (every task must score 1 with one and 0 with the other) and
               three agents that use no model on test; with --by, record them with sai-loop controls
    run        measure an agent on a split with Harbor, then register the summary with sai-loop
    compare    the keep rule for a candidate against the baseline (sai-loop compare, with the run's paths)
    status     where the run is and what it is owed (sai-loop status)

Exit codes: 0 done, 1 a result the step reports (a control that failed; a compare with no verdict), 2 refused or used wrongly.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path

from . import compare, controls, measure, prepare
from .context import make_context
from .errors import Refusal
from .layout import RunLayout
from .notice import tell
from .settings import Settings, load_settings, require_key

ARM = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
DESCRIPTION = """\
The harness-optimization loop on this example, run live. One setup line, NVIDIA_API_KEY=<your key> in the .env beside
the README (.env.example shows it), and these steps, in this order:
"""
EPILOG = """\
The settings come from the .env file and nothing else. A run's files go to RUN_DIR (default
~/.cache/sai-analysis-skills/deepagents-legal/live), outside the repository. The holdout is a person's step: `sai-loop holdout`.
"""


def arm_name(value: str) -> str:
    if not ARM.fullmatch(value):
        raise argparse.ArgumentTypeError("a label of letters, digits, . _ - (at most 64, starting with a letter or a digit)")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m live", description=DESCRIPTION, epilog=EPILOG,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", metavar="step")
    steps.add_parser("prepare", help="build the eval set, export the Harbor tasks, freeze the loop's run folder")
    controls_ = steps.add_parser("controls", help="the five controls: Harbor's oracle and nop on every split (every task must score 1 with "
                                                  "one and 0 with the other) and three agents that use no model on test")
    controls_.add_argument("--by", metavar="ROLE",
                           help="your role, as the person recording the five controls with `sai-loop controls`: your word, since "
                                "recording is a person's step; without it the command is shown, not run")
    run = steps.add_parser("run", help="measure an agent on a split with Harbor, then register the summary with sai-loop")
    run.add_argument("--arm", required=True, type=arm_name, metavar="NAME",
                     help="a label for the agent measured: baseline, or a candidate's name; the job is <NAME>-<split>")
    run.add_argument("--agent", metavar="DIR",
                     help="the agent folder (default: the run's agent under study, the highest round-N/agent of the loop's run)")
    run.add_argument("--split", required=True, choices=("dev", "test"), help="dev or test; the holdout is read by a person's step")
    run.add_argument("--resume", action="store_true",
                     help="continue the job <NAME>-<split> that was stopped part-way (Harbor runs the trials it has not finished), "
                          "then summarize it")
    compare = steps.add_parser("compare", help="the keep rule for a candidate against the baseline (sai-loop compare)")
    compare.add_argument("--candidate", required=True, metavar="DIR",
                         help="the candidate's agent folder in the run: <loop>/round-N/candidates/<name>/agent")
    compare.add_argument("--baseline", default="baseline", type=arm_name, metavar="ARM",
                         help="the arm of the agent under study, measured on test (default: baseline)")
    steps.add_parser("status", help="where the run is and what it is owed (sai-loop status)")
    return parser


def _layout(settings: Settings) -> RunLayout:
    layout = RunLayout(settings.run_dir)
    layout.require_prepared()
    return layout


def dispatch(args: argparse.Namespace) -> int:
    settings = load_settings()
    for warning in settings.warnings:
        tell(f"warning: {warning}")
    if args.step == "run":
        require_key(settings)  # the key first: a missing one is the likeliest mistake, and says what to write where
    if args.step != "prepare":
        _layout(settings)
    ctx = make_context(settings)
    if args.step == "prepare":
        return prepare.prepare(ctx)
    if args.step == "controls":
        return controls.controls(ctx, by=args.by)
    if args.step == "run":
        return measure.run(ctx, arm=args.arm, split=args.split, agent=Path(args.agent) if args.agent else None, resume=args.resume)
    if args.step == "compare":
        return compare.compare(ctx, candidate=Path(args.candidate), baseline=args.baseline)
    return compare.status(ctx)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_:  # argparse: 0 for --help, 2 for a usage error
        return exit_.code if isinstance(exit_.code, int) else 2
    if args.step is None:
        parser.print_usage(sys.stderr)
        return 2
    try:
        return dispatch(args)
    except Refusal as refusal:
        tell(f"error: {refusal}")
        return 2
    except KeyboardInterrupt:
        tell("interrupted")  # said through notice.tell: on a terminal that has gone away a print raises, and the exit code is what is left
        return 130
    except Exception as error:  # a bug: say its type, never its message (a message may quote a path or a line of the settings)
        if os.environ.get("LIVE_DEBUG"):
            raise
        tell(f"error: live {args.step} failed ({type(error).__name__}): run it again with LIVE_DEBUG=1 to see where")
        return 2
