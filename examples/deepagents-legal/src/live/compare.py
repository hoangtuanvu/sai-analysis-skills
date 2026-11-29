"""compare and status: the engine's own commands, given the run's paths so that the user does not have to write them."""

from __future__ import annotations

import re
from pathlib import Path

from .context import Context
from .errors import Refusal
from .layout import SPLITS

SUMMARY = re.compile(r"(?P<arm>.+)-(?P<split>dev|test|holdout)\.json")
# The control summaries `controls` leaves, as <arm>-<split>: the oracle and nop on every split, the three that use no model on test.
FIVE = frozenset({*(f"{arm}-{split}" for arm in ("oracle", "nop") for split in SPLITS), *(f"{arm}-test" for arm in ("abstain", "echo", "cite-all"))})


def parse_candidate(ctx: Context, folder: Path) -> tuple[int, str]:
    """The round and the name of a candidate from its agent folder, <loop>/round-N/candidates/<name>/agent, where `sai-loop card` seeds
    it and where it is edited."""
    try:
        parts = folder.resolve().relative_to(ctx.layout.loop.resolve()).parts
    except ValueError:
        parts = ()
    found = re.fullmatch(r"round-(\d+)", parts[0]) if len(parts) == 4 else None
    if not found or parts[1] != "candidates" or parts[3] != "agent":
        raise Refusal(f"{folder} is not a candidate's agent folder in this run: it is <loop>/round-N/candidates/<name>/agent, in "
                      f"{ctx.layout.loop} (`sai-loop card` makes it)")
    return int(found.group(1)), parts[2]


def compare(ctx: Context, *, candidate: Path, baseline: str) -> int:
    round_, name = parse_candidate(ctx, candidate)
    summaries = {}
    for arm in (baseline, name):
        path = ctx.layout.summaries / f"{arm}-test.json"
        if not path.is_file():
            raise Refusal(f"there is no summary of {arm} on test ({path}): run `python -m live run --arm {arm} --split test"
                          f"{' --agent ' + str(candidate) if arm == name else ''}` first")
        summaries[arm] = path
    done = ctx.loop("compare", str(ctx.layout.loop), "--round", str(round_), "--candidate", name, "--baseline", str(summaries[baseline]),
                    "--against", str(summaries[name]), capture=False)
    if done.returncode == 1 and not (ctx.layout.loop / "controls.json").exists():
        ctx.out("no verdict, and the controls are not recorded: `sai-loop compare` gives none until they are (the engine says so above if "
                "that is why). Recording them is a person's step: `python -m live controls --by \"<your role>\"`")
    return done.returncode


def status(ctx: Context) -> int:
    ctx.out(f"run folder: {ctx.layout.root}")
    done = ctx.loop("status", str(ctx.layout.loop), capture=False)

    measured: dict[str, list[str]] = {}
    controls: set[str] = set()
    for path in sorted(ctx.layout.summaries.glob("*.json")) if ctx.layout.summaries.is_dir() else []:
        found = SUMMARY.fullmatch(path.name)
        if not found:
            continue
        if found.group("arm").startswith("control-"):
            controls.add(f"{found.group('arm')[len('control-'):]}-{found.group('split')}")
        else:
            measured.setdefault(found.group("arm"), []).append(found.group("split"))
    if measured:
        ctx.out("measured so far: " + "; ".join(f"{arm} on {', '.join(sorted(splits, key=SPLITS.index))}" for arm, splits in measured.items()))
    if FIVE <= controls:
        ctx.out("controls: the five are summarized (the oracle and nop on every split, the three that use no model on test): recording "
                "them is a person's step (`python -m live controls --by \"<your role>\"`), and the engine's status above says whether it is done")
    else:
        ctx.out("controls: not all summarized yet (python -m live controls)")
    baseline = measured.get("baseline", [])
    if "dev" not in baseline:
        ctx.out("next with the runner: python -m live run --arm baseline --split dev")
    elif "test" not in baseline:
        ctx.out("next with the runner: python -m live run --arm baseline --split test")
    return done.returncode
