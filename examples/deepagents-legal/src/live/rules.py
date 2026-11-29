"""What the live steps read of a prepared run: the sealed rules, the agent under study, the tasks' network policy, the frozen check.

`sai-loop init` seals the rules into <loop>/frozen/rules.json (the folder of each split's tasks and how many there are, and the
attempts of each split), and `sai-loop verify-frozen` holds every sealed file to its hash. The live steps read the sealed copy, and
check it is still whole before they measure anything.
"""

from __future__ import annotations

import json
import os
import re
import stat
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .context import Context
from .errors import Refusal
from .layout import RunLayout


# What Harbor's langgraph agent leaves out when it stages a project into a trial (agents/installed/langgraph.py, _IGNORE_NAMES).
LEFT_OUT = frozenset({".git", ".hg", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", ".venv", "__pycache__", "node_modules"})


@dataclass(frozen=True)
class SplitRules:
    split: str
    path: Path  # the folder of the split's Harbor tasks
    tasks: int
    attempts: int  # what the run registered for a measurement of this split


def read_rules(layout: RunLayout) -> dict[str, SplitRules]:
    try:
        sealed = json.loads(layout.rules_json.read_text(encoding="utf-8"))
        found = {
            split: SplitRules(split, Path(entry["path"]), int(entry["tasks"]), int(sealed["attempts"][split]))
            for split, entry in sealed["tasks"].items()
        }
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise Refusal(f"{layout.rules_json} cannot be read as the loop's sealed rules: the run is not whole, so start a new one with "
                      "`python -m live prepare`") from None
    return found


def verify_frozen(ctx: Context) -> None:
    """Refusal, with the engine's own lines, where anything sealed at init (the tasks, the suites, the ethos, the rules, the baseline
    agent) is not as it was: nothing measured after such a change can be trusted."""
    done = ctx.loop("verify-frozen", str(ctx.layout.loop))
    if done.returncode != 0:
        said = "\n".join(f"    {line}" for line in (done.stdout + done.stderr).strip().splitlines()[-15:])
        raise Refusal(f"something sealed at prepare has changed, so nothing is measured:\n{said}\nrestore it, or start a new run with "
                      "`python -m live prepare` and another RUN_DIR")


def latest_agent(layout: RunLayout) -> Path:
    """The agent under study: the highest round-N/agent of the loop's run (round 0 is the baseline; each accept adds the next)."""
    rounds = []
    for folder in layout.loop.glob("round-*"):
        found = re.fullmatch(r"round-(\d+)", folder.name)
        if found and (folder / "agent").is_dir():
            rounds.append((int(found.group(1)), folder / "agent"))
    if not rounds:
        raise Refusal(f"{layout.loop} has no round-N/agent folder: the run is not whole, so start a new one with `python -m live prepare`")
    return max(rounds)[1]


def check_agent(folder: Path) -> None:
    missing = [name for name in ("langgraph.json", "agent.yaml") if not (folder / name).is_file()]
    if not folder.is_dir() or missing:
        raise Refusal(f"{folder} is not an agent folder (it must hold langgraph.json and agent.yaml; missing: "
                      f"{', '.join(missing) if folder.is_dir() else 'the folder'})")
    closed = _closed_to_others(folder)
    if closed:
        shown = ", ".join(closed[:5]) + (f" and {len(closed) - 5} more" if len(closed) > 5 else "")
        raise Refusal(f"{shown} in {folder} cannot be read by other users, and the agent runs in the container as another user than "
                      f"yours: the trial would die on `Permission denied` after it has started (a strict umask makes such files). "
                      f"Run `chmod -R a+rX {folder}`")


def _closed_to_others(folder: Path) -> list[str]:
    """The files of an agent folder that others cannot read, and the folders they cannot enter (Harbor stages the project into the
    container with its modes). Not the folders Harbor leaves out when it stages one, nor a link."""
    if os.name != "posix":
        return []
    found = []
    for where, names, files in os.walk(folder, followlinks=False):
        names[:] = [name for name in names if not name.startswith(".env") and name not in LEFT_OUT]
        for name in (*names, *(name for name in files if not name.startswith(".env"))):
            path = Path(where, name)
            if path.is_symlink():
                continue
            mode = path.stat().st_mode
            if not mode & stat.S_IROTH or (path.is_dir() and not mode & stat.S_IXOTH):
                found.append(path.relative_to(folder).as_posix())
    return sorted(found)


def check_host(ctx: Context, rules: SplitRules) -> None:
    """Refusal where the tasks were exported for another model endpoint than BASE_URL names now. The tasks freeze their network
    allowlist at prepare; a BASE_URL changed since would run the agent on a policy that does not say so."""
    tasks = sorted(path for path in rules.path.iterdir() if path.is_dir()) if rules.path.is_dir() else []
    if not tasks:
        raise Refusal(f"{rules.path} holds no task: the run is not whole, so start a new one with `python -m live prepare`")
    try:
        agent = tomllib.loads((tasks[0] / "task.toml").read_text(encoding="utf-8")).get("agent", {})
    except (OSError, ValueError):
        raise Refusal(f"{tasks[0] / 'task.toml'} cannot be read") from None
    allowed = agent.get("allowed_hosts", []) if agent.get("network_mode") == "allowlist" else None
    if allowed is not None and ctx.settings.host not in allowed:
        raise Refusal(f"the {rules.split} tasks were exported for the endpoint host {', '.join(map(str, allowed)) or 'none'}, and BASE_URL "
                      f"in {ctx.settings.env_file} is the host {ctx.settings.host}: the tasks freeze their network allowlist, so set "
                      "BASE_URL back, or run `python -m live prepare` again with another RUN_DIR")
