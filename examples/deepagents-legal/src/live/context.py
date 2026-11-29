"""What a step works with: the settings, the checkout, the run's folders, and a way to start a process.

A step never starts a process itself: it asks its Context, which gives each kind of process its own environment (commands.py)
and lets a test stand a fake runner in its place.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from . import commands
from .errors import Refusal
from .layout import RunLayout
from .proc import PRIVATE_UMASK, Result, Runner, run_process
from .repo import Repo
from .secret import Secret
from .settings import Settings, require_key


# Harbor's files are not private by mode. It uploads what it wrote on the host (the runner script, the agent's project) into the task's
# container with the modes they have, and the agent runs there as an ordinary user, who cannot read a file of mode 600: with a umask of
# 077 a trial died on "Permission denied: /installed-agent/langgraph_runner.py". The folders the run keeps them in are 0700 instead.
HARBOR_UMASK = 0o022
# The tasks the export writes are read in the same way: Harbor copies them into the containers (solve.sh, the verifier, the world the
# image is built from) with their modes, for an ordinary user there. An end-to-end run found the oracle failing with `exit 126` on every
# task of an export made with a umask of 077. Everything else the engines write stays 077: it is for the user alone.
TASKS_UMASK = 0o022


def _print(text: str) -> None:
    print(text, flush=True)


def _print_error(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


@dataclass
class Context:
    settings: Settings
    repo: Repo
    layout: RunLayout
    run: Runner
    uv: str
    harbor: str | None = None  # the harbor executable, once found
    environ: Mapping[str, str] = field(default_factory=lambda: dict(os.environ), repr=False)  # the caller's: never in a repr or a traceback
    out: Callable[[str], None] = _print
    err: Callable[[str], None] = _print_error

    # --- the engines -----------------------------------------------------------------------------------------------------

    def evalset(self, *args: str, umask: int = PRIVATE_UMASK) -> Result:
        """sai-evalset, captured, from the repository root, on the walkthrough's date."""
        return self.run(commands.evalset(self.uv, self.repo.evalset_engine, *args), env=commands.engine_env(self.environ, today=True),
                        cwd=self.repo.root, capture=True, umask=umask)

    def evalset_python(self, script: str, *args: str) -> Result:
        return self.run(commands.evalset_python(self.uv, self.repo.evalset_engine, script, *args), env=commands.engine_env(self.environ),
                        cwd=self.repo.root, capture=True)

    def loop(self, *args: str, capture: bool = True) -> Result:
        return self.run(commands.loop(self.uv, self.repo.loop_engine, *args), env=commands.engine_env(self.environ), cwd=self.repo.root,
                        capture=capture)

    # --- Harbor and Docker -----------------------------------------------------------------------------------------------

    def harbor_path(self) -> str:
        """The harbor executable: HARBOR_BIN in the settings file, else the one on PATH. Refusal, saying how to get one, where neither is."""
        if self.harbor is not None:
            return self.harbor
        named = self.settings.harbor_bin
        if named is not None:
            if not (named.is_file() and os.access(named, os.X_OK)):
                raise Refusal(f"HARBOR_BIN in {self.settings.env_file} names {named}, which is not an executable file")
            self.harbor = str(named)
        else:
            found = shutil.which("harbor", path=self.environ.get("PATH"))
            if found is None:
                raise Refusal("Harbor is not installed (no `harbor` on PATH): install it with `uv tool install harbor==0.27.0` (the "
                              f"version this example was run with), or put the path of its executable on a HARBOR_BIN= line in {self.settings.env_file}")
            self.harbor = found
        return self.harbor

    @contextlib.contextmanager
    def private_cwd(self) -> Iterator[Path]:
        """An empty folder of the run's own (mode 0700, made for one command and removed after it): Harbor's working folder.

        Harbor loads `<cwd>/.env.local` into its own environment (cli/jobs.py, 0.27.0), and its langgraph agent forwards
        ANTHROPIC_API_KEY, LANGSMITH_API_KEY, LANGSMITH_TRACING and a dozen more by name from that environment into the agent's
        container, where a candidate's middleware.py runs. The short environment the runner gives Harbor keeps the caller's own keys
        out, and a `.env.local` in the folder Harbor starts in puts them back: the runner used to start it in the repository's
        root, where a developer's .env.local is likely to be. Every path Harbor is given is absolute, so it needs no folder of its own."""
        self.layout.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix="harbor-cwd-", dir=self.layout.root))  # mkdtemp makes it 0700
        try:
            yield folder
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def harbor_run(self, argv: list[str], key: Secret | None, *, pythonpath: Path | None = None) -> Result:
        """Harbor, with its own environment, in an empty folder of its own, and its live progress on the caller's terminal."""
        with self.private_cwd() as cwd:
            return self.run(argv, env=commands.harbor_env(self.environ, key, pythonpath=pythonpath), cwd=cwd, capture=False,
                            umask=HARBOR_UMASK)

    @contextlib.contextmanager
    def verified_controls(self) -> Iterator[Path]:
        """The three agents that use no model, as the engine checked them: the folder to put on Harbor's PYTHONPATH.

        Harbor imports `sai_controls` into its own process, which has the caller's keys and the Docker socket, so it is never pointed at
        the export's own folder, which anything may have changed since. `sai-loop controls-env` holds the two files there to the hashes
        the run's frozen suite names and copies the very bytes it hashed into a new folder only the user can enter. The copy is made for
        one step, inside a folder of the run's own, and removed after it: nothing of it is left to be trusted later. Refusal, with the
        engine's own words, where the controls are not what the run froze (or the export shipped none)."""
        self.layout.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        parent = Path(tempfile.mkdtemp(prefix="controls-env-", dir=self.layout.root))  # mkdtemp makes it 0700; the engine makes <parent>/controls
        try:
            made = self.loop("controls-env", str(self.layout.loop), "--out", str(parent / "controls"))
            if made.returncode != 0:
                raise Refusal(f"sai-loop controls-env refused (exit {made.returncode}), so the agents that use no model are not run: "
                              f"{made.stderr.strip() or made.stdout.strip() or 'it said nothing'}")
            yield parent / "controls"
        finally:
            shutil.rmtree(parent, ignore_errors=True)

    def require_docker(self) -> str:
        """Refusal where Docker is not running; else the operating system Docker reports (`Docker Desktop`, `Ubuntu 24.04 LTS`...)."""
        done = self.run(["docker", "info", "--format", "{{.OperatingSystem}}"], env=commands.harbor_env(self.environ, None),
                        cwd=self.repo.root, capture=True)
        if done.returncode != 0:
            raise Refusal("Docker is not running (`docker info` failed): start Docker Desktop, then run the step again")
        return done.stdout.strip()

    def require_key(self) -> Secret:
        return require_key(self.settings)


def make_context(settings: Settings, *, runner: Runner = run_process, environ: Mapping[str, str] | None = None,
                 out: Callable[[str], None] | None = None, err: Callable[[str], None] | None = None) -> Context:
    env = dict(os.environ if environ is None else environ)
    uv = shutil.which("uv", path=env.get("PATH"))
    if uv is None:
        raise Refusal("uv is not on PATH: the engines are started with it (https://docs.astral.sh/uv/)")
    return Context(settings=settings, repo=Repo.find(), layout=RunLayout(settings.run_dir), run=runner, uv=uv, environ=env,
                   out=out or _print, err=err or _print_error)
