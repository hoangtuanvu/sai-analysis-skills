"""A stand-in for the parts of Harbor 0.27.0 that the control agents use, so that the module the export ships can be imported
and run here without Harbor.

Harbor's `BaseAgent` is what a custom agent subclasses: Harbor builds it as `agent_class(logs_dir=..., model_name=...,
**kwargs)` and awaits `setup(environment)` and `run(instruction, environment, context)`. The environment's `exec` and
`upload_file` are the two calls a control makes. The real thing is tests/test_harbor_integration.py, which runs the same
module under Harbor and Docker where they are there; this is what the rest of the suite can hold it to without them.
"""
from __future__ import annotations

import importlib.util
import shutil
import sys
import types
from pathlib import Path
from types import SimpleNamespace


class FakeCapabilities:
    """harbor.agents.capabilities.AgentCapabilities: what an agent says it can do. Every one is False unless the agent declares it,
    and Harbor refuses to start an agent on a task that needs one it lacks (a task that configures an MCP server needs mcp_servers)."""

    FIELDS = ("base_url", "atif", "resume", "load_native_trajectory", "load_atif_trajectory", "handoff", "native_config",
              "native_web_tools", "reasoning_effort", "windows", "skills", "mcp_servers", "mcp_http_headers")

    def __init__(self, **declared):
        unknown = set(declared) - set(self.FIELDS)
        assert not unknown, f"AgentCapabilities has no field {sorted(unknown)} (extra='forbid' in Harbor 0.27.0)"
        for name in self.FIELDS:
            setattr(self, name, bool(declared.get(name, False)))


class FakeBaseAgent:
    """Harbor's BaseAgent as a custom agent sees it: the constructor's arguments, and the methods it implements."""

    capabilities = FakeCapabilities()

    def __init__(self, logs_dir, model_name=None, logger=None, mcp_servers=None, skills_dir=None, *, extra_env=None,
                 base_url=None, **kwargs):
        self.logs_dir = Path(logs_dir)
        self.model_name = model_name
        self.extra_env = dict(extra_env or {})
        self.options = kwargs

    @staticmethod
    def name() -> str:
        raise NotImplementedError

    def version(self) -> str | None:
        raise NotImplementedError

    async def setup(self, environment) -> None:
        raise NotImplementedError

    async def run(self, instruction, environment, context) -> None:
        raise NotImplementedError


class FakeEnvironment:
    """A task's container as a folder: `exec` records the command, `upload_file` copies a host file into the folder."""

    def __init__(self, root: Path, *, fail: bool = False) -> None:
        self.root = Path(root)
        self.commands: list[str] = []
        self.uploads: list[tuple[str, str]] = []
        self.fail = fail

    def path(self, target: str) -> Path:
        return self.root / target.lstrip("/")

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        self.commands.append(command)
        if self.fail:
            return SimpleNamespace(return_code=1, stdout="", stderr="no space left on device")
        if command.startswith("mkdir -p "):
            self.path(command.removeprefix("mkdir -p ").strip()).mkdir(parents=True, exist_ok=True)
        return SimpleNamespace(return_code=0, stdout="", stderr="")

    async def upload_file(self, source_path, target_path) -> None:
        self.uploads.append((str(source_path), target_path))
        target = self.path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source_path, target)


def install_fake_harbor(monkeypatch, *, capabilities: bool = True) -> None:
    """Put `harbor.agents.base.BaseAgent` (and `harbor.agents.capabilities.AgentCapabilities`, which a Harbor from before capabilities
    were declared lacks: `capabilities=False`) where a custom agent imports them from, for the length of the test."""
    package = types.ModuleType("harbor")
    agents = types.ModuleType("harbor.agents")
    base = types.ModuleType("harbor.agents.base")
    base.BaseAgent = FakeBaseAgent
    package.agents, agents.base = agents, base
    modules = [("harbor", package), ("harbor.agents", agents), ("harbor.agents.base", base)]
    if capabilities:
        declared = types.ModuleType("harbor.agents.capabilities")
        declared.AgentCapabilities = FakeCapabilities
        agents.capabilities = declared
        modules.append(("harbor.agents.capabilities", declared))
    else:
        monkeypatch.delitem(sys.modules, "harbor.agents.capabilities", raising=False)
    for name, module in modules:
        monkeypatch.setitem(sys.modules, name, module)


def load_controls(folder: Path, monkeypatch, name: str = "sai_controls", *, capabilities: bool = True):
    """The module an export wrote to `folder`, imported the way Harbor imports a custom agent (by its file's own name), over
    the stand-in for Harbor."""
    install_fake_harbor(monkeypatch, capabilities=capabilities)
    spec = importlib.util.spec_from_file_location(name, Path(folder) / "sai_controls.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def drive(coroutine):
    """Run a coroutine that awaits nothing that suspends, to its end, and give its result. The suite's `no_network` fixture
    makes any socket raise, and an event loop opens one for its self-pipe: the fake environment never suspends, so the
    coroutine needs no loop."""
    try:
        coroutine.send(None)
    except StopIteration as done:
        return done.value
    coroutine.close()
    raise RuntimeError("the agent awaited something that suspends: the fake environment never does")


def run_agent(agent, instruction: str, root: Path, *, fail: bool = False):
    """Run a control agent on an instruction in a fake container rooted at `root`: the environment it ran in."""
    environment = FakeEnvironment(root, fail=fail)
    drive(agent.setup(environment))
    drive(agent.run(instruction, environment, SimpleNamespace(metadata=None)))
    return environment
