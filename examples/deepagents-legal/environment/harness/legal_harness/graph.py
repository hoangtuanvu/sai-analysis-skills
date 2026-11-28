"""make_graph(config, agent_dir): Harbor's langgraph agent calls it, once per trial, to get the graph it runs.

Harbor's runner passes `config["configurable"]` the run's model ("openai:<id>"), `model_kwargs` (the endpoint's
base_url), the task's `mcp_servers`, `skills_dir` and `thread_id`. The agent itself is the agent folder: agent.yaml,
tools.yaml, skills/ and middleware.py. When the run ends the harness writes the artifact contract (artifacts.py).

make_graph returns an async context manager, which Harbor's runner supports: the MCP sessions stay open for the
whole run and close after it.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import runpy
import signal
import traceback
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, AsyncExitStack
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from deepagents import create_deep_agent
from deepagents.backends import BackendProtocol, CompositeBackend, FilesystemBackend, StateBackend
from deepagents.middleware.filesystem import FilesystemPermission
from deepagents.middleware.subagents import GENERAL_PURPOSE_SUBAGENT
from langchain.agents.middleware import AgentMiddleware, ModelCallLimitMiddleware
from langchain.chat_models import init_chat_model
from langchain_core.tools import BaseTool
from langsmith import tracing_context

from legal_harness.agent_folder import AgentFolder, check_skills, load_agent_folder
from legal_harness.artifacts import ToolCallRecorder, artifacts_dir, final_answer_of, write_artifacts, write_calls
from legal_harness.errors import HarnessError, describe_error
from legal_harness.flags import flag
from legal_harness.relay import URL_QUERY_SECRET, relay_config, relay_session, settings
from legal_harness.tools import ToolGate, ToolSetError, apply_overrides, load_mcp_tools

log = logging.getLogger(__name__)

# What the run needed to build the agent, and may hold a credential (model_kwargs can carry an api_key): none of it
# goes into the config the agent runs with, where tracing and callbacks would see it.
BUILD_ONLY = ("model", "model_kwargs", "mcp_servers")

# The steps (model calls and tool rounds) the main agent's run may take. Deep Agents sets 9,999, so a looping agent would
# run to the trial's timeout. 100 is about fifty tool rounds, more than a question of this kind needs; `recursion_limit` in
# agent.yaml sets another (5 to 1000).
DEFAULT_RECURSION_LIMIT = 100


def model_call_limit(recursion_limit: int) -> int:
    """The model calls that fit in `recursion_limit` steps, a call and its tool round being two steps. It bounds each
    subagent's run: a subagent has a graph of its own, which LangChain binds to 9,999 steps and Deep Agents lets win over
    the run's recursion limit, so the limit does not reach it and a looping subagent would run to the trial's timeout."""
    return (recursion_limit + 1) // 2


AGENT_SKILLS = "/skills/agent/"  # the agent folder's skills/, as the agent sees them
TASK_SKILLS = "/skills/task/"  # the task's own skills_dir, when Harbor gives one


# What makes a name a credential's: a word in it. A name is split at anything that is not a letter or a digit and at the
# step from lower to upper case of camelCase, so that `max_tokens` (a count) and `tiktoken_model_name` (a model) are not
# `token`, while `X-Gateway-Key`, `Ocp-Apim-Subscription-Key`, `apiKey`, `access_token`, `X-Auth` and `Cookie` are. The parts
# are distinctive enough to count inside a word run together (`apikey`, `accesstoken`).
CREDENTIAL_WORDS = frozenset(
    {
        "key", "keys", "secret", "secrets", "token", "password", "passwd", "pwd", "passphrase", "auth", "authorization",
        "bearer", "credential", "credentials", "cookie", "cookies", "jwt", "signature",
    }
)  # fmt: skip
CREDENTIAL_PARTS = (
    "apikey", "secret", "passw", "credential", "authoriz", "bearer", "cookie", "accesstoken", "authtoken", "apitoken",
    "idtoken", "refreshtoken", "accesskey", "privatekey", "subscriptionkey",
)  # fmt: skip
NAME_WORDS = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")
KEY_HINT = (
    "the model's key is the OPENAI_API_KEY variable in your shell, which Harbor forwards to the container by name "
    "(Harbor writes a run's kwargs and base_url into config.json beside the job)"
)


def credential_name(name: object) -> bool:
    """Whether a key or a header name is a credential's, by the words in it."""
    text = str(name)
    return bool({word.lower() for word in NAME_WORDS.findall(text)} & CREDENTIAL_WORDS) or any(
        part in text.lower() for part in CREDENTIAL_PARTS
    )


def refuse_credential_names(where: str, value: Any) -> None:
    """Refuse a mapping key named like a credential, at any depth (a header in default_headers, a key in extra_body, in a
    list of mappings). The error names the path of the key and never a value."""
    if isinstance(value, Mapping):
        for key, inner in value.items():
            path = f"{where}.{key}"
            if credential_name(key):
                raise HarnessError(f"{path} is named like a credential: {KEY_HINT}")
            refuse_credential_names(path, inner)
    elif isinstance(value, (list, tuple)):
        for position, inner in enumerate(value):
            refuse_credential_names(f"{where}[{position}]", inner)


def check_model_kwargs(kwargs: Mapping[str, Any]) -> None:
    """Refuse a credential in model_kwargs, in a header there, or in base_url: a key passed that way is a key on disk.
    Errors name the key or header, never its value."""
    refuse_credential_names("model_kwargs", kwargs)
    url = kwargs.get("base_url")
    if isinstance(url, str):
        try:
            parts = urlsplit(url)
            userinfo = parts.username is not None or parts.password is not None or "@" in parts.netloc
        except ValueError:
            raise HarnessError("model_kwargs.base_url is not a URL") from None
        if userinfo:
            raise HarnessError(f"model_kwargs.base_url carries credentials in its userinfo: {KEY_HINT}")
        if re.search(URL_QUERY_SECRET, url):
            raise HarnessError(f"model_kwargs.base_url carries a credential in its query: {KEY_HINT}")


def check_configurable(configurable: Mapping[str, Any]) -> None:
    """Refuse a credential in the rest of the run's configurable (`--ak configurable=...`), as in model_kwargs: Harbor
    records a run's kwargs in config.json beside the job, and the run's callbacks see what is left. model_kwargs has its own
    check, and the MCP servers are Harbor's to check (their header names are credentials' by design; their values are only
    templates)."""
    refuse_credential_names("configurable", {k: v for k, v in configurable.items() if k not in ("model_kwargs", "mcp_servers")})


def tracing_off() -> AbstractContextManager[Any]:
    """LangChain's own tracing is off for the run, whatever the shell exports: Harbor forwards LANGSMITH_* from the host
    into the container, and LangChain would post every message and tool result to LangSmith. LEGAL_LANGSMITH is the
    explicit opt-in."""
    return contextlib.nullcontext() if flag("LEGAL_LANGSMITH") else tracing_context(enabled=False)


def run_config(
    config: Mapping[str, Any] | None, callbacks: Sequence[Any], recursion_limit: int = DEFAULT_RECURSION_LIMIT
) -> dict[str, Any]:
    """The config the agent runs with: the run's, without what only building the agent needed, plus callbacks and the
    recursion limit."""
    config = dict(config or {})
    configurable = {k: v for k, v in (config.get("configurable") or {}).items() if k not in BUILD_ONLY}
    return {
        **config,
        "configurable": configurable,
        "callbacks": [*(config.get("callbacks") or []), *callbacks],
        "recursion_limit": recursion_limit,
    }


@contextlib.contextmanager
def terminated_as_cancellation() -> Iterator[None]:
    """SIGTERM (and SIGHUP) cancel the task that is running the agent, which writes the artifacts as it unwinds, where
    the default would end the process with nothing written. The handlers are taken off again afterwards. It works only
    on the main thread of a Unix process, and elsewhere does nothing."""
    taken: list[tuple[signal.Signals, Any]] = []
    try:
        loop = asyncio.get_running_loop()
        task = asyncio.current_task()
        if task is None:
            raise RuntimeError("no task to cancel")
        for number in (signal.SIGTERM, signal.SIGHUP):
            previous = signal.getsignal(number)
            loop.add_signal_handler(number, task.cancel)
            taken.append((number, previous))
    except (NotImplementedError, RuntimeError, ValueError, AttributeError):
        pass
    try:
        yield
    finally:
        for number, previous in taken:
            with contextlib.suppress(Exception):
                loop.remove_signal_handler(number)
                signal.signal(number, previous if previous is not None else signal.SIG_DFL)


def _sole_exception(group: BaseExceptionGroup) -> BaseException | None:
    """The one exception a group wraps, however deep; None when it wraps more than one."""
    found = group.exceptions
    if len(found) != 1:
        return None
    inner = found[0]
    return _sole_exception(inner) if isinstance(inner, BaseExceptionGroup) else inner


def _line_in(path: Path, error: BaseException) -> int | None:
    """The line of `path` an error came from: a SyntaxError's own, else the last frame of its traceback inside that file."""
    if isinstance(error, SyntaxError) and error.lineno:
        return error.lineno
    lines = [frame.lineno for frame in traceback.extract_tb(error.__traceback__) if frame.filename == str(path)]
    return lines[-1] if lines else None


def load_middleware(folder: AgentFolder) -> list[AgentMiddleware]:
    if folder.middleware_path is None:
        return []
    try:
        exported = runpy.run_path(str(folder.middleware_path)).get("MIDDLEWARE")
    except Exception as error:
        # By type and line, never by text: middleware.py is where a team keeps what it must not publish, and what it
        # raised, or the traceback of what it raised, could carry a key into a log.
        line = _line_in(folder.middleware_path, error)
        raise HarnessError(
            f"middleware.py could not be loaded: {describe_error(error)}" + (f" (line {line})" if line else "")
        ) from None
    if not isinstance(exported, (list, tuple)) or not all(isinstance(m, AgentMiddleware) for m in exported):
        raise HarnessError("middleware.py must export MIDDLEWARE, a list of Deep Agents middleware")
    return list(exported)


def skills_setup(
    folder: AgentFolder, configurable: Mapping[str, Any]
) -> tuple[list[str], CompositeBackend, list[FilesystemPermission]]:
    """The skill sources, the backend that serves them, and the permissions that keep them read-only.

    The agent works on an in-memory file system; only its skills are real files, and read-only. A later source wins
    over an earlier one of the same name, so the agent folder's skills come last.
    """
    routes: dict[str, BackendProtocol] = {}
    task_skills = configurable.get("skills_dir")
    if task_skills:
        if not Path(task_skills).is_dir():
            raise HarnessError(f"skills_dir {str(task_skills)!r} is not a folder: the task gave skills that are not there")
        if check_skills(Path(task_skills), f"skills_dir ({task_skills})"):
            routes[TASK_SKILLS] = FilesystemBackend(root_dir=Path(task_skills), virtual_mode=True)
    if folder.skills_dir is not None:
        routes[AGENT_SKILLS] = FilesystemBackend(root_dir=folder.skills_dir, virtual_mode=True)
    permissions = [FilesystemPermission(operations=["write"], paths=["/skills/**"], mode="deny")] if routes else []
    return list(routes), CompositeBackend(default=StateBackend(), routes=routes), permissions


def subagent_specs(
    folder: AgentFolder,
    *,
    tools: Sequence[BaseTool],
    skill_sources: Sequence[str],
    make_model: Callable[[str], Any],
    middleware: Sequence[AgentMiddleware],
    model_call_limit: int,
) -> list[dict[str, Any]]:
    """The agent's subagents as Deep Agents dict specs, and a general-purpose one the harness declares itself.

    Deep Agents adds a general-purpose subagent on its own unless the agent declares one, but the automatic one is
    not instrumented by NeMo Relay (a run that delegates to it records no steps), so the harness declares it, with
    the same description and prompt and the agent's skills.

    Every subagent, declared or general-purpose, gets `middleware` and a model-call limit that ends the run with an error:
    the recursion limit does not reach a subagent's own graph (see `model_call_limit`).
    """
    def bounded() -> list[Any]:  # Any: the middleware classes are generic over state types that differ
        return [*middleware, ModelCallLimitMiddleware(run_limit=model_call_limit, exit_behavior="error")]

    by_name = {tool.name: tool for tool in tools}
    specs: list[dict[str, Any]] = []
    for sub in folder.subagents:
        spec: dict[str, Any] = {"name": sub.name, "description": sub.description, "system_prompt": sub.system_prompt}
        if sub.tools is not None:
            missing = [name for name in sub.tools if name not in by_name]
            if missing:
                raise ToolSetError(f"agent.yaml: subagent {sub.name!r} names tools {missing}, which the agent does not have")
            spec["tools"] = [by_name[name] for name in sub.tools]
        if sub.model:
            spec["model"] = make_model(sub.model)
        if sub.skills and skill_sources:
            spec["skills"] = list(skill_sources)
        spec["middleware"] = bounded()
        specs.append(spec)
    if not any(spec["name"] == GENERAL_PURPOSE_SUBAGENT["name"] for spec in specs):
        general = dict(GENERAL_PURPOSE_SUBAGENT)
        if skill_sources:
            general["skills"] = list(skill_sources)
        general["middleware"] = bounded()
        specs.insert(0, general)
    return specs


class HarnessGraph:
    """What make_graph yields: the agent, with the artifact contract written as the run goes and when it ends."""

    def __init__(self, agent: Any, folder: AgentFolder, recorder: ToolCallRecorder, tool_names: list[str], model_name: str):
        self.agent = agent
        self.folder = folder
        self.recorder = recorder
        self.tool_names = tool_names
        self.model_name = model_name
        self.recursion_limit = folder.recursion_limit or DEFAULT_RECURSION_LIMIT

    async def _run(self, input: Any, config: Mapping[str, Any] | None, handlers: Sequence[Any], kwargs: dict) -> Any:
        with tracing_off():
            run = run_config(config, [self.recorder, *handlers], self.recursion_limit)
            return await self.agent.ainvoke(input, config=run, **kwargs)

    def _write(self, answer: str | None) -> None:
        write_artifacts(artifacts_dir(), self.recorder.calls, answer)

    async def ainvoke(self, input: Any, config: Mapping[str, Any] | None = None, **kwargs: Any) -> Any:
        """Run the agent. The contract files are written before anything of Relay's is flushed or closed, so that a
        telemetry failure cannot take the answer with it, and tool-calls.jsonl is rewritten each time a call ends
        (see ToolCallRecorder), so that a run that is stopped leaves what it had done."""
        relay = settings()
        answered = False
        try:
            with terminated_as_cancellation():
                if relay.enabled:
                    plugins = relay_config(
                        artifacts_dir() / "relay", agent_name=self.folder.name, model_name=self.model_name, content=relay.content
                    )
                    async with relay_session(plugins) as relay_handler:
                        result = await self._run(input, config, [relay_handler], kwargs)
                        self._write(final_answer_of(result))
                        answered = True
                else:
                    result = await self._run(input, config, [], kwargs)
                    self._write(final_answer_of(result))
                    answered = True
        except BaseException as error:
            if not answered:
                try:
                    self._write(None)  # what it did before it failed
                except OSError as failure:  # the run's own error is the one to report
                    log.warning("could not write the artifacts of a failed run: %s", describe_error(failure))
                raise
            if isinstance(error, Exception):  # the agent answered, the files are written: what failed is Relay's
                raise HarnessError(
                    f"Relay failed after the agent had answered ({describe_error(error)}): "
                    "final-answer.txt and tool-calls.jsonl are written"
                ) from None
            raise
        return result


@contextlib.asynccontextmanager
async def make_graph(
    config: Mapping[str, Any] | None, agent_dir: Path | str, *, model_factory: Callable[..., Any] | None = None
) -> AsyncIterator[HarnessGraph]:
    """The graph for one trial. `model_factory(name, **model_kwargs)` makes a chat model (init_chat_model by default)."""
    configurable = dict((config or {}).get("configurable") or {})
    folder = load_agent_folder(agent_dir)
    model_name = configurable.get("model") or folder.model
    if not model_name:
        raise HarnessError("no model: pass one to the run (`harbor run -m openai/<model>`) or set `model` in agent.yaml")
    model_kwargs = dict(configurable.get("model_kwargs") or {})
    check_model_kwargs(model_kwargs)
    check_configurable(configurable)
    factory = model_factory or init_chat_model

    def make_model(name: str) -> Any:
        try:
            return factory(name, **model_kwargs)
        except Exception as error:
            raise HarnessError(f"cannot create the model {name!r}: {describe_error(error)}") from None

    model = make_model(model_name)
    middleware_from_folder = load_middleware(folder)

    unwrapped: BaseException | None = None
    try:
        async with AsyncExitStack() as stack:
            recorder = ToolCallRecorder(on_change=lambda calls: write_calls(artifacts_dir(), calls))
            servers = configurable.get("mcp_servers") or []
            if not servers:
                raise HarnessError(
                    "no MCP servers: the task gave the agent none, so it would have no law tools and say nothing "
                    "(export the tasks with --mcp examples/deepagents-legal/mcp.toml)"
                )
            mcp_tools = await load_mcp_tools(stack, servers)
            tools = apply_overrides(mcp_tools, folder.overrides)
            gate = ToolGate(folder.enabled, folder.blocked, mcp_names=[t.name for t in tools], on_refusal=recorder.refuse)
            gating = [gate] if (gate.enabled is not None or gate.blocked) else []
            offered = gate.keep(tools)  # what the agent and its subagents may use; the rest stays hidden and refused

            skill_sources, backend, permissions = skills_setup(folder, configurable)
            kwargs: dict[str, Any] = {
                "model": model,
                "tools": tools,
                "system_prompt": folder.system_prompt,
                "middleware": [*middleware_from_folder, *gating],
                "subagents": subagent_specs(
                    folder,
                    tools=offered,
                    skill_sources=skill_sources,
                    make_model=make_model,
                    middleware=gating,
                    model_call_limit=model_call_limit(folder.recursion_limit or DEFAULT_RECURSION_LIMIT),
                ),
                "skills": skill_sources or None,
                "backend": backend,
                "permissions": permissions or None,
                "name": folder.name,
            }
            if settings().enabled:
                from nemo_relay.integrations.deepagents import add_nemo_relay_integration

                kwargs = add_nemo_relay_integration(**kwargs)
            agent = create_deep_agent(**kwargs)
            yield HarnessGraph(agent, folder, recorder, [t.name for t in offered], model_name)
    except BaseExceptionGroup as group:
        # Closing the MCP sessions (anyio task groups) wraps what the run raised in a group of one: hand the run's
        # own error back, so that Harbor's trial records it and not the wrapper.
        unwrapped = _sole_exception(group)
        if unwrapped is None:
            raise
    # Raised here, outside the handler: inside it Python would make the group this error's context, over the one it had.
    if unwrapped is not None:
        raise unwrapped
