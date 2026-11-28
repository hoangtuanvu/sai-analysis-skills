"""The task environment: environment/ is the build context `sai-evalset export --environment` copies into every task.

The static tests read the Dockerfile and the pinned requirements; the Docker test builds the image and, inside it, runs
the world the way mcp.toml starts it, imports the harness, builds the agent and starts Relay, and is skipped where
Docker is absent.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tomllib

import pytest

import legal_agent_data as data

ENVIRONMENT = data.EXAMPLE / "environment"
DOCKERFILE = ENVIRONMENT / "Dockerfile"
TAG = "sai-deepagents-legal-env:test"

PINNED = {
    "langgraph": "1.",
    "deepagents": "0.7.",
    "langchain-openai": "1.",
    "langchain-mcp-adapters": "0.3.",
    "mcp": "1.",
    "nemo-relay": "0.11.2",
    "pyyaml": "6.",
}


def dockerfile() -> str:
    return DOCKERFILE.read_text()


def instructions() -> str:
    """The Dockerfile's instructions with their line continuations joined and their comments dropped."""
    lines = [ln for ln in dockerfile().replace("\\\n", " ").splitlines() if not ln.lstrip().startswith("#")]
    return "\n".join(lines)


def entries(name: str) -> dict[str, dict]:
    """A hashed requirements file as {package: {"version": …, "hashes": […], "marker": …}}."""
    text = (ENVIRONMENT / name).read_text()
    logical = re.sub(r"\\\n\s*", " ", "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#")))
    found = {}
    for line in logical.splitlines():
        if not line.strip():
            continue
        head, *options = line.split(" --")
        requirement, _, marker = head.partition(";")
        package, _, version = requirement.strip().partition("==")
        hashes = [o.removeprefix("hash=sha256:").strip() for o in options if o.startswith("hash=sha256:")]
        found[package.lower().replace("_", "-")] = {"version": version.strip(), "hashes": hashes, "marker": marker.strip()}
    return found


def test_the_dockerfile_builds_the_venv_harbors_langgraph_agent_runs_in():
    text = instructions()
    assert "/opt/harbor-langgraph-venv" in text and "-m venv /opt/harbor-langgraph-venv" in text
    assert "COPY world/corpus /opt/legal-world/corpus" in text
    assert "WORKDIR /app" in text


def test_the_base_image_is_pinned_by_the_digest_of_its_multi_architecture_index_and_the_comment_says_which_image():
    assert re.search(r"^FROM python:3\.12-slim@sha256:[0-9a-f]{64}\s*$", dockerfile(), re.MULTILINE)
    comment = " ".join(dockerfile().split("FROM python")[0].split())
    assert "3.12" in comment and "digest" in comment and re.search(r"20\d\d-\d\d-\d\d", comment), comment


def test_everything_pip_installs_is_checked_against_a_hash_and_nothing_is_fetched_at_build_time_unpinned():
    text = instructions()
    installs = re.findall(r"pip install [^&\n]*", text)
    hashed = [i for i in installs if "-r /tmp/build/" in i]
    assert len(hashed) == 2 and all("--require-hashes" in i for i in hashed)
    assert any("/build-requirements.txt" in i for i in hashed) and any("/requirements.txt" in i and "build-" not in i for i in hashed)
    [local] = [i for i in installs if "/tmp/build/world" in i]
    assert "--no-deps" in local and "--no-build-isolation" in local, "the build backend is the pinned one, not fetched"
    assert "PATH=/opt/harbor-langgraph-venv/bin:$PATH" in text, "uv_build finds its uv-build executable on PATH"
    assert text.index("build-requirements.txt") < text.index("--no-build-isolation")


def test_the_two_local_packages_are_installed_from_the_folders_beside_the_dockerfile():
    text = instructions()
    assert "COPY world " in text and "COPY harness " in text
    assert re.search(r"pip install .*--no-deps .*world.*harness", text)


def test_every_requirement_is_pinned_with_hashes_and_the_runtime_is_the_one_the_spike_verified():
    pins = entries("requirements.txt")
    assert len(pins) > 50
    assert all(p["version"] and p["hashes"] for p in pins.values()), "all pinned with == and at least one sha256"
    for name, prefix in PINNED.items():
        assert name in pins, name
        assert pins[name]["version"].startswith(prefix), (name, pins[name]["version"])
    assert "legal-world" not in pins and "legal-harness" not in pins, "the local packages are installed from their folders"


def test_the_one_build_backend_is_pinned_with_hashes_too():
    build = entries("build-requirements.txt")
    assert list(build) == ["uv-build"] and build["uv-build"]["hashes"]
    assert build["uv-build"]["version"].startswith("0.12.")


def test_the_pins_are_the_ones_the_tests_run_on():
    """requirements.txt and build-requirements.txt are `uv export` of uv.lock: the image runs what the tests ran."""
    lock = tomllib.loads((data.EXAMPLE / "uv.lock").read_text())
    locked = {p["name"]: p["version"] for p in lock["package"]}
    wanted = {**entries("requirements.txt"), **entries("build-requirements.txt")}
    drift = {n: (e["version"], locked.get(n)) for n, e in wanted.items() if locked.get(n) != e["version"]}
    assert drift == {}, f"a requirements file differs from uv.lock: {drift} (run `uv export`, see README)"


# Files a developer's folder may hold, at the root and nested at depth: none may reach a build context. The `**/` of a
# pattern is what makes it reach below the root, and a pattern without it is how twelve nested files got through.
STRAYS = (
    ".env", ".env.local", "world/.env", "world/.env.production", "harness/legal_harness/.env.test", "harness/deep/er/.envrc",
    "tls.pem", "harness/pkg/tls.pem", "harness/deep/er/cert.pem",
    "server.key", "world/legal_world/server.key", "harness/pkg/private.key",
    "id_rsa", "world/legal_world/id_rsa", "harness/.ssh/id_rsa.pub", "harness/id_rsa_backup",
    ".netrc", "harness/.netrc", "world/corpus/.netrc",
    ".aws/credentials", "harness/.aws/config", "world/legal_world/.aws/credentials",
    ".git/config", "world/.git/HEAD", "harness/pkg/.git/config",
    "harness/.venv/pyvenv.cfg", "world/legal_world/__pycache__/server.cpython-312.pyc", "harness/legal_harness/stale.pyc",
    "world/legal_world.egg-info/PKG-INFO", "harness/.pytest_cache/README.md",
    "harness/.mypy_cache/3.12/meta.json", "world/.ruff_cache/CACHEDIR.TAG",
    "harness/.ssh/known_hosts", "world/id_ed25519", "harness/pkg/id_ecdsa.pub", "harness/pkg/client.p12", "harness/pkg/client.pfx",
    "harness/.npmrc", "world/.pypirc", ".npmrc",
)  # fmt: skip
# Lookalikes that are not secrets, which must still be sent (a pattern that is too wide breaks the build the other way).
LOOKALIKES = (
    "harness/pkg/environment.md", "harness/pkg/notes.pem.txt", "harness/pkg/keyboard.md", "harness/pkg/gitignore.md",
    "world/corpus/aws-notes.md", "world/envelope.md",
)  # fmt: skip
SENT = ("Dockerfile", "requirements.txt", "world/corpus/luat-31-2099-qh99.md", "harness/legal_harness/graph.py", *LOOKALIKES)


def base_image() -> str:
    return re.search(r"^FROM (\S+)", dockerfile(), re.MULTILINE).group(1)


@pytest.mark.docker
def test_no_stray_file_at_any_depth_reaches_the_build_context(tmp_path):
    """The real thing, not a read of the file: a copy of environment/ with strays nested at every depth goes through
    `docker build` (BuildKit, honouring the .dockerignore at the root of the context) with a Dockerfile that copies the whole
    context into an empty image and exports it; what is in the export is what reached the context."""
    if not docker_available():
        pytest.skip("Docker is not available")
    context = tmp_path / "context"
    shutil.copytree(ENVIRONMENT, context, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".venv", ".mypy_cache"))
    for name in (*STRAYS, *LOOKALIKES):
        path = context / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("a stray file\n" if name in STRAYS else "a lookalike\n", encoding="utf-8")
    probe, exported = tmp_path / "probe.Dockerfile", tmp_path / "exported"
    probe.write_text("FROM scratch\nCOPY . /\n", encoding="utf-8")
    built = subprocess.run(
        ["docker", "build", "-f", str(probe), "--output", f"type=local,dest={exported}", str(context)],
        capture_output=True, text=True, timeout=600,
    )  # fmt: skip
    assert built.returncode == 0, built.stderr[-2000:]
    reached = {path.relative_to(exported).as_posix() for path in exported.rglob("*") if path.is_file() or path.is_symlink()}
    assert sorted(set(STRAYS) & reached) == [], "stray files that reached the build context"
    assert sorted(set(SENT) - reached) == [], "files the build needs, or lookalikes, that did not"


# What names a secret, and what looks like one.
SECRET_NAME = re.compile(r"(?i)key|token|secret|passw|credential|auth|bearer|cert")
SECRET_SHAPE = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\bAKIA[0-9A-Z]{16}\b|\b(?:sk|rk|pk)-[A-Za-z0-9_\-]{16,}|\bnvapi-[A-Za-z0-9_\-]{16,}"
    r"|\bgh[pousr]_[A-Za-z0-9]{30,}|\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\."
    r"|(?i:password|passwd|secret|token|api[_-]?key)\s*[:=]\s*['\"]?[A-Za-z0-9/+_\-]{12,}"
)


def test_the_dockerfile_bakes_no_secret_in_and_takes_none_as_a_build_argument():
    for line in instructions().splitlines():
        words = line.split()
        if words and words[0].upper() in {"ENV", "ARG", "LABEL"}:
            assert not SECRET_NAME.search(line), f"a secret-looking name in: {line}"
    assert "--build-arg" not in instructions() and "--secret" not in instructions()
    assert SECRET_SHAPE.search(dockerfile()) is None


def test_nothing_in_the_build_context_looks_like_a_secret():
    for path in ENVIRONMENT.rglob("*"):
        if path.is_file() and path.name != "requirements.txt" and "__pycache__" not in path.parts:
            found = SECRET_SHAPE.search(path.read_text(encoding="utf-8", errors="ignore"))
            assert found is None, f"{path.relative_to(ENVIRONMENT)} holds {found.group(0)[:12]!r}"


def test_the_image_does_not_run_as_root():
    text = instructions()
    users = re.findall(r"^USER (\S+)", text, re.MULTILINE)
    assert users and users[-1] not in {"root", "0"}, "the last USER is not root"
    assert text.rindex("USER ") > text.rindex("pip install"), "everything that needs root is done before USER"


def docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


WORLD = """
import asyncio, json, sys
from importlib.metadata import version
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

server = json.loads(sys.argv[1])

async def main():
    params = StdioServerParameters(command=server["command"], args=server["args"])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = [t.name for t in (await session.list_tools()).tools]
            result = await session.call_tool("get_provision", {"provision_id": "31/2099/QH99#d7.k1"})
            print(json.dumps({"tools": sorted(tools), "provision": json.loads(result.content[0].text),
                              "versions": {n: version(n) for n in ("deepagents", "langgraph", "nemo-relay", "mcp",
                                                                   "langchain-mcp-adapters", "langchain-openai")}}))
asyncio.run(main())
"""

HARNESS = """
import asyncio, json, sys
from legal_harness import make_graph

config = {"configurable": {"model": "openai:smoke", "model_kwargs": {"base_url": "http://127.0.0.1:9/v1"},
                           "mcp_servers": [json.loads(sys.argv[1])]}}

async def main():
    async with make_graph(config, "/agent") as graph:
        print(json.dumps({"tools": sorted(graph.tool_names), "agent": type(graph.agent).__name__}))
asyncio.run(main())
"""

RELAY = """
import asyncio, json, tempfile
from pathlib import Path
import nemo_relay
from legal_harness.relay import relay_config

out = Path(tempfile.mkdtemp())

async def main():
    async with nemo_relay.plugin.activate(relay_config(out, agent_name="smoke", model_name="m")):
        nemo_relay.scope.event("smoke", data={"v": "a sentence with 0912345678 in it", "w": "call_1"})
        await nemo_relay.subscribers.flush_async()
asyncio.run(main())
events = [json.loads(ln) for ln in (out / "atof" / "events.jsonl").read_text().splitlines()]
print(json.dumps([e["data"] for e in events if e.get("name") == "smoke"]))
"""


def in_image(*args: str, mounts: tuple[str, ...] = (), env: tuple[str, ...] = ()) -> subprocess.CompletedProcess:
    command = ["docker", "run", "--rm", "--network", "none"]
    for mount in mounts:
        command += ["-v", mount]
    for variable in env:
        command += ["-e", variable]
    return subprocess.run([*command, TAG, *args], capture_output=True, text=True, timeout=300)


@pytest.mark.docker
def test_the_image_builds_and_runs_the_world_the_harness_and_relay_the_way_a_trial_will():
    if not docker_available():
        pytest.skip("Docker is not available")
    build = subprocess.run(["docker", "build", "-t", TAG, str(ENVIRONMENT)], capture_output=True, text=True, timeout=1800)
    assert build.returncode == 0, build.stdout[-1500:] + build.stderr[-3000:]
    python = "/opt/harbor-langgraph-venv/bin/python"
    [server] = tomllib.loads((data.EXAMPLE / "mcp.toml").read_text())["environment"]["mcp_servers"]

    world = in_image(python, "-c", WORLD, json.dumps(server))
    assert world.returncode == 0, world.stderr[-3000:]
    report = json.loads(world.stdout.strip().splitlines()[-1])
    assert report["tools"] == ["check_validity", "get_document", "get_provision", "search_law"]
    assert report["provision"]["id"] == "31/2099/QH99#d7.k1" and "15 ngày làm việc" in report["provision"]["text"]
    assert report["versions"]["nemo-relay"] == "0.11.2" and report["versions"]["deepagents"].startswith("0.7.")

    harness = in_image(
        python, "-c", HARNESS, json.dumps(server), mounts=(f"{data.EXAMPLE / 'agent'}:/agent:ro",), env=("OPENAI_API_KEY=unused",)
    )
    assert harness.returncode == 0, harness.stderr[-3000:]
    built = json.loads(harness.stdout.strip().splitlines()[-1])
    assert built["tools"] == ["check_validity", "get_document", "get_provision", "search_law"]

    relay = in_image(python, "-c", RELAY)
    assert relay.returncode == 0, relay.stderr[-3000:]
    assert json.loads(relay.stdout.strip().splitlines()[-1]) == [{"v": "[REDACTED]", "w": "call_1"}], "Relay strips in the image"

    checked = in_image("/opt/harbor-langgraph-venv/bin/pip", "check")
    assert checked.returncode == 0, checked.stdout + checked.stderr

    layout = in_image("sh", "-c", "ls /opt/legal-world/corpus && test -x /opt/harbor-langgraph-venv/bin/python && pwd && id -u")
    assert layout.returncode == 0, layout.stderr
    names = layout.stdout.split()
    assert names[:5] == ["luat-05-2090-qh90.md", "luat-22-2099-qh99.md", "luat-31-2099-qh99.md", "nghi-dinh-15-2099-nd-cp.md", "/app"]
    assert names[5] != "0", "the container does not run as root"
