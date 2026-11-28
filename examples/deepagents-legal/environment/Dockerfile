# The task environment of the deepagents-legal example. `sai-evalset export <set> --format harbor --environment
# examples/deepagents-legal/environment` copies this folder (the build context) into every task.
#
# Harbor's langgraph agent runs the agent's graph with /opt/harbor-langgraph-venv/bin/python. A run passes
# `--ak skip_install=true`, so Harbor installs nothing in the container: the whole runtime is baked in here, pinned.
#
# Base image: python:3.12-slim as of 2026-11-24 (Python 3.12.16 on Debian trixie), by the digest of its multi-architecture
# index, so that a rebuild gets the same image. To move it: `docker pull python:3.12-slim`, copy the digest that
# `docker buildx imagetools inspect python:3.12-slim` prints into the line below, and run the Docker test.
FROM python:3.12-slim@sha256:191083cdf6c7bda8c76158983163ead5d5cf7b77cf3033e805bb0f5296f51b4b

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/harbor-langgraph-venv

# Every install is checked against a hash: pip refuses a file whose sha256 is not in the requirements file. Both files
# are `uv export` of the example's uv.lock (the README says how to regenerate them). The build backend of the two local
# packages, uv-build, is in the second, so that nothing is fetched unpinned while they are built.
COPY requirements.txt build-requirements.txt /tmp/build/
RUN /opt/harbor-langgraph-venv/bin/pip install --require-hashes -r /tmp/build/build-requirements.txt \
    && /opt/harbor-langgraph-venv/bin/pip install --require-hashes -r /tmp/build/requirements.txt

# The world (the MCP server over the made-up corpus) and the harness (make_graph for Harbor's langgraph agent). The build
# backend finds its uv-build executable on PATH, so the venv's bin is put there for this one command.
COPY world /tmp/build/world
COPY harness /tmp/build/harness
RUN PATH=/opt/harbor-langgraph-venv/bin:$PATH /opt/harbor-langgraph-venv/bin/pip install --no-deps --no-build-isolation /tmp/build/world /tmp/build/harness \
    && rm -rf /tmp/build

# The corpus sits outside the package, where the world server's default expects it (an MCP client starts the server
# with a bare environment, so the default is this path, not an env var).
COPY world/corpus /opt/legal-world/corpus

# A trial runs as an ordinary user, not as root: the agent's process holds the model's key and runs the agent folder's
# middleware.py. Harbor makes its log directories writable for any user, and the agent writes nothing else.
RUN useradd --create-home --uid 1000 --shell /usr/sbin/nologin agent \
    && mkdir -p /app \
    && chown agent:agent /app
WORKDIR /app
USER agent
