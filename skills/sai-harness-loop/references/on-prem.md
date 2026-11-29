# Running the loop inside your own infrastructure

The loop works on what an organisation protects: production traces, the eval set its experts labelled, the tasks built from
it, the agent's own runs and prompts. This file says where each part of the loop runs when none of that may leave, what leaves
nowhere, how keys and the network are kept, and what to do in a first week. It is generic: the names are roles, and the
endpoints are yours.

Two models see content, unmasked: the one the agent runs on (every prompt, tool result and reply) and the one NeMo Compass is
configured with (the dev trajectories and the ETHOS). Masks are a second line of defence. The control is where each part runs,
and that each model endpoint is one your organisation has cleared for this data.

## What runs where

| part | runs | sees | notes |
|---|---|---|---|
| The trace store (Langfuse, or any store that exports Langfuse JSON) | in your infrastructure, as it does today | the production traces | The engines read exports, never the store. Export only what a review or a bundle needs. |
| `sai-trace-review`, `sai-evalset` and `sai-loop` | on a workstation or a jump host inside | masked or frozen files | None of them sends anything. `uv` fetches packages the first time: point it at your package mirror (`UV_DEFAULT_INDEX`, and the other `UV_*` settings), then run with `--frozen`. |
| The assistant that drives the skills | where your policy allows | what the engines show it | It is a model endpoint too: use one cleared for this data, such as an assistant you host. |
| NeMo Compass | where it can reach a model you host | the dev trajectories and the ETHOS, unmasked | Set `model` and `api_base` in `compass.yaml` to a model you host, for example one served by an NVIDIA NIM, that supports structured output, and `COMPASS_API_KEY` to that endpoint's key. `sai-loop traces` and `sai-trace compass-input` write the placeholders that fail closed, and build only on `--endpoint-cleared`: your word that this is done. |
| Harbor | on a Docker host in your infrastructure | the tasks and the agent's runs | `-a langgraph` runs your own graph from your `langgraph.json`, with the key in the environment. The verifier runs in a container of its own with no network. |
| The agent's model endpoint | your serving endpoint, or one your policy cleared | every prompt, tool result and reply | Any OpenAI-compatible endpoint with a tool-calling model: `-m openai/<model> --base-url <endpoint>`. |
| The agent's tools | in the task container (an MCP server on stdio), or your internal services behind the allowlist | the tools' data | The task environment (`--image` or `--environment` at export) holds the world the tools run in. |
| The experts | where they work | the sheets `sai-evalset` issues | The sheets travel by your own channels, and come back to be merged as they were returned. |

Harbor on your own graph, from the baseline to a candidate, is one command with a different project folder:

```bash
HARBOR_TELEMETRY=0 harbor run -p <tasks> -a langgraph --ak project_path=<agent dir> --ak skip_install=true -m openai/<model> --base-url <your endpoint> -k <attempts> -n <concurrency> -o <jobs> --job-name <name> -y
```

An agent that is not a LangGraph project runs through NeMo Fabric's adapters (`deepagents` for a Deep Agents harness,
`remote-agent` for one that is a black box), but whatever runs it, only `sai-loop summarize` registers a summary, from a job
folder in Harbor's layout, and a summary written any other way is refused (`summary-unregistered`; `references/contracts.md`).
The task image carries the runtime, so nothing is installed at run time.

## What never leaves

- **Never outside your infrastructure:** production traces and their exports; the eval set, its sheets and its labels; the
  tasks, above all the holdout; the agent's trajectories and Harbor's job folders; run folders (they hold the agent's prompts
  and notes on its failures); Compass bundles and insights; the ETHOS where it names your policies.
- **Never into:** git, a chat, a ticket, a shared drive outside the owners, or a public model endpoint. A run folder, a
  bundle and a job folder live in a git-ignored folder or outside any repository.
- **Telemetry that would send content out stays off.** `HARBOR_TELEMETRY=0` on every Harbor command, since it is on by
  default. `COMPASS_TELEMETRY_LANGSMITH_API_KEY` stays unset: it exports Compass's model calls, which hold the trajectories, to
  LangSmith. Harbor's `langgraph` agent forwards the LangSmith variables of your shell into the container, so unset
  `LANGSMITH_API_KEY` and `LANGSMITH_TRACING` in the shell that runs it, or LangChain posts every message and tool result
  there. NeMo Relay starts an OTLP exporter by itself when `OTEL_EXPORTER_OTLP_ENDPOINT` (or a signal's own endpoint
  variable) is set: set none, unless it points at your own collector.
- **What does come in** is packages (uv, npm, pip) and container base images: mirror them, and pin the task image by digest,
  so that a run uses what was reviewed.
- **Redaction is partial.** Relay's `pii_redaction` policy strips the shapes it knows, `sai-trace compass-input` masks the shapes
  it finds, and Compass redacts nothing: none of them knows your identifiers unless you add them. Keep the holdout, and every
  held-back task, out of anything that could reach the experimenter.

## Keys and the network

- **Keys** live in the environment, never in a file, a URL or a note. The agent's key is `OPENAI_API_KEY`, which Harbor
  forwards to the container by name: scoped to that endpoint and budget-capped, and never given in `--ak`, which Harbor records
  in the job's `config.json`. Compass's key is `COMPASS_API_KEY`, for its own endpoint. A credential an MCP server needs goes in
  its header as a template (`Bearer ${VAR}`), with the variable given where Harbor runs (`--ae NAME=value`): the export
  refuses a literal one. Compass reads a `.env` file in its working directory or above it: keep none near a bundle.
- **The agent's container reaches its model endpoint, the tool services it needs, and nothing else.** Export with
  `--agent-network allowlist --allowed-host <the endpoint's host>` (a hostname, an IP address, a CIDR range or `*.host`).
- **The runtime must enforce it.** Docker Desktop on macOS cannot enforce Harbor's per-container network rules, so the
  allowlist is not enforced there: use Colima, or a Linux Docker host. Prove it before the first run: a task whose agent tries
  a host that is not on the list must fail to connect, while the controls (`-a oracle` and `-a nop`) still give 1 and 0.
- **Compass's host reaches the endpoint you cleared and nothing else.** Its user-sentiment signal is off in the files the
  engine writes, because turned on it sends the users' messages to an embedding endpoint.
- **A candidate's `middleware.py` runs in the agent's process, with the key in reach.** A person reads it before a run with a
  real key, and the run uses a key with a budget cap.

## A first-week checklist

- [ ] Write down the roles: the owner of the agent, of the ETHOS and of the holdout, the experts, and who accepts each round.
- [ ] Write down which endpoint is cleared for which data: the agent's model, Compass's model, and the assistant that drives
  the skills. Where none is cleared for Compass, plan the run without it.
- [ ] Stand up the model Compass will use (for example one that supports structured output, behind a NIM), and try it on one
  toy trace before any real one.
- [ ] Mirror what is fetched (uv packages, npm packages, container base images) and pin the task image by digest.
- [ ] Choose a Docker runtime that enforces network rules (Colima or a Linux host), and prove the allowlist with a task that
  tries a blocked host.
- [ ] Install the three engines with `uv run --frozen`, and run each one's `--help` and its tests where the network is only
  your mirror.
- [ ] Read the ETHOS with its owner line by line, the Change Scope included. Freeze nothing until they confirm it.
- [ ] Export the three splits (dev, test, holdout) with the same options and `--name`, and run the controls on each: `-a oracle`
  scores 1 on every task and `-a nop` scores 0.
- [ ] Run the baseline on dev and on test, `summarize` both, and re-run every void trial. Read the unjudged tasks' replies.
- [ ] `init` with the three suite files, the three tasks folders, the agent and the ETHOS; run `verify-frozen`, and check that
  the run folder is out of git.
- [ ] Record the controls on the test split before the first compare (SKILL.md, step 5): oracle, nop and the export's three agents
  that use no model, one attempt each, `summarize`d and given to `sai-loop controls`. A weak task the suite shows is fixed with the
  experts and a new run, never by editing a frozen task.
- [ ] Have the owner read the agent's `middleware.py`, if it has one, and issue the budget-capped key that candidates run with.
- [ ] Do one dry run on synthetic tasks (`examples/deepagents-legal/`) with the same runtime, network rules and endpoints
  before round 0 on real data.
- [ ] Agree what is shared at the end and with whom: `final.md`, `LOG.md` and the compare files name test tasks, and the
  holdout is read once.
