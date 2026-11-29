# A Deep Agents legal assistant, improved by a harness-optimization loop

A reference example of the loop on a LangChain Deep Agents agent: a made-up legal assistant answers questions from a
made-up law corpus, is measured by Harbor on tasks built from [`examples/legal-agent`](../legal-agent/README.md), and
is improved one change at a time, each change kept only if it does better on tasks it was not tuned on. It mirrors the
structure of NVIDIA's FreeCAD Deep Agents example (the NemoClaw community's `cae-freecad-agent-harness-optimization`):
an agent folder that is all the loop changes, an ethos, a task environment, and Harbor to run and grade.

> **Status: the offline part and the live runner are built and tested; no live run against a model has been made here.**
> Live runs need a model endpoint and a key (an OpenAI-compatible endpoint and its API key), and the results are not
> checked in. What runs without a key, offline, is everything between the model and the verifier: the corpus, the MCP
> world, the harness, the agent folder, the task image, the artifact contract and the live runner, which an end-to-end
> test drives through real Harbor and Docker against a scripted endpoint (`uv run pytest` below). To run the loop on a
> real model, see "Run it live".

Everything in it is made up: the laws are numbered 2099 or 2090, and no sentence of them is real law.

## Before you use your data

The laws in this example are made up, but the harness is meant for a team's own questions, and a run sends them places.
Read this before the first one.

- **Where the content goes.** To begin with, the model endpoint gets the full content of every run: the system prompt,
  the question, each tool call and its result, every reply. With `LEGAL_RELAY=1`, Relay also adds `traceparent`,
  `x-dynamo-session-id` and `x-dynamo-parent-session-id` headers to the model requests, and the session ids carry the
  names of the agent and its subagents. Harbor's own files keep the full transcript, unstripped: each trial's
  `agent/result.json`, `agent/langgraph.txt` and `agent/trajectory.json`. The strip policy covers what Relay writes and
  nothing else, so keep a job's folder as private as the questions.
- **LangSmith.** Harbor forwards `LANGSMITH_API_KEY`, `LANGSMITH_TRACING` and the other LangSmith variables from your shell
  into the container, and LangChain would post every message and tool result to LangSmith. The harness switches
  LangChain's tracing off for the run; `LEGAL_LANGSMITH=1` is the explicit opt-in.
- **The key.** It reaches the model through `OPENAI_API_KEY` in your shell, which Harbor forwards to the container by name;
  never in `--ak`, in `model_kwargs` or in a URL's userinfo, because Harbor records a run's kwargs and `base_url` in
  `config.json` beside the job. (The live runner reads `NVIDIA_API_KEY` from its `.env` instead, and gives Harbor that under a
  private name and a short environment of its own, so that no other key of yours, which Harbor would forward into the container too,
  is in it.) The harness refuses a credential in `model_kwargs` (a key or a header there, at any depth), in
  `base_url`, or anywhere else in the run's `configurable` (`--ak configurable=...`), and names it without printing it. A
  name is a credential's when a word in it says so: `api_key`, `access_token`, `password`, `Authorization`,
  `Ocp-Apim-Subscription-Key`, `X-Gateway-Key`, `Cookie` and `X-Auth` are, and a count such as `max_tokens` is not one. Use a
  scoped, budget-capped key.
- **A credential for an HTTP MCP server.** Put it in the server's `headers` as a template, `Bearer ${MCP_TOKEN}`: Harbor
  refuses a literal credential there. Harbor hands the graph the headers as they are written, and the harness fills
  `${VAR}` and `${VAR:-default}` in from the container's environment when it connects, so the variable has to be in the
  container: give it with Harbor's `--ae` (the langgraph agent forwards only the model's and LangSmith's variables by
  name, and Harbor scrubs the values of agent variables named with `TOKEN`, `KEY` or `SECRET` from the job's files after a
  trial). A variable that is not set stops the run with an error that names it, and a value with a line break is refused;
  neither error prints a value.
- **The network.** `sai-evalset export` defaults to public network access for the agent: give `--agent-network allowlist
  --allowed-host <the model endpoint's host>`, so that the container reaches its model and nothing else (`python -m live
  prepare` does, with the host of `BASE_URL`). Docker Desktop on
  macOS cannot enforce Harbor's per-container network rules: use Colima, or know that the allowlist is not enforced there.
- **`middleware.py` is code.** It runs in the agent's process, with the key in reach, and can rewrite the artifacts the
  verifier grades. Run only your own reviewed agent folder. A candidate from the loop gets a real key only after `scan-diff`
  and a human read of its `middleware.py`, on an allowlist network, with a scoped, budget-capped key.

## What is in this folder

| Part | What it is |
|---|---|
| [`ETHOS.md`](ETHOS.md) | The assistant's intended behavior, its failure conditions and the Change Scope: what the loop may and may not change. Compass, the loop and the task authors read it. |
| [`agent/`](agent/agent.yaml) | The baseline agent, and the Harbor langgraph project the loop copies for each candidate: `agent.yaml`, `tools.yaml`, `skills/` and `middleware.py` are the levers; `graph.py` and `langgraph.json` are plumbing. |
| [`environment/`](environment/Dockerfile) | The task environment: the build context that `sai-evalset export` copies into every task. `Dockerfile` bakes the pinned runtime, `world/` is the MCP server over the corpus, `harness/` builds the agent from the agent folder. |
| [`mcp.toml`](mcp.toml) | The `[[environment.mcp_servers]]` entry that starts the world on stdio. |
| [`src/live/`](src/live/cli.py) | The live runner: `python -m live prepare`, `controls`, `run`, `compare` and `status`. Standard library only. See "Run it live". |
| [`.env.example`](.env.example) | The runner's one settings file: the model key on its first line, the rest optional. |
| `tests/` | The offline tests, with their own `uv` project (`pyproject.toml`, `uv.lock`). |

The agent folder is the only thing the loop edits. Its levers, and where each is read:

| Lever | In the agent folder |
|---|---|
| prompt | `agent.yaml#system_prompt` |
| tool (what the model is told of a tool, and which tools it is offered) | `tools.yaml`: `tools:` description and parameter overrides, `enabled:` and `blocked:` |
| routing | `agent.yaml#subagents` |
| skill | `skills/**` |
| middleware | `middleware.py`, exporting `MIDDLEWARE` |
| model | `agent.yaml#model`, only where the run gives none: the run's `-m` wins, and a change of model needs approval |
| step limit | `agent.yaml#recursion_limit`, 5 to 1000, 100 by default: the main agent's steps, and as half of it rounded up each subagent's model calls (a subagent's own graph is out of the recursion limit's reach); a change needs approval |

The baseline is minimal on purpose: a two-sentence prompt, no skills, no tool overrides, no middleware, and one
subagent whose description overlaps the general-purpose subagent Deep Agents adds (a planted routing flaw).

## The world: a corpus and four tools, with problems planted on purpose

[`environment/world/README.md`](environment/world/README.md) says what is in it: four made-up acts (a land act, a
traffic penalties decree, the repealed land act before it and a rice-land act not yet in force), and four MCP tools:
`search_law`, `get_provision`, `get_document` and `check_validity`. The corpus agrees with `examples/legal-agent`: its
laws, its versions and every reference answer, down to the provision the answer rests on.

Real enterprise tools have problems, and a loop needs some to find. The world has eight planted problems, listed in its
README (planted problems): a vague search description, long snippets, no heading or validity in a hit, lookalike
articles ranking beside the right one, an undocumented provision id format, a bare `not found`, a whole-act document
tool that overlaps the provision tool, and an undocumented date form. The loop fixes them in the agent folder, never in
the world.

## The loop

These are the loop's steps, with the commands the tools take. The live runner ("Run it live") runs steps 1 to 3 and the
keep rule of step 5 for you; the rest is yours, or your coding agent's (`skills/sai-harness-loop/`). `<set>` is an eval set
built with `sai-eval-set` (the [walkthrough](../legal-agent/walkthrough.md) builds one from this example's cases).

1. **Export the tasks.** One Harbor task per case, each with a deterministic verifier and this task environment:

   ```bash
   sai-evalset export <set> --format harbor --environment examples/deepagents-legal/environment --mcp examples/deepagents-legal/mcp.toml
   ```

   Add `--agent-network allowlist --allowed-host <the endpoint's host>` (see "Before you use your data"). Clear
   `__pycache__` out of `environment/` first: the export copies the folder as it finds it.

2. **Freeze the run.** `sai-loop init` freezes the tasks, the ethos and the baseline agent, and fixes the rules (rounds,
   candidates, attempts, the Change Scope) before round 0:

   ```bash
   sai-loop init <run> --suite <suite.json> --tasks dev=<dev tasks> --tasks test=<test tasks> --tasks holdout=<holdout tasks> --agent examples/deepagents-legal/agent --ethos examples/deepagents-legal/ETHOS.md
   ```

   Before round 0, record the controls on the test split: Harbor's `-a oracle` (it must pass every task) and `-a nop` (none), and the three
   agents the export wrote in `controls/` beside the test `suite.json`, which use no model (one attempt each). Harbor imports those three into
   its own process, with your environment and keys, so `sai-loop controls-env` first holds their two files to the hashes the run's frozen
   `suite.json` names and copies exactly those bytes into a new folder only you can enter, which is the one that goes on `PYTHONPATH`:

   ```bash
   sai-loop controls-env <run> --out <controls dir>
   PYTHONPATH=<controls dir> HARBOR_TELEMETRY=0 harbor run -p <test tasks> -a sai_controls:Abstain -k 1 -o <jobs dir> --job-name abstain -y
   ```

   The same with `sai_controls:Echo` and `sai_controls:CiteAll`; `sai-loop summarize <job> --run <run> --split test --arm abstain --out <summary>` for
   each job, then `sai-loop controls <run> --summary oracle=<file> --summary nop=<file> --summary abstain=<file> --summary echo=<file> --summary
   cite-all=<file> --by <role>`. On this example's 18 test tasks, run for real under Harbor 0.27.0, the oracle passes 18 and nop 0, Abstain passes none,
   Echo passes 2 and CiteAll passes 2. Echo's: the question of `qa-docs-0001` (and of its unaccented variant) names the article it requires, so repeating
   it cites the evidence. CiteAll's: it cites a window of ten of the pool's 29 references, and the window of `qa-future-0001-unaccented` and of
   `qa-unheld-0001` holds the one provision each requires and the law it forbids is outside it, and no typed check asks for more. Each is 11 % of the judged
   tasks, over the engine's default floor of 10 %, so with the default the suite is gameable and `compare` gives no verdict until the weak cases are
   fixed with their experts in a new run. The live runner's `prepare` gives `init` `--controls-floor 0.15` for this example, for the reason under "Run it
   live"; commands of your own give it too, or leave the default and have the person `compare --without-controls`. The controls are in the
   `sai-harness-loop` skill, step 5.

3. **Run the agent under study on the tasks.** Harbor's `langgraph` agent runs the agent folder as a project; the image
   already holds the runtime, so Harbor installs nothing (`skip_install`):

   ```bash
   HARBOR_TELEMETRY=0 harbor run -p <tasks> -a langgraph --ak project_path=<agent dir> --ak skip_install=true -m openai/<model> --base-url <OpenAI-compatible endpoint> -k 2 -n 4 -o <jobs dir> --job-name <name> -y
   ```

   `HARBOR_TELEMETRY=0` because Harbor's telemetry is on by default. `OPENAI_API_KEY` is read from your shell and
   forwarded to the container by name. Each trial's `verifier/reward.json` is its grade.

4. **Find the problems.** Make the round's trace exports input for NeMo Compass, masked, with `sai-trace compass-input`,
   and run Compass on them with this ethos. Compass sends trace content and the ethos to its own model and masks nothing
   by itself: the bundle `compass-input` writes is the masked one.

   ```bash
   sai-trace compass-input <trace files> --out <bundle folder> --ethos examples/deepagents-legal/ETHOS.md --check
   ```

5. **Pre-register, change, check, measure.** Each candidate changes one lever of its own copy of the agent, after a
   card says what it should do and why; `scan-diff` holds the change to that lever and keeps task text out of the agent:

   ```bash
   sai-loop card <run> --round 0 --candidate <name> --lever tool --hypothesis "..." --change "..." --evidence compass:<id>
   sai-loop scan-diff <run> --round 0 --candidate <name>
   ```

   Run the candidate as in step 3, write each job's summary as the skill's contract says, and apply the keep rule:

   ```bash
   sai-loop compare <run> --round 0 --candidate <name> --baseline <baseline summary> --against <candidate summary>
   ```

6. **A person closes the round, and the holdout is read once, at the end.**

   ```bash
   sai-loop accept <run> --round 0 --candidate <name>
   sai-loop holdout <run>
   ```

The `sai-harness-loop` skill (`skills/sai-harness-loop/`) drives these steps for a coding agent; this folder is the
agent, the world and the task environment it works on.

## What a run leaves for the verifier

A verifier runs in its own container and sees only `/logs/artifacts/` of the agent's. The harness writes the artifact
contract v1 there (`environment/harness/legal_harness/artifacts.py`), as the run goes and not only when it ends:

- `final-answer.txt`: the agent's final reply, as written, written as soon as the agent has answered and before anything
  of Relay's is flushed. A run that fails before it replies leaves no such file.
- `tool-calls.jsonl`: one JSON object per tool call, in the order the calls began, numbered from 0: `index`, `name`,
  `arguments`, and `result` (the tool's text, cut at 64 KiB with a line saying so) or `error`. The arguments are cut the
  same way when their JSON text is over 64 KiB: each argument over its share is replaced by its start and a line saying how
  long it was, and the others stay as they are. It holds the calls of the
  agent and of its subagents, the built-in tools' too: those a tool ran, and a call the harness refused (a blocked tool) as
  an `error`. A call that no tool ran at all (a tool name the agent does not have, or a call Deep Agents turns back before
  it runs, such as two writes to one path in one reply) reaches no tool callback, so the harness reads it from the
  conversation when the agent's next model call begins and records it as an `error` with the text the agent was told; it
  comes after the calls of its reply that did run. A call made in the very last step before a run was stopped, with no
  model call after it, is not in the file.
  The file is replaced atomically each time a call begins, ends or is refused, so a run that is stopped leaves what it had
  done, and a call that had begun and not ended says so (`error: no result: the run ended first`).

A run is stopped three ways, and the files survive each. A SIGTERM or SIGHUP cancels the run, which writes the files as it
unwinds (a Harbor agent timeout ends the process); a kill that cannot be caught leaves the file as of the last call. A
looping agent ends on the recursion limit, 100 steps by default (Deep Agents' own is 9,999, which would run to the
timeout), with `GraphRecursionError` and no final answer; `recursion_limit: <5 to 1000>` in `agent.yaml` sets another. The
limit does not reach a subagent, which has a graph of its own that LangChain binds to 9,999, so each subagent's model calls
are limited too, to half the recursion limit rounded up (50 by default): a looping subagent ends the run with
`ModelCallLimitExceededError`, and no final answer. And
if Relay's flush or close fails after the agent has answered, the answer and the calls are already written, and the run
then raises an error that says Relay failed.

The folder is `$SAI_ARTIFACTS_DIR`, `/logs/artifacts` by default.

## Run it offline

The tests need [uv](https://docs.astral.sh/uv/) and Python 3.12; no key, no network beyond the package index (and
Docker, for two tests, each skipped where it is absent: the image build, and the live runner's end-to-end test, which also
needs Harbor). From this folder:

```bash
uv run pytest -q                      # all of it, the Docker build included
uv run pytest -q -m "not docker"      # without building the image
```

What they hold: the corpus against `examples/legal-agent` (every reference answer supported by the provision it cites,
the forbidden provision saying something else, the status table); the four tools in-process and over stdio, and each
planted problem; the harness end to end with a scripted tool-calling model against the real world server (the artifacts,
a subagent's calls, `tools.yaml` overrides reaching the tools the model is offered, blocked tools not offered, a skill,
a `middleware.py`, NeMo Relay); the harness's real model client against a scripted OpenAI-compatible endpoint (the
request it sends, the key it uses, chat completions and not the Responses API); the baseline agent folder loaded the way
Harbor's runner loads it; the harness type-checks (mypy, configured in `environment/harness/pyproject.toml`, run by
`tests/test_typing.py`) and each local package lists every package it imports; and the task image, built and asked for a
provision with its network off; and the live runner (`src/live/`): its settings file and what it refuses, the processes it
starts and the environment each gets, `prepare` on the real engines, `controls`, `run`, `compare` and `status` against a
fake runner, every argument list it gives `sai-loop` and `sai-evalset` against the engines' own parsers (no flag is abbreviated),
and the controls' gate on `compare` (no verdict until the five are recorded, and none while the suite is gameable) on the real
engines with a stand-in for Harbor (`tests/test_live_tour.py`). The end-to-end test runs the whole of it through real Harbor and
Docker Desktop, against a scripted endpoint on the host and a made-up key (`HARBOR_BIN=<harbor> uv run pytest
tests/test_live_e2e.py`: a quarter of an hour or so, the first run builds the image; `LIVE_E2E_COMPARE=1` adds the baseline on test
and the compare gate through real Harbor, ten minutes more). The first run of a process that has Relay on imports for several seconds (over 20 on a cold disk): a session fixture
pays for the first Relay run's imports once, before the tests that use Relay.

One more check is for whoever wires the live run, and is not a test (Harbor is not a dependency here): with Harbor's
`harbor/agents/installed/langgraph_runner.py` from a checkout or an install,

```bash
uv run python tests/harbor_runner_check.py <path to langgraph_runner.py>
```

runs Harbor's own runner on `agent/`, with the config Harbor passes, against a scripted endpoint on localhost, and
checks what it and the harness leave: the runner's outputs and the two artifacts.

Another check is for whoever wires the live run: with Harbor installed (0.27.0 was used) and Docker,

```bash
uv run python tests/harbor_trial_check.py <path to the harbor executable>
```

runs one whole Harbor trial: it writes a task (this example's `environment/`, `mcp.toml`'s server, a verifier that reads the
artifact contract), starts a scripted OpenAI-compatible endpoint on the host, and has Harbor build the image, upload `agent/`,
start the world on stdio, run the graph and a separate verifier. It exits 0 on reward 1 with both artifacts back.

**The image.** `environment/Dockerfile` starts from `python:3.12-slim` by the digest of its multi-architecture index (the
comment says which image it was and how to move it), installs with `pip install --require-hashes` from two files that are
`uv export` of `uv.lock`, so the image runs what the tests ran (a test holds the pins to the lock), builds the two local
packages with the pinned `uv-build` and no build isolation, so that nothing is fetched unpinned, and runs as an ordinary
user, not root. After you change a dependency:

```bash
uv lock && uv export --frozen --no-dev --no-emit-project --no-emit-package legal-world --no-emit-package legal-harness -o environment/requirements.txt && uv export --frozen --only-group build --no-emit-project -o environment/build-requirements.txt
```

## NeMo Relay, optional

`LEGAL_RELAY=1` records a run with NeMo Relay 0.11.2 as ATOF events and an ATIF trajectory, under
`$SAI_ARTIFACTS_DIR/relay/` (`atof/events.jsonl`, `atif/trajectory-<session>.json`). **What Relay writes is stripped**,
unless you ask for the content:

| setting | what Relay writes |
|---|---|
| `LEGAL_RELAY=1` | the trace under the strip policy below: the structure, the identifiers and the token counts, and none of the prose |
| `LEGAL_RELAY=1 LEGAL_RELAY_CONTENT=1` | the trace with its content, as the run saw it: messages, prompts, tool arguments and results. Credentials are still redacted. |

The flags are read strictly: `1`, `true`, `yes` or `on` is on; `0`, `false`, `no`, `off` or nothing is off; any other
value is off, with one warning that names the variable and never prints the value. (`LEGAL_RELAY_STRIP`, which an
earlier version read, is gone: stripping is the default, and the variable now only earns a warning.)

### The strip policy

A `pii_redaction` policy runs over every string Relay is about to write: messages, prompts, tool arguments and results,
tool descriptions. It is `relay_config` in `environment/harness/legal_harness/relay.py`, and the real Relay engine
applies it in the tests (`tests/test_relay_policy.py`), where a canary stands for each shape below. In both modes:

- credentials: API keys, bearer tokens, JWTs, AWS, Google and Azure keys, NVIDIA, GitHub, GitLab, Slack and Hugging Face
  tokens, a secret in a URL's query (`token`, `key`, `secret`, `sig`, `pass`, `auth`) and credentials in a URL's userinfo.

In strip mode, also:

- emails, card numbers, IPv4 and IPv6 addresses, and 40-character tokens (the AWS secret key shape);
- every run of nine or more digits that does not touch a letter or an underscore (a phone or national id without
  separators; the digit rule is a word boundary, so `KH0123456789` and `user_0912345678` are not runs to it), and the
  grouped forms of a phone number (`+84-912-345-678`, `090-123-4567`, `0912.345.678`, `090-1234-5678`, `(024)3825-1234`,
  `024-3825-1234`);
- then two rules that replace a string whole, whatever it says: any string with a character that is not printable ASCII
  (a space, a tab, any Vietnamese or CJK letter: all prose), and any string of 49 characters or more (compact JSON, long
  tokens, URLs).

Relay's builtin phone detector is not used: it redacts every ISO date and about a third of UUIDs (see the table below).
The patterns have no lookaround, which Relay's regex engine refuses.

**What still survives.** A string of 48 printable ASCII characters or fewer that no rule above matches goes through: a
one-word reply, a name without a space (`NguyenVanA`), an ASCII account number shorter than nine digits, and an id whose
digits touch a letter or an underscore (`KH0123456789`, `user_0912345678`). Three more things are not text the rules read:

- **Numbers.** The policy is applied to strings. A number in JSON (`{"customer_id": 912345678}` with an int, not a string)
  is published as it is, whatever its length: give a tool its ids as strings.
- **Names.** Relay does not sanitize the names it is given: tool names, argument keys, subagent types, scope names and the
  type names of exceptions are the model's and the code's to choose, and they are published as they are.
- **Exception text.** The message of an exception is a string like any other: a message with a space is replaced whole, and
  a one-token message (`Down('Timeout')`) goes through.

The policy knows the shapes it lists, so **teams add patterns for the identifiers of their own domain**. Add a pattern for
your own id shapes (a national id format, an order id, an account number with a prefix: `KH` and ten digits, for one) to the
lists in `relay.py`, with a canary for each in `tests/test_relay_policy.py`; the canaries there that pin the cases above
are the account of what the policy does today.

### What the policy does to identifiers

The share of each kind of identifier that comes out exactly as it went in, on a thousand made-up samples each from a
fixed seed (`tests/id_samples.py`), by the real engine; a test holds this table.

| identifier | example | left alone: strip policy | left alone: builtin phone detector (not used) | what hits the rest |
|---|---|---|---|---|
| UUID v4 | `1b4e28ba-2fa1-4d3b-a3fc-2b0e8f4e6d1a` | 99.6% | 64.1% | a segment of twelve decimal digits (0.35% of them): the digit-run rule |
| UUID v7 (session ids) | `0190a5d2-7e4c-7a1b-8c3d-5e6f7a8b9c0d` | 99.6% | 66.8% | the same |
| ISO date | `2099-06-01` | 100.0% | 0.0% |  |
| ISO timestamp, Z | `2099-06-01T12:34:56Z` | 100.0% | 0.0% |  |
| ISO timestamp, offset and fraction | `2099-06-01T07:00:00.123456+07:00` | 100.0% | 0.0% |  |
| OpenAI tool-call id | `call_Xy12AbCdEfGhIjKlMnOpQrSt` | 100.0% | 100.0% |  |
| Anthropic tool-use id | `toolu_01A09q90qw90lq917835lq9` | 100.0% | 100.0% |  |
| chat completion id | `chatcmpl-tool-4f8a2b1c9d3e5f6a7b8c9d0e1f2a3b4c` | 100.0% | 77.6% |  |
| LangChain block id (lc_ + UUID) | `lc_1b4e28ba-2fa1-4d3b-a3fc-2b0e8f4e6d1a` | 99.8% | 65.6% | the same |
| LangChain message id (run-UUID-0) | `run-1b4e28ba-2fa1-4d3b-a3fc-2b0e8f4e6d1a-0` | 99.8% | 60.5% | the same |
| trace id (32 hex) | `4bf92f3577b34da6a3ce929d0e0e4736` | 100.0% | 79.1% |  |
| span id (16 hex) | `00f067aa0ba902b7` | 99.9% | 90.4% |  |
| short git sha (7 to 12 hex) | `a1b2c3d4e5f6` | 99.2% | 96.8% | nine or more decimal digits in a row: the digit-run rule |
| sha-1 (40 hex) | `da39a3ee5e6b4b0d3255bfef95601890afd80709` | 0.0% | 71.5% | the AWS secret key detector: any 40-character token has that shape |
| sha-256 (64 hex) | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | 0.0% | 58.9% | the 49-character rule |
| Harbor trial name | `qa-land-0001__AbC12xY` | 100.0% | 100.0% |  |
| provision id (ASCII act number) | `31/2099/QH99#d7.k1` | 100.0% | 100.0% |  |
| provision id (with Đ) | `15/2099/NĐ-CP#d5.k2.a` | 0.0% | 100.0% | the non-ASCII rule |
| version, 3 parts | `0.11.2` | 100.0% | 100.0% |  |
| version, 4 parts | `3.12.14.1` | 0.0% | 100.0% | the IPv4 detector |
| model name | `gpt-4o-mini-2024-07-18` | 100.0% | 76.0% |  |
| epoch seconds (10 digits) | `1793000000` | 0.0% | 0.0% | the digit-run rule |
| epoch milliseconds (13 digits) | `1793000000000` | 0.0% | 0.0% | the digit-run rule |

### Other things to know

- The policy is listed before the exporters in the plugins config. Relay removes plugins in the reverse of the order it
  registered them, and keeps one it cannot remove: with the exporters first, a teardown that fails in the middle of a run
  would remove the policy first and leave the exporters publishing the rest of the run unredacted. The harness also
  never closes the activation while a run's callback handler is attached: when the run has ended, however it ended, the
  handler is detached and the exporters are flushed, and only then does the activation close.
- Relay starts OTLP exporters by itself when `OTEL_EXPORTER_OTLP_ENDPOINT` (or a signal's own endpoint variable) is set,
  so a variable meant for another tool could send the run to a collector, in content mode as clear text. The harness's
  config carries an explicit `opentelemetry: {enabled: false}`, which Relay reads as an opt-out; a test points the
  variable at a collector on loopback and holds that it receives nothing.
- Relay's observability config is `version = 4`; the Deep Agents integration needs both its middleware and its callback
  handler, and the run is not wrapped in an Agent scope of its own (one run, one trajectory).
- Deep Agents adds a general-purpose subagent on its own, which Relay does not instrument, so the harness declares one
  itself, with the same description and prompt and the agent's skills.
- Relay sends the agents' names to the model provider in an `x-dynamo-session-id` header, and its first model step imports
  `langchain-anthropic` lazily, which can add seconds to it.
- The contract's own files (`final-answer.txt`, `tool-calls.jsonl`) are not stripped: they are what the verifier grades.

## Run it live

One setup line and plain commands run the loop's measuring on a real model. The runner is `src/live/` (standard library only);
it reads one file, `.env` beside this README, which git ignores.

**Set up, once.** Copy the example file and put your key on its `NVIDIA_API_KEY=` line (the other settings, `MODEL`, `BASE_URL`,
`CONCURRENCY`, `RUN_DIR` and `HARBOR_BIN`, are optional, and `.env.example` shows their defaults):

```bash
install -m 600 .env.example .env    # then edit it: NVIDIA_API_KEY=<your key from build.nvidia.com>
```

Use a scoped, budget-capped key, and read "Before you use your data" first: a run sends every prompt, tool result and reply to
the endpoint. `install -m 600` makes the file private to you, as a key needs: a `.env` that holds a key and that others can read is
refused, with the `chmod` to run. You need [uv](https://docs.astral.sh/uv/), Docker (Docker Desktop on macOS) and
[Harbor](https://github.com/harbor-framework/harbor) (`uv tool install harbor==0.27.0`, the version this was run with; `HARBOR_BIN`
in `.env` names it where it is not on `PATH`). The settings come from this file and from nothing else: a key exported in your shell is never
used. `BASE_URL` has to be `https://`, or an address on this machine (`localhost`, `127.0.0.1`, `::1`, `host.docker.internal`):
an `http://` URL to another machine would send your key in clear text, and is refused.

**Run it**, from this folder (from anywhere else, add `--project examples/deepagents-legal` after `--frozen`):

```bash
uv run --frozen python -m live prepare                                # needs no key: the eval set, each split as Harbor tasks, a frozen run
uv run --frozen python -m live controls                               # the five controls: oracle and nop on every task (1 and 0), and three agents that use no model on test
uv run --frozen python -m live controls --by "<your role>"            # the same, and record the five with sai-loop controls: a person's step
uv run --frozen python -m live run --arm baseline --split dev         # the agent under study on the dev tasks, 1 attempt each
uv run --frozen python -m live run --arm baseline --split test        # and on the test tasks, 4 attempts each
uv run --frozen python -m live status                                 # where the run is, and what it is owed
uv run --frozen python -m live compare --candidate <run>/loop/round-0/candidates/tighter-search/agent
```

- `prepare` runs the commands of the [walkthrough](../legal-agent/walkthrough.md), exports the dev, test and holdout splits as
  Harbor tasks with this example's world and MCP server and the host of `BASE_URL` as the agent's only network, and freezes them
  with `sai-loop init`, with `agent/` and `ETHOS.md` as the baseline and the controls' floor sealed at 15 % (below).
- `controls` runs the five controls and has the engine summarize each job. Harbor's oracle and nop run on every task of every
  split: a task the oracle cannot solve, or that nop passes, is broken, and the run is thrown away, not changed. On test, one attempt
  each, run the three agents that use no model, which the export wrote beside the test tasks (`controls/`: Abstain, Echo, CiteAll).
  Harbor imports those three into its own process, so they run from a copy that `sai-loop controls-env` made after holding their two
  files to the hashes of the frozen suite, in a folder of the run that only you can enter and that is removed when the step ends:
  never from the export's own folder; a task one of them passes is named as weak, since a reply that is no answer can pass it.
  `sai-loop controls` records the five on test and says whether the suite is gameable at the sealed floor;
  recording is a person's step, so the runner shows the command, and takes it only with `controls --by "<your role>"`; a task with
  no graded trial fails the step, whichever control it is (Harbor exits 0 when every trial of a job raised). Until the five are
  recorded, `compare` gives no verdict.
- `run` has Harbor's `langgraph` agent run an agent folder on a split's tasks (the attempts are the run's own, registered by
  the engine) and the engine make and register the job's summary. `--agent` defaults to the agent under study, the highest
  `round-N/agent`, and takes only a folder of the run: a candidate's runs with the key only after `sai-loop scan-diff` found it
  clean, for the tree that is about to run, and `run` names the executable files it adds or changes, to be read before the key
  goes to them (`middleware.py` runs in the agent's process, with the key in reach). A job is measured once under its name, `<arm>-<split>`: another measurement of the same agent is another
  `--arm`, and a job stopped part-way (a closed laptop, a Ctrl-C) is continued with `run --arm <arm> --split <split> --resume`.
- `compare` is `sai-loop compare` with the round and the two test summaries filled in: give it the candidate's folder, which
  `sai-loop card` seeds, after `run --arm tighter-search --agent <that folder> --split test`; `--baseline` names the arm of the
  agent under study (default `baseline`). The other steps (`card`, `scan-diff`, `accept`, `holdout`, `final`, and the people
  who take them) are the skill's.

**The controls' floor.** `prepare` seals `--controls-floor 0.15` for this example (the engine's default is 0.10): the share of the
judged test tasks a control that uses no model may pass before the suite is called gameable. Two of the 18 test cases are weak in a
known way: two questions name their article, so Echo passes 2 of the 18 test tasks (it repeats the question), and a spray of ten
citations satisfies the evidence checks of two cases, so CiteAll passes 2 of 18. Each is 11 %, over the default and under 15 %, and a
third weak case (17 %) would make the suite gameable still. The floor is a rule fixed before any measurement, sealed with the others
by `init` where nothing moves it afterwards (`rescope` included), and not a waiver: it excuses no failed run, and it is this example's
own, for these two cases. Hardening them is the experts' follow-up, in a new run, since the tasks of a run never change; on an eval
set of your own, leave the default.

A run's files go to `RUN_DIR`, by default `~/.cache/sai-analysis-skills/deepagents-legal/live`, outside the repository (the
runner refuses a folder git would track): `eval-set/`, `loop/` (the `sai-loop` run), `jobs/` (Harbor's job folders: transcripts,
so as private as the questions) and `summaries/`. `prepare` needs a new or empty folder, and makes it, and `jobs/` and `summaries/`,
mode 700: the transcripts sit under them, and what keeps them from the other users of the machine is those folders, since Harbor
uploads its own files into the container, where the agent is another user, and the tasks the export writes are read there in the
same way: neither can be made private by mode. The runner offers
to delete a folder only if it made it (a `.live-run` marker, or a sealed loop in it): never one that `RUN_DIR` merely names.

**The key.** The runner holds it as a secret that prints as `***` and gives it to Harbor in its environment under a private name
(`LIVE_MODEL_API_KEY`, which Harbor reads by name with `--api-key-name`), so that the agent's container gets one copy, as
`OPENAI_API_KEY`. It is in no argument the runner starts and in no log line or file, and the runner scans the run's folder for it
(as it is, URL-encoded and in base64) after each Harbor job: if it finds the key in a file it stops, names the file and tells you to
rotate it. Harbor itself, though,
starts each command in the container as `docker compose exec -e OPENAI_API_KEY=<key>`, so while a trial runs the key is readable
from the process list (`ps`) of the machine: run on a machine only you use, and rotate the key after a run on a shared host. Harbor
gets a short environment of its own, so that the other keys in your shell (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
`LANGSMITH_API_KEY`, which Harbor would forward into the agent's container by name) are not there, and with its telemetry off.

**What it costs.** A trial is one agent run on one task and makes several model calls: about 4 to 12 for this agent (a rough
figure, not measured here; the `turns` of each trial in `summaries/<arm>-<split>.json` are its calls). The eval set has 14 dev,
18 test and 8 holdout tasks, so one round with two candidates is the baseline on dev (14 trials) and on test (72: 18 tasks, 4
attempts each) and each candidate on test (72 each), 230 trials, roughly 900 to 2,800 model calls; the holdout at the end adds
48 trials. build.nvidia.com limits a key to about ten calls a minute, which is why `CONCURRENCY` defaults to 2, and at that rate
a round takes hours. The controls call no model. Results are not checked in: a run's summaries and its kept agent stay in
`RUN_DIR`, or beside this README, and out of the repository's history until their owner says.

Compass is not wired yet: `sai-trace compass-input` reads Langfuse-style trace exports, and a Harbor trial leaves its trajectory
as ATIF (and, with `LEGAL_RELAY=1`, Relay's ATOF and ATIF), so the trials' traces need to reach it in the form it reads. And
Docker Desktop on macOS cannot enforce Harbor's per-container network rules (Colima can): the allowlist is the policy, not a
proof, and `run` says so each time it starts on Docker Desktop.

## Notes

- A harness reads the agent folder strictly: an unknown key in `agent.yaml` or `tools.yaml`, a tool name no server offers, a
  parameter a tool does not have, a skill folder with no `SKILL.md` (or whose `name` is not the folder's, or with no
  `description`), an empty `enabled` list, a `skills_dir` that is not there, a task with no MCP servers, or an MCP header
  whose `${VAR}` is not set stops the run with the file and the key (or the variable) named, so that a lever that does nothing is never mistaken for a change that did not help.
- The harness waits 60 s for each MCP server to start (spawn or connect, handshake, list its tools) and 120 s for the
  answer to any one MCP request; `MCP_START_TIMEOUT` and `MCP_CALL_TIMEOUT` in `environment/harness/legal_harness/tools.py`
  set other values. A tool call that is late comes back as an error the agent is told (`Timed out: the tool ... gave no
  answer within ...`) and the run goes on; a server that does not start stops the run, naming the server.
- The world reads its corpus from `--corpus`, else `$LEGAL_WORLD_CORPUS`, else `/opt/legal-world/corpus`, where the image
  keeps it.
- The agent works on an in-memory file system. Only its skills are real files, and they are read-only to it.
- `tool-calls.jsonl` names the tools as the MCP server does (`search_law`, `get_provision`, `get_document`,
  `check_validity`); the legal-agent example's `plan.yaml` names the tools of the agent its traces came from, which are
  other names.
