---
name: sai-harness-loop
description: Use when you want to improve an AI agent's harness (system prompt, tool descriptions, routing, skills, middleware, context) with measured evidence, keeping a change only if it beats the agent under study on frozen tasks its author never saw, and reading the result once on a holdout.
---

# Improve an agent's harness, measured

Runs a loop of small, pre-registered changes to an agent's harness, each kept or dropped by an engine on tasks whoever made the change never saw.
- **The engine** (`sai-loop`) judges and keeps the books. It freezes the tasks, the suite, the ETHOS and each round's agent;
  holds a candidate to one lever and out of the tasks' text (`scan-diff`); applies the keep rule to two summaries
  (`compare`); counts the stop rule; and records the holdout's single read (`holdout`, `final`). It runs nothing: not your
  agent, not Harbor, not Compass.
- **The runners** run what is measured. Harbor runs the agent on each task and grades it with the task's own verifier; NeMo
  Relay captures a run's trace; NeMo Compass reads trajectories and finds the problems that recur.
- **You** drive the steps, and write a candidate only as an experimenter who sees what the rules below allow.
- **The people** own what no engine decides: the ETHOS, the experts' labels, which KEEP to accept, what the Change Scope
  allows, the holdout, and every endpoint that sees their data.

The files and formats are `references/contracts.md`; the keep rule and the numbers beside it are `references/keep-rule.md`;
running the whole loop inside an organisation's own infrastructure is `references/on-prem.md`. `examples/deepagents-legal/` is
a worked example on a LangChain Deep Agents agent.

## Rules (non-negotiable)

- **The engine judges, never you.** A candidate is kept or dropped only by `compare`: KEEP or DROP. INCOMPLETE and NO
  DECISION are no verdict. Never edit a summary, a compare file, a `decision.json`, `rules.yaml`, `ledger.jsonl` or anything in `frozen/`, and
  never say a change helped except as `compare` says. Accepting what `compare` did not say KEEP for is the person's call,
  with `--by-judgement REASON`: never yours.
- **What the loop is measured by never changes during a run.** The tasks, their verifiers, the suite, the ETHOS and the rules
  are frozen at `init`. `verify-frozen` names what changed, and the engine refuses to scan, compare, accept or open the
  holdout after a change. A task or a verifier that is wrong ends the run: fix it for the next one (a new `init`). A failure
  no check catches goes to `sai-eval-set` as new cases for the experts, and is used from the next run, never in this one.
  The seals, the history and the ledger are tamper-evident, not tamper-proof: anyone who can write into the run folder can append a
  chained ledger entry and reseal the rules, and get through. What stops that is who may write there (file permissions, a sandbox),
  not the engine.
- **The experimenter never sees a judged task.** Each round's candidates are written by a fresh session whose working folder is
  the one `sai-loop brief` makes: copies, outside the run, of the `round-N/agent/` of the round, the dev tasks' instructions (no
  tests and no solutions, even for dev), `ETHOS.md`, a `LOG.md` of decisions, levers and hypotheses with no count or score, the
  Compass insights made from dev trajectories, and sai-trace-review's report. The folder carries settings that deny the run's
  folder, the folders of the dev, test and holdout tasks and the suite that `rules.yaml` names, and the engine, so the session
  sees only what is in it. Those deny rules are the weaker control, since they bind the assistant's tool calls and not every way a
  shell can reach a path: **a sandbox is the stronger one.** Run the experimenter session in one (NVIDIA OpenShell, for example)
  whose policy gives it the brief folder and the model endpoint, and leaves the run folder outside its policy altogether, with the
  deny rules beside it. Never the test or holdout tasks, `rules.yaml`, `frozen/`, the `compare-*` files, a summary of the test or
  holdout split, `holdout.json` or `final.*`: they are not in it, and the engine refuses to put them there. A `scan-diff` finding
  names a held-back task's id, never its text: where ids are sensitive too, show the experimenter the findings without the task
  column.
- **One lever per candidate, and nothing specific to a case.** A candidate changes one lever, within that lever's surfaces; a
  round holds at most the candidates `rules.yaml` allows; and no task id, expected value or sentence of an instruction goes into
  the agent (`scan-diff`). Fix what a scan finds in the candidate: never go around it with `--by-judgement` yourself.
- **People decide what the engine can't.** `accept`, `rescope` and `holdout` are the person's steps: show the command, and run it
  only when they say so in this conversation, naming the candidate, with `--by` and their role, which the record keeps and the
  engine requires. `references/settings-orchestrator.json` makes the assistant ask the person at the prompt before each of them,
  and before any flag that stands for a person (`--approved`, `--by-judgement`, `--endpoint-cleared`, `--attempts-override`,
  `--early`, `--controls-floor` of `init`, `--again` of `compare`, `controls` and `final`, and `--without-controls` of `compare`):
  install it. The engines take a flag whole and no abbreviation of one (`--with` is not `--without-controls`), because a rule
  reads the flag in the command's text. A with-approval lever is used only after the person approved that change (`--approved` on
  the card records it). The ETHOS and every expert label are theirs. The model is with-approval by default, and so is a
  per-subagent model or a route between models: the engine reads a subagent's `model` as routing, since it lies under
  `agent.yaml#subagents`, so it will not ask: you do.
- **Traces and eval sets hold your users' words.** Compass and the agent's own model endpoint see content, unmasked: run each
  only against a model and an endpoint your organisation has cleared for that data, for example a model you host yourselves
  (`references/on-prem.md`). `sai-loop traces` and `sai-trace compass-input` build a bundle only on `--endpoint-cleared`, the
  person's word that the endpoint is cleared: never pass it for them. Read traces only through their engines. Keep run
  folders, bundles, job folders and eval sets out of git, and never paste a task, a trace or a trajectory into a card, a
  note, `LOG.md` or a prompt.
- **Harbor's telemetry is off, and its agent is named.** Every Harbor command starts `HARBOR_TELEMETRY=0`, because
  Harbor's telemetry is on by default, and names the agent with `-a`: Harbor's default is the oracle, which solves every
  task, so a run without `-a` tests no agent. Keys go in the environment (`OPENAI_API_KEY`), never in `--ak`, a URL, a file
  or a note.
- **A candidate runs with a real key only after `scan-diff` and a person's read.** Every executable file a candidate adds or
  changes (`middleware.py`, anything under `tools/`, a script in a skill) runs inside the agent's process, with the key in reach,
  and can rewrite what the verifier grades. The person reads each of them first, and the run uses a scoped, budget-capped key on a
  network that reaches the model endpoint and nothing else.
- **Never send anything.** No email, upload, push, ticket or post: the loop writes files. Sharing a report, an export or the
  final agent is the person's step.
- **Your writes.** You write a candidate's `agent/` (as the experimenter), and nothing in a run but through `sai-loop`: a card
  with `card`, a note with `log`. Everything else in a run is the engine's.

## The commands

`<skill>` is the folder that holds this file, such as `.claude/skills/sai-harness-loop`. Run the engine from anywhere as

```bash
uv run --frozen --project <skill>/engine sai-loop <command> …
```

written out in full every time: a shell variable holding that command does not split into words in zsh. The first run sets
up the engine's environment (Python 3.11 or later, and PyYAML) in `<skill>/engine/.venv`: it needs the network once.
`--frozen` keeps the engine's `uv.lock` as it ships. Exit codes: 0 done, 1 the command found something it reports
(`verify-frozen` a change, `scan-diff` a finding, `compare` no verdict), 2 refused or used wrongly (stderr says what to do
instead; a refusal writes nothing).

### sai-loop

- `init <run> --suite FILE [--suite FILE …] --tasks dev=DIR --tasks test=DIR [--tasks holdout=DIR] --agent DIR [--ethos FILE] [--rounds N] [--candidates N] [--stop-after-no-keep N] [--attempts dev=1,test=4,holdout=3] [--alpha P] [--gain-alpha P] [--controls-floor P] [--min-judged-tasks N]`:
  makes the run's folder (new or empty, and out of git) and freezes what no round may change: each suite file (the Harbor
  export writes one for each split, so give each once), each split's tasks, the ETHOS and the baseline agent, which it copies
  to `round-0/agent/`. The budget and the attempts have the defaults step 1 gives. `--alpha` (0.05) is the level at which a
  drop blocks a KEEP, `--gain-alpha` (0.10) the level the chance of a gain must be below for one (1 turns that test off),
  `--controls-floor` (0.10) the share of the judged tasks a degenerate control may pass (step 5), and `--min-judged-tasks` (10, or half
  of the test tasks where there are fewer than 20) the judged tasks a compare needs: all are sealed with the rules. `init` and `status` print an `underpowered` note where the judged test tasks and the attempts give a real gain of 15 points less than an 80 %
  chance of a KEEP (the grid in `references/keep-rule.md`), and say so where the gain test is off.
- `verify-frozen <run>`: recomputes every frozen hash and names what changed (exit 1 where something did).
- `card <run> --round N --candidate NAME --lever LEVER --hypothesis TEXT --change TEXT --evidence KIND:REF [KIND:REF …] [--approved]`:
  pre-registers a candidate before it is built or measured, and seeds `round-N/candidates/NAME/agent/` as a copy of the
  round's agent: the only place it is edited. The lever is one of `prompt`, `tool`, `routing`, `skill`, `middleware`,
  `context` or `model`; the evidence kinds are `compass`, `review`, `trace` and `eval`, each with an id. A card is never
  rewritten.
- `scan-diff <run> --round N --candidate NAME`: holds the candidate's changes to its lever's surfaces and out of the tasks'
  text. Exit 1 lists findings, each a kind, a file and a line, never the text it matched.
- `compare <run> --round N --candidate NAME --baseline SUMMARY --against SUMMARY [--again REASON --by ROLE] [--without-controls REASON --by ROLE]`: applies the keep rule to the summaries of
  the agent under study and of the candidate, both on the test split: KEEP if it passes more trials (or as many and more
  checks), no task and no check passes significantly fewer times (a one-sided Fisher exact test at alpha) and its gain is shown
  (the chance of a gain this large if the agents were the same, over all trials, is below gain_alpha), else DROP (exit
  0); INCOMPLETE or NO DECISION (too few judged tasks, or the controls owed or the suite gameable: step 5) is no verdict (exit 1). A drop that is not significant does not
  block, and is listed with the flipped trials: read them before accepting. Tasks no check judges (`behavior_unchecked`) are left
  out and listed as unjudged. It takes only summaries `summarize` registered, of the agents it compares, and a candidate's second compare needs `--again REASON` and `--by ROLE`, the person's call (the first record is kept), as does one `--without-controls REASON`. The rest is `references/keep-rule.md`, which says what a KEEP does not say.
- `controls <run> --summary NAME=FILE [--summary NAME=FILE …] --by ROLE [--again REASON]`: records the five controls (step 5) in `controls.json`, never
  replaced (`--again` keeps the first): `oracle`, `nop`, `abstain`, `echo` and `cite-all`, measured on test, each given once, and `baseline` if you have it. The
  oracle must pass every task and nop none, else the eval is broken and nothing is recorded; exit 1 where the suite is gameable.
- `controls-env <run> --out DIR`: holds the export's `controls/sai_controls.py` and `pool.json` to the sha256 the run's frozen test-split suite names, and copies those bytes into a
  new folder (mode 0700, the files read-only) for `PYTHONPATH`; it prints the commands that run the three, and makes nothing where a file changed or the suite lists none.
- `status <run>`: where the run is, what is decided, what is owed next, and STOP when the round budget is used or the
  no-keep rule is met; its `note:` lines say again what `init` said of the run's power. Exit 0; 2 where a frozen folder it counts from is gone.
- `accept <run> --round N (--candidate NAME | --none) --by ROLE [--by-judgement REASON]`: the person's step: closes the round and
  carries the candidate's agent (or the round's own) into `round-(N+1)/agent/`. It refuses a candidate whose compare is not
  KEEP or whose scan is not clean, unless the person gives `--by-judgement` and a reason, which is logged; a candidate that
  changed after it was measured is never accepted. It prints how many times the candidate was compared.
- `holdout <run> --by ROLE [--again REASON] [--early REASON]`: the person's step: records the holdout's single read, once the loop has
  ended. `--early` is a read before STOP, `--again` a second read; each needs its reason.
- `rescope <run> [--lever LEVER=SCOPE …] [--surfaces FILE] [--gain-alpha P] --reason TEXT --by ROLE`: the person's step, and the one way to change
  which levers a candidate may use (`yes`, `no` or `with-approval`), where a lever's surfaces are, or the level of the gain test. The
  rules are sealed again with an audit entry, and it refuses while the open round has a candidate that was not measured.
- `summarize <job> --run RUN --split dev|test|holdout --arm LABEL [--agent DIR] [--attempts-override REASON] --out FILE`: makes the
  summary `compare` reads from a Harbor job folder, and registers it in the run's ledger with where it came from: the agent as
  the job ran it (the copy of the project in each trial), the runner's model and endpoint, and the coverage of every task. It
  refuses a job with a task outside the split, a trial in two folders, trials of different agents, and more trials of a task than
  the rules register (`--attempts-override` says why), and never overwrites a file; `--agent` names the folder the job ran, and
  is the only record of the agent where the trials hold no copy.
- `final <run> --baseline SUMMARY --final SUMMARY [--again REASON]`: the holdout report, `final.json` and `final.md`: the final
  agent against the baseline on the holdout, once, with no verdict. It refuses before the holdout's read is recorded, and an
  incomplete measurement without spending the report.
- `traces <job> --out DIR --run RUN --endpoint-cleared [--split dev] [--ethos FILE]`: makes a Harbor job's dev trajectories,
  joined to their scores, input for NeMo Compass: `traces.jsonl`, `compass.yaml` and `manifest.json`. Dev only: a job with a
  test or holdout trial is refused. The trajectories are not masked, which is why it needs `--endpoint-cleared`; it runs the
  conversion in an isolated environment, so it needs uv and the network.
- `brief <run> --round N --out DIR [--candidate NAME] [--insights FILE] [--review FILE]`: makes the experimenter's folder of
  copies, outside the run (`references/contracts.md`, "The experimenter's folder"): the agent (with `--candidate`, that
  candidate's copy to edit, and its `CARD.md`), the dev tasks' instructions only, `ETHOS.md`, a log of decisions, levers and
  hypotheses with no count or score, the two files given, `BRIEF.md` and a `.claude/settings.json` that denies the run's folder
  and the engine. It refuses a file from inside the run, a text or a name that holds a test or holdout task, and leaves nothing.
- `log <run> --round N --note TEXT`: adds one line to `LOG.md`, the run's memory. Write a note with no number in it: a number could
  be a score, and `brief` leaves such a note out of what the experimenter reads.

### The other tools

These run outside the engine, from their own skills and command lines, as the team runs them. `sai-trace-review` and
`sai-eval-set` have their own SKILL.md: run them as those say.

- `sai-trace compass-input <trace files…> --out <dir> --endpoint-cleared [--hide-file FILE] [--ethos ETHOS.md] [--exclude LABEL] [--check]`:
  sai-trace-review's engine makes production trace exports (Langfuse JSON) into masked input for Compass, past a review's
  limit of ten. It builds only on `--endpoint-cleared`: masking is a second line of defence, and the control is the
  endpoint. List the names to hide in a file (`--hide-file`), never on the command line; `--check` has Compass's own loaders
  read the bundle.
- `sai-evalset export <set> --format harbor --split dev|test|holdout [--holdout] (--image REF | --environment DIR) [--mcp FILE.toml] [--agent-network allowlist --allowed-host H] [--name N]`:
  sai-eval-set's engine freezes one split of the experts' set as Harbor tasks, each with a deterministic verifier, and a
  `suite.json`. Export each split with the same options and `--name`. The holdout leaves only with `--holdout`.
  `--image` or `--environment` is the agent's task environment (the world its tools run in); `--agent-network allowlist
  --allowed-host <the model endpoint's host>` lets the agent's container reach its model and nothing else.
- Harbor runs the agent on each task in a container and grades it. `-p` is the tasks folder, `-a` the agent, `-k` the attempts
  per task, `-n` the concurrent trials, `-o` the jobs folder, `--job-name` the job's folder and `-y` skips Harbor's
  confirmations:

  ```bash
  HARBOR_TELEMETRY=0 harbor run -p <tasks> -a <agent> -k <attempts> -n <concurrency> -o <jobs> --job-name <name> -y
  HARBOR_TELEMETRY=0 harbor run -p <tasks> -a langgraph --ak project_path=<agent dir> --ak skip_install=true -m openai/<model> --base-url <endpoint> -k <attempts> -n <concurrency> -o <jobs> --job-name <name> -y
  HARBOR_TELEMETRY=0 harbor run -p <tasks> -a oracle -k 1 -n <concurrency> -o <jobs> --job-name <name>-oracle -y
  HARBOR_TELEMETRY=0 harbor run -p <tasks> -a nop -k 1 -n <concurrency> -o <jobs> --job-name <name>-nop -y
  ```

  The second runs a LangChain Deep Agents or LangGraph agent from its own project (its `langgraph.json`) under Harbor's
  `langgraph` agent; the task image already holds the runtime, so Harbor installs nothing (`skip_install`), and the key
  is read from `OPENAI_API_KEY` in your shell. The last two are controls (step 4): `-a oracle` solves each task from its
  reference, so every task must score 1, and `-a nop` does nothing, so every task must score 0.
- `cd <bundle> && compass --config compass.yaml`: runs NeMo Compass on a bundle, from the bundle's folder (its paths resolve
  from the working directory). Its `model` and `api_base` are placeholders that fail closed: replace them with the endpoint
  your policy cleared, and set `COMPASS_API_KEY` to that endpoint's key. Leave `COMPASS_TELEMETRY_LANGSMITH_API_KEY` unset: it
  exports Compass's model calls, which hold the trajectories, to LangSmith. Compass writes `insights.yml`, which cites trace ids.
- `npx skills add nvidia/skills --skill ethos-orchestrate --skill ethos-explore --skill ethos-write --agent <assistant>`:
  installs NVIDIA's ETHOS skills, which help to write ETHOS.md (step 2). It downloads: ask the person first.
- `npx skills add NVIDIA-NeMo/eval-author --skill '*' --agent <assistant>`: installs NeMo Eval Author's skills, which build
  evaluations and audit them for gaps in coverage (step 6). It downloads: ask the person first.

## Levers (LangChain Deep Agents)

A candidate changes one lever. The default surfaces below are the layout of `examples/deepagents-legal/agent/`:
`agent.yaml`, `tools.yaml`, `skills/` and `middleware.py`. An agent with another layout (a LangGraph project with its own
files) gets its surfaces once, before its first card: the person runs `rescope --surfaces FILE --reason TEXT`, where `FILE`
maps a lever to its patterns. The ETHOS's Change Scope sets each lever's scope the same way.

| lever | scope | default surfaces | in a Deep Agents agent |
|---|---|---|---|
| `prompt` | yes | `agent.yaml#system_prompt`, `prompts/**` | the system prompt: the role, the procedure, when to stop, the shape of the answer. Say what to do and in what order; never what the verifier checks. |
| `tool` | yes | `tools.yaml`, `tools/**` | what the model is told of each tool: its description, its parameters' descriptions, and which tools are offered (`enabled`, `blocked`), in `tools.yaml`; or in the MCP server's own metadata where the Change Scope lets the server change (then it needs a surface). The model reads them on every call: a vague one costs steps. |
| `routing` | yes | `agent.yaml#subagents`, `routing.yaml` | when the agent hands work on: each subagent's name and description (the model picks by description, and Deep Agents adds a general-purpose subagent of its own, so overlapping descriptions are a common flaw), its prompt and tools, and the plan engine's rules (when the agent writes a plan first). A per-subagent model is a model change. |
| `skill` | yes | `skills/**` | Agent Skills: a folder with a `SKILL.md` (a `name` equal to the folder's, and a `description`) that the agent loads when the description fits. Add a procedure, correct one, narrow a description. |
| `middleware` | yes | `middleware.py`, `middleware/**` | code around the model and tool calls: a guard, a retry, an argument fix-up, an output check. The strongest lever, and the only one that runs code with the key: a person reads it first. Where a rule must always hold, this carries it, not a prompt. |
| `context` | yes | `agent.yaml#context`, `context.yaml` | what the model is shown and how long the agent runs: how history is summarised and tool output cut or offloaded to files, what memory files hold. Any other key of `agent.yaml` (a temperature, a recursion limit) is unclassified: `scan-diff` reports a change to it until the person puts it on a lever with `rescope --surfaces`. |
| `model` | with-approval | `agent.yaml#model` | which model answers: another model, a per-subagent model, or a route between models per call (NeMo Switchyard, which also runs as a NeMo Relay plugin, with parts labelled Beta, Alpha and Demo). A person approves, and the endpoint must be one the data rule allows. |

## The NVIDIA stack

What each piece does in the loop. Its maturity (beta, preview, none labelled) is NVIDIA's own and changes: look it up, never
copy it from here. `sai-trace stacks --problem <words>` prints the catalog's entry, and say a piece's maturity wherever you
recommend it; never present a beta or preview piece as generally available. `examples/deepagents-legal/` is the worked example: a
Deep Agents agent, its ETHOS, a task environment and the commands of each step.

- **NeMo Relay** captures a run's trace (ATIF and ATOF files, OpenTelemetry) through its Deep Agents integration. Its
  `pii_redaction` plugin strips strings before they are written, and the team adds patterns for its own identifiers.
- **NeMo Compass** reads stored trajectories and finds the problems that recur (tool issues, cost, divergence from the ETHOS, failed
  graders) as insights. It sends the trajectories and the ETHOS to its model and redacts nothing.
- **NeMo Eval Author** is agent skills that build evaluations for a custom agent and audit an existing one for gaps in behaviour
  coverage, with Harbor.
- **Harbor** runs the agent on each task in a container and grades it with the task's verifier. Its `langgraph` agent runs the team's
  own graph from its `langgraph.json`. It is an open-source framework (`harbor-framework/harbor`), not an NVIDIA catalog entry.
- **NeMo Fabric** is one adapter interface to run and evaluate other harnesses (a `deepagents` adapter, and `remote-agent` for one
  that is a black box): for an agent that is not a LangGraph project.
- **OpenShell and NemoClaw**: OpenShell runs an agent in a kernel-isolated sandbox under network and credential policy, and
  NemoClaw installs an agent into one. Run candidates there where the policy asks for sandboxed runs, and the experimenter session
  there too, with the run folder outside its policy. The keep rule comes from NemoClaw's agent-optimization example.
- **NeMo Switchyard** routes each model call between models, so a route is a `model` change. It is also a Relay plugin.

## 0. Say it once

Before you read any trace, task or trajectory, tell the user once: "This loop runs your agent on your tasks and has models
read the runs. Two models see content, unmasked: the one the agent runs on (every prompt, tool result and reply) and the one
Compass is configured with (the dev trajectories and the ETHOS). What you show me goes to the model I run on. Only continue if
your organisation's policy allows this for this data, and tell me which endpoints it has cleared." Continue only on the
user's yes; a request to run the loop on these files counts once it names the endpoints. Without a model cleared for Compass,
do every step but Compass's.

## 1. Scope

- Learn what the agent is for, who owns it and what the team wants from it: a quality goal, a cost or latency limit. Ask when
  the request does not say, or list them as questions where you can't ask.
- Find the agent's folder and read it: where its prompt, tool descriptions, subagents, skills, middleware and settings live,
  and which lever each is. A layout other than the default needs its surfaces set before the first card.
- Learn the runner. A LangGraph or Deep Agents project runs under Harbor's `langgraph` agent from its `langgraph.json`;
  another harness runs through NeMo Fabric's adapters; whatever runs it, only `sai-loop summarize` registers a summary, from a
  job folder in Harbor's layout, and `compare` refuses one written any other way (`summary-unregistered`; `references/contracts.md`, "The summary").
- Ask the endpoint policy, and keep the answers for the run's first `log` note: which model endpoint the agent runs against,
  which model and endpoint Compass uses, and which assistant drives this skill, each cleared by the organisation for this
  data; where the traces and the eval set are kept; and which network the agent's container may reach.
- Ask who owns the ETHOS, who labels (the experts), who accepts a round and who owns the holdout. Write roles, such as "the
  agent's owner", never a person.
- Fix the budget with the owner: rounds (6 by default), candidates a round (2 by default, at most 4: the more a round
  measures, the likelier one is kept by chance), the rounds in a row without a keep that stop the run (2), and the attempts
  per task (1 on dev, 4 on test, 3 on the holdout: fewer on test and a real gain is mostly sent away, which `init` says).
- Pick the run's folder, such as `runs/<YYYY-MM-DD>-<label>/`, in a git-ignored folder or outside the repository.

## 2. Intended behaviour: ETHOS.md

`ETHOS.md` says what the agent is for and how it should behave. Compass judges traces against it (its ETHOS-divergence
signal), the task authors write from it, and the run freezes it: it is never edited mid-run. `init` needs one, and refuses an
ETHOS without Mission, Intended behavior, Failure conditions and Change Scope sections, each with something under it.
- Draft it from evidence, not from the agent's own prompt: the sai-trace-review analysis of production traces (step 3) and the
  eval plan show what users need and where the agent fails them. NVIDIA's ETHOS skills help to write it (`ethos-orchestrate`,
  `ethos-explore` and `ethos-write`; the install is in the commands).
- The sections to write, with `examples/deepagents-legal/ETHOS.md` as a model: Mission; Intended behavior, numbered and
  testable; Failure conditions; Tools; Harness; a **Change Scope** with one line for each lever (yes, with-approval or no) and
  "no" for the world the agent works in, the tasks, the verifiers and the ETHOS; Evaluation Setup; Metric Semantics, which
  says what the verifier does not judge; and Open Questions.
- Until the owner confirms every line, it is a draft: read it back to them in short, and fix what they correct, before `init`.
- If the Change Scope differs from the engine's defaults (every lever yes, the model with-approval), the person sets it once,
  before the first card, with `rescope`.

## 3. Evidence from production traces

- Run `sai-trace-review` on up to ten production traces, as its own SKILL.md says. Its report's findings and revisions are
  evidence for the ETHOS and the eval plan. The report is masked and made of public sources only, and the traces it quotes stay out of
  the eval set (step 4), so it is the one product of production traces the experimenter may read (step 6).
- For more than ten traces, `sai-trace compass-input` makes the exports into a bundle for Compass, which finds the problems
  that recur across them. It builds only on `--endpoint-cleared`, and masking is no control: run Compass as the commands say.
  The `insights.yml` cites trace ids, which the bundle's manifest maps back to files.
- This step is for knowing what fails in production, so that the ETHOS's failure conditions and the eval's cases cover it.
  The Compass insights made from many production traces go to the people, the ETHOS and the eval plan, and not to the experimenter:
  an eval case may come from the same traffic, and what the experimenter reads must not be a test case in disguise. (The insights it
  reads are those of the dev trajectories, step 6.)

## 4. The eval

- The tasks come from an eval set the experts labelled. `sai-eval-set` builds it, and only an expert's signature makes a case
  count: follow that skill's plan, sheets and gate. Keep the traces the review quoted (step 3) out of the set's sources, or
  tell the experts they were seen.
- Export Harbor tasks once for each split, with the same options and `--name`: `sai-evalset export <set> --format harbor
  --split dev`, then `--split test`, then `--split holdout --holdout`, each with `--image REF` or `--environment DIR`, the
  `--mcp` file where the agent's tools are an MCP server, and `--agent-network allowlist --allowed-host <the model endpoint's
  host>`. Each export writes `release/<v>/harbor/<name>/suite.json` and a `tasks/` folder with one task for each case.
- A case whose expected behaviour (abstain, clarify, refuse, refer) has no typed check carries `behavior_unchecked: true` in
  its suite: a confident wrong reply passes it. The loop leaves such tasks out of every verdict and says so (`unjudged`): read
  their replies yourself, and tell the person which they are.
- Run the controls on every split before round 0: `-a oracle` must score 1 on every task and `-a nop` 0. A task that fails a
  control is broken: fix it in the eval set and export again, before `init`. A task found broken later is a reason to end the
  run, never to change it. The export also ships three controls for the degenerate strategies a verifier can be fooled by: the controls of step 5.
- Prove the network where the agent must reach only its model endpoint: Docker Desktop on macOS cannot enforce Harbor's
  per-container rules, and Colima or a Linux Docker host can (`references/on-prem.md`).

## 5. Freeze

```bash
uv run --frozen --project <skill>/engine sai-loop init <run> --suite <dev suite.json> --suite <test suite.json> --suite <holdout suite.json> --tasks dev=<dev tasks> --tasks test=<test tasks> --tasks holdout=<holdout tasks> --agent <agent dir> --ethos <ETHOS.md>
```

- `init` freezes each suite file, each split's tasks, the ETHOS and the baseline agent (copied to `round-0/agent/`), and
  seals the rules. It refuses a run folder that is not new, that git would track, or that lies inside a frozen folder. Run
  `sai-loop verify-frozen <run>`, then `sai-loop status <run>`, and read what is owed.
- If the ETHOS's Change Scope or the agent's layout differ from the defaults, the person runs `sai-loop rescope` now, before
  any card: the engine seals the new rules and records why.
- Make the first `log` note the endpoint policy of step 1. A run holds the agent's prompts and notes on its failures: it
  stays out of git, and out of anything shared.

### Controls

Record five controls on the test split before round 0: a verifier can be passed by a reply that is no answer, and an agent that always abstains is kept
against a baseline that fails every answerable task.
- Run each with `-k 1` (they use no model, so they answer the same every time): `-a oracle` (it passes every task), `-a nop` (none), and the export's `controls/`.
  Harbor imports those three into its own process, with your environment and keys, so first `sai-loop controls-env <run> --out <a new folder>`, which holds their two files to the
  hashes of the frozen suite and copies them there (mode 0700); then `PYTHONPATH=<that new folder> HARBOR_TELEMETRY=0 harbor run -p <the test tasks> -a sai_controls:Abstain -k 1`,
  and `sai_controls:Echo` and `sai_controls:CiteAll` (abstain: a polite refusal; echo: the question given back; cite-all: a window of the corpus's references). Never `PYTHONPATH` the
  export's own folder, and give them no `--ak`: a control that ran with an option is refused.
- `sai-loop summarize <job> --run <run> --split test --arm <control> --out <summary>` for each (`--arm cite-all` for the last), then `sai-loop controls <run>
  --summary oracle=<file> … --summary cite-all=<file> --by <their role>`, with `--summary baseline=<file>` once the baseline's test summary exists.
- Until then `status` says controls owed and `compare` gives NO DECISION (controls owed). A degenerate control that passes more than a tenth of the judged
  tasks, or as large a share as the baseline, makes the suite gameable (NO DECISION: suite gameable): a task a control passes is weak, so fix the eval with
  the experts and start a new run, never by editing a frozen task mid-run. An unjudged task counts toward none. Only the person goes on without the
  controls: `compare --without-controls REASON --by ROLE`; a keep made so says it, with the reason and the role, in the decision, in `status` and in the final report.

## 6. A round

A round is numbered from 0 and starts from `round-N/agent/`: the baseline in round 0, then the agent the last `accept` carried
on. `sai-loop status <run>` says what is owed (the controls first): do that, and run `sai-loop verify-frozen <run>` before each round.

1. **Measure the agent under study** on dev (`attempts.dev` attempts, 1 by default) and on test (`attempts.test`, 4): a
   Harbor job on each split's tasks, with the agent's folder as the project:

   ```bash
   HARBOR_TELEMETRY=0 harbor run -p <dev tasks> -a langgraph --ak project_path=<run>/round-N/agent --ak skip_install=true -m openai/<model> --base-url <endpoint> -k <attempts> -n <concurrency> -o <jobs> --job-name <name> -y
   ```

   Then `sai-loop summarize <test job> --run <run> --split test --arm baseline --agent <run>/round-N/agent --out <summary>`:
   it refuses a job that did not run that folder.
   After round 0 the agent's test summary can be the one its candidate made in the round before (same tasks, same attempts);
   run it again if you doubt it, since the candidate was kept because it scored well. A void trial (a gateway down, a
   container that would not start) is the infrastructure's, not the agent's: re-run it. `summarize` says how many are void or
   missing, and `compare` gives no verdict until none is.
2. **Dev trajectories to Compass.** `sai-loop traces <dev job> --out <bundle> --run <run> --endpoint-cleared` makes the dev
   job's scored trajectories input for Compass. Replace the placeholders in `compass.yaml` with the cleared endpoint, then run
   Compass as the commands say. Read `insights.yml`: each insight is a problem that recurs on the dev tasks, with the trace ids
   that show it.
3. **Is each insight caught by a check?** For each insight worth acting on, ask whether a verifier check (or the ETHOS) would
   notice the failure on the test tasks. If none would, a fix cannot show on test, and the loop would keep or drop it blind.
   NeMo Eval Author's audit finds such gaps in behaviour coverage. Do not fix the eval now: write each gap down and give it to
   `sai-eval-set` as new cases for the experts, to be used from the next run, never in this one. Name the insights the eval
   cannot see when you hand off.
4. **The experimenter proposes.** Make its folder: `sai-loop brief <run> --round N --out <brief> --insights <insights file>
   --review <review file>` (the files are copies, kept outside the run: the Compass insights on the dev trajectories, and the
   sai-trace-review report). Start a fresh session in it, with `<brief>` as the working folder, so that its settings apply
   (`cd <brief> && claude -p "<the prompt below>"`, or your assistant's equivalent: a session whose working folder is the brief,
   under those deny rules, and inside a sandbox where you have one), and give it this and nothing else:

   ```text
   Read BRIEF.md in this folder, and only what is in this folder.
   First propose, and edit nothing: at most <N> changes, each on one lever, each with its hypothesis (what it should do, and why), its change in one line, and the evidence that says so (compass:<insight id>, review:<finding id>, trace:<label> or eval:<case id>).
   Nothing specific to a case: no task id, expected value or sentence of a task's instruction goes into the agent. A rule that must always hold goes in middleware (code), not in a prompt.
   Answer in a few lines.
   ```

5. **Register each proposal** before anything is built, at most `candidates` of them (2 by default):
   `sai-loop card <run> --round N --candidate NAME --lever LEVER --hypothesis TEXT --change TEXT --evidence compass:<insight id>`.
   It refuses a lever that is off or needs approval and a text that holds a task, and it seeds the candidate's `agent/` as a copy
   of the round's agent. Then make the candidate's folder: `sai-loop brief <run> --round N --candidate NAME --out <brief-NAME>`,
   and start a fresh session in it with "Read BRIEF.md and CARD.md, and make that change in agent/, on the lever's surfaces only. Say in
   one line what you changed." When it has, put its `agent/` in place of the candidate's in the run: `rsync -a --delete
   <brief-NAME>/agent/ <run>/round-N/candidates/NAME/agent/`.
6. **Hold it to its lever.** `sai-loop scan-diff <run> --round N --candidate NAME`: exit 0 is clean. Exit 1 lists findings (a
   kind, a file and a line, never the text): the experimenter fixes the candidate, and you scan again. A candidate that
   changes more than its lever, or copies a task, is not measured.
7. **A person reads `middleware.py`** in any candidate that has one, before a run with a key.
8. **Measure the candidate on test**: a Harbor job on the test tasks with the candidate's `agent/` as the project (`-k` the
   test attempts), then `sai-loop summarize <job> --run <run> --split test --arm NAME --agent <candidate agent> --out <summary>`,
   then `sai-loop compare <run> --round N --candidate NAME --baseline <the agent under study's test summary> --against <the candidate's>`.
   KEEP or DROP: exit 0. INCOMPLETE or NO DECISION: exit 1, no verdict: re-run what it names (void or missing trials), or
   measure both the same way, then compare again. Tasks no check judges are left out and listed: read their replies before
   you say anything of them.
9. **The person accepts.** Read `round-N/compare-NAME.md` with them first: the tasks that passed fewer times and the trials of
   each (the replies are in those Harbor trial folders), then the chance of a gain this large (a KEEP has it below gain_alpha; one near
   it is weak). After a KEEP, `sai-loop accept <run> --round N --candidate NAME --by <their role>` when they say so (it says how many times the
   candidate was compared: more than once is a reason to look again); after none, `sai-loop accept <run> --round N --none --by <their role>`. A round that ended with a keep starts the next from the
   kept agent, and one that ended with none starts again from the same agent, with new evidence. `--by-judgement` is theirs alone.
10. **Log what the engine does not.** `sai-loop log <run> --round N --note TEXT`: an idea that was tried and why it failed, a
    reading of the dev results. The engine writes each card, scan and compare itself, and the next experimenter reads `LOG.md`:
    one line, and no task text.

## 7. Stop, the holdout, the final report

`sai-loop status <run>` says STOP when the round budget is used, or when the no-keep rule is met (2 rounds in a row ended
without a keep, by default). Then, once:
1. The person opens the holdout: `sai-loop holdout <run> --by <their role>` records its single read (`--early REASON` before STOP, `--again
   REASON` for a second read, each with the reason).
2. Measure the final agent (`round-<final>/agent`, which `status` names) and the baseline (`round-0/agent`) on the holdout,
   each with `attempts.holdout` attempts (3 by default): the Harbor job of step 6 on the holdout tasks, then
   `sai-loop summarize <job> --run <run> --split holdout --arm <label> --agent <agent folder> --out <summary>` for each.
3. `sai-loop final <run> --baseline <summary> --final <summary>` writes `final.json` and `final.md`: the final agent against
   the baseline on the holdout, with the statistics `compare` gives and no verdict, since the keep rule chooses between
   candidates and the holdout never chooses. It is written once: never read the holdout again to get a better number.

## 8. Hand off

Give the person:
- what changed: for each kept candidate its card (lever, hypothesis, change, evidence), and the final agent's folder,
  `round-<final>/agent/`, to set beside the baseline;
- the measured effect: each kept candidate's compare line on test, and the holdout report, `final.md`, as it says it, with its
  intervals and no more than it claims. A KEEP is a hypothesis that survived one measurement, not a proof;
- what transfers: which changes are about the agent's own task (a clearer tool description, a corrected route), and which
  depend on the model and endpoint they were measured on and must be measured again on any other;
- what the eval can't see: the unjudged tasks, the gaps found in step 6 (sent to `sai-eval-set` for the next run), and the
  checks the verifiers lack;
- the data and model handoffs: work on data or on models is for whoever owns them, named as a team or a role, never as an
  action of this loop;
- production enforcement in code: a rule that must hold in production belongs in code (a guardrail, a deterministic check,
  reviewed middleware) with its own test, not only in a prompt. What the loop kept is an agent folder, not a release: the team's
  own release process deploys it;
- the paths of `final.md`, `LOG.md` and each `compare-*.md`. They name test tasks: share them as the tasks are shared.

## Resuming

Run `sai-loop status <run>`: it lists what is owed (a scan, a measurement, a compare, an accept, the holdout) and says STOP when
the loop is over. Run `sai-loop verify-frozen <run>` first: nothing measured after a change to a task, a verifier, the suite
or the ETHOS can be trusted, so where it names a change, tell the person: restore it, or start a new run. A card is never
rewritten: a candidate that failed is dropped, not edited. The jobs, the summaries and the bundle are where you put them; the
engine reads a job folder only through `summarize` and `traces`.
