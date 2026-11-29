# sai-analysis-skills

Coding-agent skills for analysing an AI application from what it actually did. Install a skill into Claude Code (or
another coding agent that loads `SKILL.md` skills), ask in plain words, and your own agent does the analysis with the
skill's engine. Each skill ends in a **gate**: a check the agent must pass before it may say the work is done.

## The skills

| skill | use when | what you get | its gate |
|---|---|---|---|
| [`sai-trace-review`](skills/sai-trace-review/SKILL.md) | you have Langfuse trace exports of your agent and want to know what its harness does, where the time and tokens go, and what to fix first | a report: the harness reconstructed, findings with evidence, the harness held to a cited best-practice rulebook, recommendations (each naming the NVIDIA stack that carries the fix, or saying why none does), and suggested rewrites of prompts and tool definitions beside the text they replace | `check` reports 0 errors: every number comes from the digest, every finding has evidence, no personal data, and no address but NVIDIA's documentation and the rulebook's sources |
| [`sai-eval-set`](skills/sai-eval-set/SKILL.md) | you need an evaluation set for your agent, from its trace exports, a question set or both, with your experts' labels behind every case that gates a release | a set of cases built from your sources and masked, split into dev, test and holdout by whole clusters, labelled by your experts through sheets, a dataset card, and releases your runners read (chat, BEIR, Langfuse dataset items, the RAG Blueprint's train.json) | `check` reports 0 errors: every gating case signed by an expert on its current content, agreement measured, no leak across splits, no personal data, coverage against the plan |
| [`sai-harness-loop`](skills/sai-harness-loop/SKILL.md) | you want to improve an agent's harness with measured evidence, keeping a change only if it beats the agent under study on frozen tasks its author never saw | a loop of pre-registered changes (prompt, tool descriptions, routing, skills, middleware, context, model), each kept or dropped by the engine on tasks the experimenter never sees, with a final read on a holdout split | the engine's `compare` decision on frozen tasks: a candidate changes one lever and passes `scan-diff` with no findings; on the test split its total passes rise with an improvement test below `gain_alpha` (0.10), no task or check drops significantly (one-sided Fisher exact, α 0.05), and enough judged tasks decide; a person accepts the KEEP |

## Install

You need [uv](https://docs.astral.sh/uv/), which fetches Python 3.11 or later and the engine's packages on first use.
For PDFs, Google Chrome or Chromium.

```bash
git clone <this repo>
mkdir -p <your-project>/.claude/skills
cp -r sai-analysis-skills/skills/sai-trace-review <your-project>/.claude/skills/
cp -r sai-analysis-skills/skills/sai-eval-set <your-project>/.claude/skills/
cp -r sai-analysis-skills/skills/sai-harness-loop <your-project>/.claude/skills/
```

Each skill is its folder alone: copy the ones you need. Then, in that project, ask your agent in plain words: "Review
the traces in ~/exports/: where does the time go, and what should we fix first?", "Build an evaluation set for our
agent from the exports in ~/exports/ and our lawyers' questions in ~/questions.xlsx", or "Improve our agent's harness
with measured evidence on this evaluation set, trying changes like...". It finds the skill by its description and
follows it.

## Try it on the examples

`examples/traces/` holds synthetic exports of two made-up agents (`examples/make_examples.py` says what they show).
From the repo root:

```bash
uv run --frozen --project skills/sai-trace-review/engine sai-trace digest examples/traces/*.json --out trace-reviews/example
```

`trace-reviews/example/digest.md` is what the agent reads first. The skill takes it from there: `show`, `practices`,
`stacks`, an `analysis.yaml`, `check` and `report`.

`examples/legal-agent/` holds a made-up legal agent's trace exports, a question set its lawyers answered, the team's
inputs and the case drafts an agent would write.
[`examples/legal-agent/walkthrough.md`](examples/legal-agent/walkthrough.md) runs the eval-set engine on them from
`init` to `export`, with a script that plays the experts filling in their sheets: `check` reports 0 errors, and the card
says the gate passed.

`examples/deepagents-legal/` is a worked example for sai-harness-loop: a LangChain Deep Agents agent (agent folder with
agent.yaml, tools.yaml, skills and middleware), a task environment with a legal world MCP server and planted problems,
an ETHOS.md, and Harbor tasks to run the loop on. Offline commands show what the loop does, and a live runner
(`python -m live`, with the model key as one line in a git-ignored `.env`) runs its measuring on a real model. Live runs need
a model endpoint and key: see the README inside for the commands to run Harbor and the keep rule on your own infrastructure.

## Your traces

Each file holds one Langfuse trace with its observations (as objects, not ids), a list of such traces, or
`{"data": [...]}` holding them. A review covers up to 10 traces; with more, `digest` lists each trace's start,
duration, model calls and errors, and the agent picks typical turns, the slow ones and the failed ones.

## Privacy

### Trace reviews

- Traces hold your users' words. The engine reads them on your machine and sends nothing anywhere.
- The agent reads traces only through the engine: `digest.md` and `show` mask email addresses, phone numbers, long
  numbers and credentials (a private key's whole block included). Names can't be detected: the agent keeps them out of
  what it writes, and lists the ones in the agent's own labels (a folder, a script, a skill) for the report to hide.
- Beyond names (spans, tools, servers, models, the agent's labels), the report shows trace text in one place: a
  suggested revision's "now" column, masked, and for a tool only its name, description and parameters.
- A trace file that changes after it was digested is refused, so a review never mixes two exports.
- `check` and `report` refuse personal data they can detect, and any address that isn't NVIDIA's documentation or one
  of the rulebook's sources.
- The coding agent sees masked trace content: use one that your organisation's policy allows for this data. The skill
  asks once before it starts.
- Reviews quote the traces, so they stay out of git: `trace-reviews/` is ignored here; ignore it in your project too.

### Compass bundles

- `sai-trace compass-input` turns trace exports into masked input for NeMo Compass. The control is the endpoint: Compass
  sends trace content and ETHOS to its configured model and redacts nothing, so bundles are built only with
  `--endpoint-cleared`, your word that the model endpoint your organisation has cleared for this data unmasked.
  Masking is defense in depth; the refusal and SKILL.md step 11 name what it does not cover.
- Masking keeps ids, times, numbers, roles and tool-call structure; masks text and tool-call names; replaces media by
  hash; uses keyed pseudonyms for recurrent identifiers (session, user ids); and finds credentials beside labels, in
  CLI flags, XML, SQL, header pairs and argv lists, vendor prefixes, entropy, Vietnamese phones, citizen ids, tax codes,
  accounts, plates, emails in encoded forms.
- Residual risk: names not listed, passwords in prose, digits split by letters or markup, unlabelled postal addresses
  and dates of birth, encodings other than base64, addresses built into others.

### Eval sets

- Trace exports and question sets hold your users' questions and your experts' answers. The engine reads them on your
  machine and sends nothing anywhere: `export` writes files, and uploading them is your step.
- The agent reads sources only through the engine, masked: mine.md, import.md, `list` and `show`. Masking finds the
  shapes of personal data; the `vn-legal` pack adds Vietnamese ID, tax and account numbers, phone numbers, plates, house
  addresses and, as a heuristic, names, and keeps amounts of money and place names.
- **The verbatim rule.** A user's words go into a case word for word only when the engine marked them clean, and words
  longer than 400 characters never are: long personal stories carry what the masker can't find. Otherwise the agent
  writes the question itself.
- **privacy.yaml** lists the names the agent saw: the engine masks them from then on, and `check` fails a set that still
  holds one.
- **Sheets refuse personal data.** The experts' sheets carry masked text, and `merge` refuses a returned sheet with
  personal data in free text, a formula or a changed row, naming the cell, never its content.
- `check` refuses personal data it can detect anywhere in the set's text.
- The set holds masked text from your logs, so it stays out of git: `init` refuses a folder git would track, and
  `eval-sets/` is ignored here; ignore it in your project too.

### Harness loop

- The loop runs nothing: not your agent, not Harbor, not Compass. Harbor runs the agent on each task; NeMo Relay captures
  traces; Compass reads trajectories. The loop's engine writes only judgments, ledgers and reports.
- **Controls:** a verifier can be passed by a reply that is no answer, so before the first compare the run records five control
  arms on the test split (`sai-loop controls`): Harbor's oracle and nop, and three agents that use no model which
  `export --format harbor` writes in `controls/` (a polite refusal, the question repeated, every reference of the corpus). Harbor imports
  those three into its own process, so `sai-loop controls-env` first checks their code against the hashes of the run's frozen suite and
  copies it to a folder of its own, which is the one that goes on `PYTHONPATH`.
  `compare` gives no verdict while they are owed or one passes more than a tenth of the judged tasks, or as large a share
  as the agent under study: such a task is weak, and is fixed with the experts in a new run.
- **Data rules:** `sai-loop traces --endpoint-cleared` and `sai-trace compass-input --endpoint-cleared` build bundles only
  with your word that the endpoint is cleared. Never pass `--endpoint-cleared` for anyone else. Compass, your agent and
  its model endpoint see trace content, unmasked: use an endpoint your organisation has cleared for this data, such as a
  model you host yourselves. Harbor's telemetry is off (`HARBOR_TELEMETRY=0`). Keep run folders, bundles, job folders and
  eval sets out of git, never paste traces or trajectories into notes, LOG.md or prompts, and read them only through the
  engines.

## Around sai-eval-set

This skill prepares the data and gates it; other tools write evaluations, run them, generate data or use it:
- [NeMo Eval Author](https://github.com/NVIDIA-NeMo/eval-author), a research preview, has a coding assistant build
  evaluations for a custom agent and find gaps in a suite's coverage: a set's cases are what such an evaluation is held
  to.
- [sai-harness-loop](skills/sai-harness-loop/SKILL.md) runs the NemoClaw for Agent Optimization loop on an agent's
  harness: `export --format harbor` writes the Harbor tasks sai-harness-loop measures on; sai-eval-set's typed checks
  are scored for the first time, so a harness change can be measured.
- [NeMo Helix](https://docs.nvidia.com/nemo-helix/documentation/evaluate-models/dataset-driven-vs-task-driven-evaluation)
  runs evaluations; its retrieval evaluation reads a BEIR fileset, as `export --format beir` writes one.
- [rag-eval](https://github.com/NVIDIA-AI-Blueprints/rag/tree/main/scripts/eval), the RAG Blueprint's evaluation, scores
  answers with RAGAS from the train.json `export --format rag-eval` writes. The Blueprint's repository is archived.
- [Data Designer](https://docs.nvidia.com/nemo/datadesigner) generates synthetic data. It can serve as an optional
  generator of a set's question variants, never a dependency, and what it generates is a draft an expert signs like any
  other.

## Layout

```
skills/
  sai-trace-review/
    SKILL.md        what the agent does, step by step, and its rules
    references/     the analysis format (analysis.md) and what to look for in traces (checklist.md)
    engine/         sai-trace, a Python package (digest, show, check, report, practices, stacks), with its tests
  sai-eval-set/
    SKILL.md        what the agent does, step by step, and its rules
    references/     the plan, cases, sheets, labelling guide, checklist, exports and the vn-legal pack
    engine/         sai-evalset, a Python package (init to export), with its tests
  sai-harness-loop/
    SKILL.md        what the agent does, step by step, and its rules
    references/     contracts (file and data formats), keep rule, on-prem running, settings
    engine/         sai-loop, a Python package (init, verify, card, scan, compare, accept, etc.), with its tests
examples/
  traces/           synthetic trace exports to try sai-trace-review on
  make_examples.py  how they were made
  legal-agent/      a made-up legal agent's exports, questions, inputs and drafts, and a walkthrough for sai-eval-set
  deepagents-legal/ a LangChain Deep Agents legal assistant with environment and Harbor tasks for sai-harness-loop
scripts/
  check_provider_literals.py  finds a credential-shaped literal that a secret scanner would match; each suite's tests run it
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md): changing the engine, adding a rule to the rulebook or a stack to the catalog,
and adding a skill.

## Known limits

### sai-trace-review

- A long stretch inside a framework span that no child span covers (a graph run held open after the answer, say)
  counts as framework time and raises no flag: look for it in digest.md's span tree.
- Masking finds shapes (email addresses, phone numbers, long numbers, credentials), not meaning: names, identifiers
  such as UUIDs in file paths, and very short credentials (an unpadded `Basic` token under 12 characters) pass through
  `show`. The skill keeps them out of what the agent writes.
- Whether a trace shows the need for an NVIDIA stack is the agent's judgment: `check` holds the catalog's ids, shape
  and words, not the fit.
- `compass-input` bundles mask by default; residual risk is documented. The control is the endpoint's clearance.

### sai-eval-set

- Masking finds shapes, not circumstances: a story that identifies someone without a name, a number or an address
  passes the masker. The verbatim rule and the agent's own writing keep it out.
- The engine writes and reads the sheets with openpyxl: before the first real round, open one in the spreadsheet app
  your experts use, save it, and `merge` it back once.
- Typed checks (`must_contain`, `tool_called` and the rest) are defined, built and exported. For qa cases, the Harbor
  verifier scores them; for other case kinds, your runner scores them as references/exports.md defines them. Task
  behavior (not gated by any check) is not judged (`behavior_unchecked`).
- One domain pack beyond `generic` so far, `vn-legal`: CONTRIBUTING.md says how to add one.

### sai-harness-loop

- The engine runs no model, Harbor, or Compass: you do, and report back what they scored and learned.
- The keep rule holds only on the test split, applied to summaries `sai-loop summarize` registered. Changes to what
  freezes (tasks, verifiers, ETHOS, suite rules) end the run: fix the eval and start a new `init`.
- One lever per candidate; no task id or expected value goes into the agent. The experimenter never sees a judged task.
- Traces and trajectories hold your users' words: Compass and your model endpoint see them unmasked. Use endpoints your
  organisation has cleared for this data.

## Status

**Verified facts (2026-11-28):**
- NeMo Relay 0.11.2 (2026-11-20 stable) and 1.0.0-rc.1 (2026-11-25 pre-release): maintained Deep Agents integration
  (observability) and pii_redaction plugin (safety).
- NeMo Compass v0.2.2 (research preview): reads Langfuse v3/v4 exports and other loaders; no automatic redaction.
- NeMo Eval Author (research preview), Harbor v0.27.0, Fabric v0.7.0 with Deep Agents adapter.
- Real Harbor 0.27.0 on the example's 18 test tasks: oracle 18/18, nop 0/18, and the three degenerate controls (no model, one attempt):
  Abstain 0, Echo 2 (a case whose question names the article it requires), CiteAll 2 (two cases that need one provision each, which its window
  of ten of the 29 references holds). The example's live runner seals a controls floor of 15 % for those two weak cases (the engine's default
  is 10 %), a rule fixed before any measurement and not a waiver. The controls declare `capabilities.mcp_servers`, which Harbor requires of a
  custom agent on a task that configures an MCP server, as this example's do. Compass 0.2.2 reads the masked bundles.

**Tests:**
- `sai-trace-review` engine suite passes; the engine works on synthetic traces. Verified with fresh agents on examples
  to reports that pass `check` with no errors, without opening raw trace files.
- `sai-eval-set` engine suite passes; the legal-agent example runs end to end to a passed gate. Verified with fresh
  agents on three scenarios: multi-turn sets to passed gates, label-themselves requests (refused, sheets issued), and
  users' questions "exactly as typed" (clean ones kept, rest rewritten and named).
- `sai-harness-loop` engine suite (16 commands; 1423 passed, 97% coverage) and the deepagents-legal example's suite
  (1080 passed, a Docker build and real Harbor runs: the five controls and a baseline) pass. The keep rule's power is measured by a seeded simulation in
  skills/sai-harness-loop/references/keep-rule.md (30 judged test tasks at four attempts: a real +15 point gain kept 88% of
  the time, a null change 5%; 10 tasks at four: 44%), which `init` and `status` run for the run's own judged tasks and
  attempts. No live model run yet: the loop's commands are written out, and a live run needs a model endpoint and key.

## License

Apache License 2.0: see [LICENSE](LICENSE). [NOTICE](NOTICE) holds the copyright, and the attribution of the
documentation the best-practice rulebook quotes.
