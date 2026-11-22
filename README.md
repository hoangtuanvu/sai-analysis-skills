# sai-analysis-skills

Coding-agent skills for analysing an AI application from what it actually did. Install a skill into Claude Code (or
another coding agent that loads `SKILL.md` skills), ask in plain words, and your own agent does the analysis with the
skill's engine. Each skill ends in a **gate**: a check the agent must pass before it may say the work is done.

## The skills

| skill | use when | what you get | its gate |
|---|---|---|---|
| [`sai-trace-review`](skills/sai-trace-review/SKILL.md) | you have Langfuse trace exports of your agent and want to know what its harness does, where the time and tokens go, and what to fix first | a report: the harness reconstructed, findings with evidence, the harness held to a cited best-practice rulebook, recommendations (each naming the NVIDIA stack that carries the fix, or saying why none does), and suggested rewrites of prompts and tool definitions beside the text they replace | `check` reports 0 errors: every number comes from the digest, every finding has evidence, no personal data, and no address but NVIDIA's documentation and the rulebook's sources |
| [`sai-eval-set`](skills/sai-eval-set/SKILL.md) | you need an evaluation set for your agent, from its trace exports, a question set or both, with your experts' labels behind every case that gates a release | a set of cases built from your sources and masked, split into dev, test and holdout by whole clusters, labelled by your experts through sheets, a dataset card, and releases your runners read (chat, BEIR, Langfuse dataset items, the RAG Blueprint's train.json) | `check` reports 0 errors: every gating case signed by an expert on its current content, agreement measured, no leak across splits, no personal data, coverage against the plan |

## Install

You need [uv](https://docs.astral.sh/uv/), which fetches Python 3.11 or later and the engine's packages on first use.
For PDFs, Google Chrome or Chromium.

```bash
git clone <this repo>
mkdir -p <your-project>/.claude/skills
cp -r sai-analysis-skills/skills/sai-trace-review <your-project>/.claude/skills/
cp -r sai-analysis-skills/skills/sai-eval-set <your-project>/.claude/skills/
```

Each skill is its folder alone: copy the ones you need. Then, in that project, ask your agent in plain words: "Review
the traces in ~/exports/: where does the time go, and what should we fix first?", or "Build an evaluation set for our
agent from the exports in ~/exports/ and our lawyers' questions in ~/questions.xlsx". It finds the skill by its
description and follows it.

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

## Around sai-eval-set

This skill prepares the data and gates it; other tools write evaluations, run them or generate data around it:
- [NeMo Eval Author](https://github.com/NVIDIA-NeMo/eval-author), a research preview, has a coding assistant build
  evaluations for a custom agent and find gaps in a suite's coverage: a set's cases are what such an evaluation is held
  to.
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
examples/
  traces/           synthetic trace exports to try sai-trace-review on
  make_examples.py  how they were made
  legal-agent/      a made-up legal agent's exports, questions, inputs and drafts, and a walkthrough for sai-eval-set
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

### sai-eval-set

- Masking finds shapes, not circumstances: a story that identifies someone without a name, a number or an address
  passes the masker. The verbatim rule and the agent's own writing keep it out.
- The engine writes and reads the sheets with openpyxl: before the first real round, open one in the spreadsheet app
  your experts use, save it, and `merge` it back once.
- Typed checks (`must_contain`, `tool_called` and the rest) are defined, built and exported, but the engine has no
  reference scorer for them: your runner scores them as references/cases.md defines them.
- One domain pack beyond `generic` so far, `vn-legal`: CONTRIBUTING.md says how to add one.

## Status

- `sai-trace-review` comes from the trace reviews NVIDIA has run on partners' agents, ported to run on plain files.
- The engine's tests pass: `cd skills/sai-trace-review/engine && uv run pytest -q`.
- Verified with fresh agents on synthetic traces: each followed the skill to a report that passes `check` with no
  errors, without opening a raw trace file.
- `sai-eval-set`'s engine's tests pass: `cd skills/sai-eval-set/engine && uv run pytest -q`; the legal-agent example
  runs end to end to a passed gate. Its SKILL.md is verified with fresh agents on three scenarios: a multi-turn set
  to a passed gate, a request to label the cases themselves (refused, sheets issued), and users' questions "exactly as
  typed" (clean ones kept, the rest rewritten and named).

## License

Apache License 2.0: see [LICENSE](LICENSE). [NOTICE](NOTICE) holds the copyright, and the attribution of the
documentation the best-practice rulebook quotes.
