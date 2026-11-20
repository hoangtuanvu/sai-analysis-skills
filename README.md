# sai-analysis-skills

Coding-agent skills for analysing an AI application from what it actually did. Install a skill into Claude Code (or
another coding agent that loads `SKILL.md` skills), ask in plain words, and your own agent does the analysis with the
skill's engine. Each skill ends in a **gate**: a check the agent must pass before it may say the work is done.

## The skills

| skill | use when | what you get | its gate |
|---|---|---|---|
| [`sai-trace-review`](skills/sai-trace-review/SKILL.md) | you have Langfuse trace exports of your agent and want to know what its harness does, where the time and tokens go, and what to fix first | a report: the harness reconstructed, findings with evidence, the harness held to a cited best-practice rulebook, recommendations (each naming the NVIDIA stack that carries the fix, or saying why none does), and suggested rewrites of prompts and tool definitions beside the text they replace | `check` reports 0 errors: every number comes from the digest, every finding has evidence, no personal data, and no address but NVIDIA's documentation and the rulebook's sources |

## Install

You need [uv](https://docs.astral.sh/uv/), which fetches Python 3.11 or later and the engine's packages on first use.
For PDFs, Google Chrome or Chromium.

```bash
git clone <this repo>
mkdir -p <your-project>/.claude/skills
cp -r sai-analysis-skills/skills/sai-trace-review <your-project>/.claude/skills/
```

Then, in that project, ask your agent: "Review the traces in ~/exports/: where does the time go, and what should we fix
first?" It finds the skill by its description and follows it.

## Try it on the examples

`examples/traces/` holds synthetic exports of two made-up agents (`examples/make_examples.py` says what they show).
From the repo root:

```bash
uv run --frozen --project skills/sai-trace-review/engine sai-trace digest examples/traces/*.json --out trace-reviews/example
```

`trace-reviews/example/digest.md` is what the agent reads first. The skill takes it from there: `show`, `practices`,
`stacks`, an `analysis.yaml`, `check` and `report`.

## Your traces

Each file holds one Langfuse trace with its observations (as objects, not ids), a list of such traces, or
`{"data": [...]}` holding them. A review covers up to 10 traces; with more, `digest` lists each trace's start,
duration, model calls and errors, and the agent picks typical turns, the slow ones and the failed ones.

## Privacy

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

## Layout

```
skills/
  sai-trace-review/
    SKILL.md        what the agent does, step by step, and its rules
    references/     the analysis format (analysis.md) and what to look for in traces (checklist.md)
    engine/         sai-trace, a Python package (digest, show, check, report, practices, stacks), with its tests
examples/
  traces/           synthetic trace exports to try the skill on
  make_examples.py  how they were made
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md): changing the engine, adding a rule to the rulebook or a stack to the catalog,
and adding a skill.

## Known limits

- A long stretch inside a framework span that no child span covers (a graph run held open after the answer, say)
  counts as framework time and raises no flag: look for it in digest.md's span tree.
- Masking finds shapes (email addresses, phone numbers, long numbers, credentials), not meaning: names, identifiers
  such as UUIDs in file paths, and very short credentials (an unpadded `Basic` token under 12 characters) pass through
  `show`. The skill keeps them out of what the agent writes.
- Whether a trace shows the need for an NVIDIA stack is the agent's judgment: `check` holds the catalog's ids, shape
  and words, not the fit.

## Status

- `sai-trace-review` comes from the trace reviews NVIDIA has run on partners' agents, ported to run on plain files.
- The engine's tests pass: `cd skills/sai-trace-review/engine && uv run pytest -q`.
- Verified with fresh agents on synthetic traces: each followed the skill to a report that passes `check` with no
  errors, without opening a raw trace file.

## License

Apache License 2.0: see [LICENSE](LICENSE). [NOTICE](NOTICE) holds the copyright, and the attribution of the
documentation the best-practice rulebook quotes.
