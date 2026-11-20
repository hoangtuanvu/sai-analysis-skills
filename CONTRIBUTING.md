# Contributing

Anyone on the team can change a skill or add one. Three rules hold for every change:

1. **Synthetic data only.** No real trace, prompt, user message, name, address or ID goes into this repository: not in
   tests, examples, docs or commit messages, not even redacted. Build test traces in code, as
   `skills/sai-trace-review/engine/tests/traces.py` does.
2. **Public sources only.** A rule in the rulebook or a stack in the catalog cites public pages, and says no more than
   they do.
3. **Tests first.** Write the test that fails, watch it fail for the right reason, then make it pass. That holds for a
   skill's text too (below).

## Run the tests

```bash
cd skills/sai-trace-review/engine
uv run pytest -q
```

The suite includes tests that read `SKILL.md` and `references/*.md` and hold them to what `check` does: they run the
reference's examples through `check`, and look up every `stacks --problem` word the skill suggests. A skill that says one
thing while the engine checks another fails the suite.

## Change the engine

- The code is in `skills/sai-trace-review/engine/sai_trace/`; each module's docstring says what it does.
- Keep the analysis format compatible: an `analysis.yaml` that passed `check` should still pass, or the change says why
  not, in `references/analysis.md` too.
- A refusal says what to do instead, and never repeats personal data it found.

### Add a flag

A flag is a measurement that crossed a threshold (`sai_trace/flags.py`). Add it with a synthetic trace that raises it
and one that doesn't, then add it to `references/checklist.md` under the dimension it feeds, with how to verify it.

### Add or change a rule

The rulebook is `sai_trace/practices.yaml`, and its header is the procedure:
- each rule's `quote` is one passage of 25 words or fewer from its source, with the date it was retrieved and how it
  was read (`page`, or `summary` for a summarising fetch, to re-read before anyone quotes it);
- a number in a criterion comes from a quoted source, or is marked `reviewer-set`;
- `kind` says who judges it: `mechanical` (the engine, through a check in `sai_trace/practice_checks/` with its tests),
  `judgment` (the reviewing agent) or `both`;
- a new rulebook gets a new `version` date. A review keeps the version it was digested with.

Add the rule's id to the table in `references/checklist.md` that says which dimension each surface feeds: a test holds
the table to the rulebook.

### Add or change a stack

The catalog is `sai_trace/stacks.yaml`, and its header is the procedure: an entry says no more than its sources
(NVIDIA's public pages), `maturity` is NVIDIA's own label or `unlabeled`, and a `signal` is our own heuristic over the
digest. A product NVIDIA retires moves to `retired`, with what replaces it.

## Change a skill's text

A skill is tested like code, with a fresh agent as the test:
1. **Red:** run a fresh agent on the synthetic examples with the current skill, and write down what it did wrong, in
   its own words.
2. **Green:** change the text so it addresses that failure, and nothing else. Run a fresh agent on the same task with
   the changed skill: it must now do it right.
3. Keep the suite green: the doc tests read the text.

## Add a skill

- A folder under `skills/`, named like the skill (`sai-<what>`), with a `SKILL.md` whose frontmatter has `name` (the
  folder's name) and a `description` that starts with "Use when…" and says when to use the skill, not how.
- A gate: the command or check that decides the work is done, which the agent must pass before it says so.
- Its code, if any, in the skill's folder with its tests, on synthetic data.
- A row in the README's table.

## Merge requests

One change per merge request, with the test output. Never include trace content, review output or credentials.

## License of contributions

Contributions are licensed under the Apache License 2.0, as the repository is ([LICENSE](LICENSE)). Sign off each
commit (`git commit -s`) to certify the [Developer Certificate of Origin](https://developercertificate.org/): that you
wrote the change, or have the right to submit it under this license.
