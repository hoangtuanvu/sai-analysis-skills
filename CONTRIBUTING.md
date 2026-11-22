# Contributing

Anyone on the team can change a skill or add one. Three rules hold for every change:

1. **Synthetic data only.** No real trace, prompt, user message, name, address or ID goes into this repository: not in
   tests, examples, docs or commit messages, not even redacted. Build test traces in code, as
   `skills/sai-trace-review/engine/tests/traces.py` does, and keep made-up dates, laws and documents made up (the
   eval-set example's laws are dated 2099).
2. **Public sources only.** A rule in the rulebook or a stack in the catalog cites public pages, and says no more than
   they do.
3. **Tests first.** Write the test that fails, watch it fail for the right reason, then make it pass. That holds for a
   skill's text too (below).

## Run the tests

Each skill's engine has its own suite. Run both: sai-eval-set's copied code is held to sai-trace-review's (below).

```bash
cd skills/sai-trace-review/engine && uv run pytest -q
cd skills/sai-eval-set/engine && uv run pytest -q
```

Each suite includes tests that read the skill's `SKILL.md` and `references/*.md` and hold them to what its engine does:
sai-trace-review's run the references' examples through `check` and look up every `stacks --problem` word the skill
suggests; sai-eval-set's hold the commands to the parser, the checklist to every rule and refusal, sheets.md to the
sheets' columns, the quoted limits to the engine's, and run the references' examples through `build` and `check`. A
skill that says one thing while its engine does another fails the suite.

sai-eval-set's slow tests (the size budgets, and mining and importing at scale) run only when asked:
`SAI_SLOW=1 uv run pytest tests/test_budgets.py tests/test_mine.py tests/test_import.py -q`. Its example's goldens, under
`tests/fixtures/example/`, are rewritten with `UPDATE_GOLDEN=1`: read each one before you commit it.

## Copied code

A skill is installed by copying its folder alone, so a skill never imports another's code: it copies it. Each copied
file has a row in its engine's `COPIED.md` (in `skills/sai-eval-set/engine`, the files copied from sai-trace-review's
engine): where it came from, at which commit, the sha256 its source had then, its own sha256 now, and what changed.
`tests/test_copied.py` holds each copy to its row and each source to the sha it was copied at, so changing either side
fails the suite until you sync the copy, or record the change and its reason in the row.

## Change the engine

- sai-trace-review's code is in `skills/sai-trace-review/engine/sai_trace/`, sai-eval-set's in
  `skills/sai-eval-set/engine/sai_evalset/`; each module's docstring says what it does.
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

### Add a domain pack

A domain pack is what an eval set's domain adds to sai-eval-set's core: `generic` suits any agent, `vn-legal` agents
that answer from Vietnamese law. A new one, say for agents that answer from a tax code:
- **Its code** in `sai_evalset/packs/<id>/` (the id with underscores for a module name), exposing `PACK`, an object with
  `id`, `version` (raise it when what the pack checks changes: a release records it), `timezone`, `needs_as_of` and the
  methods of the `Pack` protocol in `sai_evalset/packs/__init__.py`:
  - `masker`: the masker for the domain's texts, with its own detectors of personal data and what must never be masked;
  - `fold` (texts folded for comparison and deduplication), `unaccented` and `unaccent` (the text as typed without the
    language's marks, for the `unaccented` slice);
  - `parse_ref` and `refs_in_text`: what an evidence reference looks like, and the references a text cites;
  - `cluster_key`: which references belong together, so that cases resting on them land in one split;
  - `case_problems`: what the domain's cases must also hold, as problems of the pack's own rules (add them to
    `sai_evalset/rules.py`, and their rows to references/checklist.md);
  - `plan_skeleton`: the plan.yaml that `init` writes.
- **Its tests** in `tests/`, on synthetic data only: what its masker finds and keeps, its reference grammar, its fold,
  its cluster key and its case problems.
- **Its reference** in `references/packs/<id>.md`: the domain's own rules for the agent, with every public source cited
  by URL and the day it was read. Link it from SKILL.md.
- **Its entry** in `PACKS` and in `get_pack`, in `sai_evalset/packs/__init__.py`.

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
