# The coverage plan (plan.yaml)

The plan says what the set is for, what it must cover and who labels it. `init` writes a skeleton with a `TODO` in every
place you must fill; check reports each one left (PLN-missing). The card quotes the plan's purpose, sources, uses, owners
and refresh.

## Fields

- `plan: 1`, `purpose` (the decisions the set must support), and for vn-legal `as_of` (the date the law is judged at)
  and `as_of_mode`: `now` (each case is judged again as the law changes, and goes stale when its evidence ends) or
  `fixed` (judged at `as_of` for good).
- `agent`: `tools` (as the traces name them), `skills`, `web_tools` (default `web_search`), `drafting_tools`.
- `users`: `personas`, `jobs`, `domains`: the facets every case is tagged with.
- `kinds`: `qa`, `retrieval` (and `conversation`).
- `slices`: `reported` (each gets its own row in results) and `tracked`.
- `stats`: `confidence`, `expected_pass`, `max_halfwidth_pp`, `paired_drop_pp`, `discordance` (defaults below).
- `targets`: each `{id, kind, split, min, target}`, with an optional `slice`, `per` (persona, domain or job: one row per
  value) and `sources`. `min` and `target` count eligible cases: cases with a split and expert labels.
- `sources`: what each source is used for, as a list of `{id: S1, use: …}` entries or lines of text, which the card
  quotes. The ids are those `inputs`, `mine` and `import` gave, in set.json.
- `splits`: `dev`, `test`, `holdout` shares that sum to 1, and the `seed` every draw uses (default 7).
- `labelling`: `labellers` as ids with a role: experts (`{id: L1, role: expert}`), and an `adjudicator`, neither of
  them, who settles their disagreements. Ids, never names: the roster stays outside the set. Then `roster` (who keeps
  it), `double_share` (default 0.2: the share two experts label blind, whose disagreements go to the adjudicator), and
  the agreement bars (`behavior.kappa_min` 0.70, `evidence.jaccard_min` 0.8).
- `evidence`: `tools` whose results name the evidence, and an optional `id_pattern` (a Python regular expression) that
  reads ids out of them; without one the pack finds citations.
- `refresh`: `max_age_days`, `status_max_age_days`. `privacy`: `max_verbatim_user_chars` (default 400: a user's words
  longer than this are never used as they are). `owners` (roles). `uses`: `intended`, `not_for`.

## How many cases

The engine works out what each target needs and warns when its `min` is below (PLN-target-below-n, COV-plan-n). At the
default stats (95% confidence, an expected pass rate of 80%):

- **An interval on a pass rate,** n ≥ z²·p(1−p)/h²: 62 eligible cases give ±10 points, 246 give ±5.
- **A paired drop** (the same question at turn 1 and later in a conversation, McNemar's test at 80% power): 116 cases
  show a 10-point drop with 15% of pairs discordant, 312 a 5-point drop with 10%.
- **Agreement between two experts** (Cohen's κ at observed agreement 0.85 and chance 0.5): 88 double-labelled cases
  measure κ within ±0.15, 196 within ±0.10.
- **Clusters:** cases that share an article or a session aren't independent: each size is multiplied by the mean
  cluster size.

Compare two versions of the agent on the same cases, paired; two pass rates measured on different cases differ by more
than chance alone far less often than they seem to.

## Example

```yaml
plan: 1
purpose: Gate releases of a legal assistant on grounded answers and retrieval.
as_of: 2099-06-01
as_of_mode: now
agent: {tools: [mcp__law__search, web_search], skills: [legal-research], web_tools: [web_search], drafting_tools: []}
users: {personas: [citizen, lawyer], jobs: [ask, draft], domains: [land, traffic]}
kinds: [qa, retrieval]
slices: {reported: [unaccented], tracked: []}
stats: {confidence: 0.95, expected_pass: 0.8, max_halfwidth_pp: 10, paired_drop_pp: 10, discordance: 0.15}
targets:
  - {id: qa-test, kind: qa, split: test, min: 62, target: 100}
  - {id: ret-test, kind: retrieval, split: test, min: 62, target: 80}
sources: [{id: S1, use: the team's question set, for qa and retrieval cases}]
splits: {dev: 0.5, test: 0.35, holdout: 0.15, seed: 7}
labelling:
  labellers: [{id: L1, role: expert}, {id: L2, role: expert}, {id: L3, role: adjudicator}]
  roster: kept by the legal team lead
  double_share: 0.2
  agreement: {behavior: {kappa_min: 0.70}, evidence: {jaccard_min: 0.8}}
evidence: {tools: [mcp__law__search]}
refresh: {max_age_days: 365, status_max_age_days: 30}
privacy: {max_verbatim_user_chars: 400}
owners: {plan: eval lead, labels: legal team lead, holdout: QA lead}
uses: {intended: [release gating], not_for: [training]}
```
