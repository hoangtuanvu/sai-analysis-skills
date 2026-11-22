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
  - A conversation target's `k` is the turn its conversations ask their question at (5 when left out): a conversation
    counts only toward the target of its turn.
  - A retrieval target's `derive_from: qa` has build derive a retrieval case from each qa case that answers or partly
    answers (its question, and the evidence a search must find); drafted and derived retrieval cases count alike.
  - A variant counts only toward a target whose `slice` it carries, so a case and its variants are never counted twice.
- `sources`: what each source is used for, as a list of `{id: S1, use: …}` entries or lines of text, which the card
  quotes. The ids are those `inputs`, `mine` and `import` gave, in set.json.
- `splits`: `dev`, `test`, `holdout` shares that sum to 1, and the `seed` every draw uses (default 7). `cluster_by` is
  `article` (every article a case's required or acceptable evidence rests on joins its cluster; the default) or
  `primary_article` (only the first required reference's), for a set whose cases mostly cite one article besides their
  own. `holdout_custody`: who keeps the holdout's files and when they may leave it, which the card quotes.
- `labelling`: `labellers` as ids with a role: experts (`{id: L1, role: expert}`), and an `adjudicator`, neither of
  them, who settles their disagreements. Ids, never names: the roster stays outside the set. Then `roster` (who keeps
  it), `double_share` (default 0.2: the share of each label sheet two experts label blind, whose disagreements go to
  the adjudicator; it is drawn with the set's seed, stratified by draft behaviour, so κ has more than one behaviour to
  measure), and the agreement bars (`behavior.kappa_min` 0.70, `evidence.jaccard_min` 0.8).
- `evidence`: `tools` whose results name the evidence, and an optional `id_pattern` (a Python regular expression) that
  reads ids out of them; without one the pack finds citations. Only a call that returned counts (a failed call's ids
  were never retrieved), and a match that runs on into a letter or digit ("31/2099/QH" of "31/2099/QH99") is counted
  as dropped, so mine.md shows a pattern that stops short.
- `refresh`: `max_age_days`, `status_max_age_days`. `privacy`: `max_verbatim_user_chars` (default 400: a user's words
  longer than this are never used as they are). `owners` (roles). `uses`: `intended`, `not_for`.

A field a section doesn't have (a typo such as `kappa` for `kappa_min`, or `max_age_day`) is PLN-bad-value "unknown
field", never a default quietly kept. In a flow mapping (`{id: S1, use: …}`) a comma ends the value: quote text that
holds one, `{id: S1, use: "questions, answers and traces"}`.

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
kinds: [qa, retrieval, conversation]
slices: {reported: [unaccented], tracked: [colloquial]}
stats: {confidence: 0.95, expected_pass: 0.8, max_halfwidth_pp: 10, paired_drop_pp: 10, discordance: 0.15}
targets:
  - {id: qa-test, kind: qa, split: test, min: 62, target: 100}
  - {id: conv-k5, kind: conversation, split: test, min: 116, target: 150, k: 5}
  - {id: ret-test, kind: retrieval, split: test, min: 62, target: 80, derive_from: qa}
sources: [{id: S1, use: "the team's question set, for qa and retrieval cases"}]
splits: {dev: 0.5, test: 0.35, holdout: 0.15, seed: 7, cluster_by: article, holdout_custody: the QA lead}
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
