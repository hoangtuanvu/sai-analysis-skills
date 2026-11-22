# Small synthetic set

Gate: not passed (2 errors, 6 warnings): run check

## Coverage against the plan

| target | facet | kind | split | min | target | drafted | eligible | eligible clusters | needs |
|---|---|---|---|---|---|---|---|---|---|
| qa-test | - | qa | test | 62 | 100 | 3 | 3 | 2 | 186 |
| ret-test | - | retrieval | test | 62 | 80 | 0 | 0 | 0 | 186 |

## Motivation

Gate releases of a legal assistant on grounded answers and retrieval.

## Composition

Cases: 6 (qa 6); written anew from their source: 0.

| kind | split | cases | eligible |
|---|---|---|---|
| qa | test | 6 | 6 |

- By persona: citizen 4 (4 eligible), lawyer 2 (2 eligible).
- By domain: land 6 (6 eligible).
- By job: ask 6 (6 eligible).
- Slices: negative:fake_doc 2, unaccented 3.
- Negatives: fake_doc 2.
- Variants: 3 the engine made, 0 written.
- Derived cases: 0.
- Cases that carry documents: 0.
- Attrition (cases the experts rejected, were unsure of or retired), by slice: none.
- Clusters: 2; the largest holds 4 cases.

## Collection

What each source is for, in the plan's words:
- id: S1; use: questions

| source | kind | sha256 | added | read |
|---|---|---|---|---|
| S1 | status | bd669f47086d | 2099-06-01 | - |

Candidates: 0 turns (0 clean), 0 questions (0 once each after folding).
Masked across the candidates: none.

## Labelling

- behavior: human_expert 3 (100%).
- evidence: human_expert 3 (100%).
- reference_answer: human_adjudicated 3 (100%).
- κ 1.00 over 3 pairs (no interval: too many resamples leave κ undefined).
- Premise κ: 1.00. Mean evidence Jaccard: 1.00. Labelled twice, blind: 1.00 of the labelled cases (the plan: 1.00).
- L1: accept 2 (18%), edit 0 (0%), write 9 (82%).
- L2: accept 1 (10%), edit 0 (0%), write 9 (90%).
- Judged as of: 2099-06-01 to 2099-06-01.
- Next expiry: none (the plan sets no refresh.max_age_days, or nothing is reviewed yet).
- Required evidence in force on its case's as_of: 4 of the 4 references the status table holds (100%).

## Results you can read off it

Each reported slice's pass rate, read off its eligible cases: the half-width of a 95% Wilson interval at the plan's expected pass rate of 80%, and the pairs a turn 1 against turn N comparison rests on.
- unaccented: ±34.4 points at n 3; paired n 0.

## Uses

intended: release gating; not_for: training

## Distribution

This set holds masked text from the team's own sources. Keep it out of git, and share it only as the team's policy allows.

## Maintenance

Owners: labels: legal team lead; plan: eval lead.
Refresh: not stated in the plan.
Holdout custody: not stated in the plan.

sai-evalset 0.2.0 · pack vn-legal 1 · seed 7 · made 2099-06-01
