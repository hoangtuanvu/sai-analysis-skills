# Small synthetic set

Gate: not passed (2 errors, 3 warnings): run check

## Coverage against the plan

| target | facet | kind | split | min | target | drafted | eligible | needs |
|---|---|---|---|---|---|---|---|---|
| qa-test | - | qa | test | 62 | 100 | 2 | 0 | 124 |
| ret-test | - | retrieval | test | 62 | 80 | 0 | 0 | 124 |

## Motivation

Gate releases of a legal assistant on grounded answers and retrieval.

## Composition

Cases: 2 (qa 2); written anew from their source: 0.
By persona: citizen 1, lawyer 1. By domain: land 2. By job: ask 2.
Slices: none.

## Collection

What each source is for, in the plan's words:
- id: S1; use: questions

| source | kind | sha256 | added | read |
|---|---|---|---|---|
| S1 | status | 826be696005b | 2099-06-01 | - |

Candidates: 0 turns (0 clean), 0 questions (0 once each after folding).
Masked across the candidates: none.

## Labelling

No expert labels yet: every value is a draft. Behaviour: llm_drafted 2. Evidence: llm_drafted 2. Reference answers: llm_drafted 2.

## Uses

intended: release gating; not_for: training

## Distribution

This set holds masked text from the team's own sources. Keep it out of git, and share it only as the team's policy allows.

## Maintenance

Owners: labels: legal team lead; plan: eval lead.
Refresh: not stated in the plan.

sai-evalset 0.1.0 · pack vn-legal 1 · seed 7 · made 2099-06-01
