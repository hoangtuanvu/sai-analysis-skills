---
title: 'Trace review: Synthetic harness review'
kind: trace-review
date: '2026-10-30'
runId: review
---

A review of 1 trace (Synthetic review).

## Summary

- Escaped tool results add about 30% to one prompt.
- A turn takes 5.0 s; their goal: p95 under 5 s.

Best practice (as of 2026-10-31): 6 gaps, 10 met, 27 not seen in the traces.

## Findings

| # | Severity | Dimension | Finding |
|---|---|---|---|
| F1 | high | context | Tool results are sent escaped |

## Recommendations

| # | When | Effort | Recommendation | Addresses |
|---|---|---|---|---|
| R1 | now | S | Send tool results as UTF-8 text | F1 |
| R2 | next | M | Keep the shared prompt prefix cacheable | F1 |

NVIDIA stacks recommended: Synthetic Serving

## Suggestions

- **S1** (action): Share R1 with their team. It fixes the biggest cost. (owner Vu; due 2026-11-06)

## What the traces can't show

- what happens before the graph starts

The full report is report.html, beside this summary.
