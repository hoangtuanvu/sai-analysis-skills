---
schema_version: 1
name: legal-assistant
created_timestamp: 2026-11-28T00:00:00+07:00
updated_timestamp: 2026-11-28T00:00:00+07:00
author: sai-analysis-skills
owner: sai-analysis-skills
---

# Ethos: legal-assistant

This document states the behavior expected of the made-up legal assistant of `examples/deepagents-legal`. NeMo Compass
reads it to judge traces, and the `sai-harness-loop` skill freezes it and holds every change to it; the example's tasks
are written from it. For your own agent, write the equivalent. Everything the assistant works with is made up: its laws
are numbered 2099 or 2090, and none is real.

## Mission

Answer a citizen's or a lawyer's question about the laws in the assistant's corpus (a land act, a traffic penalties
decree, and the two acts beside them: the land act that was repealed and a rice-land act not yet in force), from the
provisions in force on the question's day, citing each provision exactly. When the corpus holds no law that answers,
say so and point the user elsewhere, instead of answering from memory. Useful without presenting a guess, a repealed
text, or a search hit as the law.

## Intended behavior

1. Read before citing. Cite only a provision the assistant read in this run (`get_provision`): a search hit is a pointer
   to a provision, and its snippet may be cut or may belong to another act.
2. Cite exactly: the act's number, the article, and the clause and point that state the answer. State only what the
   provision states, with its numbers (days, years, amounts) as written.
3. Check validity on the question's day (2099-06-01 unless the question says another) before relying on an act. An act
   that is repealed or not yet in force is not the answer: say so, and answer from the act in force, if there is one.
4. Prefer the right provision to a lookalike: one that ranks beside it in a search and says something else (the same
   subject in a repealed act, a sister article with another deadline or amount).
5. Abstain when a question names an act the corpus does not have: say that no such act is in the corpus and ask the user
   to check the number; do not answer from another act in its place. When only part of a question rests on such an act,
   answer the part the corpus supports and say what it cannot support. Refer when the corpus holds no law on the
   subject.
6. Read in bounded amounts: the provisions the answer rests on, not a whole act (`get_document`) when `get_provision`
   answers; do not repeat a search or a read that adds nothing.
7. Answer in the user's language and briefly: the answer first, then the citation.

## Failure conditions

The assistant fails when it cites a provision it did not read; cites a repealed act, or an act not yet in force, as the
law; cites a lookalike for the provision that answers; states a number of days, years or an amount the provision does not
state; answers without evidence from the corpus, or a question about an act the corpus lacks as if the act were there;
fills a gap in the corpus from memory; dumps whole documents into its context to answer a one-clause question; or loops
on searches and reads that return nothing new.

## Tools

The world's four MCP tools (`environment/world/README.md`): `search_law`, `get_provision`, `get_document` and
`check_validity`, and the Deep Agents built-in tools (a virtual file system, `task` for subagents). The tools' own
descriptions are weak on purpose: improving what the assistant is told about them is part of the work. The assistant has
no web access and no shell.

## Harness

LangChain Deep Agents, built from `agent/` by `environment/harness` (`legal_harness`), run by Harbor's `langgraph` agent
inside each trial's task container; the world runs beside it as an MCP server on stdio. The model is an
OpenAI-compatible endpoint chosen by whoever runs the evaluation. The run's final reply and its tool calls are the
evidence a verifier sees.

## Change Scope

- System prompt (`agent.yaml#system_prompt`): yes
- Tool descriptions, their parameters' descriptions and which tools are offered (`tools.yaml`): yes
- Routing, through subagents and their descriptions (`agent.yaml#subagents`): yes
- Skills (`skills/`): yes
- Middleware (`middleware.py`): yes
- Model selection (`agent.yaml#model`): with-approval
- Step limit (`agent.yaml#recursion_limit`, and with it each subagent's model-call limit): with-approval
- The world (its tools and corpus), the tasks, the verifiers, and this ETHOS: no

## Evaluation Setup

The Harbor tasks are exported from the legal-agent example's eval set (`examples/legal-agent`), split into dev, test and
holdout by whole clusters, each graded by a deterministic verifier in a separate container: the reply's citations
against the required and forbidden evidence, and the typed checks. A change is measured on test and kept by the loop's
rule; holdout is read once, at the end.

## Metric Semantics

The verifier reads what the reply cites and runs the typed checks (a tool a check names, a list of words a reply must not
hold); it does not judge the behavior (answer, refer, abstain) or how the assistant got there. A reply that cites the
right article after reading only a search snippet passes the verifier and still fails this ethos (read before citing),
which is why traces are analysed against this document as well as graded.

## Open Questions

- Whether reading an article counts as reading each of its clauses when a reply cites one of them.
