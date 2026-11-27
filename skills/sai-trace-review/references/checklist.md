# What to look for in an agent harness's traces

Each dimension below lists:
- what to look at;
- the flags that feed it;
- how to verify a flag with `show`;
- the fixes that usually apply.

A flag is a measurement that crossed a threshold. A finding is your judgment, with evidence. The dimension names are
the `dimension` values in `analysis.yaml`. A best-practice gap is a rule of the rulebook the harness misses, measured by
the engine or judged by you: the last section says which dimension each surface feeds.

## latency

- **Look at:**
  - the time breakdown (model, tools, framework, harness, untraced);
  - model calls per turn, and steps per turn in the history;
  - TTFT and decode rate per call, and tool durations;
  - fixed overhead before the agent's graph starts and after it ends;
  - sequential steps that could run in parallel, run in code, or be skipped.
- **Flags:** `untraced-gap`, `many-llm-calls`, `prompt-heavy` (a long prompt costs prefill and slows decoding).
- **Verify:**
  - read the gap's parent span input to see what it was about to do;
  - read the turn's tool calls in the conversation table.
- **Fixes:**
  - put spans on set-up work (MCP connections, skills and memory loading, the sandbox), then cache what doesn't change
    between turns;
  - fold deterministic sequences (write a file → link it → show it) into one tool or into code;
  - add a fast path for small talk and acknowledgements;
  - run independent tool calls in parallel;
  - stream the answer;
  - set a latency budget per intent.

## context

- **Look at:**
  - prompt tokens per call and what they're made of;
  - how the prompt grows across turns (the history policy) and the cache ratio;
  - the size and form of tool results (escaped JSON, whole documents);
  - skills loaded in full, and static reference data in the system prompt.
- **Flags:** `escaped-tool-results`, `truncated-tool-output`, `large-tool-result`, `evicted-then-read`, `prompt-heavy`,
  `low-cache`, `tool-sprawl`, `duplicate-prompt-lines`, `memory-in-prompt`.
- **Verify:**
  - `show <review> <generation id> --field input --path messages.N.content --max 600` on a tool message; escapes look like
    `\u1ea1` (six characters) where the text means `ạ`;
  - the end of a truncated result (the marker says how much was cut);
  - the size of a loaded skill.
- **Fixes:**
  - send tool results to the model as UTF-8 text, decoded from their content blocks;
  - return the relevant passages, not whole documents;
  - summarise or drop old tool results from the history;
  - load long skills in sections;
  - move reference tables out of the system prompt into a tool;
  - keep the static prefix stable so it stays cached.

## tools

- **Look at:**
  - which tools each turn used, and in what order;
  - tools on offer that don't fit the bot;
  - overlapping tools (internal search and web search);
  - failed or repeated calls;
  - UI tools in the schema list of every call.
- **The anatomy** (`digest.md`'s Agent anatomy and configurations) adds:
  - MCP servers, and tools, the agent never calls;
  - results that bypass the context through files: a large result moved to a folder, then read back whole;
  - a shell that repairs its own payloads: the same generator run again and again in one turn;
  - skills found by trial and error: listing and searching `/skills/…` before the work starts;
  - tools that should be code: fixed sequences such as make a link, then show it;
  - configurations that differ in their tools: say which bot has what, and whether the difference is meant.
- **Flags:** `tool-sprawl`, `tool-errors`, `idle-tools`, `repeated-tool-calls`.
- **Verify:** the assistant's tool-call arguments, and the user's reaction in the next turn; the turn's `tool→place`
  line in `digest.md`, then `show` the step.
- **Fixes:**
  - route in code where the rule is known (internal sources before the web);
  - scope the tools per bot or per intent;
  - make tool errors short and actionable;
  - give a generator one entry point that checks its payload and reports every problem at once;
  - give the prompt the right skill paths, so the agent doesn't search for them;
  - do fixed steps in code, not as model round trips.

## reliability

- **Look at:**
  - errors that reached the user;
  - errors stored as assistant messages;
  - retries the user had to make;
  - observations marked ERROR or WARNING, and tool errors and their messages.
- **Flags:** `error-in-history`, `tool-errors`, `level-errors`.
- **Fixes:**
  - retry transient model and tool failures before answering;
  - keep error text out of the history the model reads;
  - record a failure on the trace (level ERROR, with a status message);
  - ask the team for the failing trace.

## fidelity

- **Look at:**
  - values the user typed that the agent copied into documents or tool arguments (names, numbers, dates);
  - claims in answers: are they in the tool results?
  - the model's working notes in the final reply;
  - language and format rules from the prompt.
- **Verify:** compare the user's message with the tool-call arguments and the final reply (`show` each).
- **Fixes:**
  - copy user-given values by code (slots), never by having the model retype them;
  - check generated documents against their inputs;
  - a reasoning mode or a final-answer channel, so working notes stay out of replies;
  - citation checks for answers that cite sources.

## memory

- **Look at:**
  - what long-term memory holds, and whether it contradicts itself;
  - how much history each turn replays, and graph steps per thread.
- **Flags:** `memory-in-prompt`, `prompt-heavy`.
- **Fixes:**
  - validate memory writes (one fact per subject; corrections replace);
  - keep personal data out of memory, or masked;
  - summarise or window the history.

## observability

- **Look at:**
  - model calls recorded twice;
  - cost tracking and service names;
  - trace names and outputs;
  - how much of each trace is the same state copied many times;
  - set-up work with no span.
- **Flags:** `nested-generations`, `no-cost`, `unknown-service-name`, `empty-root-output`, `state-logged-repeatedly`,
  `untraced-gap`.
- **Fixes:**
  - instrument each model call once;
  - set model prices and `service.name`;
  - name traces by bot and intent, and attach the reply as the trace output;
  - don't log the graph state on every middleware span;
  - mask inputs before export.

## privacy

- **Look at:**
  - personal data in prompts, memory and traces;
  - links handed out without sign-in;
  - credentials anywhere.
- **Flags:** `pii-in-trace`, `public-links`, `memory-in-prompt`.
- **Fixes:**
  - mask personal data before it reaches the trace store;
  - make shared links signed and expiring;
  - give tools the least privilege they need.

## settings

- **Look at:**
  - temperature and output caps on tool-calling calls;
  - the reasoning mode;
  - finish reasons.
- **Flags:** `sampling`.
- **Fixes:**
  - lower the temperature for tool arguments and factual answers, and check the effect with an evaluation;
  - cap output tokens;
  - use the model's reasoning mode instead of thinking aloud in the reply.

## Best practice: which dimension each surface feeds

The digest's **Best practice checks** and the rules you judge (`practices --judgment --review <review>`) hold the
harness up to a cited rulebook, surface by surface. A gap that matters becomes a finding in the dimension its rule is
about, and cites the rule (`practices: [TD-01]`). Verify a measured gap at its evidence with `show`, as you would a flag.

| Surface | What its rules look at → the dimension they feed |
|---|---|
| Tool definitions (TD) | descriptions, parameters, names, examples and annotations (TD-01, TD-02, TD-04, TD-06, TD-07, TD-08, TD-10, TD-11, TD-13) → `tools`; the size of the active tool set (TD-05) → `context`; arguments held to their schema (TD-09) → `reliability` |
| Tool results (TR) | size, truncation and verbosity (TR-01, TR-02, TR-04) → `context`; meaningful identifiers (TR-03) → `tools`; errors returned as results (TR-06) → `reliability` |
| Skills (SK) | the catalog, the body's size, references and cuts (SK-03, SK-04, SK-05, SK-07) → `context`; frontmatter, descriptions, activation and scripts (SK-01, SK-02, SK-06, SK-08) → `tools`; a trust check for project-level skills (SK-09) → `privacy` |
| System prompt (SP) | its altitude, its sections, and stamps at its start (SP-01, SP-02, SP-08) → `context`; when to use each tool (SP-05) → `tools`; canonical examples (SP-07) → `fidelity` |
| Context (CX) | a stable prefix, the cache, a steady tool set, compaction, fetching just in time and sub-agents' summaries (CX-01, CX-02, CX-03, CX-05, CX-08, CX-09) → `context`; failures kept visible (CX-06) → `reliability`; notes outside the window (CX-07) → `memory` |
| Model configuration (MC) | tool_choice and parallel calls (MC-05, MC-06) → `settings` |
| Safety (SF) | tool results validated (SF-03) → `reliability`; a human able to deny a call (SF-04) → `privacy`; tool usage logged (SF-08) → `observability` |

## Revisions: the fixes worth showing

A revision (`references/analysis.md`) shows a finding's fix beside the text it replaces. Write one where the fix is
the harness's own text and seeing it helps; at most 8 in a review.
- **A thin tool definition** (TD-01, TD-02, a description that never says when to use the tool): a `tool` revision,
  the whole definition rewritten in the shape the trace writes it.
- **A prompt passage** (SP-01, SP-02, SP-08, a `duplicate-prompt-lines` flag): a `passage` of the system prompt, within
  the first 20,000 characters of its text.
- **A tool result's form** (an escaped result, a cut that doesn't say so: TR-02): a `passage` of the result, as the
  model should read it.
- **A skill, or a section too long to rewrite** (SK-04, SK-07, a skill the traces hold only cut off): an `outline`.

A fix in code, settings or the platform (the cache, routing, the sandbox) has no text to show: it stays in its
recommendation.

## The NVIDIA stack: which problem to look up

Step 6 weighs the NVIDIA stack for every recommendation with `stacks --problem <words>`, one to three plain words for
the need (every word has to be somewhere in an entry, so more words find fewer). This is where each kind of finding
starts. An entry's signal is our own heuristic, so the trace's numbers decide: name a stack only where the trace shows
the need, and write `stack: none` with its reason where it doesn't.

| The finding is about | Look up | A stack fits only where the trace shows |
|---|---|---|
| A slow first token on long prompts (`prompt-heavy`, a high `ttft_s`), or a low decode rate | `stacks --problem ttft`, `stacks --problem decode` | a model the customer serves itself: a hosted API's calls give no lever over how it is served |
| A prefix that isn't reused (`low-cache`, a cold cache after a pause), a long system prompt or tool list sent on every call | `stacks --problem cache` | self-hosted serving, and more than one replica for a router. On a hosted provider the one lever is prompt-cache breakpoints, which only the entry that plans them fits. NeMo Compass is no lever: it diagnoses recurring prompt-cache misses after tool-list changes, across 3 or more traces, given per-call cache counts and the ordered tool definitions. |
| Tool calls that fail to parse or break their schema (`tool-errors`), outputs that must be JSON and aren't | `stacks --problem tool calling`, `stacks --problem structured` | a self-hosted open model returning malformed calls, or calls outside the declared tools or their schemas on any model. Most tool errors are still the harness's to fix: its tool descriptions, schemas and messages |
| Retrieval that is slow, noisy or misses: a retrieval span that dominates `tools`, a large top-k, `repeated-tool-calls` on a search tool, PDFs with tables | `stacks --problem retrieval`, `stacks --problem documents` | those spans' numbers, or the documents the results quote, not a hunch that better embeddings would help |
| Jailbreak or injection attempts, unsafe output, `pii-in-trace`, an agent with shell and network access | `stacks --problem guardrails`, `stacks --problem safety` | the attempt or the exposure itself, in a span |
| Time or failures nobody can attribute (`untraced-gap`, no `session_id`), recurring failures with no evaluations | `stacks --problem observability` | the flag or the missing structure, in the digest |
| One frontier model on every call, routine steps costing what hard ones do | `stacks --problem routing`, `stacks --problem cost` | the same `model` on every call, with short routine outputs |
| Voice, video or mixed media in the traces | `stacks --problem speech`, `stacks --problem video` | the ASR, TTS or frame spans and their time |
| A new or air-gapped cluster, several self-hosted model endpoints | `stacks --problem deployment` | your deployment plans more than the trace: say what the traces show, and ask about the rest |

- **Findings in `fidelity`, `memory` and `settings`, and many in `tools` and `context`, are fixes in the agent's own
  prompt, tools or code:** `stack: none`, with that as its reason, is the usual and the honest answer.
- **A `data-model` entry** (a customizer, a curator, a data designer, a speech toolkit) is a handoff to whoever owns
  your models and data, never the reader's own action: name the team or the role, never a person.
- **Prefer a GA entry** where one fits as well. A retired product is never recommended.
