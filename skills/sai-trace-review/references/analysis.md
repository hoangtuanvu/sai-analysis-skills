# The analysis file: `analysis.yaml`

You write it in the review folder, next to `digest.json`. `check` validates it, and `report` renders it. The example is
synthetic: a travel assistant, not a real harness.

## Fields

| Field | Required | What it holds |
|---|---|---|
| `title` | yes | the report's title, such as "Café guide harness, week 45" (summary.md puts "Trace review: " before it) |
| `level` | yes | `public`: the report cites public material only |
| `audience` | yes | `customer`: `check` and `report` hold every review here to it, and it needs level public |
| `summary` | yes | 3–6 bullets, the headline first |
| `harness.narrative` | no | how one message flows through the harness (paragraphs; `- ` lines become a list) |
| `harness.lanes` | yes | the reconstruction, drawn as lanes (below) |
| `harness.components` | no | `{name, layer, evidence}`: what each part is and what shows it |
| `harness.unknowns` | no | what the traces can't show |
| `findings` | yes | `F1`, `F2`, …; each with `title`, `dimension`, `severity`, `confidence`, `detail` and `evidence`, and optional `practices` (the rules it cites) |
| `recommendations` | yes | `R1`, …; each with `title`, `priority`, `effort`, `addresses`, `steps`, `expected`, `stack` (and `stack_why` for `none`), and optional `nvidia` and `practices` |
| `questions` | no | what to ask the team |
| `suggestions` | no | up to 20 follow-up actions for the team (below): summary.md lists them |
| `revisions` | no | up to 8 fixes shown as text (below): a tool's definition, a passage of a prompt or a message, or an outline, each for one finding; the report shows each beside the text it replaces |
| `agent` | no | the agent's anatomy: server labels, configuration names, source overrides, the turns to draw, badges, notes, unknowns and labels to hide (below) |
| `practices` | yes, when the digest lists judgment rules | your judgment of the best-practice rulebook's rules: `{id, status, evidence, note}`, an entry for every judgment rule the traces can show (below). A digest made with the rulebook lists them; one made before it has none, and then the analysis has no `practices` block |

Enum values:
- `dimension`: `latency`, `context`, `tools`, `reliability`, `fidelity`, `memory`, `observability`, `privacy`, `settings`.
- `severity`: `high`, `medium`, `low`.
- `confidence`: `confirmed` (seen in the traces), `likely` (strong evidence, one step inferred) or `hypothesis` (worth
  checking).
- `priority`: `now`, `next`, `later`.
- `effort`: `S`, `M`, `L`.

### Lanes

```yaml
lanes:
  - name: Plan engine            # the lane, drawn on its left
    note: custom, Python         # optional: what runs it
    steps:
      - label: Code node
        note: rewrites upload paths   # optional
      - label: Agent node
        finding: F3                   # optional: outlined in red, with a badge linking to F3
  - name: Agent loop
    loop: true                   # draws the return arrow ("loop until the model answers")
    steps: [...]
```

Lanes are drawn top to bottom, and their steps left to right. A row that doesn't fit wraps, and keeps its arrows.

### Evidence

Each evidence item needs at least one of `observation`, `flag` or `metric`:

```yaml
evidence:
  - trace: trace-03                # a digest label, or a trace id prefix of 6+ characters
    observation: 1a019aba1ad5      # an observation id or a unique prefix of 6+ characters
    flag: escaped-tool-results     # a flag the digest raised in that trace
    metric: trace:trace-03.llm_calls[0].composition.escape_overhead   # a path in digest.json
    note: what this piece shows    # optional
```

A metric path starts at the digest (`traces[2].timing.total`, `aggregate.latency_s.median`) or at a trace by its label
(`trace:trace-03.timing.model`). Lists take `[i]` and keys take `.name`. The report shows a metric's value next to it.

`digest.json` holds every number by its path: read its keys and numbers to find the one you need (it is the engine's
masked output, not a trace). The common ones:

| Path | What it is |
|---|---|
| `aggregate.latency_s.median` (`.min`, `.max`) | a turn's latency across the review's traces, in seconds |
| `aggregate.model_calls.median` | model calls per turn |
| `aggregate.flags.<code>` | how many traces raise a flag |
| `trace:<label>.timing.total` (`.model`, `.tools`, `.framework`, `.harness`, `.untraced`) | where one trace's time went, in seconds |
| `trace:<label>.timing.gaps[i].dur` | one untraced gap, in seconds |
| `trace:<label>.llm_calls[i].prompt_tokens` (`.cached_tokens`, `.cache_ratio`, `.ttft_s`, `.decode_tps`) | one model call |
| `trace:<label>.llm_calls[i].composition.tool_results` (`.system`, `.tool_schemas`, `.conversation`, `.escape_overhead`) | what one call's prompt is made of, in estimated tokens; `.reliable` says whether the estimate holds |
| `trace:<label>.flags[i].metrics.<name>` | the measure behind a flag |
| `trace:<label>.tree[i].dur_s` | one span's duration, in seconds |

### Numbers in prose

A measured number is written as a placeholder: `{{<metric path>}}` or `{{<metric path>|<format>}}`.

| Format | Example |
|---|---|
| `s` | `{{trace:trace-03.timing.total|s}}` → `11.1 s` |
| `ms` | seconds as milliseconds: `850 ms` |
| `int` | `{{traces[0].llm_calls[0].prompt_tokens|int}}` → `163,349` |
| `k` | `163K` |
| `pct` | a ratio as a percent: `{{traces[0].llm_calls[0].cache_ratio|pct}}` → `99.5%` |
| `bytes` | `3.1 MB` |

Anything else is marked:
- an estimate: `~40%`, `about 2 s`;
- a goal: "their goal: p95 under 5 s";
- a count: "five calls".

`check` warns about a number with a unit that has none of these. It also warns about a placeholder that names an
estimate (a part of a call's context composition that digest.md marks `~`, or a measure built on one) with no `~` or
"about" before it: write "about {{…}}".

### NVIDIA stack

Each recommendation says which NVIDIA stack carries its fix, or why none does. A stack is an entry of the NVIDIA stack
catalog: `stacks --problem <words>` prints its entries with their fits and sources, and `references/checklist.md` says
which words to start from. The digest keeps the catalog it was made with (a snapshot, which the report dates), and
`check` holds each id to it. Where the trace shows the need, name one or two stacks and write the steps around them.
Where it doesn't, write `none`.

```yaml
recommendations:
  - id: R1
    title: Send tool results as UTF-8 text
    # …
    stack: none                      # no NVIDIA stack fits, and why:
    stack_why: The fix is in the agent's own client code; no NVIDIA product changes how it serializes tool results.
  - id: R2
    title: Trace the agent's set-up, then cache it
    # …
    stack:                           # one or two entries of the catalog
      - id: nemo-relay               # its id, as `stacks` prints it
        how: "The untraced ~0.8 s is the gap Relay's observability plugin is for: wrap tool and model calls in its managed calls and it exports OpenTelemetry traces (it integrates with LangGraph). The spans for the set-up itself are the team's own. NVIDIA labels it beta (0.x releases), so pilot it first."
```

| Field | What it holds |
|---|---|
| `stack` | a list of at most 2 `{id, how}` (one or two), or `none` |
| `id` | a catalog id, as `stacks` prints it; each at most once in a recommendation |
| `how` | how this stack carries this recommendation's fix, in this trace's terms: at most 300 characters. Claim no more than the entry's sources say. An entry that isn't GA has its maturity here: its label, or for an `unlabeled` entry its version or that it is pre-1.0, where the catalog shows that. Quote it if it holds a colon, as YAML reads `a: b` as a key and a value |
| `stack_why` | with `none`, required: one line on why no NVIDIA stack fits |

`check` refuses:
- an id that isn't in the catalog the digest keeps (`stacks` prints the catalog as it is now, so an id added since the
  digest was made isn't in the digest's);
- an id that is retired: it says so, and names its replacement, or says that NVIDIA names none;
- more than 2 stacks, an id twice, a stack that isn't `{id, how}`, and a `how` that is missing, empty or over 300
  characters;
- `none` without a `stack_why`, and a recommendation without a `stack`;
- a `how` or a `stack_why` that breaks the rules every other field keeps: no personal data, and no address but NVIDIA's
  documentation or the rulebook's sources.

A digest made before the catalog keeps none: its analysis needs no `stack`, one it writes is ignored, and its report
shows no stack. To weigh the current catalog, digest the traces again into a new folder.

`check` can't tell whether the trace shows the need: that is your judgment, and the report shows each `how` and each
`stack_why` beside the recommendation for the reader to weigh. A stack named where the trace shows no need reads as an
advertisement, and `none` is a complete answer. A `data-model` entry is a handoff to whoever owns your models and data,
never the reader's own action, and its `how` names no one.

### NVIDIA pointers

A pointer is a link to NVIDIA's public documentation, on docs.nvidia.com, developer.nvidia.com, build.nvidia.com, or
github.com/NVIDIA, github.com/NVIDIA-NeMo, github.com/ai-dynamo or github.com/NVIDIA-AI-Blueprints:

```yaml
nvidia:
  - url: https://docs.nvidia.com/nim/large-language-models/latest/   # https only, on those sites
    title: NIM for LLMs
    why: one sentence on how it fits this finding
```

### Links and web addresses

Every web address you write, in any text and any form, is NVIDIA's documentation over https (the sites above) or
exactly one of the source URLs of the rulebook this review's digest keeps (`practices --judgment --review <review>`
prints them). Every form counts:
- a link `[text](…)`, with a title or in angle brackets;
- a reference link and its `[label]: …` line;
- `<https://…>`, or an autolink of another scheme markdown keeps live (`<irc://…>`, `<xmpp:…>`, `<mailto:…>`);
- a bare `https://…` or `www.…`;
- a protocol-relative `//…` (or `\\…`, which a browser reads the same);
- an HTML attribute that holds a destination (`<img src=…>`, `<a href=…>`, `srcset`, `action` and the like), with or
  without a scheme, quoted or not;
- an email address, which markdown links as `mailto:`.

A scheme no renderer keeps live (`data:`, `file:`, `javascript:`, `tel:`) is text, and so is a version such as
`mypkg@1.2.3-rc.1`.

`check` refuses any other address in any field, for either audience, and tells an `http://` one to use https. A
revision (below) is the one exception: its `current` is the trace's own text, and its `suggested` may keep an address
that the text at its `at` holds whole. `report` refuses a report or summary that would show or link one: summary.md
writes a suggestion's text and reason on one line.
The report renders only `[text](https://…)` as a link; summary.md, read as markdown, links the other forms too. An
anchor (`#F1`) is no address, and neither is a name with a colon in code-like prose (`b:2`). An
endpoint goes without its scheme: `localhost:8000/v1`, not `http://localhost:8000/v1`. When you cite a rule's source, say no more than the rule's
`practice` line says.

### Best practice

The digest checks the harness against a cited rulebook: the engine measures the rules it can, and you judge the rest
(`practices --judgment --review <review>` lists them, with how to judge each). The `practices` block holds your
judgment: at most one entry per rule, and one for every judgment rule the traces can show:

| Field | What it holds |
|---|---|
| `id` | a rule of the rulebook the digest keeps, such as `TD-06` |
| `status` | `gap`, `met` or `not-seen`. A judgment or both rule needs one; a mechanical rule takes none of yours |
| `evidence` | for a gap, at least one piece, in the form a finding's takes (above). A mechanical rule's is the engine's |
| `note` | what you saw, where it helps; on a mechanical rule, what the engine's measure doesn't show; on a not-seen judgment rule, required: what the traces lack |

- **A judgment rule** takes your status alone, so every judgment rule the traces can show gets an entry, and a
  not-seen one gets a note saying what the traces lack: the report lists the rule under "What the traces can't show"
  with that note as its reason. `check` refuses a block that leaves one out, or a not-seen without its note, and reads
  an analysis with no block as one that leaves them all out.
- **A rule the traces can't show** (its platform isn't in these traces, or it is "not visible in traces") needs no
  entry: its reason is already known. `check` refuses a gap or a met for it.
- **A both rule** needs no entry: the engine measured it. Your status joins the engine's: a gap from either is a gap,
  else a met from either is met.
- **A mechanical rule** is the engine's measure, and it stands: add a note, never a status of your own or evidence.
- **`not-seen`** is for what the traces don't hold. A not-seen rule that matters for this agent becomes a question:
  its note says what to ask for.

A finding or a recommendation cites the rules it shows the harness missing or following: `practices: [TD-06]`. The
report shows each rule's sources beside it.

```yaml
practices:
  - id: TD-06                    # judgment: your status alone
    status: gap
    evidence:
      - {trace: trace-02, observation: gen-client-0002, note: search and fetch both look up the guide}
    note: The model calls fetch after search on the same entry, every time.
  - id: TR-02                    # both: your status joins the engine's measure
    status: gap
    evidence:
      - {trace: trace-02, flag: truncated-tool-output}
    note: The cut result says nothing of how to reach the rest.
  - id: SP-01
    status: met
  - id: CX-07
    status: not-seen
    note: No turn runs long enough to need notes.
  - id: TD-05                    # mechanical: a note beside the engine's measure, never a status
    note: The tools are generated from the team's API, one per endpoint.
  # … and an entry like CX-07's (or a gap or a met) for every other judgment rule the traces can show
findings:
  - id: F3
    title: Two tools do one job
    dimension: tools
    severity: medium
    confidence: likely
    practices: [TD-06]
    detail: The model calls fetch right after search, on the entry search just returned.
    evidence:
      - {trace: trace-02, observation: gen-client-0002}
```

### Suggestions

The follow-up the review suggests: actions for the team, each tied to what it follows from. summary.md lists them, with
their owner and date where they have one.

```yaml
suggestions:
  - id: S1                       # S1, S2, …
    kind: action
    text: Share R1 with the platform team and agree on a date to measure it.
    reason: R1 removes the largest cost the traces show.
    addresses: [R1]              # findings or recommendations it follows from
    owner: platform team         # optional: a team or a role, never a person
    due: 2026-11-06              # optional, YYYY-MM-DD
```

`check` holds them to the analysis's rules: ids that exist, placeholders for measured numbers, and no personal data. Data
and model work (pretraining, data curation, fine-tuning) is a suggestion owned by whoever owns your models and data,
never the reader's own action. A `workload-note`, which needs an account's list of workloads, isn't available here.

### Revisions

Where a finding's fix is a change to the harness's own text, a revision shows it: the report puts it beside the exact
text it would replace, with the changed lines marked. Write at most 8, each for one finding, and only what is feasible,
where seeing the fix helps most.

| Field | What it holds |
|---|---|
| `id` | `V1`, `V2`, … |
| `kind` | `tool` (one tool's whole definition), `passage` (a few lines of a prompt or a message, a tool result included) or `outline` (a structure, where a rewrite isn't feasible) |
| `finding` | the finding it fixes |
| `practices` | optional: the rules it applies, from the rulebook the digest keeps |
| `at` | where the text is: `trace` (its label, as digest.md writes it), `observation` (its full id, as digest.md lists it), `field` (`input` or `output`) and `path` (as you read it with `show --path`; `''` for the whole field). A tool revision adds `tool`: the tool's name in the list at `path` |
| `current` | a passage only: the lines it revises, copied from `show --path` exactly as it prints them, masked values included; never retype it |
| `suggested` | the new text. For a tool, its whole definition as JSON, in the shape the trace writes it |
| `why` | a sentence or two: what changes, the finding and the rules behind it, and any rename, removal or new parameter |

`check` holds each one to the traces:
- **`at`** resolves to a span of this review's traces, and to that field and path.
- **A passage:** `current` is in the text at `at` word for word, as `show` prints it, at most 40 lines, and lies within
  the first 20,000 characters of that text, where the report and `show` stop: past them, write an outline instead. Its
  `suggested` is at most twice `current` plus 2,000 characters. Write `current: |-`: YAML's `|` adds a line end the text
  may not have there. A string the report shows whole as `<secret>`, such as a value beside a `token` or `api_key` key,
  is no passage, and an address it holds is never carried over. Nor is a `current` that ends inside an open quoted
  credential (`password='abc…`): the report shows it as `<secret>`, so end it before the key.
- **A tool:** the named tool is in the list at `at`, in the shape the trace writes it (OpenAI's `{type, function}`,
  Anthropic's `input_schema`, MCP's `inputSchema`, or a bare `{name, parameters}`), and `suggested` is its whole
  definition as JSON in that same shape, at most twice the definition plus 2,000 characters. `why` names each rename,
  removal or new parameter. The report shows the tool's name, description and parameters only, before and after, and
  `check` holds `suggested` as the report shows it: decoded, so an escape (`'`, `\/`) hides nothing.
- **An outline** is at most 60 lines and 4,000 characters: for a skill the traces hold only cut off, or a passage past
  the first 20,000 characters.
- **Addresses:** `current` is the trace's own text, so its addresses stand. `suggested` may keep an address the text at
  `at` holds whole, as it stands there, such as the team's own endpoint or a schema's `$schema`: not a host or a
  path cut from a longer one, nor a redirect's target out of another address's query. Any other is NVIDIA's
  documentation or a source of the rulebook, as in every field.
- No personal data, as in every field. Pick passages that name
  no one: `show` masks email addresses, phone numbers, long numbers and credentials, not names or other identifiers (a
  UUID in a file path stays as it is).

Revisions of a travel assistant (synthetic), with the findings they fix:

```yaml
revisions:
  - id: V1
    kind: tool                     # one tool's whole definition, in the shape the trace writes it
    finding: F4
    practices: [TD-01, TD-02]
    at: {trace: trace-02, observation: gen-client-0002, field: input, path: tools, tool: search}
    suggested: |-
      {"type": "function", "function": {"name": "search",
       "description": "Search the café guide. Takes q, the words to look for, and returns text from the guide, as text content blocks. Use it before answering a question about cafés.",
       "parameters": {"type": "object", "properties": {"q": {"type": "string", "description": "The words to look for in the guide, as the user wrote them."}}, "required": ["q"]}}}
    why: Says what search takes and returns, as its calls in the trace show, and when to use it, and describes q (F4; TD-01, TD-02). Nothing is renamed or removed.
  - id: V2
    kind: passage                  # a few lines, copied from show --path
    finding: F5
    practices: [SP-01]
    at: {trace: trace-02, observation: gen-client-0002, field: input, path: messages.0.content}
    current: |-
      NOTE: ANSWER IN ONE LANGUAGE ONLY, ALWAYS.
      NOTE: ANSWER IN ONE LANGUAGE ONLY, ALWAYS.
      NOTE: ANSWER IN ONE LANGUAGE ONLY, ALWAYS.
    suggested: Answer in the language of the user's message, and only in that language.
    why: Says the rule once, in plain words, where the prompt repeats it three times in capitals (F5; SP-01).
  - id: V3
    kind: outline                  # a structure, where a rewrite isn't feasible
    finding: F6
    practices: [SK-07]
    at: {trace: trace-02, observation: gen-client-0002, field: input, path: messages.3.content}
    suggested: |-
      # guide (the skill), in parts the agent loads one at a time
      1. When to use it, in two or three lines
      2. Its steps, one line each
      3. Each long reference in a file of its own, read when a step needs it
    why: The guide skill reaches the model cut short (F6; SK-07); in parts, each part loads whole.
findings:
  - id: F4
    title: The tools say too little
    dimension: tools
    severity: medium
    confidence: confirmed
    practices: [TD-01]
    detail: Each tool's description is one short sentence, and q says nothing of itself.
    evidence:
      - {trace: trace-02, observation: gen-client-0002}
  - id: F5
    title: The system prompt says one rule three times
    dimension: context
    severity: low
    confidence: confirmed
    detail: The same line, in capitals, three times in a row.
    evidence:
      - {trace: trace-02, flag: duplicate-prompt-lines}
  - id: F6
    title: The guide skill loads cut short
    dimension: context
    severity: medium
    confidence: confirmed
    detail: The skill's text ends at a truncation marker.
    evidence:
      - {trace: trace-02, flag: truncated-tool-output}
```

### The agent block

The report's **Inside the agent** section is computed from the digest: one block per agent configuration (traces whose
model calls offer the same tools), with a map of how work moves, the tools by source, the MCP servers, the file system
and shell, the skills and the settings; then every turn as a strip of chips and the turns you pick, step by step. The
`agent` block adds your judgment:

| Field | What it holds |
|---|---|
| `summary` | one paragraph: what the agent is made of and how a turn moves through it |
| `names` | a name per configuration key from the digest (`agent-1`, `agent-2`, …) |
| `servers` | one entry per MCP server in the digest: `name`, `kind`, `role` (one sentence), optional `finding` (a badge on its box) |
| `sources` | moves a tool the rules left in `other` to another source (never to `mcp`): `{make_link: platform}` |
| `sequences` | up to three turns to draw step by step: `{trace, turn, title, note}` |
| `marks` | finding badges on other places: `{shell: F2, files:/large_tool_results: F5}` |
| `notes` | one paragraph each, keyed `tools`, `servers`, `files`, `flows`, `turns`, `skills` or `settings` |
| `unknowns` | what the traces can't show about the agent |
| `hide` | a list of labels from the digest's anatomy that look personal; the report shows each as `{hidden}` wherever it appears as a whole word |

Kinds: `knowledge` (searches or fetches an owned store), `web` (public web search or fetch), `data` (structured queries,
schemas), `documents` (file processing such as OCR or conversion), `actions` (changes something outside), `other`.
Sources: `files`, `shell`, `skills`, `client`, `planning`, `memory`, `subagents`, `platform`, `other`. Places, for
`marks`, are `mcp:<server>`, `files:<folder>` or a source; the digest's anatomy lists them.

The labels in the section come straight from the traces, held to rules: folders as patterns (`{id}`, `{user}`,
`{name}`, file names dropped), script names only inside a `/skills/` folder, setting values only as short tokens. No
rule can tell a person's name from a folder or script name, so read the anatomy's labels in `digest.md` and list any
that look personal under `hide`. `check` refuses a `hide` entry that isn't a label in the digest. Hiding works on whole
words across the whole report, your prose included, so hiding a common word hides it everywhere; `report` refuses a
page that would still show a hidden label.

An `agent` block for a drafting agent (synthetic):

```yaml
agent:
  summary: |
    The agent searches its document store, then drafts in its sandbox: it writes a payload, runs the skill's
    generator with the shell, links the result and shows it to the user.
  names: {agent-1: Memo bot, agent-2: Scan bot}
  servers:
    - {name: kb, kind: knowledge, role: Searches the document store and returns whole documents., finding: F1}
    - {name: web, kind: web, role: Searches the public web.}
    - {name: ocr, kind: documents, role: Reads uploaded scans.}
  sources: {make_link: platform}
  sequences:
    - {trace: agent, turn: 1, title: Drafting a memo, note: The generator runs five times while the payload is fixed.}
  marks: {shell: F2}
  notes:
    flows: A large search result is moved to a file, then read back whole.
    turns: One turn does most of the work; the others are short.
  unknowns:
    - how the MCP servers are connected (the traces name them, nothing more)
  hide: [report-writer]
```

## A complete example (synthetic)

```yaml
title: Travel assistant harness review
level: public
audience: customer
summary:
  - "A turn takes {{aggregate.latency_s.median|s}} at the median; their goal: p95 under 3 s."
  - "Tool results reach the model as escaped JSON: about half of the largest prompt is escape characters."
  - Three small changes in the harness, not the model, cover most of the gap.
harness:
  narrative: |
    A message enters a plan engine that runs a code node, then an agent node. The agent node builds a LangGraph agent
    (its set-up is untraced) and loops: model, tools, model, until the model answers.

    - Middleware runs before the agent and after every model call.
    - The reply goes back through the plan's send step.
  lanes:
    - name: Plan engine
      note: the team's own, Python
      steps:
        - label: Code node
          note: normalises the message
        - label: Agent node
          note: "set-up ~0.8 s, untraced"
          finding: F2
        - label: Send reply
    - name: Agent loop
      note: LangGraph
      loop: true
      steps:
        - label: Model call
          note: vendor/model-x
          finding: F1
        - label: Tools
          note: search, fetch
  components:
    - {name: Plan engine, layer: harness, evidence: "spans execute_plan, execute_code_task"}
    - {name: Agent graph, layer: graph, evidence: "LangGraph metadata (langgraph_step)"}
  unknowns:
    - what the agent node does before the graph starts
findings:
  - id: F1
    title: Tool results reach the model as escaped JSON
    dimension: context
    severity: high
    confidence: confirmed
    detail: |
      The search tool's results are sent as a JSON string of content blocks, with every accented letter written as a
      \\u escape: about {{trace:trace-02.llm_calls[1].composition.escape_overhead|int}} prompt tokens of escapes in one
      call.
    evidence:
      - {trace: trace-02, flag: escaped-tool-results}
      - {trace: trace-02, observation: gen-client-0002, metric: "trace:trace-02.llm_calls[1].escapes"}
  - id: F2
    title: The agent's set-up is untraced
    dimension: observability
    severity: medium
    confidence: confirmed
    detail: "Each turn spends ~0.8 s inside the agent node before its graph starts, with no span to say why."
    evidence:
      - {trace: trace-02, flag: untraced-gap}
recommendations:
  - id: R1
    title: Send tool results as UTF-8 text
    priority: now
    effort: S
    addresses: [F1]
    steps:
      - Decode MCP content blocks to their text before the model call.
      - Serialise anything still JSON with `ensure_ascii=False`.
    expected: "About half fewer prompt tokens on tool-heavy turns; measure prompt tokens per call before and after."
    stack: none
    stack_why: The fix is in the agent's own client code; no NVIDIA product changes how it serializes tool results.
  - id: R2
    title: Trace the agent's set-up, then cache it
    priority: next
    effort: M
    addresses: [F2]
    steps:
      - Wrap the agent's tool and model calls in NeMo Relay's managed calls, and export its OpenTelemetry traces.
      - Add spans for the set-up steps (MCP connections, skills and memory loading) to the same trace.
      - Cache what doesn't change between turns.
    expected: "Most of the untraced ~0.8 s explained, and the cacheable part gone."
    stack:
      - id: nemo-relay
        how: "The untraced ~0.8 s is the gap Relay's observability plugin is for: wrap tool and model calls in its managed calls and it exports OpenTelemetry traces (it integrates with LangGraph). The spans for the set-up itself are the team's own. NVIDIA labels it beta (0.x releases), so pilot it first."
questions:
  - Which client serialises tool results for the model?
```
