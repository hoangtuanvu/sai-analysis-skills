---
name: sai-trace-review
description: Use when someone has trace exports of an AI agent (Langfuse JSON) and wants the agent's harness reconstructed, analysed against cited best practice and given evidence-backed recommendations, or when checking or re-rendering such a review, or when there are far more traces than a review covers (hundreds) and they must be made into masked input for NVIDIA NeMo Compass.
---

# Agent trace review

Turns trace exports of an agent harness into three things:
- a **digest** the engine computes: structure, timing, model calls, prompt composition, the conversation, payload sizes,
  a privacy scan, flags, and the harness checked against a cited best-practice rulebook;
- an **analysis** you write (`analysis.yaml`): the harness reconstructed as lanes, findings with evidence,
  recommendations (each naming the NVIDIA stack that carries its fix, or saying why none does), your judgment of the
  rulebook's other rules, revisions that show a fix beside the text it replaces, and questions;
- a **report** the engine renders from it: `report.html` (and `report.pdf` when Chrome is here), with `summary.md`. No
  scripts; every number comes from the digest.

The analysis format is `references/analysis.md`. What to look for is `references/checklist.md`.

## Rules (non-negotiable)

- **Traces hold your users' words.** Read them only through the engine: `digest.md` for the whole, and `show` for one
  observation at a time, which masks what it prints. Never open, copy, move or edit a raw trace file.
- **A review stays out of git.** Its folder holds the digest, your analysis and the report, and all of them quote the
  traces. Keep it outside the repository, or in a git-ignored folder such as `trace-reviews/`. Commit nothing from it.
- **You write one file: `analysis.yaml`** in the review folder. The engine writes everything else there.
- **Numbers come from the digest.** A measured number in your text is a `{{metric|format}}` placeholder. An estimate
  starts with `~` or "about". A goal is attributed ("their goal: …"). `digest.json` holds every number by the path a
  placeholder names; `references/analysis.md` lists the common ones.
- **No personal data.** Say "the user". Never quote names, email addresses, phone numbers, IDs or links from the traces.
  `check` blocks the shaped ones; names are yours to keep out (the agent block's `hide`). A revision's `current` (step
  7) is the one place you quote a trace: exactly as `show` prints it, masked, from a passage that names no one.
- **Public material only.** Write `level: public` and `audience: customer`: `check` holds every review here to them, so
  a report can travel beyond the team that wrote it. A report holds your own trace material, public NVIDIA pointers and
  the rulebook's public sources, nothing else. Never claim what NVIDIA's documentation, the rulebook or the stack
  catalog's sources don't say: say what you would check instead.
- **Web addresses.** Every address you write, in any field and any form (a markdown link, `<https://…>`, a bare
  `https://…` or `www.…`), is NVIDIA's documentation over https (the doc sites, or NVIDIA's organizations on GitHub) or
  exactly one of the source URLs of the rulebook this review's digest keeps (`practices` prints them). `check` refuses
  any other, and `report` refuses a report or summary that would show or link one. The report renders only
  `[text](https://…)` as a link. An endpoint goes without its scheme (`localhost:8000/v1`). A revision (step 7) is the
  one exception: its `current` is the trace's own text, and its `suggested` may keep an address that text holds, as it
  stands.
- **Citing the rulebook:** when you cite a rule's source, say no more than the rule's `practice` line says.
- **Whose work:** recommendations centre on the application: inference and serving, RAG and agents, speech, vision,
  document AI, deployment. Data and model work (pretraining, continued pretraining, data curation, fine-tuning) is a
  handoff to whoever owns it, named as a team or a role, never a person.
- **Never send anything.** The report carries what the traces hold: share it only as you would share the traces.

## The commands

`<skill>` is the folder that holds this file, such as `.claude/skills/sai-trace-review`. Run them from anywhere:

```bash
uv run --frozen --project <skill>/engine sai-trace <command> …
```

- `digest <trace files…> --out <review> [--trace LABEL …] [--label TEXT]`: the digest of up to 10 traces, written to
  the review folder `<review>` as `digest.md` and `digest.json`, with `review.json`, which names the files and their
  hashes for the other commands. A trace's label is its file's name (`stem`), or `stem#n` where a file holds several,
  so a file whose name holds personal data is refused: rename it. `--label` is one line of plain text, with no address,
  link or HTML tag; the review folder's name follows the same rules, as the summary files carry it, and `report`
  refuses one that doesn't. Optional `--tokenizer auto|o200k|chars`: `auto` uses o200k only if it's already cached, and
  nothing is downloaded unless you ask for `o200k`.
- `show <review> <observation id or a 6+ character prefix> [--trace LABEL] [--field input|output|metadata|raw] [--path messages.3.content] [--max 4000]`:
  one observation's field, masked and cut. Where an id is in more than one of the review's traces, `show` refuses and
  names them: give `--trace` with the label digest.md writes.
- `check <review>`: errors block the report; read every warning.
- `report <review> [--pdf]`: runs `check` first, then writes `report.html` and `summary.md` (and `report.pdf` with
  Chrome; `SAI_CHROME` names Chrome where it isn't found).
- `practices --judgment --review <review>`: the rulebook's rules you judge, as this review's digest keeps them: each with
  its sources (publisher, title and URL), how to judge it, and the candidates the digest lists for it (`--surface TD`
  for one surface).
- `stacks [--problem <words>]`: the NVIDIA stack catalog every recommendation is weighed against (step 6).
- `compass-input <trace files…> --out <bundle> --endpoint-cleared [--trace LABEL …] [--exclude LABEL …] [--ethos FILE] [--hide NAME …] [--hide-file FILE] [--check]`:
  for many traces, past a review's 10 (step 11): the same exports as masked input for NVIDIA NeMo Compass, written to a
  new folder as `traces.jsonl`, `compass.yaml` and `manifest.json` (and `ETHOS.md` with `--ethos`). It builds only with
  `--endpoint-cleared`, the user's word that the endpoint Compass will run against is cleared for these traces unmasked
  (step 11). `--check` has Compass's own loaders read it.

A trace file that changes after `digest` is refused by `show`, `check` and `report`: digest again into a new folder.
The first `uv run` sets up the engine's environment (Python 3.11 or later, Jinja2 and PyYAML) in `<skill>/engine/.venv`:
it needs the network once. `--frozen` keeps the engine's `uv.lock` as it ships.

## 0. Say it once

Before reading any trace: "To review these traces I'll read their content here in <current assistant>. That includes
what your users typed and what your agent stored about them. Only continue if your organisation's policy allows this
material to be used with <current assistant>." Continue only on the user's yes; a request to analyse the files counts.

## 1. Scope

- Find the trace files and note their absolute paths. A Langfuse export holds one trace or a list of them.
- Learn what the agent is for and what its team wants from it: a latency goal, a quality goal, a cost limit. Ask when
  the request doesn't say, or list them as questions where you can't ask: findings tie to these goals, and the report
  attributes them.
- Pick a new review folder, such as `trace-reviews/<YYYY-MM-DD>-<label>/`, git-ignored.
- A review covers at most 10 traces. Where the files hold more, `digest` refuses and lists each trace with its start,
  duration, model calls and observations at level ERROR and WARNING: pick up to 10 with `--trace`, typical turns, the
  slow ones and the failed ones.

## 2. Digest

Run `digest`, then read `digest.md` in full: it's masked, about 150 lines a trace. Note each flag and its evidence ids.
A context row marked `~` is an estimate (the call's recorded input doesn't explain its measured prompt): a number from
it is an estimate in your text too, written "about {{…}}", never as measured.

## 3. Judge the harness against the rulebook

The digest's **Best practice checks** hold the agent's harness up to a cited rulebook. The engine measured the rules it
can; the rest, under **Judgment rules for the run**, are yours to judge.

1. Run `practices --judgment --review <review>`. It lists each rule you judge from the rulebook this review's digest
   keeps, the version `check` holds you to: its sources, its `how to judge` line (where a trace shows it), and the
   candidates the engine found for it, or that no trace shows its platform. A rule with neither is one the engine has
   no search for: judge it from its how-to-judge line.
2. Judge each judgment and both rule with `show`, starting from its how-to-judge line and its candidates. A candidate is
   a place to look, never a gap by itself. A rule is `gap` or `met` only for what you saw in the traces, and `not-seen`
   when they don't hold what it needs. A rule no trace's platform shows ("not in these traces"), or that the traces
   never show ("not visible in traces"), needs no entry: it is not seen, and `check` refuses a gap or a met for it.
3. Write the `practices` block (`references/analysis.md`), which the analysis needs whenever the digest lists judgment
   rules: an entry for every judgment rule the traces can show, with its status, and a note where it helps. A both rule
   needs no entry, as the engine measured it: add one only for a gap the engine missed, with its evidence, or a note.
   - **Every gap needs evidence**, in the form a finding's takes.
   - **Every not-seen needs a note saying what the traces lack** (no turn long enough to need notes, say): the report
     lists the rule under "What the traces can't show" with your note as its reason.
   - `check` refuses a block that leaves one out, or a not-seen without its note.
   - **You may not overturn the engine's measured status.** A mechanical rule takes a `note` only (why a long
     description is right here, say): never a status of yours, nor evidence. On a both rule, your status joins the
     engine's: a gap from either is a gap.
4. Raise the gaps that matter for this agent as findings that cite their rules (`practices: [TD-01]`), in step 5.
5. Turn the not-seen rules that matter for this agent into `questions`: each one's note says what to ask for.

## 4. Reconstruct the harness

Use the span tree, the messages and tools of the model calls, and the prompt anatomy. Read what you need with `show`:
the plan's definition in the harness spans' input, the agent node's configuration, the system prompt
(`--path messages.0.content`), a tool call's arguments and its result.

Then write:
- **Lanes**, from the entry point to the reply. Each lane gets a `name` and a short `note` (what runs it); mark the agent
  loop `loop: true`. Cover the harness's own steps (plan, code, send and end nodes), the agent's set-up with its
  untraced gap, the agent loop (hooks, the model, tools) and delivery.
- **Components**, with their layer and the evidence that shows each one. Name a framework only as the trace shows it
  (metadata versions, middleware names, tool names); otherwise write "likely" and say why.
- **The prompt**: system-prompt sections, tool schemas by server, memory blocks, and how much history each turn replays.
- **Unknowns**: what the traces can't show, such as what an untraced gap does, the client, the model server, or other
  traffic.

Then the **agent's anatomy** (the report's Inside the agent section; the `agent` block in `references/analysis.md`):
- Read `digest.md`'s **Agent configurations** and each trace's **Agent anatomy**: tools by source, MCP servers with
  their tools and parameters, folders, the shell's programs and scripts, skills, settings, hooks, and every turn as
  `tool→place` steps. `show` a server's tool schemas or a step when you need more.
- Label each MCP server with a `kind` and a one-sentence `role`, from its tools and descriptions. Name each
  configuration when the review holds more than one. Move tools the rules left in `other` with `sources`.
- Pick up to three turns for `sequences`: a typical one, a long one, one that failed.
- Put finding badges on the places your findings are about: a server's `finding`, or `marks`.
- Read every anatomy label for anything personal (a person's name in a folder, script, skill or setting) and list it
  under `hide`.
- Write `notes` and `unknowns` for the agent: what to look at, and what the traces can't show (how servers are
  connected, what a tool does inside).

## 5. Analyse

Go through `references/checklist.md` dimension by dimension.
- **Verify each flag** with `show`. If it's confirmed, it becomes a finding that cites it; if it isn't a problem, say so
  where it matters (`check` warns about high flags no finding cites).
- **The rulebook's gaps that matter** (step 3) become findings too, each citing its rules. The checklist says which
  dimension each surface feeds; a gap and a flag that show one thing make one finding.
- **Add judgment findings** the flags can't see: a wrong tool choice the user complained about, an answer that
  contradicts its sources, a value the user gave that the agent changed, a reply carrying the model's working notes, an
  error the user had to retry.
- **Give each finding** evidence (a trace with an observation, a flag or a metric), a severity, a confidence (confirmed,
  likely or hypothesis) and a detail a busy engineer can act on. Tie findings to the team's goals, attributed.

## 6. Recommend

Each recommendation addresses findings, says what to change in steps, when (now, next, later), the effort (S, M, L), and
the expected effect with the digest's numbers as the baseline. Fix closest to the cause: a serialisation bug before a
bigger model, a deterministic step before a prompt instruction. A recommendation that follows a rule may cite it
(`practices`). Then weigh NVIDIA's stack for it: every recommendation names the stack that carries its fix, or says why
none does (`references/analysis.md`).

- **Look the catalog up for every recommendation.** `stacks --problem <words>` prints the NVIDIA stack catalog's entries
  that fit your words, each with what it is, its maturity and owner, the problems it fits and the **signal** in a trace
  that points to each, how it helps, what it doesn't fit and its sources. Use one to three plain words for the need,
  such as "latency", "cache", "retrieval" or "guardrails": every word has to be somewhere in an entry, so more words find
  fewer. `stacks` alone lists every entry, which is long: look up what you need. The checklist says which words each
  kind of finding starts from.
- **Name a stack only where the trace shows the need.** A signal is our own heuristic over the digest, not NVIDIA's
  words: judge it against this trace's numbers and spans, and name the stack only where they show the need it
  describes. Then write the steps around it, with the stack's own configuration or feature in them, not beside them. A
  recommendation names one or two stacks, each with a `how` of at most 300 characters.
- **Otherwise `stack: none`, with a `stack_why`:** one line saying why no NVIDIA stack fits: the fix is in the agent's
  own prompt, tools or code, or the traces don't show the need. A `none` is as good an answer as a stack: one forced
  where none fits reads as an advertisement and costs the review its credibility. `check` can't judge whether the trace
  shows the need: it holds the ids, the shape and the words, and the report shows each `how` to the reader.
- **Prefer a GA entry** where one fits as well as an `unlabeled`, early-access, preview or beta one. The report labels an
  early-access, preview or beta entry, but shows no label for an `unlabeled` one, which then reads like a GA one. So a
  recommendation of an entry that isn't GA names its maturity in its `how`: its label, or for an `unlabeled` entry its
  version or that it is pre-1.0, where the catalog's sources show that (`stacks` prints it: NeMo Fabric's `not_for` gives
  its latest release, v0.7.0), and otherwise that the catalog gives it no maturity label. Never name a `deprecated` entry
  either. A retired stack is never recommended: `check` refuses it and names what replaces it, or says that NVIDIA names
  no replacement.
- **A `data-model` stack is a handoff** to whoever owns your models and data, named as a team or a role: never the
  reader's own action.
- **Promote by being specific.** Say the trace's number (as a placeholder), the stack's documented feature and the
  expected effect on that number. Claim nothing the catalog's sources don't say: no version, speedup or feature the
  entry doesn't give. `check` holds each id to the catalog snapshot this review's digest keeps, while `stacks` prints
  the catalog as it is now, so an id `check` refuses as unknown is one the snapshot predates: name another, or `none`.
- **NVIDIA pointers** (`nvidia`) are links to NVIDIA's documentation, `{url, title, why}`. Give one only where it fits a
  finding, with one sentence on why.

## 7. Show the fixes: revisions

Where a finding's fix is a change to the harness's own text, show it: a `revisions` block (`references/analysis.md`)
with at most 8 revisions, each for one finding. The report shows each beside the exact text it would replace, with the
changed lines marked. Write only what is feasible, where seeing the fix helps most; a finding without one is fine.

- **Pick the kind.** A `tool` revision rewrites one tool's whole definition: prefer a thin one a finding points at. A
  `passage` rewrites a few lines (at most 40) of a system prompt or a message, a tool result included, within the first
  20,000 characters of their text. An `outline` gives a structure instead: for a skill the traces hold only cut off, or
  a passage past that reach.
- **Copy `current`, never retype it.** `at` is where the text is: the trace's label and the observation's full id as
  digest.md writes them, the field, and the path you read it at with `show --path`. Copy `current` from what `show`
  prints, masked values included; `show` prints 4,000 characters unless `--max` says more, and `--max 20000` reaches as
  far as a passage may go. `check` refuses a `current` that isn't there word for word, or that runs past the first
  20,000 characters.
- **Claim no more than the finding.** No behavior, API or parameter the traces don't show. `why` names the finding and
  the rules it applies, and states any rename, removal or new parameter: `check` refuses a tool revision whose `why`
  leaves one out.
- **What a tool revision shows.** The report shows a tool's name, description and parameters only, before and after:
  its other keys (a token, headers, an endpoint) never appear. `check` holds `suggested` as the report shows it,
  decoded, so a JSON escape hides nothing.
- **Addresses.** Keep the team's own addresses only whole, as they stand in the text at `at`. Add none that isn't
  NVIDIA's documentation or a rulebook source.
- **Hidden labels.** Where `suggested` or `why` names a label you list under `agent.hide`, write it exactly as the trace
  writes it: the report hides a label only as written, as a whole word, case and all.

## 8. Suggest

Up to 20 `suggestions` (`references/analysis.md`): follow-up actions for the team, each following from findings or
recommendations. An owner is a team or a role, never a person. Where a recommendation names a stack, an action to try it
(a serving test on your own cluster, say) is worth suggesting; a `data-model` stack is a suggestion for whoever owns
your models and data. summary.md lists the suggestions.

## 9. Write, check, report

1. Write `analysis.yaml` in the review folder.
2. Run `check` until it reports 0 errors. Fix or consciously accept each warning: unmarked numbers, findings no
   recommendation addresses, uncited high flags, MCP servers with no kind or role.
3. Run `report <review> --pdf`. Without Chrome there is no PDF; say so. Run `report` last: an `analysis.yaml` changed
   after it matches neither the report nor the summary.

## 10. Hand off

Give the user:
- the three to five findings that matter most;
- the NVIDIA stacks you recommend, or that none fit;
- the paths of `report.html` (and `report.pdf`) and `summary.md`: you can't open a browser for them;
- what the traces couldn't show, and the questions worth asking.

## 11. Many traces: NeMo Compass

A review covers at most 10 traces. When the exports hold far more, and the question is which problems come back across
hundreds of traces, NVIDIA NeMo Compass (0.2.2, a research preview) reads them together: recurring tool errors, cost
patterns and where the agent departs from its own ETHOS document. A review is still how you look at one trace in depth,
so use Compass's insights to choose the traces you digest. `compass-input` makes the same Langfuse exports into Compass's
input, masked. **You prepare the bundle; the user runs Compass.**

```bash
uv run --frozen --project <skill>/engine sai-trace compass-input <trace files…> --out <bundle> --endpoint-cleared \
  [--trace LABEL …] [--exclude LABEL …] [--ethos FILE] [--hide NAME …] [--hide-file FILE] [--check]
```

- **The control is the endpoint; masking is not the control.** Compass sends the traces to the model it is configured
  with, and a bundle is masked only as far as the engine can recognise what it holds, so what masking misses goes to
  that model with the rest. Before you build a bundle, ask the user which model and endpoint Compass will run against
  and whether their organisation has cleared that endpoint for these traces unmasked (a model they host themselves, for
  example). Add `--endpoint-cleared` only on their yes: without it the command refuses (exit 2) and writes nothing.
  Masking is a second line of defence for what that clearance does not already cover; say so, and do not offer it as a
  reason to use an endpoint that is not cleared.
- **The bundle** goes into a new or empty folder git wouldn't track (outside the repository, or git-ignored such as
  `compass-bundles/`), after every check has passed: `traces.jsonl` (one masked trace a line, with the fields Compass's
  loader needs filled in), `compass.yaml` (`trace.max_traces` is the number of conversations, or Compass would drop the
  oldest; traces that share a sessionId are one conversation to it), `manifest.json` (the sources by number, each with
  a hash of its name, `name_sha256`, and of its content, never a file's name; the counts; what was completed, masked and
  cleared; and an index from each trace's id to its file and its place in it) and, with `--ethos`, the ETHOS file as
  `ETHOS.md`, masked. `--trace` picks traces by label as `digest` does, with no limit of 10, and `--exclude` leaves some out. A file may be a JSON export
  or a `.jsonl` one (a trace a line); `digest` reads only JSON.
- **What is masked.** Masking finds shapes, not meaning: the bundle is only as clean as what the engine can recognise. It
  recognises, in every string and key of a trace (inside JSON stored in a string too, however deep, and written the ways
  people write it: with any one to three marks between the groups of a number, with invisible characters in it,
  percent-encoded, as an HTML entity, `[at]`, in base64 text): email addresses; phone, citizen ID, tax, card and account
  numbers (a phone number said in words too); credentials (vendor tokens, `Authorization` and `x-api-key` headers, a
  URL's password, `?token=` parameters, `NAME=value` lines, a command's `--password`, a tag, a table cell or a SQL
  statement beside a word for a secret, a long random token, and any value beside a key that says token, secret,
  password, key, auth, cookie or session); a Vietnamese licence plate, a passport number, IP and MAC addresses, a pair of
  coordinates, a date of birth or an address after its label; a value beside a key that names personal data (`name`,
  `customer_name`, `address`, `dob`, `phone`, `cccd`, `passport`: whatever it looks like); media (a data URI or a long
  base64 run becomes a placeholder that carries the payload's hash, and a file's name a token that keeps its extension). User and session ids become keyed pseudonyms (the
  key is made for the bundle and never stored) and are replaced wherever else they appear in the traces. By field, ids,
  times, numbers that are measures, tool schemas and roles stay as they are, so Compass can still read the trace; the
  values in a tool's arguments get tokens that don't read as placeholders. **A name can't be found by its shape: only the
  names you list are masked.** List the names that appear (ask the user: you can't read hundreds of traces; their
  customers, their staff, their company), and prefer `--hide-file FILE` (one a line, kept outside the bundle and the
  repository) to `--hide NAME`, which stays in the shell's history and the process list. A listed name is masked as a
  whole word, in any case, with or without accents, as a handle too (`nguyen_van_binh`), wherever a string is. Give full
  names: a short one masks every word it spells. Free text can still hold names you did not list, places, companies and
  facts that identify someone: the bundle is not anonymous.
- **What masking does not cover.** Passwords and keys written in prose, command-line flags, XML, CSV or SQL, or after
  words it does not know (some forms of each are recognised, a form it was not written for is not: `login admin / secret`);
  licence plates, addresses and dates of birth that no label or known form introduces (a postal address with no
  `address:` in front of it, a birthday written as a sentence); numbers with letters or markup between their digits
  (`0912x345x678`, `0912<b>345</b>678`, the letter O for 0); payloads encoded in anything but base64 text (hex, reversed,
  ciphered); hashes and other hex strings, which an id, a hash and a key all look like (so a 40-character hex token with no
  label is left, and so is an IBAN that starts with letters a to f and has no spaces); an address built into another
  address or written with letters between its parts; a number beside a key that names a measure (a phone number stored
  under `size`); names you did not list, or wrote in a form you did not list (a surname alone, reversed, abbreviated, as a
  possessive, with look-alike letters, encoded); places, companies and facts that identify someone; and anything whose
  meaning, not its shape, makes it personal. The gate refuses some of these where it can see them (an address with spaces
  around its `@`, a long token no one would type); it cannot see the rest. Tell the user this when you hand the bundle
  over.
- **The gate.** Before anything is written, a second reader that shares no code with the masker reads the exact text of
  every file (the traces, `ETHOS.md`, `manifest.json` and `compass.yaml`) by a coarser spec of its own and refuses the
  bundle, exit 2, if it still finds an address, a number, a credential, media, a name you listed or a user or session id.
  It refuses what it can see, and nothing else. The message names the kind and the field, never a value. Say so to the
  user, list every trace it refused (the message does), leave them out with `--exclude LABEL` and report them: it is a
  fault of the masker. A bundle that passes is not proof
  that no personal data is left.
- **`code_base`** is a Compass setting, not an option here, and compass-input never sets it: Compass reads the files of
  that folder unmasked (it skips only `.env`, `.pem` and `.key` files and ignores `.gitignore`) and may send parts of
  them to the model, so the raw export, a `--hide-file` or any data inside it would be readable. If the user sets it, it
  holds no data.
- **`--check`** has Compass's own loaders read the bundle in an isolated environment and holds what they read to the
  manifest: a throwaway `uv venv` (Python 3.12) with the hash-pinned packages of `compass_requirements.txt` (`uv pip
  install --require-hashes`: a package whose hash isn't pinned is refused), a minimal environment (no key, token or
  endpoint of the user's reaches it) and the config made again from the manifest. It never runs the bundle's
  `compass.yaml`, and refuses it (exit 2, naming the settings that differ) if it differs from the generated one in anything
  but `model` and `api_base`: check before you add a `code_base` or anything else. It needs uv, and the network the first
  time, and takes about a minute. It exits 1 where Compass reads a different number of conversations than the manifest
  says or can't read the bundle, and warns where sessions merge, across files too. It exits 2 where it can't run (no uv,
  or no network and no uv cache: it tries `--offline` too; or a package whose hash isn't the lock's) and where the
  validator crashed: say that to the user and give the bundle unchecked. `compass-input --check --out <bundle>` checks a
  bundle already made.

**The privacy rule.** Compass sends the trace text, and `ETHOS.md`, to the model it is configured with and does no
redaction of its own; masking finds shapes, not meaning.
- The user chooses where it goes, and it must be an endpoint their organisation has cleared for these traces unmasked
  (the control; masking is the second line). `compass.yaml` names a `model` and an `api_base` that are placeholders failing closed
  (`.invalid` never resolves), so an `OPENAI_API_KEY` in the shell can't send the data to a default endpoint: the user
  replaces both, and sets `COMPASS_API_KEY`, for an endpoint their organisation's policy allows for this data (`COMPASS_MODEL`
  and `COMPASS_API_BASE` come second to the YAML). Ask which, and say before they run Compass that the masked traces and
  the ETHOS file go there; continue only on their yes (the consent of step 0, for that endpoint).
- Use the masked bundle only. Read `manifest.json` and the command's output, never `traces.jsonl`, and never a raw trace
  file.
- Never run `compass` yourself, and never point it at an endpoint of your own or one the user hasn't named: Compass falls
  back to `OPENAI_API_BASE`, `OPENAI_API_KEY` and `ANTHROPIC_API_KEY`, and reads a `.env` file, so set none of them for it.
- Compass can also export what it does, model calls included, to LangSmith when `COMPASS_TELEMETRY_LANGSMITH_API_KEY` is
  set, and its user-sentiment signal (off in `compass.yaml`) sends the users' messages to an embedding endpoint. Tell the
  user to leave the telemetry variable unset unless that destination is allowed too, and to turn sentiment on only for an
  endpoint their policy allows.

**Hand off** the bundle's path, the counts from `manifest.json`, the warnings, and the command for the user to run:
`cd <bundle> && compass --config compass.yaml`. Compass's `insights.yml` cites trace ids; the manifest's `index` maps
each to its file (the number in `sources`: the files in the order given, folders in name order) and its place `n` in it,
which is the label `digest --trace` takes (the file's stem, or `stem#n`), for up to 10 traces to review in depth (JSON
exports only).

## Revising a review

To change a review (the user's correction, a finding you read better), edit its `analysis.yaml`, then run `check` and
`report` again. Never digest into a folder that holds an analysis: `digest` refuses, because the analysis was written
against that folder's digest. To review other traces, or the same agent after a change, digest into a new folder.
