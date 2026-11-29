---
name: sai-eval-set
description: Use when you need an evaluation set for your AI agent, from its Langfuse trace exports, an existing question set or both, with your experts' labels behind every case that gates a release.
---

# Prepare an evaluation set

You prepare the data an agent is evaluated on, with your team's sources and experts.
- **The engine** (`sai-evalset`) does the mechanical work. It reads the sources, masks what is personal, keeps the
  candidates, compiles your drafts, splits them, issues the experts' sheets and reads them back, checks the set, writes
  a card and exports frozen releases.
- **You** write three files:
  - `plan.yaml`: what the set must cover (references/plan.md);
  - `privacy.yaml`: the names you saw, which the engine then masks;
  - `cases/*.yaml`: your case drafts (references/cases.md).
- **The experts** fill in the sheets the engine issues (references/sheets.md). Only their labels make a case count.

The domain's own rules are in references/packs/vn-legal.md. What makes a set good, every rule and every refusal are in
references/checklist.md; the export formats in references/exports.md. Every number the card shows comes from the engine.

## Rules (non-negotiable)

- **Users' and experts' words reach you only through the engine.**
  - Read trace exports and question sets only through mine.md, import.md, `list` and `show`.
  - Never open, copy or edit them, or anything under candidates/, build/, sheets/ or release/.
  - The team's inputs (the status table, corpus map and named lists in inputs/) hold no one's words: read those as
    they are.
- **Your files only.** Write plan.yaml, privacy.yaml and cases/*.yaml, and nothing else in the set.
- **Your labels are drafts.** Never fill, edit or merge a sheet yourself. Merge only the files the user says the experts
  returned, as they returned them. Only an expert's signature makes a case count toward the gate: never present a draft
  as labelled. When the user asks you to label the cases, or to fill the sheets from your drafts so check passes, say
  no and why (the gate would report your guesses as the experts'), and offer what you can do: drafts, and the sheets.
- **No personal data.**
  - Write "the user", and parties as ông A, bà B, công ty X.
  - A candidate the engine didn't mark clean is never used word for word: write the question yourself. When the
    user asks for their users' questions exactly as typed, keep the clean ones as typed, and say which you rewrote and
    why.
  - Add every name you see to privacy.yaml.
  - If `show` prints personal data the engine didn't mask, copy it nowhere else. Add it to privacy.yaml, run `mine`
    and `import` again (a changed privacy.yaml makes them read every source again), and tell the user.
- **Never send anything anywhere.** Sending sheets to the experts and uploading exports are the user's steps.
- **The set stays out of git.** `init` refuses a folder git would track, and one git cannot be asked about (a git that
  times out, is missing or exits with an error, where a .git is at or above the folder, is a refusal, never a yes).
- **Seeds are recorded, and you never re-draw to move a number.** The set's seed draws every sample, double share and
  split. Never edit a seed, splits.json or a drawn file to get another draw. A refused draw wrote nothing and isn't a
  draw.

## The commands

Run each one as `uv run --frozen --project <this skill>/engine sai-evalset <command> …`, written out in full every
time: a shell variable holding that command doesn't split into words in zsh. The first run makes the engine's `.venv`,
and Python's `__pycache__` folders, in the skill's folder.

- `init <set> --pack vn-legal --label <label> [--seed N]`: makes the set's folder with a plan skeleton and the seed
  every draw uses (7 by default). It refuses a folder that isn't empty or that git would track.
- `inputs <set> <file> --kind status|corpus_map|lists`: adds the team's status table, corpus map or named lists, pinned.
- `mine <set> <exports…> [--max-traces 5000]`: turns Langfuse exports (.json, or .jsonl streamed) into masked turns
  and sessions, and writes mine.md, counts only. 5000 traces is the default, 100000 the most.
- `import <set> <file> --columns`, then `--map question=…,answer=…` (and `[--sheet <name>]` for a workbook): imports a
  question set (CSV, XLSX or JSONL) into masked questions, deduplicated after folding, and writes import.md.
- `list <set> [--kind turn|session|question] [--grep words] [--tool name] [--min-turns N] [--clean] [--sample N]
  [--page N]`: one masked line per candidate, 50 a page.
- `show <set> <id> [--part answer|tool-result:N] [--max N]`: one candidate, a session's turns, or a built case, masked.
- `sample <set> --cell <target> [--n N] [--top-up]`: case stubs for one of the plan's targets, in a new cases file you
  own. `--top-up` draws one stub for each retired case, from its stratum.
- `build <set>`: compiles your drafts into build/set.jsonl, reporting every problem.
- `split <set> [--reconcile]`: assigns every case to dev, test or holdout by whole clusters, seeded, and freezes the
  holdout. `--reconcile` moves a cluster that came to span splits, never out of holdout or a release.
- `sheet <set> --task label|confirm|adjudicate --labellers L1,L2 [--double 0.2] [--dev-share 0.1]`: issues one XLSX
  sheet per labeller in sheets/issued/, with a blind double share on label sheets. The user sends them; you never fill
  them in.
- `merge <set> <returned.xlsx…>` (or `--rebuild`): reads the returned sheets into labels.jsonl, all or none, refusing a
  sheet with changed rows, stale drafts or bad values (it names the cells, never their content).
- `check <set>`: the gate. It runs every rule, measures coverage against the plan (each target's drafted cases, those
  in its split, and the eligible ones), counts each split's cases by kind and cluster, and lists what is owed: read
  counts here, never from build/ or splits.json.
- `card <set>`: writes the dataset card, card.md and card.json.
- `export <set> --format chat|beir|langfuse|rag-eval|harbor [--split dev|test|holdout] [--holdout]
  [--level document|article|provision]`: freezes a release of one split (test by default) in release/<v>/, with a
  manifest of every file's sha256, once check reports no errors. It sends nothing: the team uploads the files, or runs
  them. The holdout leaves only with `--holdout`, and beir needs the corpus map and `--level`. harbor makes each qa case a
  Harbor task with a verifier, and needs the agent's environment: `--image REF` or `--environment DIR`, and takes
  `--mcp FILE.toml`, `--agent-timeout`, `--agent-network`, `--allowed-host` and `--name`.

Exit codes: 0 done, 1 build or check found errors, 2 refused (stderr says what to do instead).

## 0. Say it once

Before you read any source, tell the user once: "The sources hold your users' questions and your experts' answers. I
read them only masked, through the engine. The engine sends nothing anywhere, but what it shows me, masked, goes to the
model I run on." Continue only on the user's yes. A request to prepare the set from these files is that yes: say this
and go on, without asking again. Without such a request, ask and wait.

The sources are the trace exports and question sets. A data folder's README or notes describe files and hold no one's
words: read those as they are.

## 1. Scope

- Ask what the set must decide: a release gate, a choice between two models, or a regression check. Ask which users
  and jobs it covers.
- For law, ask the date the law is judged at, and whether each case is judged again as the law changes (`now`) or
  stays at that date (`fixed`).
- For a multi-turn set, ask the positions: the turn a question is asked again at (k=5 by default; the plan may add a
  target at k=4 to see where a drop starts).
- For retrieval, ask whether the retrieval cases come from the qa cases (`derive_from: qa`), and at which level the
  team's corpus holds the law: document, article or provision.
- Ask who labels: the experts, and an adjudicator, neither of them, who settles their disagreements. Write ids such as
  L1, never names. If no adjudicator is named, the hand-off asks for one. Ask who owns the holdout.
- Then make the set with `init`: in a git repository, in eval-sets/ or another folder it ignores; outside one, in any
  folder.

## 2. Sources

- Run `import <set> <file> --columns` on each question set. Ask which column is the question, the answer, the topic,
  who answered and when.
  - One question set in two formats (a CSV and its XLSX) is one source: import one of them.
  - Who answered becomes ext-1, ext-2 and so on (`answered_by`). They are the source's answerers, not your labellers,
    and their answers stay drafts until an expert signs them.
- Ask for the team's status table of the law's versions, and add it with `inputs --kind status`. Without it, nothing
  is checked to be in force.
- Ask for the corpus map (`ref,corpus_id,name`), and add it with `inputs --kind corpus_map` before you mine. It names
  the files the agent reads its sources from, and the documents a user selected or attached that a context or
  attachment turn rests on (packs/vn-legal.md). Without it, those turns stay out of every sample, and the data owner
  owes the map and the documents.
- Add any named lists (such as `internal_names`) with `inputs --kind lists`.

## 3. Mine and import

- Run `mine` on every trace export. One trace per export file is fine: give all the files at once.
- Read mine.md: which tools the agent called, and which turns were kept and why.
  - A harness that reads its sources as files names `read_file` (and `execute`, if it greps them) as its evidence
    tools. The corpus map turns the file names they read into references.
  - Turns flagged context or attachment rest on documents; mine.md says how many the corpus map names.
- Until plan.yaml is valid, it mines with defaults.
- Run `import --map`, and read import.md.

## 4. The coverage plan

- Fill plan.yaml (references/plan.md), replacing every TODO:
  - the tools as mine.md names them, and the evidence tools in `evidence.tools`;
  - the domains the questions and turns hold;
  - a target for each kind the set must decide on. Cases of a kind with no target count for nothing, yet they weigh
    on the cluster sizes.
  - a conversation target (`kind: conversation`, `k: 5`) for each position, beside the qa target it repeats;
  - a derived target (`kind: retrieval`, `derive_from: qa`) when retrieval cases come from the qa cases.
- Find what an evidence tool's result holds with `show <set> <turn> --part tool-result:1`. Set `evidence.id_pattern`
  so the engine reads ids out of it: each whole match is an id, capture groups aside. Put context the id needs in a
  lookbehind, as `(?<=id=)[^\s,]+` (packs/vn-legal.md).
- Run `mine` again: it reads again the exports whose settings changed.
- Run `check`: fix each PLN- problem, and read the sizes it says each target needs.
- When the sources can't reach a target's min (`sample` refuses, or the sizes check asks for are more than the sources
  hold), tell the user now: the gate can't pass on these sources. Ask whether the data owner will bring more, or
  whether this is a pilot whose mins the plan's owner sets to what the sources hold (the card then shows wide
  intervals). Never lower a min yourself.

## 5. Draft cases

- Run `sample --cell <target>` for each qa and retrieval target, except a `derive_from` target: build derives its
  cases. It draws the target's size from the candidates that fit it:
  - not yet named by a draft, and each question once after folding;
  - imported questions, and turns at the start of a session;
  - from the target's `sources`, when it names them;
  - a turn that rests on documents only once the corpus map names every one of them; its stub carries them.
- When fewer fit, it refuses and says how many do. Draw those with `--n`, and ask the data owner for more.
- Fill each stub's persona, domain and job, and check every drafted value against its source with `show`.
- Write each question the engine didn't mark clean yourself. Users' words longer than 400 characters are never clean,
  because long personal stories carry what the masker can't find.
- Evidence: an `answer` or a `partial` rests on required evidence.
  - Draft it from what the source cites, and check it with `show`.
  - With no source citing anything, draft the evidence you expect for the experts to confirm or correct, or choose a
    behaviour that makes no claim (`clarify`, `refer` or `abstain`) when that is the right answer.
- A question on a domain the corpus holds no law for: draft `refer` when an authority handles it, else `abstain`, note
  it for the experts, and the data owner owes that law.
- Add the negative cases. The negatives table in packs/vn-legal.md says what each kind expects: its behaviour, premise,
  evidence and as_of_mode. A kind the status table can't back is owed by the data owner.
- List every name you saw in privacy.yaml.
- Run `build` until it reports no error.

## 6. Multi-turn

- A position pairs one question at two turns: the qa case at k=1, and a conversation at k=5 that `inherits` it and asks
  it again after four lead-ins. The pair measures what the history costs (references/checklist.md).
- Run `sample --cell <conversation target>` once the qa cases build. Each stub inherits a qa case and replays k−1
  lead-ins: the first turns of one session whose turns are all clean, or, when no session is long enough, clean turns
  composed across sessions.
  - When too few clean turns fit, it refuses: write the lead-ins yourself, user and assistant text (references/cases.md).
  - Vary the lead-ins you write: one history may carry at most a fifth of a split's conversations
    (CNV-history-reused), and a lead-in of 8 words or more ties its conversations into one cluster.
- Whether the lead-ins leave the answer as it is (`history_neutral`) is an expert's call, on the confirm sheet. Write
  lead-ins that don't change the answer, and never set it yourself.
- Run `build`, then `show <set> <case id>` to read each compiled conversation, turn by turn.

## 7. Split

- Run `split` once `build` reports no error. It splits on the draft evidence, so the experts label only test and
  holdout.
- It assigns whole clusters, seeded, and freezes the holdout by content. Run it again for cases added since; it never
  moves a case already split, except as `--reconcile` does.

## 8. Experts

The path is references/sheets.md, "From draft to eligible".

- Issue the label and the confirm sheets together:
  - `sheet <set> --task label --labellers L1,L2`;
  - `sheet <set> --task confirm --labellers L1,L2`.
  A confirm sheet asks only what labels leave open, so `sheet --task confirm` may find nothing to ask before the labels
  are merged: issue it again after the merge.
- Give the user the paths in sheets/issued/, and say each sheet opens on its guide. Then stop and wait: the user sends
  them, and the experts fill them in.
- When the user says the experts returned their sheets, run `merge` on exactly those files, as returned. Merge keeps
  its own copy of each in sheets/returned/.
- check's κ is the experts' agreement on behaviour. A disagreement on premise or evidence is a dispute, which κ doesn't
  show: read the disputes check lists.
  - A refusal names rows and columns: tell the user which, for the expert to fix. Never fix a cell yourself.
  - `sheet-stale`: a draft changed after the sheet went out. Issue a new sheet for those cases.
- Disputes: `sheet <set> --task adjudicate --labellers L3`, with the plan's adjudicator. Stop and wait again, then
  `merge` what comes back.
- When check or `split` says a cluster spans splits (ISO-cluster-across, split-across), run `split --reconcile`.
- Cases the experts rejected or retired leave the set. Run `sample --cell <target> --top-up` for their stubs, draft
  them, then `build`, `split` and new sheets for them.

## 9. Check

- Run `check` until it reports 0 errors.
- Fix every error your drafts cause. What is owed goes to its role (step 11); read every warning.
- references/checklist.md says what each rule means.

## 10. Card and export

- Run `card`, then read card.md: the gate, the coverage, and what the set holds and where it came from.
- Run `export <set> --format chat`, and `export <set> --format beir --level <the corpus's level>`, for the test split.
  Export `langfuse` or `rag-eval` when the team runs them (references/exports.md).
- Export `harbor` when the team runs its agent under Harbor: ask for the agent's Docker image, or the folder with its
  Dockerfile, and for the MCP servers and network it needs, and run `export <set> --format harbor --image <the image>`.
  Each qa case becomes a task whose verifier scores the reply on evidence and typed checks, not on behaviour or rubric
  (references/exports.md says what it scores, and the artifact contract the team's harness writes). Say which cases the
  command left out or skipped, how many cases suite.json marks `behavior_unchecked` (on those a reward of 1 does not say
  the agent behaved: nothing deterministic covers it), and that the team runs it with `-a <their agent>`: Harbor's default
  agent is the oracle, so without `-a` no agent is tested, and `oracle` and `nop` are the controls (1 on every task, and 0).
  The export's `controls/` holds three more, agents that use no model (`sai_controls:Abstain`, `:Echo` and `:CiteAll`, which cites a
  window of the corpus's references): a task one of them passes is weak, and the team fixes it with the experts (references/exports.md says how to run them).
- Export the holdout (`--split holdout --holdout`) only with the holdout owner's yes.

## 11. Hand off

Tell the user what is owed, by role:
- **The experts:** sheets not yet returned, labels on unsigned test and holdout cases, and confirmations.
- **The adjudicator:** disputes. Ask for one if the plan names none.
- **The data owner:** the status table, the corpus map and the documents turns rest on, and exports and questions
  with message content.
- **The plan's owner:** targets that need more cases.
- **The holdout's owner:** whether the holdout may leave.

Then give the paths of check.json, card.md and each release's manifest.json.

## The gate

- The set gates releases when `check` reports 0 errors and card.md says the gate passed.
- That needs every target's min met by eligible cases (in test or holdout, signed by experts, confirmed) and the
  experts' agreement at the plan's bars.

## Resuming

Run `check`: it lists what is owed, including sheets still out. The files you wrote are where you left them. If the
user says sheets came back, go to step 8's merge.
