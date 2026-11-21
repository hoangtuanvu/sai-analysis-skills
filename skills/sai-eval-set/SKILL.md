---
name: sai-eval-set
description: Use when you need an evaluation set for your AI agent, from its Langfuse trace exports, an existing question set or both, with your experts' labels behind every case that gates a release.
---

# Prepare an evaluation set

You prepare the data an agent is evaluated on, with your team's sources and experts.
- **The engine** (`sai-evalset`) does the mechanical work. It reads the sources, masks what is personal, keeps the
  candidates, compiles your drafts, checks them and writes a card.
- **You** write three files:
  - `plan.yaml`: what the set must cover (references/plan.md);
  - `privacy.yaml`: the names you saw, which the engine then masks;
  - `cases/*.yaml`: your case drafts (references/cases.md).

The domain's own rules are in references/packs/vn-legal.md. Every number the card shows comes from the engine.

## Rules (non-negotiable)

- **Users' and experts' words reach you only through the engine.**
  - Read trace exports and question sets only through mine.md, import.md, `list` and `show`.
  - Never open, copy or edit them, or anything under candidates/ or build/.
  - The team's inputs (the status table, corpus map and named lists in inputs/) hold no one's words: read those as
    they are.
- **Your files only.** Write plan.yaml, privacy.yaml and cases/*.yaml, and nothing else in the set.
- **Your values are drafts.** Only an expert's signature makes a case count toward the gate. Never present a draft as
  labelled.
- **No personal data.**
  - Write "the user", and parties as ông A, bà B, công ty X.
  - A candidate the engine didn't mark clean is never used word for word: write the question yourself.
  - Add every name you see to privacy.yaml.
  - If `show` prints personal data the engine didn't mask, copy it nowhere else. Add it to privacy.yaml, run `mine`
    and `import` again (a changed privacy.yaml makes them read every source again), and tell the user.
- **Never send anything anywhere.** Uploading results is the user's step.
- **The set stays out of git.** `init` refuses a folder git would track.
- **Draws are seeded and recorded.** Never draw again to move a number. A refused draw wrote nothing and isn't a draw.

## The commands

Run each one as `uv run --frozen --project <this skill>/engine sai-evalset <command> …`, written out in full every
time: a shell variable holding that command doesn't split into words in zsh. The first run makes the engine's `.venv`
in the skill's folder.

- `init <set> --pack vn-legal --label <label>`: makes the set's folder with a plan skeleton. It refuses a folder that
  isn't empty or that git would track.
- `inputs <set> <file> --kind status|corpus_map|lists`: adds the team's status table, corpus map or named lists, pinned.
- `mine <set> <exports…> [--max-traces 5,000]`: turns Langfuse exports (.json, or .jsonl streamed) into masked turns
  and sessions, and writes mine.md, counts only.
- `import <set> <file> --columns`, then `--map question=…,answer=…`: imports a question set (CSV, XLSX or JSONL) into
  masked questions, deduplicated after folding, and writes import.md.
- `list <set> [--kind turn|session|question] [--grep words] [--clean] [--sample N]`: one masked line per candidate, 50
  a page.
- `show <set> <id> [--part answer|tool-result:N]`: one candidate, a session's turns, or a built case, masked.
- `sample <set> --cell <target> [--n N]`: case stubs for one of the plan's targets, in a new cases file you own.
- `build <set>`: compiles your drafts into build/set.jsonl, reporting every problem.
- `check <set>`: the gate. It runs every rule, measures coverage against the plan, and lists what is owed.
- `card <set>`: writes the dataset card, card.md and card.json.

Exit codes: 0 done, 1 check found errors, 2 refused (stderr says what to do instead).

## 0. Say it once

Before you read any source, tell the user once: "The sources hold your users' questions and your experts' answers. I
read them only masked, through the engine. The engine sends nothing anywhere, but what it shows me, masked, goes to the
model I run on. Shall I go on?" Continue only on a yes; a request to prepare the set from these files counts as one.

## 1. Scope

- Ask what the set must decide: a release gate, a choice between two models, or a regression check. Ask which users
  and jobs it covers.
- For law, ask the date the law is judged at, and whether each case is judged again as the law changes (`now`) or
  stays at that date (`fixed`).
- Ask who labels: the experts, and an adjudicator, neither of them, who settles their disagreements. Write ids such as
  L1, never names. If no adjudicator is named, the hand-off asks for one.
- Then make the set with `init`, in eval-sets/ or another folder git ignores.

## 2. Sources

- Run `import <set> <file> --columns` on each question set. Ask which column is the question, the answer, the topic,
  who answered and when.
  - Who answered becomes ext-1, ext-2 and so on. They are the source's answerers, not your labellers, and their answers
    stay drafts until an expert signs them.
- Ask for the team's status table of the law's versions, and for any named lists (such as `internal_names`), and add
  them with `inputs`. Without the table, nothing is checked to be in force.

## 3. Mine and import

- Run `mine` on the trace exports, and read mine.md: which tools the agent called, and which turns were kept and why.
  Until plan.yaml is valid, it mines with defaults.
- Run `import --map`, and read import.md.

## 4. The coverage plan

- Fill plan.yaml (references/plan.md), replacing every TODO:
  - the tools as mine.md names them;
  - the domains the questions and turns hold;
  - a target for each kind the set must decide on. Cases of a kind with no target count for nothing, yet they weigh
    on the cluster sizes.
- Find what a search result holds with `show <set> <turn> --part tool-result:1`. Set `evidence.id_pattern` so the
  engine reads ids out of it.
- Run `mine` again: it reads again the exports whose settings changed.
- Run `check`: fix each PLN- problem, and read the sizes it says each target needs.

## 5. Draft cases

- Run `sample --cell <target>` for each target. It draws the target's size.
  - When fewer candidates fit, it refuses and says how many do. Draw those with `--n`.
  - Fill each stub's persona, domain and job, and check every drafted value against its source with `show`.
- Write each question the engine didn't mark clean yourself. Users' words longer than 400 characters are never clean,
  because long personal stories carry what the masker can't find.
- Add the negative cases the pack lists, each with what its row says it needs. A kind the status table can't back is
  owed by the data owner.
- List every name you saw in privacy.yaml.
- Run `build` until it reports no error.

## 6. Check

- Run `check`. Fix every error that isn't COV-below-min, and read every warning.
- COV-below-min stays until the cases have a split and expert labels: check lists what is owed, target by target.

## 7. Card

Run `card`, then read card.md: the gate, the coverage, and what the set holds and where it came from.

## 8. Hand off

Tell the user what is owed, by role:
- **The experts:** labels, starting with the drafts you doubt.
- **The adjudicator:** disagreements. Ask for one if the plan names none.
- **The data owner:** the status table, and exports and questions with message content.
- **The plan's owner:** targets that need more cases.

Then give the paths of check.json and card.md.

## The gate

- `check` reports no error but COV-below-min, and card.md is written.
- The set gates releases only when check reports 0 errors, which needs splits and expert labels.

## Resuming

Run `check`: it lists what is owed, and the files you wrote are where you left them.
