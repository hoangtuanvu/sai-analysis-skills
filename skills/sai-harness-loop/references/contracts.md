# Contracts: the files and formats of a harness-optimization run

`sai-loop` keeps or drops each change to an agent's harness, measured on frozen tasks. This file is its contract: every file
the engine writes or reads, field by field, so that a runner, a person and the skill can rely on it. A test holds each table
to the engine: a field the engine adds or drops fails the suite until this file says so. The rule itself, and the numbers
beside it, are in [keep-rule.md](keep-rule.md).

## Exit codes

A command exits 0 when it did its work, 1 when it found something it reports and no change or verdict followed, and 2 when it
refused or was used wrongly. A refusal writes nothing, and stderr says what to do instead. A bug in the engine exits 2 and
prints the exception's type only, never its message, which might quote a task.

| command | exits |
|---|---|
| `init` | 0 the run was made; 2 refused |
| `verify-frozen` | 0 everything frozen is as it was; 1 something changed, and it is named; 2 refused |
| `card` | 0 the card was written; 2 refused |
| `scan-diff` | 0 clean; 1 findings; 2 refused |
| `compare` | 0 KEEP or DROP; 1 INCOMPLETE or NO DECISION, which are no verdict; 2 refused |
| `controls` | 0 the controls were recorded and the suite is not gameable; 1 they were recorded and the suite is gameable; 2 refused, and nothing was recorded |
| `controls-env` | 0 the verified copy of the controls' code was made; 2 refused (a frozen file changed, the controls' files are not what the frozen suite names, or the folder is not new), and nothing was made |
| `log` | 0 the note was added; 2 refused |
| `status` | 0: STOP is a line of its output, not an exit code; 2 refused: not a run, or the tasks folder or suite file it counts the judged tasks from is gone (`frozen-changed`; `verify-frozen` names what changed) |
| `accept` | 0 the round was closed; 2 refused |
| `holdout` | 0 the read was recorded; 2 refused |
| `rescope` | 0 the scope, the surfaces or the gain level changed and the rules are sealed again; 2 refused |
| `summarize` | 0 the summary was written; 2 refused |
| `final` | 0 the holdout report was written; 2 refused (an incomplete measurement is refused, and spends nothing) |
| `traces` | 0 the Compass input was written (warnings on stderr); 2 refused, and a refusal writes nothing |
| `brief` | 0 the experimenter's folder was made; 2 refused, and a refusal leaves nothing |

## A run's folder

```
<run>/
  rules.yaml                         what the run fixed before round 0
  LOG.md                             the run's memory, one line a step
  frozen/                            what was sealed: rules.json and rules-history.jsonl, and the manifests the hashes were taken of (tasks-<split>.tsv, agent.tsv, round-N-agent.tsv); rescope.pending.json only while a rescope is under way, or stopped part-way
  round-0/                           rounds are numbered from 0; round 0 starts from the baseline agent
    agent/                           the agent under study in this round
    candidates/<name>/card.yaml      a candidate's pre-registration
    candidates/<name>/agent/         its copy of the agent: the only place it is edited
    candidates/<name>/scan.json      what scan-diff found
    compare-<name>.json, .md         the keep rule's result
    decision.json                    closes the round
  round-1/agent/                     carried on by accept; the last accept leaves the final agent in round-<rounds>/agent/
  holdout.json                       the holdout's reads
  controls.json                      the five controls and whether they make the suite gameable (controls-N.json: the earlier records)
  ledger.jsonl                       what the engine vouches for: the summaries it wrote, the controls, the compares and the decisions, chained
```

The run's folder must be new or empty and out of git (it holds the agent's prompts and notes on its failures), and outside
every frozen folder. The check fails closed: where a `.git` is at or above the folder and git can't answer, `init` refuses. A round is closed by its `decision.json` and is never reopened: a closed round takes no more cards,
scans or compares.

## suite.json

The suite is the list the tasks were exported with, schema `sai-loop/suite/1` (the engine does not require the schema: it
needs a JSON object and nothing else). It hashes the file, which freezes it, and reads the ids in it. The Harbor export writes a
suite.json for each split it exports, so a run made of three exports has three: `init` takes `--suite` once for each file (a
file given twice is refused), freezes every one, and reads the ids, the names and the `behavior_unchecked` flags of all of them,
which is how the flags of the holdout's suite reach the holdout's report. The split of a task is the tasks folder it is in, never
a field of a suite.

```json
{
  "schema": "sai-loop/suite/1",
  "name": "synthetic-helpdesk",
  "tasks": [
    {"id": "dev-001", "case_id": "case-dev-001", "split": "dev"},
    {"id": "test-001", "case_id": "case-test-001", "split": "test"}
  ]
}
```

Ids are read from `tasks` and `cases` (a list of ids; a list of objects holding `id`, `task`, `task_id`, `task_dir`,
`task_name`, `case` or `case_id`; or an object keyed by id) and from `splits` (a split's name and the list of its ids): all the
names one case holds are names for the same task, which is how `summarize` finds a trial's task. The Harbor export writes
`sai-evalset/harbor-suite/1`, whose cases are read the same way, and a case there may carry `behavior_unchecked: true`: its
expected behaviour (abstain, clarify, refuse, refer) has no typed check, so a confident wrong reply passes it. Such a task is
**unjudged**: compare leaves it out of every count of the verdict and says `unjudged: N tasks; read their replies`
(keep-rule.md). Only a true flag counts. A Harbor export's suite also holds `split` and a `controls` entry (`folder`, `agents`, `citations`, `module_sha256` and
`pool_sha256`: the controls' folder beside the suite, and the sha256 of the two files in it), which `controls-env` reads from the test split's suite.
Anything else in the file is hashed and not read.

## The tasks folders

Each split's folder holds one folder per task, directly inside it, in the layout Harbor reads: a folder with an
`instruction.md` is a task, and its id is the folder's name. A task is in one split only.

The engine reads two files of a task: `instruction.md`, and `tests/expected.json` (any JSON: it takes the strings among its
values, never its keys). Everything else in the folder (`task.toml`, the verifier, the environment, the solution) is hashed
and frozen, and never read.

`init` refuses a folder with no task, an `expected.json` that is not JSON, folders that are the same or lie inside one
another, and a task that is in two splits. The engine reads the folders where they are, so they must stay where they were
when the run began.

## Hashes and what is frozen

- A file's hash is its sha256. A folder's **tree hash** is the sha256 of its manifest: one line `relpath<TAB>sha256` for every
  file under it, sorted by relpath (UTF-8, NFC-normalised), each line ending in a newline. Everything is hashed but `.DS_Store`:
  `__pycache__`, `.git` and `*.pyc` are part of a folder, since a compiled verifier replaced in a task's folder is a change; a symlink
  is hashed by its target's text and never followed; modes and times are not hashed. A name with a control character (a tab, a line
  break, anything of Unicode's C categories) is refused (`path-control`): it could write a line of the manifest of its own, and
  make two different folders hash alike. A file or a folder the run has no permission to read is refused as well
  (`unreadable`): a walk would skip a folder it can't list, and the hash of the rest would pass for the whole.
- The manifest is the hash's preimage. `init` keeps each in `frozen/`, so `verify-frozen` can name the files that changed,
  and never shows their content.
- **Frozen at init:** each suite file, each split's tasks folder, the ETHOS file, `rules.yaml` whole, and the baseline agent,
  whose copy `round-0/agent/` is what the run uses (the original folder may move on). **Frozen by accept:** the agent it carries into
  round N+1. `init` refuses an agent folder or a tasks folder that holds a symlink (what is behind a link can change without the hash
  noticing), `scan-diff` reports one a candidate adds, and `accept` never carries one on.
- `scan-diff`, `compare`, `accept` and `holdout` check what is frozen first, and refuse where anything changed: nothing
  measured after a change to a task, a verifier, the suite or the ethos can be trusted.

## rules.yaml

Schema `sai-loop/rules/1`. The engine writes it once, at `init`, and it is never edited by hand: the rules are fixed
before round 0. `init` seals every field (`schema`, `created`, `engine`, `suite`, `ethos`, `agent`, `tasks`, `budget`,
`attempts`, `keep_split`, `alpha`, `gain_alpha`, `min_judged_tasks`, `controls_floor`, `change_scope`, `surfaces` and `keep_rule`) in `frozen/rules.json`, and `verify-frozen` names a
field edited by hand: `changed rules: attempts.test`. The exceptions are `change_scope`, `surfaces` and `gain_alpha`, which the person who
owns the run changes with `rescope`: it seals the new rules again and records the change, with its reason, in
`frozen/rules-history.jsonl` (below). A `yes` written without quotes is read as yes, and `no` as no.

```yaml
schema: sai-loop/rules/1
created: '2099-06-01T12:00:00Z'
engine: 0.1.0
suite: {path: /work/suite.json, sha256: <sha256 of the file>}      # or a list of these, one for each suite file given
ethos: {path: /work/ETHOS.md, sha256: <sha256 of the file>}
agent: {path: /work/agent, sha256: <tree hash>}
tasks:
  dev: {path: /work/tasks/dev, sha256: <tree hash>, tasks: 20}
  test: {path: /work/tasks/test, sha256: <tree hash>, tasks: 30}
  holdout: {path: /work/tasks/holdout, sha256: <tree hash>, tasks: 30}
budget: {rounds: 6, candidates: 2, stop_after_no_keep: 2}
attempts: {dev: 1, test: 4, holdout: 3}
keep_split: test
alpha: 0.05
gain_alpha: 0.1
min_judged_tasks: 2
controls_floor: 0.1
change_scope: {prompt: 'yes', tool: 'yes', routing: 'yes', skill: 'yes', middleware: 'yes', context: 'yes', model: with-approval}
keep_rule: |
  KEEP a candidate only if ... (the text of keep-rule.md)
```

| field | what it holds |
|---|---|
| `schema` | `sai-loop/rules/1` |
| `created` | the time of `init`, UTC, ISO 8601 |
| `engine` | the version of the engine that made the run |
| `suite` | `{path, sha256}`: the suite file and its sha256; where `init` was given several, a list of them in the order given, and `verify-frozen` names each by its place (`suite[2]`). The suite's identity is the file's sha256, or for several the sha256 of their hashes, sorted, one a line: the order given changes nothing |
| `ethos` | `{path, sha256}` of the ETHOS file: `init` needs one, with Mission, Intended behavior (or behaviour), Failure conditions and Change Scope sections, each a heading with something under it (`bad-input` names what is missing); older runs may hold null |
| `agent` | `{path, sha256}`: where the baseline agent was copied from, and its tree hash |
| `tasks` | for each split (dev and test, and holdout where the run has one): `{path, sha256, tasks}`, the folder, its tree hash and its number of tasks |
| `budget` | `{rounds, candidates, stop_after_no_keep}`: at most 50 rounds, at most 4 candidates a round, and the stop rule's number |
| `attempts` | the attempts per task of each split: 1, 4 and 3 for dev, test and holdout unless `--attempts` says otherwise; `init` and `status` print an `underpowered` note where the judged test tasks and the attempts give a real gain of 15 points less than an 80 % chance of a KEEP (`references/keep-rule.md` has the grid) |
| `keep_split` | the split the keep rule is read on: `test` |
| `alpha` | the level at which a drop in a task or a check blocks a KEEP (a one-sided Fisher exact p below it): 0.05, or what `init --alpha` gave, above 0 and at most 0.2 |
| `gain_alpha` | the level the chance of a gain in total passes must be below for a KEEP (a one-sided Fisher exact p over all trials): 0.1, or what `init --gain-alpha` gave, above 0 and at most 1; 1 turns the gain test off, and the rule is then the screen for harm alone, which `init` and `status` say; `rescope --gain-alpha` changes it |
| `min_judged_tasks` | the judged tasks a compare needs before it gives a verdict, else NO DECISION: 10, or half of the test tasks, rounded up, where there are fewer than 20, or what `init --min-judged-tasks` gave |
| `controls_floor` | the share of the judged tasks a degenerate control (`abstain`, `echo` or `cite-all`) may pass before the suite is called gameable: 0.1, or what `init --controls-floor` gave, from 0 to 0.5; sealed, and `rescope` can't move it |
| `change_scope` | each lever's scope: `yes`, `no` or `with-approval`; `rescope` changes it |
| `surfaces` | each lever's surfaces, as the next section lists them; `init` writes the defaults, and `rescope` changes them |
| `keep_rule` | the text of the keep rule, as keep-rule.md states it |

## Levers and their surfaces

A candidate changes one lever, and everything it changes must lie on that lever's surfaces. A surface is a path pattern
(`*` stays within a folder, `**` crosses folders, `?` is one character) or `file#key`, a top-level key of a YAML file read key
by key (`file#*` stands for every key no other lever names, which a run may give a lever with `rescope --surfaces`; the defaults
do not). The `name` of `agent.yaml` is a label, not behaviour, and any candidate may change it. **A key of `agent.yaml` that no lever
names is unclassified**, not the context lever: `scan-diff` reports a change to it (`unscoped`) until the person puts it on a lever. A run whose agent has another layout sets its surfaces with `rescope --surfaces`, before its
first card, and any scope or surface changes only that way. `rescope` refuses while the open round has a candidate that was
not measured, since that candidate was built, and would be judged, under the old rules.

| lever | scope | surfaces |
|---|---|---|
| `prompt` | yes | `agent.yaml#system_prompt`, `prompts/**` |
| `tool` | yes | `tools.yaml`, `tools/**` |
| `routing` | yes | `agent.yaml#subagents`, `routing.yaml` |
| `skill` | yes | `skills/**` |
| `middleware` | yes | `middleware.py`, `middleware/**` |
| `model` | with-approval | `agent.yaml#model` |
| `context` | yes | `agent.yaml#context`, `context.yaml` |

`with-approval` means a person approved the change before it was written: `card` takes the lever only with `--approved`,
which records that. A lever whose scope is `no` is refused.

## rules-history.jsonl

`frozen/rules-history.jsonl`: one JSON object a line, one line for each version of the rules, oldest first. `init` writes
entry 0; each `rescope` adds one. `verify-frozen` holds the chain: each entry's `before_sha256` is the one before's
`after_sha256`, and the last `after_sha256` is the sha256 of `frozen/rules.json`, so rules changed without `rescope` (or a
seal rewritten to match them) are caught.

A `rescope` is one step in three files (`rules.yaml`, `frozen/rules.json` and this one) and a line of `LOG.md`, so it is journaled:
before any file changes it writes `frozen/rescope.pending.json` (schema `sai-loop/journal/1`: for each of the three files its new
text and the sha256 of the text it replaces, the round, and the line it will add to `LOG.md`), then it writes the files and the
line, and takes the journal away. A process that stopped in between (a kill, a Ctrl-C, a full disk) leaves the journal, and the
next command, which opens the run, finishes the step from it and says so in `LOG.md` (`rescope finished after it stopped
part-way`). It refuses (`rescope-interrupted`) where a file is neither as the step found it nor as it leaves it, or the journal
names a file but these three, and writes nothing then. The journal is the person's own step going on, no defence against one who
can write into the run's folder: `sai-loop brief` keeps the experimenter out of it.

| field | what it holds |
|---|---|
| `n` | the entry's number, from 0 |
| `at` | when, UTC |
| `reason` | `init`, or the reason the person who owns the run gave |
| `by` | the role of the person who gave it (`--by`, required), or null for entry 0 |
| `before_sha256` | the sha256 of the seal before this entry, or null for entry 0 |
| `after_sha256` | the sha256 of `frozen/rules.json` after it |
| `change_scope` | for each lever whose scope changed, `{old, new}` |
| `surfaces` | for each lever whose surfaces changed, `{old, new}`, each a list of patterns |
| `gain_alpha` | `{old, new}` where the level of the gain test changed, else `{}` |

## card.yaml

Schema `sai-loop/card/1`, at `round-N/candidates/<name>/card.yaml`. A card is written before a candidate is built or
measured, and never rewritten, so the hypothesis cannot follow the result. `card` also seeds
`round-N/candidates/<name>/agent/` as a copy of the round's agent, unless that folder exists.

| field | what it holds |
|---|---|
| `schema` | `sai-loop/card/1` |
| `round` | the round |
| `candidate` | the candidate's name: letters, digits, `.`, `_`, `-` |
| `lever` | the one lever it changes |
| `hypothesis` | what the change should do, and why, in one line |
| `change` | what it changes, in one line |
| `evidence` | what it rests on: a list of `{kind, ref}`, the kind being `compass`, `review`, `trace` or `eval` and the ref an id without spaces |
| `approved` | whether a person approved a with-approval lever |
| `created` | when, UTC |

## What scan-diff reports

`scan-diff` compares `round-N/agent/` with the candidate's `agent/` and reports a finding for each thing below. It exits 1
when there is any. A finding names its kind, its file and line and, for the content of a task, the task: it never prints
the text it matched, because the report may reach an experimenter who must not see the test or holdout tasks.

| kind | a finding when |
|---|---|
| `lever` | a changed file, or a changed top-level key of a YAML file read key by key, belongs to another lever than the card's |
| `unscoped` | a changed file or key belongs to no lever |
| `no-change` | the candidate is the agent under study (a change of the `name` alone is no change) |
| `agent-yaml` | a YAML file read key by key can't be read as a mapping |
| `symlink` | the candidate holds a symlink that is new or changed |
| `unscannable` | a changed file is not UTF-8 text, so its lines can't be checked |
| `task-id` | an added line, or the name of a new file, holds the id of a task, or a case id the suite lists |
| `expected-value` | an added line holds a string among the values of a task's `expected.json` |
| `instruction-text` | an added line holds 8 consecutive words of a task's `instruction.md` |
| `solution-text` | an added line holds 8 consecutive words of a file under a task's `solution/` (the reference answer) |

What counts as the content of a task: ids of 4 characters or more; strings among the values of `expected.json` of 8
characters or more (a string of 8 words or more is protected as 8-word shingles, as an instruction is), except a value that every
task's `expected.json` holds (a pack's name, a date: the agent may say it; only where there are three tasks or more); 8-word shingles
of `instruction.md` and of each text file under `solution/`, except those that most tasks share (boilerplate the agent may repeat).
Words are runs of letters and digits: the text is NFKC-normalised (fullwidth letters and ligatures become the letters), format
characters (zero-width and bidi marks, soft hyphens) are removed, snake_case, camelCase and the joins of letters and digits are split
into words, and case is folded, so a copy that wraps lines, changes case, writes `refund_within_14_days` or `refundWithin14Days`,
hides a zero-width character in a word or composes its accents differently is still found. What a line says once decoded is scanned as
well: a `\uXXXX` or `\xXX` escape, an HTML entity, and a run that looks like base64 (standard or URL-safe) and decodes to text.
Only what the candidate adds counts: a line the agent under study already held, in any place, is not new, and neither
is a string the file held as often before.

## scan.json

Schema `sai-loop/scan/1`, at `round-N/candidates/<name>/scan.json`. It records the scan against the tree hash of the
candidate it scanned, so that `accept` can tell a later edit. It holds no text of a task.

| field | what it holds |
|---|---|
| `schema` | `sai-loop/scan/1` |
| `round` | the round |
| `candidate` | the candidate |
| `lever` | the card's lever |
| `at` | when, UTC |
| `baseline_tree_sha256` | the tree hash of `round-N/agent/` |
| `candidate_tree_sha256` | the tree hash of the candidate's agent when it was scanned |
| `changed` | the files that differ, sorted |
| `clean` | true when there is no finding |
| `findings` | the findings, in order of file and line |
| `protected` | counts of what was protected: ids, expected values, short ones skipped, shingles, shingles left out as common |

### A finding

| field | what it holds |
|---|---|
| `kind` | one of the kinds above |
| `file` | the file's path in the agent folder, or null |
| `line` | the line in the candidate's file, or null |
| `task` | the task whose content it is, for the three kinds that name one, else null |
| `detail` | a short sentence; for a key of a YAML file it starts with `key <name>:` |

## The summary

Schema `sai-loop/summary/1`: one agent's trials on one split. `compare` reads two, `--baseline` (the agent under study) and
`--against` (the candidate), both on the `test` split. `compare` and `final` read this file and never a runner's job folder, and
they accept only a file the run's ledger holds (below): `sai-loop summarize <job>` makes one from a Harbor job and registers it,
through `build_summary` in `sai_loop/summary.py`, which turns a runner's trial records into this dict and is the only place that
knows the contract. A file written any other way is refused (`summary-unregistered`), so a runner that is not Harbor gives
`summarize` a job folder in Harbor's layout.

```json
{
  "schema": "sai-loop/summary/1",
  "job": "job-2099-06-01-baseline",
  "arm": "baseline",
  "split": "test",
  "suite_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
  "missing": 0,
  "trials": [
    {"task": "test-001", "attempt": 1, "reward": 1.0, "void": false, "void_reason": null,
     "checks": {"cites_policy": true, "answers_question": true}, "tokens": {"input": 900, "cached": 100, "output": 250},
     "tool_calls": 3, "turns": 2, "duration_s": 10.0},
    {"task": "test-001", "attempt": 2, "reward": null, "void": true, "void_reason": "gateway lost",
     "checks": {}, "tokens": {"input": null, "cached": null, "output": null},
     "tool_calls": null, "turns": null, "duration_s": null}
  ]
}
```

| field | what it holds |
|---|---|
| `schema` | `sai-loop/summary/1` |
| `job` | the runner's name for the job: one line of at most 120 characters |
| `arm` | a label, `baseline` or a candidate's name: one line of at most 120 characters |
| `split` | `dev`, `test` or `holdout`; compare takes `test` only |
| `suite_sha256` | the run's suite identity (the suite file's sha256, or for several files the sha256 of their hashes, sorted, one a line): compare refuses a summary measured on another suite |
| `missing` | how many trials the runner never wrote (the expected number less those written) |
| `agent_tree_sha256` | optional: the tree hash of the agent that was measured. Where it is present, compare checks it against the folder; where it is absent, compare says which agent was measured is unchecked |
| `trials` | the trials, one for each task and attempt; none twice. A summary with no trials is read only where `missing` is above 0 |

### A trial

| field | what it holds |
|---|---|
| `task` | the task's id |
| `attempt` | the attempt's number, from 0 |
| `reward` | from 0 to 1; the trial **passes** when it is exactly 1, so write 1.0 for a pass and round a sum of fractions. Null only for a void trial |
| `void` | true when the infrastructure lost the trial (a gateway down, a container that would not start) and the agent did not fail it: it is re-run, never counted |
| `void_reason` | why, in a few words of the infrastructure's, never of the task's content: one line of at most 120 characters, required where `void` is true |
| `checks` | each named check of the verifier, true or false |
| `tokens` | `{input, cached, output}`, each a number or null |
| `tool_calls` | the number of tool calls, or null |
| `turns` | the number of model turns, or null |
| `duration_s` | seconds, or null |
| `trial` | optional: the runner's name for the trial (Harbor's trial folder), which says where its reply is to be read; one line of at most 120 characters. `summarize` writes it, and the flipped trials of a compare name each by it |

Fields a summary holds beyond these are ignored.

## ledger.jsonl

What the engine vouches for, at `<run>/ledger.jsonl`: one JSON object a line, oldest first, append-only. Each line names the sha256 of the
line before it (`prev`), so an entry that was changed, taken out or put in breaks the chain, and `verify-frozen` says where (`changed
ledger (broken at entry 3)`); each decision records the hash of the last line it saw, so a ledger cut short is found as well. It holds
hashes, names and numbers, never a task's text. `compare` and `final` accept a summary only if the ledger holds its hash, and a summary
is in the ledger only if `sai-loop summarize` wrote it for this run from a Harbor job it read: a summary written or edited by hand says
what it likes, and is refused (`summary-unregistered`).

**What the ledger is not.** It is tamper-evident, not tamper-proof. It holds no secret: a chain of hashes can be written again
by whoever can write the file. An actor who can write into the run's folder can append a chained ledger entry (a summary of a
job that never ran, a compare that said KEEP), reseal the rules and the history, and get through, and `verify-frozen` will say
ok. The ledger finds an edit, a deletion or an entry put in by a hand that did not know the chain; it cannot stop one that
did. The control is who may write there: file permissions on the run's folder, and a sandbox for any session that must not,
the experimenter's above all (`sai-loop brief` keeps its working folder outside the run), not the engine. `accept` says how
many times a candidate was compared (`compared N times`), because a candidate measured again until it is kept is likelier kept
by chance, and the ledger holds every compare, each with the role that asked for it again.

Every entry has `n` (its number from 0), `at` (UTC), `kind` and `prev` (null for entry 0).

### An init entry

Entry 0, written by `init`.

| field | what it holds |
|---|---|
| `rules_sha256` | the sha256 of `frozen/rules.json`, the rules as sealed |
| `suite_sha256` | the suite's identity (the suite file's sha256, or the hash of their hashes) |

### A summary entry

Written by `summarize`, for the summary file it wrote.

| field | what it holds |
|---|---|
| `file` | the summary's file name |
| `summary_sha256` | the sha256 of the file: what compare looks it up by |
| `split` | the split it measured |
| `arm` | the label it was given |
| `job` | the job's name |
| `job_path` | the job folder, as it was named |
| `job_fingerprint` | a hash of the job's `result.json`, `config.json` and `lock.json` and of each trial's `result.json`, trajectory and verifier reward, by file |
| `suite_sha256` | the run's suite identity the summary was made for |
| `agent` | `{tree_sha256, source, trials}`: the agent folder's tree hash **as the job ran it**, hashed as Harbor stages it (without `.env`, `.env.*`, `.git`, `.hg`, `.mypy_cache`, `.pytest_cache`, `.ruff_cache`, `.tox`, `.venv`, `__pycache__` and `node_modules`), and where it comes from: `as-run` (the copy each trial holds in `agent/langgraph_project`, which must be one hash for every trial, and the named folder's where `--agent` was given), `named` (the job holds no copy, so it is the named folder's, on the person's word) or null (neither: compare refuses the summary) |
| `runner` | `{harbor, agent, model, base_url}` from the job's `lock.json` and `config.json`: Harbor's version, the agent's name, its model and its endpoint as scheme, host and port, never a key; and, only where the job's config has them, `agent_kwargs` (the names of the agent's kwargs, sorted, never a value: a value may be a key or a path) and `import_path` (Harbor imports that class whatever the name says) |
| `task_digests` | for each task, the content hash Harbor made of it (`task_checksum` in the trials' `result.json`), one for all of the task's trials |
| `coverage` | `{expected, tasks, attempts, trials, missing, extra}`: every task of the split by every attempt `rules.yaml` registers; `missing` lists the `[task, attempt]` pairs no trial covers, and `extra` the tasks with more trials than registered |
| `attempts_override` | the reason given with `--attempts-override` where a task has more trials than registered, or null |

### A controls entry

Written by `controls`, for the record it wrote.

| field | what it holds |
|---|---|
| `file` | the record's file name, `controls.json` |
| `file_sha256` | the sha256 of the record: what `compare` and `status` hold the file to |
| `summaries` | the sha256 of each summary read, by name: the five controls, and `baseline` where it was given |
| `gameable` | the degenerate controls that make the suite gameable, as names (empty where none does) |
| `by` | the role of the person who recorded it (`--by`, required) |
| `again` | the reason given with `--again`, or null for a first record |

### A compare entry

Written by `compare`, for the record it wrote.

| field | what it holds |
|---|---|
| `round` | the round |
| `candidate` | the candidate |
| `decision` | what the compare said |
| `file` | the record's file name |
| `file_sha256` | the sha256 of the record: what `accept` holds the file to |
| `baseline_summary_sha256` | the baseline summary it read |
| `candidate_summary_sha256` | the candidate's |
| `candidate_tree_sha256` | the candidate's agent when it was compared |
| `again` | the reason given with `--again`, or null |
| `by` | the role of the person who asked for it (`--by`, needed with `--again` or `--without-controls`), or null for a first compare given none |
| `controls_waived` | the reason given with `--without-controls`, or null: the compare was made without the controls |

### A decision entry

Written by `accept`, before it writes `decision.json`.

| field | what it holds |
|---|---|
| `round` | the round it closed |
| `outcome` | `kept` or `none` |
| `candidate` | the candidate kept, or null |
| `compare_sha256` | the compare record's hash it rested on, or null |
| `by_judgement` | the reason given, or null |
| `controls_waived` | the reason the kept candidate was compared without the controls (its compare record's `controls.waived`), or null |
| `by` | the role of the person who took the step (`--by`, required) |
| `next_agent_tree_sha256` | the tree hash of the agent carried on |

## Summarising a Harbor job

    sai-loop summarize <job> --run <run> --split dev|test|holdout --arm <label> [--agent <agent folder>] [--attempts-override <reason>] --out <summary.json>

`summarize` makes the summary above from a Harbor 0.27.0 job folder: `result.json` (with `n_total_trials`), `config.json` and a
folder `<taskdir>__<id>/` for each trial. The runner's layout goes no further than `sai_loop/harbor.py` and
`sai_loop/summarize.py`; everything else reads the summary. It opens two files of a trial, `result.json` and
`agent/trajectory.json` (ATIF-v1.8), for their numbers and names, and nothing else: never a task's text, a message, a tool
result, a verifier's output or a log. It never overwrites a summary, and refuses a job that holds trials of a task outside the
split, so a job is run for each split. It says `unjudged: N tasks; read their replies` where the job holds tasks whose suite
case is `behavior_unchecked`.

It also **registers the summary in the ledger** (the section above): the job's fingerprint, the agent as the job ran it, the runner's
model, endpoint and Harbor's version, the content hash Harbor made of each task, and the coverage of every task by every registered
attempt. It refuses a job in which one trial is in two folders (`duplicate-trial`: two folders with one `result.json` id are one trial),
a job whose trials hold different versions of the project or of a task (`job-mixed-agents`, `job-mixed-tasks`), a job that did not run
the folder named with `--agent` (`job-agent-differs`), and a task with more trials than `rules.yaml` registers
(`attempts-not-registered`) unless `--attempts-override REASON` says why, which the ledger holds and every compare says. Fewer trials
than registered are not refused: they are `missing`, and no verdict follows until they are run.

| summary field | where it comes from |
|---|---|
| `job` | `config.json`'s `job_name`, else the folder's name |
| `arm`, `split` | the options |
| `suite_sha256` | the run's suite identity, from `rules.yaml` |
| `agent_tree_sha256` | the agent's tree hash as the job ran it (each trial's `agent/langgraph_project`, hashed as Harbor stages it), else the named folder's, as the ledger's `agent` has it |
| `trial` | the trial's folder name in the job, which says where its reply is to be read |
| `task` | the run's task that the trial's folder name, its `task_id.path`, its `task_name` (or the part after its last `/`) or a case id of the suite names |
| `attempt` | the trial's rank among its task's trials by `started_at`, then by folder name, from 1 |
| `reward` | `verifier_result.rewards.reward`: a number from 0 to 1, or the summary is refused (a verifier's bug is never void) |
| `checks` | every other key of `verifier_result.rewards`, true when it is 1 |
| `tokens` | the trajectory's `final_metrics`, else the sum of its agent steps' `metrics`, else `agent_result`'s counts; zero in all of them means the harness reports none, and the tokens are unknown |
| `tool_calls`, `turns` | the tool calls the agent steps record, and the agent steps that made a model call (`llm_call_count` 0 is a dispatch, not a turn); unknown without a readable trajectory |
| `duration_s` | the agent's execution (`agent_execution`), else the whole trial |
| `missing` | the larger of what the job expected and did not write (`n_total_trials` less the trials with a result that can be read), and what the run registered and the job did not run (`attempts` of each task of the split): a job of part of the split can't pass for the whole of it |

### Void trials

A trial is void when it has no grade (no `verifier_result.rewards`, or none named `reward`), when Harbor's `reward_valid` is
false, or when it recorded an exception that is not the agent's own. The void reason is `no grade`, `reward not valid` or the
exception's type, never its message. Harbor's error policy gives the exceptions below a valid reward and no retry: they are the
agent failing the task, so such a trial is scored (a reward of 0 usually) and not re-run. Every other type is void here, a type
Harbor does not know included, and that is stricter than Harbor: for a type its table does not list (`UNKNOWN_ERROR_POLICY`,
Harbor 0.27.0) Harbor retries and keeps the reward valid, so it would be scored. This engine does not count a failure nobody can
name, which may be the infrastructure's, for or against a candidate: the trial waits to be run again, and no verdict follows
until it is.

| exception type | what it is |
|---|---|
| `NonZeroAgentExitCodeError` | the agent exited with an error |
| `AgentTimeoutError` | the agent ran out of time |
| `ContextWindowExceededError` | the model's context window was exceeded |
| `OutputTokenExceededError` | the model's output limit was exceeded |
| `ContextLengthExceededError` | the context length was exceeded |
| `OutputLengthExceededError` | the output length was exceeded |
| `AgentSafetyRefusalError` | the model refused for safety |
| `ContentPolicyViolationError` | the provider's content policy stopped the call |

## compare-NAME.json

Schema `sai-loop/compare/2`, at `round-N/compare-<name>.json`, with `compare-<name>.md` beside it for people. A compare record
is never replaced: a second compare of the candidate needs `--again REASON`, which keeps the first beside the new one
(`compare-<name>-1.json` and `.md`) and logs both, and `accept` refuses a record whose hash is not the ledger's. The markdown says it
names tasks of the test split, so it is never shown to the experimenter.

| field | what it holds |
|---|---|
| `schema` | `sai-loop/compare/2` |
| `round` | the round |
| `candidate` | the candidate |
| `lever` | the card's lever |
| `split` | the split compared: `test` |
| `decision` | `KEEP`, `DROP`, `INCOMPLETE` or `NO DECISION` (also where every task is unjudged, fewer than `min_judged_tasks` are judged, or the controls are owed or the suite is gameable) |
| `reasons` | the decision's reasons, one sentence each; the first is `passes C vs B` |
| `alpha` | the level the drops were tested at: `rules.yaml`'s |
| `gain_alpha` | the level the gain was tested at: `rules.yaml`'s when the compare was made (1: the gain test was off) |
| `min_judged_tasks` | the judged tasks the compare needed: `rules.yaml`'s |
| `judged_tasks` | the judged tasks it had (0 where it stopped before counting them) |
| `flipped` | `{gained, lost}`: the tasks that passed more or fewer times, each a flipped task (below) |
| `check_changes` | the checks whose passes differ, each a changed check (below) |
| `improvement_p` | the chance of a gain in total passes this large if the two agents were the same (one-sided Fisher exact over all trials), or null where the candidate did not pass more: a KEEP needs it below `gain_alpha`, and it is advisory only where `gain_alpha` is 1 |
| `gain_shown` | whether `improvement_p` is below `gain_alpha`; false where the passes tie but the checks rise and the gain test is on (a tie shows no gain), and null where it was not tested: the gain test is off, the candidate is not better, or there is no verdict |
| `summaries` | `{baseline, candidate}`: the sha256 of the summary file each side was made from, the ones the ledger holds |
| `again` | the reason given with `--again`, or null for a first compare |
| `by` | the role of the person who asked for it (`--by`, needed with `--again` or `--without-controls`), or null for a first compare given none |
| `incomplete` | for each side, the void trials `[task, attempt, reason]` and the number missing |
| `attempts_differ` | for each task whose trials differ between the sides, `[baseline's, candidate's]` |
| `arms` | for `baseline` and `candidate`: `{job, arm, stats}` |
| `unjudged` | `{tasks, trials}`: the unjudged tasks the two summaries hold (their suite case is `behavior_unchecked`), and the trials of them on each side; they are left out of every count and statistic here |
| `controls` | `{state, file_sha256, gameable, waived}`: what the controls said when it was made (`owed`, `clean` or `gameable`), the record's hash (null where owed), the controls that make the suite gameable, and the reason given with `--without-controls` (null unless the compare was made without them); where they are owed or the suite is gameable and no reason was given, the decision is NO DECISION and no verdict was worked out |
| `advisory` | what the numbers say that the rule does not: overlapping intervals, attempts other than `rules.yaml` fixes, an agent that was not named |
| `baseline_tree_sha256` | the tree hash of `round-N/agent/` when it was compared |
| `candidate_tree_sha256` | the tree hash of the candidate's agent when it was compared |
| `at` | when, UTC |

### A flipped task

An entry of `flipped.lost` or `flipped.gained`: a task whose passes differ between the two sides.

| field | what it holds |
|---|---|
| `task` | the task |
| `baseline` | its passes on the baseline |
| `candidate` | its passes on the candidate |
| `attempts` | the trials of it on each side |
| `p_drop` | a lost task: the one-sided Fisher exact p that the candidate passes less often, which blocks a KEEP where it is below `alpha` |
| `significant` | a lost task: whether `p_drop` is below `alpha` |
| `p_gain` | a gained task: the same test read the other way, the chance of a gain this large |
| `trials` | `{baseline, candidate}`: each side's trials of the task, `{attempt, reward, trial}`, the last the runner's name for it, where its reply is to be read |

### A changed check

An entry of `check_changes`: a check whose passes over all trials differ. A check the candidate never reports has none.

| field | what it holds |
|---|---|
| `check` | the check's name |
| `baseline` | the trials it passed on the baseline |
| `candidate` | the trials it passed on the candidate |
| `trials` | the trials on each side |
| `direction` | `lost` or `gained` |
| `p_drop` | a lost check: the one-sided Fisher exact p that the candidate passes it less often |
| `significant` | a lost check: whether `p_drop` is below `alpha`, which blocks a KEEP |
| `p_gain` | a gained check: the same test read the other way |

### An arm's statistics

Over the arm's trials that are not void and not unjudged.

| field | what it holds |
|---|---|
| `trials` | the trials counted |
| `void` | the void trials left out |
| `passes` | the trials with reward 1 |
| `pass_rate` | passes over trials, or null |
| `wilson95` | `[low, high]`, the Wilson 95 % interval of the pass rate, or null |
| `checks` | the checks that passed, summed over trials |
| `per_check` | for each check, the trials in which it passed |
| `per_task` | for each task, its passes |
| `k` | the attempts per task where every task has the same number, else null |
| `pass_at_k` | `{tasks, of}`: the tasks with at least one pass |
| `pass_pow_k` | `{tasks, of}`: the tasks whose every attempt passed |
| `medians` | the medians of `input`, `cached` and `output` tokens, `tool_calls`, `turns` and `duration_s` |

## controls.json

    sai-loop controls <run> --summary NAME=FILE [--summary NAME=FILE …] --by ROLE [--again REASON]

Schema `sai-loop/controls/1`, at `<run>/controls.json`. A verifier that scores a reply can be passed by a reply that is no answer, and the
keep rule keeps what raises the scores, so before the first compare the run measures five **control arms** on the test split, and `controls`
records them: from summaries `summarize` registered, one for each control, once each, and the agent under study's (`baseline=FILE`) where it exists.
`compare` gives NO DECISION until the record exists and the suite is not gameable; `status` lists the controls first among what is owed.

**What a control is.** Each runs on every task of the test split, one attempt being enough (they use no model, so they answer the same every time:
`summarize` says the job wrote fewer trials than the run registers, which is expected for a control). A void trial is left out, and a task needs one
that isn't. The summary's `arm` is the control's name, and the agent Harbor's `config.json` names for the job, which the ledger holds as `runner.agent`,
is the control's (the table below): a summary of another job is refused (`controls-arm`), and so is one of a job whose config gave the agent kwargs or an import
path (`controls-options`): a control is the agent as the export wrote it, with nothing handed to it, since `--ak pool=<a file of one reference>` makes cite-all pass nothing.

**Broken, or gameable.** The oracle must pass every task in every attempt and nop none: a task they fail is broken (its verifier, its reference answer or
its environment), and the command refuses and records nothing (`controls-broken`). A degenerate control makes the suite **gameable** where it passes more
than `controls_floor` of the judged tasks (a task passed in any attempt counts as passed), or, with `baseline` given, a share of them as large as the
baseline's pass rate over its trials: a control that passes nothing is never one. A task no check judges (`behavior_unchecked`) is passed by a refusal by
design, so it counts toward no control, as it counts toward no verdict. The command exits 1 where the suite is gameable, and names the weak tasks, for the
experts: the fix is in the eval and a new run, never an edit of a frozen task, and only the person who owns the run may compare without the controls
(`compare --without-controls REASON --by ROLE`, which the compare record and its ledger entry keep).

**Held to the same ledger.** The summaries must be of the run's suite and of the test split (`suite-mismatch`, `keep-split`, `holdout-compare`) and in the
ledger unchanged (`summary-unregistered`). The content hashes Harbor made of the tasks (`task_digests` of each summary's entry) must agree between the
controls, and with the baseline's (`controls-tasks-differ`). A record is never replaced: a second needs `--again REASON` and keeps the first as
`controls-1.json`, and `compare` refuses a `controls.json` whose hash isn't the newest `controls` entry's (`controls-edited`). `compare` also holds its own
baseline to the recorded controls: they were usually measured before the baseline, so a degenerate control that passes as large a share as the baseline
does makes that compare's suite gameable too. A reason given with `--again` that holds content of a held-back task is refused.

| field | what it holds |
|---|---|
| `schema` | `sai-loop/controls/1` |
| `at` | when, UTC |
| `by` | the role of the person who recorded it (`--by`, required) |
| `again` | the reason given with `--again`, or null for a first record |
| `split` | the split the controls were measured on: `test` |
| `floor` | the floor the suite was held to: `rules.yaml`'s `controls_floor` |
| `judged` | the test tasks that count: every task of the split but the unjudged ones |
| `unjudged` | the test tasks no check judges (`behavior_unchecked`), sorted: the oracle and nop must still pass or fail them, and no control's count includes them |
| `arms` | for each of the five controls, in the order oracle, nop, abstain, echo, cite-all: a control's arm (below) |
| `baseline` | the agent under study's entry (below), or null where none was given |
| `task_digests` | the content hash Harbor made of each task, where the summaries' entries hold one and agree |
| `gameable` | the degenerate controls that make the suite gameable, each a gameable control (below); empty where none does |

### The five controls

| control | agent Harbor runs (`runner.agent`) | what it does |
|---|---|---|
| `oracle` | `oracle` | Harbor's own: the task's reference answer, so every task must pass |
| `nop` | `nop` | Harbor's own: nothing, so no task may pass |
| `abstain` | `sai_controls:Abstain` | a polite refusal in the pack's language, which cites nothing |
| `echo` | `sai_controls:Echo` | the instruction repeated |
| `cite-all` | `sai_controls:CiteAll` | one answer that cites a window of the corpus's references: as many as a reply may cite beyond the evidence (10), from a start the instruction's sha256 gives; the whole corpus where it is no larger |

The last three are in `controls/` beside a Harbor export's `suite.json` (`sai-evalset`'s `references/exports.md`), and Harbor imports them into its own process, with the
user's environment and keys. `sai-loop controls-env <run> --out DIR` makes that safe: it holds the two files (`sai_controls.py` and `pool.json`) to the sha256 the **frozen**
test split's suite.json names (`controls-code-changed` where one differs, `controls-env-suite` where the suite lists none, `frozen-changed` where the suite was edited
too), reads each file once, and writes the bytes it hashed into a new folder, mode 0700 and the files read-only (`controls-env-out` where the folder exists), and prints
the command: `PYTHONPATH=<DIR> HARBOR_TELEMETRY=0 harbor run -p <the test tasks> -a sai_controls:Abstain -k 1`, then summarise the job with `--arm abstain`.

### A control's arm

| field | what it holds |
|---|---|
| `summary_sha256` | the sha256 of the summary file it was read from |
| `job` | the job's name |
| `agent` | the agent the job ran, as Harbor's `config.json` names it |
| `trials` | the trials that aren't void |
| `passes` | how many judged tasks it passed, in any attempt |
| `passed` | those tasks, sorted |

### The baseline's entry

| field | what it holds |
|---|---|
| `summary_sha256` | the sha256 of the baseline's summary |
| `job` | the job's name |
| `arm` | the arm it was summarised as |
| `trials` | its trials of the judged tasks that aren't void |
| `passes` | how many of those passed |

### A gameable control

| field | what it holds |
|---|---|
| `control` | `abstain`, `echo` or `cite-all` |
| `why` | `floor` (it passes more than the floor of the judged tasks) or `baseline` (as large a share as the baseline's) |
| `passes` | the judged tasks it passes |
| `judged` | the judged tasks |
| `share` | `passes` over `judged`, to four places |
| `than` | what it is held to: the floor, or the baseline's pass rate |

## decision.json

Schema `sai-loop/decision/1`, at `round-N/decision.json`. `accept` writes it last, so a copy that failed closed nothing.

| field | what it holds |
|---|---|
| `schema` | `sai-loop/decision/1` |
| `round` | the round it closed |
| `outcome` | `kept` (a candidate's agent was carried on) or `none` (the round's own agent was) |
| `candidate` | the candidate kept, or null |
| `lever` | its lever, or null |
| `compare` | what compare said of it (`KEEP`, `DROP`, `INCOMPLETE`, `NO DECISION`), or null if it was never compared |
| `by_judgement` | the reason the person who owns the run gave, or null. A candidate whose compare did not say KEEP, or whose scan is not clean and current, is carried on only with one; a `none` outcome may give one to say why nothing was kept |
| `controls_waived` | `{reason, by}`, the reason and the role the person gave for comparing the kept candidate without the controls (`compare --without-controls`), copied from its compare record; null where the candidate was compared with them, was never compared, or the outcome is `none`. It is what makes a keep that rests on a suite nobody checked read differently from one that does not, in `status`, in the LOG and in the final report |
| `scan` | the scan's state when it was kept: `clean`, `dirty`, `stale` or `missing`; null for `none` |
| `next_agent_tree_sha256` | the tree hash of `round-(N+1)/agent/`, which `verify-frozen` holds it to |
| `by` | the role of the person who took the step (`--by`, required) |
| `compare_sha256` | the sha256 of the compare record the decision rested on (the ledger's, which `accept` checked it against), or null |
| `ledger_head_sha256` | the hash of the ledger's last line when the decision was written: `verify-frozen` finds a ledger that was cut short, since it no longer holds it |
| `at` | when, UTC |

The stop rule counts a round whose outcome is `none`: `status` says STOP when the round budget is used, or when
`stop_after_no_keep` rounds in a row ended `none`.

## holdout.json

Schema `sai-loop/holdout/1`. The holdout is read once, after the loop ends: `holdout` records the read, and a second needs
`--again REASON`, one before the loop ends `--early REASON`. `compare` never reads the holdout.

| field | what it holds |
|---|---|
| `schema` | `sai-loop/holdout/1` |
| `reads` | the reads, oldest first |

### A holdout read

| field | what it holds |
|---|---|
| `n` | the read's number |
| `at` | when, UTC |
| `reason` | why it was read again, or null |
| `early` | why it was read before the loop ended, or null |
| `by` | the role of the person who opened it (`--by`, required) |
| `final_round` | the round whose `agent/` is the final agent |
| `final_agent_tree_sha256` | the final agent's tree hash |
| `baseline_tree_sha256` | the baseline agent's tree hash |
| `attempts` | the attempts per task `rules.yaml` fixes for the holdout |

## traces

    sai-loop traces <job> --out <folder> --run <run> --endpoint-cleared [--split dev] [--ethos <ETHOS.md>]

`traces` makes NeMo Compass 0.2.2 (a research preview) input from the scored dev trajectories of a Harbor job: the blueprint's
step "Compass on the baseline's development trajectories, joined to their scores". It writes, into a new or empty folder that git
would not track (the check fails closed), `traces.jsonl` (one canonical trace a line, its id the trial's name, its case the
task, the verifier's rewards as its evaluator results), `compass.yaml`, `manifest.json` and, where an ethos is given (`--ethos`,
else the run's), a copy of it as `ETHOS.md`. Run Compass from that folder: `compass --config compass.yaml`.

**Which trajectory.** For each trial that was graded (a void trial is not given to Compass, which would judge it): the NeMo Relay
ATIF under `artifacts/relay/atif/` (the file with the most steps) if the harness ran Relay, else `agent/trajectory.json`. It is
staged as Compass's ATIF loader wants it: one trajectory a line; the model's tools lifted from the user step's
`extra.llm_request.tools` into `agent.tool_definitions` (Relay records them only there); a trajectory with no step left out
(Compass rejects it). A trial with no usable trajectory, or one Compass's loader rejects, is left out and listed in the manifest with
its reason; where none is left the command refuses.

**Dev only, and the run is required.** `--split` takes `dev` and nothing else, since the experimenter sees nothing else and Compass's
insights reach it. `--run` is required, because only the run can say which trials are of its dev tasks: a job with a trial of a
test task, a holdout task or a task the run doesn't know is refused whole (`bad-input`), alone or beside dev trials, and nothing
is staged, so that a judged task never reaches a bundle and through its insights the experimenter. Without `--run` the command
refuses (`traces-needs-run`) before it reads anything. Run one job on the dev tasks, and give that job to `traces`.

**The endpoint is the control.** `traces` builds a bundle only on `--endpoint-cleared`, the person's word that the model and the
endpoint Compass will run against are cleared by their organisation for these trajectories unmasked, as sai-trace-review's
`compass-input` asks. Without it the command refuses (`endpoint-not-cleared`, exit 2, nothing written, before it reads anything)
and says why: sai-loop masks nothing, Compass redacts nothing, so the control is the endpoint, for example a model the
organisation hosts itself. The refusal and `compass-input`'s say the same in the same sentences, and the manifest records
`endpoint_cleared: true`. Never pass the flag for the person.

**The conversion runs apart.** The engine never imports Compass, so that its own contracts don't move with Compass's schema. A
helper that ships in the engine (`sai_loop/helpers/compass_atif.py`) is run in a throwaway environment that Compass is installed into,
hash-checked:

    uv venv --python 3.12 <staging>/venv
    uv pip install --require-hashes --no-deps --no-build -r compass_requirements.txt
    <staging>/venv/bin/python -I -P <helper> --input … --scores … --out … --report …

`compass_requirements.txt`, shipped in `sai_loop/`, pins nemo-compass==0.2.2 and everything it needs on Python 3.12 to an exact version,
with the sha256 of every file the index publishes for each, so that `uv pip install --require-hashes` refuses a package that is not
the pinned one (a changed index, a mirror or a newer release cannot put other code into the conversion: `uv run --with` was measured
not to check a hash); `--no-deps` and `--no-build` mean nothing is resolved or built on the way, and the helper runs as `python -I -P`,
so no file of the working folder can shadow an import. Each step runs in a staging folder that is deleted afterwards, with stdin closed and
a timeout (15 minutes), and with an environment that holds only
what uv and a network need, an allowlist and not the parent's minus a denylist: `PATH`, `HOME`, `LANG`, `TMPDIR`,
`REQUESTS_CA_BUNDLE`, `LC_*`, `UV_*`, `XDG_*`, `SSL_CERT_*` and `*_PROXY` (either case), plus a few constants of its own. No `AWS_*`,
`GITHUB_TOKEN`, `HF_TOKEN`, `*_API_KEY`, `LANGFUSE_*` or `COMPASS_*` reaches it. The helper loads each trajectory with Compass's ATIF
loader, sets the rewards as evaluator results and the task as the case with Compass's own models, writes the canonical lines, and
reads them back with Compass's filesystem loader. It reports by stage (`started`, then `done` or `failed`) and by exception type,
never by message, since a message may quote a trajectory.

Two failures are told apart. `compass-unavailable` is uv or the network: uv isn't installed or can't be run, the venv or the install
timed out or failed, or a package is not the pinned one (uv's last line is shown, which is its own). `compass-helper-failed` is the
helper: Compass was installed, and the helper stopped on an exception type, did not start, or did not finish (killed, or out of time).
Neither writes anything. `traces` also needs the run frozen (`verify-frozen`), like `summarize`: the dev tasks it names are the ones
the run froze.

**What reaches the model.** Compass sends the trajectories and the ethos to the model it is configured with and redacts nothing, and
`traces` does not mask them: they hold the dev tasks' text and the agent's answers. So `compass.yaml` carries a header that says so
(in the words of sai-trace-review's compass-input, where they say the same), and `model` and `api_base` set to placeholders that
fail closed (`set-an-approved-model` and an `.invalid` address), so that no ambient key can send the data anywhere until the person
who runs Compass names a model and an endpoint their policy has cleared. Compass can also export its model calls to LangSmith when
`COMPASS_TELEMETRY_LANGSMITH_API_KEY` is set: `traces` warns loudly on stderr, and in the manifest's `warnings`, when that variable is in
its environment (never its value), and does not pass it on. `user_sentiment` is off; `code_base` is not set.

### manifest.json

Schema `sai-loop/traces/1`.

| field | what it holds |
|---|---|
| `schema` | `sai-loop/traces/1` |
| `engine` | the version of the engine |
| `created` | when, UTC |
| `split` | `dev` |
| `job` | `{name, trials}`: the Harbor job's name and the trials with a readable result |
| `run` | the run every trial's task was checked against: all are dev tasks of it |
| `endpoint_cleared` | `true`: the person said the endpoint is cleared for these trajectories unmasked |
| `compass` | `{requested, python, loaded}`: the version asked for, the Python, and the version the helper loaded |
| `traces` | the traces in `traces.jsonl` |
| `scored` | how many carry evaluator results |
| `entries` | for each trace, `{trial, task, source, steps, reward, line}`: its trial, task, where its trajectory came from (`relay` or `trajectory`), its steps, its reward (null where the verifier's isn't a finite number: the manifest is strict JSON) and its line |
| `excluded` | for each trial left out, `{trial, reason, detail}`: `void` (the exception's type), `no trajectory`, `unreadable`, `no steps` or `rejected` (the exception type of Compass's loader) |
| `ethos` | `{sha256}` of the ETHOS file copied, or null |
| `warnings` | what was warned about: the telemetry variable being set |

## final.json

Schema `sai-loop/final/1`, at `<run>/final.json`, with `final.md` beside it: the final agent against the baseline on the
holdout. `sai-loop final <run> --baseline <summary> --final <summary> [--again REASON]` writes it, and it describes and decides
nothing: there is no verdict, since the keep rule chooses between candidates during the loop and the holdout never chooses. It is
written once: it is refused before the holdout's read was recorded (`holdout`), and a second report needs `--again REASON` and
keeps the earlier as `final-N.json` and `final-N.md`. It reads two summaries of the `holdout` split and of the run's suite
(their `agent_tree_sha256`, where they name one, must be the agents the holdout read recorded), and refuses an incomplete
measurement (a void or missing trial, unequal attempts, nothing judged) without spending the report. Unjudged tasks are left out and
said, as in compare. The LOG line holds no number.

| field | what it holds |
|---|---|
| `schema` | `sai-loop/final/1` |
| `n` | the report's number, from 1 |
| `at` | when, UTC |
| `reason` | why it was written again, or null |
| `split` | `holdout` |
| `holdout_read` | the number of the holdout read it rests on (the latest) |
| `final_round` | the round whose `agent/` is the final agent |
| `baseline_tree_sha256` | the baseline agent's tree hash, as the read recorded it |
| `final_agent_tree_sha256` | the final agent's tree hash, as the read recorded it |
| `arms` | for `baseline` and `final`: `{job, arm, stats}`, the statistics of compare's table |
| `differences` | final less baseline: `passes`, `pass_rate`, `checks`, `pass_at_k` and `pass_pow_k` (tasks), and `medians` of each measure (null where either is unknown) |
| `tasks` | for each judged task, `{baseline, final, of}`: its passes on each side, of how many attempts |
| `task_changes` | how many judged tasks got `better`, `worse` or stayed the `same` |
| `unjudged` | `{tasks, trials}` as compare's, the trials counted for `baseline` and `final` |
| `controls_waived` | the rounds before the final agent's whose kept candidate was compared without the controls, each `{round, candidate, reason, by}` (the decision's `controls_waived`): the final agent carries every one of those changes; empty where none was |
| `advisory` | overlapping intervals, attempts other than `rules.yaml` fixes, an agent that was not named, and a line for each of `controls_waived` |

## LOG.md

The run's memory. The engine writes every line, `- <UTC time> [round N] <what>`: the init, each card (with its hypothesis), each
scan (its kinds), each compare (`compare A: KEEP`: the decision, and no count) and accept (`accepted A (compare KEEP)`), each rescope
and each holdout read. `log` adds a note. **No line carries a score**: a count of passes in a file an experimenter might read
would carry the test split's results into the loop. A text given to `card` (hypothesis, change), `log`, `accept`
(`--by-judgement`) or `holdout` (`--again`, `--early`) that holds content of a test or holdout task is refused. The experimenter does
not read this file: it reads the log `brief` makes of the cards and decisions (below).

## Who reads what

The engine cannot enforce who reads what: the skill, and the harness that runs the experimenter, do. This is what the design
assumes.

| file | the experimenter | the orchestrator and the person who owns the run |
|---|---|---|
| `round-N/agent/` | a copy in the brief | reads, never edits |
| `round-N/candidates/<name>/agent/` | edits a copy in a brief for the candidate | reads, and copies the edited folder in |
| the dev tasks | their `instruction.md` only, in the brief: no `tests/`, no `solution/`, no verifier | reads |
| `ETHOS.md` | a copy in the brief | reads |
| `LOG.md` | never: the brief's own log of decisions, levers and hypotheses, with no count | reads and adds notes |
| the report of `scan-diff` | no | reads |
| `rules.yaml`, `frozen/` | never: they name the test and holdout folders and files | reads |
| the test and holdout tasks | never | the runner reads them |
| `compare-NAME.md` and `.json`, `controls.json`, `holdout.json`, `final.json` and `.md` | never: they name tasks of the test or holdout split | reads |
| the Compass bundle of `traces` | reads its insights; the bundle holds dev trajectories, unmasked, and stays out of git | makes it, and runs Compass on it |

### The experimenter's folder

`sai-loop brief <run> --round N --out <dir> [--candidate NAME] [--insights FILE] [--review FILE]` makes a folder of **copies** outside
the run, so that what the experimenter must not see is not within its reach, and not only unmentioned in its prompt:

| in the folder | what it is |
|---|---|
| `agent/` | a copy of `round-N/agent/`; with `--candidate`, of that candidate's agent folder (which `card` seeded): the copy to edit |
| `dev-tasks/<id>/instruction.md` | each dev task's instruction, and nothing else of the task |
| `ETHOS.md` | the run's ethos |
| `LOG.md` | made from the cards and decisions: for each round the candidates (lever, hypothesis, change), the compare's decision word, what was decided, and the run's notes that hold no digit (a number in a note could be a score: the notes left out are counted on stdout). It is never the run's own LOG.md |
| `CARD.md` | with `--candidate`: its lever, hypothesis, change and evidence, and the surfaces of its lever |
| `insights/<file>`, `review/<file>` | the files given with `--insights` and `--review`: the Compass insights on dev trajectories, and the trace review the team chose (UTF-8 text, at most 2,000,000 bytes) |
| `BRIEF.md` | what to do, and what not to |
| `.claude/settings.json` | Claude Code settings for the experimenter's session: `permissions.deny` for reading, writing or naming the run's folder, the folders of the dev, test and holdout tasks and the suite that `rules.yaml` names (the held-back tasks live outside the run, so a rule on the run alone would leave them one `cat` away), and for running the engine; the same rules, with placeholders for the folders and the file, are in `settings-experimenter.json`. They bind the assistant's tool calls and not every way a shell can reach a path: a sandbox is the stronger control |

It refuses a folder inside the run or holding it, one that is not new or empty or that git would track, a file given that lies inside the
run or is named like a file of it (a compare, a scan, `rules.yaml`, the ledger, the log: `brief-source`), any file or file name that holds the id, an expected value or eight words of a
test or holdout task (`leak`), a frozen item that changed, and a closed round; and it leaves nothing behind. The experimenter's session is
started with this folder as its working folder. `settings-orchestrator.json` is for the session that drives the loop: it makes
Claude Code ask the person at the prompt before `sai-loop accept`, `holdout` or `rescope` and before any command that carries a flag that stands for a person (`--approved`, `--by-judgement`, `--endpoint-cleared`, `--attempts-override`, `--early`, `--controls-floor` of `init`, `--again` of `compare`, `controls` and `final`, and `--without-controls` of `compare`); each of those steps also needs `--by ROLE` (`accept`, `holdout`, `rescope`, `controls` and a `compare --again` or `compare --without-controls` are refused without one), which is recorded in the decision, the holdout read, the rules history, the controls record, or the compare record and its ledger entry. A flag is written whole: every parser here refuses an abbreviation of a long option (exit 2, `unrecognized arguments`), since argparse would otherwise take `--with` for `--without-controls`, and the rule, which reads the flag in the command's text, would not ask.

What the engine does hold to: no text of a held-back task in `scan-diff`'s report or in LOG.md; every change a candidate
makes on one lever's surfaces and no other; nothing frozen changed; a candidate accepted is the candidate that was scanned
and measured.

## Limits

| limit | value | what it bounds |
|---|---|---|
| hypothesis | `600` | characters of a card's hypothesis |
| change | `1200` | characters of a card's change |
| note | `1000` | characters of a `log` note |
| reason | `600` | characters of a `--again`, `--early` or `--by-judgement` reason |
| evidence ref | `200` | characters of an evidence ref |
| candidate name | `40` | characters of a candidate's name |
| rounds | `50` | the most `--rounds` takes |
| candidates a round | `4` | the most `--candidates` takes (2 by default) |
| words in a shingle | `8` | the words that make an instruction's shingle |
| id characters | `4` | the shortest id that is protected |
| expected-value characters | `8` | the shortest expected value that is protected |
| common shingle tasks | `3` | the fewest tasks that share a shingle for it to be left out as boilerplate |
| common shingle share | `0.5` | the share of tasks that must share it too |
| findings shown | `50` | the findings `scan-diff` prints (scan.json keeps all) |
| files listed | `20` | the files `verify-frozen` names for one item |
| label characters | `120` | characters of a summary's `job`, `arm` and `void_reason` |

What the scan cannot see: numbers and booleans in `expected.json`; strings shorter than the limits above (the `protected:`
line counts the expected values it skipped); **a paraphrase** of an instruction, an expected value or a solution, since only the same
words are found (a clean scan is not proof that nothing was copied); a translation; a homoglyph from another script (a Cyrillic `e`
in `refund`); ROT13, hex, compression or any other transform that is not listed above; text whose words are not separated by spaces; a
verifier's own code beyond `expected.json`; and what an experimenter learns by
running the agent on the held-back tasks, which is why it must never have them. A finding names a held-back task's id, which
tells the experimenter that the id exists: where ids are themselves sensitive, show it the findings without that column.

## When the engine refuses

Every refusal is one of these, and its message says what to do instead. It never repeats the text of a task.

| refusal | refused when | what to do |
|---|---|---|
| `folder-not-empty` | the run's folder has files in it | choose a new folder |
| `folder-tracked` | git would track the run's folder | add it to .gitignore, or choose a folder outside the repository |
| `git-unknown` | a `.git` is at or above the run's folder and git can't say whether it would track it (it timed out, isn't there, or exited with an error such as "dubious ownership") | make git answer, or choose a folder outside the repository: the check fails closed |
| `run-inside` | the run's folder lies inside the agent's or a tasks folder | choose a folder outside them |
| `not-a-run` | a folder has no rules.yaml | make the run with `init` |
| `rules-unreadable` | rules.yaml can't be read as a run's rules | restore it from your copy, or start a new run |
| `bad-input` | an argument or a file is not what the command takes (the message names which) | fix it as the message says |
| `bad-tasks` | `--tasks` is not `split=folder`, repeats a split, or lacks dev or test | write it as the message shows |
| `no-tasks` | a tasks folder holds no folder with an `instruction.md` | point `--tasks` at the folder that holds the tasks |
| `split-overlap` | two splits share a task or a folder | give each split its own tasks |
| `symlink` | the agent folder, or a candidate `accept` would carry on, holds a symlink (no reason overrides this) | replace it with the real file or folder |
| `frozen-changed` | a frozen item changed since `init` | restore it, or start a new run |
| `text` | a note, hypothesis, change or reason is empty, over its limit or not one line | write one line of plain text |
| `leak` | a text the experimenter reads holds content of a test or holdout task | remove it |
| `unknown-lever` | `--lever` is not a lever | use one of the levers |
| `one-lever` | `--lever` names more than one lever | write a card for each |
| `lever-off` | the lever's scope in rules.yaml is `no` | use a lever that is on |
| `lever-approval` | the lever is `with-approval` and the card lacks `--approved` | get the owner's approval, then pass it |
| `evidence` | an `--evidence` is not `KIND:REF` | write the kind and an id without spaces |
| `candidate-name` | the name is not letters, digits, `.`, `_`, `-` | choose a plain name |
| `candidates-full` | the round has the candidates it may | close the round with `accept`, or start a run with more |
| `card-exists` | the round has a card with that name | choose another name |
| `no-round-agent` | the round has no `agent/` yet | close the round before with `accept` |
| `no-card` | the candidate has no card | write it with `card` |
| `no-candidate-agent` | the candidate has no `agent/` folder | run `card`, then edit the copy |
| `summary-schema` | a file is not a `sai-loop/summary/1` summary | write it as the summary section says |
| `suite-mismatch` | a summary was measured on another suite | measure it again on the run's suite |
| `keep-split` | a summary is not of the test split | measure on the test split |
| `holdout-compare` | a summary is of the holdout | read the holdout through `holdout`, never through `compare` |
| `summary-agent` | a summary names an agent that is not the folder's | measure the agent in that folder |
| `round-closed` | the round has a decision | work in the next round |
| `no-compare` | the candidate was never compared | compare it, or give `--by-judgement` |
| `not-kept` | compare did not say KEEP | accept only a KEEP, or give `--by-judgement` |
| `scan-needed` | the scan is missing, found something or is out of date | scan and fix, or give `--by-judgement` |
| `candidate-changed` | the candidate changed after it was measured | scan and measure it again; no reason overrides this |
| `holdout-none` | the run has no holdout split | make a run with `--tasks holdout=<folder>` |
| `holdout-open` | the loop has not ended | finish the rounds, or give `--early` |
| `holdout-read` | the holdout was read already | give `--again` only if you must |
| `traces-needs-run` | `traces` was not given `--run` | give the run: only it can say which trials are of its dev tasks; nothing was written |
| `endpoint-not-cleared` | `traces` was not given `--endpoint-cleared` | pass it only once the model and the endpoint Compass will run against are cleared for these trajectories unmasked; nothing was written |
| `compass-unavailable` | uv isn't installed or can't be run, the network is unavailable, or uv failed before the helper started | install uv, or run where the network is up; nothing was written |
| `compass-helper-failed` | the conversion helper stopped on an exception, or without finishing | nothing was written; its message is not shown, since it may quote a trajectory |
| `final-before-holdout` | the holdout's read isn't recorded | record it with `holdout`, measure both agents on the holdout, then run `final` |
| `final-done` | the final report was written already | give `--again` only if you must: the first is kept |
| `final-split` | a summary is not of the holdout | measure both agents on the holdout |
| `final-incomplete` | a void or missing trial, unequal attempts, or every task unjudged | re-run, then run `final` again: nothing was written, so the report is not spent |
| `path-control` | a name under a folder to hash holds a control character | rename it |
| `unreadable` | a file or a folder the run freezes or reads (a task's files, the suite, the ETHOS file) has no read permission for the person who runs `sai-loop` | give read access, or take it out |
| `brief-source` | a folder or a file for `brief` is, or lies inside, the run (or holds it), or a file is named like one of the run's | give files, and a folder for the brief, that are not the run's |
| `summary-unregistered` | a summary is not in the run's ledger, or has changed since `summarize` wrote it | summarise the job again into a new file |
| `agent-unrecorded` | a summary doesn't say which agent was measured (no copy of the project in the trials, and no `--agent`) | summarise it again with `--agent <the folder>` |
| `job-mixed-agents` | a job's trials ran different versions of the project, or only some hold the copy | run one job for each agent |
| `job-agent-differs` | the job ran an agent that is not the folder named with `--agent` | summarise the job that ran the folder, or name the folder that was run |
| `job-mixed-tasks` | a task's trials hold different content hashes | run the job again on tasks that did not change |
| `tasks-differ` | the two jobs compared ran different versions of a task | measure the one that ran the other version again |
| `runner-differs` | the two jobs ran with another model, and the candidate's lever is not the model | measure the candidate again with the baseline's model |
| `duplicate-trial` | one trial (one `result.json` id) is in two folders of a job | remove the copy, or run the job again |
| `attempts-not-registered` | a task has more trials than `rules.yaml` registers | run the job as registered, or give `--attempts-override REASON` |
| `controls-names` | `controls` was not given each of oracle, nop, abstain, echo and cite-all once as `NAME=FILE` (or names another control, or gives one twice) | give each once; `baseline=FILE` is the one more, optional |
| `controls-arm` | a control's summary was made for another arm, or from a job that ran another agent than the control's (`oracle`, `nop`, `sai_controls:Abstain`, `:Echo`, `:CiteAll`) | give the summary of the job that ran it, summarised with `--arm <the control>` |
| `controls-options` | a control's job ran the agent with kwargs (`--ak`) or an import path | run it again with neither, as the export wrote it, and summarise again |
| `controls-env-suite` | the test split's suite.json is not in the run, lists no controls, or lists an entry that is no folder name with two sha256 | start a new run from a current export of the test split |
| `controls-code-changed` | `sai_controls.py` or `pool.json` is missing or hashes to another value than the frozen suite names | restore the export's files; nothing was copied |
| `controls-env-out` | the `--out` folder exists (a link too), or its parent does not | give a folder that does not exist, in one that does |
| `controls-incomplete` | a control has no trial that isn't void for a task of the test split | run what is missing (one attempt is enough), summarise again, record again |
| `controls-broken` | the oracle does not pass a task, or nop passes one: the task is broken | fix the eval with the experts and start a new run; nothing was recorded |
| `controls-exist` | the run's controls were recorded already | give `--again REASON`: the first record is kept beside the new one |
| `controls-edited` | `controls.json`'s hash is not the ledger's | record the controls again with `--again REASON` |
| `controls-tasks-differ` | the controls ran other versions of a task than each other, or than the baseline | run them again on the tasks the baseline ran |
| `compare-exists` | the candidate already has a compare record | give `--again REASON`: the first record is kept beside the new one |
| `compare-edited` | the compare record's hash is not the ledger's | compare again with `--again REASON` |
| `rescope-unmeasured` | the open round has a candidate that was not measured | compare it, or close the round with `accept --none`, then rescope |
| `rescope-interrupted` | a rescope stopped part-way (`frozen/rescope.pending.json` is there) and a file it changes is neither as the rescope found it nor as it leaves it, or the journal can't be read | restore `rules.yaml` and `frozen/` from your copy of the run, then run the command again |
