# What makes a good set: the checklist

A set is worth gating releases on when it covers what users ask, asks it at the turns they ask it, keeps what is tested
apart from what was tuned on, is big enough to tell a change from noise, and rests on labels two experts agree on.
This page says what to aim for, then lists every rule check holds a set to and every refusal the engine gives.

## Coverage and slices

- **Targets** say how many eligible cases each kind needs, in which split (plan.md). Cover the personas, jobs and
  domains users bring, in the share they bring them; `per: persona` gives one row per value.
- **Slices** cut the set: `reported` slices get their own row of results on the card, `tracked` ones are counted. The
  engine adds `unaccented` (questions typed without Vietnamese marks), `negative:<kind>` and `has_tool_history`.
- **The card counts what left:** cases the experts rejected, were unsure of or retired, by slice, so a test that came
  to lean easy shows it.

## Negatives

Cases whose right behaviour isn't a plain answer: a made-up document to abstain on, a mix of a real and a made-up one
to answer partly, a question resting on a repealed law or one not yet in force, a form's number mistaken for a law's.
packs/vn-legal.md lists each kind and what it expects. Spread them across test and holdout, and type some without
Vietnamese marks: users do.

## Positions: the same question at turn 1 and at turn k

A conversation that `inherits` a qa case asks its question again at turn k (5 unless the target says otherwise),
after lead-ins replayed from real sessions or written. The pair, turn 1 against turn k, measures what the history
costs, paired on the same question. An expert confirms the lead-ins leave the answer as it is (`history_neutral`). A
history turn of 8 words or more is an isolation key, so conversations replaying one history stay in one split; mined
tool results are replayed as mined, up to 2,000 characters.

Laban et al. (2025) found models do worse in multi-turn conversation than on the same task asked in one turn, which is
why the paired positions are worth their cost.

## Isolation

- **Clusters** are the cases that aren't independent of one another: the same question or long history turn (folded),
  the same source candidate or session, an article their required or acceptable evidence rests on, a declared
  `cluster`, or a link (`inherits`, `variant_of`, `derived_from`). split assigns whole clusters, seeded.
- **When one cluster grows too large** (ISO-cluster-large), most cases cite one article besides their own: set
  `splits.cluster_by: primary_article` (only the first required reference's article clusters).
- **Near-duplicates** (word 3-grams overlapping at 0.8 or more) in two splits are a warning: they leak an answer.
- **Labels move clusters:** the signed evidence can join clusters split apart on drafts. check says so
  (ISO-cluster-across), and `split --reconcile` moves the newly joined cases whole. The holdout is frozen by content,
  and an exported case never moves.

## Sizes, with worked numbers

At 95% confidence and an expected pass rate of 80%:

- **An interval on a pass rate:** 62 eligible cases give ±10 points, 246 give ±5.
- **A paired drop** (McNemar's test at 80% power): 116 cases show a 10-point drop with 15% of pairs discordant, 312 a
  5-point drop with 10%.
- **Agreement:** 88 double-labelled cases measure κ within ±0.15, 196 within ±0.10.
- **The design effect:** cases in one cluster count as fewer: each size is multiplied by the mean cluster size, so 62
  cases in clusters of 2 need 124.

Miller (2024) sets out why an eval's score needs its standard error, why related questions call for clustered errors,
and why two models compared on the same questions should be compared paired.

## Agreement

- **A blind double share** of each label sheet (the plan's `double_share`, 0.2 by default) goes to two experts who
  can't see the drafts. It is drawn stratified by draft behaviour, one of each behaviour first: a share that held one
  behaviour only would leave κ undefined.
- **κ on behaviour** (Cohen 1960: agreement corrected for chance) must reach `kappa_min` (0.70); the card gives its
  cluster-bootstrap interval, and check warns below 50 pairs. Evidence agrees when the articles two experts require
  overlap by `jaccard_min` (0.8) or more (sheets.md has a worked example).
- **Disagreements go to an adjudicator,** who is neither labeller. A case with a dispute is never eligible until it is
  decided.

## The paired comparison

Compare two versions of the agent on the same eligible cases, case by case: the cases one passes and the other fails
are what tells them apart. Two pass rates measured on different cases differ by chance far more often than they seem
to.

## The card

card.md states the gate, the coverage against the plan, then the questions of Datasheets for Datasets (Gebru et al.
2018): motivation, composition, collection, labelling, uses, distribution and maintenance. Every number on it is the
engine's. A gate passed on thin agreement says so on its line: "Gate: passed, κ on 5 pairs, no interval" (the
AGR-few-pairs, AGR-kappa-low-bound and AGR-not-measured warnings).

## Rules

check reports every problem by one of these rules. An error blocks the gate; a warning must be read. A rule marked "(a
warning in dev)" is an error for a case in test or holdout, and a warning for one in dev or not split yet: the gate
counts only test and holdout cases.

### Integrity

| rule | severity | what it holds |
|---|---|---|
| INT-source-changed | error | a pinned source no longer holds the bytes it was added with |
| INT-derived-changed | error | a file the engine wrote was changed by someone else |
| INT-pack-version | error | the set was made with another version of its pack |
| INT-label-chain | error | labels.jsonl's chain doesn't hold: an event was changed, dropped or moved after merge wrote it |
| INT-sheet-unmerged | warning | a sheet in sheets/returned/ that set.json doesn't record as merged |

### Schema

| rule | severity | what it holds |
|---|---|---|
| SCH-yaml | error | a file that isn't UTF-8 YAML, or a case that isn't a mapping |
| SCH-duplicate-key | error | a key given twice in one mapping |
| SCH-not-nfc | error | text that isn't NFC (composed accents) |
| SCH-unknown-field | error | a field the case format doesn't have |
| SCH-missing-field | error | a field the case's kind needs, absent or empty |
| SCH-engine-owned | error | a field only the engine writes, in a draft |
| SCH-bad-value | error | a value outside the field's range |
| SCH-duplicate-id | error | an id used twice: a case's in the set, or a rubric item's or a check's in its case |
| SCH-undeclared | error | a persona, domain, job, slice, kind, tool or list the plan doesn't declare |
| SCH-behavior-evidence | error | an answer without the evidence it rests on, or a claimless behaviour with required or acceptable evidence |
| SCH-check | error | a typed check of an unknown type, or without the fields its type needs |
| SCH-reserved-kind | error | a kind reserved for a later version |
| SCH-ref | error | an evidence reference the pack can't read |
| SCH-inherits-expected | error | an inheriting conversation writing what it takes from its parent: expected beyond rubric items and checks, negative, as_of or as_of_mode |
| SCH-variant-expected | error | a variant writing its own expected: it takes its parent's |
| SCH-copies-value | error | a copies_value check whose value is a mask token, or isn't in the user's words at its from_turn |
| SCH-link | error | an inherits, variant_of or derived_from that names no compiled case, names one of the wrong kind, names a case that didn't build, or makes a cycle |

### Conversations

| rule | severity | what it holds |
|---|---|---|
| CNV-numbering | error | a conversation's turns are not numbered 1 to N |
| CNV-target | error | the last turn isn't a user turn without a reply, or an inheriting conversation's last turn doesn't ask its parent's question |
| CNV-replay-reply | error | a replayed history turn without the assistant's reply |
| CNV-live-reply | error | a live conversation with a written reply or tool call |
| CNV-k-past-end | error | a session that doesn't hold every turn up to the conversation's k |
| CNV-log-altered | error | a message given as the user's own words (origin log or import) that its source doesn't bear out |
| CNV-replay-cut | warning | a replayed answer, or a tool call's arguments or result, that mining cut short |
| CNV-tool-undeclared | warning | a tool in a replayed history the plan's agent tools don't name |
| CNV-history-reused | warning | one history replayed by more than a fifth of a split's conversations |

### The plan

| rule | severity | what it holds |
|---|---|---|
| PLN-missing | error | a part of the plan still to fill in (a TODO, or a field left out) |
| PLN-bad-value | error | a plan value outside its range |
| PLN-target-below-n | warning | a target's min below the cases its stats need |

### Build

| rule | severity | what it holds |
|---|---|---|
| BLD-unknown-from | error | a draft's `from` names no candidate |
| BLD-from-kind | error | a draft's `from` names a candidate of the wrong kind for the case |
| BLD-not-clean | error | a candidate's text used word for word though the engine didn't mark it clean |
| BLD-duplicate-question | warning | two cases asking the same question (folded), with no link |

### Privacy

| rule | severity | what it holds |
|---|---|---|
| PRV-detector | error | personal data the masker finds, in a text a case carries |
| PRV-mask-token | warning | a mask token (`<phone>`, `<name>`) left in a case's text |
| PRV-name-personal | error | personal data in the name of the set's folder or a cases file |
| PRV-hidden-candidate | error | a stored candidate holding a name privacy.yaml hides: run mine and import again |

### Documents

| rule | severity | what it holds |
|---|---|---|
| DOC-not-in-corpus | error | a document the corpus map doesn't hold (a warning in dev) |

### Isolation

| rule | severity | what it holds |
|---|---|---|
| ISO-cluster-large | warning | one cluster of cases (same question, source or article) holds more than a tenth of the set |
| ISO-key-across | error | one question, or history turn of 8 words or more, folded, in two splits |
| ISO-cluster-across | error | a cluster of cases in two splits, on the current evidence: run `split --reconcile` |
| ISO-near-duplicate | warning | near-duplicate questions in two splits |
| ISO-split-share | warning | a split more than 5 points off the plan's share |
| ISO-holdout-changed | error | a holdout case whose content changed after it was frozen: restore it, or retire it and draft anew |
| ISO-case-missing | error | a holdout or exported case whose draft no longer builds (deleted or renamed): restore it, or retire it on a sheet |

### Eligibility

| rule | severity | what it holds |
|---|---|---|
| ELG-not-eligible | error | a case in test or holdout that isn't eligible: the message says why |
| ELG-unknown-labeller | error | a label event from an id the plan's labellers don't list |
| ELG-future-review | error | a case reviewed on a date after today |
| ELG-dev-unsigned | warning | dev cases holding unsigned items: results on dev rest on drafts |
| ELG-accept-all | warning | a labeller with 50 or more item events on rows whose drafts showed, every one an accept |

### Agreement

| rule | severity | what it holds |
|---|---|---|
| AGR-double-share | error | the share of labelled cases labelled twice, blind, below the plan's double_share |
| AGR-kappa | error | κ on behaviour below the plan's kappa_min, or undefined |
| AGR-kappa-low-bound | warning | the low bound of κ's interval below the plan's kappa_min, or no interval |
| AGR-few-pairs | warning | fewer than 50 double-labelled pairs |
| AGR-not-measured | warning | a plan whose double_share is 0: the experts' agreement isn't measured |

### Coverage

| rule | severity | what it holds |
|---|---|---|
| COV-below-min | error | fewer eligible cases than a target's min |
| COV-below-target | warning | fewer eligible cases than a target's target |
| COV-plan-n | warning | a target's min below what its stats need, clusters counted |
| COV-slice-n | warning | a reported slice whose eligible cases are below the n its stats need |

### Time

| rule | severity | what it holds |
|---|---|---|
| TIM-expired | error | a case past its expires_on (a warning in dev) |
| TIM-as-of-future | warning | a case judged at a date after today |
| TIM-status-snapshot | warning | a case judged at a date after the status table was added |

### The vn-legal pack

| rule | severity | what it holds |
|---|---|---|
| VN-status-missing | warning | no status table, so no evidence is checked to be in force |
| VN-status-old | warning | a status table older than the plan's status_max_age_days |
| VN-not-in-force | error | required or acceptable evidence not in force on the case's as_of (a warning in dev) |
| VN-stale | error | a case judged now whose evidence is no longer in force today (a warning in dev) |
| VN-fake-doc-held | error | a fake_doc case naming a document the status table holds (a warning in dev) |
| VN-fake-doc-ascii | warning | no fake_doc case types its number without Vietnamese letters |
| VN-repealed-not-ended | error | a repealed_doc case naming a document still in force on as_of (a warning in dev) |
| VN-held-unheld-behavior | error | a held_unheld case not expecting a partial answer (a warning in dev) |
| VN-held-ascii-behavior | error | a held_ascii case not expecting an answer (a warning in dev) |
| VN-form-number-abstain | warning | a form_number case expecting the agent to abstain |
| VN-negative-expected | error | a negative case whose behaviour, premise or as_of_mode isn't what its kind expects (a warning in dev) |
| VN-as-of-missing | error | no as_of: the date the law is judged at, in the case or the plan |
| VN-pin-after-as-of | error | required or acceptable evidence pinned to a version after as_of |
| VN-required-forbidden-overlap | error | the same provision required (or acceptable) and forbidden (a bare forbidden reference covers every version) |
| VN-ref-grammar | error | not a provision reference: a canonical document number, then #path (d5.k2.a), then @YYYY-MM-DD |
| VN-not-canonical | error | a document number with a canonical form written another way: write that |

## When the engine refuses

A refusal changes nothing and exits 2. Its message says what to do instead, and never repeats personal data it found:
it names the kind, the file and the row.

| refusal | the message, and what to do |
|---|---|
| `folder-not-empty` | {path} isn't empty: choose a new folder for the set |
| `folder-tracked` | {path} is inside a git work tree and not ignored: add it to .gitignore, or choose a folder outside the repository |
| `git-unknown` | git can't say whether it would track {path} ({why}): a set holds masked user text and must stay out of git, so make git answer there (`git status` shows what it objects to; if it objects to the repository's owner, `git config --global --add safe.directory <the repository>`), or choose a folder outside any repository |
| `unknown-pack` | there is no pack {pack}: the packs are {packs} |
| `not-a-set` | {path} holds no set.json: make the set with `sai-evalset init` first |
| `set-schema` | {path} was made by another version of sai-evalset (schema {schema}): use that version, or make a new set |
| `label` | the label {problem}: give one line of plain text, at most {most} characters, with no personal data or link |
| `name-personal` | {what} holds personal data ({kinds}): rename it and try again |
| `source-changed` | {name} changed since it was added as {sid}: export it to a new file and add that one |
| `json-too-large` | {name} is over the {max_mb} MB a .json file is read whole: export JSON Lines (one trace per line) instead |
| `trace-format` | the export can't be read ({message}): export the traces again, each with its observations, as Langfuse writes them |
| `missing-column` | {name} has no column {column}: its columns are {columns} |
| `formula-cell` | {name} row {row}, column {column} holds a formula: save the file with values only and import it again |
| `bad-map` | --map {problem}: write field=column pairs, such as question=Câu hỏi,answer=Trả lời |
| `bad-input` | {name}: {problem} |
| `unknown-id` | there is no candidate or case {ident}: `list` shows the candidates, build/set.jsonl the cases |
| `unknown-cell` | the plan has no target {cell}: its targets are {cells} |
| `pool-too-small` | {cell} needs {wanted} more, and only {left} unused candidates fit it: draw those with --n {left} (this refusal drew nothing), and ask the data owner for more exports or questions |
| `sampled-exists` | {path} exists: edit it, or delete it to sample again |
| `sampled-enough` | {cell} has {drafted} drafts, its target: draw more with --n N, or leave it |
| `no-splits` | no case has a split yet: run `split` first |
| `stale-build` | build/set.jsonl isn't what the drafts compile to now: run `build`, read what it reports, then issue the sheets |
| `labeller` | {what}: give the plan's labeller ids (L1, L2…), experts for label and confirm, an adjudicator to adjudicate |
| `sheet-unknown` | {name} isn't a sheet this set issued: return the .xlsx the engine wrote, with its hidden tabs |
| `sheet-merged` | {name} ({sheet}) was merged before: nothing more to do, or issue a new sheet for more labels |
| `sheet-rows` | {name}: rows were added, removed or reordered, or a locked cell changed: return the sheet as issued, with only the editable cells filled |
| `sheet-stale` | {name}: the drafts of {cases} changed since the sheet went out: issue a new sheet for them |
| `sheet-values` | {name}: {cells}: fix those cells and return it |
| `split-across` | one cluster of cases sits in two splits, {cases}: run `split --reconcile` to move it whole |
| `split-frozen` | one cluster of cases sits in two splits that can't move (holdout, or exported), {cases}: retire one side (a `retire` action on a sheet) or change its evidence so the clusters part |
| `lead-ins-too-few` | {cell} needs {wanted} clean turns as lead-ins and only {left} fit: write the lead-ins yourself (user and assistant text), or ask the data owner for more exports |
| `histories-too-few` | {cell} needs {wanted} histories, and the mined turns give only {left} that keep at most {share} of its conversations in one cluster: draw those with --n {left} (this refusal drew nothing), then write the lead-ins of {write} conversations yourself (user and assistant text), or ask the data owner for more exports |
| `check-errors` | check reports {n} errors: fix them (run check), then export |
| `holdout-flag` | the holdout leaves its custody only with --holdout: add it if its owner agreed |
| `no-corpus-map` | beir needs inputs/corpus_map.csv: add it with `inputs --kind corpus_map` |
| `beir-unmapped` | {n} required or acceptable refs have no corpus id at --level {level}: add them to the corpus map, or export at --level document |
| `harbor-options` | release {release} already holds harbor/{name}, made with other options ({differs}): a frozen release never changes, so export under another --name, or give the options it was made with |

## Sources

- Gebru, T., et al. (2018). Datasheets for Datasets. arXiv:1803.09010. https://arxiv.org/abs/1803.09010 (read 2026-11-21)
- Miller, E. (2024). Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations. arXiv:2411.00640. https://arxiv.org/abs/2411.00640 (read 2026-11-21)
- Laban, P., et al. (2025). LLMs Get Lost In Multi-Turn Conversation. arXiv:2505.06120. https://arxiv.org/abs/2505.06120 (read 2026-11-21)
- Cohen, J. (1960). A Coefficient of Agreement for Nominal Scales. Educational and Psychological Measurement, 20(1), 37–46. https://doi.org/10.1177/001316446002000104 (read 2026-11-21)
