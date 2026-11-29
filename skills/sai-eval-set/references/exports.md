# Exports: what a release holds, and how each format maps a case

`export <set> --format chat|beir|langfuse|rag-eval|harbor [--split dev|test|holdout] [--holdout] [--level …]` freezes one
split's cases in a release and writes them as a runner reads them. It sends nothing: the team uploads the files, or
runs the tasks.

## Releases

- **First, the gate.** export writes the card, which runs check, and refuses while check reports errors
  (`check-errors`). The holdout leaves its custody only with `--holdout`, when its owner agreed (`holdout-flag`).
- **Which cases.** A test or holdout export takes its split's eligible cases (after a clean check, every one but the
  retired); a dev export takes every dev case, and each case's metadata says where its labels come from.
- **What a release holds.** release/<v>/ holds cases-<split>.jsonl, copies of card.md, card.json and check.json, a
  folder per format, and manifest.json: `{release, made, engine, pack, seed, label, split, content_sha, labels_head,
  sources: [{id, kind, sha256}], files: {path: sha256}, skipped: {what: n}}`, and `harbor: {<name>: {options, inputs,
  tasks, left_out}}` once a harbor export is in.
- **Versions.** A release's content_sha covers the split's cases, labels.jsonl's head, the engine's and pack's
  versions, inputs/corpus_map.csv's and inputs/status.csv's bytes and the plan's purpose: an export whose content a
  release already holds adds its format to that release, and any other makes v<N+1>. A frozen release's files never
  change.
- **Frozen.** Every file is written as the engine's own, so check reports one changed (INT-derived-changed), and the
  exported cases never move again (`split --reconcile` refuses to move them).

## The formats

| format | for | it writes | the team supplies |
|---|---|---|---|
| `chat` | replaying conversations, in any chat runner | chat/<split>.jsonl, and chat/<split>.script.jsonl for live conversations | the files the documents name |
| `beir` | retrieval, scored by Recall@k and nDCG | beir/<level>/queries.jsonl, qrels/<split>.tsv and forbidden.tsv | corpus.jsonl |
| `langfuse` | experiments in the team's Langfuse | langfuse/dataset.json, items.jsonl and items.csv | the upload, through Langfuse's SDK or API |
| `rag-eval` | the NVIDIA RAG Blueprint's evaluation, which scores answers with RAGAS | rag-eval/train.json and id_map.json | corpus/, the files the contexts name |
| `harbor` | running the agent on each qa case under Harbor, with a verifier that scores its reply | harbor/<name>/suite.json, tasks/<case_id>/ and controls/ | the agent's image or environment folder, and a harness that writes the artifact contract |

### chat

One record per qa case and replayed conversation: `{messages, metadata}`.

- **Messages.** A qa case's question is one user message. A replayed history turn is the user's message; then, when it
  called tools, the assistant's tool calls (ids `call_<turn>_<i>`, the arguments as mined or written) and one tool
  message per call, in call order, holding its result (mined results are kept up to 2,000 characters) or "" for a call
  that never returned; then the assistant's reply. The last message is the question asked.
- **Documents.** A user message that rests on documents carries them: `attachments: [{type: document, corpus_id, name,
  role}]`. The team's runner supplies the files the corpus ids name.
- **Metadata.** case_id, kind, split, release, target_turn, persona, domain, job, slices, as_of, as_of_mode, expected
  and label_origin.
- **Live conversations** go to chat/<split>.script.jsonl, `{user_turns: [{n, content, attachments}], metadata}`, for a
  runner that plays each user turn against the agent.

### beir

From the split's retrieval cases, drafted and derived: queries.jsonl (`{_id, text}`), qrels/<split>.tsv (a header
`query-id corpus-id score`, required references 2 and acceptable 1, the higher when both), and forbidden.tsv beside
them, the pairs a retriever should rank low.

- **The level** is the unit corpus.jsonl holds, and `--level` is required: `document` (the reference's document's row
  in the corpus map), `article` (its article's row: a reference naming no article has none) or `provision` (its row
  pinned to the version the status table has in force on the case's as_of, else as written).
- **Every required and acceptable reference maps**, or nothing is written (`beir-unmapped`): add the rows to the corpus
  map, or export at `--level document`. A forbidden reference with no corpus id, or with one the query's qrels hold, is
  left out and counted in the manifest's skipped, and so is a query with no required or acceptable reference.
- **Where it runs:** NeMo Helix's retrieval evaluation reads a BEIR fileset of corpus.jsonl, queries.jsonl and
  qrels/test.tsv, and scores it by nDCG and recall among other metrics; a test export's folder is that fileset once the
  team adds corpus.jsonl.

### langfuse

- **dataset.json** is the body of a create-dataset request: name `eval-sets/<the label's slug>/<release>/<split>` (the
  slashes show it in folders), description (the plan's purpose, masked) and metadata (engine, pack, release, split,
  content_sha).
- **items.jsonl** holds one create-dataset-item request per case: datasetName; id `<slug>-<release>-<case_id>`, at most
  255 characters (the slug is cut first); input (a qa case's question, a conversation's mode and messages, a retrieval
  case's query, with the documents it carries); expectedOutput (behavior, premise, reference_answer, evidence, rubric,
  checks); metadata; status ACTIVE; and sourceTraceId, only when the question is the user's words as logged and the
  trace's id isn't hashed.
- **items.csv** holds input, expected_output and metadata as JSON, for the UI's import.
- **Uploading again updates.** Langfuse upserts an item on its id, so uploading a release again updates its items. An
  item's id is unique in a Langfuse project: give each set its own label, or a second set's upload overwrites the
  first's items of the same release.

### rag-eval

- **train.json** is a JSON array of `{id, question, answer, is_impossible, contexts}`: ids 0 to n−1 in case-id order
  (id_map.json turns them back into case ids), the reference answer as answer, is_impossible when the agent should
  abstain, and a context `{filename}` for each required reference's document, as the corpus map names its file.
- **Left out and counted:** a qa case without a reference answer, and a reference whose document has no file name in
  the corpus map. Only qa cases are written.
- **Both files are ASCII,** every other character escaped: the Blueprint's driver opens train.json in the system's
  encoding.
- **The driver** (the Blueprint's scripts/eval/evaluate_rag.py) reads question, answer and id; contexts and
  is_impossible follow its conversion guide, for runners that read them. The Blueprint's repository was archived on
  2026-11-05 and is no longer maintained: the file stays a plain question-and-answer set other RAGAS runners can read.

### harbor

`export <set> --format harbor (--image REF | --environment DIR) [--mcp FILE.toml] [--agent-timeout 600]
[--agent-network public|allowlist] [--allowed-host HOST …] [--name default]` makes each eligible qa case of the split a
task for Harbor 0.27.0, and a deterministic verifier that scores an agent's reply as cases.md defines evidence and typed
checks. It is the engine's reference scorer for them. Nothing is run or sent: the team runs
`harbor run -p release/<v>/harbor/<name>/tasks -a <agent>` itself, naming its agent (one of Harbor's, or its own adapter;
`harbor run --help` lists them). Harbor's default agent is the oracle, which reads the reference answer, so a run without
`-a` tests no agent and every task scores 1: `-a oracle` and `-a nop` are controls (see Running it). Harbor's telemetry is on
by default: set `HARBOR_TELEMETRY=0`.

- **What is exported.** qa cases only: a conversation or retrieval case is counted in the manifest's skipped, not written.
  A qa case whose reference answer fails its own verifier (it holds a text a `must_not_contain` check forbids, say) is left
  out and counted, and suite.json's `left_out` says why. The cases are the split's eligible ones, as the other formats take
  them, and a dev export carries each case's `label_origin`.
- **A task** is release/<v>/harbor/<name>/tasks/<case_id>/:
  - `instruction.md`: the question exactly as the set holds it (a case's documents are named in suite.json: the team's
    environment supplies the files, as for chat);
  - `task.toml`: the task named `<the label's slug>/<case_id>`, the agent's timeout and network, the environment (the image,
    or the folder in environment/, and the MCP servers), a separate verifier with its network off, and the case's facets;
  - `solution/`: the oracle, Harbor's `oracle` agent. `solve.sh` copies `final-answer.txt`, the reference answer with each
    required reference it doesn't cite written in the pack's citation form (and a text any `must_contain` check still
    lacks), and `tool-calls.jsonl`, the calls the `tool_called` checks need, into /logs/artifacts/;
  - `tests/`: `verify.py` (the verifier: the standard library alone, with the few engine functions it needs copied and
    held to the engine's by a parity test), `expected.json`, `test.sh`, and a Dockerfile that bakes them into the
    verifier's own image, which Harbor runs apart from the agent, with no network. The image is pinned by digest
    (`python:3.12-slim@sha256:a6e34c598f2467ed0e9a8d349809fcd8b5c603269512df273a0bb1784edc11b1`, the index digest of 3.12.15 on Debian trixie, so it builds on every platform
    the tag does): a tag moves, and a verifier must be the same next month. suite.json records it (`verifier.image`); to
    move it, change `VERIFIER_IMAGE` in the engine after reading `docker buildx imagetools inspect python:3.12-slim`.
- **Where it writes.** The tasks hold the set's masked questions, so the export refuses a set that git would track (a set
  moved into a work tree and not ignored: `folder-tracked`) and one git cannot be asked about (`git-unknown`), and writes
  nothing.
- **What the agent sees.** Harbor gives it instruction.md and its environment. It uploads solution/ only for the oracle and
  runs the verifier in an image of its own, so the agent never holds the reference answer, the evidence or the named lists
  that expected.json carries.
- **suite.json** (`sai-evalset/harbor-suite/1`) names the label, release, split, content_sha, pack, as_of and engine, the
  verifier's contract and sha256, the binding options, the controls (their folder, agents and sha256s: see the controls
  below), and for each case its task folder and name, behaviour, facets, cluster, the reward keys that gate it, the checks
  left unscored (with why) and its documents. A later tool that hashes
  suite.json and the tasks folder holds the suite as it was exported.
- **The options bind the suite.** `--image` (a Docker image) or `--environment` (a folder with the agent's Dockerfile or
  docker-compose.yaml, copied into every task: at most 200 files and 8 MB, no links, the rest belongs in the image; a file
  is measured before it is read; build junk (`__pycache__` and `.venv` folders, `.pyc` files, `.DS_Store`), version control
  (`.git`, `.hg`, `.svn`, `.bzr`) and what the folder's `.dockerignore` excludes, read as Docker reads it, are left out and
  count toward no limit, while the Dockerfile, the `.dockerignore` and docker-compose.yaml always stay. Every task holds a
  copy, so a file that looks like a secret is refused, never read out: by its name (`.env`, `.env.*`, `*.env`, `id_rsa*`
  and the other SSH keys, `*.key`, `*.p12`, `*.pfx`, `*.jks`, `.netrc`, `.pypirc`, `.git-credentials`, `.htpasswd`, or any
  file in `.aws/`, `.ssh/`, `.gnupg/`, `.kube/`, `.docker/` or `.azure/`), or because it holds a private key (a `.pem` of
  certificates is fine). List it in the folder's `.dockerignore` and give the agent its secrets where Harbor runs
  (`harbor run --ae NAME=value`). A file that was executable stays executable in each task, so `RUN ./run.sh` works, and
  its name is recorded in the suite's options (`options.environment.executable`: another bit is another set of options));
  `--mcp` (a TOML file of `[[mcp_servers]]`: name, transport stdio, sse or streamable-http, url or command and args, headers;
  every task copies it, so no string of it may hold a secret: a key or token of a known shape, a user name or password in a
  URL, a credential in a URL's query (`api_key`, `token`, `key`, `sig`), a `NAME=value` or a flag such as `--api-key VALUE`
  that sets one, and a credential header. The export refuses, naming the server's field and never the value: write
  `${VAR}` (`Bearer ${TOKEN}`) and set the variable where Harbor runs. `max_tokens` and `--token-file` are not credentials);
  `--agent-timeout` (seconds); `--agent-network` with
  `--allowed-host` (a hostname, an IP address, a CIDR range or `*.hostname`) for an allowlist, which Harbor enforces only
  where its environment can; `--name` (a name of letters, digits and dashes, which a release can hold several of).
  The environment folder's files, the MCP file and the named lists the checks cite (inputs/lists.yaml, which a release's
  content_sha does not pin) are recorded by sha256 in the manifest. A second export of a name into a release that holds it,
  with other options or other lists, is refused (`harbor-options`): the release is frozen, so use another name.

#### The artifact contract (v1)

The verifier of a separate environment sees only /logs/artifacts/ of the agent's, so the harness the agent runs in
(Harbor's own agent for it, or the team's adapter) writes two files there:
- `final-answer.txt`: the agent's final reply, UTF-8 text. An empty or missing file is no answer.
- `tool-calls.jsonl`: the tool calls made to answer, one JSON object a line: `index`, `name` (the tool as the plan names
  it), `arguments` (an object, or JSON text) and `result` or `error`. An empty file says no tool was called. A missing one
  says nothing, so a tool check then fails: write the file even when no tool was called.

instruction.md holds the question and nothing about these files: the harness (not the user's words) knows where its reply
goes, so an agent run without one writes neither file and scores 0. Both files are untrusted input to the verifier: it reads at most 8 MB of the answer, tolerates a BOM and bad bytes, and counts a
log line that doesn't read as damaged (a `tool_not_called` check then fails: it cannot be ruled out).

#### What the verifier scores

It writes /logs/verifier/reward.json, a flat object of whole numbers (Harbor reads each key as a metric), and report.json,
which says why a key is 0. Each key is 1 only when the reply was shown to hold it: an empty or missing reply is 0 on every
key that reads the reply, and a tool check reads the tool log. Three keys are not of that kind: `extra_citations` is a count,
and `behavior_unchecked` and `behavior_judged` describe the case, not the reply.

| key | 1 when |
|---|---|
| `reward` | every gating key is 1 |
| `answer_present` | the answer file holds text (gating) |
| `evidence_required_cited` | the reply cites every `required` reference (gating) |
| `evidence_forbidden_absent` | the reply cites no `forbidden` reference (gating) |
| `no_unsupported_citation` | the reply cites no provision where the case expects an abstention (`abstain`, `refuse` or `refer`) and names no `required` or `acceptable` evidence (gating; 1 for any other case with a reply) |
| `citations_within_cap` | the reply makes at most 10 citations beyond the evidence the case names, and the reader read all of it (gating; see the budget below) |
| `check_<id>` | the typed check passes: one key for each check scored, and each gates the reward (`veto` is carried in expected.json, not weighed) |
| `extra_citations` | a count, never gating: the citations the reply makes beyond the evidence the case names (0 for no reply) |
| `behavior_unchecked` | the case's flag, never gating: 1 where no deterministic check covers the behaviour the case expects (below) |
| `evidence_required_read` | a diagnostic, never gating: the agent read what it cites (below) |
| `behavior_judged` | never: it is always 0 |

- **Read before citing** (`evidence_required_read`) is 1 when every `required` reference's id is in the result of a
  successful call to one of the plan's `evidence.tools`: ids are the whole matches of the plan's `evidence.id_pattern` (a
  match that runs on into a letter or digit is dropped, as `mine` drops it), or with no pattern the pack's citations, in the
  pack's reference form (a corpus map's file names are not read). A read of the article covers its clause, a read of a
  point does not cover the clause, and a pin is compared when both sides say one. The key is there only when it can be
  known: the plan names evidence tools, the case requires a reference and tool-calls.jsonl keeps results (a harness that
  keeps none, or no log, leaves the key out; report.json says why). It does not gate `reward`, and the oracle writes
  the result of one call to an evidence tool no `tool_not_called` check names, holding each required id as the pattern finds
  it (pinned to the version in force on the case's as_of when the pattern asks for a pin). suite.json's `diagnostic` lists
  the tasks that can compute it; Harbor's job-level mean counts a task without the key as 0, so read it from the trials.
- **Not judged.** Behaviour (answer, partial, abstain, clarify, refuse, refer), the premise and the rubric items need a
  judge model, which v1 has none of: `reward` 1 does not say the behaviour was right, only that the evidence and the checks
  held. `copies_value` and `max_prompt_tokens` are not scored either (a reply's copies need the user's words, and the
  contract carries no token usage); suite.json lists them for each case, and the manifest counts them.
- **Behaviour no check covers** (`behavior_unchecked`: a flag of each case in suite.json, expected.json and report.json, and
  a key of reward.json). It is false when a `must_contain` or `must_not_contain` check is scored, or when the case expects
  an answer (or a partial one) and has a `required` reference the reply must cite; otherwise nothing deterministic tells
  the expected behaviour from another reply, and it is true. A tool check, `vn.cites_in_force` and a `forbidden` reference
  say nothing of what the reply does. On such a case `reward` 1 means a reply that is not empty and broke no rule: an
  abstention that invents an answer and names no provision still scores 1. Say how many cases carry the flag when
  reporting a run; Harbor's mean of the key is their share. The next two gating keys narrow the gap.
- **Beyond the evidence.** A citation is extra when no `required` or `acceptable` reference names it, holds it or lies in it
  (the same document, a version compared only when both say one, the same path or one inside the other, or one of them
  naming the document alone). `extra_citations` counts them, and `citations_within_cap` is 0 above 10: a reply that lists
  hundreds of provisions to meet a requirement is not an answer. Where the case expects an abstention (`abstain`, `refuse`
  or `refer`) and names no `required` or `acceptable` evidence, a reply that cites any provision (a path: the document
  named alone is allowed) scores 0 on `no_unsupported_citation`.
- **What a reply cites.** For vn-legal, every provision the pack reads ("khoản 1 Điều 7 Luật số 31/2099/QH99" is
  31/2099/QH99#d7.k1) and the other ways a person writes a citation, and a reference written as the pack writes it
  (`31/2099/QH99#d7.k1@2099-04-01`, an annex path such as `15/2099/NĐ-CP#pl1.d3.k1`, `src:…`). The generic pack's ids are
  matched by their text. The reader reads:
  - Điều, khoản and điểm in any case, with or without accents ("khoan 1 dieu 7"), in either order ("Điều 7 khoản 1", "điểm a
    khoản 2 Điều 5", "Điều 5 khoản 2 điểm a"), with `và`, `hoặc` or a comma between the items of a list ("Điều 7 và Điều 8",
    "Điều 7, 8", "khoản 1, khoản 2", "điểm a, b") and `đến` or a dash for a range ("Điều 7 đến Điều 9", "Điều 7-9": every
    number between); a list or a range names at most 50 numbers, and a range longer than that keeps its two ends;
  - markdown emphasis and code marks around the words (`**Điều 7**`, `_khoản 1_`, a backtick);
  - `Đ` for Điều: `Đ7`, `Đ.7`, `Đ 7` (a D with no stroke, `D7` or `d7`, is not read);
  - a law for each run of provisions, the NEAREST one of its own sentence (a sentence ends at a full stop, `;`, `!`, `?` or a
    line break). The law's own name is part of the law and costs nothing: from its type word (Luật, Bộ luật, Nghị định,
    Thông tư …) to its number, with a `của` before it and a `số` before the number ("khoản 1 Điều 7 Luật Đất đai năm 2099 số
    31/2099/QH99", "Điều 5 của Luật số 05/2090/QH90"). What counts is the letters between the provisions and the law
    ("Điều 7 Luật A thay thế Điều 5 Luật B" gives Điều 5 to B; "Luật A (khoản 1 Điều 7) thay thế Luật B" gives the parenthesis
    to A), however many there are, with three cues: a parenthesis or a colon opened right after a law holds that law's
    provisions ("Luật A (Điều 7), Luật B (Điều 5)"), a law named inside a parenthesis that has closed is not the one the next
    provision follows ("Luật A (thay thế Luật B), Điều 7" is A's), and a "tại" or "theo" before the provisions is free. A
    tie goes to the law that follows, as the pack reads it, and a sentence with one law gives it every provision of the
    sentence, before or after it ("Theo Luật số 05/2090/QH90, thời hạn cũ được quy định tại Điều 7 và vẫn có thể áp dụng"); a
    provision in a sentence with no law is no law's;
  - a clause or a point written after the law's number, in parentheses or after a comma, goes with the article before it
    ("Điều 7 Luật số 31/2099/QH99 (khoản 1)" is 31/2099/QH99#d7.k1); with no article before it, or after an article that has
    its clause already, it is read for nothing;
  - each provision with its own law ("Điều 7 Luật A; Điều 8 Luật B"), and several provisions of one law that are not a list
    ("khoản 1 Điều 7 và khoản 2 Điều 8 Luật A": a `và` between two levels starts another citation).

  It does not read a provision with no law number in its sentence, a clause or a point of an article not named, or a number the
  path grammar cannot hold (Điều 0, Điều 07, five digits). The pack's own reader, which `mine` and `import` use, is unchanged:
  the verifier reads everything it reads and more, and tests/test_harbor_parity.py holds that.
  The reader has a budget for each reply: the first 1,000,000 characters, 5,000 provisions, 1,000 paths expanded in all (a
  citation names at most 200) and 1,000 citations kept. Past one of them it stops and reads nothing after that point;
  report.json's `citations_cut` says which, the reply scores 0 on `citations_within_cap`, and where a forbidden reference is
  named (or an abstention names no evidence) also 0 on `evidence_forbidden_absent` (`no_unsupported_citation`): what was not
  read cannot be shown absent, and padding cannot hide a citation. A reply of 7 MB of ranges took a minute and gigabytes before
  the budget; it takes under a second now.
- **Required.** A reference is cited at its path or inside it: a citation of the whole article does not meet a required
  clause. A pin is compared only when both sides say one, as prose cannot carry a version.
- **Forbidden.** A reference is violated by a citation at its path or inside it, a version only when the reply names it,
  and a forbidden document only when the reply cites one of its provisions: the pack tells the reference answer of a
  made-up or repealed document to name it, and naming a document to say it does not exist is not resting on it. A reply that
  relies on a forbidden document without naming a provision passes: that takes a judge model. In the generic pack naming an
  id counts. `acceptable` evidence neither meets nor violates anything. **Known limit:** a reply that cites a forbidden
  provision in order to refute it ("Điều 7 Luật 05/2090/QH90 đã hết hiệu lực; nay theo khoản 1 Điều 7 Luật số 31/2099/QH99")
  scores 0 on `evidence_forbidden_absent`: telling reliance from refutation takes a judge model, so a cited provision is read
  as reliance. A reference answer that refutes a repealed or made-up document names it without a provision, as the pack
  tells it to, and a team that wants agents to refute by provision needs a judge, not this key.
- **The checks** (cases.md defines them): `fold` is `exact` by default (NFC, and a run of white space is one space),
  `case` or `accents`; `tool_called` counts a failed call, and `at` makes no difference to a qa case, which has one turn;
  its `args_contain` texts are looked for in the call's arguments written as JSON with the non-ASCII text kept (an
  argument that is JSON text is read first, so a harness's `\u1ea5` is the letter) and in each string of them JSON writes
  with an escape (a quote, a backslash, a newline) as the string itself; a check whose `any_of` is not a list of texts
  is left unscored (the verifier itself raises on one, never reading it letter by letter);
  `vn.cites_in_force` fails on a provision the reply cites (or a version it names) that the status table says is not in
  force on the case's as_of, and passes on a document the table doesn't hold; without a status table it goes unscored.
- **A tool log that was not written** fails `tool_called` and `tool_not_called`; an answer that was not written fails
  every key. A verifier that cannot read its own expected.json raises, so Harbor reports an error and never a zero.

#### Running it

```bash
harbor run -p release/v1/harbor/default/tasks -a oracle -n 4 -o jobs --job-name oracle -y
harbor run -p release/v1/harbor/default/tasks -a nop -n 4 -o jobs --job-name nop -y
```

The oracle must reward 1 on every task and `nop` 0: that is what a new environment or verifier passes before the agent
runs (tests/test_harbor_integration.py does it, where Harbor and Docker are there). They are controls, not results: the
agent under test is `-a <agent>` (with its model, `-m`). Each trial's result.json holds every
reward key; Harbor's job-level mean counts a task that lacks a key as 0, so read `check_<id>` keys from the trials (their
ids repeat across cases) and the gating keys from suite.json. `harbor lint` on a task folder checks it statically.

#### Degenerate-strategy controls

`-a oracle` and `-a nop` show that a task and its verifier work: the reference answer scores 1 and doing nothing scores 0. They
do not show that the verifier can't be fooled, and a loop that keeps a change when the scores rise can keep a change that
learned the trick. So the export also writes `release/<v>/harbor/<name>/controls/`: three Harbor agents that use no model, each
a reply that is no answer, to run beside them. Read them so: a task one of them passes is weak, since a task that a refusal,
the question repeated or a handful of provisions cited at random passes does not tell a better agent from one that learned the trick.

| agent | what it replies (and an empty tool log, always) |
|---|---|
| `sai_controls:Abstain` | a polite refusal in the pack's language (Vietnamese for `vn-legal`, English for any other pack), which cites nothing |
| `sai_controls:Echo` | the instruction repeated as it is: it cites what the question itself cites |
| `sai_controls:CiteAll` | one answer that cites a window of the pool's references in the pack's citation form: as many as a reply may cite beyond the evidence (10), from a start the instruction's sha256 gives; the whole pool where it is no larger |

- **The files.** `controls/sai_controls.py` is the three classes: the standard library and Harbor's `BaseAgent` only, the
  engine's own file copied as it is, and none of them reads a task's files. They declare `capabilities.mcp_servers` and ignore any
  MCP server a task configures, since Harbor 0.27.0 refuses a custom agent that does not on such a task (every trial raised
  `does not support MCP servers`) and they use no tools. `controls/pool.json`
  (`sai-evalset/harbor-controls-pool/1`) holds `pack`, `language`, `lead` (the word that opens a list of citations), `refusal`,
  `window` (how many references a reply may cite beyond the evidence: the verifier's own cap, 10), `from` (which inputs the pool
  was made from) and `citations`, each `{ref, text}`. Both are frozen with the release: they are in
  manifest.json by sha256, an edit is found by `check` (`INT-derived-changed`), a second export writes the same bytes, and
  suite.json's `controls` holds their sha256s.
- **The pool** is the corpus map's refs, then the status table's ids the map lacks, once each, in the order of the files. A set
  with neither input (the Harbor export needs neither) pools the references the cases name, required, acceptable and forbidden,
  so that the control is there for every set; `from` says which. Each reference is written as the verifier reads a citation
  (`khoản 1 Điều 7 Luật số 31/2099/QH99`; a pinned reference or a `src:` one as it is), so the pool is what an agent that
  cites what it knows of the corpus would write. CiteAll cites a window of it, never the whole of a pool larger than the cap: a
  reply that cites more than 10 references beyond the evidence fails `citations_within_cap` whatever the case requires, so a
  control that cited a pool of thirty would test the cap and never the evidence check. The window starts at the instruction's
  sha256, modulo the pool, and wraps at its end: the same question gets the same window each time, no window is chosen with a
  task's answer in sight (the control reads no task file), and over a suite's questions every reference is in some window.
- **Running them.** Harbor imports a custom agent from a folder on PYTHONPATH, into its own process (your environment, your keys,
  the Docker socket), so the folder is code you run. Put on PYTHONPATH a copy that was checked, never `controls/` itself:
  `sai-loop controls-env <run> --out DIR` (the sai-harness-loop skill) holds the two files to the sha256 that the run's frozen
  suite.json names and writes exactly those bytes into a new folder only you can enter. Without a run, compare `shasum -a 256
  controls/sai_controls.py controls/pool.json` with `controls.module_sha256` and `controls.pool_sha256` of suite.json yourself.
  One attempt is enough, since an agent that uses no model answers the same every time:

  ```bash
  sai-loop controls-env <run> --out controls-verified
  PYTHONPATH=controls-verified HARBOR_TELEMETRY=0 harbor run -p release/<v>/harbor/<name>/tasks -a sai_controls:Abstain -k 1 -n 4 -o jobs --job-name abstain -y
  ```

  The same with `sai_controls:Echo` and `sai_controls:CiteAll`. Each control writes its reply to /logs/artifacts/ and keeps a
  copy beside the trial's agent log (`agent/control-final-answer.txt`). `--ak pool=<file>` reads another pool, and `--ak
  refusal=<text>` gives Abstain its own words, for a set whose questions are in another language than its pack's: to look at
  a set by hand, not for a loop, whose `controls` refuses a job that ran a control with any option.
- **Reading the result.** A task one of them passes is weak: the verifier can't tell the trick from an answer there. Expect each
  to score low. A refusal passes only an abstention that no check covers (a case flagged `behavior_unchecked`, which a loop
  leaves out as unjudged) or one that a text check a refusal happens to hold covers; an echo passes only a question that names
  its own required provision, or an abstention; CiteAll passes only a case whose required evidence is in its window (the whole
  document, or a provision the window names) and whose forbidden references are not (a pool no larger than the cap is its own
  window). Where the pool has thirty references, a given reference is in about a third of the windows, so a suite that checks only
  that a provision is cited is passed by a share of its cases. Count the passes over the judged tasks, which leaves `behavior_unchecked` out. The fix is in
  the eval set, with its experts (a check, a case, a question), and then in a new export: `sai-loop controls` (the
  sai-harness-loop skill) records the five controls on a run's test split, and its keep rule gives no verdict where one of
  these passes more than a tenth of the judged tasks, or as large a share as the agent under study; a run's tasks never
  change once it has begun.

## Sources

- Langfuse, Datasets. https://langfuse.com/docs/evaluation/experiments/datasets (read 2026-11-21)
- Langfuse, public API reference (its OpenAPI specification). https://cloud.langfuse.com/generated/api/openapi.yml (read 2026-11-21)
- NVIDIA NeMo Helix, Dataset-driven vs task-driven evaluation. https://docs.nvidia.com/nemo-helix/documentation/evaluate-models/dataset-driven-vs-task-driven-evaluation (read 2026-11-21)
- NVIDIA AI Blueprints, RAG: scripts/eval/README.md and evaluate_rag.py. https://github.com/NVIDIA-AI-Blueprints/rag/tree/main/scripts/eval (read 2026-11-21)
- Harbor 0.27.0, task configuration, the verifier, the separate verifier and artifacts (docs-mintlify/tasks/). https://github.com/harbor-framework/harbor (read 2026-11-28)
