# Exports: what a release holds, and how each format maps a case

`export <set> --format chat|beir|langfuse|rag-eval [--split dev|test|holdout] [--holdout] [--level …]` freezes one
split's cases in a release and writes them as a runner reads them. It sends nothing: the team uploads the files.

## Releases

- **First, the gate.** export writes the card, which runs check, and refuses while check reports errors
  (`check-errors`). The holdout leaves its custody only with `--holdout`, when its owner agreed (`holdout-flag`).
- **Which cases.** A test or holdout export takes its split's eligible cases (after a clean check, every one but the
  retired); a dev export takes every dev case, and each case's metadata says where its labels come from.
- **What a release holds.** release/<v>/ holds cases-<split>.jsonl, copies of card.md, card.json and check.json, a
  folder per format, and manifest.json: `{release, made, engine, pack, seed, label, split, content_sha, labels_head,
  sources: [{id, kind, sha256}], files: {path: sha256}, skipped: {what: n}}`.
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

## Sources

- Langfuse, Datasets. https://langfuse.com/docs/evaluation/experiments/datasets (read 2026-11-21)
- Langfuse, public API reference (its OpenAPI specification). https://cloud.langfuse.com/generated/api/openapi.yml (read 2026-11-21)
- NVIDIA NeMo Helix, Dataset-driven vs task-driven evaluation. https://docs.nvidia.com/nemo-helix/documentation/evaluate-models/dataset-driven-vs-task-driven-evaluation (read 2026-11-21)
- NVIDIA AI Blueprints, RAG: scripts/eval/README.md and evaluate_rag.py. https://github.com/NVIDIA-AI-Blueprints/rag/tree/main/scripts/eval (read 2026-11-21)
