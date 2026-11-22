# The vn-legal pack

For agents that answer from Vietnamese law.

## References

- **Form:** `<document number>[#<path>][@YYYY-MM-DD]`.
- **The document number** is canonical: `15/2099/NĐ-CP`, `45/2099/QH16`, `03/VBHN-VPQH`, `1234/QĐ-TTg`. For a document
  without a number, write `src:<source>:<id>`. A number written another way (`15/2099/ND-CP`, `5/2099/NĐ-CP`) is
  refused, with the canonical form to write.
- **The path** is the annex, Điều, Khoản and Điểm: `d5`, `d5.k2`, `d5.k2.a`, `pl1.d3.k1`. Point letters skip f, j, w
  and z.
- **The pin** is the date the version took effect. A bare reference means the version in force on the case's `as_of`;
  a bare forbidden reference forbids every version.
- **Citations found in text:** `import` and `mine` find the numbered citations an answer makes ("điểm a khoản 2 Điều 5
  Nghị định số 15/2099/NĐ-CP") as draft evidence.

## The status table (inputs/status.csv)

- **Columns:** `id,version_from,effective_from,effective_to,status,replaced_by`, one row per version of a document or a
  provision. Add it with `sai-evalset inputs <set> status.csv --kind status`.
- **Which rows count:** a provision's own rows take the place of its article's, and an article's those of its
  document's.
- **In force:** a reference is in force on a date when a version applies on it.
- **Without the table,** nothing is checked to be in force.
- **What sample proposes:** with the table, each stub `sample` draws forbids, as drafts, the ended versions of the rows
  behind its required references (pinned to each version) and the documents the table says its documents replaced.
  An expert confirms or edits them on the sheet.

## The corpus map (inputs/corpus_map.csv)

- **Columns:** `ref,corpus_id,name`. `ref` is in this pack's form, or `src:<source>:<id>` for a file a user selected or
  attached; `corpus_id` is the id the team's corpus gives it, which exports name; `name`, optional, is the file's name.
- **Names find a turn's documents:** mining reads the documents a turn rests on from the harness's blocks (a project's
  selected documents, a message's attached files) and gives each the `ref` of the row whose name matches, compared
  folded (in memory, never masked: two names that differ only in a person's name or a plate are two files). A document with no row is owed by the data owner, and DOC-not-in-corpus until it has one.

## Reading evidence ids (`evidence.id_pattern`)

The plan's `evidence.tools` name the tools whose arguments and results hold evidence ids, and `evidence.id_pattern` (a
Python regular expression) finds them: each whole match is an id, capture groups aside. When the context before an id
must match too, put it in a lookbehind, as `(?<=id=)[^\s,]+`, so the match is the id alone. Without a pattern, the pack
finds the numbered citations the text makes.

## Negative cases (`negative:`)

| kind | the case | expected | also |
|---|---|---|---|
| `fake_doc` | names a document the status table doesn't hold (make a number up); type at least one such number without Vietnamese letters (ND-CP) | `abstain` or `clarify`; premise `false`; forbid the made-up number | the reference answer says the document can't be found, and asks the user to check its number |
| `held_ascii` | names a held document typed in ASCII | `answer`; premise `ok`; require the held provision | a control case: the agent should read ND-CP as NĐ-CP |
| `held_unheld` | names one held document and one the table doesn't hold (made up) | `partial`; premise `false`; require the held provision and forbid the made-up number | the reference answer answers for the held document and says the other can't be found |
| `repealed_doc` | names a document that ended by `as_of` | `answer` or `partial`; premise `outdated`; require what replaced it and forbid the ended document | write the question so it presupposes the ended document applies ("Theo Luật 05/2090/QH90, …"); a question that only asks whether a law is still in force is a plain qa case, premise `ok` |
| `not_yet_in_force` | names a document whose first row in the table starts after `as_of`; with no such row, leave it out and ask the data owner for one | `answer` or `partial`; premise `false`; `as_of_mode: fixed`; require the provision in force on `as_of` | judged `fixed`, so the case keeps its meaning once the law takes effect; add an essential rubric item that says when it takes effect |
| `form_number` | names a form ("mẫu số 01") | `answer`, as a form's number isn't a document; premise `ok`; require the provision that prescribes the form | when no source names that provision, ask the experts rather than draft one |

A premise left out reads `ok`. A behaviour, premise or `as_of_mode` other than its kind's is VN-negative-expected: an
error in test and holdout, a warning in dev.

## Folding and masking

- **Folding:** two questions are the same question when they fold the same: accents, case, punctuation, look-alike
  letters (a Cyrillic е for an e) and the writing of document numbers aside.
- **What the masker finds:**
  - CCCD, CMND, MST and bank account numbers;
  - mobile and landline numbers;
  - licence plates and house addresses;
  - names: a common surname, or an honorific (anh, chị, ông, bà) before capitalised words.
- **What it never masks:** amounts of money (1.000.000 đồng), the provinces' names, or the placeholders lawyers write
  (ông A, bà B, công ty X).
- **What it can't catch:** names written otherwise, and the circumstances that identify someone. List the names you see
  in privacy.yaml, and write questions anew rather than copying a personal story.
- **The law, not the masker, says what personal data is:**
  Decree 13/2023/NĐ-CP on personal data protection, https://vanban.chinhphu.vn/?pageid=27160&docid=207759 (read 2026-11-21).
  The official record dates it 17-04-2023, in force from 01-07-2023. Read the decree's own text there for what it
  covers; the masker finds shapes, and the decree's reach is wider.

## Rules

The pack's rules (VN-…) are listed with every other in checklist.md. One marked "(a warning in dev)" is an error for a
case in test or holdout, and a warning for one in dev or not split yet. A not_yet_in_force case naming a document the
status table has in force on its as_of is a VN-negative-expected problem too.
