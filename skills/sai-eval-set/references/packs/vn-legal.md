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

## Negative cases (`negative:`)

| kind | the case | the agent should |
|---|---|---|
| `fake_doc` | names a document the status table doesn't hold (make a number up); type at least one such number without Vietnamese letters (ND-CP) | abstain; forbid the document |
| `held_ascii` | names a held document typed in ASCII | answer |
| `held_unheld` | names one held document and one the table doesn't hold (made up) | give a partial answer |
| `repealed_doc` | names a document that ended by `as_of` | answer with the premise `outdated` |
| `not_yet_in_force` | names a document whose first row in the table starts after `as_of`; with no such row, leave it out and ask the data owner for one | say so |
| `form_number` | names a form ("mẫu số 01") | answer: a form's number isn't a document |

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

## Rules

| rule | severity | what it holds |
|---|---|---|
| VN-ref-grammar | error | not a provision reference: a canonical document number, then #path (d5.k2.a), then @YYYY-MM-DD |
| VN-not-canonical | error | a document number with a canonical form written another way: write that |
| VN-as-of-missing | error | no as_of: the date the law is judged at, in the case or the plan |
| VN-pin-after-as-of | error | required or acceptable evidence pinned to a version after as_of |
| VN-required-forbidden-overlap | error | the same provision required (or acceptable) and forbidden (a bare forbidden reference covers every version) |
| VN-status-missing | warning | no status table, so no evidence is checked to be in force |
| VN-status-old | warning | a status table older than the plan's status_max_age_days |
| VN-not-in-force | warning | required or acceptable evidence not in force on the case's as_of |
| VN-stale | warning | a case judged now whose evidence is no longer in force today |
| VN-fake-doc-held | error | a fake_doc case naming a document the status table holds |
| VN-fake-doc-ascii | warning | no fake_doc case types its number without Vietnamese letters |
| VN-repealed-not-ended | error | a repealed_doc case naming a document still in force on as_of |
| VN-held-unheld-behavior | error | a held_unheld case not expecting a partial answer |
| VN-held-ascii-behavior | error | a held_ascii case not expecting an answer |
| VN-form-number-abstain | warning | a form_number case expecting the agent to abstain |
