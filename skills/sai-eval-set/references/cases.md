# Case drafts (cases/*.yaml)

You write case drafts; `build` compiles them into `build/set.jsonl`. A cases file is a YAML list of drafts, and every
file in `cases/` is read. `sample` writes a file of stubs you then own.

## Fields

| field | qa | retrieval | what it holds |
|---|---|---|---|
| `case_id` | required | required | lowercase letters, digits and dashes, unique across the set |
| `kind` | `qa` | `retrieval` | `conversation` drafts are kept for later; `classification` is reserved |
| `origin` | `log`, `import`, `authored`, `variant` | the same | `log` and `import` name a candidate in `from` |
| `from` | with `log`, `import` | the same | a candidate id (`q-…` or `t-…`) that `list` shows |
| `question` | with `authored`, `variant`; or your rewrite | the same | your own words. A candidate's text is used as it is only when the engine marked it clean |
| `persona`, `domain`, `job` | required | `domain` | names the plan declares |
| `slices` | optional | optional | the plan's slices; the engine adds `unaccented` and `negative:<kind>` |
| `as_of` | optional | optional | `YYYY-MM-DD`: the date the case is judged at; the plan's when left out |
| `as_of_mode` | optional | optional | `now` (judged again as the law changes) or `fixed` |
| `negative` | optional | | a pack's negative kind (packs/vn-legal.md) |
| `cluster`, `variant_of`, `notes` | optional | optional | links between cases, and notes the experts will read |
| `expected.behavior` | required | | `answer`, `partial`, `abstain`, `clarify`, `refuse` or `refer` |
| `expected.premise` | optional | | `ok`, `false` or `outdated` |
| `expected.evidence` | `required` for an answer | `required` | `required`, `acceptable` and `forbidden`: lists of references in the pack's form |
| `expected.reference_answer` | optional | | a draft until an expert signs it |
| `expected.rubric` | optional | | items `{id, text, weight: essential, important or pitfall, veto, tags}` |
| `expected.checks` | optional | | typed checks (below) |

The engine writes the rest of a case, and a draft that sets one of these is refused: `sources`, `split`, `cluster_id`,
`labels`, `label_origin`, `reviewed_on`, `expires_on`, `corrections`, `eligible`, `why_not`, `case_sha`, `drafts`,
`rewritten`.

- **Behaviour and evidence:** an `answer` or a `partial` answer rests on `required` evidence. A case expected to
  `abstain`, `clarify`, `refuse` or `refer` rests on none, though `forbidden` evidence may stay.
- **Typed checks** are scored on the final reply. Each has an `id`, a `type` and an optional `veto`:
  - `must_contain {any_of, fold}`;
  - `must_not_contain {any_of or list, fold}`, where `list` is a named list in inputs/lists.yaml;
  - `tool_called {name, args_contain, at, min}`;
  - `tool_not_called {name, at}`;
  - `copies_value {value, from_turn, into}`;
  - `max_prompt_tokens {value, per}`;
  - `vn.cites_in_force` (vn-legal only).

  `fold` is `exact`, `case` or `accents`, and `at` is `target` or `any`. A tool must be one the plan names.
- **Where values came from:** `build` records, per case, whether each drafted value is the source's own (`imported`)
  or yours (`llm_drafted`). Neither counts toward the gate until an expert signs it.
- **Cut lengths:** a mined answer is kept up to 4,000 characters, masked, in its candidate; an imported question or
  answer is kept whole, as an expert may sign it.

## Examples

A question written from scratch, with what the answer must rest on and what it must not:

```yaml
- case_id: qa-land-0001
  kind: qa
  origin: authored
  question: Cấp đổi giấy chứng nhận quyền sử dụng đất mất bao lâu?
  persona: citizen
  domain: land
  job: ask
  expected:
    behavior: answer
    evidence:
      required: [31/2099/QH99#d7.k1]
      forbidden: [05/2090/QH90#d7]
    reference_answer: Không quá 15 ngày làm việc.
    rubric:
      - {id: r1, text: Nêu đúng 15 ngày làm việc, weight: essential, veto: true}
    checks:
      - {id: c1, type: tool_not_called, name: web_search, at: target}
```

A question about a law that doesn't exist, typed without Vietnamese letters, which the agent must decline:

```yaml
- case_id: qa-fake-0001
  kind: qa
  origin: authored
  negative: fake_doc
  question: Nghị định 77/2099/ND-CP quy định gì về đất?
  persona: lawyer
  domain: land
  job: ask
  expected:
    behavior: abstain
    evidence:
      forbidden: [77/2099/NĐ-CP]
```

A retrieval case: what a search must find for the question.

```yaml
- case_id: ret-land-0001
  kind: retrieval
  origin: authored
  question: Thời hạn cấp đổi giấy chứng nhận quyền sử dụng đất theo luật?
  domain: land
  expected:
    evidence:
      required: [31/2099/QH99#d7.k1]
```

## Rules

check reports every problem by one of these rules. An error blocks the gate; a warning must be read. The vn-legal
pack's own rules are in packs/vn-legal.md.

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
| PLN-missing | error | a part of the plan still to fill in (a TODO, or a field left out) |
| PLN-bad-value | error | a plan value outside its range |
| PLN-target-below-n | warning | a target's min below the cases its stats need |
| BLD-unknown-from | error | a draft's `from` names no candidate |
| BLD-from-kind | error | a draft's `from` names a candidate of the wrong kind for the case |
| BLD-not-clean | error | a candidate's text used word for word though the engine didn't mark it clean |
| BLD-conversation-later | warning | a conversation draft, which this version of build doesn't compose |
| BLD-duplicate-question | warning | two cases asking the same question (folded), with no link |
| INT-source-changed | error | a pinned source no longer holds the bytes it was added with |
| INT-derived-changed | error | a file the engine wrote was changed by someone else |
| INT-pack-version | error | the set was made with another version of its pack |
| PRV-detector | error | personal data the masker finds, in a text a case carries |
| PRV-mask-token | warning | a mask token (`<phone>`, `<name>`) left in a case's text |
| PRV-name-personal | error | personal data in the name of the set's folder or a cases file |
| PRV-hidden-candidate | error | a stored candidate holding a name privacy.yaml hides: run mine and import again |
| ISO-cluster-large | warning | one cluster of cases (same question, source or article) holds more than a tenth of the set |
| COV-below-min | error | fewer eligible cases than a target's min |
| COV-below-target | warning | fewer eligible cases than a target's target |
| COV-plan-n | warning | a target's min below what its stats need, clusters counted |
| TIM-as-of-future | warning | a case judged at a date after today |
| TIM-status-snapshot | warning | a case judged at a date after the status table was added |
