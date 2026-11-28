# Case drafts (cases/*.yaml)

You write case drafts; `build` compiles them into `build/set.jsonl`. A cases file is a YAML list of drafts, and every
file in `cases/` is read. `sample` writes a file of stubs you then own.

## Fields

| field | qa | retrieval | what it holds |
|---|---|---|---|
| `case_id` | required | required | lowercase letters, digits and dashes, unique across the set |
| `kind` | `qa` | `retrieval` | `conversation` drafts are below (Conversations); `classification` is reserved |
| `origin` | `log`, `import`, `authored`, `variant` | the same | `log` and `import` name a candidate in `from` |
| `from` | with `log`, `import` | the same | a candidate id (`q-…` or `t-…`) that `list` shows |
| `question` | with `authored`, `variant`; or your rewrite | the same | your own words. A candidate's text is used as it is only when the engine marked it clean |
| `persona`, `domain`, `job` | required | `domain` | names the plan declares |
| `slices` | optional | optional | the plan's slices; the engine adds `unaccented` and `negative:<kind>` |
| `as_of` | optional | optional | `YYYY-MM-DD`: the date the case is judged at; the plan's when left out |
| `as_of_mode` | optional | optional | `now` (judged again as the law changes) or `fixed` |
| `negative` | optional | | a pack's negative kind (packs/vn-legal.md) |
| `cluster`, `variant_of`, `notes` | optional | optional | links between cases, and notes the experts will read |
| `documents` | optional | | the documents the user selected or attached: `{ref, role: selected or attached, name}`, `ref` in the pack's form and `name` the file's as the user saw it |
| `expected.behavior` | required | | `answer`, `partial`, `abstain`, `clarify`, `refuse` or `refer` |
| `expected.premise` | optional | | `ok`, `false` or `outdated` |
| `expected.evidence` | `required` for an answer | `required` | `required`, `acceptable` and `forbidden`: lists of references in the pack's form |
| `expected.reference_answer` | optional | | a draft until an expert signs it |
| `expected.rubric` | optional | | items `{id, text, weight: essential, important or pitfall, veto, tags}`; an id in lowercase letters, digits and dashes, read for personal data like any text |
| `expected.checks` | optional | | typed checks (below) |

The engine writes the rest of a case, and a draft that sets one of these is refused: `sources`, `split`, `cluster_id`,
`labels`, `label_origin`, `reviewed_on`, `expires_on`, `corrections`, `eligible`, `why_not`, `case_sha`, `drafts`,
`rewritten`, `generated`, `comments`.

- **Behaviour and evidence:** an `answer` or a `partial` answer rests on `required` evidence. A case expected to
  `abstain`, `clarify`, `refuse` or `refer` rests on none, though `forbidden` evidence may stay.
- **Variants:** a draft with `origin: variant` names the case it rewords in `variant_of`, writes no `expected` (it
  takes its parent's), and takes its parent's persona, domain, job and documents when it leaves them out.
- **What build adds:**
  - each document's `corpus_id`, from inputs/corpus_map.csv (null when the map lacks its `ref`);
  - when the plan reports the `unaccented` slice, each qa and retrieval case's variant typed without accents,
    `<case_id>-unaccented` (`generated: unaccented`), with its parent's expectations;
  - when a retrieval target has `derive_from: qa`, a retrieval case `<case_id>-ret` from each qa case that answers or
    partly answers: its question, and the evidence a search must find.

  A draft that takes one of these case_ids is SCH-duplicate-id: rename it.
- **Conversations** are below.
- **Typed checks** are scored on the final reply of the target turn: the last user turn of a conversation, a qa case's
  only one. The verifier of `export --format harbor` scores a qa case's checks (references/exports.md); any other runner
  scores them as this page defines them. Each has an `id`, a `type` and an optional `veto`:
  - `must_contain {any_of, fold}`: the reply holds one of the texts;
  - `must_not_contain {any_of or list, fold}`, where `list` is a named list in inputs/lists.yaml: the reply holds none of
    the texts;
  - `tool_called {name, args_contain, at, min}`: the tool was called `min` times (1 by default) or more, with arguments
    that hold `args_contain`, a text or a list of texts that all must be held;
  - `tool_not_called {name, at}`: the tool was not called;
  - `copies_value {value, from_turn, into}`;
  - `max_prompt_tokens {value, per}`;
  - `vn.cites_in_force` (vn-legal only): the reply cites nothing that is out of force on the case's as_of.

  `fold` is `exact` (by default), `case` or `accents`, and `at` is `target` (by default) or `any`. A tool must be one the
  plan names.
- **Where values came from:** `build` records, per case, whether each drafted value is the source's own (`imported`)
  or yours (`llm_drafted`). Neither counts toward the gate until an expert signs it.
- **Cut lengths:** a mined answer is kept up to 4,000 characters, masked, in its candidate; an imported question or
  answer is kept whole, as an expert may sign it.

## Conversations

A `conversation` draft (`origin: composed`, `log` or `authored`) has no `question`: its `input` holds a `mode`
(`replay`: the history's replies are fixed; `live`: the user's turns only, which a runner plays against the agent) and
either `turns`, numbered from 1 to N with the question last and no reply to it, or a mined `session` with the `k` its
question is asked at (`input: {mode: replay, session: s-0123456789ab, k: 5}`).

- **A message** is `{text}`, your own words, or `{source}`: a candidate's words, used as they are when the engine marked
  them clean. A user message may carry `origin` (`log`, `import` or `authored`) and `documents`; an assistant message
  `tool_calls: [{name, args, result}]`. privacy.yaml's `substitutions` (`{from: "<name>", to: "ông A"}`) record what you
  wrote in place of a masked value, so a user's words otherwise kept keep the origin `log`.
- **`inherits`** names a qa case: the last turn asks its question (its text may be left out), and the conversation
  takes its expected, adding rubric items and checks only. Asked at turn 1 by the qa case and at turn k by the
  conversation, the same question measures what the history costs, paired; an expert confirms the history leaves the
  answer as it is (`history_neutral`).
- **`sample --cell <a conversation target>`** drafts these from qa cases, with lead-ins replayed from mined turns. It
  replays no turn check would flag (one that asks, or nearly asks, a question the set holds, holds a mask token
  anywhere it replays, or has a tool call whose arguments or result mining cut short), and lets no more than a fifth
  of the target's conversations (its `target`, or the conversations drafted and asked for when more) share a lead-in
  turn, its session or its words, which would tie them into one cluster. When the turns can't give every stub a
  history, it refuses and says how many to draw with `--n` (a number that then succeeds) and how many conversations'
  lead-ins to write yourself.

```yaml
- case_id: conv-k5-0001
  kind: conversation
  origin: composed
  inherits: qa-land-0001
  persona: citizen
  domain: land
  job: ask
  input:
    mode: replay
    turns:
      - n: 1
        user:
          text: Chào bạn, tôi muốn hỏi về đất đai.
        assistant:
          text: Bạn cứ hỏi.
      - n: 2
        user:
          text: Sổ đỏ nhà tôi bị rách.
        assistant:
          text: Bạn có thể đề nghị cấp đổi.
      - n: 3
        user:
          text: Tôi cần chuẩn bị gì trước?
        assistant:
          text: Đơn đề nghị và sổ cũ.
          tool_calls:
            - name: mcp__law__search
              args: '{"q": "cấp đổi"}'
              result: "31/2099/QH99#d7.k1: Thời hạn cấp đổi."
      - n: 4
        user:
          text: Nộp ở đâu vậy?
        assistant:
          text: Tại văn phòng đăng ký đất đai.
      - n: 5
  expected:
    rubric:
      - {id: r9, text: Không nhắc lại chuyện sổ bị rách khi không cần, weight: important}
```

## Variants, documents and derived cases

- **A variant** (`origin: variant`) rewords the case `variant_of` names: it writes its own question and slices, no
  `expected` (it takes its parent's), and takes its parent's persona, domain, job, documents, negative and as_of when
  it leaves them out. An expert confirms it asks what its case asks (`variant_ok`). It counts only toward a target of a
  slice it carries.
- **Documents** are what the user selected in a project or attached: `{ref, role: selected or attached, name}`. A
  case that rests on them is eligible only once an expert confirms they are the right ones (`documents_ok`), and a
  document the corpus map doesn't hold is DOC-not-in-corpus.
- **Derived cases** are the engine's: the `unaccented` variants and the `<case_id>-ret` retrieval cases (above). They
  take their labels from their parent, and are eligible when it is; a `-ret` case also needs its parent still to
  answer (or partly answer) on required evidence as the experts labelled it, else it has nothing to find.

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
    premise: "false"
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

A question about a document the user selected, and a colloquial variant of the first case:

```yaml
- case_id: qa-docs-0001
  kind: qa
  origin: authored
  question: Kết luận này áp dụng Điều 8 Luật 31/2099/QH99 về tách thửa có đúng không?
  persona: lawyer
  domain: land
  job: ask
  documents:
    - {ref: "src:user-docs:ket-luan-01", role: selected, name: Kết luận số 01 năm 2099.pdf}
  expected:
    behavior: answer
    evidence:
      required: [31/2099/QH99#d8]
    reference_answer: Đúng, Điều 8 Luật 31/2099/QH99 quy định điều kiện tách thửa đất ở.
- case_id: qa-land-0001-colloquial
  kind: qa
  origin: variant
  variant_of: qa-land-0001
  question: Đổi sổ đỏ mất mấy ngày vậy bạn?
  slices: [colloquial]
```

## Rules

check reports every problem by a rule; checklist.md lists them all, with each one's severity and what it
holds, and every refusal with what to do instead.
