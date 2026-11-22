# Sheets: what the experts fill in, and how it comes back

Experts label in spreadsheets the engine issues (`sheet`) and reads back (`merge`). You send the sheets and return
what comes back; you never fill one in. Only labels merged from a sheet an expert filled count toward the gate.

## The three kinds

- **label** (experts): each test and holdout case still unsigned, plus a dev share when `--dev-share` asks. The
  expert accepts, edits or writes the case's behaviour, premise, as_of, evidence and reference answer, accepts or edits
  each rubric item, and for a case that rests on documents says whether they are the right ones.
- **adjudicate** (the adjudicator): each item two experts disagree on, with both values and never who gave them. The
  adjudicator is neither labeller.
- **confirm** (experts): yes-or-no questions: whether a conversation's earlier turns leave the answer as it is
  (`history_neutral`), whether a variant asks what its case asks (`variant_ok`), whether a conversation rests on the
  right documents (`documents_ok`), and whether a case past its expiry still stands (`reconfirm`).

## Tabs and columns

Every sheet opens on its guide (the tab Hướng dẫn: labelling-guide.md, filled in), then holds the tabs its kind needs.
Columns carry their Vietnamese name after a dot:

- **Cases:** `case_id`, `split`, `kind`, `question · câu hỏi`, `conversation · hội thoại`, `documents · tài liệu`, `draft behaviour`, `draft premise`, `draft as_of`, `draft reference answer`, `behaviour · hành vi`, `premise · tiền đề`, `as_of · ngày áp dụng`, `reference answer · câu trả lời mẫu`, `documents_ok · tài liệu đúng`, `action · thao tác`, `comment · ghi chú`
- **Evidence:** `case_id`, `role · vai trò`, `document · số văn bản`, `annex · phụ lục`, `article · điều`, `clause · khoản`, `point · điểm`, `version · phiên bản`
- **Rubric:** `case_id`, `id`, `draft text`, `draft weight`, `draft veto`, `text`, `weight`, `veto`, `action`, `comment`
- **Turns:** `case_id`, `n`, `role`, `text`
- **Confirm:** `case_id`, `item`, `question`, `context`, `answer · trả lời`, `comment`
- **Disputes:** `case_id`, `item`, `question · câu hỏi`, `value 1`, `value 2`, `decision · quyết định`, `value · giá trị`, `comment · ghi chú`

The Evidence tab above is vn-legal's; the generic pack's reads case_id, role, document, part and version. A
conversation's history fills its Cases cell; one longer than 32,000 characters goes to the Turns tab instead. The tabs
Lists (the values each cell may take) and _meta (the sheet's id, its labeller and the binding of its rows) are very
hidden. Every cell is written as text, and a cell an expert may not change is locked. The open as_of, version,
annex, article, clause, point and part cells are formatted as text too, so a spreadsheet keeps "01/02/2099" and "7"
as typed rather than reading them as a date or a number.

## Actions

- **On the Cases tab:**
  - `accept`: the drafts are right as they stand;
  - `edit`: the filled cells replace their drafts, and a blank cell keeps its draft;
  - `write`: the expert's own values, which need the behaviour and as_of;
  - `reject` (the case is wrong), `unsure` and `retire` (drop it): the case leaves the set, and the card counts it, by
    slice.
- **On the Rubric tab:** `accept`, `edit` or `delete` each item.
- **On the Confirm tab:** `yes` or `no`.
- **On the Disputes tab:** decision `1` or `2` (the value shown in that column) or `write`, with a value written anew
  (for evidence, on the Evidence tab).

## Evidence, as lawyers type it

One reference a row: its role (`required`, `acceptable` or `forbidden`), the document's number, then the annex,
article, clause and point, and the date the version took effect when it matters. merge reads them as lawyers write
them: "Nghị định số 15/2099/ND-CP" in the document cell, "Điều 5", "5" or "5." in the article cell, "a)" in the point
cell, "01/02/2099" or "2099-02-01" as the version; a cell it can't read is refused by row and column, never quoted.
A document cell that names a path too ("31/2099/QH99#d7", "Điều 7 khoản 2 Luật 31/2099/QH99") fills the article,
clause, point or version cells left blank, and one that says otherwise than those cells is refused.
Each case's references are followed by 3 blank rows for references an expert adds, and more rows may be added at the
tab's end with the case's id. A law known by its title only goes in the comment on the Cases tab: that case's evidence
then stays unsigned.

## The blind double share

The plan's `double_share` (0.2 by default) of each label sheet's cases goes to two experts, drawn with the set's seed
and stratified by draft behaviour. On those rows the draft behaviour, premise, as_of and evidence show "—": the expert
writes their own. merge refuses `accept` on a blind row, and a blank behaviour, premise or as_of, or no Evidence row
when the behaviour written rests on evidence (`sheet-values`: "a blind row needs your own values: choose write"), so a
hidden draft is never signed by someone who didn't see it. Two experts label behaviour, premise and evidence; the reference answer, the rubric and documents_ok
are written once, by the case's first labeller.

## merge: all or nothing

merge reads every returned file and checks it before it merges any, then refuses the whole batch if one fails, naming
rows and columns, never what they hold:

- `sheet-unknown`: a file this set didn't issue, or one stripped of its hidden tabs: return the .xlsx the engine wrote;
- `sheet-merged`: merged before: nothing more to do, or issue a new sheet;
- `sheet-rows`: rows added, removed or reordered on a bound tab, or a locked cell changed: return the sheet as issued,
  with only the editable cells filled;
- `sheet-stale`: a case's drafts changed since the sheet went out: issue a new sheet for it;
- `sheet-values`: a value off its list, a date that isn't one, a reference that doesn't read, a formula, personal
  data in free text, or a Cases or Rubric row filled with its action left blank: fix those cells and return it;
- `bad-input`: a file that isn't a workbook.

A cell that starts with =, +, -, @, a tab or a carriage return is written with a quote prefix, so a spreadsheet shows
it as text and never runs it (OWASP's CSV injection). A returned workbook is read with defusedxml installed, which
openpyxl's documentation says guards against XML attacks. A spreadsheet that saves a date as a date cell, yes as TRUE
or a number typed in a text cell as 1.0 is read by type, and blank rows it adds are ignored.

## Label events

merge appends one event per item to labels.jsonl: `{seq, prev, kind, sheet, sheet_sha, labeller, role, case_id, item,
action, value, case_sha, item_sha, blind, labelled_on, merged_at}`. `prev` chains each line to the one before, and
set.json keeps the last line's sha256, so an event changed, dropped or moved is caught (INT-label-chain). `labelled_on`
is the day the workbook was last saved, when that is on or after the day it was issued. `merge --rebuild` writes
labels.jsonl again from sheets/returned/, in the order the sheets were merged.

## Effective labels

Only events on a case's current content count. For each item, each labeller's latest:

- an adjudication decides it (`human_adjudicated`);
- two experts who agree make it `human_expert`; two who disagree make it disputed, for the adjudicator;
- one expert who wrote or edited the value makes it `human_expert`; one who accepted a draft, `human_adjudicated`;
- an item nobody signed keeps its draft's origin (`llm_drafted`, `imported`, `current_system` or `synthetic`).

**Evidence agrees** when the articles the two experts' required references rest on overlap by the plan's
`jaccard_min` (0.8) or more, neither forbids what the other requires or accepts, and their as_of match. Then the
references both require are required; so is each article both require without a shared reference, as the article; and
everything else either requires or accepts is acceptable. For example, one expert requires 31/2099/QH99#d7.k1 and
15/2099/NĐ-CP#d5.k2, the other 31/2099/QH99#d7.k1 and 15/2099/NĐ-CP#d5.k3: their articles overlap fully, so
31/2099/QH99#d7.k1 and 15/2099/NĐ-CP#d5 are required, and 15/2099/NĐ-CP#d5.k2 and 15/2099/NĐ-CP#d5.k3 acceptable. Had
the second required 31/2099/QH99#d8 alone, they wouldn't agree, and the evidence would go to the adjudicator.

## From draft to eligible

1. `build` compiles the drafts; `split` assigns whole clusters to dev, test and holdout, on the draft evidence.
2. `sheet --task label` and `sheet --task confirm` issue sheets; you send them, and the experts fill them in.
3. `merge` reads them back. `sheet --task adjudicate` issues the disputes to the adjudicator, and `merge` again.
4. When the signed evidence joins clusters across splits, check says so: run `split --reconcile`.
5. `check` until it reports 0 errors.

A case counts toward the gate (eligible) when:

- it sits in test or holdout;
- its behaviour, its evidence with its as_of, and its reference answer or an essential rubric item are signed, and
  none of them is disputed;
- its confirmations are given yes: `history_neutral` for a conversation that inherits, `variant_ok` for a variant you
  wrote, `documents_ok` for a case that rests on documents;
- it isn't retired, expired (signed longer ago than the plan's `refresh.max_age_days`) or stale (judged now on evidence
  that ended), and its labels were given on its current content;
- the case it inherits, rewords or derives from is eligible;
- the set's agreement holds: κ on behaviour at `kappa_min` or more, and the double share at the plan's.

A case the experts see on a sheet looks like this, its drafts in the draft columns:

```yaml
- case_id: qa-traffic-0001
  kind: qa
  origin: authored
  question: Vượt đèn đỏ bằng xe máy bị phạt bao nhiêu?
  persona: citizen
  domain: traffic
  job: ask
  expected:
    behavior: answer
    evidence:
      required: [15/2099/NĐ-CP#d5.k2.a]
    reference_answer: Phạt tiền, theo điểm a khoản 2 Điều 5 Nghị định 15/2099/NĐ-CP.
```

## Sources

- OWASP, CSV Injection. https://owasp.org/www-community/attacks/CSV_Injection (read 2026-11-21)
- openpyxl documentation, Security. https://openpyxl.readthedocs.io/en/stable/#security (read 2026-11-21)
