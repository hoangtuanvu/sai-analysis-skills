# A made-up legal agent

Synthetic data to try `sai-eval-set` on: nothing here is a real person, law or trace. The laws (…/2099) are fictional,
and the personal data planted in two traces and one question is made up, to show the masking at work; so are the
lawyers' names in the question set.

- `traces/session-a.json`: one five-turn session, an export per turn.
- `traces/more.jsonl`: other turns: typed without accents, a web search, a failed tool, a drafting turn, and a
  background call with no user message.
- `traces/one-per-file/`: six turns of a harness that reads its sources as files, one trace a file, in five sessions;
  one turn rests on a document the user selected in a project, one on a file the user attached.
- `questions.csv` and `questions.xlsx`: one question set with lawyers' answers, in two formats (the workbook's ids are
  numbers and its dates date cells), with duplicates, near-duplicates and a row that names a person.
- `inputs/`: the team's status table of the laws' versions (one amended, one repealed, one not yet in force), the
  corpus map that names each law, article and user file in the team's corpus, and a named list.
- `plan.yaml` and `cases/`: what an agent would write; `cases/conversations.yaml` holds two conversations
  `sample --cell conv-k5 --n 2` drew and a third whose lead-ins are written by hand, as sample's refusal asks when
  the mined turns can't give every conversation a history of its own.
- `fill_sheets.py`: plays the experts: L1 and L2 label (and disagree twice), L3 adjudicates.

`walkthrough.md` runs the whole flow, from `init` to `export`, every command written out in full. The traces' clock
(January 2026) is the test builders'; the questions are judged at the plan's `as_of`, 2099-06-01.
