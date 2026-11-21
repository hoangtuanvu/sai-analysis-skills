# A made-up legal agent

Synthetic data to try `sai-eval-set` on: nothing here is a real person, law or trace. The laws (…/2099) are fictional,
and the personal data planted in two traces and one question is made up, to show the masking at work.

- `traces/session-a.json`: one five-turn session, an export per turn.
- `traces/more.jsonl`: other turns: typed without accents, a web search, a failed tool, a drafting turn, and a
  background call with no user message.
- `questions.csv`: a question set with lawyers' answers, Vietnamese headers, a duplicate typed without accents, and
  a row that names a person.
- `inputs/status.csv` and `inputs/lists.yaml`: the team's status table of the laws' versions (one repealed, one not
  yet in force), and a named list.
- `plan.yaml` and `cases/qa.yaml`: what an agent would write.

The traces' clock (January 2026) is the test builders'; the questions are judged at the plan's `as_of`, 2099-06-01.

From the repository root, in bash or zsh:

```bash
evalset() { SAI_TODAY=2099-06-01 uv run --frozen --project skills/sai-eval-set/engine sai-evalset "$@"; }
evalset init eval-sets/example --pack vn-legal --label "Legal agent example"
cp examples/legal-agent/plan.yaml eval-sets/example/plan.yaml
evalset inputs eval-sets/example examples/legal-agent/inputs/status.csv --kind status
evalset inputs eval-sets/example examples/legal-agent/inputs/lists.yaml --kind lists
evalset mine eval-sets/example examples/legal-agent/traces/session-a.json examples/legal-agent/traces/more.jsonl
evalset import eval-sets/example examples/legal-agent/questions.csv --map \
  "question=Câu hỏi,answer=Trả lời,id=Mã,topic=Lĩnh vực,labeller=Người trả lời,answered_on=Ngày trả lời"
cp examples/legal-agent/cases/qa.yaml eval-sets/example/cases/qa.yaml
evalset build eval-sets/example
evalset check eval-sets/example      # fails on coverage alone: no case is eligible before its split and expert labels
evalset card eval-sets/example
```

`SAI_TODAY` fixes the engine's today at the example's date, so the made-up laws of 2099 aren't judged as in the future.
