# Walkthrough: the legal-agent example, from init to export

Run these from the repository root, in bash or zsh. `SAI_TODAY` fixes the engine's today at the example's date, so the
made-up laws of 2099 aren't judged as in the future. eval-sets/ is git-ignored: the set stays out of git.

## 1. The set and its sources

```bash
SAI_TODAY=2099-06-01 uv run --frozen --project skills/sai-eval-set/engine sai-evalset init eval-sets/example --pack vn-legal --label "Legal agent example"
cp examples/legal-agent/plan.yaml eval-sets/example/plan.yaml
SAI_TODAY=2099-06-01 uv run --frozen --project skills/sai-eval-set/engine sai-evalset inputs eval-sets/example examples/legal-agent/inputs/status.csv --kind status
SAI_TODAY=2099-06-01 uv run --frozen --project skills/sai-eval-set/engine sai-evalset inputs eval-sets/example examples/legal-agent/inputs/corpus_map.csv --kind corpus_map
SAI_TODAY=2099-06-01 uv run --frozen --project skills/sai-eval-set/engine sai-evalset inputs eval-sets/example examples/legal-agent/inputs/lists.yaml --kind lists
SAI_TODAY=2099-06-01 uv run --frozen --project skills/sai-eval-set/engine sai-evalset mine eval-sets/example examples/legal-agent/traces/session-a.json examples/legal-agent/traces/more.jsonl examples/legal-agent/traces/one-per-file/*.json
SAI_TODAY=2099-06-01 uv run --frozen --project skills/sai-eval-set/engine sai-evalset import eval-sets/example examples/legal-agent/questions.csv --map "question=Câu hỏi,answer=Trả lời,id=Mã,topic=Lĩnh vực,answered_by=Người trả lời,answered_on=Ngày trả lời"
```

mine.md and import.md say what was kept and masked. `list` and `show` read the candidates, masked.

## 2. The cases, built and split

```bash
cp examples/legal-agent/cases/*.yaml eval-sets/example/cases/
SAI_TODAY=2099-06-01 uv run --frozen --project skills/sai-eval-set/engine sai-evalset build eval-sets/example
SAI_TODAY=2099-06-01 uv run --frozen --project skills/sai-eval-set/engine sai-evalset split eval-sets/example
```

split assigns whole clusters of cases to dev, test and holdout, seeded, before any expert labels them.

## 3. The experts label and confirm

```bash
SAI_TODAY=2099-06-01 uv run --frozen --project skills/sai-eval-set/engine sai-evalset sheet eval-sets/example --task label --labellers L1,L2
SAI_TODAY=2099-06-01 uv run --frozen --project skills/sai-eval-set/engine sai-evalset sheet eval-sets/example --task confirm --labellers L1,L2
uv run --frozen --project skills/sai-eval-set/engine python examples/legal-agent/fill_sheets.py eval-sets/example eval-sets/example-returned
SAI_TODAY=2099-06-01 uv run --frozen --project skills/sai-eval-set/engine sai-evalset merge eval-sets/example eval-sets/example-returned/*.xlsx
```

In a real run you send the sheets to the experts, and they fill them in. Here fill_sheets.py plays them: L1 and L2
accept the drafts, but disagree twice on the cases both label blind.

## 4. The adjudicator decides

```bash
SAI_TODAY=2099-06-01 uv run --frozen --project skills/sai-eval-set/engine sai-evalset sheet eval-sets/example --task adjudicate --labellers L3
uv run --frozen --project skills/sai-eval-set/engine python examples/legal-agent/fill_sheets.py eval-sets/example eval-sets/example-adjudicated
SAI_TODAY=2099-06-01 uv run --frozen --project skills/sai-eval-set/engine sai-evalset merge eval-sets/example eval-sets/example-adjudicated/*.xlsx
```

## 5. The gate, the card and the exports

```bash
SAI_TODAY=2099-06-01 uv run --frozen --project skills/sai-eval-set/engine sai-evalset check eval-sets/example
SAI_TODAY=2099-06-01 uv run --frozen --project skills/sai-eval-set/engine sai-evalset card eval-sets/example
SAI_TODAY=2099-06-01 uv run --frozen --project skills/sai-eval-set/engine sai-evalset export eval-sets/example --format chat
SAI_TODAY=2099-06-01 uv run --frozen --project skills/sai-eval-set/engine sai-evalset export eval-sets/example --format beir --level article
```

check reports 0 errors, and its warnings are worth reading: the example is small, so its targets sit below what their
statistics need. card.md says what the set holds; release/v1/ holds the exports, with a manifest of their sha256.
