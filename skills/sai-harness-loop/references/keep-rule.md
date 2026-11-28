# The keep rule

A harness loop changes an agent, measures the change on tasks the changer never saw, and keeps it only if the measurement says so. The
rule below is the whole of "says so". It is applied by `sai-loop compare`; no round, no candidate and no person running the loop changes
it, the splits, the attempts, alpha, the least number of judged tasks or the stop rule once a run has begun (`verify-frozen` holds the
tasks, the suite and the ethos to that, and `rules.yaml` records the rest). One number moves, and only by `rescope`, which records
the old one, the new one and why: `gain_alpha`, the level of the gain test below.

## The rule

```text
KEEP a candidate only if, on the test split, with the same attempts per task for both agents and
at least min_judged_tasks judged tasks, (a) it passes more trials than the agent under study (or
as many trials and more checks), (b) no task and no check passes significantly fewer times: a
one-sided Fisher exact test of its passes against the agent under study's, task by task and check
by check, gives no p below alpha, and (c) its gain is shown: a one-sided Fisher exact test of its
total passes against the agent under study's, over all trials, gives a p below gain_alpha (a tie in
passes shows no gain, and gain_alpha 1 turns this test off). A drop that is not significant is
listed, to be read before anything is accepted, and does not block. Otherwise DROP.
A trial passes when its reward is 1. If either side has a void or a missing trial the result is
INCOMPLETE, and if the attempts per task differ between the two sides, or fewer than
min_judged_tasks tasks are judged, there is NO DECISION: neither is a verdict. The splits, the
attempts, alpha, min_judged_tasks, this rule and the stop rule never change during a run, and
gain_alpha changes only through rescope, which records the old level, the new one and why.
```

`alpha` is 0.05, `gain_alpha` is 0.10 and `min_judged_tasks` is 10, or half of the test tasks (rounded up) where there are fewer than
20, unless `init` was given `--alpha`, `--gain-alpha` or `--min-judged-tasks`; all three are in `rules.yaml` and sealed. `--gain-alpha 1`
turns the gain test off, and the rule is then the screen for harm alone, which keeps a change that does nothing about as often as a
coin lands heads (below); `init` and `status` say so. `rescope --gain-alpha P --reason TEXT` changes the level of a run that has
begun, for a team that finds it underpowered: the history keeps the old level, the new one and the reason, and a compare records
the level it used.

## What is counted

- **A trial passes** when its reward is 1. A reward of 0.99 is a failure: partial credit is information for the experimenter,
  never for the rule.
- **A check** is a named condition of the task's verifier (the summary's `checks`). The checks passed are counted over all
  trials, and each check name on its own: how many trials it passed in. A check the candidate never reports counts as 0.
- **The agent under study** is `round-N/agent/`: the baseline in round 0, and then the agent the last accept carried on. Its
  `test` summary is the `--baseline`; the candidate's is `--against`.
- **A void trial** is one the infrastructure lost (a gateway down, a container that would not start). It is never counted as
  a failure and never as a pass: it is re-run. **A missing trial** is one the runner never wrote.
- **Attempts** are the trials of one task. Both sides must have the same number for every task, which `rules.yaml` fixes
  (4 on `test` by default). A run lost to the infrastructure is re-run, so the counts stay equal.
- **A judged task** is a task of the split that some deterministic check decides: every task but those flagged `behavior_unchecked`
  (below).

## The four outcomes

| outcome | when | exit | what follows |
|---|---|---|---|
| `KEEP` | the rule's conditions all hold | 0 | the person who owns the run reads the flipped trials, then may `accept` the candidate |
| `DROP` | they do not | 0 | the agent under study stays; the next candidate starts from it |
| `INCOMPLETE` | either side has a void or a missing trial | 1 | re-run what compare names, then compare again: no verdict |
| `NO DECISION` | the trials per task differ between the sides, or the sides have different tasks, or fewer tasks are judged than `min_judged_tasks` (every task unjudged included) | 1 | measure both the same way, or with more judged tasks, then compare again; for unjudged tasks, read the replies: no verdict |

INCOMPLETE comes before NO DECISION. Neither is a DROP, and neither can be accepted without a stated reason.

## Why a drop must be significant to block

An earlier form of the rule let no task, and no check, pass even once fewer times: a gain on some tasks could not hide a loss on
others. For an agent whose answers vary from run to run it was nearly unreachable: with 30 tasks and two attempts each, an agent that
is truly 15 points better passes more trials than the baseline 86 % of the time, but some task or check passes one trial fewer by
chance almost every time, so the rule kept it 1.2 % of the time, and at eight attempts never. More attempts made it worse, because
they gave more tasks the chance to dip.

So a drop blocks only where chance does not explain it. A task's passes (and a check's, over all trials) are tested one-sided with
Fisher's exact test, candidate against baseline: the p-value is the chance, if both agents passed at the same rate, of passes as few
as the candidate's. Below `alpha` it blocks. At two attempts nothing can: a task that goes from 2 of 2 to 0 of 2 has p = 1/6, and 3 of 3
to 0 of 3 is exactly 0.05, which is not below 0.05; 4 of 4 to 0 of 4 is 1/70 and blocks. A drop that does not block is not forgotten: compare
lists every task whose passes differ, with its p-value and the trials of both sides (the **flipped** trials), and every check, and says
to read them before accepting. They are the first thing a person reads, since at two attempts the number can't tell a lost task from bad
luck.

Each task and each check is tested on its own, at `alpha`, with no correction for how many there are: 30 tasks and 3 checks are 33 tests.
That is deliberate, and it is why more attempts (more power to flag a dip) block a little more at eight attempts than at two.

## Why a KEEP needs a gain

The screen for harm, conditions (a) and (b), says nothing of a gain. A change that does nothing passes more trials than the agent under
study about half the time, by chance, and then nothing blocks it: on the 30 tasks below the screen alone kept such a change 40 to 50 % of
the time. So condition (c) asks for evidence of a gain: the chance of a gain in total passes this large if the two agents were the same
(the one-sided Fisher exact test of the candidate's total passes against the agent under study's, over all the trials of both sides:
`improvement_p` in `compare-NAME.json`) must be below `gain_alpha`, 0.10 by default. A tie in passes shows no gain, so "as many trials
and more checks" reaches a KEEP only where `gain_alpha` is 1.

The test is on the trials together, not task by task: it asks whether the candidate passes more of what it is given, however the gain is
spread. It needs enough trials to show a gain at all. With 30 tasks at four attempts (120 trials a side) a candidate must pass 11 more trials
than a baseline that passes half of them (9 points) to be below 0.10, and at two attempts (60 trials a side) 8 more (13 points). With 40
trials a side, 10 passes against 20 is p = 0.018, a gain shown; 20 against 23 is p = 0.33, which is not. That is why `test` has four
attempts by default, and why `init` and `status` print an `underpowered` note where the table below gives a real gain of 15 points less
than an 80 % chance of a KEEP: at one, two or three attempts.

## What a KEEP says

The share of simulated comparisons the rule keeps, for a candidate whose true pass rate is 15 points above the agent under study's, the
same, and 10 points below, on the 30 tasks of `tests/power.py` (12 tasks passed 80 % of the time, 9 half the time, 9 15 % of the time: a
base pass rate of 51.5 %; three checks; the candidate gaining the same on every task), seeded, 2,000 comparisons for one to four attempts
and 1,000 for five to eight. The first three columns are the screen alone (`--gain-alpha 1`), the last three the default rule:

| attempts per task | screen: true +15 points | no true change | true -10 points | with the gain test: true +15 points | no true change | true -10 points |
|---|---|---|---|---|---|---|
| 1 | 92.0 % | 47.6 % | 17.4 % | 36.9 % | 3.6 % | 0.2 % |
| 2 | 97.8 % | 47.9 % | 9.7 % | 63.3 % | 3.7 % | 0.1 % |
| 3 | 99.1 % | 47.9 % | 4.2 % | 77.5 % | 4.0 % | 0.0 % |
| 4 | 98.8 % | 49.0 % | 3.5 % | 87.8 % | 5.0 % | 0.0 % |
| 5 | 96.0 % | 47.4 % | 1.3 % | 90.2 % | 4.2 % | 0.0 % |
| 6 | 95.6 % | 40.1 % | 1.1 % | 92.7 % | 3.3 % | 0.0 % |
| 7 | 97.0 % | 43.7 % | 0.7 % | 95.4 % | 3.4 % | 0.0 % |
| 8 | 96.7 % | 41.8 % | 0.4 % | 96.3 % | 4.9 % | 0.0 % |

The screen alone keeps a real gain almost always and a loss rarely, but **a change that does nothing about as often as a coin lands
heads**. With the gain test, a real gain of 15 points is kept at least four times in five from four attempts (87.8 %), a change that
does nothing 3 to 5 % of the time, and a loss at most 0.2 % of the time: the gain test is what tells the first two apart. It is
conservative on these tasks, which is why the no-change column is under its `gain_alpha` of 10 %: both agents are measured on the same
tasks, and a test over all the trials counts the differences between tasks as noise.

The fourth column, a real gain with the gain test, is the one `init` and `status` read (`sai_loop/power.py`, held to this table by the
tests). It is the best case in four ways. The gain is the same on every task, where a real fix helps some tasks and not others. The tasks are 30, and fewer give
a run less power (`init` says where the run has fewer test tasks than the table). The pass rates are those above, and tasks that always
or never pass show nothing. And `alpha` is 0.05 and `gain_alpha` 0.10: a smaller `gain_alpha` keeps fewer real gains, a larger one more
(and more changes that do nothing).

A KEEP is still a hypothesis that survived one measurement. Read the p beside it before you accept (one near `gain_alpha` is weak), the
flipped trials, and then the holdout, read once at the end, which says whether it was a gain.

## What the rule does not catch

Two things the rule leaves to a person, and what guards each.

- **An agent that always abstains can be KEPT.** A task whose right reply is to abstain passes an agent that always abstains. Where the
  baseline fails every task that has an answer, such an agent loses nothing on them (0 of 4 to 0 of 4 blocks nothing) and gains on every
  task where abstaining is right, so the rule sees only a gain: it is KEPT against a baseline that fails every answerable task. Against
  a baseline that answers some, the abstainer loses them and the drops block. Only a degenerate-strategy control guards the first case:
  an agent that always abstains and an agent that cites everything, run beside oracle and nop, where a task they pass is a weak task.
  That is a follow-up, not yet run by anything here (`SKILL.md`, step 4); until it is, the flipped trials a person reads before
  accepting are what show it.
- **A task that loses most of its passes can still be KEPT.** One task is tested on its own at `alpha` 0.05, so at four attempts only a
  task that goes from 4 of 4 to 0 of 4 blocks: 4 of 4 to 0 of 4 is p = 0.014, and 4 of 4 to 1 of 4 is p = 0.071, which does not. A
  candidate that loses most of a task and gains elsewhere is still a KEEP, and the task is listed for the person, who reads its trials
  (the flipped trials) before accepting. More attempts block more, at the price of more trials.

## Cases no check decides

A case of the Harbor export's suite carries `behavior_unchecked: true` where its expected behaviour (abstain, clarify, refuse,
refer) has no typed check that a script can run: the verifier can't tell a right reply from a confident wrong reply, and the wrong
reply passes. Such a task is **unjudged**. It is left out of every count the verdict rests on (the passes, the checks, the
tests of the drops) and out of the statistics beside it, so it can neither make a KEEP nor stop one, and it does not count toward
`min_judged_tasks`. compare says `unjudged: N tasks; read their replies` and lists them in `compare-NAME.md`, with how often each
passed, so that a person reads what the two agents actually said. A void trial, or unequal attempts, of an unjudged task still stop
a verdict; and where every task of the split is unjudged, or fewer are judged than `min_judged_tasks`, the result is NO DECISION. Only
a true flag counts, and it is read from the run's suite files, which are frozen.

## Worked examples

These rows are the engine's own fixtures (`tests/fixtures/summaries/`). The baseline has 3 tasks with 2 attempts each: 3 of
its 6 trials pass, and 12 checks pass (`cites_policy` in 5 trials, `answers_question` in 4, `no_forbidden` in 3). Each row is
a candidate measured the same way, with `alpha` 0.05, `min_judged_tasks` 2 (half of 3 tasks, rounded up) and `gain_alpha` 1: six trials a
side cannot show a gain, so the verdicts are those of the screen for harm alone. The columns are the candidate's number against the
baseline's.

| candidate | passes | checks | verdict |
|---|---|---|---|
| keep | 4 vs 3 | 13 vs 12 | KEEP |
| tie-more-checks | 3 vs 3 | 13 vs 12 | KEEP |
| tie-equal | 3 vs 3 | 12 vs 12 | DROP |
| tie-fewer-checks | 3 vs 3 | 11 vs 12 | DROP |
| fewer-passes | 2 vs 3 | 9 vs 12 | DROP |
| regress-task | 4 vs 3 | 14 vs 12 | KEEP |
| regress-check | 4 vs 3 | 12 vs 12 | KEEP |
| void | - | - | INCOMPLETE |
| missing | - | - | INCOMPLETE |
| attempts-differ | - | - | NO DECISION |

- `keep` fixes one trial and loses nothing.
- `tie-more-checks` passes as many trials and one more check; `tie-equal` is the baseline again, and `tie-fewer-checks` loses a
  check: not better, so DROP. `fewer-passes` loses a pass.
- `regress-task` passes 4 trials against 3 and 14 checks against 12, but the second task passes once where it passed twice (p = 0.5):
  a KEEP that lists the task, and it is the first thing to read. `regress-check` passes 4 trials against 3, but `cites_policy` passes
  4 times against 5 (p is large): a KEEP that lists the check. At two attempts neither can block.
- `void` and `missing` have a trial the infrastructure lost; `attempts-differ` has a third attempt of one task.
- Under the default `gain_alpha` every KEEP above is a DROP with `no gain shown`: 4 passes against 3 of 6 trials is p = 0.5, and a tie in
  passes shows no gain at all (`tie-more-checks` is a KEEP only with the test off).

With four attempts a drop can block: a task that passes 4 of 4 for the baseline and 0 of 4 for the candidate has p = 1/70, below 0.05, so
a candidate that gains elsewhere is still a DROP (`tests/test_keep_rule.py`).

## The numbers beside the rule

compare prints, and records in `compare-NAME.json`, for each side; none of them changes the verdict.

- **The Wilson 95 % interval** of the pass rate over trials. When the two intervals overlap, an advisory says the pass rates are not
  separated at this many trials, so the verdict is weak evidence. Trials of one task are alike, so the interval is narrower than the
  truth, and more tasks separate the two better than more attempts: take it as a warning light, and the rule as the decision.
- **The p-values**: of each task and each check whose passes differ (the one-sided p of a drop, or of a gain), and of the total (the
  chance of a gain this large if the agents were the same: `improvement_p`, which the gain test reads, and which is advisory only where
  `gain_alpha` is 1).
- **The flipped trials**: every task that passed more or fewer times, with the trials of both sides by their runner's name, to read.
- **pass@k**: the tasks with at least one passing attempt. **pass^k**: the tasks whose every attempt passed, which is what a
  user who needs the agent to get it right each time feels. k is the attempts per task.
- **The medians** of the input, cached and output tokens, the tool calls, the turns and the seconds of a trial: what a
  candidate costs, which a verdict on passes alone does not show.
- **Advisories** also say where the attempts differ from `rules.yaml`'s (the rule is applied as it stands), and where a summary
  does not name the agent it measured (so which agent was measured is unchecked).

The more candidates a round measures the likelier one passes by chance, which is why a round holds two by default and four at most, and
why the holdout is read once, at the end.

## The splits and the attempts

| split | who sees it | read for | attempts per task (default) |
|---|---|---|---|
| `dev` | the experimenter | diagnosing: what fails, and why | 1 |
| `test` | no one but the runner and the rule | the keep rule, once for each candidate | 4 |
| `holdout` | no one | the final agent against the baseline, once | 3 |

The experimenter diagnoses from `dev` and writes the change; the rule reads `test`; so a change cannot be fitted to the tasks
that judge it. `scan-diff` holds a candidate to that: nothing specific to a task of any split may go into the agent.

## The stop rule

`status` says STOP when the round budget is used (`--rounds`, 6 by default), or when `--stop-after-no-keep` rounds in a row
(2 by default) ended without a candidate carried on. A round that ended with a keep resets the count. After STOP, the holdout
is read once (`holdout`), and the report compares the final agent with the baseline on it (`final`: the same statistics as compare for
each agent and the differences, once, and no verdict, since the keep rule chooses between candidates and the holdout never chooses).

## Decisions on record

The calls behind the rule, so that a later reader does not have to guess them, and the day each was made.

- **2026-11-28, the drops.** A drop blocks a KEEP only where it is significant (a one-sided Fisher exact p below `alpha`): "no task
  passes even once fewer" kept a real gain of 15 points 1.2 % of the time at two attempts.
- **2026-11-29, the gain.** The gain test is the default: a KEEP needs `improvement_p` below `gain_alpha` (0.10), because the screen alone
  kept a change that does nothing 40 to 50 % of the time. `gain_alpha` is in `rules.yaml`, set at `init` with `--gain-alpha` and sealed
  with the rest; `rescope` may change it, and the history and `LOG.md` record the old level, the new one and the reason; 1 turns the
  test off. "As many trials and more checks" reaches a KEEP only with the test off.
- **2026-11-29, the attempts.** `test` has four attempts by default (it had two; `holdout` keeps three and `dev` one): at two a real
  gain of 15 points is kept 63 % of the time, at four 88 %. `init` and `status` print an `underpowered` note where the table gives a
  real gain under 80 %, with the table's assumptions, and say so where the gain test is off.
- **Left open.** A paired test of the same tasks measured twice (the test here is over all trials, and conservative for tasks measured
  twice), and a gain that differs by task (the table gives every task the same gain).

## Where the rule comes from

It is the keep rule of NVIDIA's `cae-freecad-agent-harness-optimization` example, in
<https://github.com/NVIDIA/nemoclaw-community> (`examples/tools/cae-freecad-agent-harness-optimization`: `loop/summary.py` and
`skills/cad-experimenter/SKILL.md`, read at commit 22ca990 on 2026-11-27, Apache-2.0): more runs passed, or as many and more
checks, with no check passing fewer times; a run lost to the infrastructure is void and re-run; an incomplete or unequal pair
gives no decision. This engine adds the per-task condition, the gain test, the statistics beside the verdict, the scan of the diff, the
hashes that freeze the tasks, the suite and the ethos, and a record of the single holdout read. It is written again here, for any agent harness whose runs `sai-loop summarize` can read (a Harbor job folder), and shares no
code with the example.
