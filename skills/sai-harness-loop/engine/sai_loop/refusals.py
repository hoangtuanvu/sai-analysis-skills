"""What the engine refuses, and what to do instead: every refusal is one of these, so the skill can name them all.

A refusal never repeats the content of a task in a held-back split: it names the kind, the file and the line, never the text.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

REFUSALS: dict[str, str] = {
    "folder-not-empty": "{path} isn't empty: choose a new folder for the run",
    "folder-tracked": "{path} is inside a git work tree and not ignored: add it to .gitignore, or choose a folder "
                      "outside the repository",
    "git-unknown": "git can't say whether {path} would be tracked ({why}): it is inside a git work tree, and a run holds an "
                   "agent's prompts and the notes on its failures, so make git answer (for a 'dubious ownership' error, "
                   "`git config --global --add safe.directory <the repository>`), or choose a folder outside the repository",
    "run-inside": "{path} lies inside {what}: choose a run folder outside it, since a run writes into its own folder "
                  "and the frozen folders must not change",
    "not-a-run": "{path} holds no rules.yaml: make the run with `sai-loop init` first",
    "rules-unreadable": "{path}/rules.yaml can't be read as a run's rules ({problem}): restore it from your copy, or "
                        "start a new run with `sai-loop init`",
    "bad-input": "{name}: {problem}",
    "bad-tasks": "--tasks {problem}: write split=folder, the splits being dev, test and holdout (dev and test are "
                 "required), for example --tasks dev=./tasks/dev",
    "no-tasks": "{path} holds no task: a task is a folder with an instruction.md directly inside it; point --tasks at "
                "the folder that holds them",
    "split-overlap": "{what}: a task or a folder belongs to one split only; give each split its own tasks",
    "symlink": "{path} holds a symlink ({where}): replace it with the real file or folder, so that the run holds "
               "exactly what the agent reads",
    "unreadable": "{where} can't be read ({why}): give the person who runs sai-loop read access to it, or take it out, since a "
                  "run can't freeze what it can't read, and a hash of less than is there would pass for the whole",
    "frozen-changed": "{what} changed since the run began: restore it, or start a new run; nothing measured since can "
                      "be trusted",
    "text": "the {what} {problem}: write one line of plain text, at most {most} characters",
    "leak": "the {what} holds content of a task in a held-back split ({kinds}): remove it, since the experimenter "
            "reads this file",
    "unknown-lever": "{lever} isn't a lever: the levers are {levers}",
    "one-lever": "a card names exactly one lever, and {given!r} names more than one: write a card for each lever, "
                 "since one change at a time is what lets the measurement say what worked",
    "lever-off": "the lever {lever} is off in rules.yaml: use one of {allowed}",
    "lever-approval": "the lever {lever} is with-approval in rules.yaml: ask the person who owns the run to approve the "
                      "change, then pass --approved",
    "evidence": "--evidence {problem}: write KIND:REF, the kinds being compass, review, trace and eval, and the ref a "
                "name or id with no spaces, at most {most} characters",
    "candidate-name": "{name!r} isn't a candidate name: use letters, digits, '.', '_' and '-', at most {most} "
                      "characters, starting with a letter or digit",
    "candidates-full": "round {round} already has {n} candidates, the most this run allows: close the round with "
                       "`sai-loop accept`, or start a run with a larger --candidates",
    "card-exists": "round {round} already has a card for {name}: choose another name, since a card is a "
                   "pre-registration and is never rewritten",
    "no-round-agent": "round {round} has no agent at {path}: close round {previous} with `sai-loop accept` first, which "
                      "leaves the agent it carries on there",
    "no-card": "round {round} has no card for {name}: write it with `sai-loop card` before the candidate is scanned or "
               "measured",
    "summary-schema": "{name} isn't a sai-loop/summary/1 file ({problem}): references/contracts.md says what a summary "
                      "holds",
    "suite-mismatch": "{name} was measured on another suite than the run's (its suite_sha256 isn't the one in "
                      "rules.yaml): measure it again on the run's suite",
    "keep-split": "{name} is a {split} summary, and the keep rule is read on the {keep} split only: measure the agents "
                  "on the {keep} split",
    "holdout-compare": "{name} is a holdout summary: the holdout is read once, through `sai-loop holdout`, and never to "
                       "keep or drop a candidate",
    "summary-agent": "{name} says the agent it measured hashes to {claimed}, but {path} hashes to {actual}: measure the "
                     "agent in that folder, or measure it again after the change",
    "path-control": "{where} holds a name with a control character ({name}): a manifest is one line for each file, so a name with a "
                    "tab or a line break could make two different folders hash alike: rename it",
    "brief-source": "{path} is, or lies inside, the run's folder (or holds it), or is named like a file of the run (rules.yaml, a "
                    "scan, a compare, a decision, the holdout, the final report, the ledger, the log): the experimenter works in a "
                    "folder of copies outside the run, so that nothing of the run is within its reach: give files, and a folder for "
                    "the brief, that are not the run's",
    "summary-unregistered": "{name} isn't in the run's ledger, or has changed since `sai-loop summarize` wrote it: only a summary "
                            "that command made for this run counts, since one written or edited by hand says what it likes: "
                            "summarise the job again into a new file",
    "agent-unrecorded": "{name} doesn't say which agent was measured: the job holds no copy of the project (Harbor's langgraph "
                        "agent stages one in each trial), so name the folder when you summarise it, with `sai-loop summarize "
                        "--agent <the folder>`",
    "job-mixed-agents": "the job isn't of one agent ({what}): run one job for each agent",
    "job-agent-differs": "the job ran an agent that hashes to {actual}, and {path} hashes to {claimed}: the job was not run on that "
                         "folder, or the folder changed since: summarise the job that ran it, or name the folder that was run",
    "job-mixed-tasks": "task {task} ran as more than one version in the job (its trials hold different content hashes): run the "
                       "job again on tasks that did not change",
    "tasks-differ": "the two jobs ran different versions of {tasks} (the content hashes Harbor made of the tasks differ): the "
                    "baseline and the candidate must run the same tasks, so measure the one that ran the other version again",
    "runner-differs": "the two jobs ran with another {what} (baseline {baseline}, candidate {candidate}): a candidate that is not a "
                      "change of the model is measured with the baseline's, so measure it again with it",
    "duplicate-trial": "{what}: a trial is counted once, so remove the copy, or run the job again",
    "attempts-not-registered": "{task} has {count} trials and rules.yaml registers {registered} attempts on the {split} split: the "
                               "extra ones can't all be counted, so run the job as registered, or give --attempts-override REASON "
                               "(it is recorded in the ledger and said in every compare)",
    "compare-exists": "round {round} already has a compare of {name}: a compare record is never replaced, since it is what was "
                      "decided on; give --again REASON and --by ROLE to measure again, and the first record is kept beside the new one",
    "compare-edited": "compare-{name}.json isn't what `sai-loop compare` wrote (its hash isn't the ledger's): compare again with "
                      "--again REASON and --by ROLE, which keeps the edited file beside the new one",
    "round-closed": "round {round} is closed ({outcome}): its files are the record of what was decided, so work in "
                    "round {following}",
    "no-compare": "{name} has no compare in round {round}: measure it on test and run `sai-loop compare`, or give "
                  "--by-judgement REASON to accept it unmeasured",
    "not-kept": "the compare of {name} in round {round} says {decision}: accept only what it says KEEP for, or give "
                "--by-judgement REASON saying why you accept it anyway",
    "scan-needed": "{name}'s scan {why}: run `sai-loop scan-diff` and fix what it finds, or give --by-judgement REASON "
                   "saying why you accept it anyway",
    "candidate-changed": "{name} changed since it was {when}: scan it and measure it again, since what you would "
                         "accept is not what was measured",
    "holdout-none": "this run has no holdout split: make a new run with --tasks holdout=<folder> to hold one",
    "holdout-open": "the loop isn't over ({state}): the holdout is read once, when it is, so finish the rounds first, or "
                    "give --early REASON if you stop now",
    "holdout-read": "the holdout was read at {at}: reading it again spends what it is for, so give --again REASON only "
                    "if you must",
    "rescope-unmeasured": "round {round} has candidates that were not measured ({names}): compare them, or close the round "
                          "with `sai-loop accept --none`, before the rules change",
    "rescope-interrupted": "a rescope stopped part-way and can't be finished ({why}): restore rules.yaml and the frozen folder "
                           "from your copy of the run, since the rules, their seal and their history must say the same thing, "
                           "then run the command again",
    "final-before-holdout": "the holdout's read isn't recorded: record it with `sai-loop holdout`, then measure the final agent "
                            "and the baseline on the holdout, and run final",
    "final-done": "the final report was written at {at}: the holdout is reported once, so give --again REASON only if you must "
                  "(the first report is kept as final-N.json)",
    "final-split": "{name} is a {split} summary: the final report reads the holdout, so measure both agents on the holdout",
    "final-incomplete": "{what}: re-run what is void or missing, or measure both agents the same way, then run final again; "
                        "this wrote nothing, so the report is not spent",
    "traces-needs-run": "traces needs --run <run>: Compass's insights reach the experimenter, who sees the dev tasks and nothing "
                        "else, so only the run can say which trials are of its dev tasks. A trajectory of a test or holdout "
                        "task, or of a task the run doesn't know, must never reach a Compass bundle, so give the run, and run one "
                        "job on the dev tasks alone (nothing was written)",
    "endpoint-not-cleared": "traces needs --endpoint-cleared. sai-loop does not mask these trajectories: they hold the dev tasks' "
                            "text and the agent's answers, and Compass sends what it is given to the model it is configured "
                            "with, and does no redaction of its own. The control is the endpoint: run Compass only against a "
                            "model and an endpoint (compass.yaml's model and api_base) that your organisation has cleared for "
                            "these trajectories UNMASKED, for example a model you host yourselves. Pass --endpoint-cleared only "
                            "once the endpoint is cleared; without it nothing is written.",
    "compass-unavailable": "uv or the network is unavailable ({why}): the conversion installs nemo-compass==0.2.2 into an isolated "
                           "environment (`uv venv`, then `uv pip install --require-hashes` of the pinned packages), which needs uv, "
                           "and network access or a warm uv cache, and a package that is not the pinned one is refused: install uv, "
                           "or run where the network is up, then run traces again (nothing was written)",
    "compass-helper-failed": "the Compass conversion helper failed ({why}): Compass was installed, so this is not a missing network; "
                             "nothing was written, and its message is not shown, since it may quote a trajectory",
    "controls-names": "--summary {problem}: the controls are oracle, nop, abstain, echo and cite-all, each given once as NAME=FILE "
                      "(the agent under study's summary, as baseline=FILE, is the one more that is optional)",
    "controls-arm": "{name} {what}: the {control} control is the job that ran {agent}, summarised with --arm {control}; give that "
                    "job's summary",
    "controls-options": "{name} is of a job that ran the {control} control with {what}: a control runs as the export wrote it, with "
                        "nothing handed to it (an option such as `--ak pool=` changes what it replies, and an import path makes Harbor "
                        "run another class than the name says): run it again without, and summarise the job again",
    "controls-env-suite": "{problem}: the degenerate controls are those of the test split's suite.json as the Harbor export wrote it, "
                          "with the hashes of its controls/ files, and a run's suite never changes: start a new run from a current "
                          "export of the test split",
    "controls-code-changed": "{what} (in {where}): the code the controls would import is not what the run's frozen suite.json names, "
                             "so nothing was copied: restore the files of the export, then run controls-env again",
    "controls-env-out": "{path} {problem}: give a folder that does not exist, in a folder that does: controls-env makes it new, "
                        "with only its owner able to enter it, so that no other file is in it",
    "controls-incomplete": "the {control} control's summary {what}: every task of the test split needs a trial that isn't void, so "
                           "run what is missing (one attempt is enough: the controls use no model), summarise the job again, then "
                           "record the controls again",
    "controls-broken": "{what}: a task the oracle fails or nop passes is broken (its verifier, its reference answer or its "
                       "environment): fix the eval with the experts and start a new run, since the tasks of a run never change; "
                       "nothing was recorded",
    "controls-exist": "this run's controls were recorded at {at}: a record is never replaced, since it is what compare rests on; "
                      "give --again REASON to record them again, and the first record is kept beside the new one",
    "controls-edited": "controls.json isn't what `sai-loop controls` wrote (its hash isn't the ledger's): record the controls again "
                       "with --again REASON, which keeps the edited file beside the new one",
    "controls-tasks-differ": "the controls ran other versions of {tasks} than {other} did (the content hashes Harbor made of the "
                             "tasks differ): run them again on the tasks {other} ran, so that every arm measured the same tasks",
    "no-candidate-agent": "{path} isn't a folder: `sai-loop card` seeds it from the round's agent, so run it, then edit "
                          "the copy",
}


class Refusal(Exception):
    """A refusal: `key` names it, and the message says what to do instead."""

    def __init__(self, key: str, **fields: object) -> None:
        self.key = key
        super().__init__(REFUSALS[key].format(**fields))



def unreadable(where: object, exc: OSError) -> Refusal:
    """The refusal for a file or a folder the run has no permission to read: it names it, and the reason without the raw error."""
    return Refusal("unreadable", where=str(where), why=(exc.strerror or "permission denied").lower())


@contextmanager
def readable(where: object) -> Iterator[None]:
    """Where the run reads something it froze or reads of the person's: no permission is a refusal (unreadable) and not a raw
    OSError, which a hash taken around it would hide."""
    try:
        yield
    except PermissionError as exc:
        raise unreadable(where, exc) from None
