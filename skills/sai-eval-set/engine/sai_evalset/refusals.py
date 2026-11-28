"""What the engine refuses, and what to do instead: every refusal is one of these, so the skill can name them all.

A refusal never repeats personal data it found: it names the kind, the file and the row, never the value.
"""
from __future__ import annotations

REFUSALS: dict[str, str] = {
    "folder-not-empty": "{path} isn't empty: choose a new folder for the set",
    "folder-tracked": "{path} is inside a git work tree and not ignored: add it to .gitignore, or choose a folder "
                      "outside the repository",
    "git-unknown": "git can't say whether it would track {path} ({why}): a set holds masked user text and must stay out of "
                   "git, so make git answer there (`git status` shows what it objects to; if it objects to the "
                   "repository's owner, `git config --global --add safe.directory <the repository>`), or choose a folder "
                   "outside any repository",
    "unknown-pack": "there is no pack {pack}: the packs are {packs}",
    "not-a-set": "{path} holds no set.json: make the set with `sai-evalset init` first",
    "set-schema": "{path} was made by another version of sai-evalset (schema {schema}): use that version, or make "
                  "a new set",
    "label": "the label {problem}: give one line of plain text, at most {most} characters, with no personal data or link",
    "name-personal": "{what} holds personal data ({kinds}): rename it and try again",
    "source-changed": "{name} changed since it was added as {sid}: export it to a new file and add that one",
    "json-too-large": "{name} is over the {max_mb} MB a .json file is read whole: export JSON Lines (one trace per "
                      "line) instead",
    "trace-format": "the export can't be read ({message}): export the traces again, each with its observations, as "
                    "Langfuse writes them",
    "missing-column": "{name} has no column {column}: its columns are {columns}",
    "formula-cell": "{name} row {row}, column {column} holds a formula: save the file with values only and import it "
                    "again",
    "bad-map": "--map {problem}: write field=column pairs, such as question=Câu hỏi,answer=Trả lời",
    "bad-input": "{name}: {problem}",
    "unknown-id": "there is no candidate or case {ident}: `list` shows the candidates, build/set.jsonl the cases",
    "unknown-cell": "the plan has no target {cell}: its targets are {cells}",
    "pool-too-small": "{cell} needs {wanted} more, and only {left} unused candidates fit it: draw those with --n {left} "
                      "(this refusal drew nothing), and ask the data owner for more exports or questions",
    "sampled-exists": "{path} exists: edit it, or delete it to sample again",
    "sampled-enough": "{cell} has {drafted} drafts, its target: draw more with --n N, or leave it",
    "no-splits": "no case has a split yet: run `split` first",
    "stale-build": "build/set.jsonl isn't what the drafts compile to now: run `build`, read what it reports, then issue "
                   "the sheets",
    "labeller": "{what}: give the plan's labeller ids (L1, L2…), experts for label and confirm, an adjudicator to "
                "adjudicate",
    "sheet-unknown": "{name} isn't a sheet this set issued: return the .xlsx the engine wrote, with its hidden tabs",
    "sheet-merged": "{name} ({sheet}) was merged before: nothing more to do, or issue a new sheet for more labels",
    "sheet-rows": "{name}: rows were added, removed or reordered, or a locked cell changed: return the sheet as issued, "
                  "with only the editable cells filled",
    "sheet-stale": "{name}: the drafts of {cases} changed since the sheet went out: issue a new sheet for them",
    "sheet-values": "{name}: {cells}: fix those cells and return it",
    "split-across": "one cluster of cases sits in two splits, {cases}: run `split --reconcile` to move it whole",
    "split-frozen": "one cluster of cases sits in two splits that can't move (holdout, or exported), {cases}: retire "
                    "one side (a `retire` action on a sheet) or change its evidence so the clusters part",
    "lead-ins-too-few": "{cell} needs {wanted} clean turns as lead-ins and only {left} fit: write the lead-ins yourself "
                        "(user and assistant text), or ask the data owner for more exports",
    "histories-too-few": "{cell} needs {wanted} histories, and the mined turns give only {left} that keep at most "
                         "{share} of its conversations in one cluster: draw those with --n {left} (this refusal drew "
                         "nothing), then write the lead-ins of {write} conversations yourself (user and assistant "
                         "text), or ask the data owner for more exports",
    "check-errors": "check reports {n} errors: fix them (run check), then export",
    "holdout-flag": "the holdout leaves its custody only with --holdout: add it if its owner agreed",
    "no-corpus-map": "beir needs inputs/corpus_map.csv: add it with `inputs --kind corpus_map`",
    "beir-unmapped": "{n} required or acceptable refs have no corpus id at --level {level}: add them to the corpus map, "
                     "or export at --level document",
    "harbor-options": "release {release} already holds harbor/{name}, made with other options ({differs}): a frozen "
                      "release never changes, so export under another --name, or give the options it was made with",
}


class Refusal(Exception):
    """A refusal: `key` names it, and the message says what to do instead."""

    def __init__(self, key: str, **fields: object) -> None:
        self.key = key
        super().__init__(REFUSALS[key].format(**fields))
