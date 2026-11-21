"""What the engine refuses, and what to do instead: every refusal is one of these, so the skill can name them all.

A refusal never repeats personal data it found: it names the kind, the file and the row, never the value.
"""
from __future__ import annotations

REFUSALS: dict[str, str] = {
    "folder-not-empty": "{path} isn't empty: choose a new folder for the set",
    "folder-tracked": "{path} is inside a git work tree and not ignored: add it to .gitignore, or choose a folder "
                      "outside the repository",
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
}


class Refusal(Exception):
    """A refusal: `key` names it, and the message says what to do instead."""

    def __init__(self, key: str, **fields: object) -> None:
        self.key = key
        super().__init__(REFUSALS[key].format(**fields))
