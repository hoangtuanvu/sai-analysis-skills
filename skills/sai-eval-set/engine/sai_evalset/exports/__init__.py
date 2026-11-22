"""export: a frozen release of one split, in the format a runner reads, written under release/<v>/. Nothing is sent:
the team uploads what export writes.

export first writes the card, which runs check, and refuses while check reports errors (check-errors). The holdout
leaves its custody only with --holdout (holdout-flag). A test or holdout export takes its split's eligible cases (every
one, after a clean check, but the retired); a dev export takes every dev case, and each case's metadata says where its
labels come from.

**Releases.** A release is the split's cases as the labels stand: its content_sha is the sha256 of the cases (JSON
Lines), labels.jsonl's head, the engine's and pack's versions, the corpus map's and status table's bytes and the
plan's purpose, so a frozen release's files never change. An export whose content a release already holds
adds its format to that release; any other makes v<N+1>. release/<v>/ holds cases-<split>.jsonl, copies of card.md,
card.json and check.json, a folder per format (chat/, beir/<level>/) and manifest.json, which lists every file with
its sha256. Every file goes through write_derived, so check reports any edit to a release (INT-derived-changed), and
the exported cases are marked in splits.json: they never move again.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .. import __version__
from ..build import BUILT
from ..candidates import _jsonl
from ..card import card
from ..check import CHECK_FILE
from ..corpus import CORPUS_FILE, load_corpus_map
from ..model import SPLITS
from ..refusals import Refusal
from ..split import mark_exported, retired
from ..status import STATUS_FILE, load_status
from ..workspace import Workspace, dumps_json, dumps_jsonl
from . import beir, chat, langfuse, rag_eval

FORMATS = ("chat", "beir", "langfuse", "rag-eval")
LEVELS = ("document", "article", "provision")
RELEASE = "release"
COPIED = ("card.md", "card.json", CHECK_FILE)


@dataclass
class Exported:
    release: str
    folder: Path
    files: list[str]
    skipped: Counter


def format_folder(fmt: str, level: str | None) -> str:
    """The folder a format writes in its release: beir's names its level, so one release can hold several."""
    return f"beir/{level}" if fmt == "beir" else fmt


def export(ws: Workspace, *, fmt: str, split: str = "test", holdout: bool = False, level: str | None = None) -> Exported:
    if fmt not in FORMATS:
        raise Refusal("bad-input", name="--format", problem=f"{fmt} isn't a format: give one of {', '.join(FORMATS)}")
    if split not in SPLITS:
        raise Refusal("bad-input", name="--split", problem=f"{split} isn't a split: give dev, test or holdout")
    if split == "holdout" and not holdout:
        raise Refusal("holdout-flag")
    corpus = status = None
    if fmt == "beir":
        if level is None:
            raise Refusal("bad-input", name="--level", problem="give --level document, article or provision: the unit "
                                                               "your corpus.jsonl holds")
        if level not in LEVELS:
            raise Refusal("bad-input", name="--level", problem=f"{level} isn't a level: give document, article or "
                                                               "provision")
        corpus = load_corpus_map(ws)
        if corpus is None:
            raise Refusal("no-corpus-map")
        try:
            status = load_status(ws)
        except ValueError:
            status = None                        # check reports a status table that doesn't read, and refuses below
    card(ws, today=ws.today)
    errors = json.loads((ws.root / CHECK_FILE).read_text(encoding="utf-8"))["errors"]
    if errors:
        raise Refusal("check-errors", n=errors)
    cases = sorted((case for case in _jsonl(ws.root / BUILT) if case.get("split") == split
                    and (case.get("eligible") if split != "dev" else not retired(case))), key=lambda case: case["case_id"])
    if not cases:
        raise Refusal("bad-input", name="--split", problem=f"{split} holds no case to export: split the set, or export "
                                                           "another split")
    held = dumps_jsonl(cases)
    pack = ws.data["pack"]
    plan, _ = ws.plan()
    purpose = str((plan.raw if plan is not None else {}).get("purpose") or "")
    pinned = [hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "-"
              for path in (ws.root / CORPUS_FILE, ws.root / STATUS_FILE)]
    content_sha = hashlib.sha256(held + (ws.data.get("labels_head") or "").encode("utf-8") +
                                 f"\n{__version__}\n{pack['id']} {pack['version']}\n{' '.join(pinned)}\n{purpose}"
                                 .encode("utf-8")).hexdigest()
    releases = ws.data.setdefault("releases", [])
    same = next((entry for entry in reversed(releases) if entry["content_sha"] == content_sha), None)
    version = same["version"] if same else f"v{1 + max((int(entry['version'][1:]) for entry in releases), default=0)}"
    if fmt == "chat":                            # the format's files first: a refusal there writes nothing
        files, skipped = chat.write(cases, release=version, split=split)
    elif fmt == "beir":
        files, skipped = beir.write(cases, split=split, level=level, corpus=corpus, status=status, pack=ws.pack)
    elif fmt == "langfuse":
        files, skipped = langfuse.write(cases, label=ws.data["label"], release=version, split=split,
                                        content_sha=content_sha, purpose=ws.masker().mask(purpose), engine=__version__,
                                        pack=pack)
    else:
        files, skipped = rag_eval.write(cases, corpus=load_corpus_map(ws), pack=ws.pack)
    base = f"{RELEASE}/{version}"
    listed = ws.root / base / "manifest.json"
    before = json.loads(listed.read_text(encoding="utf-8")) if same and listed.is_file() else None
    written = {} if before else {f"cases-{split}.jsonl": held, **{name: (ws.root / name).read_bytes() for name in COPIED}}
    written.update(files)
    held_files = (before or {}).get("files", {})
    if any(rel in held_files and held_files[rel] != hashlib.sha256(data).hexdigest() for rel, data in written.items()):
        raise Refusal("bad-input", name=base, problem="would change a file a frozen release holds: report this engine "
                                                      "bug; the release is left as it was")
    for rel, data in written.items():
        ws.write_derived(f"{base}/{rel}", data)
    made = before["made"] if before else ws.today.isoformat()
    folder = format_folder(fmt, level)
    manifest = {"release": version, "made": made, "engine": __version__, "pack": pack, "seed": ws.data["seed"],
                "label": ws.data["label"], "split": split, "content_sha": content_sha,
                "labels_head": ws.data.get("labels_head"),
                "sources": [{key: source[key] for key in ("id", "kind", "sha256")} for source in ws.data["sources"]],
                "files": dict(sorted({**(before or {}).get("files", {}),
                                      **{rel: hashlib.sha256(data).hexdigest() for rel, data in written.items()}}.items())),
                "skipped": dict(sorted({**(before or {}).get("skipped", {}), **skipped}.items()))}
    ws.write_derived(f"{base}/manifest.json", dumps_json(manifest))
    if same:
        same["formats"] = sorted(set(same["formats"]) | {folder})
    else:
        releases.append({"version": version, "made": made, "content_sha": content_sha, "splits": [split],
                         "formats": [folder]})
    ws.save()
    mark_exported(ws, [case["case_id"] for case in cases], version)
    return Exported(version, ws.root / base, sorted(written), Counter(skipped))
