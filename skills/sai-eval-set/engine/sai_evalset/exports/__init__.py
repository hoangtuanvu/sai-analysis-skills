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

A harbor export (harbor.py) holds many files and binds its options (the agent's image or environment folder, its MCP
servers, timeout and network): the manifest records them by name under "harbor", and a second export of a name into a
release that holds it, with other options or other named lists, is refused.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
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
from ..workspace import Workspace, dumps_json, dumps_jsonl, ensure_untracked
from . import beir, chat, langfuse, rag_eval
from . import harbor as harbor_format
from .harbor import HarborOptions

FORMATS = ("chat", "beir", "langfuse", "rag-eval", "harbor")
LEVELS = ("document", "article", "provision")
RELEASE = "release"
COPIED = ("card.md", "card.json", CHECK_FILE)


@dataclass
class Exported:
    release: str
    folder: Path
    files: list[str]
    skipped: Counter
    tasks: int = 0                                  # harbor: the tasks written
    left_out: list = field(default_factory=list)    # harbor: [{case_id, why}], the qa cases whose oracle failed its verifier


def format_folder(fmt: str, level: str | None, name: str | None = None) -> str:
    """The folder a format writes in its release: beir's names its level and harbor's its name, so one release can hold
    several."""
    return f"beir/{level}" if fmt == "beir" else f"harbor/{name or 'default'}" if fmt == "harbor" else fmt


def export(ws: Workspace, *, fmt: str, split: str = "test", holdout: bool = False, level: str | None = None,
           harbor: HarborOptions | None = None) -> Exported:
    if fmt not in FORMATS:
        raise Refusal("bad-input", name="--format", problem=f"{fmt} isn't a format: give one of {', '.join(FORMATS)}")
    if split not in SPLITS:
        raise Refusal("bad-input", name="--split", problem=f"{split} isn't a split: give dev, test or holdout")
    if split == "holdout" and not holdout:
        raise Refusal("holdout-flag")
    if harbor is not None and fmt != "harbor":
        raise Refusal("bad-input", name="--format", problem="--image, --environment, --mcp, --agent-timeout, "
                                                            "--agent-network, --allowed-host and --name belong to "
                                                            "--format harbor: give it, or leave them out")
    prepared = None
    if fmt == "harbor":
        prepared = harbor_format.prepare(harbor if harbor is not None else HarborOptions())
        ensure_untracked(ws.root)                # the tasks hold the set's masked questions: never where git tracks them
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
    elif fmt == "harbor":
        try:
            status = load_status(ws)             # vn.cites_in_force needs it; without one that check goes unscored
        except ValueError:
            status = None
        corpus = load_corpus_map(ws)             # CiteAll's pool is made from it, and from the status table; neither is needed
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
    elif fmt == "harbor":
        files, skipped, record = harbor_format.write(cases, harbor_format.Release(
            label=ws.data["label"], version=version, split=split, content_sha=content_sha, pack=pack, pack_impl=ws.pack,
            engine=__version__, as_of=plan.as_of.isoformat() if plan is not None and plan.as_of else None, status=status,
            lists=ws.lists(), evidence_tools=tuple(plan.evidence_tools) if plan is not None else (),
            evidence_id_pattern=plan.evidence_id_pattern if plan is not None else None, corpus=corpus), prepared)
    else:
        files, skipped = rag_eval.write(cases, corpus=load_corpus_map(ws), pack=ws.pack)
    base = f"{RELEASE}/{version}"
    listed = ws.root / base / "manifest.json"
    before = json.loads(listed.read_text(encoding="utf-8")) if same and listed.is_file() else None
    if fmt == "harbor":
        harbor_format.check_options(before, prepared.options.name, record, version)
    written = {} if before else {f"cases-{split}.jsonl": held, **{name: (ws.root / name).read_bytes() for name in COPIED}}
    written.update(files)
    held_files = (before or {}).get("files", {})
    if any(rel in held_files and held_files[rel] != hashlib.sha256(data).hexdigest() for rel, data in written.items()):
        raise Refusal("bad-input", name=base, problem="would change a file a frozen release holds: report this engine "
                                                      "bug; the release is left as it was")
    ws.write_derived_many({f"{base}/{rel}": data for rel, data in written.items()},
                          executable={f"{base}/{rel}" for rel in harbor_format.executable_files(files, prepared)}
                          if prepared is not None else ())
    made = before["made"] if before else ws.today.isoformat()
    folder = format_folder(fmt, level, prepared.options.name if prepared is not None else None)
    manifest = {"release": version, "made": made, "engine": __version__, "pack": pack, "seed": ws.data["seed"],
                "label": ws.data["label"], "split": split, "content_sha": content_sha,
                "labels_head": ws.data.get("labels_head"),
                "sources": [{key: source[key] for key in ("id", "kind", "sha256")} for source in ws.data["sources"]],
                "files": dict(sorted({**(before or {}).get("files", {}),
                                      **{rel: hashlib.sha256(data).hexdigest() for rel, data in written.items()}}.items())),
                "skipped": dict(sorted({**(before or {}).get("skipped", {}), **skipped}.items()))}
    harbored = {**((before or {}).get("harbor") or {}), **({prepared.options.name: record} if fmt == "harbor" else {})}
    if harbored:
        manifest["harbor"] = dict(sorted(harbored.items()))
    ws.write_derived(f"{base}/manifest.json", dumps_json(manifest))
    if same:
        same["formats"] = sorted(set(same["formats"]) | {folder})
    else:
        releases.append({"version": version, "made": made, "content_sha": content_sha, "splits": [split],
                         "formats": [folder]})
    ws.save()
    mark_exported(ws, [case["case_id"] for case in cases], version)
    return Exported(version, ws.root / base, sorted(written), Counter(skipped),
                    tasks=record["tasks"] if fmt == "harbor" else 0, left_out=record["left_out"] if fmt == "harbor" else [])
