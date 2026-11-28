"""`sai-trace compass-input <trace files…> --out <folder> --endpoint-cleared`: the Langfuse exports the skill reads, made
into input for NeMo Compass 0.2.2 (a research preview), masked as far as the engine can.

Masking is a second line of defence, not the control. Compass sends the content of the traces it reads, and ETHOS.md, to
the model it is configured with, and redacts nothing; the engine finds shapes (compass_mask.py on egress.py) and a second
reader (gate.py) refuses what it can see, but shapes are not meaning, and what neither finds goes to the model with the
rest. The control is the endpoint: Compass runs only against a model and an endpoint the organisation has cleared for
these traces unmasked. So a bundle is built only on `--endpoint-cleared`, the user's word that it is (ENDPOINT_RULE says
so and what masking does not cover, NOT_COVERED); without it the command refuses, exit 2.

    <folder>/traces.jsonl    one completed, masked `traces get` body (a Langfuse v3 trace with its observations) a line,
                             the form Compass's Langfuse v3 export loader reads
    <folder>/compass.yaml    the config its loader validated: output_path, max_tokens, a `model` and an `api_base` that
                             are placeholders failing closed (Compass otherwise falls back to an ambient key and its
                             default endpoint), trace.max_traces (the number of conversations: more traces than that and
                             the oldest are dropped), the v3 export file, user_sentiment off (it needs an embedding
                             endpoint), and ethos_path when given. There is no code_base: Compass reads that folder unmasked
    <folder>/manifest.json   what was done (below)
    <folder>/ETHOS.md        the ETHOS file given with --ethos, masked

manifest.json, schema "sai-trace/compass-input/1": engine (the sai-trace version), created (UTC), compass_version, sources
(numbered, each with a hash of its file's name, `name_sha256`, and of its content, and its trace count: never a name),
traces, conversations (what Compass reads: traces sharing a sessionId are one conversation, one without a session stands
alone), observations, merged_sessions (sessions of more than one trace), sessions_across_files, completed (each field the
export lacked and was filled, `trace.<field>` and `obs.<field>`, and `time.zone_added`: how many times), masking
(replacements by kind), cleared (fields emptied), ids_pseudonymized (distinct session ids, user ids and other ids
replaced), options (ethos, hide_names, endpoint_cleared), index (each trace's id in the bundle, its file's number and its
place in it) and, with --ethos, ethos (the sha256 of the masked ETHOS.md and what was masked in it).
The names to hide are never written, nor the key of the pseudonyms, which is made for the bundle and kept in memory only.

A bundle is written only to a new or empty folder git wouldn't track, after every check has passed; a failed write
leaves nothing behind. Where a guard can't tell (git missing, slow or refusing inside a work tree), it refuses. The masker
(compass_mask.py, on the egress layer's finder) is built for recall; before anything is written a second reader, built for
precision and sharing no code with it (gate.py), reads the exact text that would be written, the ETHOS file included, and a
bundle it refuses is not written (exit 2, naming the kind and the field, never a value). Exit codes (cli.py): 0 ok, 1 --check
found errors, 2 usage, format or path errors, a refusal of the gate, and a build with no --endpoint-cleared."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

from .compass_mask import KINDS, Masker
from .flags import plural
from .gate import Gate, summarize
from .load import TIMESTAMP, load_bytes, parse_time, trace_label
from .review import ReviewError, trace_files

COMPASS_VERSION = "0.2.2"
SCHEMA = "sai-trace/compass-input/1"
TRACES, CONFIG, MANIFEST, ETHOS = "traces.jsonl", "compass.yaml", "manifest.json", "ETHOS.md"
MAX_TOKENS = 16384
MODEL_PLACEHOLDER = "set-an-approved-model"
API_BASE_PLACEHOLDER = "https://set-an-approved-endpoint.invalid/v1"      # `.invalid` never resolves (RFC 6761)
MAX_LISTED = 50                             # refused traces a refusal lists (and how many more there are)
ENVIRONMENT = "default"                     # Langfuse's own name for an environment that was never named
TRACE_KEYS = ("tags", "public", "environment", "htmlPath", "scores")   # a null is as missing as an absent key
OBSERVATION_KEYS = ("environment", "level", "usageDetails", "costDetails")
OPTIONAL_KEYS = ("modelParameters", "input", "output")                 # null is a value here, only absence is filled
ZONE = re.compile(r"(?:Z|[+-]\d{2}:?\d{2})$")                   # the zone a time ends in
NOT_COVERED = ("passwords and keys written in prose, command-line flags, XML, CSV or SQL, or after words it does not "
               "know; licence plates, addresses and dates of birth that no label or known form introduces; numbers with "
               "letters or markup between their digits; payloads encoded in anything but base64 text (hex, reversed, "
               "ciphered); hashes and other hex strings; and names you did not list, or wrote in a form you did not list")
ENDPOINT_RULE = (
    "compass-input needs --endpoint-cleared. Masking is a second line of defence, not the control: it finds shapes, not "
    "meaning, and what it misses goes to the model with the rest. The control is the endpoint: run Compass only against a "
    "model and an endpoint (compass.yaml's model and api_base) that your organisation has cleared for these traces "
    "UNMASKED, for example a model you host yourselves. Masking does not cover " + NOT_COVERED + ". Pass "
    "--endpoint-cleared only once the endpoint is cleared; without it nothing is written.")
HEADER = """\
# Written by sai-trace compass-input (sai-trace {engine}) for NeMo Compass {compass}, a research preview.
# Run it from this folder:   compass --config compass.yaml   (paths here resolve from the working directory)
#
# THE CONTROL IS THE ENDPOINT. Masking is a second line of defence, not the control: Compass sends the trace text in
# {traces}, and ETHOS.md when it is set, to the inference model named by `model` at `api_base` below, and does no redaction
# of its own, so whatever masking misses goes there too. Run it only against a model and an endpoint that your
# organisation's policy has cleared for these traces unmasked (for example a model you host yourselves), and set
# COMPASS_API_KEY to that endpoint's key. Both lines are placeholders that fail closed: replace each. They are written
# here because Compass otherwise falls back to OPENAI_API_BASE, OPENAI_API_KEY and ANTHROPIC_API_KEY, to a default model,
# and reads a .env file in the working directory or above it: an ambient key could send the data to an endpoint your
# policy has not cleared.
#
# WHAT IS MASKED: sai-trace masked what it recognises by its shape (email addresses, phone, ID, tax, card and account
# numbers, credentials, licence plates, passport numbers, IP and MAC addresses, coordinates, user and session ids, media),
# what sits beside a key that names personal data (a name, an address, a date of birth, a phone number) whatever it looks
# like, and the names you listed with --hide-file or --hide. A second reader that shares no code with the masker read these
# files before they were written and refuses what it can see; that a bundle passed it says nothing about what neither
# reader can see. That is all it can do: masking finds shapes, not meaning, and it does not cover {not_covered}. Free
# text can also hold places, companies and facts that identify someone.
#
# TELEMETRY AND SENTIMENT: Compass can also export what it does, model calls included, to LangSmith when
# COMPASS_TELEMETRY_LANGSMITH_API_KEY is set: leave it unset unless your policy allows that destination for this data
# too. The user_sentiment signal is off below: turned on, it sends the users' messages to an embedding endpoint.
#
# CODE: `code_base` is not set, and compass-input has no option for it. If you set it yourself, Compass reads the files of
# that folder unmasked (it skips only .env, .pem and .key files, and ignores .gitignore) and may send parts of them to the
# model: point it only at a folder that holds no data.
"""


@dataclass(frozen=True)
class Bundle:
    path: Path
    manifest: dict
    warnings: list[str]


# ---- reading ---------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Source:
    path: Path
    sha256: str
    traces: list[dict]

    @property
    def stem(self) -> str:
        return self.path.stem


def _parse(data: bytes, path: Path) -> list[dict]:
    """The traces in a file's bytes as the engine reads an export (load.load_bytes), and in a .jsonl file one line at a
    time, a line being a trace, a list of them or the API's {"data": [...]}. A file nested deeper than the Python reads
    (json.loads raises a RecursionError) is a refusal, not a crash."""
    try:
        if path.suffix.lower() != ".jsonl":
            return load_bytes(data, path.name)
        items: list[dict] = []
        for n, line in enumerate(data.splitlines(), 1):
            if line.strip():
                items += load_bytes(line, f"{path.name}, line {n}")
    except RecursionError:
        raise ReviewError(f"{path.name}: nested too deeply to read (more levels of arrays or objects than this Python "
                          "reads): export the traces as Langfuse writes them") from None
    if not items:
        raise ReviewError(f"{path.name}: no traces: a .jsonl export holds one Langfuse trace, with its observations, a line")
    return items


def _read(paths: Iterable[Path]) -> list[Source]:
    sources = []
    for path in paths:
        data = path.read_bytes()
        sources.append(Source(path, hashlib.sha256(data).hexdigest(), _parse(data, path)))
    return sources


def _pick(sources: list[Source], labels: Sequence[str] | None,
          excluded: Sequence[str] | None = None) -> list[tuple[Source, int, str, dict]]:
    """The traces to bundle, as (source, n, label, trace) in the files' order: every one, or the ones `labels` name, as
    `digest --trace` names them (the file's stem for its only trace, `stem#n` for each of several), with no limit of ten:
    a bundle is for many traces. `excluded` labels are then left out (what the gate refused, run again)."""
    available = {trace_label(s.stem, n, len(s.traces)): (s, n) for s in sources for n in range(1, len(s.traces) + 1)}
    wanted: dict[tuple[str, int], str] | None = None
    if labels is not None:
        if not labels:
            raise ReviewError("--trace is given no label: pick at least one trace, or leave --trace out for every trace")
        wanted = {}
        for label in labels:
            found = available.get(label)
            if found is None:
                listed = ", ".join(list(available)[:20]) + (" …" if len(available) > 20 else "")
                raise ReviewError(f"no trace {label!r} in these files: --trace takes one of {listed}")
            key = (found[0].stem, found[1])
            if key in wanted:
                raise ReviewError(f"--trace {label} is given twice" if wanted[key] == label
                                  else f"--trace {label} and --trace {wanted[key]} name the same trace")
            wanted[key] = label
    left: set[str] = set()
    if excluded is not None:
        if not excluded:
            raise ReviewError("--exclude is given no label: name at least one trace to leave out, or leave --exclude out")
        for label in excluded:
            if label not in available:
                listed = ", ".join(list(available)[:20]) + (" …" if len(available) > 20 else "")
                raise ReviewError(f"no trace {label!r} in these files: --exclude takes one of {listed}")
            if label in left:
                raise ReviewError(f"--exclude {label} is given twice")
            left.add(label)
    out = [(s, n, trace_label(s.stem, n, len(s.traces)), raw) for s in sources for n, raw in enumerate(s.traces, 1)
           if (wanted is None or (s.stem, n) in wanted) and trace_label(s.stem, n, len(s.traces)) not in left]
    if not out:
        raise ReviewError("--exclude leaves no trace: every trace the files hold, or --trace picked, is excluded")
    return out


# ---- completion ------------------------------------------------------------------------------------------------------

def _int(value) -> int:
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _zoned(value) -> str | None:
    """A time the export writes without a zone, with one: the engine reads it as UTC (load.parse_time), and Compass
    refuses it. None where it has a zone already, or isn't a time the export writes."""
    if not isinstance(value, str) or not TIMESTAMP.fullmatch(value):
        return None
    if "T" not in value and " " not in value:                  # a date: its first moment
        return f"{value}T00:00:00Z"
    return None if ZONE.search(value) else f"{value}Z"


def _usage(observation: dict) -> dict:
    """Langfuse's legacy `usage` (Compass's loader requires it, and reads `usageDetails` instead): from the counts the
    export records, zeros where it records none."""
    details = observation.get("usageDetails") if isinstance(observation.get("usageDetails"), dict) else {}
    given = _int(observation.get("promptTokens", details.get("input")))
    made = _int(observation.get("completionTokens", details.get("output")))
    return {"input": given, "output": made, "total": _int(observation.get("totalTokens", given + made))}


def complete(raw: dict, fills: Counter, label: str) -> dict:
    """A trimmed export's trace as a `traces get` body Compass's loader validates: only what is missing is filled (a
    null is missing where the field can't be null), every fill counted in `fills`, and no recorded value changed, but a
    time written without a zone, which gets the one the engine reads it in (UTC). A ReviewError names the trace by its
    label where Compass would refuse it: no trace id, an observation without an id or a startTime, two with one id, or
    one whose traceId is another trace's."""
    out = dict(raw)
    trace_id = out.get("id")
    if not isinstance(trace_id, str) or not trace_id:
        raise ReviewError(f"{label}: the trace has no trace id (`id`): Compass reads each trace by it")
    seen: set[str] = set()
    observations = []
    for original in out["observations"]:
        obs = dict(original)
        ident = obs.get("id")
        if not isinstance(ident, str) or not ident:
            raise ReviewError(f"{label}: an observation has no observation id (`id`)")
        if ident in seen:
            raise ReviewError(f"{label}: two observations share an observation id: Compass refuses a trace like that")
        seen.add(ident)
        if obs.get("traceId") not in (None, trace_id):
            raise ReviewError(f"{label}: an observation's traceId doesn't match its trace's id: Compass refuses it")
        if parse_time(obs.get("startTime")) is None:
            raise ReviewError(f"{label}: an observation has no startTime that is an ISO time, and Compass needs one for "
                              "each observation")
        if obs.get("traceId") is None:
            obs["traceId"] = trace_id
            fills["obs.traceId"] += 1
        for key in OBSERVATION_KEYS:
            if obs.get(key) is None:
                obs[key] = {"environment": ENVIRONMENT, "level": "DEFAULT", "usageDetails": {}, "costDetails": {}}[key]
                fills[f"obs.{key}"] += 1
        for key in OPTIONAL_KEYS:
            if key not in obs:
                obs[key] = None
                fills[f"obs.{key}"] += 1
        if obs.get("usage") is None:
            obs["usage"] = _usage(obs)
            fills["obs.usage"] += 1
        for key in ("startTime", "endTime", "completionStartTime"):
            zoned = _zoned(obs.get(key))
            if zoned is not None:
                obs[key] = zoned
                fills["time.zone_added"] += 1
        observations.append(obs)
    out["observations"] = observations
    for key in TRACE_KEYS:
        if out.get(key) is None:
            out[key] = {"tags": [], "public": False, "environment": ENVIRONMENT, "htmlPath": "", "scores": []}[key]
            fills[f"trace.{key}"] += 1
    if out.get("timestamp") is None:
        out["timestamp"] = min((o["startTime"] for o in observations), key=parse_time)
        fills["trace.timestamp"] += 1
    zoned = _zoned(out["timestamp"])
    if zoned is not None:
        out["timestamp"] = zoned
        fills["time.zone_added"] += 1
    return out


# ---- the folder ------------------------------------------------------------------------------------------------------

def _git(folder: Path, *args: str) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True, timeout=20, check=False,
                              stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return None


def git_state(path: Path) -> str:
    """What git makes of `path`, failing closed: "outside" (no work tree is there), "ignored" (git says so), "tracked" (git
    would track it) or "unknown", where a work tree is there (a .git folder, or the file a linked worktree has, at or above
    the folder) and git can't say: it is missing, slow, or refuses (exit 128, as for a repository of another owner)."""
    path = Path(os.path.abspath(path))
    probe = path
    while not probe.exists():
        probe = probe.parent
    if not probe.is_dir():
        probe = probe.parent
    repository = any((folder / ".git").exists() for folder in (probe, *probe.parents))
    inside = _git(probe, "rev-parse", "--is-inside-work-tree")
    if inside is None or inside.returncode != 0 or inside.stdout.strip() != "true":
        return "unknown" if repository else "outside"
    for form in (str(path), str(path) + os.sep):
        ignored = _git(probe, "check-ignore", "-q", form)
        if ignored is None or ignored.returncode not in (0, 1):      # 0 ignored, 1 not ignored, else: no answer
            return "unknown"
        if ignored.returncode == 0:
            return "ignored"
    return "tracked"


def _checked_out(out: str | os.PathLike) -> Path:
    out = Path(os.path.abspath(out))
    if out.exists():
        if not out.is_dir():
            raise ReviewError(f"--out {out} is a file: give a folder for the Compass bundle")
        if any(out.iterdir()):
            raise ReviewError(f"{out} isn't empty: a bundle goes into a new or an empty folder (--out), so that nothing "
                              "of an earlier one is mixed into it")
    state = git_state(out)
    if state == "tracked":
        raise ReviewError(f"{out} is inside a git work tree and git wouldn't ignore it: a bundle holds the traces' masked "
                          "text, so keep it outside the repository, or in a git-ignored folder (such as compass-bundles/)")
    if state == "unknown":
        raise ReviewError(f"{out} is inside a git work tree, and git could not say whether it ignores the folder (git is "
                          "missing, slow, or refused to answer): a bundle holds the traces' masked text, so keep it outside "
                          "the repository, or make git answer (`git status` in the repository) and try again")
    return out


def _write_text(path: Path, text: str) -> None:
    """Atomic, and for its owner alone: a temp file beside it, then a rename."""
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    descriptor = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(text.encode("utf-8"))
        os.replace(temp, path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def _write_all(out: Path, files: dict[str, str]) -> None:
    """Writes the files, the manifest last. A failure removes what this call made: its files, and the folder if it made
    that, so that a refused or failed bundle leaves nothing behind."""
    first = out
    while not first.parent.exists():
        first = first.parent
    created = not out.exists()
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        for name, text in files.items():
            _write_text(out / name, text)
    except BaseException:
        if created:
            shutil.rmtree(first, ignore_errors=True)
        else:
            for name in files:
                (out / name).unlink(missing_ok=True)
            for temp in out.glob(".*.tmp"):
                temp.unlink(missing_ok=True)
        raise


def _line(body: dict) -> str:
    """One trace as one line. Compass splits the file with str.splitlines, which breaks at U+2028, U+2029 and U+0085 as
    well as at a newline, so those are written as escapes (a JSON string can hold them raw); a lone surrogate, which
    UTF-8 can't hold, is written escaped with the rest of the line's non-ASCII."""
    text = json.dumps(body, ensure_ascii=False, allow_nan=False)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        text = json.dumps(body, ensure_ascii=True, allow_nan=False)
    return text.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029").replace("\x85", "\\u0085")


def config_text(conversations: int, engine: str, ethos: bool) -> str:
    """The compass.yaml of a bundle of `conversations` conversations, with or without an ETHOS file: also what
    `--check` makes again from the manifest, to hold a folder's compass.yaml to."""
    lines = [HEADER.format(engine=engine, compass=COMPASS_VERSION, traces=TRACES, not_covered=NOT_COVERED).rstrip("\n"),
             "output_path: insights.yml",
             f"max_tokens: {MAX_TOKENS}",
             f"model: {MODEL_PLACEHOLDER}   # replace: the model your policy allows for this data",
             f"api_base: {API_BASE_PLACEHOLDER}   # replace: its endpoint; this one never resolves",
             "trace:",
             f"  max_traces: {conversations}   # the conversations in {TRACES}: the default (100) would drop the oldest",
             "  langfuse_trace_export_file:",
             "    api_version: v3",
             f"    path: {TRACES}",
             "compass_signals:",
             "  user_sentiment: false   # true sends the users' messages to an embedding endpoint (Qwen3-Embedding-8B)"]
    if ethos:
        lines.append(f"ethos_path: {ETHOS}")
    return "\n".join(lines) + "\n"


def _engine_version() -> str:
    try:
        return metadata.version("sai-trace")
    except metadata.PackageNotFoundError:
        return "unknown"


# ---- the other inputs ------------------------------------------------------------------------------------------------

def read_hide_file(path: str | os.PathLike) -> list[str]:
    """The names in a file, one a line: blank lines and lines that start with # are skipped."""
    path = Path(os.path.abspath(path))
    if not path.is_file():
        raise ReviewError(f"no such file: {path}" if not path.exists() else f"--hide-file {path} is not a file")
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise ReviewError(f"{path.name} isn't UTF-8 text: list the names to hide one a line") from None
    return [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]


def _read_ethos(path: str | os.PathLike) -> str:
    """The ETHOS file's text, refused where Compass would refuse it (it reads it as UTF-8, and not empty)."""
    path = Path(os.path.abspath(path))
    if not path.exists():
        raise ReviewError(f"no such file: {path}")
    if not path.is_file():
        raise ReviewError(f"--ethos {path} is not a file: give the agent's ETHOS file")
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ReviewError(f"the ETHOS file {path.name} isn't UTF-8 text, and Compass reads it as UTF-8") from None
    if not text.strip():
        raise ReviewError(f"the ETHOS file {path.name} is empty, and Compass refuses an empty ETHOS.md: write the agent's "
                          "purpose and behavioural requirements in it, or leave --ethos out")
    return text


# ---- the bundle ------------------------------------------------------------------------------------------------------

@dataclass
class Traces:
    """The bundle's traces once masked, and what was counted on the way."""
    bodies: list[dict]
    index: list[dict]                                  # each trace's id in the bundle, its file's number and its place in it
    labels: list[str]                                  # each trace's label, as digest names it: for the messages only
    sessions: dict[str, tuple[int, set[int]]]          # a masked sessionId: its traces, and the numbers of their files
    fills: Counter
    raw: list[dict]                                    # each trace as it was read and completed: the gate learns its ids


def _traces(sources: list[Source], picked: Sequence[str] | None, excluded: Sequence[str] | None,
            masker: Masker) -> Traces:
    """Every chosen trace completed and masked: no trace id given twice. A ReviewError names the trace by its label, and
    never repeats a value of it."""
    done = Traces([], [], [], {}, Counter(), [])
    ids: dict[str, str] = {}
    number = {id(source): k for k, source in enumerate(sources, 1)}
    chosen: list[tuple[int, int, str, dict]] = []
    for source, n, label, raw in _pick(sources, picked, excluded):
        try:
            completed = complete(raw, done.fills, label)
        except RecursionError:
            raise ReviewError(f"{label}: nested too deeply to read: export the traces as Langfuse writes them") from None
        if completed["id"] in ids:
            raise ReviewError(f"{ids[completed['id']]} and {label} hold the same trace id: Compass reads each trace id "
                              "once, so give each trace once (drop one of the files, or pick the traces with --trace)")
        ids[completed["id"]] = label
        masker.learn(completed)                          # every trace's ids before any trace's text is masked
        chosen.append((number[id(source)], n, label, completed))
    for file, n, label, completed in chosen:
        try:
            body = masker.trace(completed)
        except ValueError as exc:
            raise ReviewError(f"{label}: {exc}") from None
        done.bodies.append(body)
        done.raw.append(completed)
        done.index.append({"id": body["id"], "file": file, "n": n})
        done.labels.append(label)
        session = body.get("sessionId")
        if session:
            count, where = done.sessions.get(session, (0, set()))
            done.sessions[session] = (count + 1, where | {file})
    return done


def _gate(texts: dict[str, str], traces: Traces, names: Sequence[str], manifest: dict) -> None:
    """The second look, by code that shares nothing with the masker (gate.py): the exact text that would be written is read
    again, a trace a line at a time, then the ETHOS file, the manifest and the config, and anything the gate refuses is a
    refusal of the whole bundle: nothing is written. The message lists every trace refused (the first MAX_LISTED), with the
    kinds and the fields, and never a value."""
    gate = Gate(names, traces.raw)
    refused = []
    for line, label in zip(texts[TRACES].split("\n")[:-1], traces.labels, strict=True):
        found = gate.trace(json.loads(line))
        if found:
            refused.append((label, found))
    if refused:
        listed = "; ".join(f"{label} ({summarize(found)})" for label, found in refused[:MAX_LISTED])
        more = f"; and {len(refused) - MAX_LISTED} more" if len(refused) > MAX_LISTED else ""
        raise ReviewError(f"masking left what the gate refuses in {plural(len(refused), 'trace')}: {listed}{more}: a fault "
                          "of the masker, not of your traces. Nothing was written. Leave them out with --exclude LABEL "
                          "(once for each), and report them")
    for found, name in ((gate.text(texts[ETHOS], "the ETHOS file") if ETHOS in texts else [], "the ETHOS file"),
                        (gate.value(manifest, "the manifest"), "the manifest"),
                        (gate.text(texts[CONFIG], CONFIG), CONFIG)):
        if found:
            raise ReviewError(f"{name}: masking left what the gate refuses in it ({summarize(found)}): a fault of the "
                              "engine, not of your traces. Nothing was written. Report it")


@dataclass(frozen=True)
class BuildOptions:
    """What shapes a bundle, apart from the files and the folder: the labels to `picked` (every trace if None), the names
    to `hide`, the `ethos` file, the pseudonyms' HMAC `key` (random if None: only a test gives one), the `now` the
    manifest says and whether the user said the endpoint is `endpoint_cleared` (the command builds only on their word; the
    manifest records it)."""
    picked: Sequence[str] | None = None
    hide: Sequence[str] = ()
    ethos: str | os.PathLike | None = None
    key: bytes | None = None
    now: datetime | None = None
    endpoint_cleared: bool = False
    excluded: Sequence[str] | None = None


def build(files: Sequence[str | os.PathLike], out: str | os.PathLike, options: BuildOptions | None = None,
          **given) -> Bundle:
    """The bundle of `files`' traces (every one, or the `options.picked` labels) in the folder `out`. Everything is checked
    and masked, and read again by the gate, before anything is written. The options are a BuildOptions, or its fields as
    keywords (which override it); a keyword it doesn't have is a TypeError, never ignored."""
    options = replace(options or BuildOptions(), **given)
    out = _checked_out(out)
    try:
        masker = Masker(options.key, options.hide)
    except ValueError as exc:
        raise ReviewError(f"--hide: {exc}") from None
    ethos_text = _read_ethos(options.ethos) if options.ethos is not None else None
    paths = trace_files(files)
    if not paths:
        raise ReviewError("give at least one trace file (a Langfuse export) to make a bundle from")
    sources = _read(paths)
    traces = _traces(sources, options.picked, options.excluded, masker)

    conversations = len(traces.sessions) + sum(1 for body in traces.bodies if not body.get("sessionId"))
    engine = _engine_version()
    manifest: dict = {
        "schema": SCHEMA, "engine": engine,
        "created": (options.now or datetime.now(UTC)).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "compass_version": COMPASS_VERSION,
        "sources": [{"file": k, "name_sha256": hashlib.sha256(s.path.name.encode("utf-8", "surrogatepass")).hexdigest()[:16],
                     "sha256": s.sha256, "traces": len(s.traces)} for k, s in enumerate(sources, 1)],
        "traces": len(traces.bodies), "conversations": conversations,
        "observations": sum(len(body["observations"]) for body in traces.bodies),
        "merged_sessions": sum(1 for count, _ in traces.sessions.values() if count > 1),
        "sessions_across_files": sum(1 for _, where in traces.sessions.values() if len(where) > 1),
        "completed": dict(sorted(traces.fills.items())),
        "masking": {kind: masker.masked[kind] for kind in KINDS}, "cleared": dict(masker.cleared),
        "ids_pseudonymized": masker.ids(),
        "options": {"ethos": ethos_text is not None,
                    "hide_names": len({" ".join(str(name).split()) for name in options.hide if str(name).strip()}),
                    "endpoint_cleared": options.endpoint_cleared},
        "index": traces.index,
    }
    texts = {TRACES: "".join(_line(body) + "\n" for body in traces.bodies)}
    if ethos_text is not None:                          # its own counts: what is in the ETHOS file is not in the traces
        before = Counter(masker.masked)
        texts[ETHOS] = masker.text(ethos_text)
        manifest["ethos"] = {"sha256": hashlib.sha256(texts[ETHOS].encode("utf-8")).hexdigest(),
                             "masked": {kind: masker.masked[kind] - before[kind] for kind in KINDS}}
    texts[CONFIG] = config_text(conversations, engine, ethos_text is not None)
    _gate(texts, traces, options.hide, manifest)
    texts[MANIFEST] = json.dumps(manifest, ensure_ascii=False, indent=1) + "\n"
    _write_all(out, texts)
    return Bundle(out, manifest, session_warnings(manifest))


def session_warnings(manifest: dict) -> list[str]:
    """What is worth knowing of how the traces fall into conversations, from a manifest's counts: traces that share a
    sessionId are one conversation to Compass, and a session may span several files. Said once, in these words, by the
    build and by the check."""
    warnings = []
    merged, across = manifest.get("merged_sessions") or 0, manifest.get("sessions_across_files") or 0
    if merged:
        warnings.append(f"{manifest.get('traces')} traces are read as {manifest.get('conversations')} conversations: "
                        f"traces that share a sessionId are one conversation ({plural(merged, 'session')} hold more than "
                        "one trace)")
    if across:
        warnings.append(f"{plural(across, 'session')} have traces in more than one file: Compass reads each as one "
                        "conversation, merged across the files")
    return warnings
