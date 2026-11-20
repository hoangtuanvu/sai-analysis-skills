"""One observation's field, masked and cut: how a flag is verified without loading a whole trace into a conversation."""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from pathlib import Path

from .load import holds_label, load_file, trace_label
from .privacy import CARRIED, credential_key, shown

Loader = Callable[[Path], list[dict]]           # a trace file's traces, as load.load_file reads them

FIELDS = ("input", "output", "metadata", "raw")
MIN_PREFIX = 6
STEP = re.compile(r"""\[(\d+)\]|\[(?:"([^"]*)"|'([^']*)')\]|\.?([^.\[\]]+)""")


def walk(value, path: str):
    """Follow a path like messages.3.content, messages[3].content or [\"service.name\"]; an empty path is the value
    itself. A dotted segment of digits indexes a list, so a path needs no brackets or quotes."""
    return walk_keyed(value, path)[0]


def walk_keyed(value, path: str) -> tuple[object, str | None]:
    """`walk`, and the key the value sits under when the path's last step takes a mapping's key: None after a list's
    index, and for an empty path. A string is masked beside its key, as the dump `show` prints of its mapping reads
    it (privacy.hidden_by_the_dump). Inside the JSON schema values of a property named for a credential (its default,
    const, enum or examples, through lists: privacy.CARRIED), the key is the credential's name, as privacy.mask_value
    and the dump `show` prints (privacy.carried) mask those values."""
    under: str | None = None
    carry: str | None = None                    # the credential whose schema values the path is inside, if any
    for name, indexed, value in trail(value, path):
        if indexed:
            under = carry
        else:
            carry = under if carry is None and name in CARRIED and credential_key(under) else None
            under = carry or name
    return value, under


def trail(value, path: str) -> list[tuple[str, bool, object]]:
    """Each step `walk` takes along `path`, as (the step, whether it indexes a list, the value it reaches): the last
    is the value the path names. A KeyError says where the path stops."""
    steps = []
    for index, double, single, key in STEP.findall(path):
        name = double or single or key
        try:
            if index or (key.isdigit() and isinstance(value, list)):
                value = value[int(index or key)]
                steps.append((index or key, True, value))
            else:
                value = value[name]
                steps.append((name, False, value))
        except (KeyError, IndexError, TypeError) as exc:
            raise KeyError(f"path {path!r} stops at {name or index!r}") from exc
    return steps


def find_observation(file: Path | list[Path], observation: str, select: list[tuple[str, int]] | None = None,
                     load: Loader = load_file, trace: str | None = None) -> dict:
    """The observation with this id, or the only one whose id starts with it (at least MIN_PREFIX characters), in one
    trace file or across several; with `select`, only in those (file stem, n-th trace from 1) traces, which are the
    ones the review covers, and with `trace`, only in the trace of that label, as digest.md writes it (stem, or
    stem#n: load.trace_label). Files are read one at a time with `load` (a review's reads each as `digest` read it:
    review.Review.load).

    An id is one observation's: an exact id in more than one of the traces searched is refused, naming the traces that
    hold it, and so is a prefix that more than one id starts with. Within a trace, the first observation with the id
    is the one, as a revision's `at` reads it (revisions._Traces.observation)."""
    files = [Path(f) for f in file] if isinstance(file, list) else [Path(file)]
    wanted = None if select is None else set(select)
    prefix_ok = len(observation) >= MIN_PREFIX
    where = ("this review's traces" if wanted is not None
             else files[0].name if len(files) == 1 else "these files")
    exact: dict[str, dict] = {}                 # the first observation with the id, by the label of its trace
    matches: list[tuple[str, dict]] = []        # (label, observation) for each id that only starts with it
    searched = False
    for label, raw in _traces(files, wanted, load, trace):
        searched = True
        for found in raw["observations"]:
            found_id = str(found.get("id", ""))
            if found_id == observation:
                exact.setdefault(label, found)
            elif prefix_ok and found_id.startswith(observation):
                matches.append((label, found))
    if trace is not None:
        if not searched:
            labels = ", ".join(label for label, _ in _traces(files, wanted, load))
            raise KeyError(f"no trace {trace!r} in {where}: --trace takes one of {labels}")
        where = f"trace {trace}"
    if len(exact) > 1:
        raise KeyError(f"{observation!r} is an observation's id in {len(exact)} traces ({', '.join(exact)}): give "
                       "--trace with one of their labels to read it from that trace")
    if exact:
        return next(iter(exact.values()))
    if not prefix_ok:
        raise KeyError(f"{observation!r}: give at least {MIN_PREFIX} characters of an observation id")
    if not matches:
        raise KeyError(f"no observation {observation!r} in {where}")
    if len(matches) > 1:
        several = len({label for label, _ in matches}) > 1
        raise KeyError(f"{observation!r} matches {len(matches)} observations: "
                       + ", ".join(str(o.get("id")) + (f" in {label}" if several else "") for label, o in matches[:10]))
    return matches[0][1]


def narrowed(files: list[Path], select: Iterable[tuple[str, int]] | None = None,
             trace: str | None = None) -> list[Path]:
    """The files, in order, that may hold a trace searched: those a (stem, n) pair of `select` names, where it is given,
    and the one that gives the trace labelled `trace` its label, where that is given (load.holds_label: its stem for
    its only trace, stem#n for each of several), never a file whose stem only starts the label."""
    stems = None if select is None else {stem for stem, _ in select}
    return [path for path in files
            if (stems is None or path.stem in stems) and (trace is None or holds_label(path.stem, trace))]


def _traces(files: list[Path], wanted: set[tuple[str, int]] | None, load: Loader, only: str | None = None):
    """(label, trace) for each trace searched, file by file: those of the (stem, n) pairs `wanted`, where given, and
    the one labelled `only`, where given. A file is read only where it may hold one (narrowed)."""
    for path in narrowed(files, wanted, only):
        traces = load(path)
        for n, raw in enumerate(traces, 1):
            label = trace_label(path.stem, n, len(traces))
            if (wanted is None or (path.stem, n) in wanted) and (only is None or label == only):
                yield label, raw


def show(file: Path | list[Path], observation: str, field: str = "input", path: str | None = None, max_chars: int = 4000,
         select: list[tuple[str, int]] | None = None, load: Loader = load_file, trace: str | None = None) -> str:
    """One observation's field (or `path` inside it), masked and cut to `max_chars`: find_observation finds it, in the
    trace labelled `trace` where one is given. A string is masked beside the key it sits under (walk_keyed), as the dump
    of its mapping masks it, and anything else is printed as its masked dump (privacy.shown)."""
    if field not in FIELDS:
        raise KeyError(f"field must be one of {', '.join(FIELDS)}")
    found = find_observation(file, observation, select, load, trace)
    value = found if field == "raw" else found.get(field)
    key = None
    if path:
        value, key = walk_keyed(value, path)
    text = shown(value, key)
    if len(text) > max_chars:
        text = f"{text[:max_chars]}… [{len(text) - max_chars:,} more characters]"
    return text
