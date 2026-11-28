"""rescope: the one way to change, once a run has begun, which levers a candidate may use, where each lever's surfaces are, and the
level of the keep rule's gain test.

The rules are fixed before round 0 (loop design: a rule that moves with the results is a rule fitted to them), so rules.yaml
is sealed whole and a hand edit is a change verify-frozen names. rescope is the person's step when the scope really has to
move, or when the gain test's level does (a run found underpowered has no other way to say so): it seals the new rules again and
appends an audit entry to frozen/rules-history.jsonl (the reason, the levers, surfaces and gain level that changed, old and new,
and the hashes of the seal before and after), and says old → new in LOG.md. It refuses while the open round has a candidate that
was not measured, because that candidate was built, and would be judged, under the old rules; and it never seals over a change
that was made by hand.
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import yaml

from .frozen import read_history, require_frozen
from .hashing import sha256_text
from .protect import guard_texts
from .refusals import Refusal
from .rounds import compute_status
from .rules import HISTORY_FILE, LEVERS, RULES_FILE, SCOPE_VALUES, SEAL_FILE, check_gain_alpha, dump_rules, seal_text
from .workspace import MAX_REASON, Run, check_text, now_iso, required_role

MAX_PATTERN = 200


def _bad(name: str, problem: str) -> Refusal:
    return Refusal("bad-input", name=name, problem=problem)


def parse_levers(values: Sequence[str]) -> dict[str, str]:
    """--lever LEVER=SCOPE, once for each lever: the scope yes, no or with-approval."""
    found: dict[str, str] = {}
    for value in values:
        lever, sep, scope = value.partition("=")
        if not sep or not lever or not scope:
            raise _bad("--lever", f"{value!r} isn't lever=scope: write lever=yes, lever=no or lever=with-approval")
        if lever not in LEVERS:
            raise Refusal("unknown-lever", lever=lever, levers=", ".join(LEVERS))
        if scope not in SCOPE_VALUES:
            raise _bad("--lever", f"{scope!r} isn't a scope: write {', '.join(SCOPE_VALUES[:-1])} or {SCOPE_VALUES[-1]}")
        if lever in found:
            raise _bad("--lever", f"{lever} is given twice: give each lever once")
        found[lever] = scope
    return found


def _check_pattern(lever: str, pattern: object) -> str:
    shown = str(pattern)[:40]
    problem = (f"{lever} has a pattern ({shown!r}) that isn't a path inside the agent folder: write paths relative to it, "
               "such as skills/** or agent.yaml#system_prompt")
    if not isinstance(pattern, str) or not pattern or len(pattern) > MAX_PATTERN or pattern.startswith("/") \
            or "\\" in pattern or any(ord(char) < 32 for char in pattern):
        raise _bad("--surfaces", problem)
    path, sep, key = pattern.partition("#")
    if not path or (sep and not key) or ".." in path.split("/"):
        raise _bad("--surfaces", problem)
    return pattern


def read_surfaces(path: Path) -> dict[str, list[str]]:
    """The surfaces of --surfaces FILE: a YAML mapping of lever to a list of patterns (under a `surfaces:` key, too)."""
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except OSError:
        raise _bad("--surfaces", f"{path} can't be read: give a YAML file that maps a lever to a list of patterns") from None
    except (yaml.YAMLError, UnicodeDecodeError):
        raise _bad("--surfaces", f"{Path(path).name} isn't YAML: write a mapping of a lever to a list of patterns") from None
    if isinstance(data, dict) and set(data) == {"surfaces"} and isinstance(data["surfaces"], dict):
        data = data["surfaces"]
    if not isinstance(data, dict) or not data:
        raise _bad("--surfaces", f"{Path(path).name} isn't a mapping of a lever to a list of patterns: write, for example, "
                                 "skill: [skills/**]")
    found: dict[str, list[str]] = {}
    for lever, patterns in data.items():
        if lever not in LEVERS:
            raise Refusal("unknown-lever", lever=lever, levers=", ".join(LEVERS))
        if not isinstance(patterns, list):
            raise _bad("--surfaces", f"{lever} isn't a list of patterns: write {lever}: [skills/**], or [] for none")
        found[lever] = [_check_pattern(lever, pattern) for pattern in patterns]
    return found


def rescope_run(run: Run, *, levers: Mapping[str, str], surfaces: Mapping[str, list[str]], reason: str,
                by: str | None = None, gain_alpha: float | None = None) -> dict:
    """Change the scope of levers, the surfaces of levers and the level of the gain test, seal the rules again and record why, and
    by whom (a role). The audit entry."""
    reason = check_text(reason, "reason", MAX_REASON)
    role = required_role(by)
    if gain_alpha is not None:
        gain_alpha = check_gain_alpha(gain_alpha)
    if not levers and not surfaces and gain_alpha is None:
        raise _bad("rescope", "takes --lever, --surfaces, --gain-alpha or any of them: name what changes, for example --lever tool=no")
    named = " ".join(pattern for patterns in surfaces.values() for pattern in patterns)
    guard_texts(run.rules, {"reason": reason, **({"surfaces": named} if named else {})})
    require_frozen(run)                              # never seal over a change that was made by hand, or by a task that moved
    status = compute_status(run)
    if status.current is not None:
        waiting = [state.name for state in status.rounds[-1].candidates if state.compare not in ("KEEP", "DROP")]
        if waiting:
            raise Refusal("rescope-unmeasured", round=status.current, names=", ".join(waiting))
    rules = run.rules
    scope_changes = {lever: {"old": rules.change_scope[lever], "new": scope} for lever, scope in levers.items()
                     if rules.change_scope[lever] != scope}
    surface_changes = {lever: {"old": list(rules.surfaces[lever]), "new": list(patterns)}
                       for lever, patterns in surfaces.items() if list(rules.surfaces[lever]) != list(patterns)}
    gain_change = {"old": rules.gain_alpha, "new": gain_alpha} if gain_alpha is not None and gain_alpha != rules.gain_alpha else {}
    if not scope_changes and not surface_changes and not gain_change:
        raise _bad("rescope", "changes nothing: the rules already say that")
    new = replace(rules, change_scope={**rules.change_scope, **{lever: c["new"] for lever, c in scope_changes.items()}},
                  surfaces={**rules.surfaces, **{lever: c["new"] for lever, c in surface_changes.items()}},
                  gain_alpha=gain_change["new"] if gain_change else rules.gain_alpha)
    folder = run.root / "frozen"
    history_text = (folder / HISTORY_FILE).read_text(encoding="utf-8")
    entries = read_history(run)
    seal = seal_text(new)
    entry = {"n": len(entries), "at": now_iso(), "reason": reason, "by": role, "before_sha256": entries[-1]["after_sha256"],
             "after_sha256": sha256_text(seal), "change_scope": scope_changes, "surfaces": surface_changes,
             "gain_alpha": gain_change}
    parts = [f"lever {lever} {c['old']} → {c['new']}" for lever, c in scope_changes.items()]
    parts += [f"surfaces {lever} [{', '.join(c['old'])}] → [{', '.join(c['new'])}]" for lever, c in surface_changes.items()]
    if gain_change:
        parts.append(f"gain_alpha {gain_change['old']:g} → {gain_change['new']:g}")
    run.change_together({RULES_FILE: dump_rules(new), f"frozen/{SEAL_FILE}": seal,
                         f"frozen/{HISTORY_FILE}": history_text + json.dumps(entry) + "\n"},
                        status.closed, f"rescope: {'; '.join(parts)}; reason: {reason}")
    return entry
