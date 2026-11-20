"""Every module of the engine and of its tests compiles without a SyntaxWarning, such as an invalid escape in a string
that isn't raw (a regex's word class in a docstring), which a later Python makes an error. Each is compiled from its
source: an import would read the cached bytecode, and warn of nothing."""

import warnings
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]
SOURCES = sorted(path for folder in ("sai_trace", "tests") for path in (ENGINE / folder).rglob("*.py"))


def test_every_module_compiles_without_a_syntax_warning():
    assert any(path.name == "check.py" for path in SOURCES) and any(path.parent.name == "practice_checks"
                                                                    for path in SOURCES)
    warned = []
    for path in SOURCES:
        with warnings.catch_warnings():
            warnings.simplefilter("error", SyntaxWarning)
            try:
                compile(path.read_text(encoding="utf-8"), str(path), "exec")
            except (SyntaxError, SyntaxWarning) as exc:      # a SyntaxWarning made an error is raised as a SyntaxError
                warned.append(f"{path.relative_to(ENGINE)}:{getattr(exc, 'lineno', '?')}: {exc}")
    assert not warned, warned
