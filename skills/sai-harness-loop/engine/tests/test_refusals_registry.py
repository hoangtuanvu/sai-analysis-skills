"""Every refusal the engine can give is exercised by a test, and each says what to do instead."""
from __future__ import annotations

import ast
from pathlib import Path

from sai_loop.refusals import REFUSALS

from tests.helpers import key_of

TESTS = Path(__file__).parent
ENGINE = TESTS.parent / "sai_loop"


def test_every_refusal_is_exercised():
    sources = "\n".join(path.read_text(encoding="utf-8") for path in TESTS.glob("test_*.py")
                        if path.name != Path(__file__).name)
    missing = [key for key in REFUSALS if f'"{key}"' not in sources]
    assert not missing, missing


def test_every_refusal_says_what_to_do():
    assert all(": " in template for template in REFUSALS.values())


def test_every_refusal_is_a_key_the_engine_uses():
    used = set()
    for path in ENGINE.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "Refusal" and node.args
                    and isinstance(node.args[0], ast.Constant)):
                used.add(node.args[0].value)
    assert used == set(REFUSALS), (used - set(REFUSALS), set(REFUSALS) - used)


def _says_what_to_do(given: ast.AST | None) -> bool:
    if isinstance(given, ast.Constant):
        return isinstance(given.value, str) and ": " in given.value
    if isinstance(given, ast.JoinedStr):
        return any(isinstance(part, ast.Constant) and ": " in part.value for part in given.values)
    if isinstance(given, ast.BinOp):                          # a text built by joining strings
        return ": " in ast.unparse(given)
    return isinstance(given, ast.Name) and given.id == "problem"      # a helper passing its argument on: its callers are held


def test_a_bad_input_problem_says_what_to_do():
    """A bad-input refusal reads "<name>: <problem>", and its problem says what to do: it holds ": " too. The helpers named
    _bad, which make such a refusal, are held the same way at their call sites."""
    wrong = []
    for path in sorted(ENGINE.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", None)
            if name == "Refusal" and node.args and isinstance(node.args[0], ast.Constant) \
                    and node.args[0].value == "bad-input":
                given = next((keyword.value for keyword in node.keywords if keyword.arg == "problem"), None)
            elif name == "_bad" and len(node.args) == 2:
                given = node.args[1]
            else:
                continue
            if not _says_what_to_do(given):
                wrong.append(f"{path.name}:{node.lineno}")
    assert not wrong, wrong


def test_a_message_is_matched_to_its_key():
    assert key_of("error: /x isn't empty: choose a new folder for the run") == "folder-not-empty"
    assert key_of("error: nothing like any refusal") is None
