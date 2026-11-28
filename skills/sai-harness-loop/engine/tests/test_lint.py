"""The engine and its tests hold no import that is never used and no local that is never read (ruff's F401 and F841): a review
found three of the first and one of the second, in code that had been moved. A small check of our own, so that it holds
wherever the tests run, where ruff may not be."""
from __future__ import annotations

import ast
from pathlib import Path

TESTS = Path(__file__).parent
FILES = sorted([*(TESTS.parent / "sai_loop").glob("*.py"), *TESTS.glob("*.py")])


def _names_used(tree: ast.AST) -> set[str]:
    used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    for node in ast.walk(tree):                                   # the base of a dotted name, and a name in a string annotation
        if isinstance(node, ast.Attribute):
            base = node
            while isinstance(base, ast.Attribute):
                base = base.value
            if isinstance(base, ast.Name):
                used.add(base.id)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            used |= {item.value for item in ast.walk(node.value) if isinstance(item, ast.Constant) and isinstance(item.value, str)}
    return used


def unused_imports(source: str) -> list[str]:
    tree = ast.parse(source)
    lines = source.splitlines()
    used = _names_used(tree)
    found = []
    for node in tree.body:
        if isinstance(node, ast.Import | ast.ImportFrom) and not (isinstance(node, ast.ImportFrom) and node.module == "__future__"):
            if "noqa" in lines[node.lineno - 1]:
                continue
            for alias in node.names:
                name = (alias.asname or alias.name).split(".")[0]
                if name not in used and name != "*":
                    found.append(f"{name} (line {node.lineno})")
    return found


def unread_locals(source: str) -> list[str]:
    found = []
    for function in (node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)):
        read = {node.id for node in ast.walk(function) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
        declared = {name for node in ast.walk(function) if isinstance(node, ast.Global | ast.Nonlocal) for name in node.names}
        for node in ast.walk(function):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name not in read and name not in declared and name != "_":
                    found.append(f"{name} (line {node.lineno})")
    return found


def test_no_file_imports_a_name_it_does_not_use():
    found = {path.name: unused_imports(path.read_text(encoding="utf-8")) for path in FILES}
    assert {name: unused for name, unused in found.items() if unused} == {}


def test_no_function_assigns_a_local_it_never_reads():
    found = {path.name: unread_locals(path.read_text(encoding="utf-8")) for path in FILES}
    assert {name: unused for name, unused in found.items() if unused} == {}


def test_the_check_itself_sees_what_it_is_for():
    assert unused_imports("import os\nimport sys\nprint(os.name)\n") == ["sys (line 2)"]
    assert unused_imports("from a import b, c\nprint(c)\n") == ["b (line 1)"]
    assert unused_imports("import os.path\nprint(os.sep)\n") == []
    assert unused_imports("from a import b  # noqa: F401\n") == []
    assert unused_imports("from __future__ import annotations\n") == []
    assert unread_locals("def f():\n    x = 1\n    y = 2\n    return y\n") == ["x (line 2)"]
    assert unread_locals("def f():\n    x = 1\n    def g():\n        return x\n    return g\n") == []
    assert unread_locals("def f():\n    a, b = 1, 2\n    return 3\n") == []
