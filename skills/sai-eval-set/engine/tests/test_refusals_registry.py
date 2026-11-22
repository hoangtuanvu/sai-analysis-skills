"""Every refusal the engine can give is exercised by a test, and each says what to do instead."""

import ast
import io
from pathlib import Path

import openpyxl
import pytest
from sai_evalset.corpus import parse_corpus_map
from sai_evalset.packs import get_pack
from sai_evalset.refusals import REFUSALS
from sai_evalset.status import parse_status
from sai_evalset.tables import read_table

TESTS = Path(__file__).parent
ENGINE = TESTS.parent / "sai_evalset"
ERROR_TEXT = {"masker.mask(str(exc))"}       # an error's own text: test_table_errors_say_what_to_do holds it
VN = get_pack("vn-legal")
HEADER = "id,version_from,effective_from,effective_to,status,replaced_by\n"


def _workbook() -> bytes:
    out = io.BytesIO()
    openpyxl.Workbook().save(out)
    return out.getvalue()


BAD_TABLES = [
    lambda: list(read_table("q.csv", b"C\xe2u h\xf3i\nV\xe0\n").rows),
    lambda: read_table("q.xlsx", b"not a workbook"),
    lambda: read_table("q.xlsx", _workbook(), sheet="Nope"),
    lambda: list(read_table("q.jsonl", b"{oops\n").rows),
    lambda: list(read_table("q.jsonl", b"[1]\n").rows),
    lambda: read_table("q.pdf", b"%PDF"),
    lambda: parse_status(b"id,status\n", VN),
    lambda: parse_status((HEADER + "31/2099/QH99@2099-01-01,2099-01-01,,,in_force,\n").encode(), VN),
    lambda: parse_status((HEADER + "31/2099/QH99,someday,,,in_force,\n").encode(), VN),
    lambda: parse_status((HEADER + "31/2099/QH99,2099-01-01,,,gone,\n").encode(), VN),
    lambda: parse_corpus_map(b"\xff\xfe", VN),
    lambda: parse_corpus_map(b"just,two\n", VN),
    lambda: parse_corpus_map(b"ref,corpus_id\n31/2099/QH99,\n", VN),
    lambda: parse_corpus_map(b"ref,corpus_id\n31/2099/QH99,a\n31/2099/QH99,b\n", VN),
]


def test_every_refusal_is_exercised():
    sources = "\n".join(path.read_text(encoding="utf-8") for path in TESTS.glob("test_*.py")
                        if path.name != Path(__file__).name)
    missing = [key for key in REFUSALS if f'"{key}"' not in sources]
    assert not missing, missing


def test_every_refusal_says_what_to_do():
    assert all(": " in template for template in REFUSALS.values())


def test_bad_input_says_what_to_do():
    """A bad-input refusal reads "<file>: <problem>", and its problem says what to do: it holds ": " too (M11)."""
    wrong = []
    for path in sorted(ENGINE.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "Refusal" and node.args
                    and isinstance(node.args[0], ast.Constant) and node.args[0].value == "bad-input"):
                continue
            given = next((keyword.value for keyword in node.keywords if keyword.arg == "problem"), None)
            if isinstance(given, ast.Constant):
                says = isinstance(given.value, str) and ": " in given.value
            elif isinstance(given, ast.JoinedStr):
                says = any(isinstance(part, ast.Constant) and ": " in part.value for part in given.values)
            else:
                says = given is not None and ast.unparse(given) in ERROR_TEXT
            if not says:
                wrong.append(f"{path.relative_to(ENGINE)}:{node.lineno}")
    assert not wrong, wrong


@pytest.mark.parametrize("bad", BAD_TABLES, ids=[str(n) for n in range(len(BAD_TABLES))])
def test_table_errors_say_what_to_do(bad):
    """The refusals that pass an error's text on say what to do through it (M11)."""
    with pytest.raises(ValueError) as caught:
        bad()
    assert ": " in str(caught.value), str(caught.value)
