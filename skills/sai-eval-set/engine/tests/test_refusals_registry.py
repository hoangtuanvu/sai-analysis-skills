"""Every refusal the engine can give is exercised by a test, and each says what to do instead."""

from pathlib import Path

from sai_evalset.refusals import REFUSALS

TESTS = Path(__file__).parent


def test_every_refusal_is_exercised():
    sources = "\n".join(path.read_text(encoding="utf-8") for path in TESTS.glob("test_*.py")
                        if path.name != Path(__file__).name)
    missing = [key for key in REFUSALS if f'"{key}"' not in sources]
    assert not missing, missing


def test_every_refusal_says_what_to_do():
    assert all(": " in template for template in REFUSALS.values())
