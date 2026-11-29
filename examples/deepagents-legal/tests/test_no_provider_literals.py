"""No file in the repository holds a credential in a form a secret scanner matches.

GitHub's push protection, and scanners such as gitleaks and detect-secrets, read the text of a file. A test that needs a
credential-shaped string (to show that a masker finds a Slack webhook, an OpenAI key or a PEM header) writes it in two
pieces, cut after the provider's prefix, so that no file holds it whole and its value at run time is the same:

    "sk-" "abcdefghijklmnopqrstuvwx"          two adjacent literals in Python (or "sk-" + body)
    "s\\u006b-abcdefghijklmnopqrstuvwx"        one escaped character of the prefix in JSON, which json.loads reads back

scripts/check_provider_literals.py finds a literal by a provider's shape (its prefix, then a body of its length), and its
`--self-test` holds each shape to a sample, so a pattern that stops matching fails too. This test runs both, so the suite a
contributor is already running fails on a literal; the same test is in each suite of the repository. A skill installed on
its own has no scripts/ folder beside it, and the test is skipped there.
"""

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "check_provider_literals.py"
if not SCRIPT.is_file():
    pytest.skip("the skill is installed on its own: the repository's scripts/ folder is not beside it",
                allow_module_level=True)

_spec = importlib.util.spec_from_file_location("check_provider_literals", SCRIPT)
guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard)


def test_no_file_holds_a_literal_a_secret_scanner_matches():
    files = guard.source_files(REPO)
    assert SCRIPT in files and any(path.suffix == ".json" for path in files), "the scan found no files to read"
    found = guard.scan(REPO)
    assert not found, guard.report(found)


def test_the_guard_catches_each_shape_and_leaves_its_split_form_alone():
    wrong = guard.self_test()
    assert not wrong, wrong
