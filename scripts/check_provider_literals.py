"""Fail when a file in the repository holds a literal that matches a real provider's credential format.

GitHub's push protection (and scanners such as gitleaks, TruffleHog and detect-secrets) read the text of a file, not what
it evaluates to. A test that needs a credential-shaped string (to prove that a masker finds a Slack webhook or an OpenAI
key) therefore builds it at run time, so that no file holds it whole:

    Python    two adjacent literals, cut after the provider's prefix:   "sk-" "abcdefghijklmnopqrstuvwx"
              (or "sk-" + body, or "".join(parts)); the value at run time is the same string
    JSON      one character of the prefix as a \\uXXXX escape:          "s\\u006b-abcdefghijklmnopqrstuvwx"
              (json.loads reads back the same text)

This script finds what a scanner would: a provider's prefix followed by a token body of that provider's shape, and a PEM
private key's BEGIN line. Its shapes are the real formats at their real lengths or a little under (and the masker's own,
which are looser), so a contributor's "fake" that is one character short of a real key is caught too. Only a literal's
first characters are printed, never the rest: a log of this script is not a leak.

    python scripts/check_provider_literals.py [ROOT]       scan ROOT (default: this repository); exit 1 on any literal
    python scripts/check_provider_literals.py --self-test  prove that each shape still catches its sample and not its
                                                           split form; exit 1 if one does not

Each suite of the repository runs both (tests/test_no_provider_literals.py), so a literal fails the suite that a
contributor is already running. Standard library only.
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

PEM = "PEM private key"

# (provider, regex): the whole token. A body's length is the real format's, or the masker's where that is shorter. The
# boundary before a token that starts with a letter or digit is checked in `find`: "task-..." is a word, not "sk-...".
PROVIDERS: tuple[tuple[str, str], ...] = (
    ("Slack incoming webhook URL",
     r"hooks\.slack\.com/(?:services|workflows|triggers)/[A-Z0-9]{2,}/[A-Za-z0-9]{2,}/[A-Za-z0-9/]{8,}"),
    ("Slack token", r"xox[abeoprs]-[A-Za-z0-9-]{10,}"),
    ("Slack app-level token", r"xapp-\d-[A-Za-z0-9]{2,}-[A-Za-z0-9-]{10,}"),
    ("Discord webhook URL", r"discord(?:app)?\.com/api/webhooks/\d{8,}/[A-Za-z0-9_-]{16,}"),
    ("Telegram bot token", r"\d{8,10}:[A-Za-z0-9_-]{30,}"),
    ("Stripe secret or restricted key", r"[sr]k_(?:live|test|prod)_[A-Za-z0-9]{10,}"),
    ("Stripe webhook secret", r"whsec_[A-Za-z0-9]{16,}"),
    ("Shopify token", r"shp(?:at|ss|ca|pa)_[A-Fa-f0-9]{16,}"),
    ("Perplexity key", r"pplx-[A-Za-z0-9]{16,}"),
    ("OpenAI, Anthropic or Langfuse key", r"sk-(?:(?:proj|svcacct|admin|lf|ant|or)-)?[A-Za-z0-9_-]{20,}"),
    ("Groq key", r"gsk_[A-Za-z0-9]{20,}"),
    ("NVIDIA key", r"nvapi-[A-Za-z0-9_-]{20,}"),
    ("GitHub token", r"gh[pousr]_[A-Za-z0-9]{30,}"),
    ("GitHub fine-grained token", r"github_pat_[A-Za-z0-9_]{22,}"),
    ("GitLab token", r"gl(?:pat|ptt|rt|oas|dt|imt|agent|cbt|ft|soat)-[A-Za-z0-9_-]{20,}"),
    ("AWS access key id", r"(?:A3T[A-Z0-9]|AKIA|ASIA|ABIA|ACCA)[A-Z0-9]{16}"),
    ("AWS secret access key beside its name",
     r"(?i:aws[_-]?secret[_-]?access[_-]?key)[\"']?\s*[:=]\s*[\"']?[A-Za-z0-9/+=]{40}"),
    ("AWS documentation's example secret", re.escape("wJalrXUtnFEMI/K7MDENG/" "bPxRfiCYEXAMPLEKEY")),
    ("Google API key", r"AIza[A-Za-z0-9_-]{30,}"),
    ("Google OAuth access token", r"ya29\.[A-Za-z0-9_-]{20,}"),
    ("Azure storage or bus key", r"(?:AccountKey|SharedAccessKey)=[A-Za-z0-9+/]{40,}={0,2}"),
    ("npm token", r"npm_[A-Za-z0-9]{30,}"),
    ("PyPI token", r"pypi-AgE[A-Za-z0-9_-]{20,}"),
    ("DigitalOcean token", r"do[opr]_v1_[A-Fa-f0-9]{32,}"),
    ("age secret key", r"AGE-SECRET-KEY-1[A-Z0-9]{20,}"),
    ("JSON Web Token", r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    (PEM, r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----"),
    ("Twilio key or account SID", r"(?:AC|SK)[0-9a-f]{32}(?![A-Za-z0-9])"),
    ("SendGrid key", r"SG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}"),
    ("Mailgun key", r"key-[0-9a-f]{32}(?![A-Za-z0-9])"),
    ("Hugging Face token", r"hf_[A-Za-z0-9]{30,}"),
    ("Datadog key beside its name",
     r"(?i:\b(?:dd|datadog)[_-]?(?:api|app|application)[_-]?key)[\"']?\s*[:=]\s*[\"']?[0-9a-f]{32,40}\b"),
    ("Square token", r"sq0(?:atp|csp)-[A-Za-z0-9_-]{22,}"),
    ("Databricks token", r"dapi[0-9a-f]{32}"),
    ("Linear key", r"lin_api_[A-Za-z0-9]{32,}"),
    ("Atlassian API token", r"ATATT3[A-Za-z0-9_=-]{20,}"),
    ("Postman key", r"PMAK-[0-9a-f]{24}-[0-9a-f]{34}"),
    ("Grafana service-account token", r"glsa_[A-Za-z0-9]{32}_[0-9a-f]{8}"),
    ("Replicate token", r"r8_[A-Za-z0-9]{36,}"),
)
_COMPILED = tuple((name, re.compile(source)) for name, source in PROVIDERS)

# Where the repository is not a git checkout, the folders a tool makes are not read.
_SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}


def _inside_a_word(text: str, start: int) -> bool:
    """A letter or digit runs into the match: "task-..." is a word, not a key that starts "sk-". A line break written as
    an escape (\\n, \\t in JSON or Python source) ends in a letter too, but a token can follow it."""
    if not start:
        return False
    before = text[start - 1]
    if not (before.isascii() and before.isalnum()):
        return False
    return not (before in "nrtbf" and start >= 2 and text[start - 2] == "\\")


def find(text: str) -> Iterator[tuple[int, int, str]]:
    """(start, end, provider) of each provider-shaped literal in `text`."""
    for name, pattern in _COMPILED:
        for match in pattern.finditer(text):
            if match.group(0)[0].isalnum() and _inside_a_word(text, match.start()):
                continue
            yield match.start(), match.end(), name


def scan_text(text: str) -> Iterator[tuple[int, str, str]]:
    """(line number, provider, what to show of the literal) for each provider-shaped literal in `text`: its first six
    characters, or all of a PEM header (which is no secret)."""
    for start, end, name in find(text):
        yield text.count("\n", 0, start) + 1, name, text[start:end] if name == PEM else text[start:start + 6]


def source_files(root: Path) -> list[Path]:
    """The files a contributor would commit: tracked, and untracked but not ignored (a new test, before `git add`)."""
    try:
        listed = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            capture_output=True, check=True, timeout=60).stdout
        names = [name for name in listed.decode("utf-8", "surrogateescape").split("\0") if name]
        return [root / name for name in names if (root / name).is_file()]
    except (OSError, subprocess.SubprocessError):
        return [path for path in sorted(root.rglob("*"))
                if path.is_file() and not _SKIP_DIRS.intersection(path.relative_to(root).parts)]


def scan(root: Path) -> list[str]:
    """One line per provider-shaped literal under `root`: `path:line: provider (starts "sk-abc")`."""
    found: list[str] = []
    for path in source_files(root):
        data = path.read_bytes()
        if b"\0" in data[:8192]:          # a binary file (a spreadsheet, a picture): not text a scanner reads as source
            continue
        text = data.decode("utf-8", "replace")
        for line, provider, start in sorted(scan_text(text)):
            found.append(f'{path.relative_to(root).as_posix()}:{line}: {provider} (starts "{start}")')
    return found


def report(found: list[str]) -> str:
    return (f"{len(found)} literal(s) a secret scanner would match (GitHub's push protection blocks a push that holds one):\n"
            + "\n".join(f"  {line}" for line in found)
            + '\nBuild it at run time instead, so that no file holds it whole: in Python two adjacent literals cut after '
              'the prefix ("sk-" "abc...", or "sk-" + body); in JSON one character of the prefix as a \\uXXXX escape '
              '("s\\u006b-abc..."). The value at run time is the same string.')


# ---- self-test ------------------------------------------------------------------------------------------------------------
# One sample per provider, as the parts a test would join: a sample is never written whole here, so this file passes its
# own scan.
_A = "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"
SAMPLES: dict[str, tuple[str, ...]] = {
    "Slack incoming webhook URL": ("https://hooks.slack.com/", "services/T01ABCDEF/B02GHIJKL/", "xYz9AbCdEfGhIjKlMnOpQrSt"),
    "Slack token": ("xox", "b-1234567890-", "abcdefghij"),
    "Slack app-level token": ("xapp", "-1-A0123456789-", "1234567890abcdef"),
    "Discord webhook URL": ("https://discord.com/api/", "webhooks/123456789012345678/", _A[:30]),
    "Telegram bot token": ("123456789", ":AAEhBP0av28ZqL7wXyZ0aBcDeFgHiJkLmNo"),
    "Stripe secret or restricted key": ("sk", "_live_", _A[:24]),
    "Stripe webhook secret": ("whsec", "_", _A[:32]),
    "Shopify token": ("shpat", "_", "0123456789abcdef0123456789abcdef"),
    "Perplexity key": ("pplx", "-", _A[:40]),
    "OpenAI, Anthropic or Langfuse key": ("sk", "-proj-", _A[:30]),
    "Groq key": ("gsk", "_", _A[:40]),
    "NVIDIA key": ("nvapi", "-", _A[:30]),
    "GitHub token": ("ghp", "_", _A),
    "GitHub fine-grained token": ("github", "_pat_", "11ABCDEFG0abcdefghij_klmnopqrstuvwxyz0123"),
    "GitLab token": ("glpat", "-", "abcdefghij0123456789"),
    "AWS access key id": ("AKIA", "ABCDEFGHIJKLMNOP"),
    "AWS secret access key beside its name": ("AWS_SECRET_", "ACCESS_KEY=", "A" * 40),
    "AWS documentation's example secret": ("wJalrXUtnFEMI/K7MDENG/", "bPxRfiCYEXAMPLEKEY"),
    "Google API key": ("AIza", "SyA-abcdefghijklmnopqrstuvwxyz01234"),
    "Google OAuth access token": ("ya29", ".", _A[:30]),
    "Azure storage or bus key": ("Account", "Key=", "A" * 44),
    "npm token": ("npm", "_", _A),
    "PyPI token": ("pypi", "-AgEIcHlwaS5vcmc", _A),
    "DigitalOcean token": ("dop", "_v1_", "ab12" * 16),
    "age secret key": ("AGE-SECRET", "-KEY-1", "Q" * 58),
    "JSON Web Token": ("ey", "JhbGciOiJIUzI1NiJ9.", "eyJzdWIiOiIxMjM0NTY3ODkwIn0.", "abcdefghijk"),
    PEM: ("-----BEGIN RSA ", "PRIVATE KEY-----"),
    "Twilio key or account SID": ("AC", "0123456789abcdef0123456789abcdef"),
    "SendGrid key": ("SG", ".", _A[:22], ".", _A[:43]),
    "Mailgun key": ("key", "-", "0123456789abcdef0123456789abcdef"),
    "Hugging Face token": ("hf", "_", _A),
    "Datadog key beside its name": ("DD_API_", "KEY=", "0123456789abcdef0123456789abcdef"),
    "Square token": ("sq0", "atp-", _A[:26]),
    "Databricks token": ("dapi", "0123456789abcdef0123456789abcdef"),
    "Linear key": ("lin", "_api_", _A[:36]),
    "Atlassian API token": ("ATATT", "3", _A),
    "Postman key": ("PMAK", "-", "0123456789abcdef01234567", "-", "0123456789abcdef0123456789abcdef01"),
    "Grafana service-account token": ("gl", "sa_", "0123456789abcdef0123456789abcdef", "_", "01234567"),
    "Replicate token": ("r8", "_", _A),
}
# What a scanner (and so this script) leaves alone: a body too short to be a key, a word that merely holds a prefix, and
# other headers and shapes that are not a provider's secret.
NOT_FLAGGED = (
    "sk" "-short", "xoxb" "-123", "ghp" "_" + "A" * 20, "AKIA" "EXAMPLEEXAMPLE1", "eyJabc.def.ghi", "nvapi" "-short",
    "the task-force-leader-for-agents-2026-q4", "risk-assessment-for-agent-memory-systems", "disk-usage-report-for-nodes",
    "-----BEGIN PUBLIC KEY-----", "-----BEGIN CERTIFICATE-----", "pk_" "live_" + "a" * 30, "Bearer abcdefghijklmnop1234",
    "postgres://admin:pw0rd@db.example.test/app",
)


def self_test() -> list[str]:
    """What is wrong with the shapes: each has a sample and must catch it, as a whole string and inside a line of code or
    JSON, and none its split form (the form a test writes); the harmless texts, and a prefix glued to a word, are left
    alone."""
    wrong: list[str] = [f"{name}: a shape with no sample" for name, _ in PROVIDERS if name not in SAMPLES]
    wrong += [f"{name}: a sample of no shape" for name in SAMPLES if name not in {n for n, _ in PROVIDERS}]
    for provider, parts in SAMPLES.items():
        whole = "".join(parts)
        for text in (whole, f"x = {whole!r}\n", f'{{"k": "{whole}"}}', f"key {whole} next"):
            if provider not in {name for _, name, _ in scan_text(text)}:
                wrong.append(f"{provider}: not caught in {text[:18]!r}...")
        split = '"' + '" "'.join(parts) + '"'
        if list(scan_text(split)):
            wrong.append(f"{provider}: its split form is caught: {split[:30]!r}")
    wrong += [f"a harmless text is caught: {text[:30]!r}" for text in NOT_FLAGGED if list(scan_text(text))]
    groq = "".join(SAMPLES["Groq key"])
    if list(scan_text("a" + groq)):
        wrong.append("a prefix glued to a word is caught")
    if not list(scan_text("(" + groq + ")")):
        wrong.append("a prefix after punctuation is not caught")
    if not list(scan_text("a line\\n" + groq)):
        wrong.append("a prefix after an escaped line break is not caught")
    if [line for line, _, _ in scan_text("one\ntwo\n" + groq)] != [3]:
        wrong.append("a literal's line number is wrong")
    return wrong


def main(argv: list[str]) -> int:
    if "--self-test" in argv:
        wrong = self_test()
        print("\n".join(wrong) if wrong else
              f"ok: {len(SAMPLES)} shapes catch their samples; their split forms and {len(NOT_FLAGGED)} harmless texts are left alone")
        return 1 if wrong else 0
    paths = [arg for arg in argv if not arg.startswith("-")]
    root = Path(paths[0]).resolve() if paths else Path(__file__).resolve().parents[1]
    found = scan(root)
    print(report(found) if found else f"ok: no provider-shaped literal in {root}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
