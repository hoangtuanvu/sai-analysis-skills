"""NeMo Relay in the harness, optional: LEGAL_RELAY=1 records the run as ATOF events and an ATIF trajectory.

Spike S3's findings: the observability component's config is `version = 4`; Relay needs both its Deep Agents
middleware (added in graph.py) and its callback handler (here); nothing wraps the run in an Agent scope of its own.

What Relay publishes is stripped unless the team asks for the content. Whenever LEGAL_RELAY is on, a pii_redaction
policy runs over every string Relay is about to write (messages, prompts, tool arguments and results, tool
descriptions, error text), and LEGAL_RELAY_CONTENT=1 is the only way to record the prose:

- credentials (API keys, tokens, JWTs, cloud keys, secrets in a URL) are redacted in both modes;
- in strip mode, also: emails, card numbers, IP addresses, digit runs that could be a phone or national id, and then
  two rules that replace a string whole, whatever it says: any string with a character outside printable ASCII
  (a space, a tab, any Vietnamese or CJK letter: all prose), and any string of 49 characters or more.

What survives is a string of at most 48 printable ASCII characters that is none of the above: tool names, roles,
model names, tool-call ids, UUIDs, dates, token counts. Relay never sanitizes the names it is given (scope, tool and
subagent names, argument keys, exception types), and a short single word of ASCII is no pattern's business: a one-word
reply or a name without a space goes through. Teams add patterns for the id shapes of their own domain, to the lists
below, and a canary for each to tests/test_relay_policy.py.

The builtin phone detector is not used: it redacts every ISO date and a third of UUIDs. The patterns have no
lookaround, which Relay's regex engine refuses.
"""

from __future__ import annotations

import contextlib
import functools
import os
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

from legal_harness.flags import flag, warn_once

# --- flags: strict, so that a typo cannot silently record everything (legal_harness/flags.py) ---------------------------

def relay_enabled(env: Mapping[str, str] | None = None) -> bool:
    return flag("LEGAL_RELAY", env)


def content_enabled(env: Mapping[str, str] | None = None) -> bool:
    return flag("LEGAL_RELAY_CONTENT", env)


@dataclass(frozen=True)
class Settings:
    enabled: bool  # LEGAL_RELAY: record the run
    content: bool  # LEGAL_RELAY_CONTENT: record the prose too (credentials are still redacted)


def settings(env: Mapping[str, str] | None = None) -> Settings:
    """Both flags, and a warning (once) for the old LEGAL_RELAY_STRIP, which is no longer read."""
    env = os.environ if env is None else env
    if "LEGAL_RELAY_STRIP" in env:
        warn_once(
            "LEGAL_RELAY_STRIP",
            "LEGAL_RELAY_STRIP is no longer read: what Relay writes is stripped unless LEGAL_RELAY_CONTENT=1 asks "
            "for the content",
        )
    return Settings(enabled=relay_enabled(env), content=content_enabled(env))


# --- the policy --------------------------------------------------------------------------------------------------------

REDACTED = "[REDACTED]"

# Replaced whole. (?s) lets . match a newline.
PROSE = r"(?s)^.*[^\x21-\x7e].*$"  # a space, a control character, anything that is not printable ASCII
LONG = r"(?s)^.{49,}$"  # 49 characters or more: compact JSON, long tokens, URLs, base64

# Replaced where they match. Digit shapes that could be a phone or a national id: a run of nine or more digits, and
# the grouped forms. The groups are told apart from the segments of a UUID (four hex digits) by their lengths.
DIGITS = r"\b\d{9,}\b"
PHONE_COUNTRY = r"\+?\b\d{1,3}[.\-]\d{2,3}[.\-]\d{3}[.\-]\d{3,4}\b"  # +84-912-345-678
PHONE_GROUPED = r"\b\d{3,4}[.\-]\d{3}[.\-]\d{3,4}\b"  # 090-123-4567, 0912.345.678
PHONE_GROUPED_344 = r"\b0\d{2}[.\-]\d{4}[.\-]\d{4}\b"  # 090-1234-5678
LANDLINE_PARENS = r"\(0\d{2,3}\)[.\-/]?\d{3,4}[.\-/]?\d{3,4}\b"  # (024)3825-1234
LANDLINE = r"\b0\d{2,3}[.\-/]\d{3,4}[.\-/]\d{3,4}\b"  # 024-3825-1234

# The builtin ipv6 detector stops at the :: of "2001:db8::8a2e:370:7334" and leaves the host part, so this one runs first.
# A time of day (12:34:56) has neither eight groups nor a ::, so it is no address.
IPV6 = (
    r"\b(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}\b"
    r"|(?:[0-9A-Fa-f]{1,4}:){1,7}:(?:[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{1,4}){0,6})?"
    r"|::[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{1,4}){0,6}"
)

# Credentials, in either mode: the token shapes of the services a team is likely to use, and secrets in a URL.
TOKEN_SHAPES = (
    r"\b(?:nvapi-[A-Za-z0-9_\-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}"
    r"|xox[abprs]-[A-Za-z0-9\-]{10,}|glpat-[A-Za-z0-9_\-]{20,}|hf_[A-Za-z0-9]{30,})"
)
URL_QUERY_SECRET = r"(?i)[?&][a-z0-9_.\-]*(?:token|key|secret|sig|pass|auth)[a-z0-9_.\-]*=[^&\s]+"
URL_USERINFO = r"(?i)\b[a-z][a-z0-9+.\-]*://[^/\s:@]+:[^/\s@]+@"

# Relay's builtin detectors, by name. Both modes: structured secrets with a prefix or a fixed shape.
CREDENTIAL_DETECTORS = (
    "api_key",
    "bearer_token",
    "jwt",
    "aws_access_key_id",
    "gcp_api_key",
    "azure_storage_account_key",
)
CREDENTIAL_PATTERNS = (TOKEN_SHAPES, URL_QUERY_SECRET, URL_USERINFO)
# Strip mode only. aws_secret_access_key is any 40-character token, so it redacts a git sha-1 too.
STRIP_DETECTORS = ("email", "credit_card", "ip_address", "ipv6", "aws_secret_access_key")
STRIP_PATTERNS = (
    IPV6,
    DIGITS,
    PHONE_COUNTRY,
    PHONE_GROUPED,
    PHONE_GROUPED_344,
    LANDLINE_PARENS,
    LANDLINE,
    PROSE,
    LONG,
)
ALL_PATTERNS = (*CREDENTIAL_PATTERNS, *STRIP_PATTERNS)


def policy_profiles(*, content: bool) -> list[dict[str, Any]]:
    """The pii_redaction profiles in the order they run: credentials, then (in strip mode) the rest, whole-string last."""
    rules: list[tuple[str, str]] = [("detector", d) for d in CREDENTIAL_DETECTORS]
    rules += [("pattern", p) for p in CREDENTIAL_PATTERNS]
    if not content:
        rules += [("pattern", IPV6)]
        rules += [("detector", d) for d in STRIP_DETECTORS]
        rules += [("pattern", p) for p in STRIP_PATTERNS if p != IPV6]
    return [
        {"mode": "builtin", "priority": 10 + number, "builtin": {"action": "redact", kind: value}}
        for number, (kind, value) in enumerate(rules)
    ]


def relay_config(directory: Path | str, *, agent_name: str, model_name: str, content: bool = False) -> dict[str, Any]:
    """The plugins config: ATOF to <directory>/atof/events.jsonl, ATIF to <directory>/atif/trajectory-<session>.json,
    under the policy (strip by default; content=True keeps the prose and still redacts credentials)."""
    directory = Path(directory)
    try:
        version = metadata.version("legal-harness")
    except metadata.PackageNotFoundError:
        version = "0"
    observability = {
        "kind": "observability",
        "enabled": True,
        "config": {
            "version": 4,
            # Without this section Relay starts OTLP exporters by itself whenever OTEL_EXPORTER_OTLP_ENDPOINT (or a
            # signal's own endpoint variable) is set, and in content mode they post the transcript in clear text to
            # that collector. An explicit section with enabled: false is the opt-out.
            "opentelemetry": {"enabled": False},
            "atof": {
                "enabled": True,
                "sinks": [
                    {
                        "type": "file",
                        "output_directory": str(directory / "atof"),
                        "filename": "events.jsonl",
                        "mode": "overwrite",
                    }
                ],
            },
            "atif": {
                "enabled": True,
                "agent_name": agent_name,
                "agent_version": version,
                "model_name": model_name,
                "output_directory": str(directory / "atif"),
                "filename_template": "trajectory-{session_id}.json",
            },
        },
    }
    policy = {
        "kind": "pii_redaction",
        "enabled": True,
        "config": {"version": 1, "profiles": policy_profiles(content=content)},
    }
    # The policy first. Relay removes plugins in the reverse of the order it registered them, and one that cannot be
    # removed is kept: with the exporters first, a failure in the middle of a run would remove the policy before the
    # exporters and leave them publishing the rest of the run unredacted.
    return {
        "version": 1,
        "policy": {"unknown_component": "error", "unknown_field": "error", "unsupported_value": "error"},
        "components": [policy, observability],
    }


@functools.cache
def _handler_class() -> type:
    """Relay's Deep Agents callback handler, with a detach: after it, every callback is dropped. Built on first use,
    because importing Relay costs seconds (and the first model step imports langchain-anthropic besides)."""
    from nemo_relay.integrations.deepagents import NemoRelayDeepAgentsCallbackHandler as Base

    def guarded(method: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(method)
        def call(self: Any, *args: Any, **kwargs: Any) -> Any:
            return None if self.detached else method(self, *args, **kwargs)

        return call

    def detach(self: Any) -> None:
        self.detached = True

    members: dict[str, Any] = {"detached": False, "detach": detach}
    members.update({n: guarded(getattr(Base, n)) for n in dir(Base) if n.startswith("on_") and callable(getattr(Base, n))})
    return type("DetachableRelayHandler", (Base,), members)


def make_handler() -> Any:
    """A callback handler for one run: Relay's, which can be detached. Its class is built at run time from Relay's own, so
    it is typed as Any."""
    return _handler_class()()


@contextlib.asynccontextmanager
async def relay_session(config: dict[str, Any]) -> AsyncIterator[Any]:
    """Activate the plugins for one run and yield the callback handler to pass to it.

    The activation is never closed while the handler is attached: when the run has ended, however it ended, the handler
    is detached, so that nothing can emit into an activation that is closing, and the exporters are flushed before the
    activation closes."""
    import nemo_relay

    async with nemo_relay.plugin.activate(config):
        handler = make_handler()
        try:
            yield handler
        finally:
            handler.detach()
            await nemo_relay.subscribers.flush_async()
