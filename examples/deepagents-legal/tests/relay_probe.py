"""The harness's Relay plugin config applied to strings by the real engine, not by a copy of its regexes.

Each string is the payload of a mark event: Relay sanitizes it as it does a tool argument or a message, and the ATOF
file shows what was left. One activation serves any number of strings.
"""

from __future__ import annotations

import asyncio
import functools
import json
import tempfile
from pathlib import Path

import nemo_relay

import id_samples
from legal_harness.relay import relay_config

# The detector the policy does not use, and why the README can say so with a number.
BUILTIN_PHONE = [{"mode": "builtin", "priority": 10, "builtin": {"action": "redact", "detector": "phone"}}]


def through_relay(
    samples: list[str], *, content: bool = False, profiles: list[dict] | None = None, directory: Path | None = None
) -> list[str]:
    """What each sample becomes once Relay has sanitized it under the harness's policy (strip, or content), or under
    `profiles` in its place."""
    out = directory or Path(tempfile.mkdtemp(prefix="relay-probe-"))
    config = relay_config(out, agent_name="probe", model_name="probe-model", content=content)
    if profiles is not None:
        next(c for c in config["components"] if c["kind"] == "pii_redaction")["config"]["profiles"] = profiles

    async def emit() -> None:
        async with nemo_relay.plugin.activate(config):
            for number, sample in enumerate(samples):
                nemo_relay.scope.event(f"sample-{number}", data={"v": sample})
            await nemo_relay.subscribers.flush_async()

    asyncio.run(emit())
    seen: dict[str, str] = {}
    for line in (out / "atof" / "events.jsonl").read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if str(event.get("name", "")).startswith("sample-") and event.get("data"):
            seen[event["name"]] = event["data"]["v"]
    return [seen[f"sample-{number}"] for number in range(len(samples))]


@functools.cache
def survival_table(policy: str = "strip") -> dict[str, float]:
    """Percent of each id family (tests/id_samples.py) left exactly as it was, by the harness's strip policy or by the
    builtin phone detector alone."""
    families = id_samples.families()
    flat = [sample for samples in families.values() for sample in samples]
    out = through_relay(flat, profiles=BUILTIN_PHONE if policy == "builtin-phone" else None)
    table, start = {}, 0
    for name, samples in families.items():
        after = out[start : start + len(samples)]
        table[name] = 100.0 * sum(1 for a, b in zip(samples, after, strict=True) if a == b) / len(samples)
        start += len(samples)
    return table
