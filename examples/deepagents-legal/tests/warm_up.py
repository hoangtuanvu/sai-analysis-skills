"""One scripted run with Relay on, to pay for the imports the first such run of a process makes."""

from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import harness_run as hr
from agent_folders import write_agent
from fakes import reply, scripted


def warm_up(folder: Path) -> None:
    """Run the harness once, as a trial does with LEGAL_RELAY=1, in `folder`. The environment is put back afterwards."""
    folder = Path(folder)
    with mock.patch.dict(
        os.environ,
        {"LEGAL_RELAY": "1", "SAI_ARTIFACTS_DIR": str(folder / "artifacts"), "XDG_CONFIG_HOME": str(folder / "xdg")},
    ):
        for name in [n for n in os.environ if n.startswith("OTEL_") or n == "LEGAL_RELAY_CONTENT"]:
            del os.environ[name]
        hr.run(write_agent(folder), scripted(reply("warm")))
