"""The first run of a process that has Relay on imports Relay's integration, langchain-anthropic, openai and tiktoken:
about 8 s warm and over 20 s on a cold disk. Python shares an import inside one process, so it is paid once, but by
whichever test comes first, inside that test's own timeout. A session fixture pays it before any of them, once."""

from __future__ import annotations

import subprocess
import sys

import legal_agent_data as data

HEAVY = ("nemo_relay.integrations.deepagents", "langchain_anthropic", "openai", "tiktoken")

PROBE = """
import json, os, sys, tempfile
from pathlib import Path

sys.dont_write_bytecode = True
work = Path(tempfile.mkdtemp())
os.environ["XDG_CONFIG_HOME"] = str(work / "xdg")
os.environ["SAI_ARTIFACTS_DIR"] = str(work / "artifacts")
for name in [n for n in os.environ if n.startswith("OTEL_")]:
    del os.environ[name]
import warm_up

HEAVY = {heavy!r}
before_the_warm_up = [m for m in HEAVY if m in sys.modules]
warm_up.warm_up(work / "warm")
after_the_warm_up = set(sys.modules)
os.environ["LEGAL_RELAY"] = "1"
import harness_run as hr
from agent_folders import write_agent
from fakes import reply, scripted
hr.run(write_agent(work / "real"), scripted(reply("an answer")))
print(json.dumps({{
    "loaded_before": before_the_warm_up,
    "loaded_by_the_warm_up": [m for m in HEAVY if m in after_the_warm_up],
    "imported_by_the_real_run": sorted(m for m in set(sys.modules) - after_the_warm_up if m.split(".")[0] in {{"nemo_relay", "langchain_anthropic", "anthropic", "openai", "tiktoken"}}),
}}))
"""


def test_after_the_warm_up_a_relay_run_imports_none_of_the_heavy_modules():
    done = subprocess.run(
        [sys.executable, "-c", PROBE.format(heavy=HEAVY)],
        capture_output=True, text=True, cwd=data.EXAMPLE / "tests", timeout=300,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-3000:]
    report = __import__("json").loads(done.stdout.strip().splitlines()[-1])
    assert report["loaded_before"] == [], "a fresh process has imported none of them: the probe is not vacuous"
    assert report["loaded_by_the_warm_up"] == list(HEAVY)
    assert report["imported_by_the_real_run"] == []
