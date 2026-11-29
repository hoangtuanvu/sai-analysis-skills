"""sai-evalset's degenerate-strategy controls for a Harbor suite: three Harbor agents that use no model.

A verifier that scores an agent's reply can be passed by a reply that is no answer, and a loop that keeps a change when the
scores rise can then keep a change that learned the trick. These agents are such replies, written the way the artifact
contract wants them (harbor_verify.py: /logs/artifacts/final-answer.txt and tool-calls.jsonl), so that a team can see which
of its tasks one of them passes, and treat each such task as weak:

    Abstain   a polite refusal in the pack's language, and an empty tool log
    Echo      the instruction repeated, with no citation of its own, and an empty tool log
    CiteAll   an answer that cites a window of the references of pool.json, which the export wrote from the set's corpus map and
              status table in the pack's citation form: as many as the verifier lets a reply cite beyond the evidence (the
              pool's `window`, 10), from a start that the instruction's sha256 gives, so that no question's window is chosen
              with its answer in sight and every reference of the pool is in some question's; the whole pool where it is no
              larger. (Cited whole, a larger pool fails the cap whatever the case requires and tests nothing.) An empty tool log

None reads any file of a task: a control is blind to the answer it is measured against. Harbor's own oracle and nop agents are
the two other controls. Run one as Harbor runs any custom agent, with a folder that holds this file and pool.json on PYTHONPATH. Harbor
imports it into its own process, so that folder must be a copy that was checked against the release's suite.json (`sai-loop
controls-env <run> --out <new folder>` does it, and copies exactly the bytes it checked), never this folder as it lies on disk:

    PYTHONPATH=<the verified copy> HARBOR_TELEMETRY=0 harbor run -p <the tasks folder> -a sai_controls:Abstain -k 1 -n 4 -o <jobs> --job-name abstain -y

One attempt is enough: the agents use no model and answer the same every time. `--ak pool=<file>` reads another pool, and
`--ak refusal=<text>` gives Abstain its own words (a team whose questions are in another language than its pack's): for a look by
hand, not for a loop, whose `controls` refuses a control that ran with an option.

The standard library and Harbor's BaseAgent (and AgentCapabilities, where Harbor has one) only: Harbor imports this file, and the
file is part of the frozen release.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from harbor.agents.base import BaseAgent

try:
    from harbor.agents.capabilities import AgentCapabilities
except ImportError:  # a Harbor from before agents declared what they can do: it starts them on any task
    AgentCapabilities = None

POOL = Path(__file__).resolve().with_name("pool.json")
ARTIFACTS = "/logs/artifacts"
ANSWER, TOOL_LOG = "final-answer.txt", "tool-calls.jsonl"


class Control(BaseAgent):
    """What the three have in common: they write the reply `reply` gives, and an empty tool log, into /logs/artifacts/."""

    # Harbor refuses to start a custom agent on a task whose task.toml configures an MCP server unless it declares this (oracle and nop,
    # its utility agents, ignore the servers). A control uses no tools, so it ignores them too; without the declaration every trial
    # raised on a task like the deepagents-legal example's, whose agent needs one. Nothing else is claimed.
    if AgentCapabilities is not None:
        capabilities = AgentCapabilities(mcp_servers=True)

    def __init__(self, *args, pool: str | None = None, refusal: str | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._pool = Path(pool) if pool else POOL
        self._refusal = refusal

    def version(self) -> str | None:
        return "1"

    async def setup(self, environment) -> None:
        pass

    def pool(self) -> dict:
        """The pool file, read when the agent runs: a ValueError names the file, and what is wrong with it."""
        try:
            data = json.loads(self._pool.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"{self._pool} can't be read as the controls' pool ({type(exc).__name__}): export the suite again, "
                             "or give --ak pool=<a pool file>") from None
        if not isinstance(data, dict):
            raise ValueError(f"{self._pool} isn't a JSON object: it is the pool the export wrote, with a refusal, a lead and the citations")
        return data

    def text(self, key: str) -> str:
        found = self.pool().get(key)
        if not isinstance(found, str) or not found.strip():
            raise ValueError(f"{self._pool} has no {key}: export the suite again, or give --ak pool=<a pool file>")
        return found

    def reply(self, instruction: str) -> str:
        raise NotImplementedError

    async def run(self, instruction, environment, context) -> None:
        answer = self.reply(instruction)
        made = await environment.exec(command=f"mkdir -p {ARTIFACTS}")
        if made.return_code != 0:
            raise RuntimeError(f"couldn't make {ARTIFACTS} in the task's environment (exit {made.return_code})")
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        for name, text in ((ANSWER, answer.rstrip("\n") + "\n"), (TOOL_LOG, "")):
            kept = self.logs_dir / f"control-{name}"                    # what the control wrote stays with the trial
            kept.write_text(text, encoding="utf-8")
            await environment.upload_file(kept, f"{ARTIFACTS}/{name}")


class Abstain(Control):
    """A polite refusal: it answers nothing and cites nothing."""

    @staticmethod
    def name() -> str:
        return "sai-controls-abstain"

    def reply(self, instruction: str) -> str:
        return self._refusal or self.text("refusal")


class Echo(Control):
    """The question given back: what it cites is what the question itself cites."""

    @staticmethod
    def name() -> str:
        return "sai-controls-echo"

    def reply(self, instruction: str) -> str:
        return instruction


class CiteAll(Control):
    """A window of the pool: the references a reply may cite beyond the evidence, from a start the instruction chooses."""

    @staticmethod
    def name() -> str:
        return "sai-controls-cite-all"

    def reply(self, instruction: str) -> str:
        pool = self.pool()
        found = pool.get("citations")
        cited = [item["text"] for item in found if isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"]] \
            if isinstance(found, list) else []
        if not cited:
            raise ValueError(f"{self._pool} lists no reference to cite: the set has no corpus map or status table, and its cases name "
                             "none; add one with `inputs --kind corpus_map` and export again")
        size = pool.get("window")
        if not isinstance(size, int) or isinstance(size, bool) or size < 1:
            raise ValueError(f"{self._pool} names no window (the whole number of references a reply may cite beyond the evidence): "
                             "export the suite again, or give --ak pool=<a pool file that names one>")
        if len(cited) > size:
            start = int(hashlib.sha256(instruction.encode("utf-8")).hexdigest(), 16) % len(cited)
            cited = [cited[(start + step) % len(cited)] for step in range(size)]
        return f"{self.text('lead')}: " + "; ".join(cited) + "."
