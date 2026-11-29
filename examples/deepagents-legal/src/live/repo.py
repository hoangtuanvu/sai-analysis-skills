"""Where the repository's parts are, found from this file: the two engines, the legal-agent example and this example's own."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .errors import Refusal

EXAMPLE = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Repo:
    root: Path
    example: Path

    @property
    def evalset_engine(self) -> Path:
        return self.root / "skills" / "sai-eval-set" / "engine"

    @property
    def loop_engine(self) -> Path:
        return self.root / "skills" / "sai-harness-loop" / "engine"

    @property
    def legal_agent(self) -> Path:
        return self.root / "examples" / "legal-agent"

    @property
    def agent(self) -> Path:
        return self.example / "agent"

    @property
    def ethos(self) -> Path:
        return self.example / "ETHOS.md"

    @property
    def mcp(self) -> Path:
        return self.example / "mcp.toml"

    @property
    def environment(self) -> Path:
        return self.example / "environment"

    @classmethod
    def find(cls) -> Repo:
        """The checkout this runner is in. Refusal where it is not in one (an installed copy has no skills/ beside it)."""
        found = cls(root=EXAMPLE.parents[1], example=EXAMPLE)
        needed = (found.evalset_engine / "pyproject.toml", found.loop_engine / "pyproject.toml", found.legal_agent / "walkthrough.md",
                  found.agent / "langgraph.json", found.ethos, found.mcp, found.environment / "Dockerfile")
        missing = [str(path.relative_to(found.root)) for path in needed if not path.exists()]
        if missing:
            raise Refusal(f"this is not a checkout of the repository (not found: {', '.join(missing)}): run the live runner from "
                          "the examples/deepagents-legal folder of a clone")
        return found
