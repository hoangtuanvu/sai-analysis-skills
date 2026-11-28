"""Harbor's langgraph agent loads this file (langgraph.json names it) and calls make_graph(config) once per trial.

Plumbing, not a lever: the agent is the files beside this one, and legal_harness (baked into the task image, from
environment/harness) builds it from them.
"""

from pathlib import Path

from legal_harness import make_graph as build


def make_graph(config):
    return build(config, Path(__file__).resolve().parent)
