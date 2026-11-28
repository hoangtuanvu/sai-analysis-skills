"""`python -m legal_world [--corpus DIR]`: serve the world on stdio, as mcp.toml starts it."""

from __future__ import annotations

import argparse
import os

from legal_world.corpus import load_corpus
from legal_world.server import build_server

DEFAULT_CORPUS = "/opt/legal-world/corpus"  # where the task image keeps it


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="legal_world", description=__doc__)
    parser.add_argument("--corpus", help=f"the folder of acts (default: $LEGAL_WORLD_CORPUS, else {DEFAULT_CORPUS})")
    args = parser.parse_args(argv)
    # An MCP client starts the server with a bare environment, so the default has to be the image's own path.
    folder = args.corpus or os.environ.get("LEGAL_WORLD_CORPUS") or DEFAULT_CORPUS
    build_server(load_corpus(folder)).run(transport="stdio")


if __name__ == "__main__":
    main()
