from __future__ import annotations

import os
import sys

# environment/ is the build context that `sai-evalset export` copies into every task: keep bytecode out of it, in
# this process and in the world servers the tests start.
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import pytest  # noqa: E402

import legal_agent_data as data  # noqa: E402


@pytest.fixture(scope="session")
def corpus_dir():
    return data.CORPUS_DIR


@pytest.fixture(scope="session")
def corpus():
    from legal_world.corpus import load_corpus

    return load_corpus(data.CORPUS_DIR)


@pytest.fixture(scope="session")
def cases() -> list[dict]:
    return data.load_cases()


@pytest.fixture(scope="session")
def cases_by_id(cases) -> dict[str, dict]:
    return {case["case_id"]: case for case in cases}


@pytest.fixture(scope="session")
def warm_imports(tmp_path_factory):
    """Pay, once and before the tests that use it, for what the first Relay run of the process imports (warm_up.py)."""
    from warm_up import warm_up

    warm_up(tmp_path_factory.mktemp("warm-up"))


@pytest.fixture(autouse=True)
def no_inherited_relay_config(tmp_path, monkeypatch):
    """Relay discovers $XDG_CONFIG_HOME/nemo-relay/plugins.toml, and OTLP endpoints from the OTEL_* variables: none."""
    empty = tmp_path / "xdg"
    empty.mkdir()
    monkeypatch.setenv("XDG_CONFIG_HOME", str(empty))
    for name in list(os.environ):
        if name.startswith("OTEL_"):
            monkeypatch.delenv(name)


@pytest.fixture(autouse=True)
def never_the_real_env_file(tmp_path, monkeypatch):
    """The live runner reads examples/deepagents-legal/.env, which a developer may have filled with a real key: no test reads it.

    LIVE_ENV_FILE names the file the runner reads (live.settings.default_env_file); here it names a file that is not there,
    so a test that forgets to give its own gets "no settings file", never someone's key.
    """
    monkeypatch.setenv("LIVE_ENV_FILE", str(tmp_path / "no-such-settings-file.env"))


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    """Where a run writes final-answer.txt and tool-calls.jsonl: a temp dir, through $SAI_ARTIFACTS_DIR."""
    folder = tmp_path / "artifacts"
    monkeypatch.setenv("SAI_ARTIFACTS_DIR", str(folder))
    for name in ("LEGAL_RELAY", "LEGAL_RELAY_CONTENT", "LEGAL_RELAY_STRIP"):
        monkeypatch.delenv(name, raising=False)
    return folder
