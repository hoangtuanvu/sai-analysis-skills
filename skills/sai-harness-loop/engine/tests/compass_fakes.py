"""A stub `uv` and a fake trace_ingest, so `sai-loop traces` runs its whole subprocess path without the network.

The stub is a script first on PATH. It answers the two calls the engine makes of uv (`uv venv` and `uv pip install`), records each
(its arguments, its environment, its working folder, whether stdin is a terminal) in calls.jsonl, and does what the MODE file
says: "ok", "uv-fails" (every call fails as uv does without a network), "pip-fails" (the venv is made, the install fails),
"hash-mismatch" (the install fails as uv does where a package is not the pinned one), or "hang". `uv venv` makes a venv whose
python is a shim: it records its own call (helper.json) and runs the conversion helper with the fake trace_ingest on its path.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

FAKES = Path(__file__).parent / "fakes"


def install_stub_uv(tmp_path: Path, monkeypatch, mode: str = "ok") -> dict[str, Path]:
    folder = tmp_path / "stub-uv"
    folder.mkdir(exist_ok=True)
    log, mode_file, helper = folder / "calls.jsonl", folder / "mode", folder / "helper.json"
    extra = folder / "extra-env.json"
    mode_file.write_text(mode, encoding="utf-8")
    shim = f"""#!{sys.executable}
import json, os, subprocess, sys
json.dump({{"argv": sys.argv[1:], "env": dict(os.environ), "cwd": os.getcwd(), "stdin_tty": sys.stdin.isatty()}}, open({str(helper)!r}, "w"))
env = dict(os.environ, PYTHONPATH={str(FAKES)!r})
if os.path.exists({str(extra)!r}):
    env.update(json.loads(open({str(extra)!r}).read()))
args = [a for a in sys.argv[1:] if a != "-I"]               # -I would ignore the PYTHONPATH that holds the fake trace_ingest
sys.exit(subprocess.call([{sys.executable!r}, *args], env=env))
"""
    script = folder / "uv"
    script.write_text(f"""#!{sys.executable}
import json, os, sys, time
mode = open({str(mode_file)!r}).read().strip()
args = sys.argv[1:]
with open({str(log)!r}, "a") as handle:
    handle.write(json.dumps({{"argv": args, "env": dict(os.environ), "cwd": os.getcwd(), "stdin_tty": sys.stdin.isatty()}}) + "\\n")
if mode == "uv-fails":
    print("error: failed to fetch nemo-compass==0.2.2: network is unreachable", file=sys.stderr)
    sys.exit(2)
if mode == "hang":
    time.sleep(30)
words = [a for a in args if not a.startswith("--")]
if words[0] == "venv":
    target = args[-1]
    os.makedirs(os.path.join(target, "bin"), exist_ok=True)
    python = os.path.join(target, "bin", "python")
    with open(python, "w") as handle:
        handle.write({shim!r})
    os.chmod(python, 0o755)
elif words[0] == "pip":
    if mode == "pip-fails":
        print("error: failed to download nemo-compass==0.2.2: network is unreachable", file=sys.stderr)
        sys.exit(2)
    if mode == "hash-mismatch":
        print("error: In --require-hashes mode, the hash of aiohttp==3.14.5 does not match any of the expected hashes", file=sys.stderr)
        sys.exit(1)
else:
    print("error: the stub knows `uv venv` and `uv pip install` only", file=sys.stderr)
    sys.exit(2)
""", encoding="utf-8")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    return {"log": log, "mode": mode_file, "extra_env": extra, "helper": helper}


def set_mode(stub: dict[str, Path], mode: str) -> None:
    stub["mode"].write_text(mode, encoding="utf-8")


def set_helper_env(stub: dict[str, Path], **env: str) -> None:
    """Environment the stub adds for the helper's process only (FAKE_CRASH, …): not something the engine passes."""
    stub["extra_env"].write_text(json.dumps(env), encoding="utf-8")


def stub_calls(stub: dict[str, Path]) -> list[dict]:
    """What uv was asked, in order: `venv`, then `pip install`."""
    return [json.loads(line) for line in stub["log"].read_text(encoding="utf-8").splitlines()]


def stub_call(stub: dict[str, Path]) -> dict:
    """The call of the helper's Python, the process that holds the trajectories."""
    return json.loads(stub["helper"].read_text(encoding="utf-8"))
