"""`compass-input --check`: a bundle read by NeMo Compass's own loaders, and held to its manifest.

Compass is not an engine dependency, and the engine never imports it: the check installs what Compass needs into a
throwaway environment and runs the validator (`compass_validate.py`, a file shipped beside this one) there,

    uv venv --python 3.12 <scratch>/venv
    uv pip install --require-hashes --no-deps --no-build -r compass_requirements.txt
    <scratch>/venv/bin/python -I -P compass_validate.py <scratch>/compass.yaml        (from the bundle's folder)

from the bundle's folder (Compass's paths resolve from the working directory). The validator reads the config and loads
the traces with the CLI's own functions, calls no model and sends nothing. It prints one report line, which `compare` holds
to the manifest:

- an error where Compass reads a different number of conversations, records or observations than the manifest says, drops
  conversations (max_traces too small), can't read the bundle at all, or is not the version the bundle targets;
- a warning where traces merge into one conversation because they share a sessionId (across files too), where Compass
  notes losses, or where an observation's parent is not in the export.

What it is held to, because it runs code over a customer's masked traces (the security review of the first version):

- The packages are the lock's (compass_requirements.txt: exact versions, every file's sha256, universal). They go in with
  `uv pip install --require-hashes`, which refuses a package whose hash is not pinned: `uv run --with-requirements` was
  measured not to check one, and a lock that is not enforced is only a list. `--no-deps` and `--no-build` mean nothing is
  resolved or built on the way. Remake the lock when COMPASS_VERSION changes (the command is at its top).
- The child's environment is an allowlist (PATH, HOME, LANG, LC_*, TMPDIR, UV_*, XDG_*, SSL_CERT_*, REQUESTS_CA_BUNDLE and
  *_PROXY, and three settings that keep Compass's imports from fetching or writing), so a LANGFUSE_*, AWS_* or GITHUB_TOKEN
  of the caller's is never in it. stdin is /dev/null, uv runs in the scratch folder (a uv.toml in the bundle is not read, and
  `--no-config` says so), the validator runs as `python -I -P` (no file of the bundle's folder can shadow an import), and
  each step has a timeout that ends its whole process group.
- The folder's compass.yaml is never run. The config is made again from the manifest (compass_input.config_text), written
  to the scratch folder, and the folder's own file is read only to compare: it may differ in `model` and `api_base` (the two
  lines the user is told to set) and in nothing else, or the check is refused (exit 2, naming the keys that differ, never a
  value): a foreign file could name another Langfuse server, or a code_base that Compass reads unmasked.

Where there is no uv, or no network (to fetch the packages once; uv caches them), the check is "unavailable": the message
says so, and the command exits 2. Where the first try fails for want of the network it is tried once more with `--offline`,
which fetches nothing, so that a machine that lost its network but kept uv's cache still gets its check. A package whose hash
is not the lock's is also unavailable, with uv's words and no second try. A validator that ran and died without a report
is "crashed": a fault of the check, said so, apart from the network."""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml

from .compass_input import COMPASS_VERSION, CONFIG, MANIFEST, SCHEMA, config_text, session_warnings
from .flags import plural
from .review import ReviewError

SENTINEL = "COMPASS-INPUT-REPORT"
COMPASS_REQUIREMENT = f"nemo-compass[langfuse]=={COMPASS_VERSION}"
LOCK = Path(__file__).with_name("compass_requirements.txt")
PYTHON = "3.12"                                  # Compass 0.2.2 needs Python 3.12 to 3.14
TIMEOUT = 900                                    # per step: the first run downloads Compass and its dependencies
MAX_CONFIG = 65_536                              # bytes: the config this engine writes is about 3 000
FREE_KEYS = ("model", "api_base")                # the two lines the user is told to replace
ENV_NAMES = frozenset({"PATH", "HOME", "LANG", "TMPDIR", "REQUESTS_CA_BUNDLE"})
ENV_PREFIXES = ("LC_", "UV_", "XDG_", "SSL_CERT_")
ENV_SUFFIXES = ("_PROXY", "_proxy")
FORCED = {"LITELLM_LOCAL_MODEL_COST_MAP": "True", "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
NEEDS = ("--check needs uv and the network: it installs the hash-pinned packages that nemo-compass==" + COMPASS_VERSION
         + " needs (compass_requirements.txt) into an isolated environment once (uv caches them, and a try with `--offline` "
           "uses that cache where the network is down)")

Status = Literal["ok", "invalid", "unavailable", "crashed"]


@dataclass
class CheckResult:
    """status: "ok" (Compass read the bundle as the manifest says), "invalid" (it didn't: `errors` say how), "unavailable"
    (the check could not run: `message` says why) or "crashed" (the validator ran and died with no report: `message` has
    its last words). `warnings` hold what is worth knowing either way."""
    status: Status
    report: dict | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    message: str = ""


def load_manifest(folder: Path) -> dict:
    """The manifest of the bundle in `folder`: a ReviewError says what is wrong where it isn't one."""
    path = folder / MANIFEST
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ReviewError(f"{folder} has no {MANIFEST}: it isn't a compass-input bundle (make one with `sai-trace "
                          "compass-input <trace files> --out <folder>`)") from None
    except (OSError, ValueError) as exc:
        raise ReviewError(f"{path} can't be read: {exc}") from None
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise ReviewError(f"{path} is not a compass-input bundle's manifest (its schema isn't {SCHEMA})")
    return manifest


def compare(manifest: dict, report: dict) -> tuple[list[str], list[str]]:
    """(errors, warnings): what Compass's reading of the bundle says against what the manifest says of it."""
    if "error" in report:
        return [f"Compass can't read the bundle: {report['error']}"], []
    errors: list[str] = []
    warnings: list[str] = []
    want = manifest.get("compass_version")
    if report.get("compass") != want:
        errors.append(f"Compass {report.get('compass')} read the bundle, and the manifest targets Compass {want}")
    if report.get("records") != manifest.get("traces"):
        errors.append(f"Compass reads {report.get('records')} records, and the manifest lists {manifest.get('traces')} "
                      "traces")
    if report.get("conversations") != manifest.get("conversations"):
        errors.append(f"Compass reads {report.get('conversations')} conversations from the bundle, and the manifest says "
                      f"{manifest.get('conversations')}")
    if report.get("observations") != manifest.get("observations"):
        errors.append(f"Compass reads {report.get('observations')} observations, and the manifest lists "
                      f"{manifest.get('observations')}")
    if report.get("truncated"):
        errors.append("Compass drops the oldest conversations (max_traces in compass.yaml is below the number of "
                      "conversations): raise it")
    warnings.extend(session_warnings(manifest))
    losses = report.get("losses") or {}
    if losses:
        listed = ", ".join(f"{code} ×{n}" for code, n in sorted(losses.items()))
        warnings.append(f"Compass notes {sum(losses.values())} losses reading the bundle: {listed}")
    if report.get("unresolved_parents"):
        warnings.append(f"{plural(report['unresolved_parents'], 'observation')} name a parent that isn't in the export: "
                        "Compass reads each as a root")
    return errors, warnings


# ---- the config: made again, never trusted -----------------------------------------------------------------------------

def expected_config(manifest: dict) -> str:
    """The compass.yaml this bundle's manifest describes, as the build wrote it."""
    conversations, engine, options = manifest.get("conversations"), manifest.get("engine"), manifest.get("options")
    ethos = options.get("ethos") if isinstance(options, dict) else None
    if (not isinstance(conversations, int) or isinstance(conversations, bool) or conversations < 1
            or not isinstance(engine, str) or not isinstance(ethos, bool)):
        raise ReviewError(f"the {MANIFEST} can't describe a {CONFIG} (it is made from its conversations, engine and "
                          "options.ethos): make the bundle again")
    return config_text(conversations, engine, ethos)


def _differing(got: dict, want: dict, prefix: str = "") -> list[str]:
    """The dotted names of the settings in which two configs differ, `model` and `api_base` (a string, or absent) aside."""
    names: list[str] = []
    for key in sorted(set(got) | set(want), key=str):
        name = f"{prefix}{key}"
        if not prefix and key in FREE_KEYS:
            if key in got and not isinstance(got[key], str):
                names.append(name)
        elif key not in got or key not in want:
            names.append(name)
        elif isinstance(got[key], dict) and isinstance(want[key], dict):
            names.extend(_differing(got[key], want[key], name + "."))
        elif got[key] != want[key]:
            names.append(name)
    return names


def check_config(folder: Path, expected: str) -> None:
    """Refuses (ReviewError) a folder whose compass.yaml is not the one the manifest describes, but for `model` and
    `api_base`. The message names settings, never values."""
    path = folder / CONFIG
    try:
        size = path.stat().st_size
        if size > MAX_CONFIG:
            raise ReviewError(f"{path} is {size} bytes, and a {CONFIG} this engine writes is a few thousand: it is not "
                              "the one that came with the bundle, so nothing was run")
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ReviewError(f"{folder} has no {CONFIG}: it isn't a whole compass-input bundle") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise ReviewError(f"{path} can't be read: {exc}") from None
    try:
        got = yaml.safe_load(text)
    except yaml.YAMLError:
        raise ReviewError(f"{path} is not readable YAML, so it is not the {CONFIG} that came with the bundle: nothing "
                          "was run") from None
    if not isinstance(got, dict):
        raise ReviewError(f"{path} is not a Compass config (a mapping of settings), so it is not the one that came with "
                          "the bundle: nothing was run")
    differing = _differing(got, yaml.safe_load(expected))
    if not differing:
        return
    shown = [name if len(name) <= 40 and name.replace(".", "").replace("_", "").isalnum() else "<other>"
             for name in differing[:8]]
    unmasked = (" `code_base` makes Compass read a folder's files unmasked and may send parts of them to the model."
                if any(name.split(".")[0] == "code_base" for name in differing) else "")
    raise ReviewError(f"{path} differs from the {CONFIG} this bundle's {MANIFEST} describes ("
                      + ", ".join(f"`{name}`" for name in shown) + (", …" if len(differing) > 8 else "")
                      + f"; only `model` and `api_base` may be set by hand): --check can't vouch for a config it did not "
                        f"make, so nothing was run. Make the bundle again, or put the file back.{unmasked}")


# ---- running things ----------------------------------------------------------------------------------------------------

def _environment() -> dict[str, str]:
    """The caller's environment cut to an allowlist: what uv and Python need to run and to reach the network, and nothing
    else (no key, no endpoint, no token, no PYTHONPATH), with the settings that keep Compass's imports from fetching."""
    env = {name: value for name, value in os.environ.items()
           if name in ENV_NAMES or name.startswith(ENV_PREFIXES) or name.endswith(ENV_SUFFIXES)}
    env.update(FORCED)
    return env


def _tail(text: str) -> str:
    return "\n".join(line.strip() for line in text.strip().splitlines()[-4:] if line.strip())[:600]


def _kill(process: subprocess.Popen) -> None:
    """The process and everything it started (it is the leader of a group of its own)."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        process.kill()


def _spawn(command: list[str], cwd: Path, timeout: int) -> tuple[subprocess.CompletedProcess | None, str]:
    """(the finished process, ""), or (None, why it could not run): it did not start, or it ran out of time and its whole
    group was ended. stdin is /dev/null and the environment the allowlist. Nothing is raised for a try that failed."""
    try:
        process = subprocess.Popen(command, cwd=cwd, env=_environment(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True, errors="replace", start_new_session=True)
    except OSError as exc:
        return None, f"{Path(command[0]).name} could not be run ({exc.strerror or exc})"
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill(process)
        process.communicate()
        return None, f"timed out after {timeout} s"
    except BaseException:
        _kill(process)
        raise
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr), ""


def _unavailable(message: str, detail: str = "") -> CheckResult:
    tail = _tail(detail)
    return CheckResult("unavailable", message=message + (f"\n{tail}" if tail else ""))


def read_report(stdout: str) -> dict | None:
    """The validator's report: the last line that starts with the sentinel (Compass and uv may write to stdout too)."""
    for line in reversed(stdout.splitlines()):
        if line.startswith(SENTINEL + " "):
            try:
                report = json.loads(line[len(SENTINEL) + 1:])
            except ValueError:
                return None
            return report if isinstance(report, dict) else None
    return None


def _install(uv: str, scratch: Path, timeout: int) -> tuple[Path | None, CheckResult | None]:
    """The throwaway environment with the locked packages in it: (its python, None), or (None, why not)."""
    venv = scratch / "venv"
    made, why = _spawn([uv, "venv", "--no-config", "--no-project", "--python", PYTHON, str(venv)], scratch, timeout)
    if made is None:
        return None, _unavailable(f"Compass's loaders could not be set up: {why}. {NEEDS}.")
    if made.returncode != 0:
        return None, _unavailable(f"uv could not make an environment for Compass's loaders (exit {made.returncode}). "
                                  f"{NEEDS}.", made.stderr or made.stdout)
    python = venv / "bin" / "python"
    install = [uv, "pip", "install", "--no-config", "--python", str(python), "--require-hashes", "--no-deps", "--no-build",
               "-r", str(LOCK)]
    done, why = _spawn(install, scratch, timeout)
    if done is not None and done.returncode != 0 and "hash mismatch" not in (done.stderr + done.stdout).lower():
        offline, _ = _spawn([*install[:3], "--offline", *install[3:]], scratch, timeout)     # the cache may do
        if offline is not None and offline.returncode == 0:
            return python, None
    if done is None:
        return None, _unavailable(f"Compass's loaders could not be installed: {why}. {NEEDS}.")
    if done.returncode == 0:
        return python, None
    detail = done.stderr or done.stdout
    if "hash mismatch" in detail.lower():
        return None, _unavailable("uv refused a package whose hash is not the one pinned in compass_requirements.txt: the "
                                  "index, a mirror or the lock is not what this engine was released with, and nothing "
                                  "was run.", detail)
    return None, _unavailable(f"Compass's loaders could not be installed here (uv exited {done.returncode}). {NEEDS}.",
                              detail)


def check_bundle(folder: str | os.PathLike, *, uv: str | None = None, timeout: int = TIMEOUT) -> CheckResult:
    """The bundle in `folder` read by Compass's own loaders in an isolated environment, and compared with its manifest."""
    folder = Path(os.path.abspath(folder))
    manifest = load_manifest(folder)
    expected = expected_config(manifest)
    check_config(folder, expected)
    uv = uv or shutil.which("uv")
    if uv is None:
        return _unavailable("uv isn't installed here: --check runs Compass's loaders in an isolated environment "
                            f"(`uv venv --python {PYTHON}`, then the packages of compass_requirements.txt), which needs uv "
                            "and the network. Install uv, or check the bundle on a machine that has both.")
    if not LOCK.is_file():
        raise ReviewError(f"{LOCK.name} is missing from the engine ({LOCK}): --check installs only what that lock pins")
    with tempfile.TemporaryDirectory(prefix="sai-compass-check-") as made:
        scratch = Path(made)
        python, failed = _install(uv, scratch, timeout)
        if python is None:
            return failed or _unavailable(NEEDS)
        config = scratch / CONFIG
        config.write_text(expected, encoding="utf-8")
        validator = Path(__file__).with_name("compass_validate.py")
        done, why = _spawn([str(python), "-I", "-P", str(validator), str(config)], folder, timeout)
        if done is None:
            return _unavailable(f"Compass's loaders did not finish: {why}. {NEEDS}.")
        report = read_report(done.stdout)
        if report is None:
            return CheckResult("crashed", message=(
                f"Compass's validator crashed (exit {done.returncode}) before it reported on the bundle. That is a fault "
                "of the check, not a finding about the bundle: report it.\n" + _tail(done.stderr or done.stdout)).rstrip())
    errors, warnings = compare(manifest, report)
    return CheckResult("invalid" if errors else "ok", report, errors, warnings)
