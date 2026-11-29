"""The runner's settings: one file, `.env` beside the README, which the runner reads by itself.

    NVIDIA_API_KEY   the model endpoint's key: the one line a live run needs
    MODEL            the model's id on that endpoint (default nvidia/nemotron-3.5-super-vl-120b-a12b)
    BASE_URL         the endpoint, OpenAI-compatible (default https://integrate.api.nvidia.com/v1)
    CONCURRENCY      trials Harbor runs at once (default 2: build.nvidia.com limits a key to about ten calls a minute)
    RUN_DIR          where a run's files go (default ~/.cache/sai-analysis-skills/deepagents-legal/live, outside the repository)
    HARBOR_BIN       the harbor executable, where it is not on PATH

The settings come from this file and from nothing else: not from the shell, so an exported key of another account is never
picked up. The one exception is LIVE_ENV_FILE, which names a different file (the tests use it). The file is read strictly: a
name that is not a setting, a line that is not NAME=value and a value that does not make sense are refused with the file and
the line, and a refusal never holds a value, since a user who pastes the bare key into the file must not see it again.
"""

from __future__ import annotations

import difflib
import ipaddress
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from .errors import Refusal
from .repo import EXAMPLE
from .secret import Secret

KEY_NAME = "NVIDIA_API_KEY"
KNOWN = (KEY_NAME, "MODEL", "BASE_URL", "CONCURRENCY", "RUN_DIR", "HARBOR_BIN")
DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_CONCURRENCY = 2
MAX_CONCURRENCY = 64
ENV_FILE_VARIABLE = "LIVE_ENV_FILE"

_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")
_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/+-]{0,199}")
_KEY = re.compile(r"[\x21-\x7e]{8,512}")


@dataclass(frozen=True, repr=False)
class Settings:
    env_file: Path
    api_key: Secret | None
    key_state: str  # ok | no-file | missing | empty: why there is no key, for require_key's message
    model: str
    base_url: str
    concurrency: int
    run_dir: Path
    harbor_bin: Path | None
    warnings: tuple[str, ...] = field(default=())

    @property
    def host(self) -> str:
        """The endpoint's host: what the tasks' network allowlist names."""
        return (urlsplit(self.base_url).hostname or "").lower()

    def __repr__(self) -> str:
        return (f"Settings(env_file={str(self.env_file)!r}, key={'set' if self.api_key is not None else self.key_state}, "
                f"model={self.model!r}, base_url={self.base_url!r}, concurrency={self.concurrency}, run_dir={str(self.run_dir)!r})")

    __str__ = __repr__


def default_env_file() -> Path:
    named = os.environ.get(ENV_FILE_VARIABLE)
    return Path(named) if named else EXAMPLE / ".env"


def _value(raw: str) -> str | None:
    """A line's value: a quoted string as it is, else the text up to a comment. None where the quote is not closed."""
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            return None
        rest = raw[end + 1 :].strip()
        return raw[1:end] if not rest or rest.startswith("#") else None
    return "" if raw.startswith("#") else re.split(r"\s+#", raw, maxsplit=1)[0].strip()


def parse_env(text: str, source: Path) -> dict[str, str]:
    """The NAME=value lines of a settings file as a dict. Refusal for a line that is not one, a name that is not a setting and a
    name given twice: with the file and the line, and with no value in the message."""
    found: dict[str, str] = {}
    lines: dict[str, int] = {}
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        matched = _LINE.match(line)
        value = _value(matched.group(2)) if matched else None
        if matched is None or value is None:
            raise Refusal(f"{source} line {number} is not NAME=value (a line is not shown here, since it may hold the key): "
                          "write each setting as NAME=value, with the key as NVIDIA_API_KEY=<your key>")
        name = matched.group(1)
        if name not in KNOWN:
            close = difflib.get_close_matches(name, KNOWN, n=1, cutoff=0.8)
            if close:
                raise Refusal(f"{source} line {number}: {name} is not a setting (did you mean {close[0]}? the runner reads "
                              f"{', '.join(KNOWN)})")
            raise Refusal(f"{source} line {number} names something that is not a setting the runner reads (it reads "
                          f"{', '.join(KNOWN)}); the name is not shown here, since a pasted key can look like one")
        if name in found:
            raise Refusal(f"{source}: {name} is set twice, on line {lines[name]} and line {number}: keep one")
        found[name] = value
        lines[name] = number
    return found


def _home_path(value: str, name: str, source: Path, home: Path) -> Path:
    if value == "~" or value.startswith("~/"):
        path = home / value[2:]
    elif value.startswith("~"):
        raise Refusal(f"{source}: {name} starts with ~ and a user name, which is not supported: write the absolute path")
    else:
        path = Path(value)
    if not path.is_absolute():
        raise Refusal(f"{source}: {name} must be an absolute path (or start with ~/): a relative one would mean a different "
                      "folder in each place the command is run from")
    return Path(os.path.normpath(path))


def _base_url(value: str, source: Path) -> str:
    try:
        parts = urlsplit(value)
        parts.port  # noqa: B018 - reading it validates the port
    except ValueError:
        parts = urlsplit("")
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise Refusal(f"{source}: BASE_URL must be an http(s) URL with a host, such as {DEFAULT_BASE_URL}")
    if parts.username or parts.password:
        raise Refusal(f"{source}: BASE_URL carries a user name or a password: a URL is recorded in the job's files, so the key "
                      f"goes on the {KEY_NAME} line and never in the URL")
    if parts.query or parts.fragment:
        raise Refusal(f"{source}: BASE_URL carries a query or a fragment: give the endpoint's base, such as {DEFAULT_BASE_URL}")
    if parts.scheme == "http" and not _on_this_machine(parts.hostname or ""):
        raise Refusal(f"{source}: BASE_URL is http:// to another machine, which sends your key in clear text: use https, or an address on "
                      f"this machine ({', '.join(LOCAL_HOSTS)}, 127.0.0.0/8, ::1)")
    return value


# Hosts that are this machine: a local model, or a script on the host that a container reaches as host.docker.internal (or, under
# Podman, host.containers.internal). An http:// URL to any of them crosses no network.
LOCAL_HOSTS = ("localhost", "host.docker.internal", "host.containers.internal")


def _on_this_machine(host: str) -> bool:
    host = host.lower()
    if host in LOCAL_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _concurrency(value: str, source: Path) -> int:
    if not re.fullmatch(r"[0-9]{1,2}", value) or not 1 <= int(value) <= MAX_CONCURRENCY:
        raise Refusal(f"{source}: CONCURRENCY must be a whole number from 1 to {MAX_CONCURRENCY}")
    return int(value)


def load_settings(env_file: Path | None = None, *, home: Path | None = None) -> Settings:
    """The settings, with the defaults where the file (or a line of it) is not there. The key is optional here, and
    `require_key` refuses without it where a step needs one."""
    path = env_file if env_file is not None else default_env_file()
    home = home if home is not None else Path.home()
    values: dict[str, str] = {}
    warnings: list[str] = []
    if path.exists():
        try:
            values = parse_env(path.read_text(encoding="utf-8"), path)
            mode = path.stat().st_mode & 0o777
        except UnicodeDecodeError:
            raise Refusal(f"{path} is not UTF-8 text") from None
        except OSError as error:
            raise Refusal(f"{path} cannot be read: {error.strerror}") from None
        if os.name == "posix" and mode & 0o077:
            if values.get(KEY_NAME):  # a line with a key in it: a key other users of the machine can read
                raise Refusal(f"{path} holds your key and can be read by other users (mode {mode:o}): run `chmod 600 {path}`, then "
                              "run the step again")
            warnings.append(f"{path} can be read by other users (mode {mode:o}), and your key is going into it: chmod 600 {path}")

    key, state = None, "no-file" if not path.exists() else "missing"
    if KEY_NAME in values:
        if not values[KEY_NAME]:
            state = "empty"
        elif not _KEY.fullmatch(values[KEY_NAME]):
            raise Refusal(f"{path}: {KEY_NAME} is not a key (8 to 512 printable characters with no space); the value is not "
                          "shown here")
        else:
            key, state = Secret(values[KEY_NAME]), "ok"

    model = values.get("MODEL", DEFAULT_MODEL)
    if not _MODEL.fullmatch(model) or ".." in model:
        raise Refusal(f"{path}: MODEL must be a model id such as {DEFAULT_MODEL} (letters, digits and . _ : / + -, no space)")
    return Settings(
        env_file=path,
        api_key=key,
        key_state=state,
        model=model,
        base_url=_base_url(values["BASE_URL"], path) if "BASE_URL" in values else DEFAULT_BASE_URL,
        concurrency=_concurrency(values["CONCURRENCY"], path) if "CONCURRENCY" in values else DEFAULT_CONCURRENCY,
        run_dir=(_home_path(values["RUN_DIR"], "RUN_DIR", path, home) if values.get("RUN_DIR")
                 else home / ".cache" / "sai-analysis-skills" / "deepagents-legal" / "live"),
        harbor_bin=_home_path(values["HARBOR_BIN"], "HARBOR_BIN", path, home) if values.get("HARBOR_BIN") else None,
        warnings=tuple(warnings),
    )


def require_key(settings: Settings) -> Secret:
    """The key, or a Refusal that names the settings file and says what to write in it."""
    if settings.api_key is not None:
        return settings.api_key
    path = settings.env_file
    if settings.key_state == "no-file":
        raise Refusal(f"no settings file at {path}: copy .env.example to .env in that folder and put your key on the "
                      f"{KEY_NAME}= line (use a scoped, budget-capped key: a run sends every prompt and tool result to the endpoint)")
    if settings.key_state == "empty":
        raise Refusal(f"{KEY_NAME} in {path} is empty: put your key after the = (a scoped, budget-capped one)")
    raise Refusal(f"{path} has no {KEY_NAME}= line: add it, with your key after the = (.env.example shows it)")
