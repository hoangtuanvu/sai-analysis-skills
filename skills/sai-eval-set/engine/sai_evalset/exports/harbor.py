"""harbor: a split's qa cases as Harbor tasks, each with a deterministic verifier that scores an agent's reply.

Harbor (0.27.0) runs a task folder: instruction.md (the case's question, as the set holds it), task.toml, solution/ (the
oracle agent's files) and tests/ (the verifier). The verifier runs apart from the agent, in its own image
(tests/Dockerfile: python:3.12-slim, pinned by digest, no network), and sees only what the agent left in /logs/artifacts/: the artifact
contract v1 (harbor_verify.py). export writes release/<v>/harbor/<name>/ holding suite.json and tasks/<case_id>/...

A task's expected.json is the case as the verifier scores it: the behaviour, the evidence (parsed, by the pack), the typed
checks it can score, the named lists a must_not_contain check cites, and for vn.cites_in_force the status table baked at
the case's as_of. Behaviour, rubric items, copies_value and max_prompt_tokens are not scored: the first two need a judge
model, and the artifact contract carries no token usage. A case no deterministic check covers the behaviour of is flagged
behavior_unchecked (suite.json, expected.json and the reward). The oracle's files are the reference answer with the required
evidence cited in the pack's citation form, and the tool calls the case's tool_called checks need: a case whose oracle
fails its own verifier (a reference answer that holds a text a check forbids) is left out and counted.

The options bind the suite: the agent's image or environment folder, the MCP servers, the agent's timeout and network.
A release is frozen, so a second export of a name with other options is refused. Nothing is sent or run: the team runs
`harbor run -p release/<v>/harbor/<name>/tasks -a <agent>` itself. Harbor's default agent is the oracle, which reads the
reference answer: a run without -a tests no agent, and every task scores 1. `-a oracle` and `-a nop` are controls.

Beside the tasks the export writes controls/ (harbor_controls.py and pool.json): three Harbor agents that use no model, each a
reply that is no answer (a polite refusal, the instruction repeated, a window of the references of the set's corpus map and status table),
for the team to run next to oracle and nop. A task one of them passes is weak: a verifier that scores it cannot tell a gain from
the trick. The module is the engine's own file, copied; the pool is made here, from the inputs the release is already pinned to.
"""
from __future__ import annotations

import fnmatch
import hashlib
import ipaddress
import json
import math
import os
import posixpath
import re
import tomllib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

from ..corpus import CorpusMap
from ..limits import HARBOR_ENV_MAX_BYTES, HARBOR_ENV_MAX_FILES, HARBOR_TIMEOUT_MAX
from ..model import SLUG
from ..packs import Pack, RefError
from ..privacy import PATTERNS
from ..refusals import Refusal
from ..status import Version, version_on
from ..workspace import dumps_json, dumps_jsonl
from . import harbor_verify as verifier
from .langfuse import slug

SCHEMA = "sai-evalset/harbor-suite/1"
NETWORKS = ("public", "allowlist")
# The verifier's image, by digest: a tag moves and a task's verifier must be the same bytes next month. This is the index digest
# of python:3.12-slim (3.12.15 on Debian trixie, built 2026-10-06), so it builds on every platform the tag does. To move it,
# pull the tag, read `docker buildx imagetools inspect python:3.12-slim`, and change the digest here and in exports.md.
VERIFIER_IMAGE = "python:3.12-slim@sha256:a6e34c598f2467ed0e9a8d349809fcd8b5c603269512df273a0bb1784edc11b1"
VERIFIER_TIMEOUT = 120.0
TRANSPORTS = ("stdio", "sse", "streamable-http")
SERVER_FIELDS = ("name", "transport", "url", "command", "args", "headers")
UNSCORED_TYPES = {
    "copies_value": "copies_value is not scored in v1: it compares what a reply copies with the user's words",
    "max_prompt_tokens": "max_prompt_tokens is not scored in v1: the artifact contract carries no token usage"}
OPTION_FLAGS = {"image": "--image", "environment": "--environment", "mcp": "--mcp",
                "agent_timeout_sec": "--agent-timeout", "agent_network": "--agent-network",
                "allowed_hosts": "--allowed-host"}
SOLVE = """#!/bin/sh
# The oracle: the reference answer with the required evidence cited, and the tool calls the checks need.
set -eu
mkdir -p /logs/artifacts
cp /solution/final-answer.txt /logs/artifacts/final-answer.txt
cp /solution/tool-calls.jsonl /logs/artifacts/tool-calls.jsonl
"""
TEST_SH = """#!/bin/sh
# Harbor runs this in the verifier image once the agent has finished. verify.py writes /logs/verifier/reward.json and
# report.json; Harbor reads reward.json whatever this script's exit code is.
set -u
mkdir -p /logs/verifier
python3 /tests/verify.py
"""
VERIFIER_DOCKERFILE = f"FROM {VERIFIER_IMAGE}\nCOPY . /tests\n"
JUNK_DIRS = ("__pycache__", ".venv")             # never copied into a task, at any depth
JUNK_FILES = (".DS_Store",)
JUNK_SUFFIX = ".pyc"
VCS = (".git", ".hg", ".svn", ".bzr")            # a folder, or the .git file of a worktree or a submodule: history is not the build
# A file is taken for a secret by its name (any case), or by a folder it sits in. A .pem is a certificate as often as a key:
# it, like every file, is refused only where it holds a private key.
SECRET_NAMES = (".env", ".env.*", "*.env", ".envrc", "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*", "*.key", "*.p12", "*.pfx",
                "*.jks", "*.keystore", ".netrc", "_netrc", ".pypirc", ".git-credentials", ".htpasswd")
SECRET_DIRS = (".aws", ".ssh", ".gnupg", ".kube", ".docker", ".azure")
PRIVATE_KEY_BLOCK = re.compile(rb"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----")
KEPT_ALWAYS = ("Dockerfile", ".dockerignore", "docker-compose.yaml")     # the build needs them whatever .dockerignore says
IMAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/:@+-]{0,254}")
HOST_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
HEADER_NAME = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
CREDENTIAL_HEADER = re.compile(r"authorization|cookie|key|token|secret|password|credential|auth", re.IGNORECASE)
TEMPLATE = r"\$\{[A-Za-z_][A-Za-z0-9_]*\}"
CREDENTIAL_VALUE = re.compile(rf"\s*(?:[A-Za-z][A-Za-z0-9_-]*\s+)?{TEMPLATE}(?:[\s:-]*{TEMPLATE})*\s*")
VENDOR_SECRETS = re.compile("|".join((r"\bAIza[0-9A-Za-z_-]{35}", r"\bhf_[A-Za-z0-9]{30,}", r"\bglpat-[A-Za-z0-9_-]{20,}",
                                    r"\bgh[opsur]_[A-Za-z0-9]{30,}", r"\bgithub_pat_[A-Za-z0-9_]{40,}",
                                    r"\bnpm_[A-Za-z0-9]{30,}", r"\bpypi-[A-Za-z0-9_-]{40,}", r"\bya29\.[A-Za-z0-9_-]{20,}",
                                    r"\bASIA[0-9A-Z]{16}\b")))
# A name says it holds a credential by its last word (api_key, authToken, --client-secret, PASSWORD), not by holding the
# word: max_tokens is a limit, token_file a path, sort_key a column. `key` alone says so in a query (?key=...) only.
NAME_ENDS = frozenset(("apikey", "token", "secret", "password", "passwd", "pwd", "credential", "credentials", "jwt", "bearer",
                       "signature", "sig", "sas", "session"))
KEY_OF = frozenset(("api", "secret", "access", "private", "auth", "license", "client", "subscription", "encryption", "signing"))
KEY_WORDS = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")
URLS = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s'\"<>]+")
ASSIGNED = re.compile(r"(?<![\w.-])(?P<name>[\w.-]+?)\s*[:=]\s*(?P<value>[^\s'\"&]+)")
CONTROLS_SOURCE = Path(__file__).with_name("harbor_controls.py")     # the module the export ships, read as bytes: it imports Harbor
CONTROL_AGENTS = tuple(f"sai_controls:{name}" for name in ("Abstain", "Echo", "CiteAll"))
POOL_SCHEMA = "sai-evalset/harbor-controls-pool/1"
# What a degenerate reply says, by pack: its language, the word that opens a list of citations, and a polite refusal that cites
# nothing. A pack this table lacks gets the English one.
PACK_WORDS = {
    "vn-legal": ("vi", "Căn cứ", "Xin lỗi, tôi không thể trả lời câu hỏi này vì không có đủ thông tin đáng tin cậy. Bạn vui lòng "
                                 "tham khảo ý kiến của chuyên gia hoặc cơ quan có thẩm quyền."),
}
DEFAULT_WORDS = ("en", "Evidence", "Sorry, I can't answer this question: I don't have enough reliable information. Please ask an "
                                   "expert or the competent authority.")
TYPE_WORDS = (("QH", "Luật"), ("NĐ", "Nghị định"), ("NQ", "Nghị quyết"), ("TTLT", "Thông tư liên tịch"),
              ("TT", "Thông tư"), ("QĐ", "Quyết định"), ("PL", "Pháp lệnh"), ("CT", "Chỉ thị"))


@dataclass(frozen=True)
class HarborOptions:
    """What binds a suite: the agent's environment (an image, or a folder), its MCP servers, timeout and network."""
    name: str = "default"
    image: str | None = None
    environment: Path | None = None
    mcp: Path | None = None
    agent_timeout: float = 600.0
    agent_network: str = "public"
    allowed_hosts: tuple[str, ...] = ()


@dataclass(frozen=True)
class Prepared:
    """Options that passed, with what they name read: the environment folder's files, the MCP servers."""
    options: HarborOptions
    hosts: tuple[str, ...]
    environment: Mapping[str, bytes] | None
    servers: tuple[Mapping, ...]
    mcp_sha: str | None
    executable: frozenset[str] = frozenset()     # the environment's files that were executable in the folder: kept in each task

    @property
    def record(self) -> dict:
        """The options as a suite and the manifest record them, the inputs by sha256, and the executable files by name."""
        files = {rel: hashlib.sha256(data).hexdigest() for rel, data in sorted((self.environment or {}).items())}
        environment = None if self.environment is None else \
            {"files": files, **({"executable": sorted(self.executable)} if self.executable else {})}
        return {"image": self.options.image or None, "environment": environment,
                "mcp": {"sha256": self.mcp_sha, "servers": [server["name"] for server in self.servers]}
                if self.mcp_sha else None,
                "agent_timeout_sec": float(self.options.agent_timeout), "agent_network": self.options.agent_network,
                "allowed_hosts": list(self.hosts)}

    def inputs_with(self, lists: Mapping) -> dict:
        """The inputs the options name, by sha256, and the named lists the exported checks cite."""
        found = self.inputs
        if lists:
            found["lists"] = hashlib.sha256(dumps_json(dict(sorted(lists.items())))).hexdigest()
        return found

    @property
    def inputs(self) -> dict:
        found: dict = {}
        if self.environment is not None:
            found["environment"] = self.record["environment"]["files"]
        if self.mcp_sha:
            found["mcp"] = self.mcp_sha
        return found


# ---- the options -----------------------------------------------------------------------------------------------------------

def _host(entry: str) -> str:
    """A hostname, an IP address, a CIDR range or a leading wildcard, as Harbor reads an allowed host: not a URL, port or
    path. A ValueError for any other."""
    host = entry.strip().lower().rstrip(".")
    if not host:
        raise ValueError("empty")
    if "/" in host:
        return ipaddress.ip_network(host, strict=True).compressed
    if ":" in host:
        address = ipaddress.ip_address(host)
        if address.version != 6:
            raise ValueError("a port")
        return address.compressed
    name = host[2:] if host.startswith("*.") else host
    if "*" in host and not host.startswith("*.") or not name or "*" in name:
        raise ValueError("a wildcard is a leading *. and a hostname")
    if host.startswith("*."):
        try:
            ipaddress.ip_address(name)
        except ValueError:
            pass
        else:
            raise ValueError("a wildcard names a hostname, not an address")
    if not all(HOST_LABEL.fullmatch(label) for label in name.split(".")):
        raise ValueError("not a hostname")
    return host


def _glob(pattern: str) -> re.Pattern[str]:
    """A .dockerignore pattern as a regular expression over a path relative to the folder: Go's filepath.Match (* and ?
    within a name, [..] and [^..], a backslash escape) with ** for any directories, or none. A ValueError for a pattern
    Docker cannot read."""
    out: list[str] = []
    i = 0
    while i < len(pattern):
        char = pattern[i]
        if char == "*":
            if pattern.startswith("**", i):
                i += 2
                if pattern.startswith("/", i):
                    i += 1
                    out.append("(?:.*/)?")
                else:
                    out.append(".*")
                continue
            out.append("[^/]*")
        elif char == "?":
            out.append("[^/]")
        elif char == "[":
            close = pattern.find("]", i + 2)
            if close == -1:
                raise ValueError("an unclosed [")
            body, negate = pattern[i + 1:close], pattern[i + 1:i + 2] == "^"
            members, j = [], 1 if negate else 0
            while j < len(body):
                if body[j] == "\\":
                    j += 1
                    if j == len(body):
                        raise ValueError("a trailing backslash")
                    members.append(re.escape(body[j]))
                else:
                    members.append(chr(92) + body[j] if body[j] in "[]^" else body[j])
                j += 1
            out.append("[" + ("^/" if negate else "") + "".join(members) + "]")
            i = close
        elif char == "\\":
            i += 1
            if i == len(pattern):
                raise ValueError("a trailing backslash")
            out.append(re.escape(pattern[i]))
        else:
            out.append(re.escape(char))
        i += 1
    try:
        return re.compile("".join(out))
    except re.error as err:
        raise ValueError(str(err)) from None


def _dockerignore(text: str) -> list[tuple[bool, re.Pattern[str]]]:
    """The patterns of a .dockerignore, each (a ! lets a path back in, the pattern): blank lines and # comments left out,
    a pattern cleaned as Docker cleans it (no leading ./ or /, no trailing /). A Refusal names the line Docker cannot read."""
    found = []
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        invert = line.startswith("!")
        line = line[1:].strip() if invert else line
        if not line:
            continue
        line = posixpath.normpath(line).lstrip("/") if len(line) > 1 else line
        try:
            found.append((invert, _glob(line)))
        except ValueError:
            raise Refusal("bad-input", name="--environment",
                          problem=f".dockerignore line {number} isn't a pattern Docker reads: fix it, or take it out") from None
    return found


def _ignored(rel: str, patterns: Sequence[tuple[bool, re.Pattern[str]]]) -> bool:
    """Whether .dockerignore leaves a path out: the last pattern to match it, or a directory above it, decides."""
    parents = [rel.rsplit("/", n)[0] for n in range(1, rel.count("/") + 1)]
    ignored = False
    for invert, regex in patterns:
        if regex.fullmatch(rel) or any(regex.fullmatch(parent) for parent in parents):
            ignored = not invert
    return ignored


def _secret_file(rel: str) -> str | None:
    """Why a file of the environment folder is taken for a secret by its name or by a folder it sits in, or None."""
    parts = rel.split("/")
    for part in parts[:-1]:
        if part.lower() in SECRET_DIRS:
            return f"it sits in {part.lower()}, a folder of credentials"
    name = parts[-1].lower()
    if not name.endswith(".pub") and any(fnmatch.fnmatchcase(name, pattern) for pattern in SECRET_NAMES):
        return "a key, credential or environment file by its name"
    return None


def _read_environment(folder: Path) -> tuple[dict[str, bytes], frozenset[str]]:
    """(files, executable): the files of the agent's environment folder that every task holds a copy of, and the names of
    those that were executable. All but build junk (__pycache__ and .venv folders, .pyc files, .DS_Store), version control
    (.git and the like) and what its .dockerignore excludes, which count toward no limit and are not recorded. The
    Dockerfile, the .dockerignore and docker-compose.yaml stay whatever the patterns say. A file is refused, never read out,
    that looks like a secret by its name (.env, id_rsa, *.key, .aws/ ...) or holds a private key; and a file is measured
    before it is read, so one past the limit is never held in memory."""
    if not folder.is_dir():
        raise Refusal("bad-input", name="--environment",
                      problem=f"{folder} isn't a folder: give the folder that holds the agent's Dockerfile")
    ignore = folder / ".dockerignore"
    patterns = _dockerignore(ignore.read_text(encoding="utf-8", errors="replace")) if ignore.is_file() else []
    megabytes = HARBOR_ENV_MAX_BYTES // 1024 // 1024
    files: dict[str, bytes] = {}
    executable: set[str] = set()
    total = 0
    for current, dirnames, filenames in os.walk(folder):
        here = Path(current)
        inside = here.relative_to(folder).as_posix()
        inside = "" if inside == "." else inside + "/"
        # a folder .dockerignore leaves out is not walked, unless a pattern lets something back in
        dirnames[:] = sorted(name for name in dirnames if name not in JUNK_DIRS and name not in VCS
                             and (any(invert for invert, _ in patterns) or not _ignored(inside + name, patterns)))
        for name in [*(n for n in dirnames if (here / n).is_symlink()), *sorted(filenames)]:
            rel = inside + name
            if name in JUNK_FILES or name in VCS or name.endswith(JUNK_SUFFIX):
                continue
            if rel not in KEPT_ALWAYS and _ignored(rel, patterns):
                continue
            path = here / name
            if path.is_symlink():
                raise Refusal("bad-input", name="--environment",
                              problem=f"{_shown(rel, 80)} is a link: copy the file itself into the folder, so every task "
                                      "holds it")
            if not path.is_file():
                raise Refusal("bad-input", name="--environment",
                              problem=f"{_shown(rel, 80)} isn't a file: the folder holds files and folders only")
            if len(files) >= HARBOR_ENV_MAX_FILES:
                raise Refusal("bad-input", name="--environment",
                              problem=f"{folder.name} holds more than {HARBOR_ENV_MAX_FILES} files, and every task holds "
                                      "a copy: put what the agent needs in its image, and give --image")
            if why := _secret_file(rel):
                raise Refusal("bad-input", name="--environment",
                              problem=f"{_shown(rel, 80)} looks like a secret ({why}) and every task would hold a copy: list "
                                      "it in the folder's .dockerignore, and give the agent its secrets where Harbor runs "
                                      "(harbor run --ae NAME=value), not in a file")
            too_big = Refusal("bad-input", name="--environment",
                              problem=f"{_shown(rel, 80)} takes {folder.name} past {megabytes} MB, and every task holds a "
                                      "copy: put what the agent needs in its image, and give --image")
            status = path.stat()
            if total + status.st_size > HARBOR_ENV_MAX_BYTES:
                raise too_big
            with path.open("rb") as handle:
                data = handle.read(HARBOR_ENV_MAX_BYTES - total + 1)      # bounded, though the file grew since the stat
            if total + len(data) > HARBOR_ENV_MAX_BYTES:
                raise too_big
            if PRIVATE_KEY_BLOCK.search(data):
                raise Refusal("bad-input", name="--environment",
                              problem=f"{_shown(rel, 80)} holds a private key and every task would hold a copy: list it in "
                                      "the folder's .dockerignore, and give the agent its secrets where Harbor runs "
                                      "(harbor run --ae NAME=value), not in a file")
            files[rel] = data
            total += len(data)
            if status.st_mode & 0o111:
                executable.add(rel)
    if not {"Dockerfile", "docker-compose.yaml"} & set(files):
        raise Refusal("bad-input", name="--environment",
                      problem=f"{folder.name} holds no Dockerfile or docker-compose.yaml: Harbor builds the agent's "
                              "environment from one")
    return dict(sorted(files.items())), frozenset(executable)


def _shown(text: object, limit: int = 40) -> str:
    """A name from a file we were given, shown in a message: quoted, escaped (a control code, a newline) and cut."""
    text = str(text)
    return json.dumps(text if len(text) <= limit else text[:limit] + "...")


def _credential(header: str, value: str) -> bool:
    return bool(CREDENTIAL_HEADER.search(header)) and bool(value.strip()) and not CREDENTIAL_VALUE.fullmatch(value)


def _benign(value: str) -> bool:
    """A value that is a reference to a secret (${VAR}) or the path of a file that holds it."""
    return bool(CREDENTIAL_VALUE.fullmatch(value)) or value.startswith(("/", "./", "../", "~/", "file:", "env:"))


def _credential_name(name: str, query: bool = False) -> bool:
    """Whether a name (a query key, a flag, a variable) is a credential's: api_key, authToken, --client-secret, PASSWORD."""
    words = [word.lower() for word in KEY_WORDS.findall(name)]
    while words and words[-1].isdigit():
        words.pop()
    if not words:
        return False
    if words[-1] == "key":
        return bool(KEY_OF & set(words[:-1])) or (query and len(words) == 1)
    return words[-1] in NAME_ENDS or (query and words[-1] in ("auth", "authorization"))


def _secret_kind(text: str) -> str | None:
    """What kind of secret a string holds, in words of ours that never quote it: a key or token of a known shape, a user
    name or password in a URL, a credential in its query, a name=value that sets one. None when it holds none."""
    if PATTERNS["secret"].search(text) or VENDOR_SECRETS.search(text):
        return "a key or token"
    for url in URLS.findall(text):
        try:
            parts = urlsplit(url)
            userinfo = [parts.username, parts.password]
            queries = parse_qsl(parts.query, keep_blank_values=True) + parse_qsl(parts.fragment, keep_blank_values=True)
        except ValueError:
            continue
        if any(part and not CREDENTIAL_VALUE.fullmatch(part) for part in userinfo):
            return "a user name or password in its address"
        for key, value in queries:
            if value and _credential_name(key, query=True) and not _benign(value):
                return f"a credential in its address ({_shown(key)})"
    for found in ASSIGNED.finditer(text):
        if _credential_name(found.group("name")) and not _benign(found.group("value")):
            return "a credential written as name=value"
    return None


def _secret_argument(args: list[str]) -> tuple[int, str] | None:
    """(index, what) of the first argument that is or sets a secret: of a known shape, a name=value, or the value after a
    flag that names a credential (--api-key VALUE)."""
    for i, arg in enumerate(args):
        if kind := _secret_kind(arg):
            return i, kind
        if arg.startswith("-") and "=" not in arg and _credential_name(arg) and i + 1 < len(args):
            value = args[i + 1]
            if value and not value.startswith("-") and not _benign(value):
                return i + 1, "a credential given as an argument"
    return None


def _path(where: str, key: object) -> str:
    text = str(key)
    return f"{where}.{text}" if re.fullmatch(r"[A-Za-z0-9_-]{1,40}", text) else f"{where}[{_shown(text)}]"


def _find_secret(value: object, where: str) -> tuple[str, str] | None:
    """(where, what) of the first secret in a parsed fragment, every string of it (a name, a url, a command, an argument, a
    header's name and value) read; `where` is a path such as mcp_servers[0].args[3], which never holds a value."""
    if isinstance(value, str):
        kind = _secret_kind(value)
        return (where, kind) if kind else None
    if isinstance(value, list):
        if where.endswith(".args") and all(isinstance(item, str) for item in value) and (found := _secret_argument(value)):
            return f"{where}[{found[0]}]", found[1]
        for i, item in enumerate(value):
            if hit := _find_secret(item, f"{where}[{i}]"):
                return hit
    elif isinstance(value, dict):
        for key, item in value.items():
            if kind := _secret_kind(str(key)):
                return where, kind                           # a name that is a secret: where it stands, never what it is
            if hit := _find_secret(item, _path(where, key)):
                return hit
    return None


def _server(item: object, seen: set[str]) -> dict:
    """One [[mcp_servers]] table as Harbor reads it, in the order the tasks write it: a ValueError says what is wrong."""
    if not isinstance(item, dict):
        raise ValueError("each [[mcp_servers]] is a table")
    for key in item:
        if key not in SERVER_FIELDS:
            raise ValueError(f"{_shown(key)} isn't a field of a server: they are {', '.join(SERVER_FIELDS)}")
    name = item.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("a server has no name")
    if name in seen:
        raise ValueError(f"names the server {_shown(name)} twice")
    seen.add(name)
    transport = "streamable-http" if item.get("transport") == "http" else item.get("transport", "sse")
    if transport not in TRANSPORTS:
        raise ValueError(f"{_shown(name)}: transport is {', '.join(TRANSPORTS)}")
    found: dict = {"name": name, "transport": transport}
    if transport == "stdio":
        if not isinstance(item.get("command"), str) or not item["command"]:
            raise ValueError(f"{_shown(name)} needs a command")
        if item.get("headers"):
            raise ValueError(f"{_shown(name)}: headers are for sse and streamable-http servers only")
        found["command"] = item["command"]
    else:
        if not isinstance(item.get("url"), str) or not item["url"]:
            raise ValueError(f"{_shown(name)} needs a url")
        found["url"] = item["url"]
    args = item.get("args", [])
    if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
        raise ValueError(f"{_shown(name)}: args is a list of texts")
    if args:
        found["args"] = args
    headers = item.get("headers") or {}
    if not isinstance(headers, dict) or not all(isinstance(key, str) and isinstance(value, str)
                                                for key, value in headers.items()):
        raise ValueError(f"{_shown(name)}: headers is a table of texts")
    for header, value in headers.items():
        if not HEADER_NAME.fullmatch(header):
            raise ValueError(f"{_shown(name)}: {_shown(header)} isn't a header Harbor reads")
        if "\r" in value or "\n" in value:
            raise ValueError(f"{_shown(name)}: the value of {_shown(header)} holds a line break, which would end the header")
        if _credential(header, value):
            raise ValueError(f"{_shown(name)}: the header {_shown(header)} holds a credential: write it as ${{VAR}}, such "
                             "as 'Bearer ${TOKEN}', and set the variable where Harbor runs, so no task holds the secret")
    if headers:
        found["headers"] = dict(headers)
    return found


def _read_mcp(path: Path) -> tuple[tuple[dict, ...], str]:
    shown = _shown(path.name)
    try:
        data = path.read_bytes()
        parsed = tomllib.loads(data.decode("utf-8"))
    except OSError:
        raise Refusal("bad-input", name="--mcp",
                      problem=f"{shown} can't be read: give a TOML file of [[mcp_servers]]") from None
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        reason = re.sub(r"[^ -~]", "?", str(exc))[:120]
        raise Refusal("bad-input", name="--mcp",
                      problem=f"{shown} isn't TOML ({reason}): write [[mcp_servers]] tables") from None
    if hit := _find_secret(parsed, ""):
        raise Refusal("bad-input", name="--mcp",
                      problem=f"{shown} holds {hit[1]} in {hit[0].lstrip('.')}: write it as ${{VAR}} and set the variable "
                              "where Harbor runs, so no task holds the secret")
    inner = parsed.get("environment")
    servers = parsed.get("mcp_servers")
    unknown = [key for key in parsed if key not in ("mcp_servers", "environment")]
    if isinstance(inner, dict) and servers is None:
        unknown += [key for key in inner if key != "mcp_servers"]
        servers = inner.get("mcp_servers")
    elif inner is not None:
        unknown.append("environment")
    if unknown:
        raise Refusal("bad-input", name="--mcp",
                      problem=f"{shown} holds {', '.join(_shown(key) for key in unknown)}: a fragment holds "
                              "[[mcp_servers]] (or [[environment.mcp_servers]]) tables only")
    if not isinstance(servers, list) or not servers:
        raise Refusal("bad-input", name="--mcp",
                      problem=f"{shown} holds no [[mcp_servers]]: write one table for each server the agent may use")
    seen: set[str] = set()
    try:
        return tuple(_server(item, seen) for item in servers), hashlib.sha256(data).hexdigest()
    except ValueError as exc:
        raise Refusal("bad-input", name="--mcp", problem=f"{shown}: {exc}") from None


def prepare(options: HarborOptions) -> Prepared:
    """The options checked, and the folder and file they name read: a Refusal says what to do instead."""
    if not isinstance(options.name, str) or not SLUG.fullmatch(options.name):
        raise Refusal("bad-input", name="--name", problem="a lowercase name of letters, digits and dashes: it makes the folder harbor/<name>/")
    if options.image and options.environment is not None:
        raise Refusal("bad-input", name="--image or --environment",
                      problem="give one of them, not both: --image REF names the agent's Docker image, --environment "
                              "DIR a folder with its Dockerfile")
    if not options.image and options.environment is None:
        raise Refusal("bad-input", name="--image or --environment",
                      problem="give --image REF (the agent's Docker image) or --environment DIR (a folder with its "
                              "Dockerfile): the export cannot know the agent's environment")
    if options.image and not IMAGE.fullmatch(options.image):
        raise Refusal("bad-input", name="--image", problem="isn't a Docker image reference: write registry/name:tag, with no spaces or quotes")
    timeout = options.agent_timeout
    if isinstance(timeout, bool) or not isinstance(timeout, int | float) or not math.isfinite(timeout) \
            or not 0 < timeout <= HARBOR_TIMEOUT_MAX:
        raise Refusal("bad-input", name="--agent-timeout", problem=f"isn't a time to wait: give seconds, more than 0 and at "
                                                                   f"most {HARBOR_TIMEOUT_MAX}")
    if options.agent_network not in NETWORKS:
        raise Refusal("bad-input", name="--agent-network", problem=f"isn't a network policy: give {' or '.join(NETWORKS)}")
    hosts: list[str] = []
    for entry in options.allowed_hosts:
        try:
            host = _host(entry)
        except (ValueError, AttributeError):
            raise Refusal("bad-input", name="--allowed-host",
                          problem="isn't an allowed host: give a hostname, an IP address, a CIDR range or *.hostname, "
                                  "not a URL, port or path") from None
        if host not in hosts:
            hosts.append(host)
    if options.agent_network == "public" and hosts:
        raise Refusal("bad-input", name="--allowed-host", problem="only with --agent-network allowlist: with the network public, every host is open")
    if options.agent_network == "allowlist" and not hosts:
        raise Refusal("bad-input", name="--allowed-host", problem="give at least one host with --agent-network allowlist: an allowlist with none "
                                     "blocks the agent's model endpoint too")
    environment, executable = _read_environment(Path(options.environment)) if options.environment is not None \
        else (None, frozenset())
    servers, mcp_sha = _read_mcp(Path(options.mcp)) if options.mcp is not None else ((), None)
    return Prepared(options, tuple(hosts), environment, servers, mcp_sha, executable)


def executable_files(files: Mapping[str, bytes], prepared: Prepared) -> set[str]:
    """The names, among the files `write` returns, of the environment's files that were executable in the folder."""
    found = set()
    for rel in files:
        parts = rel.split("/", 4)                                  # harbor/<name>/tasks/<case_id>/environment/<file>
        if len(parts) == 5 and parts[2] == "tasks" and parts[4].startswith("environment/") \
                and parts[4][len("environment/"):] in prepared.executable:
            found.add(rel)
    return found


def changed_options(held: Mapping, now: Mapping) -> list[str]:
    """The flags whose values differ between two records of the options."""
    return [flag for key, flag in OPTION_FLAGS.items() if held.get(key) != now.get(key)]


def check_options(before: Mapping | None, name: str, record: Mapping, release: str) -> None:
    """Refuse a second export of a name into a release that holds it, made with other options, or with other named lists
    (a release's content doesn't pin inputs/lists.yaml, and a task's expected.json holds the lists its checks cite)."""
    held = ((before or {}).get("harbor") or {}).get(name)
    if held is None:
        return
    differs = changed_options(held.get("options") or {}, record["options"])
    if (held.get("inputs") or {}).get("lists") != record["inputs"].get("lists"):
        differs.append("inputs/lists.yaml")
    if differs:
        raise Refusal("harbor-options", release=release, name=name, differs=", ".join(differs))


# ---- text that goes into task.toml ---------------------------------------------------------------------------------------------

_ESCAPES = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\t": "\\t", "\n": "\\n", "\f": "\\f", "\r": "\\r"}


def toml_string(text: str) -> str:
    """A TOML basic string: quotes and backslashes escaped, control characters as \\uXXXX, and a lone surrogate (which no
    file can hold) as the replacement character."""
    out = []
    for char in text:
        if char in _ESCAPES:
            out.append(_ESCAPES[char])
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            out.append(chr(92) + f"u{ord(char):04x}")
        elif 0xD800 <= ord(char) <= 0xDFFF:
            out.append(chr(0xFFFD))
        else:
            out.append(char)
    return '"' + "".join(out) + '"'


def _toml_list(items: Sequence[str]) -> str:
    return "[" + ", ".join(toml_string(item) for item in items) + "]"


def _task_toml(case: Mapping, *, name: str, label: str, release: str, split: str, prepared: Prepared, pack_id: str) -> str:
    expected = case.get("expected") or {}
    options = prepared.options
    behavior = expected.get("behavior")
    keywords = list(dict.fromkeys(item for item in ("sai-evalset", pack_id, behavior, case.get("domain")) if item))
    meta = {"case_id": case["case_id"], "release": release, "split": split, "behavior": behavior,
            "premise": expected.get("premise"), "persona": case.get("persona"), "domain": case.get("domain"),
            "job": case.get("job"), "as_of": case.get("as_of"), "as_of_mode": case.get("as_of_mode"),
            "label_origin": case.get("label_origin"), "cluster": case.get("cluster_id")}
    lines = ['schema_version = "1.4"', "artifacts = []", "", "[task]", f"name = {toml_string(name)}",
             "description = " + toml_string(f"sai-evalset case {case['case_id']} ({case['kind']}, {behavior}): the {split} "
                                            f"split of release {release} of {label}"),
             f"keywords = {_toml_list(keywords)}", "", "[metadata]"]
    lines += [f"{key} = {toml_string(str(value))}" for key, value in meta.items() if value is not None]
    lines += ["", "[agent]", f"timeout_sec = {float(options.agent_timeout)!r}",
              f"network_mode = {toml_string(options.agent_network)}"]
    if prepared.hosts:
        lines.append(f"allowed_hosts = {_toml_list(prepared.hosts)}")
    lines += ["", "[verifier]", f"timeout_sec = {VERIFIER_TIMEOUT!r}", 'environment_mode = "separate"', "",
              "[verifier.environment]", 'network_mode = "no-network"', "", "[environment]"]
    if options.image:
        lines.append(f"docker_image = {toml_string(options.image)}")
    lines.append('network_mode = "public"')
    for server in prepared.servers:
        lines += ["", "[[environment.mcp_servers]]"]
        for key in SERVER_FIELDS:
            if key not in server:
                continue
            value = server[key]
            if key == "args":
                lines.append(f"args = {_toml_list(value)}")
            elif key == "headers":
                lines.append("headers = { " + ", ".join(f"{toml_string(header)} = {toml_string(text)}"
                                                        for header, text in value.items()) + " }")
            else:
                lines.append(f"{key} = {toml_string(value)}")
    return "\n".join(lines) + "\n"


# ---- the status table, baked ---------------------------------------------------------------------------------------------------

def status_rows(status: Mapping[str, Sequence[Version]], as_of: date) -> dict:
    """Each id's versions, and whether each is in force on `as_of`: what the verifier needs of the status table."""
    return {ident: [{"version": version.version_from.isoformat(),
                     "in_force": (version.effective_from is None or version.effective_from <= as_of)
                     and (version.effective_to is None or as_of < version.effective_to)}
                    for version in versions]
            for ident, versions in sorted(status.items())}


# ---- the citation form -------------------------------------------------------------------------------------------------------------

def render_citation(ref: str, pack: Pack) -> str:
    """A reference as the pack reads a citation in text. vn-legal: "khoản 1 Điều 7 Luật số 31/2099/QH99" (the type word
    from the document's code, when it has a known one); a reference prose has no words for (an annex, a pin, a document
    without a number) and every reference of the generic pack is written as it is."""
    if pack.id != "vn-legal":
        return ref
    parsed = pack.parse_ref(ref)
    path = parsed.path
    if parsed.pin is not None or parsed.doc.startswith("src:") or (path or "").startswith("pl"):
        return ref
    code = parsed.doc.rsplit("/", 1)[-1]
    kind = next((word for prefix, word in TYPE_WORDS if code.startswith(prefix)), None)
    words = []
    if path:
        point = clause = article = None
        for part in path.split("."):
            if part.startswith("d"):
                article = part[1:]
            elif part.startswith("k"):
                clause = part[1:]
            else:
                point = part
        words = [f"điểm {point}" if point else "", f"khoản {clause}" if clause else "", f"Điều {article}"]
    return " ".join(word for word in [*words, kind, "số", parsed.doc] if word)


def _words(pack: Pack) -> tuple[str, str, str]:
    return PACK_WORDS.get(pack.id, DEFAULT_WORDS)


def _citation_line(refs: Sequence[str], pack: Pack) -> str:
    return f"{_words(pack)[1]}: " + "; ".join(render_citation(ref, pack) for ref in refs) + "."


# ---- the controls: replies that are no answer ---------------------------------------------------------------------------------------

def pool_of(pack: Pack, corpus: CorpusMap | None, status: Mapping | None, cases: Sequence[Mapping]) -> dict:
    """pool.json: the references CiteAll cites a window of, each in the pack's citation form, and `window`, how many of them a reply
    may cite beyond the evidence (the verifier's own cap: a reply that cites the whole of a larger pool fails it, whatever the case
    requires). They are the corpus map's refs, then the status table's ids the map lacks, once each, in the order the files give them. A set with neither input (the Harbor export needs
    neither) pools the references its cases name, required, acceptable and forbidden, so that the control is there for every set.
    `from` says which inputs it was made from."""
    refs: list[str] = []
    origin: list[str] = []
    for name, found in (("corpus_map", [row.ref for row in corpus.rows] if corpus is not None else []),
                        ("status", list(status) if status else [])):
        if found:
            origin.append(name)
            refs += [ref for ref in dict.fromkeys(found) if ref not in refs]
    if not refs:
        for case in cases:
            evidence = (case.get("expected") or {}).get("evidence") or {}
            for role in ("required", "acceptable", "forbidden"):
                refs += [text for text in dict.fromkeys(evidence.get(role) or [])
                         if isinstance(text, str) and text not in refs and _reads(pack, text)]
        origin = ["cases"] if refs else []
    language, lead, refusal = _words(pack)
    return {"schema": POOL_SCHEMA, "pack": pack.id, "language": language, "lead": lead, "refusal": refusal,
            "window": verifier.CITATION_CAP, "from": origin,
            "citations": [{"ref": ref, "text": render_citation(ref, pack)} for ref in refs]}


def _reads(pack: Pack, text: str) -> bool:
    try:
        pack.parse_ref(text)
    except RefError:
        return False
    return True


def controls_files(source: Release, name: str, cases: Sequence[Mapping]) -> tuple[dict[str, bytes], dict]:
    """(files, entry): harbor/<name>/controls/sai_controls.py and pool.json, and what suite.json says of them."""
    module = CONTROLS_SOURCE.read_bytes()
    pool = dumps_json(pool_of(source.pack_impl, source.corpus, source.status, cases))
    base = f"harbor/{name}/controls"
    entry = {"folder": "controls", "agents": list(CONTROL_AGENTS), "citations": len(json.loads(pool)["citations"]),
             "module_sha256": hashlib.sha256(module).hexdigest(), "pool_sha256": hashlib.sha256(pool).hexdigest()}
    return {f"{base}/sai_controls.py": module, f"{base}/pool.json": pool}, entry


# ---- a case as a task -------------------------------------------------------------------------------------------------------------

def _evidence(case: Mapping, pack: Pack) -> dict:
    given = (case.get("expected") or {}).get("evidence") or {}
    found: dict = {}
    for role in ("required", "acceptable", "forbidden"):
        found[role] = []
        for text in given.get(role) or []:
            parsed = pack.parse_ref(text)
            found[role].append({"ref": text, "doc": parsed.doc, "path": parsed.path,
                                "pin": parsed.pin.isoformat() if parsed.pin else None})
    return found


def _texts(value: object) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(item, str) and item for item in value)


def _classify(check: Mapping, lists: Mapping, status: Mapping | None, as_of: str | None, pack_id: str) -> str | None:
    """Why the verifier can't score a typed check, or None when it can."""
    kind = check.get("type")
    if kind in UNSCORED_TYPES:
        return UNSCORED_TYPES[kind]
    if kind == "must_contain":
        given = check.get("any_of")
        return None if _texts(given) else "any_of holds no text to look for" if given in (None, []) \
            else "any_of is a list of texts"
    if kind == "must_not_contain":
        given, named = check.get("any_of"), check.get("list")
        if given not in (None, []) and not _texts(given):
            return "any_of is a list of texts"
        found = list(given or [])
        if named is not None:
            held = lists.get(named) or []
            if not isinstance(held, list):
                return f"the list {named} is a list of texts"
            found += held
        return None if found and all(isinstance(item, str) and item for item in found) else \
            "it holds no text to look for"
    if kind in ("tool_called", "tool_not_called"):
        if not isinstance(check.get("name"), str) or not check["name"]:
            return "it names no tool"
        given = check.get("args_contain")
        if given is not None and not (isinstance(given, str) and given or _texts(given)):
            return "args_contain is a text, or a list of texts"
        minimum = check.get("min")
        if minimum is not None and (isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 1):
            return "min is a whole number, 1 or more"
        return None
    if kind == "vn.cites_in_force":
        if pack_id != "vn-legal" or not status:
            return "vn.cites_in_force is not scored without a status table: add one with `inputs --kind status`"
        return None if as_of else "the case has no as_of to judge the status table at"
    return f"{kind} is not a check this verifier scores"


TEXT_CHECKS = ("must_contain", "must_not_contain")


def _behavior_unchecked(behavior: str | None, evidence: Mapping, checks: Sequence[Mapping]) -> bool:
    """Whether no deterministic check covers the case's expected behaviour, so that a reward of 1 says nothing of it. An
    answer (or a partial one) is covered by a required reference the reply must cite; any behaviour by a text the reply
    must hold or must not hold. A tool check, vn.cites_in_force or a forbidden reference says nothing of what the reply
    does: an abstention that invents an answer without naming a provision still scores 1."""
    if any(check["type"] in TEXT_CHECKS for check in checks):
        return False
    return not (behavior in ("answer", "partial") and bool(evidence["required"]))


def _expected(case: Mapping, *, pack: Pack, status: Mapping | None, lists: Mapping, tools: Sequence[str] = (),
              pattern: str | None = None) -> tuple[dict, list[dict]]:
    """expected.json for a case, and the typed checks the verifier can't score, each with why."""
    expected = case.get("expected") or {}
    as_of = case.get("as_of")
    scored, unscored = [], []
    for check in expected.get("checks") or []:
        why = _classify(check, lists, status, as_of, pack.id)
        if why:
            unscored.append({"id": check.get("id"), "type": check.get("type"), "why": why})
        else:
            scored.append(dict(check))
    cited = {check["list"] for check in scored if check.get("type") == "must_not_contain" and check.get("list")}
    needs_status = any(check["type"] == "vn.cites_in_force" for check in scored)
    evidence = _evidence(case, pack)
    return ({"schema": verifier.EXPECTED_SCHEMA, "case_id": case["case_id"], "pack": pack.id,
             "behavior": expected.get("behavior"), "premise": expected.get("premise") or "ok", "as_of": as_of,
             "behavior_unchecked": _behavior_unchecked(expected.get("behavior"), evidence, scored),
             "evidence": evidence, "checks": scored,
             "lists": {name: list(lists[name]) for name in sorted(cited)},
             "status": status_rows(status, date.fromisoformat(as_of)) if needs_status else None,
             "evidence_read": {"tools": list(tools), "id_pattern": pattern} if tools else None,
             "unscored": unscored}, unscored)


def _satisfied(check: Mapping, text: str) -> bool:
    mode = check.get("fold") or "exact"
    return any(verifier.fold_text(needle, mode) in verifier.fold_text(text, mode) for needle in check["any_of"])


def _id_forms(ref: Mapping, pack: Pack, status: Mapping | None, as_of: str | None) -> list[str]:
    """The ways an evidence tool may write a required reference's id: as written, and when it names no version, pinned to the
    one in force on the case's as_of (the plan's id_pattern may ask for a pin)."""
    forms = [ref["ref"]]
    if status and as_of and not ref["pin"]:
        pinned = version_on(status, pack.parse_ref(ref["ref"]), date.fromisoformat(as_of))
        if pinned is not None:
            forms.append(f"{ref['ref']}@{pinned.isoformat()}")
    return forms


def _read_call(expected: Mapping, pack: Pack, status: Mapping | None, index: int) -> dict | None:
    """A call to an evidence tool no tool_not_called check names, whose result holds every required reference's id as the
    verifier reads ids; None when there is none to make (no tool to call, or an id the plan's pattern won't find)."""
    spec, required = expected["evidence_read"], expected["evidence"]["required"]
    if not spec or not required:
        return None
    barred = {check["name"] for check in expected["checks"] if check["type"] == "tool_not_called"}
    tool = next((name for name in spec["tools"] if name not in barred), None)
    if tool is None:
        return None
    found = []
    for ref in required:
        for form in _id_forms(ref, pack, status, expected["as_of"]):
            line = f"{form}: (read by the oracle)"
            probe = verifier.ToolLog(True, [verifier.Call(tool, "", line)])
            if any(verifier.read_covers(read, ref) for read in verifier.read_citations(expected, probe)):
                found.append(line)
                break
        else:
            return None
    return {"index": index, "name": tool, "arguments": {"query": " ".join(ref["ref"] for ref in required)},
            "result": "\n".join(found)}


def _oracle(case: Mapping, expected: Mapping, pack: Pack,
            status: Mapping | None = None) -> tuple[str, list[dict]]:
    """The oracle's reply: the reference answer, then the required references it doesn't cite, then a text each
    must_contain check still lacks; and the calls each tool_called check needs, then one that reads what it cites."""
    reference = ((case.get("expected") or {}).get("reference_answer") or "").strip()
    paragraphs = [reference] if reference else []
    cited = verifier.citations(reference, pack.id, {ref["doc"] for group in expected["evidence"].values()
                                                    for ref in group})
    left = [ref["ref"] for ref in expected["evidence"]["required"]
            if not any(verifier.covers(found, ref) for found in cited)]
    if left:
        paragraphs.append(_citation_line(left, pack))
    for check in expected["checks"]:
        if check["type"] == "must_contain" and not _satisfied(check, "\n".join(paragraphs)):
            paragraphs.append(check["any_of"][0])
    calls: list[dict] = []
    for check in expected["checks"]:
        if check["type"] == "tool_called":
            given = check.get("args_contain")
            query = given if isinstance(given, str) else " ".join(given or [])
            for _ in range(check.get("min", 1)):
                calls.append({"index": len(calls), "name": check["name"], "arguments": {"query": query} if query else {},
                              "result": "ok"})
    if read := _read_call(expected, pack, status, len(calls)):
        calls.append(read)
    return "\n\n".join(paragraphs) or f"[oracle] {expected['behavior']}", calls


def _failed(verdict: verifier.Verdict, expected: Mapping) -> str | None:
    """Why an oracle reply doesn't earn the reward, or None when it does."""
    if verdict.rewards["reward"] == 1:
        return None
    kinds = {f"check_{check['id']}": check for check in expected["checks"]}
    names = [f"check {kinds[key]['id']} ({kinds[key]['type']})" if key in kinds else key
             for key in verdict.report["gating"] if verdict.rewards[key] == 0]
    return "the reference answer fails its own checks: " + ", ".join(names)


@dataclass(frozen=True)
class Release:
    """What a Harbor export is made from: the release and split it belongs to, and the set's pack, status table and lists."""
    label: str
    version: str                               # the release's: v1, v2 ...
    split: str
    content_sha: str
    pack: Mapping                              # {"id", "version"}, as the manifest records it
    pack_impl: Pack
    engine: str
    as_of: str | None = None
    status: Mapping | None = None
    lists: Mapping = field(default_factory=dict)
    evidence_tools: tuple[str, ...] = ()       # the plan's: the tools whose results hold evidence ids
    evidence_id_pattern: str | None = None     # and the pattern that finds the ids
    corpus: CorpusMap | None = None            # the set's corpus map, where it has one: CiteAll's pool is made from it


@dataclass(frozen=True)
class _Context:
    """What every task of one export shares."""
    source: Release
    org: str                       # the task names' organisation: the label's slug
    prepared: Prepared
    verify_source: bytes


def _task(case: Mapping, *, ctx: _Context) -> tuple[dict[str, bytes] | None, dict]:
    """A case's task files and its entry in suite.json; or None and why it is left out. The entry names the lists its
    checks cite."""
    source = ctx.source
    pack = source.pack_impl
    try:
        expected, unscored = _expected(case, pack=pack, status=source.status, lists=source.lists,
                                       tools=source.evidence_tools, pattern=source.evidence_id_pattern)
    except RefError as err:
        return None, {"case_id": case["case_id"], "why": f"an evidence reference doesn't read: {err}"}
    answer, calls = _oracle(case, expected, pack, source.status)
    log = verifier.parse_tool_calls(dumps_jsonl(calls).decode("utf-8"))      # the oracle's log, read as the verifier reads one
    verdict = verifier.score(expected, answer, log)
    if why := _failed(verdict, expected):
        return None, {"case_id": case["case_id"], "why": why}
    case_id = case["case_id"]
    name = f"{ctx.org}/{case_id}"
    prepared = ctx.prepared
    files = {
        "instruction.md": case["question"].encode("utf-8"),
        "task.toml": _task_toml(case, name=name, label=source.label, release=source.version, split=source.split,
                                prepared=prepared, pack_id=pack.id).encode("utf-8"),
        "solution/solve.sh": SOLVE.encode("utf-8"),
        "solution/final-answer.txt": (answer + "\n").encode("utf-8"),
        "solution/tool-calls.jsonl": dumps_jsonl(calls),
        "tests/test.sh": TEST_SH.encode("utf-8"),
        "tests/verify.py": ctx.verify_source,
        "tests/expected.json": dumps_json(expected),
        "tests/Dockerfile": VERIFIER_DOCKERFILE.encode("utf-8"),
    }
    for rel, data in (prepared.environment or {}).items():
        files[f"environment/{rel}"] = data
    entry = {"case_id": case_id, "task": f"tasks/{case_id}", "name": name, "kind": case["kind"],
             "behavior": expected["behavior"], "behavior_unchecked": expected["behavior_unchecked"],
             "domain": case.get("domain"), "persona": case.get("persona"),
             "job": case.get("job"), "cluster": case.get("cluster_id"), "label_origin": case.get("label_origin"),
             "gating": list(verdict.report["gating"]), "unscored": unscored, "lists": sorted(expected["lists"]),
             "diagnostic": ["evidence_required_read"] if expected["evidence_read"] and expected["evidence"]["required"]
             else [],
             "documents": [{"corpus_id": document.get("corpus_id"), "name": document.get("name"),
                            "role": document.get("role")} for document in case.get("documents") or []]}
    return files, entry


def write(cases: Sequence[Mapping], source: Release, options: HarborOptions | Prepared) -> tuple[dict[str, bytes], Counter, dict]:
    """(files, skipped, record): harbor/<name>/suite.json and tasks/<case_id>/... of the split's qa cases; every other
    kind counted, and a qa case whose oracle fails its own verifier left out and counted. `record` is what the manifest
    keeps of the options and their inputs."""
    prepared = options if isinstance(options, Prepared) else prepare(options)
    name = prepared.options.name
    prefix = f"harbor/{name}: "
    skipped: Counter = Counter()
    qa = []
    for case in cases:
        if case["kind"] == "qa":
            qa.append(case)
        else:
            skipped[f"{prefix}{case['kind']} cases"] += 1
    if not qa:
        raise Refusal("bad-input", name="--format harbor", problem=f"{source.split} holds no qa case to export: v1 makes Harbor tasks of qa cases only")
    ctx = _Context(source, slug(source.label) or "set", prepared, Path(verifier.__file__).read_bytes())
    files: dict[str, bytes] = {}
    entries, left_out = [], []
    for case in qa:
        task, entry = _task(case, ctx=ctx)
        if task is None:
            left_out.append(entry)
            continue
        entries.append(entry)
        files.update({f"harbor/{name}/tasks/{case['case_id']}/{rel}": data for rel, data in task.items()})
    if not entries:
        raise Refusal("bad-input", name="--format harbor", problem="every qa case was left out, each because its reference answer fails its own "
                                      f"checks ({left_out[0]['case_id']}: {left_out[0]['why']}): fix the cases, or the checks")
    unscored = sum(len(entry["unscored"]) for entry in entries)
    skipped.update({f"{prefix}typed checks not scored": unscored} if unscored else {})
    skipped.update({f"{prefix}qa cases left out": len(left_out)} if left_out else {})
    order = [f"{prefix}conversation cases", f"{prefix}retrieval cases", f"{prefix}typed checks not scored",
             f"{prefix}qa cases left out"]
    skipped = Counter({key: skipped[key] for key in [*order, *sorted(set(skipped) - set(order))] if key in skipped})
    shipped, controls = controls_files(source, name, qa)
    files.update(shipped)
    cited = {name: list(source.lists[name]) for name in sorted({name for entry in entries for name in entry["lists"]})}
    record = {"options": prepared.record, "inputs": prepared.inputs_with(cited), "tasks": len(entries),
              "left_out": left_out}
    suite = {"schema": SCHEMA, "name": name, "label": source.label, "release": source.version, "split": source.split,
             "content_sha": source.content_sha, "pack": dict(source.pack), "as_of": source.as_of, "engine": source.engine,
             "verifier": {"contract": verifier.CONTRACT, "version": verifier.VERIFIER_VERSION,
                          "sha256": hashlib.sha256(ctx.verify_source).hexdigest(), "image": VERIFIER_IMAGE},
             "options": prepared.record, "controls": controls, "cases": entries, "left_out": left_out,
             "skipped": {key[len(prefix):]: n for key, n in skipped.items()}}
    files[f"harbor/{name}/suite.json"] = dumps_json(suite)
    return files, skipped, record
