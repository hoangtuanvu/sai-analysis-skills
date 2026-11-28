"""Field-aware masking of a Langfuse trace body, for the input `compass-input` writes for NeMo Compass.

Compass sends trace content to its configured model and redacts nothing itself, so the content is masked here, by the egress
layer's finder (egress.py: addresses, phone, ID, tax, account and card numbers, credentials, licence plates, passport
numbers, network addresses, media, the names a person listed and the ids a trace carries, in the forms people write them),
and by the key of a field: a value beside a key that names personal data (`customer_name`, `address`, `dob`, `phone`,
`cccd`) is masked whatever it looks like (`<name>`, `<pii>`), and so is the name of a field the export does not define.
Masking the whole body with `privacy.mask_value` breaks the input four ways (spike S1): a float with 9 to 12 fractional
digits becomes a string; session ids that differ only by a phone-shaped number become one id, so Compass merges the
sessions; an input stored as a JSON string with a credential in it stops being JSON, so its tool definitions are lost; and
the `<number>` tokens in tool arguments match Compass's placeholder rule, so a failed call raises a false finding. So the
masker reads the body by its fields:

Left as they are: the type, level and times of an observation (where they are a plain word and a time, not personal data
written in their place), every number that is a measure (token counts, costs, latencies, model parameters, usage, and any
integer beside a key that names a time, a size, a count or a cost), a message's role, a tool call's id and name, a tool
message's tool_call_id, a tool definition's names, types, properties, required and enum, a score's name and value. Even
these are read for what a person listed and for the shapes of personal data (an id with a phone number in it, a name under
`role`), which are replaced in place.

Masked as text (`<email>`, `<phone>`, `<number>`, `<secret>`, `<name>`): a message's content, a tool's output,
statusMessage, the strings of metadata, a tool's description, a score's comment and anything the engine doesn't know the
field of. A string that is a JSON object or list is decoded, to any depth up to a limit, its strings are masked, and it is
written back as JSON; one with nothing to mask keeps its exact bytes.

Masked with a pseudonym, `<kind>-<letters>`, which no placeholder rule reads as a placeholder and no detector reads as a
number: the values found in a tool's arguments, the keys of a mapping, and the default, enum and examples of a tool's
schema. One value gets one token and distinct values get distinct tokens, so calls stay distinguishable and an identifier
stays grounded. An integer of nine digits or more (a phone number, an ID, an account) that is not a measure becomes an
integer of eight digits, so a schema that says `integer` still fits.

Pseudonymized whole, and wherever they recur: a trace's sessionId and userId (at the trace, observation and score level, in
metadata under any of the keys clients use, in modelParameters.user), as the pseudonym of the id; the same pseudonym stands
for the id in message text, tags and names. The pseudonym is a keyed digest (HMAC-SHA-256, a key made for the bundle and
never stored), the same for the same input within the bundle, different for different inputs, always a string. An empty or
missing sessionId stays so: Compass reads a trace without a session as a conversation of its own.

Media (a data URI, a base64 payload under file_data, input_audio.data, b64_json…) is replaced by a placeholder that carries
its sha256 and length; a file's name by a pseudonym that keeps its extension; htmlPath, which holds the Langfuse project id
and Compass doesn't read, is emptied. A private key whose lines are spread over the strings of one value is hidden string by
string.

A string longer than MAX_STRING characters is withheld whole: replaced by a placeholder that carries its length and sha256
(counted under `cleared`, as text.withheld). Every pattern the finder uses is bounded, so its time grows with a string's
length and not with its square, but what cannot be read in bounded time cannot be vouched for, and a string that long is
not one a person wrote.

The names a person listed are masked as whole-word phrases, in any case, with or without accents, as handles and
percent-encoded (egress.NameMatcher), wherever a string is: in text, in tags and names, in the keys of a mapping, in the
values of a tool's schema, in modelParameters."""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

from .credentials import OWN_TOKEN, code_label, glued_password, has_command, label_strength
from .personal import personal_key
from .egress import (
    Listed,
    detect,
    media_placeholder,
    numeric_key,
    secret_by_key,
    sensitive_key,
    split_pem_places,
)
from .load import TIMESTAMP
from .privacy import CARRIED, TOKENS, hidden_by_the_dump

KINDS = ("email", "phone", "long_number", "secret", "name", "id", "media", "pii")   # what a masking count is of
PREFIX = {"email": "email", "phone": "phone", "long_number": "number", "secret": "secret", "name": "name",
          "session": "session", "user": "user", "pii": "pii"}
COUNTED_AS = {"session": "id", "user": "id"}
TEXT = {**TOKENS, "name": "<name>", "pii": "<pii>"}
TRACE_FIELDS = frozenset({"id", "name", "timestamp", "input", "output", "metadata", "tags", "public", "environment",
                          "release", "version", "userId", "sessionId", "htmlPath", "scores", "observations", "latency",
                          "totalCost", "externalId", "bookmarked", "projectId", "createdAt", "updatedAt"})
OBSERVATION_FIELDS = frozenset({
    "id", "traceId", "type", "name", "startTime", "endTime", "completionStartTime", "model", "modelParameters", "input",
    "output", "version", "metadata", "usage", "usageDetails", "costDetails", "level", "statusMessage", "parentObservationId",
    "promptId", "promptName", "promptVersion", "modelId", "inputPrice", "outputPrice", "totalPrice", "calculatedInputCost",
    "calculatedOutputCost", "calculatedTotalCost", "latency", "timeToFirstToken", "unit", "environment", "projectId",
    "createdAt", "updatedAt", "promptTokens", "completionTokens", "totalTokens", "providedModelName", "userId", "sessionId"})
SCORE_FIELDS = frozenset({"id", "traceId", "observationId", "name", "value", "stringValue", "dataType", "source",
                          "comment", "configId", "queueId", "authorUserId", "userId", "sessionId", "timestamp", "createdAt",
                          "updatedAt", "environment", "metadata", "projectId"})
DIGITS = 12                      # letters of a pseudonym, lengthened only where two inputs would share one
MAX_LETTERS = 54                 # what a 256-bit digest holds in base 26
MAX_DEPTH = 200                  # a value nested deeper than this is refused, never half masked
MAX_STRING = 2_000_000           # characters: a longer string is withheld whole (below), never read
JSON_LEVELS = 64                 # JSON strings inside JSON strings that are decoded; beyond it a trace is refused
LONG_INT = 9                     # an integer of this many digits or more is read as an ID or a phone number
PSEUDO_INT = range(10_000_000, 100_000_000)       # eight digits: below what any detector reads as a number
MEMO_CHARS = 40_000_000          # characters of texts the masker remembers (a prompt that every call repeats is read once)

# Keys whose string value is structure, kept as it is (but read for what a person listed and for shapes of personal data).
STRUCTURE_STRINGS = frozenset({"role", "type", "tool_call_id", "tool_use_id"})
CALLS = frozenset({"tool_calls", "toolCalls"})
FUNCTIONS = frozenset({"function", "function_call", "functionCall"})
ARGUMENTS = frozenset({"arguments", "args"})
PROSE = frozenset({"description", "title"})                     # a tool schema's text: masked as text
SCHEMA_WORDS = frozenset({"type", "name", "format", "pattern", "kind", "server", "id", "dataType", "$ref", "$schema",
                          "$id", "contentEncoding", "contentMediaType"})     # a schema's own strings: kept as they are
SCHEMA_LISTS = frozenset({"required", "type"})                   # lists of its own words (names of properties, types)
VALUES = frozenset({"default", "const", "example", "examples", "enum"})   # a tool schema's values: masked like arguments
SESSION_KEYS = frozenset({"sessionid", "langfusesessionid"})      # a key's letters alone (session.id, session_id, sessionId)
USER_KEYS = frozenset({"userid", "langfuseuserid", "enduserid"})
SESSION_PARENTS = frozenset({"session", "langfusesession"})        # {"session": {"id": ...}}, as OTel clients write it
USER_PARENTS = frozenset({"user", "enduser", "langfuseuser"})
MEDIA_KEYS = frozenset({"file_data", "b64_json", "base64", "image_base64", "audio_base64"})
MEDIA_SIBLINGS = frozenset({"format", "media_type", "mime_type", "mimetype"})
FILENAME_KEYS = frozenset({"filename", "file_name"})
PAIR_NAMES = frozenset({"name", "key", "field", "variable", "env", "header", "label", "param", "parameter", "id",
                        "property", "attribute", "k", "setting", "option"})       # {"Name": "API_KEY", "Value": "…"}
PAIR_VALUES = frozenset({"value", "val", "v", "stringvalue", "string_value", "content", "data", "text"})   # in any case
BASE64 = re.compile(r"[A-Za-z0-9+/=_\-\s]{16,}")
EXTENSION = re.compile(r"\.[A-Za-z0-9]{1,6}$")

TIME_KEYS = frozenset({"startTime", "endTime", "completionStartTime", "timestamp", "createdAt", "updatedAt"})
ENUM_KEYS = frozenset({"type", "level", "dataType", "source"})
ENUM = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,39}")             # a type or a level: one plain word
OBSERVATION_STRUCTURE = frozenset({
    "id", "traceId", "parentObservationId", "name", "model", "modelId", "environment", "version", "promptId",
    "promptName", "promptVersion", "unit", "usage", "usageDetails", "costDetails", "latency",
    "timeToFirstToken", "calculatedInputCost", "calculatedOutputCost", "calculatedTotalCost", "inputPrice",
    "outputPrice", "totalPrice", "promptTokens", "completionTokens", "totalTokens"})
TRACE_STRUCTURE = frozenset({"id", "name", "release", "version", "environment", "tags", "latency", "totalCost"})
SCORE_STRUCTURE = frozenset({"id", "traceId", "observationId", "configId", "queueId", "name", "dataType", "source",
                             "environment"})
SCORE_TEXT = frozenset({"comment", "stringValue"})

_TOO_DEEP = f"a value is nested more than {MAX_DEPTH} levels deep, so it can't be masked safely: leave that trace out"
_TOO_DEEP_JSON = (f"JSON strings are nested in JSON strings more than {JSON_LEVELS} levels deep, so what is in the "
                  "innermost can't be masked safely: leave that trace out")


def _container(text: str) -> Any:
    """What a string holds as JSON: its object or list, or the string a JSON string literal (a string that was JSON-encoded
    again) holds; None where it holds anything else, or isn't JSON."""
    first = text.lstrip()[:1]
    if first not in ("{", "[", '"'):
        return None
    try:
        parsed = json.loads(text, parse_constant=_no_constant)
    except (ValueError, RecursionError):
        return None
    return parsed if isinstance(parsed, dict | list | str) else None


def _no_constant(name: str):
    raise ValueError(f"{name} isn't JSON")


def _has_begin(value: Any) -> bool:
    """Whether any string or key of a JSON value starts a PEM block: the cheap test before the costly one."""
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            if "-----BEGIN" in item:
                return True
        elif isinstance(item, dict):
            for key, child in item.items():
                if "-----BEGIN" in key:
                    return True
                stack.append(child)
        elif isinstance(item, list):
            stack.extend(item)
    return False


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _letters(digest: bytes) -> str:
    """A digest as lower-case letters (base 26): a pseudonym has no digit for a detector to read as a number."""
    number, out = int.from_bytes(digest, "big"), []
    for _ in range(MAX_LETTERS):
        number, rest = divmod(number, 26)
        out.append(chr(97 + rest))
    return "".join(out)


def _deep(depth: int) -> None:
    if depth > MAX_DEPTH:
        raise ValueError(_TOO_DEEP)


def _id_family(key: str) -> str | None:
    """"session" or "user" where a metadata key names one (session.id, langfuse_user_id, enduser.id…), by its letters."""
    letters = re.sub(r"[^a-z]", "", key.lower())
    if letters in SESSION_KEYS:
        return "session"
    return "user" if letters in USER_KEYS else None


def _label_item(item: str) -> bool:
    """Whether a string in a list is a label that says credential: one or two words, so that a sentence that talks about a
    password is not one."""
    if item.startswith("<") and item.endswith(">") or OWN_TOKEN.fullmatch(item):
        return False                                                      # what the masker wrote is not a label
    return len(item) <= 40 and item.count(" ") <= 1 and bool(label_strength(item) or code_label(item))


def _header_row(items: list) -> dict[int, str]:
    """The labelled columns of a table whose first row holds labels (["username", "password"]): {column: label}."""
    if len(items) < 2 or not all(isinstance(row, list) for row in items[:3]):
        return {}
    first = items[0]
    return {c: cell for c, cell in enumerate(first) if isinstance(cell, str) and _label_item(cell)}


def _id_parent(key: str) -> str | None:
    """"session" or "user" where a metadata key names the object that holds one under `id` (`{"user": {"id": ...}}`)."""
    letters = re.sub(r"[^a-z]", "", key.lower())
    if letters in SESSION_PARENTS:
        return "session"
    return "user" if letters in USER_PARENTS else None


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _uncovered(text: str, found: list) -> str:
    """`text` with everything `found` cut out: what masking it by its shapes would leave."""
    out, cursor = [], 0
    for span in found:
        out.append(text[cursor:span.start])
        cursor = span.end
    out.append(text[cursor:])
    return "".join(out)


class Masker:
    """Masks the traces of one bundle, and counts what it did: `masked` (replacements by kind) and `ids()` (distinct ids
    pseudonymized). One masker serves every trace of a bundle, so one value is one token across all of them.

    `key` is the HMAC key of the pseudonyms: a random one unless a test gives it. `digits` is the number of letters of a
    pseudonym, lengthened for the later of two inputs whose letters agree. `hide` lists the names to mask. `memo_chars`
    bounds what the masker remembers of the texts it has read, in characters: past it a text is read again, with the same
    result. `learn` each trace before masking any: an id found in one is looked for in the text of all."""

    def __init__(self, key: bytes | None = None, hide: Sequence[str] = (), digits: int = DIGITS,
                 memo_chars: int = MEMO_CHARS) -> None:
        self._hmac = os.urandom(32) if key is None else key
        self._listed = Listed(hide)
        self._digits = min(max(1, digits), MAX_LETTERS)
        self.masked: Counter[str] = Counter({kind: 0 for kind in KINDS})
        self.cleared: Counter[str] = Counter()
        self._ids: dict[str, set[str]] = {"session": set(), "user": set(), "id": set()}
        self._issued: dict[tuple[str, str], str] = {}
        self._owners: dict[str, tuple[str, str]] = {}
        self._ints: dict[int, int] = {}
        self._int_owners: dict[int, int] = {}
        self._memo: dict[tuple[str, bool], tuple[str, tuple[tuple[str, int], ...]]] = {}
        self._read: dict[tuple[str, str | None], bool] = {}
        self._cap = memo_chars
        self._held = 0                                     # characters of texts remembered, of all the memos
        self._level = 0                                    # how many JSON strings deep the walk is

    # ---- public --------------------------------------------------------------------------------------------------

    def ids(self) -> dict[str, int]:
        """How many distinct session ids, user ids and other ids were pseudonymized."""
        return {kind: len(values) for kind, values in self._ids.items()}

    def remembered(self) -> int:
        """How many characters of texts the masker holds (at most `memo_chars`)."""
        return self._held

    def text(self, text: str) -> str:
        """A text, masked as the egress layer finds it (`<email>`, `<name>`…)."""
        return self._text(text, pseudo=False)

    def content(self, value: Any) -> Any:
        """A JSON value of content (what people and tools wrote): masked as text, whatever its shape."""
        return self._walk(value, "text", None)

    def learn(self, raw: dict) -> None:
        """Takes the ids a trace carries (its sessionId and userId, those of its observations and scores, those clients
        copy into metadata or modelParameters) as ids to look for in every text from here on."""
        found: list[tuple[str, str]] = []

        def see(kind: str, value: Any) -> None:
            if isinstance(value, str) and value.strip():
                found.append((kind, value))

        def walk(value: Any) -> None:
            stack = [value]
            while stack:
                item = stack.pop()
                if isinstance(item, dict):
                    for key, child in item.items():
                        kind = _id_family(key) if isinstance(key, str) else None
                        parent = _id_parent(key) if isinstance(key, str) else None
                        if kind is not None:
                            see(kind, child)
                        elif parent is not None and isinstance(child, dict):
                            see(parent, child.get("id"))
                        if kind is None and isinstance(child, dict | list):
                            stack.append(child)
                elif isinstance(item, list):
                    stack.extend(child for child in item if isinstance(child, dict | list))

        see("session", raw.get("sessionId"))
        see("user", raw.get("userId"))
        walk(raw.get("metadata"))
        for obs in raw.get("observations") or []:
            if isinstance(obs, dict):
                see("session", obs.get("sessionId"))
                see("user", obs.get("userId"))
                walk(obs.get("metadata"))
                parameters = obs.get("modelParameters")
                walk(parameters)
                if isinstance(parameters, dict):
                    see("user", parameters.get("user"))
        for score in raw.get("scores") or []:
            if isinstance(score, dict):
                see("session", score.get("sessionId"))
                see("user", score.get("userId"))
                see("user", score.get("authorUserId"))
                walk(score.get("metadata"))
        if any([self._listed.add_id(kind, value) for kind, value in found]):
            self._memo.clear()
            self._read.clear()
            self._held = 0

    def trace(self, raw: dict) -> dict:
        """One trace body, masked by its fields; `raw` is not changed."""
        try:
            self.learn(raw)
            return {self._field(key, TRACE_FIELDS): self._trace_field(key, value) for key, value in raw.items()}
        except RecursionError:
            raise ValueError(_TOO_DEEP) from None

    # ---- pseudonyms ----------------------------------------------------------------------------------------------

    def _pseudo(self, kind: str, value: str) -> str:
        """`<kind>-<letters>` for a value: keyed, the same for the same value, and not the same as any other value's."""
        known = self._issued.get((kind, value))
        if known is not None:
            return known
        digest = hmac.new(self._hmac, f"{kind}\0{value}".encode("utf-8", "surrogatepass"), hashlib.sha256).digest()
        letters = _letters(digest)
        size = self._digits
        while True:
            token = f"{kind}-{letters[:size]}"
            owner = self._owners.get(token)
            if owner is None or owner == (kind, value):
                break
            if size >= len(letters):                       # two values with one SHA-256: cannot happen
                raise RuntimeError("pseudonym digest exhausted")
            size += 1
        self._issued[(kind, value)] = token
        self._owners[token] = (kind, value)
        return token

    def _pseudo_int(self, number: int | float) -> int:
        """An integer of eight digits for a long one: keyed, the same for the same number, never shared, the sign kept."""
        known = self._ints.get(number)
        if known is not None:
            return known
        low, span = PSEUDO_INT.start, len(PSEUDO_INT)
        attempt = 0
        while True:
            digest = hmac.new(self._hmac, f"int\0{abs(number)}\0{attempt}".encode(), hashlib.sha256).digest()
            candidate = low + int.from_bytes(digest[:8], "big") % span
            if number < 0:
                candidate = -candidate
            if candidate not in self._int_owners:
                break
            attempt += 1
        self._ints[number] = candidate
        self._int_owners[candidate] = number
        return candidate

    def session(self, value: Any) -> Any:
        """A sessionId as its pseudonym; an empty or missing one as it is (a trace without a session stands alone)."""
        if value is None or value == "":
            return value
        raw = value if isinstance(value, str) else str(value)
        self._ids["session"].add(raw)
        return self._pseudo("session", raw)

    def user(self, value: Any) -> Any:
        if value is None or value == "":
            return value
        raw = value if isinstance(value, str) else str(value)
        self._ids["user"].add(raw)
        return self._pseudo("user", raw)

    # ---- text ----------------------------------------------------------------------------------------------------

    def _token(self, kind: str, value: str, pseudo: bool) -> str:
        if kind == "media":
            return media_placeholder(value)
        if kind in ("session", "user"):
            return self._pseudo(kind, value)
        return self._pseudo(PREFIX[kind], value) if pseudo else TEXT[kind]

    def _text(self, text: str, *, pseudo: bool) -> str:
        """The personal data, credentials, media, names and ids in a text replaced by `<kind>` tokens or, when `pseudo`, by
        pseudonyms. Remembered, so that a prompt every call repeats is read once, and counted every time."""
        if not text:
            return text
        if len(text) > MAX_STRING:
            return self._withheld(text)
        memo = self._memo.get((text, pseudo))
        if memo is None:
            memo = self._mask(text, pseudo)
            self._remember(self._memo, (text, pseudo), memo)
        out, counts = memo
        for kind, n in counts:
            self.masked[kind] += n
        return out

    def _withheld(self, text: str) -> str:
        """A string over the cap, as a placeholder that carries its length and sha256: nothing of it is read or kept."""
        self.cleared["text.withheld"] += 1
        return media_placeholder(text)

    def _mask(self, text: str, pseudo: bool) -> tuple[str, tuple[tuple[str, int], ...]]:
        spans = detect(text, self._listed)
        if not spans:
            return text, ()
        out, cursor, counts = [], 0, Counter()
        for span in spans:
            out += [text[cursor:span.start], self._token(span.kind, span.value, pseudo)]
            counts[COUNTED_AS.get(span.kind, span.kind)] += 1
            cursor = span.end
        out.append(text[cursor:])
        return "".join(out), tuple(counts.items())

    def _remember(self, memo: dict, key: Any, value: Any) -> None:
        """Keeps `value` under `key` while the masker holds fewer than `memo_chars` characters of texts."""
        size = len(key[0] if isinstance(key, tuple) else key)
        if self._held + size <= self._cap:
            memo[key] = value
            self._held += size

    def _secret(self, text: str, style: str) -> str:
        self.masked["secret"] += 1
        return self._token("secret", text, style == "args")

    def kept(self, text: str) -> str:
        """A string that is structure (an id, a name, a model): as it is, unless a shape of personal data, a credential, a
        listed name or an id is in it (a phone number in an id, a name under `role`), which is replaced in place by a
        pseudonym, the same everywhere the string is used."""
        out = self._text(text, pseudo=True)
        if out != text:
            self._ids["id"].add(text)
        return out

    def _untouched(self, key: str, value: Any) -> bool:
        """Whether a field is left as it is: a time that matches the forms an export writes (a nanosecond time with an offset
        holds nine digits an ID-number pattern would read), a type or a level that is one plain word and nothing found in
        it. Anything else in those fields is content."""
        if not isinstance(value, str):
            return False
        if key in TIME_KEYS:
            return TIMESTAMP.fullmatch(value) is not None
        return key in ENUM_KEYS and ENUM.fullmatch(value) is not None and not detect(value, self._listed)

    def _structure(self, value: Any, depth: int = 0, key: str | None = None) -> Any:
        """A field of numbers and names (usage, costs): its numbers as they are unless one is a phone number or an ID of nine
        digits or more beside a key that is no measure, its strings kept."""
        if isinstance(value, str):
            return self.kept(value)
        if isinstance(value, dict):
            _deep(depth)
            return {self.kept(k): self._structure(item, depth + 1, k) for k, item in value.items()}
        if isinstance(value, list):
            _deep(depth)
            return [self._structure(item, depth + 1, key) for item in value]
        return self._number(value, key)

    def _parameters(self, value: Any, depth: int = 0, key: str | None = None) -> Any:
        """modelParameters: numbers as they are, strings kept; the end user it names (`user`, or an id key a client adds) as
        the pseudonym of the user."""
        if isinstance(value, dict):
            _deep(depth)
            out = {}
            for key, item in value.items():
                kind = "user" if key == "user" else _id_family(key) if isinstance(key, str) else None
                if kind is not None and isinstance(item, str):
                    out[self.kept(key)] = self.session(item) if kind == "session" else self.user(item)
                else:
                    out[self.kept(key)] = self._parameters(item, depth + 1, key)
            return out
        if isinstance(value, list):
            _deep(depth)
            return [self._parameters(item, depth + 1, key) for item in value]
        return self.kept(value) if isinstance(value, str) else self._number(value, key)

    # ---- content -------------------------------------------------------------------------------------------------

    def _string(self, text: str, style: str, key: str | None, depth: int) -> str:
        """A string of content: whole as a secret where the dump `show` prints reads it as one beside its key, or its key
        says credential; written back as JSON, masked, where it is a JSON object or list (to any depth up to a limit); else
        masked as text (a pseudonym in arguments)."""
        if len(text) > MAX_STRING:
            return self._withheld(text)
        if self._credential(text, key):
            return self._secret(text, style)
        parsed = _container(text)
        if parsed is not None:
            if self._level >= JSON_LEVELS:
                raise ValueError(_TOO_DEEP_JSON)
            self._level += 1
            try:
                if isinstance(parsed, str):                # JSON-encoded again: the string it holds is read in its turn
                    inner = self._string(parsed, style, key, depth + 1)
                else:
                    inner = self._value(self._root(parsed, style), style, depth + 1, None)
            finally:
                self._level -= 1
            return text if inner == parsed else _dumps(inner)
        return self._text(text, pseudo=style == "args")

    def _root(self, value: Any, style: str) -> Any:
        """A value of content as the walk starts on it: where a private key is split across its strings (its BEGIN line
        in one, its END line in another), every string the block touches is hidden whole, keys too; the rest is as it was."""
        if isinstance(value, dict | list) and _has_begin(value):
            places = split_pem_places(value)
            if places:
                return self._hide_places(value, places, style, ())
        return value

    def _hide_places(self, value: Any, places: set, style: str, at: tuple) -> Any:
        if isinstance(value, str):
            return self._secret(value, style) if (at, "value") in places else value
        if isinstance(value, dict):
            out = {}
            for i, (key, item) in enumerate(value.items()):
                name = self._secret(key, "args") if ((*at, i), "key") in places else key
                out[name] = self._hide_places(item, places, style, (*at, i))
            return out
        if isinstance(value, list):
            return [self._hide_places(item, places, style, (*at, i)) for i, item in enumerate(value)]
        return value

    def _walk(self, value: Any, style: str, key: str | None) -> Any:
        """The start of the walk on a field's content."""
        return self._value(self._root(value, style), style, 0, key)

    def _credential(self, text: str, key: str | None) -> bool:
        """Whether this string is a credential beside its key (or alone, where it has none: an item of a list): as the dump
        `show` prints it reads one (`--password='abc` completed by the closing quote), or the key's words say credential
        (egress.sensitive_key) and the value is one by its length and shape. Remembered."""
        if len(text) < (3 if key and sensitive_key(key) == "strong" else 4 if key and code_label(key) else 6):
            return False                                   # no credential beside this key is shorter
        known = self._read.get((text, key))
        if known is None:
            known = hidden_by_the_dump(text, key) or secret_by_key(text, key)
            self._remember(self._read, (text, key), known)
        return known

    def _number(self, value: Any, key: str | None) -> Any:
        """A number in a field that keeps its numbers: an integer or a whole float of nine digits or more is read as a phone
        number or an ID unless its key names a measure."""
        if isinstance(value, bool) or value is None:
            return value
        if isinstance(value, int):
            return self._int(value, key)
        return self._float(value, key) if isinstance(value, float) else value

    def _float(self, number: float, key: str | None) -> Any:
        """A whole float of 10**8 or more (`912345678.0`, `8.49e10`), beside a key that is no measure: an integer of eight
        digits, as a long integer is. A whole float that large is a count or a time, or a phone number written by a program
        that writes every number as a float; one with a fraction (`1234567890.5`) is a measure."""
        if math.isfinite(number) and number.is_integer() and 1e8 <= abs(number) < 1e25 and not numeric_key(key):
            self.masked["long_number"] += 1
            return self._pseudo_int(int(number))
        return number

    def _int(self, number: int, key: str | None) -> int:
        """An integer of nine digits or more, which is a phone number, an ID or an account unless the key says it is a
        measure (a time, a size, a count, a cost), as an integer of eight digits."""
        if len(str(abs(number))) >= LONG_INT and not numeric_key(key):
            self.masked["long_number"] += 1
            return self._pseudo_int(number)
        return number

    def _value(self, value: Any, style: str, depth: int, key: str | None, carry: str | None = None) -> Any:
        """Content in `style` ("text": `<kind>` tokens; "args": pseudonyms), by its shape. `key` is the mapping key the value
        sits under, and `carry` the credential whose schema values it is one of (privacy.CARRIED)."""
        if isinstance(value, str):
            return self._string(value, style, key, depth)
        if isinstance(value, bool) or value is None:
            return value
        if isinstance(value, int):
            return self._int(value, key)
        if isinstance(value, float):
            return self._float(value, key)
        if isinstance(value, list):
            return self._list(value, style, depth, key, carry)
        if isinstance(value, dict):
            _deep(depth)
            return self._mapping(value, style, depth + 1, None if carry else key)
        return value

    def _list(self, items: list, style: str, depth: int, key: str | None, carry: str | None) -> list:
        """A list of content. The item after one that is a label that says credential is its value (a header pair
        ["x-api-key", v], an argv ["--password", v]); a `-pX` after a command that takes one is a password glued to its flag;
        and under a header row of labels (["username", "password"]) the cells of the labelled column are its values."""
        _deep(depth)
        beside = carry or (key if key and sensitive_key(key) else None)         # the items of a list of tokens
        glued = has_command(items)
        header = _header_row(items)
        out: list = []
        label: str | None = None
        for position, item in enumerate(items):
            if label is not None and item is not None and not isinstance(item, bool):
                out.append(self._owed(item, label, style, depth + 1))
            elif glued and isinstance(item, str) and glued_password(item):
                out.append(item[:2] + self._secret(item[2:], style))
            elif header and position > 0 and isinstance(item, list):
                out.append([self._owed(cell, header[c], style, depth + 2) if c in header and cell is not None
                            and not isinstance(cell, bool) else self._value(cell, style, depth + 2, beside, carry)
                            for c, cell in enumerate(item)])
            else:
                out.append(self._value(item, style, depth + 1, beside, carry))
            label = item if isinstance(item, str) and _label_item(item) else None
        return out

    def _owed(self, item: Any, label: str, style: str, depth: int) -> Any:
        """A value that stands beside a label that says credential: a string by what the label says (`password`: any;
        `token`: one that looks like one), a mapping or a list (an OpenTelemetry {"stringValue": v}) all of it."""
        if isinstance(item, str):
            return self._string(item, style, label, depth)
        if isinstance(item, dict | list):
            return self._secret_tree(item, style, depth)
        return item

    def _personal(self, item: Any, kind: str, style: str, depth: int = 0) -> Any:
        """A value beside a key that names personal data (`customer_name`, `address`, `dob`): every string and number in it,
        whatever its shape, as a token (`<name>`, `<pii>`) or a pseudonym in arguments, so that two calls stay two. A string
        the shapes read whole (a phone number under `phone`) is masked as what it is."""
        _deep(depth)
        if isinstance(item, str):
            if not item.strip():
                return item
            if len(item) <= MAX_STRING and not any(ch.isalnum() for ch in _uncovered(item, detect(item, self._listed))):
                return self._text(item, pseudo=style == "args")        # the shapes read all of it: a phone number is a phone
            self.masked[kind] += 1
            return self._pseudo(PREFIX[kind], item) if style == "args" else TEXT[kind]
        if isinstance(item, dict):
            return {key: self._personal(value, kind, style, depth + 1) for key, value in item.items()}
        if isinstance(item, list):
            return [self._personal(value, kind, style, depth + 1) for value in item]
        if _is_number(item) and (not isinstance(item, float) or math.isfinite(item)):
            self.masked[kind] += 1
            return self._pseudo_int(item)             # `"dob": 19900515` has eight digits: below what a text is read for
        return item

    def _secret_tree(self, value: Any, style: str, depth: int = 0) -> Any:
        """Every string in a value, hidden whole (keys stay): what sits beside a label that says credential."""
        _deep(depth)
        if isinstance(value, str):
            return self._secret(value, style) if value else value
        if isinstance(value, dict):
            return {key: self._secret_tree(item, style, depth + 1) for key, item in value.items()}
        if isinstance(value, list):
            return [self._secret_tree(item, style, depth + 1) for item in value]
        return value

    def _key(self, key: str, style: str) -> str:
        """A mapping's key: a pseudonym where a name, an id or personal data is in it, or it reads as a credential
        (`password='abc`), never a `<kind>` token, which two keys could share."""
        if self._credential(key, None):
            return self._secret(key, "args")
        return self._text(key, pseudo=True)

    def _mapping(self, mapping: dict, style: str, depth: int, owner: str | None = None) -> dict:
        """A mapping of content. Under a key that names a credential (`owner`), its schema's default, const, enum and
        examples are credentials too, as the engine's `show` reads them (privacy.CARRIED); a pair like
        {"name": "API_KEY", "value": "…"} is a value beside a credential's name."""
        kind = mapping.get("type") if isinstance(mapping.get("type"), str) else None
        under = owner if owner is not None and sensitive_key(owner) else None
        partner = next((item for name, item in mapping.items() if isinstance(name, str) and name.lower() in PAIR_NAMES
                        and isinstance(item, str) and (sensitive_key(item) or code_label(item))), None)
        media = any(name in mapping for name in MEDIA_SIBLINGS) or mapping.get("type") == "base64"
        out: dict = {}
        for key, item in mapping.items():
            name = self._key(key, style)
            if name in out:                                # two keys that came out alike keep their values apart
                count = 2
                while f"{name} ({count})" in out:
                    count += 1
                name = f"{name} ({count})"
            kind = personal_key(key, mapping) if isinstance(key, str) else None
            if kind is not None and (isinstance(item, str | dict | list) or _is_number(item)):
                out[name] = self._personal(item, kind, style)
            elif isinstance(item, str) and (key in MEDIA_KEYS or (key == "data" and media)) and BASE64.fullmatch(item):
                self.masked["media"] += 1
                out[name] = media_placeholder(item)
            elif isinstance(item, str) and key in FILENAME_KEYS:
                out[name] = self._filename(item)
            elif partner is not None and isinstance(key, str) and key.lower() in PAIR_VALUES and item is not None:
                out[name] = self._owed(item, str(partner), style, depth)
            else:
                out[name] = self._entry(key, item, kind, style, depth, under if key in CARRIED else None)
        return out

    def _filename(self, name: str) -> str:
        """A file's name as a pseudonym that keeps its extension: a name can say whose document it is (cccd-front.jpg)."""
        found = EXTENSION.search(name)
        self.masked["id"] += 1
        self._ids["id"].add(name)
        return self._pseudo("file", name) + (found.group().lower() if found else "")

    def _entry(self, key: str, value: Any, kind: str | None, style: str, depth: int, carry: str | None = None) -> Any:
        if carry is not None:
            return self._value(value, style, depth, carry, carry)
        if isinstance(value, str) and (key in STRUCTURE_STRINGS or (kind == "tool_use" and key in ("id", "name"))):
            return self.kept(value)
        if key == "tools" and isinstance(value, list):
            return [self._tool(item, depth + 1) for item in value]
        if key in CALLS and isinstance(value, list):
            return [self._call(item, depth + 1) for item in value]
        if key in FUNCTIONS and isinstance(value, dict):
            return self._call(value, depth + 1)
        if kind == "tool_use" and key == "input":
            return self._value(value, "args", depth, None)
        return self._value(value, style, depth, key)

    def _call(self, call: Any, depth: int) -> Any:
        """A tool call (OpenAI's {id, type, function: {name, arguments}}, LangChain's {name, args, id}, Anthropic's
        tool_use): its id and name kept, its arguments masked as arguments."""
        _deep(depth)
        if not isinstance(call, dict):
            return self._value(call, "text", depth, None)
        out = {}
        for key, value in call.items():
            name = self._key(key, "args")
            if isinstance(value, str) and (key in ("id", "name") or key in STRUCTURE_STRINGS):
                out[name] = self.kept(value)
            elif key in ARGUMENTS:
                out[name] = self._value(value, "args", depth + 1, None)
            elif key in FUNCTIONS and isinstance(value, dict):
                out[name] = self._call(value, depth + 1)
            else:
                out[name] = self._value(value, "text", depth + 1, key)
        return out

    # ---- tool definitions ----------------------------------------------------------------------------------------

    def _tool(self, tool: Any, depth: int) -> Any:
        if isinstance(tool, str):
            parsed = _container(tool)
            if not isinstance(parsed, dict):
                return self._string(tool, "text", None, depth)
            out = self._schema(parsed, None, depth)
            return tool if out == parsed else _dumps(out)
        if isinstance(tool, dict):
            return self._schema(tool, None, depth)
        return self._value(tool, "text", depth, None)             # anything else in the list is content

    def _schema(self, node: dict, prop: str | None, depth: int) -> dict:
        """A tool definition, or a part of one: its names, types, properties, required and enum as they are (read for what a
        person listed), its numbers as they are, its description and title masked as text, its default, enum and examples
        masked as values (a credential-named property's are credentials)."""
        _deep(depth)
        out: dict = {}
        for key, value in node.items():
            name = self.kept(key)
            if isinstance(value, str):
                if key in PROSE:
                    out[name] = self._text(value, pseudo=False)
                elif key in SCHEMA_WORDS:
                    out[name] = self.kept(value)
                else:                                       # a value (default, enum…), or a field the engine doesn't know
                    out[name] = self._schema_value(value, prop if key in VALUES else key, depth + 1)
            elif isinstance(value, dict):
                if key == "properties":
                    out[name] = {self.kept(p): self._schema(s, p, depth + 2) if isinstance(s, dict)
                                 else self._schema_value(s, p, depth + 2) for p, s in value.items()}
                elif key in VALUES:
                    out[name] = self._schema_value(value, prop, depth + 1)
                else:
                    out[name] = self._schema(value, prop, depth + 1)
            elif isinstance(value, list):
                if key in SCHEMA_LISTS:
                    out[name] = [self.kept(item) if isinstance(item, str) else item for item in value]
                elif key in VALUES:
                    out[name] = self._schema_value(value, prop, depth + 1)
                else:
                    out[name] = [self._schema(item, prop, depth + 1) if isinstance(item, dict)
                                 else self._schema_value(item, key, depth + 1) for item in value]
            else:
                out[name] = value
        return out

    def _schema_value(self, value: Any, prop: str | None, depth: int) -> Any:
        """A value a schema carries (default, const, enum, examples): masked beside the name of its property, so that a
        credential-named property's values are hidden as credentials; numbers are the schema's own and stay."""
        _deep(depth)
        if isinstance(value, str):
            if prop is not None and self._credential(value, prop):
                return self._secret(value, "args")
            return self._text(value, pseudo=True)
        if isinstance(value, list):
            return [self._schema_value(item, prop, depth + 1) for item in value]
        if isinstance(value, dict):
            return {self.kept(key): self._schema_value(item, key, depth + 1) for key, item in value.items()}
        return value

    # ---- the fields of a trace -----------------------------------------------------------------------------------

    def _metadata(self, value: Any, depth: int, holds: str | None = None) -> Any:
        """Metadata: its strings masked as text, a session or a user a client copies into it (under any of the keys
        clients use, or as the `id` of an object called user or session: `holds` says which) as the pseudonym of the id, a
        long integer unless the key says it is a measure."""
        _deep(depth)
        if isinstance(value, dict):
            out = {}
            for key, item in value.items():
                name = self._key(key, "text")
                kind = _id_family(key) if isinstance(key, str) else None
                if holds is not None and key == "id" and isinstance(item, str):
                    kind = holds
                if isinstance(item, str) and kind is not None:
                    out[name] = self.session(item) if kind == "session" else self.user(item)
                elif (personal := personal_key(key, value) if isinstance(key, str) else None) \
                        and (isinstance(item, str | dict | list) or _is_number(item)):
                    out[name] = self._personal(item, personal, "text")
                elif isinstance(item, dict | list):
                    parent = _id_parent(key) if isinstance(key, str) and isinstance(item, dict) else None
                    out[name] = self._metadata(item, depth + 1, parent)
                else:
                    out[name] = self._value(item, "text", depth + 1, key)
            return out
        if isinstance(value, list):
            return [self._metadata(item, depth + 1) for item in value]
        return self._value(value, "text", depth, None)

    def _trace_field(self, key: str, value: Any) -> Any:
        if key == "observations" and isinstance(value, list):
            return [self.observation(item) for item in value]
        if key == "scores" and isinstance(value, list):
            return [self.score(item) for item in value]
        if key == "sessionId":
            return self.session(value)
        if key == "userId":
            return self.user(value)
        if key == "htmlPath":                               # the Langfuse project id is in it, and Compass doesn't read it
            if value:
                self.cleared["trace.htmlPath"] += 1
            return ""
        if key in ("input", "output"):
            return self._walk(value, "text", None)
        if key == "metadata":
            return self._metadata(self._root(value, "text"), 0)
        if self._untouched(key, value):
            return value
        if key in TRACE_STRUCTURE:
            return self._structure(value)
        return self._walk(value, "text", key)

    def _field(self, key: Any, known: frozenset) -> Any:
        """A field's name: as it is where Langfuse has such a field, masked as any key is where it does not (a client's own
        field may be called anything, an address among it)."""
        return key if not isinstance(key, str) or key in known else self._key(key, "text")

    def observation(self, observation: Any) -> Any:
        if not isinstance(observation, dict):
            return self._value(observation, "text", 0, None)
        tool = str(observation.get("type") or "").upper() == "TOOL"
        out = {}
        for key, value in observation.items():
            name = self._field(key, OBSERVATION_FIELDS)
            if self._untouched(key, value):
                out[name] = value
            elif key == "sessionId":
                out[name] = self.session(value)
            elif key == "userId":
                out[name] = self.user(value)
            elif key == "modelParameters":
                out[name] = self._parameters(value)
            elif key in OBSERVATION_STRUCTURE:
                out[name] = self._structure(value, 0, key)
            elif key == "input":
                out[name] = self._walk(value, "args" if tool else "text", None)
            elif key == "output":
                out[name] = self._walk(value, "text", None)
            elif key == "metadata":
                out[name] = self._metadata(self._root(value, "text"), 0)
            else:                                           # statusMessage, and any field the engine doesn't know
                out[name] = self._walk(value, "text", key)
        return out

    def score(self, score: Any) -> Any:
        if not isinstance(score, dict):
            return self._value(score, "text", 0, None)
        out = {}
        for key, value in score.items():
            name = self._field(key, SCORE_FIELDS)
            if self._untouched(key, value):
                out[name] = value
            elif key == "sessionId":
                out[name] = self.session(value)
            elif key in ("authorUserId", "userId"):
                out[name] = self.user(value)
            elif key in SCORE_STRUCTURE:
                out[name] = self._structure(value, 0, key)
            elif key in SCORE_TEXT:
                out[name] = self._walk(value, "text", None)
            elif key == "metadata":
                out[name] = self._metadata(self._root(value, "text"), 0)
            else:
                out[name] = self._walk(value, "text", key)
        return out
