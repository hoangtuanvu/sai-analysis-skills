"""Credentials found by what stands next to them: a label that says credential, and the value that follows it.

The first finder knew `key=value` and `"key": "value"` with a key that was one whole word of a list. A person, a log and a
config write a credential many other ways (the round-2 review planted 23 and 22 passed): a label and its value with only
a space or `is` between ("my password is X", "mật khẩu của tôi là X"); a command line (`mysql -pX`, `--password X`, `curl -u
user:X`, `sshpass -p X`); an XML element or an attribute pair; a SQL statement; a table or a CSV with the label in its
header; a URL's path or query; and short codes (an OTP, a PIN) that are credentials though they are short. Vendor tokens the
first list did not have, and a long random token with no label at all, are found by what they look like.

Everything here is a label and a value, and a label is a word, not a pattern: `label_strength` says whether a word labels a
credential, "strong" (a password, a secret: any value is one) or "weak" (a token, a key, a cookie, a session: a value is one
if it looks like one), by its words (pw, mk and creds as they are; PGPASSWORD, dbpass and matkhau by their endings), so that
`keyboard`, `monkey`, `author`, `tokenizer` and `compass` are not credentials. A sentence that only talks about credentials
(`the password policy requires...`) is left as it is: the value after a label must look like a credential (a digit, a symbol,
mixed case, or a length that no word has), and a function word never does.

Every scan is bounded (a word, a value, a window is read to a fixed number of characters), because a pattern that is not
takes time that grows with the square of a hostile string (the cap in compass_mask.py and test_compass_dos.py hold it).
This module imports nothing from the engine: egress.py takes its vocabulary and its scans from here."""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache

RUN = 512                        # characters read of one value, one word, one run
WORD = 40                        # characters of a label's word

# ---- what labels a credential -----------------------------------------------------------------------------------------

STRONG = frozenset({"password", "passwd", "pwd", "pw", "passcode", "passphrase", "passkey", "secret", "secrets",
                    "cred", "creds", "credential", "credentials", "mk", "matkhau"})
WEAK = frozenset({"pass", "token", "tokens", "key", "keys", "apikey", "auth", "authorization", "bearer", "cookie", "cookies",
                  "session", "sessionid", "sid", "jwt", "signature", "sig", "otp", "pin", "sas", "hmac", "cvv", "cvc"})
SECRET_KEYS = frozenset({"private", "secret", "signing", "encryption", "master"})      # beside "key": a secret key
CODES = frozenset({"otp", "pin", "cvv", "cvc", "passcode"})                  # short values are credentials beside these
CODE_BY = frozenset({"verification", "confirmation", "activation", "security", "sms", "2fa", "mfa", "login", "reset"})
STRONG_ENDS = ("password", "passwd", "passphrase", "passcode", "secret", "secrets", "creds", "credential", "credentials",
               "matkhau", "pwd", "secretkey", "privatekey", "signingkey")        # PGPASSWORD, mysqlpwd, clientsecret
SHORT_STRONG = frozenset({"dbpass", "dbpwd", "dbpw", "pgpass", "sqlpass", "ftppass", "smtppass", "ldappass", "rootpass"})
WEAK_ENDS = ("token", "tokens", "apikey", "accesskey", "authkey", "sessionid")                 # csrftoken, awsaccesskey
_WORDS = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")
_SEGMENTS = re.compile(r"[A-Za-z0-9]+")

_PLACEHOLDER = re.compile(
    r"(?is)<[^<>]{1,60}>|\{\{.*\}\}|\$\{.*\}|\$[A-Z_]+|%[A-Za-z_]+%|(.)\1{3,}|[*x•.\-_]{4,}"
    r"|(?:redacted|masked|hidden|removed|none|null|nil|undefined|true|false|n/a|na|tbd|todo|changeme|placeholder|"
    r"your[_-]?[a-z_\-]+|example|dummy|secret|password|token)")
OWN_TOKEN = re.compile(r"(?:session|user|email|phone|number|secret|name|pii|file|media)-[a-z]{12,60}")
MEDIA_PLACEHOLDER = re.compile(r"\[media sha256:[0-9a-f]{16} [0-9]+ chars\]")

# Function words, English and Vietnamese, that follow a label in a sentence and are never its value.
_STOP_WORDS = (
    "a an the is was are were be been being am to of in on at by for from with without about as and or but nor so if",
    "then than that this these those it its you your yours my mine our ours we they them their he she his her not no",
    "yes can could will would shall should may might must do does did done have has had just only also too very more",
    "most less any all some each every other another such which who whom whose what when where why how there here up",
    "down out off over under again further once into onto upon per via vs required optional needed correct incorrect",
    "wrong right invalid valid expired changed reset set sent used given shown entered saved stored hashed encrypted",
    "hidden masked missing empty blank default new old current policy rules rule length strength field box form page",
    "screen button link email text file value",
    "là la của cua và va hoặc hoac nhưng nhung thì thi mà ma để de cho với voi trong ngoài ngoai khi nếu neu đã da sẽ",
    "se đang dang không khong có co phải phai được duoc bị bi rất rat cũng cung này nay đó do kia ấy ay một mot các",
    "cac những")
STOP = frozenset(word for line in _STOP_WORDS for word in line.split())
FILLERS = ("của tôi là", "của bạn là", "của mình là", "của anh là", "của chị là", "cua toi la", "cua ban la", "is", "was",
           "are", "were", "la", "là", "=")


def _fold(text: str) -> str:
    """Lower case, without accents (đ as d), so that `mật khẩu` and `mat khau` are one label."""
    if text.isascii():
        return text.casefold()
    parts = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in parts if unicodedata.category(ch) != "Mn").casefold().replace("đ", "d")


def key_words(key: str) -> list[str]:
    """The words of a key, lower-cased and without accents: snake_case, kebab-case, camelCase and SHOUTING all split alike,
    and each segment between separators is a word too (a key written ToKeN is a token)."""
    text = _fold(unicodedata.normalize("NFKC", key or "")) if not (key or "").isascii() else (key or "")
    return [*(word.lower() for word in _WORDS.findall(text)), *(word.lower() for word in _SEGMENTS.findall(text))]


@lru_cache(maxsize=16_384)
def label_strength(word: str | None) -> str | None:
    """"strong" where a word or a key says password or secret (any value beside it is a credential), "weak" where it says
    token, key, auth, cookie, session… (a value is one if it looks like one), None otherwise. By the words of it, and the
    ending of one run of letters (PGPASSWORD, mysqlpwd, csrftoken): `keyword`, `monkey`, `author` and `tokenizer` are not
    credentials."""
    words = key_words(word or "")
    if not words:
        return None
    letters = re.sub(r"[^a-z]", "", _fold(word or ""))
    if any(w in STRONG for w in words) or ("key" in words and any(w in SECRET_KEYS for w in words)):
        return "strong"
    if "mat" in words and "khau" in words:
        return "strong"
    if letters in SHORT_STRONG or any(len(letters) > len(end) and letters.endswith(end) for end in STRONG_ENDS):
        return "strong"
    if any(w in WEAK for w in words) or any(len(letters) > len(end) and letters.endswith(end) for end in WEAK_ENDS):
        return "weak"
    return None


def sensitive_key(key: str | None) -> str | None:
    """The strength of a mapping's key as a label (see `label_strength`)."""
    return label_strength(key)


def code_label(word: str | None) -> bool:
    """Whether a word or a key labels a short code (an OTP, a PIN, a verification code), a credential at four digits."""
    words = key_words(word or "")
    return any(w in CODES for w in words) or ("code" in words and any(w in CODE_BY for w in words))


def _entropy(text: str) -> float:
    counts = Counter(text)
    return -sum(n / len(text) * math.log2(n / len(text)) for n in counts.values())


def looks_secret(value: str, strength: str) -> bool:
    """A value beside a label is a credential by its length and shape. Strong: three characters or more. Code: four to eight
    letters and digits with a digit in them. Weak: eight or more with no space and a digit, a symbol or enough variety
    (a capital alone is a camelCase name). A placeholder, or what the masker wrote itself, is not."""
    text = value.strip()
    if not text or _PLACEHOLDER.fullmatch(text) or OWN_TOKEN.fullmatch(text) or MEDIA_PLACEHOLDER.fullmatch(text):
        return False
    if strength == "code":
        return text.isascii() and text.isalnum() and 4 <= len(text) <= 8 and any(ch.isdigit() for ch in text)
    if strength == "strong":
        return len(text) >= 3
    return (len(text) >= 8 and not any(ch.isspace() for ch in text)
            and (any(ch.isdigit() or ch in "+/=@:#$%^&*~!" for ch in text) or _entropy(text) >= 3.7))


def secret_by_key(value: str, key: str | None) -> bool:
    """Whether `value`, beside the key `key`, is a credential."""
    strength = label_strength(key)
    if code_label(key) and looks_secret(value, "code"):
        return True
    return strength is not None and looks_secret(value, strength)


# ---- a label and the value after it -----------------------------------------------------------------------------------

_STEM = re.compile(r"(?i)pass|pwd|(?<![A-Za-z0-9])pw(?![A-Za-z0-9])|secret|cred|token|(?<![A-Za-z0-9])otp(?![A-Za-z0-9])"
                   r"|(?<![A-Za-z0-9])pin(?![A-Za-z0-9])|(?<![A-Za-z0-9])cvv|(?<![A-Za-z0-9])cvc|key|auth|cookie|session"
                   r"|(?<![A-Za-z0-9])mk(?![A-Za-z0-9])|(?<![A-Za-z0-9])sid(?![A-Za-z0-9])|jwt|signature|(?<![A-Za-z0-9])sig(?![a-z])|hmac|sas(?![a-z])"
                   r"|m[aậ]t[ _]?kh[aẩ]u|identified")
_TWO_WORDS = re.compile(r"(?i)m[aậ]t[ _]kh[aẩ]u")
_CONN = frozenset(" \t\r\n:=>-\"'`|,;/\\()")
_STOP_VALUE = frozenset(" \t\r\n\"'`<>,;|()[]{}&")
_TEMPLATES = ("${", "{{", "{", "$", "%(", "<")


def _word_at(text: str, hit: int) -> tuple[int, int]:
    """The word (letters, digits, `_`, `.`, `-`) that holds the character at `hit`, read to WORD characters either way."""
    start = hit
    while start > 0 and hit - start < WORD and (text[start - 1].isalnum() or text[start - 1] in "_.-"):
        start -= 1
    end = hit
    while end < len(text) and end - hit < WORD and (text[end].isalnum() or text[end] in "_.-"):
        end += 1
    return start, end


def _connector(text: str, pos: int) -> tuple[int, bool]:
    """From `pos`: over the characters, the filler word (`is`, `là`, `của tôi là`) and the short tags between a label and its
    value, to where a value may start, and whether an `:`, `=` or `=>` said it is an assignment."""
    explicit = False
    i, limit = pos, min(len(text), pos + 48)
    quoted = 0
    for _ in range(5):
        moved = False
        while i < limit and text[i] in _CONN:
            if text[i] in ":=|\t" or (text[i] == ">" and i > pos and text[i - 1] in "-="):
                explicit = True                                    # a cell of a table, an assignment
            quoted += text[i] in "\"'"
            i += 1
            moved = True
        low = text[i:i + 12].lower()
        for filler in FILLERS:
            if low.startswith(filler) and not text[i + len(filler):i + len(filler) + 1].isalnum():
                i += len(filler)
                moved = True
                break
        if i < limit and text[i] == "<":
            close = text.find(">", i, i + 48)
            if close != -1:
                i = close + 1
                moved = True
        if not moved:
            break
    return i, explicit or quoted >= 2                              # `"label", "value"`: a pair


def _value_at(text: str, pos: int) -> tuple[int, int] | None:
    """(start, end) of the value at `pos`: what is inside a pair of quotes, or a run up to a delimiter; None where there is
    no value, or it is a template (`${TOKEN}`, `{{secret}}`, `<password>`)."""
    if pos >= len(text) or text[pos].isspace():
        return None
    if text.startswith(_TEMPLATES, pos):
        return None
    if text[pos] in "\"'`“”‘’":
        end, limit = pos + 1, min(len(text), pos + RUN)
        while end < limit and text[end] not in "\"'`“”‘’\r\n":
            end += 1
        return (pos + 1, end) if end > pos + 1 else None
    end, limit = pos, min(len(text), pos + RUN)
    while end < limit and text[end] not in _STOP_VALUE:
        end += 1
    while end > pos and text[end - 1] in ".,;:?":
        end -= 1
    return (pos, end) if end > pos else None


def _credential_like(value: str) -> bool:
    """A value that a sentence would not have in its place: digits only (four or more), or six characters or more with a
    digit, a symbol inside it or mixed case in them, or sixteen characters or more."""
    value = value.strip("*:;,.!?()[]{}\"'`")                                 # punctuation around a word is no part of it
    if value.isdigit():
        return len(value) >= 4
    if len(value) >= 16 and not (value.isalpha() and value.islower() and len(value) < 16):
        return True
    return len(value) >= 6 and (any(ch.isdigit() for ch in value) or any(not ch.isalnum() for ch in value[1:-1])
                                or (any(ch.isupper() for ch in value) and any(ch.islower() for ch in value)))


def _path_or_url(value: str) -> bool:
    return value.startswith(("/", "~", "./", "../", "\\")) or "://" in value or bool(re.match(r"[A-Za-z]:[\\/]", value))


def acceptable(label: str, strength: str, value: str, explicit: bool) -> bool:
    """Whether `value`, after `label`, is a credential: what a person would not put in a sentence there."""
    text = value.strip().strip("\"'`")
    if not text or text.lower() in STOP or _path_or_url(text) or text.startswith(_TEMPLATES):
        return False
    if _PLACEHOLDER.fullmatch(text) or OWN_TOKEN.fullmatch(text) or MEDIA_PLACEHOLDER.fullmatch(text):
        return False
    if code_label(label) and looks_secret(text, "code"):
        return True
    if strength == "strong":
        return looks_secret(text, "strong") if explicit else _credential_like(text)
    if explicit:
        return looks_secret(text, "weak")
    return (len(text) >= 20 and not any(ch.isspace() for ch in text) and any(ch.isdigit() for ch in text)
            and any(ch.isalpha() for ch in text))


def _labelled(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    done = 0
    for hit in _STEM.finditer(text):
        if hit.start() < done:
            continue
        if _TWO_WORDS.match(text, hit.start()):                          # `mật khẩu`: two words, one label
            start, end = hit.start(), hit.end()
            label = text[start:end]
        else:
            start, end = _word_at(text, hit.start())
            label = text[start:end]
        done = end
        if text[max(0, start - 2):start] in ("</", ) or text[max(0, start - 1):start] == "<":
            continue                                                       # the name of a tag: the element rules read it
        tail = label.rsplit(".", 1)[-1]
        if "." in label and not (label_strength(tail) or code_label(tail)):
            continue                                                       # tokens.py, session-a.json: a file, not a key
        strength = label_strength(label) or ("strong" if _TWO_WORDS.fullmatch(label) else None)
        if strength is None and not code_label(label):
            continue
        strength = strength or "weak"
        pos, explicit = _connector(text, end)
        if pos == end:                                                      # nothing between: the label ends a longer token
            continue
        found = _value_at(text, pos)
        if found is None:
            continue
        value = text[found[0]:found[1]]
        if (label_strength(value) or code_label(value)) and len(value) <= 40:
            continue                                       # a list of labels ("password", "passwd"): no value
        if acceptable(label, strength, value, explicit):
            spans.append(found)
    return spans


# ---- command lines ----------------------------------------------------------------------------------------------------

_LONG_FLAG = re.compile(r"(?<![\w-])(?P<f>--[A-Za-z][A-Za-z0-9_\-]{0,30})(?:=|[ \t]{1,4})"
                        r"(?P<v>'[^'\r\n]{1,200}'|\"[^\"\r\n]{1,200}\"|[^\s'\"]{1,200})")
_SHORT_P = re.compile(r"(?<![\w-])-p(?:(?P<g>'[^'\r\n]{1,200}'|\"[^\"\r\n]{1,200}\"|[^\s'\"=-][^\s'\"]{2,200})"
                      r"|[ \t]{1,4}(?P<s>'[^'\r\n]{1,200}'|\"[^\"\r\n]{1,200}\"|[^\s'\"-][^\s'\"]{0,200}))")
_USER_FLAG = re.compile(r"(?<![\w-])(?:-u|--user|--proxy-user)(?:=|[ \t]{1,4})"
                        r"(?P<v>'[^'\r\n]{1,200}'|\"[^\"\r\n]{1,200}\"|[^\s'\"]{1,200})")
_COMMAND = re.compile(r"(?i)(?<![\w-])(?:mysql\w*|sshpass|docker\s+login|htpasswd|smbclient|sqlcmd|ldap\w+|redis-cli"
                      r"|mongo\w*)(?![\w-])")


def has_command(items: list) -> bool:
    """Whether a list (an argv) names a command that takes its password as `-pX`."""
    return any(isinstance(item, str) and _COMMAND.fullmatch(item) is not None for item in items)


def glued_password(item: str) -> bool:
    """`-pS3cr3t`: a short flag with its value glued on, as `mysql` takes a password."""
    return len(item) >= 5 and item.startswith("-p") and not item.startswith("--") and not item[2].isspace() \
        and not _path_or_url(item[2:])


def _unquoted(text: str, start: int, end: int) -> tuple[int, int]:
    if end - start >= 2 and text[start] in "'\"" and text[end - 1] == text[start]:
        return start + 1, end - 1
    return start, end


def _flags(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    if "-" not in text:
        return spans
    for found in _LONG_FLAG.finditer(text):
        name = found.group("f").lstrip("-")
        strength = label_strength(name) or ("strong" if name in ("pass", "pw") else None)
        if strength is None and not code_label(name):
            continue
        start, end = _unquoted(text, found.start("v"), found.end("v"))
        value = text[start:end]
        if not value.startswith("-") and acceptable(name, strength or "weak", value, True):
            spans.append((start, end))
    for found in _SHORT_P.finditer(text):
        line_start = text.rfind("\n", 0, found.start()) + 1
        if not _COMMAND.search(text, max(line_start, found.start() - 300), found.start()):
            continue
        group = "g" if found.group("g") is not None else "s"
        start, end = _unquoted(text, found.start(group), found.end(group))
        if end > start and not _path_or_url(text[start:end]):
            spans.append((start, end))
    for found in _USER_FLAG.finditer(text):
        start, end = _unquoted(text, found.start("v"), found.end("v"))
        colon = text.find(":", start, end)
        if colon != -1 and end > colon + 1:
            spans.append((colon + 1, end))                                  # `-u user:password`: the password
    return spans


# ---- XML and HTML -------------------------------------------------------------------------------------------------------

_ELEMENT = re.compile(r"<(?P<tag>[A-Za-z_][\w:.\-]{0,60})(?:\s[^<>]{0,300})?>(?P<v>[^<>\r\n]{1,300})</(?P=tag)\s*>")
_TAG = re.compile(r"<[A-Za-z_][^<>]{0,400}>")
_ATTR = re.compile(r"(?P<n>[A-Za-z_][\w:.\-]{0,40})\s*=\s*(?:\"(?P<dq>[^\"\r\n]{0,200})\"|'(?P<sq>[^'\r\n]{0,200})')")
_VALUE_ATTRS = frozenset({"value", "val", "v", "content", "data", "text"})


def _markup(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    if "<" not in text:
        return spans
    for found in _ELEMENT.finditer(text):
        name = found.group("tag").rsplit(":", 1)[-1]
        strength = label_strength(name)
        if strength is None and not code_label(name):
            continue
        start, end = found.start("v"), found.end("v")
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if acceptable(name, strength or "weak", text[start:end], True):
            spans.append((start, end))
    for tag in _TAG.finditer(text):
        attributes = []
        for found in _ATTR.finditer(text, tag.start(), tag.end()):
            group = "dq" if found.group("dq") is not None else "sq"
            attributes.append((found.group("n"), found.group(group), found.start(group), found.end(group)))
        labelled = next((value for _, value, _, _ in attributes if label_strength(value) or code_label(value)), None)
        if labelled is None:
            continue
        strength = label_strength(labelled) or "weak"
        for name, value, start, end in attributes:
            if name.lower() in _VALUE_ATTRS and acceptable(labelled, strength, value, True):
                spans.append((start, end))
    return spans


# ---- SQL ------------------------------------------------------------------------------------------------------------------

_IDENTIFIED = re.compile(r"(?i)\bidentified\s+(?:with\s+\w{1,30}\s+)?by\s+"
                         r"(?:'(?P<q>[^'\r\n]{1,200})'|\"(?P<d>[^\"\r\n]{1,200})\"|(?P<b>[^\s;'\"]{1,200}))")
_INSERT = re.compile(r"(?is)\binsert\s+into\s+[\w.\"`\[\]]{1,80}\s*\((?P<cols>[^)]{1,600})\)\s*values\s*"
                     r"\((?P<vals>[^)]{1,3000})\)")


def _fields(text: str, start: int, end: int, delimiter: str) -> list[tuple[int, int]]:
    """The (start, end) of each field of text[start:end] split at `delimiter`, outside quotes."""
    spans, at, quote = [], start, ""
    for i in range(start, end):
        ch = text[i]
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "'\"":
            quote = ch
        elif ch == delimiter:
            spans.append((at, i))
            at = i + 1
    spans.append((at, end))
    return spans


def _trimmed(text: str, span: tuple[int, int]) -> tuple[int, int]:
    start, end = span
    while start < end and (text[start].isspace() or text[start] in "'\"`"):
        start += 1
    while end > start and (text[end - 1].isspace() or text[end - 1] in "'\"`"):
        end -= 1
    return start, end


def _sql(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    lowered = text.lower()
    if "identified" in lowered:
        for found in _IDENTIFIED.finditer(text):
            group = next(name for name in ("q", "d", "b") if found.group(name) is not None)
            spans.append((found.start(group), found.end(group)))
    if "insert" in lowered:
        for found in _INSERT.finditer(text):
            columns = _fields(text, found.start("cols"), found.end("cols"), ",")
            values = _fields(text, found.start("vals"), found.end("vals"), ",")
            for (a, b), cell in zip(columns, values, strict=False):
                name = text[a:b].strip().strip("`\"[]'")
                strength = label_strength(name)
                start, end = _trimmed(text, cell)
                if (strength or code_label(name)) and end > start \
                        and acceptable(name, strength or "weak", text[start:end], True):
                    spans.append((start, end))
    return spans


# ---- tables and CSV ------------------------------------------------------------------------------------------------------

def _tables(text: str) -> list[tuple[int, int]]:
    """A header line that labels a column (`username,password`, `| user | password |`): the cells under it, until a blank
    line."""
    spans: list[tuple[int, int]] = []
    if "\n" not in text:
        return spans
    lines, at = [], 0
    for line in text.split("\n"):
        lines.append((at, at + len(line)))
        at += len(line) + 1
    for index, (a, b) in enumerate(lines[:-1]):
        if b - a > 400 or b == a:
            continue
        for delimiter in ("|", "\t", ",", ";"):
            if delimiter not in text[a:b]:
                continue
            header = _fields(text, a, b, delimiter)
            labelled = {}
            for column, cell in enumerate(header):
                start, end = _trimmed(text, cell)
                word = text[start:end]
                if 0 < len(word) <= 40 and (label_strength(word) or code_label(word)):
                    labelled[column] = (word, label_strength(word) or "weak")
            if not labelled:
                continue
            for c, d in lines[index + 1:index + 201]:
                if d == c or d - c > 1000:
                    break
                if delimiter not in text[c:d]:
                    break
                cells = _fields(text, c, d, delimiter)
                for column, (word, strength) in labelled.items():
                    if column < len(cells):
                        start, end = _trimmed(text, cells[column])
                        if end > start and acceptable(word, strength, text[start:end], True):
                            spans.append((start, end))
            break
    return spans


# ---- URLs ----------------------------------------------------------------------------------------------------------------

_URL = re.compile(r"https?://[^\s\"'<>)\]]{1,500}")
_QUERY = re.compile(r"[?&;#](?P<n>[A-Za-z0-9_.\-]{1,40})=(?P<v>[^&\s\"'#<>]{4,512})")
PATH_LABELS = frozenset({"reset", "verify", "confirm", "activate", "invite", "magic", "redeem", "unsubscribe", "recover",
                         "impersonate", "share", "download-token"})
QUERY_NAMES = frozenset({"magic", "code", "jsessionid", "phpsessid", "ticket", "nonce", "csrf", "xsrf", "otp", "state_token",
                         "reset", "verify", "invite", "share", "access", "sas"})


def _urls(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    if "://" not in text and "=" not in text:
        return spans
    for url in _URL.finditer(text):
        base = url.start()
        path_end = min((i for i in (url.group().find("?"), url.group().find("#")) if i != -1), default=len(url.group()))
        host_end = url.group().find("/", 8)
        if host_end != -1 and host_end < path_end:
            at, previous = base + host_end + 1, ""
            for segment in url.group()[host_end + 1:path_end].split("/"):
                if previous and (label_strength(previous) or previous.lower() in PATH_LABELS) and len(segment) >= 8 \
                        and _credential_like(segment) and not segment.startswith(_TEMPLATES):
                    spans.append((at, at + len(segment)))
                previous = segment
                at += len(segment) + 1
    for found in _QUERY.finditer(text):
        name = found.group("n").lower()
        value = found.group("v")
        if name in QUERY_NAMES and (name == "otp" or len(value) >= 8) and acceptable(name, "weak", value, True):
            spans.append((found.start("v"), found.end("v")))
    return spans


# ---- vendors and long random tokens --------------------------------------------------------------------------------------

VENDORS = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"gsk_[A-Za-z0-9]{40,}|whsec_[A-Za-z0-9]{24,}|shp(?:at|ss|ca|pa)_[0-9a-fA-F]{32}|dop_v1_[0-9a-f]{64}|pplx-[A-Za-z0-9]{32,}"
    r"|AGE-SECRET-KEY-1[A-Z0-9]{50,}|tvly-[A-Za-z0-9\-]{20,}|r8_[A-Za-z0-9]{30,}|lsv2_[A-Za-z0-9_]{30,}|fc-[0-9a-f]{32}"
    r"|key-[0-9a-f]{32}|SK[0-9a-f]{32}|AC[0-9a-f]{32}|EAA[A-Za-z0-9]{50,}|sq0(?:atp|csp)-[A-Za-z0-9_\-]{22,}"
    r"|rzp_(?:live|test)_[A-Za-z0-9]{14,}|dckr_pat_[A-Za-z0-9_\-]{20,}|sk-ant-[A-Za-z0-9_\-]{20,}|glc_[A-Za-z0-9+/=]{30,}"
    r"|[0-9]{8,10}:[A-Za-z0-9_\-]{35}(?![A-Za-z0-9_\-]))")
WEBHOOKS = re.compile(r"hooks\.slack\.com/services/T[A-Z0-9]{6,12}/B[A-Z0-9]{6,12}/(?P<a>[A-Za-z0-9]{20,40})"
                      r"|discord(?:app)?\.com/api/webhooks/[0-9]{15,25}/(?P<b>[A-Za-z0-9_\-]{40,100})"
                      r"|AccountKey=(?P<c>[A-Za-z0-9+/=]{40,120})")
_TOKEN = re.compile(r"(?<![A-Za-z0-9_\-+/.])[A-Za-z0-9_\-+/]{32,256}={0,2}(?![A-Za-z0-9_\-+/=])")
_HEX = frozenset("0123456789abcdefABCDEF-")


def random_tokens(text: str) -> list[tuple[int, int]]:
    """A run of 32 characters or more with a digit and a letter, of the entropy of a random key (4.3 bits a character), that
    is not hexadecimal (a hash, a UUID: indistinguishable from a key, and left alone) and not a path."""
    spans: list[tuple[int, int]] = []
    for found in _TOKEN.finditer(text):
        token = found.group()
        if set(token) <= _HEX or not any(ch.isdigit() for ch in token) or not any(ch.isalpha() for ch in token):
            continue
        if token.count("/") >= 2 and len(token) / (token.count("/") + 1) < 12:
            continue                                                       # a path: short segments between slashes
        if _entropy(token) >= 4.3:
            spans.append((found.start(), found.end()))
    return spans


def vendors(text: str) -> list[tuple[int, int]]:
    spans = [found.span() for found in VENDORS.finditer(text)]
    for found in WEBHOOKS.finditer(text):
        group = next(name for name in ("a", "b", "c") if found.group(name) is not None)
        spans.append((found.start(group), found.end(group)))
    return spans


def scan(text: str) -> list[tuple[int, int]]:
    """The (start, end) of every value in `text` that stands beside a label that says credential, in a command line, an XML
    element, a SQL statement, a table, a URL, or is a vendor's token or a long random one: by the rules above."""
    spans = vendors(text) + _flags(text) + _urls(text)
    if _STEM.search(text):                                   # the rules that start from a label need one to start from
        spans += _labelled(text) + _markup(text) + _sql(text) + _tables(text)
    return spans
