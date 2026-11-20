"""Token counts for context composition.

OpenAI's o200k encoding is used when tiktoken already has it on this machine; nothing is downloaded unless asked
(`o200k`). Otherwise a character estimate calibrated against o200k on agent prompts (system text, tool schemas,
tool results, escaped JSON): ASCII / 3.2 + non-ASCII / 2.4 + 4.5 per literal \\uXXXX escape, about 7% off on average.
Either way the composition is scaled to the call's measured prompt tokens, so the method mostly moves the split."""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
from collections.abc import Callable

O200K_URL = "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken"
ASCII_PER_TOKEN = 3.2
NON_ASCII_PER_TOKEN = 2.4
TOKENS_PER_ESCAPE = 4.5
ESCAPE = re.compile(r"\\u[0-9a-fA-F]{4}")
CHOICES = ("auto", "o200k", "chars")


class Tokenizer:
    def __init__(self, name: str, counter: Callable[[str], int]) -> None:
        self.name = name
        self._counter = counter

    def count(self, text: str) -> int:
        return self._counter(text) if text else 0


def estimate(text: str) -> int:
    escapes = len(ESCAPE.findall(text))
    non_ascii = len(text) - len(text.encode("ascii", "ignore"))
    ascii_other = max(0, len(text) - non_ascii - 6 * escapes)
    return round(ascii_other / ASCII_PER_TOKEN + non_ascii / NON_ASCII_PER_TOKEN + escapes * TOKENS_PER_ESCAPE)


def o200k_cached() -> bool:
    """Whether tiktoken would load o200k from its cache, by tiktoken's own rule for the cache folder and file name."""
    if "TIKTOKEN_CACHE_DIR" in os.environ:
        folder = os.environ["TIKTOKEN_CACHE_DIR"]
    elif "DATA_GYM_CACHE_DIR" in os.environ:
        folder = os.environ["DATA_GYM_CACHE_DIR"]
    else:
        folder = os.path.join(tempfile.gettempdir(), "data-gym-cache")
    return bool(folder) and os.path.isfile(os.path.join(folder, hashlib.sha1(O200K_URL.encode()).hexdigest()))


def get_tokenizer(choice: str = "auto") -> Tokenizer:
    if choice not in CHOICES:
        raise ValueError(f"tokenizer must be one of {', '.join(CHOICES)}")
    chars = Tokenizer("chars", estimate)
    if choice == "chars" or (choice == "auto" and not o200k_cached()):
        return chars
    try:
        import tiktoken

        encoding = tiktoken.get_encoding("o200k_base")
    except Exception:
        if choice == "o200k":
            raise
        return chars
    return Tokenizer("o200k", lambda text: len(encoding.encode(text, disallowed_special=())))
