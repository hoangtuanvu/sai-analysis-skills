"""Near-duplicates: two texts whose word 3-grams, after folding, overlap by a Jaccard of NEAR_DUPLICATE_JACCARD or more.

They are found exactly, by prefix filtering rather than MinHash. Each text's 3-grams are ordered rarest first (across
all the texts, then by their words), and two texts can reach the bar only if they share one of their first
len − ceil(bar × len) + 1. Only the pairs that do are compared: deterministic, no pair missed, and fast in pure Python
at the sizes a set has.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping

from .limits import NEAR_DUPLICATE_JACCARD, SHINGLE_WORDS


def shingles(text: str, fold: Callable[[str], str], n: int = SHINGLE_WORDS) -> frozenset[str]:
    """The word n-grams of the folded text; none for a text shorter than n words."""
    words = fold(text or "").split()
    return frozenset(" ".join(words[i:i + n]) for i in range(len(words) - n + 1))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 0.0


def near_pairs(texts: Mapping[str, str], fold: Callable[[str], str], *,
               bar: float = NEAR_DUPLICATE_JACCARD) -> list[tuple[str, str]]:
    """Every pair (a, b), a < b, whose texts' Jaccard reaches `bar`, sorted. A text without n-grams pairs with none."""
    sets = {key: found for key, text in texts.items() if (found := shingles(text, fold))}
    frequency = Counter(gram for found in sets.values() for gram in found)
    index: dict[str, list[str]] = defaultdict(list)
    for key in sorted(sets):
        ordered = sorted(sets[key], key=lambda gram: (frequency[gram], gram))
        prefix = len(ordered) - math.ceil(bar * len(ordered) - 1e-9) + 1      # 1e-9: 0.8 × 15 is 12.000…02
        for gram in ordered[:prefix]:
            index[gram].append(key)
    candidates = {(a, b) for keys in index.values() for i, a in enumerate(keys) for b in keys[i + 1:]}
    return sorted(pair for pair in candidates if jaccard(sets[pair[0]], sets[pair[1]]) >= bar)
