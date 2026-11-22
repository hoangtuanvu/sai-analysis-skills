"""Agreement between two labellers: Cohen's κ on a categorical item (behaviour, premise), its interval by a cluster
bootstrap, and the article-level Jaccard of two evidence sets.

Ported (COPIED.md, "Ported code"), adapted: unweighted κ over labels, and its cluster bootstrap in pure Python with
random.Random.
- **κ** is 1 − (1 − p_o)/(1 − p_e): p_o the share of items the two labellers agree on, p_e the agreement their label
  shares would give by chance. It is undefined (None) with no pairs, or when 1 − p_e ≤ 1e-12: both labellers gave one
  label, the same one.
- **The interval** resamples whole clusters with replacement, as many as there are, since cases that share a question,
  a source or an article aren't independent. Each resample's κ comes from its clusters' summed counts, and the bounds
  are the percentiles of those κ, linearly interpolated as numpy's quantile does. A resample whose κ is undefined is
  dropped and counted. The interval is withheld (None) when more than MAX_DROPPED_SHARE of the resamples are dropped,
  or with fewer than two clusters.
"""
from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from operator import itemgetter

from .limits import KAPPA_RESAMPLES, MAX_DROPPED_SHARE


@dataclass(frozen=True)
class Interval:
    estimate: float | None
    low: float | None
    high: float | None
    dropped: int
    resamples: int


def _kappa_of(n: int, agree: int, chance: float) -> float | None:
    """κ from n pairs, `agree` of them alike, and the chance agreement's numerator Σ a_ℓ·b_ℓ."""
    if n == 0:
        return None
    unexplained = 1 - chance / (n * n)
    return None if unexplained <= 1e-12 else 1 - (1 - agree / n) / unexplained


def kappa(a: Sequence[str], b: Sequence[str]) -> float | None:
    """Cohen's unweighted κ of two labellers' labels for the same items, in the same order."""
    if len(a) != len(b):
        raise ValueError(f"the two labellers' labels differ in number: {len(a)} and {len(b)}")
    first, second = Counter(a), Counter(b)
    return _kappa_of(len(a), sum(x == y for x, y in zip(a, b)), sum(first[label] * second[label] for label in first))


def _percentile(ordered: Sequence[float], q: float) -> float:
    at = q * (len(ordered) - 1)
    low = math.floor(at)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (at - low)


def kappa_interval(a: Sequence[str], b: Sequence[str], clusters: Sequence[str], *, seed: str,
                   resamples: int = KAPPA_RESAMPLES, confidence: float = 0.95,
                   max_dropped_share: float = MAX_DROPPED_SHARE) -> Interval:
    """κ and its cluster-bootstrap interval; `clusters` names each item's cluster."""
    if not len(a) == len(b) == len(clusters):
        raise ValueError(f"labels and clusters differ in number: {len(a)}, {len(b)} and {len(clusters)}")
    estimate = kappa(a, b)
    ids = sorted(set(clusters))
    if len(ids) < 2:
        return Interval(estimate, None, None, 0, 0)
    labels = sorted(set(a) | set(b))
    at = {cluster: n for n, cluster in enumerate(ids)}
    pairs, agree = [0] * len(ids), [0] * len(ids)
    first = {label: [0] * len(ids) for label in labels}
    second = {label: [0] * len(ids) for label in labels}
    for x, y, cluster in zip(a, b, clusters):
        n = at[cluster]
        pairs[n] += 1
        agree[n] += x == y
        first[x][n] += 1
        second[y][n] += 1
    rng = random.Random(seed)
    drawn, values, dropped = range(len(ids)), [], 0
    for _ in range(resamples):
        take = itemgetter(*rng.choices(drawn, k=len(ids)))
        value = _kappa_of(sum(take(pairs)), sum(take(agree)),
                          sum(sum(take(first[label])) * sum(take(second[label])) for label in labels))
        if value is None:
            dropped += 1
        else:
            values.append(value)
    if not values or dropped > max_dropped_share * resamples:
        return Interval(estimate, None, None, dropped, resamples)
    values.sort()
    tail = (1 - confidence) / 2
    return Interval(estimate, _percentile(values, tail), _percentile(values, 1 - tail), dropped, resamples)


def article_jaccard(a: Iterable[str], b: Iterable[str], key: Callable[[str], str]) -> float:
    """The Jaccard of the articles two evidence sets rest on (`key`: a ref's article); 1.0 when both are empty."""
    first, second = {key(ref) for ref in a}, {key(ref) for ref in b}
    return len(first & second) / len(first | second) if first or second else 1.0
