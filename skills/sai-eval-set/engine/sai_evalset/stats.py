"""How many cases a plan needs, by the usual normal approximations.

- A pass rate measured within ±h at confidence c: n ≥ z²·p(1−p)/h².
- A paired drop δ between two versions of the same cases, with a share d of the pairs discordant (McNemar's test) at
  power β: n ≥ (z·√d + z_β·√(d − δ²))²/δ².
- Cohen's κ measured within ±h: n ≥ z²·p_o(1−p_o)/(h²(1−p_e)²), at observed agreement p_o and chance agreement p_e.
- Cases that share a cluster aren't independent, so each size is multiplied by the mean cluster size (a design effect
  that takes the cases in a cluster as one).

Every size is rounded up.
"""
from __future__ import annotations

from math import ceil, sqrt
from statistics import NormalDist


def z_of(confidence: float) -> float:
    """The two-sided normal quantile: 1.96 for 0.95."""
    return NormalDist().inv_cdf(1 - (1 - confidence) / 2)


def n_halfwidth(p: float, halfwidth: float, confidence: float = 0.95) -> int:
    z = z_of(confidence)
    return ceil(z * z * p * (1 - p) / (halfwidth * halfwidth))


def n_mcnemar(drop: float, discordance: float, confidence: float = 0.95, power: float = 0.8) -> int:
    z, z_power = z_of(confidence), NormalDist().inv_cdf(power)
    return ceil((z * sqrt(discordance) + z_power * sqrt(discordance - drop * drop)) ** 2 / (drop * drop))


def n_kappa(halfwidth: float, p_o: float = 0.85, p_e: float = 0.5, confidence: float = 0.95) -> int:
    z = z_of(confidence)
    return ceil(z * z * p_o * (1 - p_o) / (halfwidth * halfwidth * (1 - p_e) ** 2))


def wilson_halfwidth(p: float, n: int, confidence: float = 0.95) -> float:
    """Half the width of the Wilson score interval for a pass rate p measured on n cases."""
    z = z_of(confidence)
    return z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)


def with_design_effect(n: int, mean_cluster_size: float) -> int:
    return ceil(n * max(1.0, mean_cluster_size))
