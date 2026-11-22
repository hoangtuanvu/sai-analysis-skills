"""The sizes a plan needs: the numbers references/plan.md quotes."""

import pytest
from sai_evalset.stats import n_halfwidth, n_kappa, n_mcnemar, wilson_halfwidth, with_design_effect, z_of


def test_z():
    assert round(z_of(0.95), 4) == 1.96


def test_sizes():
    assert n_halfwidth(0.8, 0.10) == 62 and n_halfwidth(0.8, 0.05) == 246
    assert n_mcnemar(0.10, 0.15) == 116 and n_mcnemar(0.05, 0.10) == 312
    assert n_kappa(0.15) == 88 and n_kappa(0.10) == 196
    assert with_design_effect(62, 1.5) == 93 and with_design_effect(62, 0.5) == 62


def test_wilson_halfwidth():
    assert wilson_halfwidth(0.8, 62) == pytest.approx(0.098191, abs=1e-6)
    assert wilson_halfwidth(0.8, 100) == pytest.approx(0.077731, abs=1e-6)
    assert wilson_halfwidth(0.8, 246) == pytest.approx(0.049813, abs=1e-6)
