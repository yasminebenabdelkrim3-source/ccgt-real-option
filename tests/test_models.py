import numpy as np
import pytest

from energyopt.config import ForwardCurve, ModelParams
from energyopt.models import fit_ou_jump, simulate_prices


@pytest.fixture(scope="module")
def paths():
    return simulate_prices(ForwardCurve(), ModelParams(), 400, seed=5)


def test_monthly_averages_match_forwards(paths):
    c = paths.curve
    for m in range(12):
        cols = paths.month == m
        assert paths.gas[:, cols].mean() == pytest.approx(c.gas[m], rel=1e-9)
        assert paths.co2[:, cols].mean() == pytest.approx(c.co2[m], rel=1e-9)
        for b in range(2):
            cb = cols & (paths.block == b)
            assert paths.power[:, cb].mean() == pytest.approx(c.power_block()[m, b], abs=1e-9)


def test_gas_and_co2_stay_positive(paths):
    assert (paths.gas > 0).all() and (paths.co2 > 0).all()


def test_calibration_recovers_known_parameters():
    """Simulate an OU process with jumps with known parameters, then fit it back."""
    rng = np.random.default_rng(0)
    kappa, sigma, lam, jmean, dt, n = 20.0, 0.8, 8.0, 1.5, 1 / 365, 365 * 15
    a = np.exp(-kappa * dt)
    s = sigma * np.sqrt((1 - a**2) / (2 * kappa))
    x = np.zeros(n)
    for t in range(1, n):
        jump = rng.exponential(jmean) if rng.random() < lam * dt else 0.0
        x[t] = a * x[t - 1] + s * rng.standard_normal() + jump
    fit = fit_ou_jump(x, dt)
    assert fit.kappa == pytest.approx(kappa, rel=0.25)
    assert fit.sigma == pytest.approx(sigma, rel=0.10)
    assert fit.jump_rate == pytest.approx(lam, rel=0.35)
