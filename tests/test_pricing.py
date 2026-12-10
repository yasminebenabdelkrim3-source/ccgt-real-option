import numpy as np
import pytest

from energyopt.pricing import kirk, kirk_css, kirk_greeks, margrabe, mc_spread


def test_margrabe_matches_monte_carlo():
    exact = margrabe(60, 50, 0.5, 0.3, 0.6, 1.0)
    mc = mc_spread(60, 50, 0.0, 0.5, 0.3, 0.6, 1.0, n_paths=400_000, control_variate=False)
    assert abs(mc.price - exact) < 3 * mc.std_error


def test_kirk_tends_to_margrabe_when_strike_vanishes():
    assert kirk(60, 50, 1e-9, 0.5, 0.3, 0.6, 1.0) == pytest.approx(margrabe(60, 50, 0.5, 0.3, 0.6, 1.0), rel=1e-8)


def test_kirk_put_call_parity():
    F1, F2, K, T, r = 60, 50, 4, 1.0, 0.03
    c = kirk(F1, F2, K, 0.5, 0.3, 0.6, T, r)
    p = kirk(F1, F2, K, 0.5, 0.3, 0.6, T, r, call=False)
    assert c - p == pytest.approx(np.exp(-r * T) * (F1 - F2 - K), abs=1e-10)


def test_kirk_close_to_monte_carlo_for_small_strike():
    mc = mc_spread(60, 50, 3, 0.5, 0.3, 0.6, 1.0, n_paths=400_000)
    assert kirk(60, 50, 3, 0.5, 0.3, 0.6, 1.0) == pytest.approx(mc.price, rel=0.01)


def test_control_variate_reduces_error():
    plain = mc_spread(60, 50, 3, 0.5, 0.3, 0.6, 1.0, n_paths=50_000, antithetic=False, control_variate=False)
    cv = mc_spread(60, 50, 3, 0.5, 0.3, 0.6, 1.0, n_paths=50_000, antithetic=False, control_variate=True)
    assert cv.std_error < plain.std_error / 5


def test_value_decreases_with_correlation():
    g = kirk_greeks(60, 50, 3, 0.5, 0.3, 0.6, 1.0)
    assert g["d_rho"] < 0
    assert g["delta_1"] > 0 > g["delta_2"]


def test_css_moment_matching_vs_monte_carlo():
    rng = np.random.default_rng(3)
    rho = np.array([[1, .6, .4], [.6, 1, .3], [.4, .3, 1]])
    Fp, Fg, Fc, hr, ef, vom, s, T = 90.0, 30.0, 78.0, 1 / 0.57, 0.202 / 0.57, 3.0, np.array([.5, .45, .35]), 0.75
    z = rng.standard_normal((400_000, 3)) @ np.linalg.cholesky(rho).T
    f = np.array([Fp, Fg, Fc]) * np.exp(-0.5 * s**2 * T + s * np.sqrt(T) * z)
    mc = np.maximum(f[:, 0] - hr * f[:, 1] - ef * f[:, 2] - vom, 0).mean()
    approx = kirk_css(Fp, Fg, Fc, hr, ef, vom, *s, rho, T)
    assert approx == pytest.approx(mc, rel=0.03)
