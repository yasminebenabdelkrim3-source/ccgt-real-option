"""European spread options on forwards: Margrabe, Kirk, and Monte Carlo.

Payoff at T: max(F1_T - F2_T - K, 0), forwards are driftless lognormal under the
pricing measure with volatilities s1, s2 and correlation rho.
"""
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


def margrabe(F1, F2, s1, s2, rho, T, r=0.0):
    """Exchange option max(F1 - F2, 0) on forwards (Margrabe, 1978)."""
    s = np.sqrt(s1**2 - 2 * rho * s1 * s2 + s2**2)
    sT = s * np.sqrt(T)
    d1 = (np.log(F1 / F2) + 0.5 * sT**2) / sT
    d2 = d1 - sT
    return np.exp(-r * T) * (F1 * norm.cdf(d1) - F2 * norm.cdf(d2))


def kirk(F1, F2, K, s1, s2, rho, T, r=0.0, call=True):
    """Kirk (1995) approximation: treat F2 + K as lognormal with volatility s2 * F2 / (F2 + K)."""
    w = F2 / (F2 + K)
    s = np.sqrt(s1**2 - 2 * rho * s1 * s2 * w + (s2 * w) ** 2)
    sT = s * np.sqrt(T)
    d1 = (np.log(F1 / (F2 + K)) + 0.5 * sT**2) / sT
    d2 = d1 - sT
    df = np.exp(-r * T)
    if call:
        return df * (F1 * norm.cdf(d1) - (F2 + K) * norm.cdf(d2))
    return df * ((F2 + K) * norm.cdf(-d2) - F1 * norm.cdf(-d1))


def kirk_css(Fp, Fg, Fc, hr, ef, vom, sp, sg, sc, rho, T, r=0.0):
    """Clean spark spread call max(P - hr*G - ef*C - vom, 0).

    The fuel basket B = hr*G + ef*C is replaced by a lognormal with the same first two
    moments, then Kirk is applied with strike vom. rho is the 3x3 correlation (P, G, C).
    """
    a, b = hr * Fg, ef * Fc
    m1 = a + b
    m2 = a**2 * np.exp(sg**2 * T) + b**2 * np.exp(sc**2 * T) + 2 * a * b * np.exp(rho[1, 2] * sg * sc * T)
    sB = np.sqrt(np.log(m2 / m1**2) / T)
    # correlation of power with the basket: covariance of log-returns, first order
    rho_pB = (a * rho[0, 1] * sg + b * rho[0, 2] * sc) / (m1 * sB)
    return kirk(Fp, m1, vom, sp, sB, float(np.clip(rho_pB, -1, 1)), T, r)


@dataclass
class MCResult:
    price: float
    std_error: float
    n_paths: int


def mc_spread(F1, F2, K, s1, s2, rho, T, r=0.0, n_paths=100_000, seed=0,
              antithetic=True, control_variate=True) -> MCResult:
    """Monte Carlo price, optionally with antithetic draws and Margrabe as control variate
    (the exchange option max(F1_T - F2_T, 0) has a closed form and is highly correlated)."""
    rng = np.random.default_rng(seed)
    n = n_paths // 2 if antithetic else n_paths
    z1 = rng.standard_normal(n)
    z2 = rho * z1 + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    if antithetic:
        z1, z2 = np.concatenate([z1, -z1]), np.concatenate([z2, -z2])
    f1 = F1 * np.exp(-0.5 * s1**2 * T + s1 * np.sqrt(T) * z1)
    f2 = F2 * np.exp(-0.5 * s2**2 * T + s2 * np.sqrt(T) * z2)
    df = np.exp(-r * T)
    y = df * np.maximum(f1 - f2 - K, 0.0)
    if control_variate:
        x = df * np.maximum(f1 - f2, 0.0)
        cov = np.cov(y, x)
        beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else 0.0
        y = y - beta * (x - margrabe(F1, F2, s1, s2, rho, T, r))
    if antithetic:  # average antithetic pairs so the standard error is honest
        h = len(y) // 2
        y = 0.5 * (y[:h] + y[h:])
    return MCResult(price=float(y.mean()), std_error=float(y.std(ddof=1) / np.sqrt(len(y))), n_paths=n_paths)


def mc_css(Fp, Fg, Fc, hr, ef, vom, sp, sg, sc, rho, T, r=0.0, n_paths=400_000, seed=0) -> MCResult:
    """Monte Carlo clean spark spread call with three correlated lognormal forwards (antithetic)."""
    rng = np.random.default_rng(seed)
    s = np.array([sp, sg, sc])
    z = rng.standard_normal((n_paths // 2, 3)) @ np.linalg.cholesky(np.asarray(rho)).T
    pay = []
    for sign in (1, -1):
        f = np.array([Fp, Fg, Fc]) * np.exp(-0.5 * s**2 * T + s * np.sqrt(T) * sign * z)
        pay.append(np.maximum(f[:, 0] - hr * f[:, 1] - ef * f[:, 2] - vom, 0.0))
    y = np.exp(-r * T) * 0.5 * (pay[0] + pay[1])
    return MCResult(price=float(y.mean()), std_error=float(y.std(ddof=1) / np.sqrt(len(y))), n_paths=n_paths)
