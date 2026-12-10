"""Dynamic delta hedging of a spread option on two lognormal forwards with Kirk deltas.

The writer sells the option at the Kirk price and holds delta_1 of F1 and delta_2 of F2,
rebalanced on a fixed grid. The replication error shrinks as rebalancing gets more frequent;
what remains comes from gamma (discrete rebalancing) and from Kirk being an approximation.
"""
import numpy as np

from ..pricing.greeks import kirk_greeks
from ..pricing.spread import kirk


def _kirk_deltas(F1, F2, K, s1, s2, rho, T, h=1e-4):
    up1, dn1 = kirk(F1 * (1 + h), F2, K, s1, s2, rho, T), kirk(F1 * (1 - h), F2, K, s1, s2, rho, T)
    up2, dn2 = kirk(F1, F2 * (1 + h), K, s1, s2, rho, T), kirk(F1, F2 * (1 - h), K, s1, s2, rho, T)
    return (up1 - dn1) / (2 * F1 * h), (up2 - dn2) / (2 * F2 * h)


def delta_hedge_spread_option(F1, F2, K, s1, s2, rho, T, n_rebal, n_paths=20_000, seed=0,
                              n_fine=252):
    """Return the replication error (hedged portfolio minus payoff) per path, r = 0."""
    rng = np.random.default_rng(seed)
    dt = T / n_fine
    z1 = rng.standard_normal((n_paths, n_fine))
    z2 = rho * z1 + np.sqrt(1 - rho**2) * rng.standard_normal((n_paths, n_fine))
    lf1 = np.log(F1) + np.cumsum(-0.5 * s1**2 * dt + s1 * np.sqrt(dt) * z1, axis=1)
    lf2 = np.log(F2) + np.cumsum(-0.5 * s2**2 * dt + s2 * np.sqrt(dt) * z2, axis=1)
    f1 = np.column_stack([np.full(n_paths, F1), np.exp(lf1)])
    f2 = np.column_stack([np.full(n_paths, F2), np.exp(lf2)])
    rebal = set(np.linspace(0, n_fine, n_rebal + 1).astype(int)[:-1])
    cash = np.full(n_paths, kirk(F1, F2, K, s1, s2, rho, T))
    d1 = d2 = np.zeros(n_paths)
    for i in range(n_fine):
        if i in rebal:
            d1, d2 = _kirk_deltas(f1[:, i], f2[:, i], K, s1, s2, rho, T - i * dt)
        cash += d1 * (f1[:, i + 1] - f1[:, i]) + d2 * (f2[:, i + 1] - f2[:, i])  # forwards: no financing
    payoff = np.maximum(f1[:, -1] - f2[:, -1] - K, 0.0)
    return cash - payoff


__all__ = ["delta_hedge_spread_option", "kirk_greeks"]
