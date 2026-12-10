"""Static forward hedges of the plant.

Hedge instruments: monthly forwards for power (off-peak and peak blocks), gas and CO2,
struck at today's forward and settled block by block against the spot.

Deltas are pathwise (envelope theorem: the policy is held fixed when a forward moves):
- power is shifted additively by its forward, so dV/dF_power(m, b) = E[sum df * generation];
- gas and CO2 are scaled by their forward, so dV/dF_gas(m) = -E[sum df * fuel * G / F_gas(m)].
The forward volume (MW-equivalent per block) that offsets each delta follows.
"""
import numpy as np

from ..config import CO2_PER_MWH_TH
from ..models.simulate import PricePaths


def forward_deltas(paths: PricePaths, gen: np.ndarray, fuel: np.ndarray, rate: float):
    """Volumes per block for each forward: power (12, 2) MWh sold, gas (12,) MWh_th bought,
    CO2 (12,) t bought. gen and fuel are (n_paths, T) or (T,) for a deterministic plan."""
    gen, fuel = np.atleast_2d(gen), np.atleast_2d(fuel)
    df = paths.discount(rate)
    c = paths.curve
    is_det = gen.shape[0] == 1
    g_rel = np.ones((1, paths.n_steps)) if is_det else paths.gas / c.gas[paths.month][None, :]
    c_rel = np.ones((1, paths.n_steps)) if is_det else paths.co2 / c.co2[paths.month][None, :]
    power = np.zeros((12, 2)); gas = np.zeros(12); co2 = np.zeros(12)
    for m in range(12):
        cols = paths.month == m
        dsum = df[cols].sum()
        gas[m] = (df[cols] * (fuel[:, cols] * g_rel[:, cols]).mean(axis=0)).sum() / dsum
        co2[m] = CO2_PER_MWH_TH * (df[cols] * (fuel[:, cols] * c_rel[:, cols]).mean(axis=0)).sum() / dsum
        for b in range(2):
            cb = cols & (paths.block == b)
            power[m, b] = (df[cb] * gen[:, cb].mean(axis=0)).sum() / df[cb].sum()
    return {"power": power, "gas": gas, "co2": co2}


def hedge_payoff(paths: PricePaths, vol: dict, rate: float) -> np.ndarray:
    """Discounted payoff per path of selling power and buying gas and CO2 forward."""
    df = paths.discount(rate)
    c = paths.curve
    fp = c.power_block()[paths.month, paths.block]
    q_p = vol["power"][paths.month, paths.block]
    q_g, q_c = vol["gas"][paths.month], vol["co2"][paths.month]
    pnl = (q_p * (fp[None, :] - paths.power)
           + q_g * (paths.gas - c.gas[paths.month][None, :])
           + q_c * (paths.co2 - c.co2[paths.month][None, :]))
    return (pnl * df[None, :]).sum(axis=1)


def _risk(x, alpha=0.05):
    q = np.quantile(x, alpha)
    return {"mean": float(x.mean()), "std": float(x.std(ddof=1)),
            "var_5": float(q), "cvar_5": float(x[x <= q].mean())}


def hedge_report(plant_value: np.ndarray, strategies: dict) -> dict:
    """Risk of the plant P&L (value minus its mean) with each hedge payoff added."""
    base = plant_value - plant_value.mean()
    out = {"unhedged": _risk(base)}
    for name, payoff in strategies.items():
        out[name] = _risk(base + payoff)
        out[name]["variance_reduction"] = float(1 - (base + payoff).var() / base.var())
    return out
