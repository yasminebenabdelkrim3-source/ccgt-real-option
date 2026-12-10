"""Joint simulation of power, gas and CO2 prices on 12-hour blocks.

Power (level, so negative prices are allowed):
    P_t = F_power(month, block) + X_t + w_block * Z_t
    dX = -kappa_X X dt + sigma_X dW^P              (normal regime, half-life ~ days)
    dZ = -kappa_Z Z dt + J dN,  J ~ Exp(mean)        (spikes, half-life ~ hours)
Gas and CO2 (log, one-factor Schwartz, gas with jumps):
    ln G_t = g(t) + Y_t,  dY = -kappa_G Y dt + sigma_G dW^G + J^G dN^G
The diffusive shocks dW^P, dW^G, dW^C are correlated through a Cholesky factor.
Finally every price is shifted (power, additively) or scaled (gas, CO2) so that the
average over scenarios of each month (and power block) equals the forward:
the dynamics come from the model, the level comes from the curve.
"""
from dataclasses import dataclass

import numpy as np

from ..config import ForwardCurve, ModelParams

DAYS = 365
BLOCKS_PER_DAY = 2
DT = 1.0 / (DAYS * BLOCKS_PER_DAY)          # years per block
SPIKE_WEIGHT = np.array([0.6, 1.4])          # off-peak, peak (average 1)


def time_grid(year: int = 2027):
    """Month (0..11) and block (0 = off-peak, 1 = peak) of each of the 730 steps."""
    days = np.arange(DAYS)
    month_of_day = (np.datetime64(f"{year}-01-01") + days).astype("datetime64[M]").astype(int) % 12
    month = np.repeat(month_of_day, BLOCKS_PER_DAY)
    block = np.tile(np.arange(BLOCKS_PER_DAY), DAYS)
    return month, block


@dataclass
class PricePaths:
    power: np.ndarray       # (n_paths, n_steps) EUR/MWh
    gas: np.ndarray         # (n_paths, n_steps) EUR/MWh_th
    co2: np.ndarray         # (n_paths, n_steps) EUR/t
    month: np.ndarray       # (n_steps,)
    block: np.ndarray       # (n_steps,)
    curve: ForwardCurve

    @property
    def n_paths(self) -> int:
        return self.power.shape[0]

    @property
    def n_steps(self) -> int:
        return self.power.shape[1]

    def discount(self, rate: float) -> np.ndarray:
        return np.exp(-rate * DT * (np.arange(self.n_steps) + 0.5))


def _ou_step(kappa: float, sigma: float):
    a = np.exp(-kappa * DT)
    s = sigma * np.sqrt((1 - a**2) / (2 * kappa)) if kappa > 0 else sigma * np.sqrt(DT)
    return a, s


def simulate_prices(curve: ForwardCurve, params: ModelParams, n_paths: int, seed: int,
                    antithetic: bool = True, lead_time: float = 1.0) -> PricePaths:
    """Simulate the delivery year. Valuation date = `lead_time` years before delivery
    starts, so the factors start from their distribution after `lead_time` years."""
    rng = np.random.default_rng(seed)
    month, block = time_grid()
    n = len(month)
    half = (n_paths + 1) // 2 if antithetic else n_paths

    chol = np.linalg.cholesky(params.corr)
    eps = rng.standard_normal((half, n, 3)) @ chol.T
    if antithetic:
        eps = np.concatenate([eps, -eps])[:n_paths]
    # jumps are not antithetic: draw them for every path
    winter = np.isin(month, [0, 1, 10, 11])
    spike_rate = params.spike_rate * np.where(winter, 2.0, 1.0) / (1 + 4 / 12)  # keeps the yearly average
    spike_hit = rng.random((n_paths, n)) < spike_rate * DT
    spike_size = rng.exponential(params.spike_mean, (n_paths, n)) * spike_hit
    gas_hit = rng.random((n_paths, n)) < params.gas_jump_rate * DT
    gas_jump = rng.normal(params.gas_jump_mean, params.gas_jump_std, (n_paths, n)) * gas_hit

    ax, sx = _ou_step(params.power_kappa, params.power_sigma)
    az = np.exp(-params.spike_kappa * DT)
    ag, sg = _ou_step(params.gas_kappa, params.gas_sigma)
    ac, sc = _ou_step(params.co2_kappa, params.co2_sigma)

    X = np.zeros((n_paths, n)); Z = np.zeros((n_paths, n))
    Yg = np.zeros((n_paths, n)); Yc = np.zeros((n_paths, n))
    # starting point: OU factors after `lead_time` years, correlated shocks
    sd0 = [np.sqrt(sig**2 * (1 - np.exp(-2 * k * lead_time)) / (2 * k))
           for k, sig in [(params.power_kappa, params.power_sigma), (params.gas_kappa, params.gas_sigma),
                          (params.co2_kappa, params.co2_sigma)]]
    e0 = rng.standard_normal((half, 3)) @ chol.T
    if antithetic:
        e0 = np.concatenate([e0, -e0])[:n_paths]
    X[:, 0], Yg[:, 0], Yc[:, 0] = (e0 * sd0).T
    for t in range(1, n):
        X[:, t] = ax * X[:, t - 1] + sx * eps[:, t, 0]
        Z[:, t] = az * Z[:, t - 1] + spike_size[:, t]
        Yg[:, t] = ag * Yg[:, t - 1] + sg * eps[:, t, 1] + gas_jump[:, t]
        Yc[:, t] = ac * Yc[:, t - 1] + sc * eps[:, t, 2]

    fp = curve.power_block()[month, block]
    power = fp[None, :] + X + SPIKE_WEIGHT[block][None, :] * Z
    gas = curve.gas[month][None, :] * np.exp(Yg)
    co2 = curve.co2[month][None, :] * np.exp(Yc)

    # Risk-neutral level: match the forward curve month by month (and block by block for power)
    for m in range(12):
        cols = month == m
        gas[:, cols] *= curve.gas[m] / gas[:, cols].mean()
        co2[:, cols] *= curve.co2[m] / co2[:, cols].mean()
        for b in range(BLOCKS_PER_DAY):
            cb = cols & (block == b)
            power[:, cb] += curve.power_block()[m, b] - power[:, cb].mean()

    return PricePaths(power=power, gas=gas, co2=co2, month=month, block=block, curve=curve)
