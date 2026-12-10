"""Calibration of a mean-reverting process with jumps on a de-seasonalised series.

Steps (applied to residuals x_t after removing seasonality):
1. AR(1) x_{t+1} = a + b x_t + e on the steps not flagged as jumps;
2. jump filter: flag residuals e beyond `threshold` standard deviations, refit, and
   iterate until the set of jumps is stable;
3. mean reversion: kappa = -ln(b) / dt and sigma = std(e) * sqrt(2 kappa / (1 - b^2)),
   with the std corrected for the truncation at the threshold;
4. jumps: intensity = number of jumps / years, size = mean and std of flagged moves.
The test suite checks that the procedure recovers known parameters from a simulated series.
"""
from dataclasses import dataclass, asdict

import numpy as np


@dataclass
class OUJumpFit:
    kappa: float
    sigma: float
    half_life_days: float
    jump_rate: float
    jump_mean: float
    jump_std: float
    n_jumps: int

    def to_dict(self):
        return asdict(self)


def deseasonalise(values: np.ndarray, day_of_year: np.ndarray, weekday: np.ndarray | None = None):
    """Least-squares fit of a level, a linear trend, two annual harmonics and weekday dummies."""
    t = np.arange(len(values)) / 365.0
    w = 2 * np.pi * day_of_year / 365.25
    cols = [np.ones_like(t), t, np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w)]
    if weekday is not None:
        cols += [(weekday == d).astype(float) for d in range(1, 7)]
    A = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(A, values, rcond=None)
    return values - A @ beta, A @ beta


def fit_ou_jump(x: np.ndarray, dt: float, threshold: float = 3.0, max_iter: int = 50) -> OUJumpFit:
    x = np.asarray(x, dtype=float)
    x0, x1 = x[:-1], x[1:]
    jumps = np.zeros(len(x0), dtype=bool)
    for _ in range(max_iter):
        keep = ~jumps
        b, a = np.polyfit(x0[keep], x1[keep], 1)
        resid = x1 - (a + b * x0)              # one-step-ahead surprise, mean reversion removed
        sd = resid[keep].std(ddof=2)
        new = np.abs(resid) > threshold * sd
        if (new == jumps).all():
            break
        jumps = new
    b = float(np.clip(b, 1e-6, 1 - 1e-9))
    kappa = -np.log(b) / dt
    # the threshold truncates the Gaussian tails: correct the std for the truncation
    from scipy.stats import norm
    c = threshold
    trunc = np.sqrt(1 - 2 * c * norm.pdf(c) / (2 * norm.cdf(c) - 1))
    sigma = sd / trunc * np.sqrt(2 * kappa / (1 - b**2))
    years = len(x0) * dt
    sizes = resid[jumps]
    return OUJumpFit(
        kappa=float(kappa), sigma=float(sigma), half_life_days=float(np.log(2) / kappa * 365),
        jump_rate=float(jumps.sum() / years),
        jump_mean=float(sizes.mean()) if len(sizes) else 0.0,
        jump_std=float(sizes.std()) if len(sizes) > 1 else 0.0,
        n_jumps=int(jumps.sum()),
    )
