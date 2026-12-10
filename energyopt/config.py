"""Market and plant assumptions.

Every value tagged [A] is an ILLUSTRATIVE ASSUMPTION chosen to be plausible for
the French market, not market data. The forward curve is a stylised 2027 curve,
not a dated settlement snapshot. Replace these values with a calibration on real
data (ENTSO-E day-ahead, TTF, EUA) and a dated forward snapshot before using the
numbers for anything other than illustrating the method.
"""
from dataclasses import dataclass, field

import numpy as np

CO2_PER_MWH_TH = 0.202  # tCO2 per MWh of natural gas burnt (IPCC default factor)


@dataclass
class ForwardCurve:
    """[A] Monthly forwards for delivery year 2027, Jan -> Dec."""
    power_base: np.ndarray = field(default_factory=lambda: np.array(
        [92, 86, 72, 58, 48, 50, 58, 55, 64, 76, 88, 95], dtype=float))   # EUR/MWh
    peak_premium: np.ndarray = field(default_factory=lambda: np.array(
        [18, 16, 12, 8, 4, 4, 6, 5, 9, 13, 17, 19], dtype=float))         # peak - base
    gas: np.ndarray = field(default_factory=lambda: np.array(
        [33, 33, 31, 28, 27, 27, 27, 27, 28, 30, 32, 33], dtype=float))   # TTF, EUR/MWh_th
    co2: np.ndarray = field(default_factory=lambda: np.full(12, 78.0))    # EUA, EUR/t

    def power_block(self) -> np.ndarray:
        """(12, 2) forwards for the off-peak (col 0) and peak (col 1) 12-hour blocks.

        Base is the average of the two blocks, so off-peak = base - premium / 2.
        """
        peak = self.power_base + self.peak_premium / 2
        off = self.power_base - self.peak_premium / 2
        return np.column_stack([off, peak])


@dataclass
class ModelParams:
    """[A] Price dynamics (per year unless stated). Daily time unit inside the code."""
    # Power, in level (EUR/MWh): base OU factor X + fast spike factor Z
    power_kappa: float = 36.0         # half-life ~7 days
    power_sigma: float = 160.0        # EUR/MWh/sqrt(year) -> stationary std ~19 EUR/MWh
    spike_rate: float = 12.0          # spikes per year (twice as frequent Nov-Feb)
    spike_mean: float = 60.0          # mean spike size, EUR/MWh (exponential)
    spike_kappa: float = 500.0        # spike half-life ~12 hours
    peak_spike_share: float = 0.7     # peak blocks get more of each spike
    # Gas, log one-factor Schwartz with jumps
    gas_kappa: float = 3.0
    gas_sigma: float = 0.55
    gas_jump_rate: float = 2.0
    gas_jump_mean: float = 0.08
    gas_jump_std: float = 0.10
    # CO2, log, almost a random walk
    co2_kappa: float = 0.1
    co2_sigma: float = 0.35
    # Correlation of the diffusive shocks: power, gas, CO2
    corr: np.ndarray = field(default_factory=lambda: np.array(
        [[1.0, 0.6, 0.4], [0.6, 1.0, 0.3], [0.4, 0.3, 1.0]]))
    rate: float = 0.03


@dataclass
class PlantConfig:
    """[A] 400 MW combined-cycle gas turbine, decided on two 12-hour blocks per day."""
    capacity_mw: float = 400.0
    min_load: float = 0.40
    eff_max: float = 0.57             # net efficiency at full load
    eff_min: float = 0.50             # net efficiency at minimum load
    vom: float = 3.0                  # variable O&M, EUR/MWh
    start_cost: float = 40_000.0      # fixed cost per start (wear, auxiliaries), EUR
    start_fuel_mwh_th: float = 600.0  # gas burnt during a start
    min_up_blocks: int = 2            # 24 h minimum run time
    min_down_blocks: int = 2          # 24 h minimum down time
    block_hours: float = 12.0
