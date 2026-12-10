import numpy as np

from energyopt.config import ForwardCurve, ModelParams, PlantConfig
from energyopt.hedging import delta_hedge_spread_option, forward_deltas, hedge_payoff, hedge_report
from energyopt.models import simulate_prices
from energyopt.plant import PlantModel, value_ladder

MP = ModelParams()


def test_hedge_payoff_has_zero_mean():
    p = simulate_prices(ForwardCurve(), MP, 400, seed=3)
    vol = {"power": np.full((12, 2), 100.0), "gas": np.full(12, 50.0), "co2": np.full(12, 10.0)}
    pay = hedge_payoff(p, vol, MP.rate)
    assert abs(pay.mean()) < 0.05 * pay.std()  # forwards are fair: zero expected payoff


def test_delta_hedge_reduces_plant_risk():
    tr, te = simulate_prices(ForwardCurve(), MP, 600, 1), simulate_prices(ForwardCurve(), MP, 600, 2)
    _, _, v, ops, _ = value_ladder(PlantModel(PlantConfig()), tr, te, MP.rate)
    d = forward_deltas(te, ops["gen"], ops["fuel"], MP.rate)
    rep = hedge_report(v, {"delta": hedge_payoff(te, d, MP.rate)})
    assert rep["delta"]["variance_reduction"] > 0.5


def test_dynamic_hedge_error_shrinks_with_rebalancing():
    args = (60, 50, 3, 0.5, 0.3, 0.6, 1.0)
    monthly = delta_hedge_spread_option(*args, n_rebal=12, n_paths=4000).std()
    daily = delta_hedge_spread_option(*args, n_rebal=252, n_paths=4000).std()
    assert daily < monthly / 2
