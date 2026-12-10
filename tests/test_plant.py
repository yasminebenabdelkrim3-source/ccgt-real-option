from dataclasses import replace

import numpy as np
import pytest

from energyopt.config import ForwardCurve, ModelParams, PlantConfig
from energyopt.models import simulate_prices
from energyopt.plant import PlantModel, value_ladder

MP = ModelParams()


@pytest.fixture(scope="module")
def paths():
    return simulate_prices(ForwardCurve(), MP, 600, seed=11), simulate_prices(ForwardCurve(), MP, 600, seed=12)


def test_unconstrained_plant_equals_option_strip(paths):
    cfg = replace(PlantConfig(), start_cost=0.0, start_fuel_mwh_th=0.0, min_up_blocks=1, min_down_blocks=1)
    lad, *_ = value_ladder(PlantModel(cfg), *paths, MP.rate)
    assert lad["lsmc"] == pytest.approx(lad["spread_option_strip"], rel=1e-9)
    assert lad["perfect_information"] == pytest.approx(lad["spread_option_strip"], rel=1e-9)


def test_value_ladder_is_ordered(paths):
    lad, *_ = value_ladder(PlantModel(PlantConfig()), *paths, MP.rate)
    assert lad["intrinsic"] <= lad["lsmc"] + 3 * lad["lsmc_se"]
    assert lad["lsmc"] <= lad["perfect_information"]
    assert lad["perfect_information"] <= lad["spread_option_strip"]


def test_constraints_reduce_value(paths):
    loose, *_ = value_ladder(PlantModel(replace(PlantConfig(), start_cost=0.0)), *paths, MP.rate)
    tight, *_ = value_ladder(PlantModel(replace(PlantConfig(), start_cost=200_000.0)), *paths, MP.rate)
    assert tight["perfect_information"] < loose["perfect_information"]
    assert tight["intrinsic"] <= loose["intrinsic"]


def test_min_up_time_respected(paths):
    cfg = replace(PlantConfig(), min_up_blocks=4, min_down_blocks=3)
    _, _, _, ops, _ = value_ladder(PlantModel(cfg), *paths, MP.rate)
    on = ops["gen"] > 0
    for row in on[:50]:
        changes = np.flatnonzero(np.diff(row.astype(int))) + 1
        runs = np.diff(np.concatenate([[0], changes, [len(row)]]))
        states = row[np.concatenate([[0], changes])]
        inner = slice(1, -1)  # first and last runs can be cut by the horizon
        assert (runs[inner][states[inner]] >= 4).all()
        assert (runs[inner][~states[inner]] >= 3).all()
