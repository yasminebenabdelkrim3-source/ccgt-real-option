# Gas-Fired Plant as a Real Option

[![CI](https://github.com/yasminebenabdelkrim3-source/ccgt-real-option/actions/workflows/ci.yml/badge.svg)](https://github.com/yasminebenabdelkrim3-source/ccgt-real-option/actions/workflows/ci.yml)

**What is a 400 MW combined-cycle gas plant (CCGT) in France worth for delivery year 2027, how much of that value comes from flexibility, and how do you hedge it?**

Every hour a CCGT earns the clean spark spread (power minus gas minus CO2) and only runs when it is positive,
so the plant is a strip of options on that spread, cut down by start-up costs and minimum up / down times.
This project builds the three pieces a trading desk needs to price and hedge it:

1. **Price model**: mean-reverting processes with jumps for power, TTF gas and EUA CO2, correlated, set on the forward curve.
2. **Spread options**: Margrabe, Kirk and Monte Carlo pricers with Greeks and accuracy tests.
3. **Real option**: dynamic programming and least-squares Monte Carlo (LSMC) with operational constraints, then delta hedging with forwards.

> **Illustrative market assumptions.** Every value tagged `[A]` in [`energyopt/config.py`](energyopt/config.py)
> (forward curve, volatilities, jump parameters, plant data) is chosen to be plausible for France, not taken from
> market data. The numbers below show what the method produces; they are not a valuation of a real plant.
> The calibration routine is tested on simulated data with known parameters; running it on ENTSO-E / TTF / EUA
> history is the next step (see [Roadmap](#roadmap)).

## Headline results

All numbers come from `python -m scripts.run_all` (4,000 training paths and 4,000 independent
valuation paths, 730 half-day decisions). Full output: [`results/summary.json`](results/summary.json).

### Plant value, 2027 delivery

| Value | M€ | €/kW | What it represents |
|---|---:|---:|---|
| Intrinsic | 3.2 | 7.9 | Optimal plan on today's forward curve, lockable now with forwards |
| **LSMC** | **18.4** ± 0.2 | **46.0** | Non-anticipative policy, evaluated out of sample: market value of the flexibility |
| Perfect information | 19.0 | 47.5 | Upper bound: knows every future price |
| Spread option strip | 20.6 | 51.6 | Upper bound: no start-up cost, no minimum up / down time |

**Extrinsic value = 83 % of the LSMC value.** With these forwards the clean spark spread is
out of the money most of the time (30% expected load factor, about 10 starts a year), so the
plant earns most of its value by reacting to price moves, not from the plan that can be locked in today.

![Value ladder](results/value_ladder.png)

### Sensitivities (LSMC value, M€)

| Start-up cost (k€) | 0 | 40 | 100 | 200 |
|---|---:|---:|---:|---:|
| LSMC | 19.1 | 18.4 | 17.5 | 16.4 |

| Power volatility (× base) | 0.5 | 1.0 | 1.5 |
|---|---:|---:|---:|
| LSMC | 14.6 | 18.4 | 25.4 |

| Power-gas correlation | 0.3 | 0.6 | 0.9 |
|---|---:|---:|---:|
| LSMC | 19.9 | 18.4 | 16.8 |

The more rigid the plant, the lower the value; more power volatility raises it; higher power-gas correlation
lowers it, because the spread moves less. The intrinsic value does not depend on volatility or correlation at all.

### Hedging the plant with monthly forwards

| Strategy | P&L std (M€) | CVaR 5 % (M€) | Variance reduction |
|---|---:|---:|---:|
| Unhedged | 12.7 | -17.0 | n/a |
| Static intrinsic hedge (sell today's plan) | 7.7 | -11.3 | 63% |
| Static LSMC delta hedge | 6.1 | -8.8 | 77% |

The LSMC deltas (expected generation and fuel per month and block, by the envelope theorem) hedge better than the
intrinsic plan because they include the volume the plant is expected to run when spreads move into the money.
What is left is gamma, spikes and the hourly profile, which monthly forwards cannot hedge.

![Hedging](results/hedging.png)

### Spread option pricers

Kirk vs Monte Carlo (1 M paths, antithetic + Margrabe control variate), F1 = 60, F2 = 50, σ1 = 50 %, σ2 = 30 %, T = 1 year:

| ρ | K | Kirk | Monte Carlo | Kirk error |
|---|---:|---:|---:|---:|
| 0.3 | 0 | 16.554 | 16.554 ± 0.000 | +0.00 % |
| 0.3 | 5 | 13.855 | 13.854 ± 0.002 | +0.01 % |
| 0.3 | 10 | 11.551 | 11.547 ± 0.002 | +0.03 % |
| 0.3 | 20 | 7.976 | 7.970 ± 0.004 | +0.08 % |
| 0.6 | 0 | 14.594 | 14.594 ± 0.000 | +0.00 % |
| 0.6 | 5 | 11.847 | 11.846 ± 0.002 | +0.01 % |
| 0.6 | 10 | 9.584 | 9.582 ± 0.002 | +0.03 % |
| 0.6 | 20 | 6.262 | 6.253 ± 0.004 | +0.14 % |
| 0.9 | 0 | 12.099 | 12.099 ± 0.000 | +0.00 % |
| 0.9 | 5 | 9.227 | 9.229 ± 0.002 | -0.03 % |
| 0.9 | 10 | 7.055 | 7.039 ± 0.002 | +0.23 % |
| 0.9 | 20 | 4.216 | 4.141 ± 0.004 | +1.83 % |

Kirk is accurate to a few basis points for small strikes and degrades when the strike is large and the
correlation high, which is where the lognormal approximation of F2 + K breaks down.

- Margrabe exact 14.594 vs plain Monte Carlo 14.588 ± 0.017.
- Variance reduction: at 100,000 paths the standard error falls from 0.066 (plain) to 0.0050 (antithetic + control variate), and decreases as 1/√N.
- Clean spark spread call on the Dec-27 peak block (three assets, gas + CO2 basket matched to a lognormal, then Kirk):
  21.11 €/MWh vs Monte Carlo 21.05 ± 0.01 (forward spread 15.96).

Dynamic delta hedge of a short spread option with Kirk deltas (hedging error std as % of the option price):
monthly 18.4 %, weekly 9.0 %, daily 4.1 %.

### Calibration check

The calibration routine (AR(1) with an iterative 3σ jump filter) applied to 15 years of a simulated series with known parameters:

| Parameter | True | Fitted |
|---|---:|---:|
| κ (per year) | 20.0 | 20.2 |
| σ | 0.80 | 0.80 |
| Jump intensity (per year) | 8.0 | 8.3 |
| Mean jump size | 1.50 | 1.35 |

The mean jump size is slightly underestimated because the smallest jumps hide inside the diffusion.

![Prices](results/prices.png)

## Method

**Prices** on two 12-hour blocks a day (off-peak, peak):
- power in level, so negative prices are possible: P = F(month, block) + X + w·Z, with X an Ornstein-Uhlenbeck factor (half-life about a week) and Z a spike factor (exponential jumps, half-life about 12 hours, twice as frequent in winter);
- gas and CO2 in log: one-factor Schwartz model, with jumps for gas; CO2 is close to a random walk;
- correlated diffusive shocks (Cholesky); the valuation date is one year before delivery;
- every month (and power block) is shifted or scaled so that its average across paths equals the forward: the dynamics come from the model, the level from the curve.

**Plant**: 400 MW, minimum load 40 %, efficiency 57 % at full load and 50 % at minimum load, VOM 3 €/MWh,
start-up cost 40 k€ plus 600 MWh of gas, minimum up and down time 24 h. State = on/off and time in that state.
Each block the plant picks the better of minimum and full load when it runs.

**LSMC**: backward induction; for each state the realised future cash flows are regressed on a
second-order polynomial of current power, gas and CO2 prices (Longstaff-Schwartz). The policy is fitted on one set of
paths and applied to an independent set, so the LSMC value is a low-biased estimate.

## Tests

`python -m pytest -q` runs 17 tests in a few seconds, including:
- Margrabe = Monte Carlo within 3 standard errors; Kirk → Margrabe when K → 0; put-call parity;
- the control variate cuts the standard error by more than 5;
- the three-asset moment-matching approximation is within 3 % of Monte Carlo;
- simulated monthly averages equal the forwards; calibration recovers known parameters;
- a plant without constraints is worth exactly the spread option strip;
- intrinsic ≤ LSMC ≤ perfect information ≤ strip; minimum up and down times are respected;
- delta hedging reduces the plant P&L variance; dynamic hedge error shrinks with rebalancing.

## Run it
```bash
pip install -r requirements.txt
python -m pytest -q
python -m scripts.run_all          # ~30 s, writes results/
```

## Roadmap
- [ ] Calibrate on real data: French day-ahead (ENTSO-E Transparency), TTF and EUA, 2023-2025 as base and 2022 as a stress scenario.
- [ ] Replace the stylised curve with a dated forward snapshot.
- [ ] Rolling intrinsic value and a dynamic (monthly re-hedged) delta strategy for the plant.
- [ ] Backtest of the hedge on 2023-2024 realised prices; P&L attribution (delta, gamma, time, re-dispatch).
- [ ] Hourly time step on one month to measure the error of the two-block simplification.

## Structure
```
energyopt/config.py           assumptions (tagged [A])
energyopt/models/             simulate.py (joint price paths), calibration.py (OU + jumps fit)
energyopt/pricing/            spread.py (Margrabe, Kirk, 3-asset Kirk, Monte Carlo), greeks.py
energyopt/plant/dispatch.py   DP, LSMC, perfect information, option strip
energyopt/hedging/            static.py (forward deltas, hedge P&L), dynamic.py (Kirk delta hedge)
scripts/run_all.py            every study -> results/
tests/
```

## License
MIT
