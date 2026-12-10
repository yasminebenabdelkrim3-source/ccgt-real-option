"""Gas-fired plant (CCGT) as a real option on the clean spark spread.

Each 12-hour block the operator chooses to run (at minimum or full load) or not.
Constraints: start-up cost (fixed + fuel), minimum up time and minimum down time.
State before block t = (on/off in block t-1, blocks spent in that state, capped).

Five values, from prudent to optimistic:
- intrinsic: dynamic programme on today's forward curve (lockable now with forwards);
- LSMC: non-anticipative policy estimated by least-squares Monte Carlo (Longstaff-Schwartz),
  evaluated on an independent set of paths -> unbiased low estimate of the market value;
- perfect information: dynamic programme on each path knowing the future (upper bound);
- spread option strip: sum of block options with no technical constraint (upper bound).
"""
from dataclasses import dataclass, field

import numpy as np

from ..config import CO2_PER_MWH_TH, PlantConfig
from ..models.simulate import PricePaths


@dataclass
class PlantModel:
    cfg: PlantConfig

    @property
    def n_off(self):
        return max(self.cfg.min_down_blocks, 1)

    @property
    def n_on(self):
        return max(self.cfg.min_up_blocks, 1)

    @property
    def n_states(self):
        return self.n_off + self.n_on

    @property
    def initial_state(self):
        return self.n_off - 1          # off long enough to start

    def is_on(self, s):
        return s >= self.n_off

    def actions(self, s):
        """List of (next_state, run_in_block, start) available from state s."""
        D, U = self.n_off, self.n_on
        if s < D:                                    # off for k = s + 1 blocks
            acts = [(min(s + 1, D - 1), False, False)]
            if s == D - 1:
                acts.append((D, True, True))
        else:                                        # on for k = s - D + 1 blocks
            k = s - D
            acts = [(D + min(k + 1, U - 1), True, False)]
            if k == U - 1:
                acts.append((0, False, False))
        return acts

    def block_economics(self, power, gas, co2):
        """Best running margin per block (EUR), generation (MWh) and fuel (MWh_th) at that load."""
        c = self.cfg
        fuel_cost = gas + CO2_PER_MWH_TH * co2
        best_m = best_g = best_f = None
        for load, eff in [(c.min_load, c.eff_min), (1.0, c.eff_max)]:
            gen = c.capacity_mw * load * c.block_hours
            fuel = gen / eff
            m = gen * (power - c.vom) - fuel * fuel_cost
            if best_m is None:
                best_m, best_g, best_f = m, np.full_like(m, gen), np.full_like(m, fuel)
            else:
                better = m > best_m
                best_m = np.where(better, m, best_m)
                best_g = np.where(better, gen, best_g)
                best_f = np.where(better, fuel, best_f)
        start = self.cfg.start_cost + self.cfg.start_fuel_mwh_th * fuel_cost
        return best_m, best_g, best_f, start

    def cash(self, run, start, margin_t, startcost_t):
        return (margin_t if run else 0.0) - (startcost_t if start else 0.0)


def _dp(model: PlantModel, margin, startcost, df):
    """Backward DP for arrays of shape (n, T); returns value at the initial state, shape (n,)."""
    n, T = margin.shape
    V = np.zeros((n, model.n_states))
    for t in range(T - 1, -1, -1):
        newV = np.empty_like(V)
        for s in range(model.n_states):
            best = None
            for s2, run, start in model.actions(s):
                v = df[t] * model.cash(run, start, margin[:, t], startcost[:, t]) + V[:, s2]
                best = v if best is None else np.maximum(best, v)
            newV[:, s] = best
        V = newV
    return V[:, model.initial_state]


def intrinsic_value(model: PlantModel, paths: PricePaths, rate: float):
    """Intrinsic value and dispatch plan on the forward curve (no uncertainty)."""
    c = paths.curve
    fp = c.power_block()[paths.month, paths.block][None, :]
    fg, fc = c.gas[paths.month][None, :], c.co2[paths.month][None, :]
    margin, gen, fuel, start = model.block_economics(fp, fg, fc)
    df = paths.discount(rate)
    value = float(_dp(model, margin, start, df)[0])
    # recover the plan by a forward pass using the same DP values
    plan = _forward_plan(model, margin[0], start[0], df)
    return value, {"run": plan[0], "start": plan[1], "gen": plan[0] * gen[0], "fuel": plan[0] * fuel[0]}


def _forward_plan(model, margin, startcost, df):
    T = len(margin)
    V = np.zeros((T + 1, model.n_states))
    for t in range(T - 1, -1, -1):
        for s in range(model.n_states):
            V[t, s] = max(df[t] * model.cash(r, st, margin[t], startcost[t]) + V[t + 1, s2]
                          for s2, r, st in model.actions(s))
    run = np.zeros(T, dtype=bool); start = np.zeros(T, dtype=bool)
    s = model.initial_state
    for t in range(T):
        s2, r, st = max(model.actions(s),
                        key=lambda a: df[t] * model.cash(a[1], a[2], margin[t], startcost[t]) + V[t + 1, a[0]])
        run[t], start[t], s = r, st, s2
    return run, start


def perfect_information_value(model: PlantModel, paths: PricePaths, rate: float):
    margin, _, _, start = model.block_economics(paths.power, paths.gas, paths.co2)
    v = _dp(model, margin, start, paths.discount(rate))
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))


def spread_option_strip(model: PlantModel, paths: PricePaths, rate: float):
    margin, *_ = model.block_economics(paths.power, paths.gas, paths.co2)
    v = (np.maximum(margin, 0.0) * paths.discount(rate)[None, :]).sum(axis=1)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))


# ---------------------------------------------------------------- LSMC
def _basis(paths: PricePaths, t: int, scale):
    p, g, c = paths.power[:, t] / scale[0], paths.gas[:, t] / scale[1], paths.co2[:, t] / scale[2]
    one = np.ones_like(p)
    return np.column_stack([one, p, g, c, p * p, g * g, c * c, p * g, p * c, g * c])


@dataclass
class LSMCPolicy:
    betas: list = field(default_factory=list)   # betas[t][s'] -> regression coefficients or None
    scale: tuple = (1.0, 1.0, 1.0)


def lsmc_fit(model: PlantModel, paths: PricePaths, rate: float, ridge: float = 1e-8) -> LSMCPolicy:
    """Backward induction with regression of realised continuation cash flows (Longstaff-Schwartz)."""
    margin, _, _, start = model.block_economics(paths.power, paths.gas, paths.co2)
    df = paths.discount(rate)
    n, T = margin.shape
    scale = (float(paths.power.mean()), float(paths.gas.mean()), float(paths.co2.mean()))
    CF = np.zeros((n, model.n_states))       # realised cash flows from t+1 on, per state entering t+1
    betas = [None] * T
    for t in range(T - 1, -1, -1):
        A = _basis(paths, t, scale)
        AtA = A.T @ A + ridge * np.eye(A.shape[1])
        bt, cont = {}, {}
        for s2 in range(model.n_states):
            if t == T - 1:
                bt[s2], cont[s2] = None, np.zeros(n)
            else:
                b = np.linalg.solve(AtA, A.T @ CF[:, s2])
                bt[s2], cont[s2] = b, A @ b
        betas[t] = bt
        newCF = np.empty_like(CF)
        for s in range(model.n_states):
            acts = model.actions(s)
            imm = [df[t] * model.cash(r, st, margin[:, t], start[:, t]) for _, r, st in acts]
            score = np.column_stack([imm[i] + cont[a[0]] for i, a in enumerate(acts)])
            choice = score.argmax(axis=1)
            realised = np.column_stack([imm[i] + CF[:, a[0]] for i, a in enumerate(acts)])
            newCF[:, s] = realised[np.arange(n), choice]
        CF = newCF
    return LSMCPolicy(betas=betas, scale=scale)


def lsmc_evaluate(model: PlantModel, policy: LSMCPolicy, paths: PricePaths, rate: float):
    """Apply the fitted policy on (independent) paths. Returns per-path value and operations."""
    margin, gen, fuel, start = model.block_economics(paths.power, paths.gas, paths.co2)
    df = paths.discount(rate)
    n, T = margin.shape
    state = np.full(n, model.initial_state)
    value = np.zeros(n)
    run_gen = np.zeros((n, T)); run_fuel = np.zeros((n, T))
    for t in range(T):
        A = _basis(paths, t, policy.scale)
        cont = {s2: (A @ b if b is not None else np.zeros(n)) for s2, b in policy.betas[t].items()}
        new_state = state.copy()
        for s in range(model.n_states):
            idx = np.where(state == s)[0]
            if len(idx) == 0:
                continue
            acts = model.actions(s)
            imm = [df[t] * model.cash(r, st, margin[idx, t], start[idx, t]) for _, r, st in acts]
            score = np.column_stack([imm[i] + cont[a[0]][idx] for i, a in enumerate(acts)])
            ch = score.argmax(axis=1)
            for i, (s2, r, st) in enumerate(acts):
                sel = idx[ch == i]
                value[sel] += df[t] * model.cash(r, st, margin[sel, t], start[sel, t])
                if r:
                    run_gen[sel, t] = gen[sel, t]
                    run_fuel[sel, t] = fuel[sel, t]
                if st:
                    run_fuel[sel, t] += model.cfg.start_fuel_mwh_th
                new_state[sel] = s2
        state = new_state
    return value, {"gen": run_gen, "fuel": run_fuel}


def value_ladder(model: PlantModel, train: PricePaths, test: PricePaths, rate: float):
    intr, plan = intrinsic_value(model, test, rate)
    policy = lsmc_fit(model, train, rate)
    v, ops = lsmc_evaluate(model, policy, test, rate)
    pi, pi_se = perfect_information_value(model, test, rate)
    strip, strip_se = spread_option_strip(model, test, rate)
    lsmc = float(v.mean())
    return {
        "intrinsic": intr,
        "lsmc": lsmc, "lsmc_se": float(v.std(ddof=1) / np.sqrt(len(v))),
        "perfect_information": pi, "perfect_information_se": pi_se,
        "spread_option_strip": strip, "spread_option_strip_se": strip_se,
        "extrinsic": lsmc - intr,
        "extrinsic_share": (lsmc - intr) / lsmc if lsmc > 0 else float("nan"),
    }, policy, v, ops, plan
