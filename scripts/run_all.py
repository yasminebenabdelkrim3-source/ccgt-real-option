"""Run every study and write results/summary.json and the figures.

    python -m scripts.run_all              # full run (~1-2 minutes)
    python -m scripts.run_all --quick      # small run for CI
"""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from energyopt.config import CO2_PER_MWH_TH, ForwardCurve, ModelParams, PlantConfig
from energyopt.hedging import delta_hedge_spread_option, forward_deltas, hedge_payoff, hedge_report
from energyopt.models import fit_ou_jump, simulate_prices
from energyopt.plant import PlantModel, value_ladder
from energyopt.pricing import kirk, kirk_css, kirk_greeks, margrabe, mc_css, mc_spread

BLUE, ORANGE, RED, GREEN, GREY = "#1f4e79", "#f0a63a", "#c0504d", "#2e7d32", "#8f929c"


def calibration_check(seed=0):
    """Fit the calibration routine on a series simulated with known parameters."""
    rng = np.random.default_rng(seed)
    true = dict(kappa=20.0, sigma=0.8, jump_rate=8.0, jump_mean=1.5)
    dt, n = 1 / 365, 365 * 15
    a = np.exp(-true["kappa"] * dt)
    s = true["sigma"] * np.sqrt((1 - a**2) / (2 * true["kappa"]))
    x = np.zeros(n)
    for t in range(1, n):
        jump = rng.exponential(true["jump_mean"]) if rng.random() < true["jump_rate"] * dt else 0.0
        x[t] = a * x[t - 1] + s * rng.standard_normal() + jump
    fit = fit_ou_jump(x, dt).to_dict()
    return {k: {"true": v, "fitted": fit[k]} for k, v in true.items()}


def pricing_study(quick):
    n = 100_000 if quick else 1_000_000
    F1, F2, s1, s2, T = 60.0, 50.0, 0.5, 0.3, 1.0
    table = []
    for rho in [0.3, 0.6, 0.9]:
        for K in [0.0, 5.0, 10.0, 20.0]:
            mc = mc_spread(F1, F2, K, s1, s2, rho, T, n_paths=n, seed=1)
            k = float(kirk(F1, F2, K, s1, s2, rho, T))
            table.append({"rho": rho, "K": K, "kirk": k, "mc": mc.price, "mc_se": mc.std_error,
                          "kirk_error_pct": 100 * (k - mc.price) / mc.price})
    m_exact = float(margrabe(F1, F2, s1, s2, 0.6, T))
    m_mc = mc_spread(F1, F2, 0.0, s1, s2, 0.6, T, n_paths=n, seed=2, control_variate=False)
    convergence = []
    for npaths in [1_000, 10_000, 100_000]:
        a = mc_spread(F1, F2, 5.0, s1, s2, 0.6, T, n_paths=npaths, seed=3, antithetic=False, control_variate=False)
        b = mc_spread(F1, F2, 5.0, s1, s2, 0.6, T, n_paths=npaths, seed=3)
        convergence.append({"n_paths": npaths, "se_plain": a.std_error, "se_antithetic_cv": b.std_error})
    # Clean spark spread call on the Dec-27 peak block, one year to expiry, [A] implied vols
    c, eff = ForwardCurve(), PlantConfig().eff_max
    rho = ModelParams().corr
    args = (c.power_block()[11, 1], c.gas[11], c.co2[11], 1 / eff, CO2_PER_MWH_TH / eff, PlantConfig().vom,
            0.35, 0.45, 0.35, rho, 1.0)
    css_mc = mc_css(*args, n_paths=n, seed=4)
    css = {"forward_css": args[0] - args[3] * args[1] - args[4] * args[2] - args[5],
           "kirk_moment_matched": float(kirk_css(*args)), "mc": css_mc.price, "mc_se": css_mc.std_error}
    return {"kirk_vs_mc": table,
            "margrabe": {"exact": m_exact, "mc": m_mc.price, "mc_se": m_mc.std_error},
            "mc_convergence": convergence, "greeks_example": kirk_greeks(F1, F2, 5.0, s1, s2, 0.6, T),
            "css_dec27_peak": css}


def plant_study(n_paths, mp, curve, cfg):
    tr = simulate_prices(curve, mp, n_paths, seed=101)
    te = simulate_prices(curve, mp, n_paths, seed=202)
    model = PlantModel(cfg)
    ladder, policy, v, ops, plan = value_ladder(model, tr, te, mp.rate)
    return tr, te, ladder, v, ops, plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    n_paths = 600 if args.quick else 4000
    n_sens = 400 if args.quick else 2000
    mp, curve, cfg = ModelParams(), ForwardCurve(), PlantConfig()

    summary = {"settings": {"n_paths_train": n_paths, "n_paths_test": n_paths, "steps": 730,
                            "note": "illustrative assumptions, see energyopt/config.py"}}
    summary["calibration_check"] = calibration_check()
    summary["pricing"] = pricing_study(args.quick)

    tr, te, ladder, v, ops, plan = plant_study(n_paths, mp, curve, cfg)
    mw = cfg.capacity_mw * 1000
    summary["value_ladder_eur"] = ladder
    summary["value_ladder_eur_per_kw"] = {k: ladder[k] / mw for k in
                                          ["intrinsic", "lsmc", "perfect_information", "spread_option_strip"]}
    summary["operations"] = {
        "expected_generation_gwh": float(ops["gen"].sum(axis=1).mean() / 1e3),
        "load_factor": float(ops["gen"].sum(axis=1).mean() / (cfg.capacity_mw * 8760)),
        "expected_starts": float(((ops["gen"][:, 1:] > 0) & (ops["gen"][:, :-1] == 0)).sum(axis=1).mean()
                                 + (ops["gen"][:, 0] > 0).mean()),
        "intrinsic_generation_gwh": float(plan["gen"].sum() / 1e3),
    }

    # Sensitivities of the extrinsic value
    sens = {"start_cost": [], "power_vol_scale": [], "power_gas_corr": []}
    for sc in [0.0, 40_000.0, 100_000.0, 200_000.0]:
        lad = plant_study(n_sens, mp, curve, replace(cfg, start_cost=sc))[2]
        sens["start_cost"].append({"x": sc, "lsmc": lad["lsmc"], "intrinsic": lad["intrinsic"]})
    for scale in [0.5, 1.0, 1.5]:
        lad = plant_study(n_sens, replace(mp, power_sigma=mp.power_sigma * scale), curve, cfg)[2]
        sens["power_vol_scale"].append({"x": scale, "lsmc": lad["lsmc"], "intrinsic": lad["intrinsic"]})
    for rho in [0.3, 0.6, 0.9]:
        corr = mp.corr.copy(); corr[0, 1] = corr[1, 0] = rho
        lad = plant_study(n_sens, replace(mp, corr=corr), curve, cfg)[2]
        sens["power_gas_corr"].append({"x": rho, "lsmc": lad["lsmc"], "intrinsic": lad["intrinsic"]})
    summary["sensitivities_eur"] = sens

    # Hedging
    d_intr = forward_deltas(te, plan["gen"], plan["fuel"], mp.rate)
    d_lsmc = forward_deltas(te, ops["gen"], ops["fuel"], mp.rate)
    pay_i, pay_l = hedge_payoff(te, d_intr, mp.rate), hedge_payoff(te, d_lsmc, mp.rate)
    summary["hedging_plant_eur"] = hedge_report(v, {"static_intrinsic": pay_i, "static_lsmc_delta": pay_l})
    dyn = []
    for n_rebal, label in [(12, "monthly"), (52, "weekly"), (252, "daily")]:
        err = delta_hedge_spread_option(60, 50, 5, 0.5, 0.3, 0.6, 1.0, n_rebal, n_paths=4000 if args.quick else 20000)
        dyn.append({"rebalancing": label, "mean_error": float(err.mean()), "std_error": float(err.std()),
                    "std_as_pct_of_price": float(100 * err.std() / kirk(60, 50, 5, 0.5, 0.3, 0.6, 1.0))})
    summary["dynamic_delta_hedge_spread_option"] = dyn

    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # ------------------------------------------------------------ figures
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    days = np.arange(te.n_steps) / 2
    for i in range(3):
        ax[0].plot(days, te.power[i], lw=0.6, alpha=0.8)
    pb = curve.power_block()
    ax[0].plot(days[::2], pb[te.month[::2], 1], color="k", lw=1.2, label="peak forward")
    ax[0].plot(days[::2], pb[te.month[::2], 0], color="k", lw=1.2, ls="--", label="off-peak forward")
    ax[0].set_title("Simulated power, 3 paths (EUR/MWh)"); ax[0].set_xlabel("day of 2027"); ax[0].legend()
    for i in range(3):
        ax[1].plot(days, te.gas[i], lw=0.8)
    ax[1].plot(days, curve.gas[te.month], color="k", lw=1)
    ax[1].set_title("Simulated TTF gas, 3 paths (EUR/MWh_th)"); ax[1].set_xlabel("day of 2027")
    css = te.power - (te.gas + CO2_PER_MWH_TH * te.co2) / cfg.eff_max - cfg.vom
    ax[2].hist(np.clip(css.ravel(), -150, 200), bins=100, color=BLUE, alpha=0.8)
    ax[2].axvline(0, color=RED)
    ax[2].set_title(f"Clean spark spread per block (EUR/MWh), {100*(css>0).mean():.0f}% in the money")
    fig.tight_layout(); fig.savefig(out / "prices.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
    labels = ["Intrinsic", "LSMC", "Perfect info", "Option strip"]
    vals = [ladder[k] / 1e6 for k in ["intrinsic", "lsmc", "perfect_information", "spread_option_strip"]]
    ax[0].bar(labels, vals, color=[GREY, ORANGE, BLUE, BLUE])
    for i, val in enumerate(vals):
        ax[0].text(i, val, f"{val:.1f}", ha="center", va="bottom")
    ax[0].set_title(f"Plant value 2027 (M EUR), extrinsic = {100*ladder['extrinsic_share']:.0f}% of LSMC")
    xs = [s["x"] / 1000 for s in sens["start_cost"]]
    ax[1].plot(xs, [s["lsmc"] / 1e6 for s in sens["start_cost"]], "o-", color=ORANGE, label="LSMC")
    ax[1].plot(xs, [s["intrinsic"] / 1e6 for s in sens["start_cost"]], "o-", color=GREY, label="Intrinsic")
    ax[1].set_xlabel("start-up cost (k EUR per start)"); ax[1].set_ylabel("M EUR")
    ax[1].set_title("Value vs start-up cost"); ax[1].legend()
    fig.tight_layout(); fig.savefig(out / "value_ladder.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    base = (v - v.mean()) / 1e6
    ax.hist(base, bins=60, alpha=0.5, color=GREY, label="unhedged")
    ax.hist(base + pay_i / 1e6, bins=60, alpha=0.5, color=BLUE, label="static intrinsic hedge")
    ax.hist(base + pay_l / 1e6, bins=60, alpha=0.5, color=ORANGE, label="LSMC delta hedge")
    ax.set_title("Plant P&L around its expected value (M EUR)"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "hedging.png", dpi=120); plt.close(fig)

    lad = ladder
    print(f"Intrinsic {lad['intrinsic']/1e6:.2f} | LSMC {lad['lsmc']/1e6:.2f} ± {lad['lsmc_se']/1e6:.2f} | "
          f"perfect info {lad['perfect_information']/1e6:.2f} | strip {lad['spread_option_strip']/1e6:.2f} M EUR; "
          f"extrinsic share {lad['extrinsic_share']:.1%}")
    for k, r in summary["hedging_plant_eur"].items():
        print(k, f"std {r['std']/1e6:.2f} M EUR, CVaR5 {r['cvar_5']/1e6:.2f}",
              f"var. red. {r.get('variance_reduction', 0):.0%}")


if __name__ == "__main__":
    main()
