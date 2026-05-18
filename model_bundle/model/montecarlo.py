

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

CALIB = json.loads((Path(__file__).resolve().parent.parent / "data" / "calibration.json").read_text())


# Býr til random macro paths (hús, verðbólga, laun, vextir) með fylgni.
def simulate_macro_paths(n_paths: int, n_months: int,
                         calib: dict = CALIB,
                         seed: Optional[int] = 42,
                         shock_year: Optional[int] = None,
                         shock_pct: float = 0.0) -> dict:


    rng = np.random.default_rng(seed)

    mu_p_y, sig_p_y = calib["mu_p_real"], calib["sig_p_real"]
    mu_pi_y, sig_pi_y = calib["mu_pi"], calib["sig_pi"]
    mu_w_y, sig_w_y = calib["mu_w_real"], calib["sig_w_real"]
    mu_i_y, sig_i_y = calib["mu_i_unindexed"], calib["sig_i_unindexed"]
    rho_p_pi = calib.get("rho_p_pi", -0.4)
    rho_p_w = calib.get("rho_p_w", 0.5)
    rho_p_i = calib.get("rho_p_i", -0.4)
    rho_pi_i = 0.5
    rho_pi_w = 0.4


    cov = np.array([
        [1.0,        rho_p_pi,  rho_p_w,   rho_p_i],
        [rho_p_pi,   1.0,       rho_pi_w,  rho_pi_i],
        [rho_p_w,    rho_pi_w,  1.0,       0.0],
        [rho_p_i,    rho_pi_i,  0.0,       1.0],
    ])
    eigvals = np.linalg.eigvalsh(cov)
    if (eigvals < 0).any():
        cov = cov + np.eye(4) * (abs(eigvals.min()) + 1e-3)
    L = np.linalg.cholesky(cov)

    dt = 1/12
    mu_arr = np.array([mu_p_y, mu_pi_y, mu_w_y, mu_i_y])
    sig_arr = np.array([sig_p_y, sig_pi_y, sig_w_y, sig_i_y])

    ito_correction = np.array([0.5 * sig_p_y**2, 0.0, 0.5 * sig_w_y**2, 0.0])
    drifts = (mu_arr - ito_correction) * dt
    vols = sig_arr * np.sqrt(dt)

    Z = rng.standard_normal((n_paths, n_months, 4))
    eps = Z @ L.T
    increments = drifts + vols * eps


    kappa = 0.4
    theta = mu_i_y
    sig_cir_y = sig_i_y / np.sqrt(theta)
    sig_cir_m = sig_cir_y * np.sqrt(dt)

    if (2 * kappa * theta) < (sig_cir_y ** 2):
        import warnings
        warnings.warn(
            f"CIR Feller brotid: 2kt={2*kappa*theta:.4f} < s2={sig_cir_y**2:.4f}. "
            "Golf vid 0.1% heldur dreifingunni stodugri.",
            RuntimeWarning, stacklevel=2,
        )
    rates = np.zeros((n_paths, n_months))
    rates[:, 0] = mu_i_y
    for t in range(1, n_months):
        sqrt_r = np.sqrt(np.maximum(rates[:, t-1], 0.0))
        rates[:, t] = (rates[:, t-1]
                       + kappa * (theta - rates[:, t-1]) * dt
                       + sig_cir_m * sqrt_r * eps[:, t, 3])
        rates[:, t] = np.maximum(rates[:, t], 0.001)


    pi_phi = 0.6
    inflation_m = np.zeros((n_paths, n_months))
    inflation_m[:, 0] = mu_pi_y * dt
    for t in range(1, n_months):
        inflation_m[:, t] = (pi_phi * inflation_m[:, t-1]
                             + (1 - pi_phi) * mu_pi_y * dt
                             + sig_pi_y * np.sqrt(dt) * eps[:, t, 1])

    real_p_m = increments[:, :, 0]
    house_real = np.exp(np.cumsum(real_p_m, axis=1))
    house_nominal = house_real * np.exp(np.cumsum(inflation_m, axis=1))

    real_w_m = increments[:, :, 2]
    wage_real = np.exp(np.cumsum(real_w_m, axis=1))
    wage_nominal = wage_real * np.exp(np.cumsum(inflation_m, axis=1))

    if shock_year is not None and shock_pct != 0:
        sm = shock_year * 12
        if sm < n_months:
            house_nominal[:, sm:] *= (1 + shock_pct)
            house_real[:, sm:] *= (1 + shock_pct)

    return {"house_nominal": house_nominal,
            "house_real": house_real,
            "rates": rates,
            "inflation_m": inflation_m,
            "wage_nominal": wage_nominal,
            "wage_real": wage_real}


def run_path(financing_fn, profile, prop, scen, paths_idx, paths, **kwargs):

    n = scen.horizon_years * 12
    house_path = prop.price * paths["house_nominal"][paths_idx, :n]
    rate_path = paths["rates"][paths_idx, :n] / 12


    inflation_path = paths["inflation_m"][paths_idx, :n]
    res = financing_fn(profile, prop, scen,
                      price_path=house_path,
                      rate_path=rate_path,
                      inflation_path=inflation_path,
                      **kwargs)
    return res


# Keyrir allar þrjár leiðir yfir N hermdar leiðir og safnar niðurstöðum.
def run_monte_carlo(profile, prop, scen, n_paths=500, seed=42,
                    shock_year=None, shock_pct=0.0,
                    buyer_equity_pct=None, ltv_pct_traditional=None,
                    indexed_share=None, hms_settle_at_year=None):
    from financing import run_traditional, run_hms, run_contractor, summarize

    n_months = scen.horizon_years * 12
    paths = simulate_macro_paths(n_paths, n_months, seed=seed,
                                 shock_year=shock_year, shock_pct=shock_pct)

    results = {"Hefðbundið": [], "Hlutdeildarlán": [], "Verktakalán": []}
    fn_map = {"Hefðbundið": run_traditional,
              "Hlutdeildarlán": run_hms,
              "Verktakalán": run_contractor}
    fn_kwargs = {"Hefðbundið": {}, "Hlutdeildarlán": {}, "Verktakalán": {}}
    if ltv_pct_traditional is not None:
        fn_kwargs["Hefðbundið"]["ltv_pct"] = ltv_pct_traditional
    if buyer_equity_pct is not None:
        fn_kwargs["Hlutdeildarlán"]["buyer_equity_pct"] = buyer_equity_pct
        fn_kwargs["Verktakalán"]["buyer_equity_pct"] = buyer_equity_pct
    if indexed_share is not None:
        for k in fn_kwargs:
            fn_kwargs[k]["indexed_share"] = indexed_share
    if hms_settle_at_year is not None:
        fn_kwargs["Hlutdeildarlán"]["settle_at_year"] = hms_settle_at_year

    for i in range(n_paths):
        for name, fn in fn_map.items():
            res = run_path(fn, profile, prop, scen, i, paths, **fn_kwargs[name])
            s = summarize(res, scen)
            s["path"] = i
            if res.get("feasible"):
                final_pmt = float(res["df"]["total_outflow"].iloc[-1])
                disposable_initial = profile.disposable_monthly_income
                future_disp_nominal = disposable_initial * paths["wage_nominal"][i, n_months-1]
                s["dti_terminal"] = final_pmt / max(1, future_disp_nominal)
                s["dti_initial"] = float(res["df"]["total_outflow"].iloc[0]) / disposable_initial
                s["max_dti"] = float((res["df"]["total_outflow"] /
                                     (disposable_initial * paths["wage_nominal"][i, :len(res["df"])])).max())
                if "able_to_buyout" in res:
                    s["able_to_buyout"] = res["able_to_buyout"]
                if "able_to_refinance" in res:
                    s["able_to_refinance"] = res["able_to_refinance"]

                compare_year = scen.hms_settle_at_year
                compare_month = compare_year * 12
                df = res["df"]
                if "savings_balance" in df.columns:
                    idx = min(compare_month - 1, len(df) - 1)
                    s["savings_at_compare_year"] = float(df["savings_balance"].iloc[idx])
            results[name].append(s)

    return {name: pd.DataFrame(rows) for name, rows in results.items()}, paths


def percentiles(df: pd.DataFrame, col: str, percs=(5, 25, 50, 75, 95)) -> dict:
    return {f"p{p}": float(df[col].quantile(p/100)) for p in percs}


if __name__ == "__main__":
    from financing import BorrowerProfile, Property, Scenario
    profile = BorrowerProfile(monthly_income=900_000, equity=3_500_000, children_under_20=1)
    prop = Property(price=55_000_000, sqm=80)
    scen = Scenario.from_calibration()
    print("Keyri Monte Carlo (250 leiðir, 25 ár)... þetta tekur stund")
    res, paths = run_monte_carlo(profile, prop, scen, n_paths=250)
    for name, df in res.items():
        if df.empty: continue
        ok = df[df["feasible"] == True]
        print(f"\n=== {name} ===  feasibility: {len(ok)}/{len(df)} = {len(ok)/len(df):.0%}")
        print("Terminal equity (raun ISK m):", percentiles(ok, "terminal_equity"))
        print("NPV outflows real:", percentiles(ok, "npv_outflows_real"))
        print("Max DTI:", percentiles(ok, "max_dti"))
        if "able_to_buyout" in df.columns:
            buyout_ok = ok["able_to_buyout"].sum() / max(1, len(ok))
            print(f"Líkur á að ná buyout (verktakalán): {buyout_ok:.0%}")
        if "able_to_refinance" in df.columns:
            refi_ok = ok["able_to_refinance"].sum() / max(1, len(ok))
            print(f"Líkur á að ná HMS-uppgjöri: {refi_ok:.0%}")
