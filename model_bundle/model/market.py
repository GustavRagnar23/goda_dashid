
# Þetta er bara pure auka CES model, gildin eru öll assumptions.
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CALIB = json.loads((ROOT / "data" / "calibration.json").read_text())


def equilibrium_price(P0: float,
                      eta_demand: float = 0.6,
                      eps_supply: float = 0.4,
                      mu_income: float = 0.8,
                      tau_finance: float = 0.25,
                      xi_pop: float = 0.7,
                      kappa_construction: float = 0.6,
                      Y_change: float = 0.0,
                      pop_change: float = 0.0,
                      construction_cost_change: float = 0.0,
                      L0: float = 0.20,
                      L1: float = 0.05,
                      share_using_scheme: float = 0.20) -> float:
    L_eff = (1 - share_using_scheme) * L0 + share_using_scheme * L1
    demand_shift = ((L_eff / L0) ** (-tau_finance)
                    * (1 + Y_change) ** mu_income
                    * (1 + pop_change) ** xi_pop)
    supply_shift = (1 + construction_cost_change) ** (-kappa_construction)
    total_shift = demand_shift / supply_shift
    return P0 * total_shift ** (1 / (eta_demand + eps_supply))


def rental_market_response(price_change_pct: float,
                           rent_to_buy_elasticity: float = 0.4,
                           switch_share: float = 0.05,
                           pop_change: float = 0.0,
                           xi_rent_pop: float = 0.5) -> float:


    pull_from_rental = -rent_to_buy_elasticity * switch_share
    spillover_from_prices = 0.05 * price_change_pct
    pop_effect = xi_rent_pop * pop_change
    return pull_from_rental + spillover_from_prices + pop_effect


def long_term_market_simulation(macro_path: str,
                                share_scheme_users: float = 0.15,
                                horizon_years: int = 25,
                                eta_demand: float = 0.6,
                                eps_supply: float = 0.4,
                                annual_pop_growth: Optional[float] = None,
                                annual_real_income_growth: Optional[float] = None,
                                annual_construction_cost_growth: Optional[float] = None) -> pd.DataFrame:

    macro = pd.read_csv(macro_path)
    pop = macro.dropna(subset=["mannfjoldi_thus"]).sort_values("ar")
    hist_pop_growth = (pop["mannfjoldi_thus"].iloc[-1] / pop["mannfjoldi_thus"].iloc[0]) ** (1/(len(pop)-1)) - 1
    hist_real_income_growth = CALIB["mu_w_real"]
    bvk = macro.dropna(subset=["bvk_des"]).sort_values("ar")
    bvk_nominal_g = (bvk["bvk_des"].iloc[-1] / bvk["bvk_des"].iloc[0]) ** (1/(len(bvk)-1)) - 1
    hist_real_construction_growth = bvk_nominal_g - CALIB["mu_pi"]

    pop_g = annual_pop_growth if annual_pop_growth is not None else hist_pop_growth
    inc_g = annual_real_income_growth if annual_real_income_growth is not None else hist_real_income_growth
    cost_g = annual_construction_cost_growth if annual_construction_cost_growth is not None else hist_real_construction_growth


    pop_dev = pop_g - hist_pop_growth
    inc_dev = inc_g - hist_real_income_growth
    cost_dev = cost_g - hist_real_construction_growth

    P_base = float(CALIB["midverd_kr_m2_2026Q1"])
    elasticity_sum = eta_demand + eps_supply

    rows = []
    for t in range(horizon_years + 1):
        scheme_intensity = min(1.0, t / 5) * share_scheme_users
        P_no_scheme = P_base * (1 + CALIB["mu_p_real"]) ** t

        L0, L1 = 0.20, 0.05
        L_eff = (1 - scheme_intensity) * L0 + scheme_intensity * L1
        scheme_factor = (L_eff / L0) ** (-0.25 / elasticity_sum)

        if t > 0:
            pop_factor = (1 + pop_dev) ** t
            inc_factor = (1 + inc_dev) ** t
            cost_factor = (1 + cost_dev) ** t
        else:
            pop_factor = inc_factor = cost_factor = 1.0
        macro_factor = (pop_factor ** 0.7 * inc_factor ** 0.8 / cost_factor ** 0.6) ** (1 / elasticity_sum)

        P_with_scheme = P_no_scheme * scheme_factor * macro_factor
        P_no_scheme_adjusted = P_no_scheme * macro_factor

        rent_change = rental_market_response(
            price_change_pct=(P_with_scheme/P_no_scheme_adjusted - 1),
            switch_share=scheme_intensity,
            pop_change=(1 + pop_dev) ** t - 1)


        income_growth_factor = (1 + inc_g + CALIB["mu_pi"]) ** t
        income_today = 900_000 * 12 * income_growth_factor
        affordability_no_scheme = (P_no_scheme_adjusted * 80) / income_today
        affordability_scheme = (P_with_scheme * 80) / income_today

        rows.append({
            "year": t,
            "price_no_scheme": P_no_scheme_adjusted,
            "price_with_scheme": P_with_scheme,
            "price_premium_pct": (P_with_scheme/P_no_scheme_adjusted - 1) * 100,
            "rent_change_pct": rent_change * 100,
            "population_growth_pct": pop_g * 100,
            "construction_cost_growth_pct": cost_g * 100,
            "affordability_index_no_scheme": affordability_no_scheme,
            "affordability_index_scheme": affordability_scheme,
        })
    return pd.DataFrame(rows)


def historical_affordability(macro_path: str, price_index_path: str) -> pd.DataFrame:

    macro = pd.read_csv(macro_path)
    pidx = pd.read_csv(price_index_path)
    hb = pidx[(pidx["TEGUND"] == "Fjölbýli") & (pidx["svaedi"] == "Höfuðborgarsvæðið")]
    df = hb.merge(macro, on="ar", how="left").sort_values("ar")


    df["launa_index"] = (1 + df["launavoxtur_pct"]/100).cumprod() * 100
    base_idx = df[df["ar"] == 2010]
    if not base_idx.empty:
        base_val = base_idx["launa_index"].iloc[0]
        df["launa_index"] = df["launa_index"] / base_val * 100

    df["price_to_wage"] = df["miðgildi_kr_m2"] / df["launa_index"]
    df["price_2010_norm"] = df["miðgildi_kr_m2"] / df.loc[df["ar"]==2010, "miðgildi_kr_m2"].iloc[0] * 100
    df["BVK_norm"] = df["bvk_des"]
    return df[["ar", "miðgildi_kr_m2", "launa_index", "price_to_wage",
               "price_2010_norm", "BVK_norm", "mannfjoldi_thus"]].copy()


if __name__ == "__main__":
    df = long_term_market_simulation(str(ROOT/"data"/"macro.csv"),
                                      share_scheme_users=0.20)
    print(df.to_string(index=False))
    print("\nSoguleg kaupgeta:")
    hist = historical_affordability(str(ROOT/"data"/"macro.csv"),
                                     str(ROOT/"data"/"price_index_annual.csv"))
    print(hist.to_string(index=False))
