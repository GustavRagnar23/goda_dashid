from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

CALIB_PATH = Path(__file__).resolve().parent.parent / "data" / "calibration.json"


def compute_disposable_income(gross_monthly_isk: float,
                              pension_pct: float = 0.04,
                              bracket_scale: float = 1.0) -> dict:
    bracket1_cap = 446_136 * bracket_scale
    bracket2_cap = 1_252_501 * bracket_scale
    bracket1_rate = 0.3148
    bracket2_rate = 0.3798
    bracket3_rate = 0.4628
    personal_credit = 64_926 * bracket_scale

    pension = gross_monthly_isk * pension_pct
    tax_base = gross_monthly_isk - pension

    if tax_base <= bracket1_cap:
        gross_tax = tax_base * bracket1_rate
    elif tax_base <= bracket2_cap:
        gross_tax = (bracket1_cap * bracket1_rate
                     + (tax_base - bracket1_cap) * bracket2_rate)
    else:
        gross_tax = (bracket1_cap * bracket1_rate
                     + (bracket2_cap - bracket1_cap) * bracket2_rate
                     + (tax_base - bracket2_cap) * bracket3_rate)

    net_tax = max(0.0, gross_tax - personal_credit)
    disposable = gross_monthly_isk - pension - net_tax

    return {
        "gross": gross_monthly_isk,
        "pension": pension,
        "tax_base": tax_base,
        "gross_tax": gross_tax,
        "personal_credit": personal_credit,
        "net_tax": net_tax,
        "disposable": disposable,
        "effective_tax_rate": net_tax / gross_monthly_isk if gross_monthly_isk > 0 else 0,
    }


def predict_rates(policy_rate_pct: float, inflation_pct: float,
                  calib_path: Path = CALIB_PATH) -> dict:
    with open(calib_path) as f:
        c = json.load(f)
    rr = c.get("rate_regression", {})
    un = rr.get("unindexed", {})
    idx = rr.get("indexed", {})
    pred_un = (un.get("intercept", 2.5)
               + un.get("policy_coef", 0.85) * policy_rate_pct
               + un.get("inflation_coef", 0.0) * inflation_pct)
    pred_idx = (idx.get("intercept", 1.9)
                + idx.get("policy_coef", 0.4) * policy_rate_pct
                + idx.get("inflation_coef", -0.1) * inflation_pct)
    return {"unindexed_pct": float(pred_un), "indexed_pct": float(pred_idx),
            "r2_un": un.get("r_squared", 0.98), "r2_idx": idx.get("r_squared", 0.97)}


def annuity_payment(principal: float, monthly_rate: float, n_months: int) -> float:
    if principal <= 0 or n_months <= 0:
        return 0.0
    if monthly_rate <= 0:
        return principal / n_months
    return principal * monthly_rate * (1 + monthly_rate) ** n_months /\
           ((1 + monthly_rate) ** n_months - 1)


@dataclass
class Property:
    price: float
    sqm: float
    is_new: bool = True
    is_capital: bool = True
    is_apartment: bool = True


@dataclass
class BorrowerProfile:
    monthly_income: float
    equity: float
    children_under_20: int = 0
    age: int = 30
    first_time_buyer: bool = True

    @property
    def disposable_monthly_income(self) -> float:
        return compute_disposable_income(self.monthly_income)["disposable"]


@dataclass
class Scenario:

    horizon_years: int = 25


    inflation_pct: float = 4.1
    wage_growth_real_pct: float = 3.2
    house_price_growth_real_pct: float = 4.2
    rent_growth_real_pct: float = 2.0


    mortgage_rate_unindexed_pct: float = 8.0
    mortgage_rate_indexed_pct: float = 4.5
    indexed_loan_share_pct: float = 100.0
    mortgage_term_years: int = 25
    refi_term_years: int = 25

    rate_reset_years: int = 3


    hms_equity_share_pct: float = 20.0
    hms_term_years: int = 25
    hms_buyer_min_equity_pct: float = 5.0
    hms_extension_after_years: int = 10
    hms_settle_at_year: int = 10


    contractor_equity_share_pct: float = 20.0
    contractor_buyer_min_equity_pct: float = 5.0
    contractor_lease_yield_pct: float = 4.7
    contractor_buyout_year: int = 10


    rent_psqm_initial: float = 3760
    discount_rate_real_pct: float = 3.0
    other_costs_psqm_monthly: float = 350


    max_ltv_refi_pct: float = 70.0
    max_dti_refi_pct: float = 35.0

    @classmethod
    def from_calibration(cls, **overrides):
        with open(CALIB_PATH) as f:
            c = json.load(f)
        defaults = dict(
            inflation_pct=c["mu_pi"] * 100,
            wage_growth_real_pct=c["mu_w_real"] * 100,
            house_price_growth_real_pct=c["mu_p_real"] * 100,
            mortgage_rate_unindexed_pct=c["mu_i_unindexed"] * 100,
        )
        defaults.update(overrides)
        return cls(**defaults)

    def monthly_inflation(self) -> float:
        return (1 + self.inflation_pct / 100) ** (1 / 12) - 1

    def monthly_house_price_growth(self) -> float:
        nom = (1 + self.house_price_growth_real_pct/100) * (1 + self.inflation_pct/100) - 1
        return (1 + nom) ** (1/12) - 1

    def monthly_wage_growth(self) -> float:
        nom = (1 + self.wage_growth_real_pct/100) * (1 + self.inflation_pct/100) - 1
        return (1 + nom) ** (1/12) - 1

    def monthly_unindexed_rate(self) -> float:
        return (1 + self.mortgage_rate_unindexed_pct/100) ** (1/12) - 1

    def monthly_indexed_real_rate(self) -> float:
        return (1 + self.mortgage_rate_indexed_pct/100) ** (1/12) - 1


def mortgage_schedule(principal: float, scen: Scenario, n_horizon_months: int,
                      indexed_share: Optional[float] = None,
                      n_loan_months: Optional[int] = None,
                      r_unindexed_path: Optional[np.ndarray] = None,
                      r_indexed_path: Optional[np.ndarray] = None,
                      inflation_path: Optional[np.ndarray] = None) -> pd.DataFrame:

    if indexed_share is None:
        indexed_share = scen.indexed_loan_share_pct / 100
    indexed_share = max(0.0, min(1.0, indexed_share))

    if n_loan_months is None:
        n_loan_months = scen.mortgage_term_years * 12

    n = n_horizon_months

    if r_unindexed_path is None:
        r_unindexed_path = np.full(n, scen.monthly_unindexed_rate())
    if r_indexed_path is None:
        r_indexed_path = np.full(n, scen.monthly_indexed_real_rate())
    if inflation_path is None:
        infl_m = scen.monthly_inflation()
        inflation_path = np.full(n, infl_m)


    reset_months = max(1, int(getattr(scen, "rate_reset_years", 0)) * 12)
    if reset_months > 1:
        r_un_eff = np.empty(n)
        r_idx_eff = np.empty(n)
        for m in range(n):
            reset_idx = (m // reset_months) * reset_months
            r_un_eff[m] = r_unindexed_path[reset_idx]
            r_idx_eff[m] = r_indexed_path[reset_idx]
        r_unindexed_path = r_un_eff
        r_indexed_path = r_idx_eff

    bal_un = principal * (1 - indexed_share)
    bal_idx_real = principal * indexed_share
    cpi = 1.0

    rows = []
    for m in range(n):
        cpi *= (1 + inflation_path[m])


        r_un = r_unindexed_path[m]
        rem_un = max(1, n_loan_months - m)
        pmt_un = annuity_payment(bal_un, r_un, rem_un)
        int_un = bal_un * r_un
        prin_un = max(0, pmt_un - int_un)
        bal_un = max(0, bal_un - prin_un)


        r_idx = r_indexed_path[m]
        rem_idx = max(1, n_loan_months - m)
        pmt_idx_real = annuity_payment(bal_idx_real, r_idx, rem_idx)
        int_idx_real = bal_idx_real * r_idx
        prin_idx_real = max(0, pmt_idx_real - int_idx_real)
        bal_idx_real = max(0, bal_idx_real - prin_idx_real)
        pmt_idx_nom = pmt_idx_real * cpi
        int_idx_nom = int_idx_real * cpi
        prin_idx_nom = prin_idx_real * cpi
        bal_idx_nom = bal_idx_real * cpi

        rows.append({
            "month": m + 1,
            "cpi": cpi,
            "payment_unindexed": pmt_un,
            "payment_indexed": pmt_idx_nom,
            "payment": pmt_un + pmt_idx_nom,
            "interest_unindexed": int_un,
            "interest_indexed": int_idx_nom,
            "interest": int_un + int_idx_nom,
            "principal_unindexed": prin_un,
            "principal_indexed": prin_idx_nom,
            "principal": prin_un + prin_idx_nom,
            "balance_unindexed": bal_un,
            "balance_indexed": bal_idx_nom,
            "balance": bal_un + bal_idx_nom,
        })

    return pd.DataFrame(rows)


def hms_income_limits(profile: BorrowerProfile) -> dict:

    base_individual = 788_750
    base_couple = 1_104_167
    per_child = 187_833
    return {"individual_max_mo": base_individual + profile.children_under_20 * per_child,
            "couple_max_mo": base_couple + profile.children_under_20 * per_child}


def passes_payment_assessment(monthly_payment: float, profile: BorrowerProfile,
                              dti_max: float = 0.40) -> bool:

    return monthly_payment <= dti_max * profile.disposable_monthly_income


LIVING_COST_BASE_ISK = 221_059


def compute_cumulative_savings(profile: BorrowerProfile, scen: "Scenario",
                               mortgage_pmt: np.ndarray,
                               lease_pmt: np.ndarray,
                               inflation_path: np.ndarray) -> tuple[np.ndarray, np.ndarray]:


    n = len(mortgage_pmt)
    monthly_wage_growth = scen.monthly_wage_growth()
    disposable = profile.disposable_monthly_income\
                 * (1 + monthly_wage_growth) ** np.arange(n)
    cpi_path = np.cumprod(1 + inflation_path[:n])
    living_cost = LIVING_COST_BASE_ISK * cpi_path

    monthly_savings = disposable - mortgage_pmt - living_cost - lease_pmt

    balance = np.zeros(n)
    balance[0] = monthly_savings[0]
    for m in range(1, n):
        balance[m] = balance[m-1] * (1 + inflation_path[m]) + monthly_savings[m]

    return monthly_savings, balance


def min_equity_pct_for_traditional(profile: BorrowerProfile, prop: Property,
                                   scen: Scenario,
                                   indexed_share: Optional[float] = None,
                                   dti_max: float = 0.40) -> tuple:

    if indexed_share is None:
        indexed_share = scen.indexed_loan_share_pct / 100

    threshold = dti_max * profile.disposable_monthly_income
    n = scen.mortgage_term_years * 12
    r_un = scen.monthly_unindexed_rate()
    r_idx = scen.monthly_indexed_real_rate()
    infl_m = scen.monthly_inflation()


    factor_un = r_un / (1 - (1 + r_un) ** (-n)) if r_un > 0 else 1/n
    factor_idx_real = r_idx / (1 - (1 + r_idx) ** (-n)) if r_idx > 0 else 1/n
    factor_idx_nom_1st = factor_idx_real * (1 + infl_m)
    factor_mixed_1st = ((1 - indexed_share) * factor_un
                       + indexed_share * factor_idx_nom_1st)

    max_loan = threshold / factor_mixed_1st
    max_loan = min(max_loan, prop.price)

    min_equity_isk = max(0.0, prop.price - max_loan)
    min_equity_pct = min_equity_isk / prop.price * 100
    return min_equity_pct, min_equity_isk


def run_traditional(profile: BorrowerProfile, prop: Property,
                    scen: Scenario, ltv_pct: float = 80.0,
                    indexed_share: Optional[float] = None,
                    price_path: Optional[np.ndarray] = None,
                    rate_path: Optional[np.ndarray] = None,
                    inflation_path: Optional[np.ndarray] = None) -> dict:
    n = scen.horizon_years * 12
    loan = prop.price * ltv_pct / 100
    down = prop.price - loan
    if profile.equity < down:
        return {"feasible": False, "reason": "Ekki nóg eigið fé fyrir útborgun"}

    if inflation_path is None:
        infl_m = scen.monthly_inflation()
        inflation_path = np.full(n, infl_m)
    if price_path is None:
        gp = scen.monthly_house_price_growth()
        price_path = prop.price * (1 + gp) ** np.arange(n)


    if rate_path is not None:
        r_un_path = rate_path
        r_idx_path = np.maximum(0.0001, (1 + r_un_path) / (1 + inflation_path) - 1)
    else:
        r_un_path = None
        r_idx_path = None

    sched = mortgage_schedule(loan, scen, n, indexed_share=indexed_share,
                              r_unindexed_path=r_un_path,
                              r_indexed_path=r_idx_path,
                              inflation_path=inflation_path)
    pmt0 = sched["payment"].iloc[0]
    feasible = passes_payment_assessment(pmt0, profile)
    reason = "" if feasible else "Stenst ekki 40% greiðslumat"

    sched["house_value"] = price_path[:len(sched)]
    sched["equity_in_house"] = sched["house_value"] - sched["balance"]
    sched["other_costs"] = (prop.sqm * scen.other_costs_psqm_monthly) *\
                            np.cumprod(1 + inflation_path[:len(sched)])
    sched["total_outflow"] = sched["payment"] + sched["other_costs"]
    sched["share_buyer_pct"] = (sched["equity_in_house"] / sched["house_value"]) * 100
    sched["share_bank_pct"] = (sched["balance"] / sched["house_value"]) * 100
    sched["share_third_party_pct"] = 0.0
    n_sched = len(sched)
    mon_sav, bal = compute_cumulative_savings(
        profile, scen,
        mortgage_pmt=sched["payment"].values,
        lease_pmt=np.zeros(n_sched),
        inflation_path=inflation_path[:n_sched])
    sched["monthly_savings"] = mon_sav
    sched["savings_balance"] = bal

    return {"feasible": feasible, "reason": reason,
            "leid": "Hefðbundið",
            "down_payment": down,
            "loan": loan,
            "first_payment": pmt0,
            "df": sched,
            "terminal_equity": float(sched["equity_in_house"].iloc[-1]),
            "total_paid": float(sched["payment"].sum()) + down,
            "total_interest": float(sched["interest"].sum())}


def run_hms(profile: BorrowerProfile, prop: Property,
            scen: Scenario,
            buyer_equity_pct: float = 5.0,
            settle_at_year: Optional[int] = None,
            indexed_share: Optional[float] = None,
            price_path: Optional[np.ndarray] = None,
            rate_path: Optional[np.ndarray] = None,
            inflation_path: Optional[np.ndarray] = None) -> dict:
    n = scen.horizon_years * 12
    if not prop.is_new:
        return {"feasible": False, "reason": "Aðeins nýbyggingar uppfylla skilyrði HMS"}

    hms_share_pct = scen.hms_equity_share_pct
    buyer_eq_pct = max(buyer_equity_pct, scen.hms_buyer_min_equity_pct)
    bank_share_pct = 100 - hms_share_pct - buyer_eq_pct


    down = prop.price * buyer_eq_pct / 100
    if profile.equity + 1 < down:
        return {"feasible": False, "reason": f"Ekki nóg eigið fé (þarf {down/1e6:.2f} m.kr)"}
    hms_share = hms_share_pct / 100
    buyer_eq = buyer_eq_pct / 100
    bank_share = bank_share_pct / 100

    bank_loan = prop.price * bank_share

    if inflation_path is None:
        infl_m = scen.monthly_inflation()
        inflation_path = np.full(n, infl_m)
    if price_path is None:
        gp = scen.monthly_house_price_growth()
        price_path = prop.price * (1 + gp) ** np.arange(n)

    if rate_path is not None:
        r_un_path = rate_path
        r_idx_path = np.maximum(0.0001, (1 + r_un_path) / (1 + inflation_path) - 1)
    else:
        r_un_path = None
        r_idx_path = None

    settle_year = settle_at_year if settle_at_year is not None else scen.hms_settle_at_year
    settlement_month = settle_year * 12

    sched_bank = mortgage_schedule(bank_loan, scen, n, indexed_share=indexed_share,
                                   r_unindexed_path=r_un_path,
                                   r_indexed_path=r_idx_path,
                                   inflation_path=inflation_path)
    pmt0 = sched_bank["payment"].iloc[0]
    feasible = passes_payment_assessment(pmt0, profile)
    reason = "" if feasible else "Stenst ekki 40% greiðslumat á bankaláni"

    limits = hms_income_limits(profile)
    if profile.monthly_income > limits["couple_max_mo"]:
        feasible = False
        reason = "Tekjur yfir tekjumörkum HMS"


    refi_balance = 0.0
    refi_done = False
    refi_term_months = scen.refi_term_years * 12
    refi_monthly_r_default = scen.monthly_unindexed_rate()
    refi_pmts = []
    refi_balances = []
    hms_settlements = []
    hms_values = []
    able_to_refinance = True
    refi_constraint_reason = ""
    new_ltv_at_settle = None
    refi_gap_isk = 0.0
    refi_gap_pct_of_house = 0.0
    new_dti_at_settle = None
    bank_can_lend_for_settle = 0.0
    hms_share_value_at_settle = 0.0
    for m in range(n):
        house_val = price_path[min(m, len(price_path)-1)]


        hms_settlement_event = 0.0
        if (m + 1) == settlement_month and not refi_done:
            hms_settlement_event = house_val * hms_share
            hms_share_value_at_settle = hms_settlement_event
            current_bank_bal = sched_bank["balance"].iloc[m]
            current_ltv_pct = (current_bank_bal / house_val) * 100
            max_total_loan = (scen.max_ltv_refi_pct / 100) * house_val
            bank_can_lend_for_settle = max(0.0, max_total_loan - current_bank_bal)
            refi_gap_isk = max(0.0, hms_settlement_event - bank_can_lend_for_settle)
            refi_gap_pct_of_house = (refi_gap_isk / house_val) * 100
            new_total_loan = current_bank_bal + min(hms_settlement_event, bank_can_lend_for_settle)
            new_ltv_pct = (new_total_loan / house_val) * 100
            new_ltv_at_settle = new_ltv_pct

            future_disposable = profile.disposable_monthly_income\
                                * (1 + scen.monthly_wage_growth()) ** m
            consolidated_loan = current_bank_bal + min(hms_settlement_event,
                                                       bank_can_lend_for_settle)
            refi_rate_at_settle = (rate_path[m] if rate_path is not None
                                   else refi_monthly_r_default)
            new_pmt_estimate = annuity_payment(consolidated_loan, refi_rate_at_settle,
                                               refi_term_months)
            new_dti = new_pmt_estimate / max(1, future_disposable)
            new_dti_at_settle = new_dti

            if refi_gap_isk > 0:
                able_to_refinance = False
                refi_constraint_reason = (
                    f"LTV-gap: banki lanar adeins ad {scen.max_ltv_refi_pct:.0f}% "
                    f"({bank_can_lend_for_settle/1e6:.1f} m.kr) en HMS uppgjor er "
                    f"{hms_settlement_event/1e6:.1f} m.kr - "
                    f"{refi_gap_isk/1e6:.1f} m.kr vantar ur eigin vasa"
                )
            elif new_dti > scen.max_dti_refi_pct/100:
                able_to_refinance = False
                refi_constraint_reason = (
                    f"DTI {new_dti*100:.0f}% > {scen.max_dti_refi_pct:.0f}% þröskuldur "
                    "við endurfjármögnun"
                )
            refi_balance = consolidated_loan
            refi_done = True


        if refi_done and refi_balance > 0:
            months_into_refi = (m + 1) - settlement_month
            rem = max(1, refi_term_months - months_into_refi)
            reset_months = max(1, scen.rate_reset_years * 12)
            refi_reset_offset = (months_into_refi // reset_months) * reset_months
            refi_rate_idx = min(settlement_month - 1 + refi_reset_offset,
                                len(rate_path) - 1) if rate_path is not None else None
            r_use = (rate_path[refi_rate_idx] if rate_path is not None
                     else refi_monthly_r_default)
            pmt_refi = annuity_payment(refi_balance, r_use, rem)
            int_refi = refi_balance * r_use
            prin_refi = max(0, pmt_refi - int_refi)
            refi_balance = max(0, refi_balance - prin_refi)
        else:
            pmt_refi = 0.0

        refi_pmts.append(pmt_refi)
        refi_balances.append(refi_balance)
        hms_settlements.append(hms_settlement_event)
        hms_values.append(house_val * hms_share if not refi_done else 0.0)

    df = sched_bank.copy()
    df["house_value"] = price_path[:len(df)]
    df["hms_value"] = hms_values
    df["hms_settlement"] = hms_settlements
    df["refi_payment"] = refi_pmts
    df["refi_balance"] = refi_balances

    if refi_done:
        post_mask = df["month"] >= settlement_month
        df.loc[post_mask, ["payment", "balance", "interest", "principal"]] = 0.0
    df["other_costs"] = (prop.sqm * scen.other_costs_psqm_monthly) *\
                         np.cumprod(1 + inflation_path[:len(df)])
    df["total_outflow"] = df["payment"] + df["refi_payment"] + df["other_costs"]
    n_df = len(df)
    mon_sav, bal = compute_cumulative_savings(
        profile, scen,
        mortgage_pmt=df["payment"].values + df["refi_payment"].values,
        lease_pmt=np.zeros(n_df),
        inflation_path=inflation_path[:n_df])
    df["monthly_savings"] = mon_sav
    df["savings_balance"] = bal
    df["buyer_equity_in_house"] = df["house_value"] - df["balance"] - df["hms_value"] - df["refi_balance"]
    df["share_buyer_pct"] = (df["buyer_equity_in_house"] / df["house_value"]) * 100
    df["share_bank_pct"] = ((df["balance"] + df["refi_balance"]) / df["house_value"]) * 100
    df["share_third_party_pct"] = (df["hms_value"] / df["house_value"]) * 100

    final_hms_settlement = df["hms_value"].iloc[-1] if not refi_done else 0.0
    savings_at_refi = float(df["savings_balance"].iloc[settlement_month - 1])\
                      if settlement_month <= len(df) else float(df["savings_balance"].iloc[-1])
    return {"feasible": feasible, "reason": reason,
            "leid": "Hlutdeildarlán",
            "down_payment": down,
            "bank_loan": bank_loan,
            "hms_share": hms_share,
            "first_payment": pmt0,
            "df": df,
            "hms_settlement_terminal": final_hms_settlement,
            "able_to_refinance": able_to_refinance,
            "refi_constraint_reason": refi_constraint_reason,
            "new_ltv_at_settle_pct": new_ltv_at_settle,
            "refi_gap_isk": refi_gap_isk,
            "refi_gap_pct_of_house": refi_gap_pct_of_house,
            "bank_can_lend_for_settle_isk": bank_can_lend_for_settle,
            "new_dti_at_settle": new_dti_at_settle,
            "savings_at_refi": savings_at_refi,
            "hms_share_value_at_settle": hms_share_value_at_settle,
            "terminal_equity": float(df["buyer_equity_in_house"].iloc[-1]),
            "total_paid": float(df["payment"].sum()) + down + final_hms_settlement,
            "total_interest": float(df["interest"].sum())}


def run_contractor(profile: BorrowerProfile, prop: Property,
                   scen: Scenario,
                   buyer_equity_pct: float = 5.0,
                   indexed_share: Optional[float] = None,
                   refi_rate_pct: Optional[float] = None,
                   price_path: Optional[np.ndarray] = None,
                   rate_path: Optional[np.ndarray] = None,
                   inflation_path: Optional[np.ndarray] = None) -> dict:


    n = scen.horizon_years * 12
    contractor_share_pct = scen.contractor_equity_share_pct
    buyer_eq_pct = max(buyer_equity_pct, scen.contractor_buyer_min_equity_pct)
    bank_share_pct = 100 - contractor_share_pct - buyer_eq_pct
    down = prop.price * buyer_eq_pct / 100
    if profile.equity + 1 < down:
        return {"feasible": False, "reason": f"Ekki nóg eigið fé (þarf {down/1e6:.2f} m.kr)"}
    contractor_share = contractor_share_pct / 100
    buyer_eq = buyer_eq_pct / 100
    bank_share = bank_share_pct / 100

    bank_loan = prop.price * bank_share

    if inflation_path is None:
        infl_m = scen.monthly_inflation()
        inflation_path = np.full(n, infl_m)
    if price_path is None:
        gp = scen.monthly_house_price_growth()
        price_path = prop.price * (1 + gp) ** np.arange(n)

    if rate_path is not None:
        r_un_path = rate_path
        r_idx_path = np.maximum(0.0001, (1 + r_un_path) / (1 + inflation_path) - 1)
    else:
        r_un_path = None
        r_idx_path = None

    sched_bank = mortgage_schedule(bank_loan, scen, n, indexed_share=indexed_share,
                                   r_unindexed_path=r_un_path,
                                   r_indexed_path=r_idx_path,
                                   inflation_path=inflation_path)
    pmt0 = sched_bank["payment"].iloc[0]

    contractor_value0 = prop.price * contractor_share
    contractor_lease_real_monthly = scen.contractor_lease_yield_pct / 100 / 12
    cpi = 1.0
    cpi_path = np.cumprod(1 + inflation_path)

    initial_lease = contractor_value0 * contractor_lease_real_monthly
    initial_total_pmt = pmt0 + initial_lease

    feasible = passes_payment_assessment(pmt0, profile)
    reason = "" if feasible else "Stenst ekki 40% greiðslumat á bankaláni"

    buyout_month = scen.contractor_buyout_year * 12
    refi_rate_eff = refi_rate_pct if refi_rate_pct is not None else scen.mortgage_rate_unindexed_pct
    refi_monthly_r_default = (1 + refi_rate_eff/100) ** (1/12) - 1
    refi_term_months = scen.refi_term_years * 12

    rows = []
    refi_balance = 0.0
    refi_done = False
    able_to_buyout = True
    buyout_constraint_reason = ""
    new_ltv_at_buyout = None
    new_dti_at_buyout = None
    buyout_amount_recorded = 0.0
    refi_gap_isk = 0.0
    refi_gap_pct_of_house = 0.0
    bank_can_lend_for_buyout = 0.0
    current_ltv_at_buyout = None
    for m in range(n):
        house_val = price_path[min(m, len(price_path)-1)]

        if (m + 1) == buyout_month and not refi_done:
            buyout_amount_recorded = house_val * contractor_share
            current_bank_bal = sched_bank["balance"].iloc[m]
            current_ltv_at_buyout = (current_bank_bal / house_val) * 100
            max_total_loan = (scen.max_ltv_refi_pct / 100) * house_val
            bank_can_lend_for_buyout = max(0.0, max_total_loan - current_bank_bal)
            refi_gap_isk = max(0.0, buyout_amount_recorded - bank_can_lend_for_buyout)
            refi_gap_pct_of_house = (refi_gap_isk / house_val) * 100
            actual_new_loan = min(buyout_amount_recorded, bank_can_lend_for_buyout)
            new_total_loan = current_bank_bal + actual_new_loan
            new_ltv_pct = (new_total_loan / house_val) * 100
            new_ltv_at_buyout = new_ltv_pct


            consolidated_loan = current_bank_bal + actual_new_loan
            future_disposable = profile.disposable_monthly_income\
                                * (1 + scen.monthly_wage_growth()) ** m
            refi_rate_at_buyout = (rate_path[m] if rate_path is not None
                                   else refi_monthly_r_default)
            new_pmt_total = annuity_payment(consolidated_loan, refi_rate_at_buyout, refi_term_months)
            new_dti = new_pmt_total / max(1, future_disposable)
            new_dti_at_buyout = new_dti
            refi_balance = consolidated_loan
            refi_done = True
            if refi_gap_isk > 0:
                able_to_buyout = False
                buyout_constraint_reason = (
                    f"LTV-gap: banki lanar adeins ad {scen.max_ltv_refi_pct:.0f}% "
                    f"({bank_can_lend_for_buyout/1e6:.1f} m.kr) en buyout er "
                    f"{buyout_amount_recorded/1e6:.1f} m.kr - "
                    f"{refi_gap_isk/1e6:.1f} m.kr vantar ur eigin vasa"
                )
            elif new_dti > scen.max_dti_refi_pct/100:
                able_to_buyout = False
                buyout_constraint_reason = (
                    f"DTI {new_dti*100:.0f}% > {scen.max_dti_refi_pct:.0f}% þröskuldur "
                    "við endurfjármögnun"
                )


        if not refi_done:
            lease_payment = initial_lease * cpi_path[m]
            contractor_value_for_buyout = house_val * contractor_share
        else:
            lease_payment = 0.0
            contractor_value_for_buyout = 0.0


        if refi_done and refi_balance > 0:
            months_into_refi = (m + 1) - buyout_month
            rem = max(1, refi_term_months - months_into_refi)
            reset_months = max(1, scen.rate_reset_years * 12)
            refi_reset_offset = (months_into_refi // reset_months) * reset_months
            refi_rate_idx = min(buyout_month - 1 + refi_reset_offset,
                                len(rate_path) - 1) if rate_path is not None else None
            r_use = (rate_path[refi_rate_idx] if rate_path is not None
                     else refi_monthly_r_default)
            pmt_refi_now = annuity_payment(refi_balance, r_use, rem)
            int_refi = refi_balance * r_use
            prin_refi = max(0, pmt_refi_now - int_refi)
            refi_balance = max(0, refi_balance - prin_refi)
        else:
            pmt_refi_now = 0.0

        rows.append({
            "lease_to_contractor": lease_payment,
            "contractor_value": contractor_value_for_buyout,
            "refi_payment": pmt_refi_now,
            "refi_balance": refi_balance,
        })

    df = sched_bank.copy()
    extra = pd.DataFrame(rows)
    for col in extra.columns:
        df[col] = extra[col].values
    df["house_value"] = price_path[:len(df)]

    if refi_done:
        post_mask = df["month"] >= buyout_month
        df.loc[post_mask, ["payment", "balance", "interest", "principal"]] = 0.0
    df["other_costs"] = (prop.sqm * scen.other_costs_psqm_monthly) * cpi_path[:len(df)]
    df["total_outflow"] = (df["payment"] + df["lease_to_contractor"]
                           + df["refi_payment"] + df["other_costs"])
    n_df = len(df)
    mon_sav, bal = compute_cumulative_savings(
        profile, scen,
        mortgage_pmt=df["payment"].values + df["refi_payment"].values,
        lease_pmt=df["lease_to_contractor"].values,
        inflation_path=inflation_path[:n_df])
    df["monthly_savings"] = mon_sav
    df["savings_balance"] = bal
    df["buyer_equity_in_house"] = df["house_value"] - df["balance"] - df["contractor_value"] - df["refi_balance"]
    df["share_buyer_pct"] = (df["buyer_equity_in_house"] / df["house_value"]) * 100
    df["share_bank_pct"] = ((df["balance"] + df["refi_balance"]) / df["house_value"]) * 100
    df["share_third_party_pct"] = (df["contractor_value"] / df["house_value"]) * 100

    savings_at_buyout = float(df["savings_balance"].iloc[buyout_month - 1])\
                        if buyout_month <= len(df) else float(df["savings_balance"].iloc[-1])
    return {"feasible": feasible, "reason": reason,
            "leid": "Verktakalán",
            "down_payment": down,
            "bank_loan": bank_loan,
            "first_payment": pmt0,
            "first_lease": initial_lease,
            "able_to_buyout": able_to_buyout,
            "buyout_constraint_reason": buyout_constraint_reason,
            "new_ltv_at_buyout_pct": new_ltv_at_buyout,
            "current_ltv_at_buyout_pct": current_ltv_at_buyout,
            "new_dti_at_buyout": new_dti_at_buyout,
            "savings_at_buyout": savings_at_buyout,
            "buyout_amount_at_buyout": buyout_amount_recorded,
            "refi_gap_isk": refi_gap_isk,
            "refi_gap_pct_of_house": refi_gap_pct_of_house,
            "bank_can_lend_for_buyout_isk": bank_can_lend_for_buyout,
            "df": df,
            "terminal_equity": float(df["buyer_equity_in_house"].iloc[-1]),
            "total_paid": (float(df["payment"].sum())
                           + float(df["lease_to_contractor"].sum())
                           + float(df["refi_payment"].sum()) + down),
            "total_interest": float(df["interest"].sum() + df["lease_to_contractor"].sum())}


def npv(cashflows: Sequence[float], monthly_discount: float,
        deflator: Optional[Sequence[float]] = None) -> float:
    cf = np.array(cashflows, dtype=float)
    if deflator is not None:
        cf = cf / np.array(deflator, dtype=float)
    months = np.arange(len(cf))
    return float(np.sum(cf / (1 + monthly_discount) ** months))


def summarize(result: dict, scen: Scenario) -> dict:
    if not result.get("feasible") or "df" not in result:
        return {"leid": result.get("leid"), "feasible": False,
                "reason": result.get("reason")}
    df = result["df"]
    discount_real_m = (1 + scen.discount_rate_real_pct/100) ** (1/12) - 1
    inflation_m = scen.monthly_inflation()
    deflator = (1 + inflation_m) ** np.arange(len(df))
    cf_out = -df["total_outflow"].values
    cf_out[0] -= result["down_payment"]
    npv_real = npv(cf_out, discount_real_m, deflator)
    summary = {"leid": result.get("leid"),
               "feasible": True,
               "down_payment": result["down_payment"],
               "first_monthly_payment": float(df["total_outflow"].iloc[0]),
               "average_monthly_payment_first_5y": float(df["total_outflow"].iloc[:60].mean()),
               "terminal_equity": float(result["terminal_equity"]),
               "terminal_house_value": float(df["house_value"].iloc[-1]),
               "total_nominal_paid": float(result["total_paid"]),
               "total_nominal_interest": float(result["total_interest"]),
               "npv_outflows_real": float(npv_real)}

    if "able_to_buyout" in result:
        summary["able_to_buyout"] = result["able_to_buyout"]
    if "able_to_refinance" in result:
        summary["able_to_refinance"] = result["able_to_refinance"]
    if "savings_at_refi" in result:
        summary["savings_at_refi"] = result["savings_at_refi"]
    if "savings_at_buyout" in result:
        summary["savings_at_buyout"] = result["savings_at_buyout"]
    if "hms_share_value_at_settle" in result:
        summary["third_party_value_at_settle"] = result["hms_share_value_at_settle"]
    if "buyout_amount_at_buyout" in result:
        summary["third_party_value_at_settle"] = result["buyout_amount_at_buyout"]
    if "df" in result and "savings_balance" in result["df"].columns:
        summary["savings_terminal"] = float(result["df"]["savings_balance"].iloc[-1])
    return summary


if __name__ == "__main__":
    profile = BorrowerProfile(monthly_income=900_000, equity=11_000_000, children_under_20=1)
    prop = Property(price=55_000_000, sqm=80)
    scen = Scenario.from_calibration()
    print(f"Bankavextir: óverðtr. {scen.mortgage_rate_unindexed_pct:.2f}%, "
          f"verðtr. {scen.mortgage_rate_indexed_pct:.2f}%, mix {scen.indexed_loan_share_pct:.0f}% verðtr.")
    for fn, name in [(run_traditional, "Hefðbundið"),
                     (run_hms, "Hlutdeildarlán"),
                     (run_contractor, "Verktakalán")]:
        res = fn(profile, prop, scen)
        s = summarize(res, scen)
        print(name, "→", json.dumps(s, indent=2, default=str, ensure_ascii=False))
