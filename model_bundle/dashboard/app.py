from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))

from financing import (BorrowerProfile, Property, Scenario, run_traditional,
                       run_hms, run_contractor, summarize, hms_income_limits,
                       predict_rates, compute_disposable_income,
                       min_equity_pct_for_traditional)
from market import (equilibrium_price, long_term_market_simulation,
                    historical_affordability)
from montecarlo import run_monte_carlo, percentiles

st.set_page_config(page_title="Íslenski húsnæðismarkaðurinn",
                   layout="wide", menu_items={})


st.markdown(
    "<style>#MainMenu,header,footer,[data-testid='stStatusWidget']{visibility:hidden;}</style>",
    unsafe_allow_html=True,
)

CALIB = json.loads((ROOT / "data" / "calibration.json").read_text())
MACRO = pd.read_csv(ROOT / "data" / "macro.csv")
PRICE_INDEX = pd.read_csv(ROOT / "data" / "price_index_annual.csv")

st.title("Fjármögnunarmódel fyrir íslenska húsnæðismarkaðinn")
st.markdown(
    "Samanburður á hefðbundnu láni, hlutdeildarláni HMS og verktakaláni "
    "með kvörðun úr kaupskránni og opinberum hagtölum. Forsendum er hægt "
    "að breyta í hliðarstiku."
)

with st.sidebar:
    st.header("Kaupandi")
    monthly_income = st.slider("Mánaðartekjur (þús. kr, fyrir skatt)", 400, 2500, 880, 10)
    _disp = compute_disposable_income(monthly_income * 1000)
    st.caption(f"Ráðstöfun: {_disp['disposable']/1000:.0f} þ.kr/mán")
    children = st.slider("Börn yngri en 20 ára", 0, 5, 1)
    equity_ratio_pct = st.slider("Eigið fé (% af kaupverði)", 5, 25, 10)

    st.header("Fasteign")
    base_psqm_med = float(CALIB.get("midverd_kr_m2_2025", CALIB["midverd_kr_m2_2024"]))
    sqm = st.slider("Fermetrar", 40, 200, 75, 5)
    default_price_mkr = round((sqm * base_psqm_med) / 1e6 * 2) / 2
    default_price_mkr = max(25.0, min(100.0, default_price_mkr))
    price_mkr = st.slider("Kaupverð (m.kr)", 25.0, 100.0, default_price_mkr, 0.5)
    price = price_mkr * 1_000_000
    psqm = price / sqm
    is_new = st.checkbox("Nýbygging", True)
    st.metric("Verð á m²", f"{psqm/1000:.0f} þ.kr/m²")

    st.header("Hagstærðir")
    use_calibration = st.toggle("Söguleg meðaltöl", value=True)
    if use_calibration:
        infl = st.slider("Verðbólga (%)", 0.0, 12.0, CALIB["mu_pi"]*100, 0.1)
        wage = st.slider("Raunlaunavöxtur (%)", -2.0, 8.0, CALIB["mu_w_real"]*100, 0.1)
        hpg = st.slider("Raunvöxtur fasteignaverðs (%)", -3.0, 10.0, CALIB["mu_p_real"]*100, 0.1)
    else:
        infl = st.slider("Verðbólga (%)", 0.0, 12.0, 4.0, 0.1)
        wage = st.slider("Raunlaunavöxtur (%)", -2.0, 8.0, 2.5, 0.1)
        hpg = st.slider("Raunvöxtur fasteignaverðs (%)", -3.0, 10.0, 4.0, 0.1)

    st.header("Vextir")
    rate_mode = st.radio("Vextir:", ["Áætla", "Handvirkt"], index=1, horizontal=True)
    if rate_mode == "Áætla":
        policy = st.slider("Stýrivextir SÍ (%)", 1.0, 14.0, 7.5, 0.25)
        pred = predict_rates(policy, infl)
        rate_un = pred["unindexed_pct"]
        rate_idx = pred["indexed_pct"]
        st.caption(f"Óvtr {rate_un:.2f}%, vtr {rate_idx:.2f}%")
    else:
        rate_un = st.slider("Óverðtryggðir (%)", 2.0, 14.0, CALIB["mu_i_unindexed"]*100, 0.1)
        rate_idx = st.slider("Verðtryggðir (%)", 1.0, 8.0, CALIB.get("mu_i_indexed", 0.035)*100, 0.1)

    indexed_share = st.slider("Verðtryggt hlutfall (%)", 0, 100, 100, 5)

    st.header("Lánsforsendur")
    term_years = st.slider("Lánstími (ár)", 5, 25, 25)
    refi_term_years = st.slider("Refi-lánstími (ár)", 5, 40, 25)

    st.header("Hlutdeildarlán HMS")
    hms_share = st.slider("Eignarhlutur HMS (%)", 15.0, 35.0, 20.0, 0.5)
    hms_settle_year = st.slider("HMS gerir upp eftir (ár)", 10, 25, 10)

    st.header("Verktakalán")
    contractor_share = st.slider("Eignarhlutur verktaka (%)", 15.0, 35.0, 20.0, 0.5)
    contractor_yield = st.slider("Leiguávöxtun (%)", 3.0, 5.5, 4.7, 0.1)
    contractor_buyout = st.slider("Buyout eftir (ár)", 3, 15, 10)

    horizon = st.slider("Tímahorf (ár)", 5, 50, 25)

    st.header("Endurfjármögnun")
    max_ltv_refi = st.slider("Hámarks LTV (%)", 60, 90, 70)
    max_dti_refi = st.slider("Hámarks DTI (%)", 30, 55, 35)


profile = BorrowerProfile(monthly_income=monthly_income * 1000,
                          equity=price * equity_ratio_pct/100,
                          children_under_20=children)
prop = Property(price=price, sqm=sqm, is_new=is_new)
scen = Scenario(
    horizon_years=horizon,
    inflation_pct=infl,
    wage_growth_real_pct=wage,
    house_price_growth_real_pct=hpg,
    rent_growth_real_pct=2.0,
    mortgage_rate_unindexed_pct=rate_un,
    mortgage_rate_indexed_pct=rate_idx,
    indexed_loan_share_pct=indexed_share,
    mortgage_term_years=term_years,
    refi_term_years=refi_term_years,
    hms_equity_share_pct=hms_share,
    hms_settle_at_year=hms_settle_year,
    contractor_equity_share_pct=contractor_share,
    contractor_lease_yield_pct=contractor_yield,
    contractor_buyout_year=contractor_buyout,
    max_ltv_refi_pct=max_ltv_refi,
    max_dti_refi_pct=max_dti_refi,
)


tab_bg, tab_overview, tab_cashflow, tab_mc, tab_market = st.tabs([
    "Bakgrunnur",
    "Yfirlit",
    "Greiðsluflæði",
    "Monte Carlo",
    "Markaðsáhrif",
])


with tab_bg:
    st.header("Hvers vegna voru þessir valkostir settir upp?")

    st.subheader("Þróun fasteignaverðs á móti launum og byggingarkostnaði")

    hist = historical_affordability(str(ROOT/"data"/"macro.csv"),
                                    str(ROOT/"data"/"price_index_annual.csv"))
    fig_aff = go.Figure()
    fig_aff.add_trace(go.Scatter(x=hist["ar"], y=hist["price_2010_norm"],
                                 name="Fasteignaverð (vísitala 2010=100)",
                                 line=dict(color="#1f77b4", width=2)))
    fig_aff.add_trace(go.Scatter(x=hist["ar"], y=hist["launa_index"],
                                 name="Launavísitala (2010=100)",
                                 line=dict(color="#2ca02c", width=2)))
    fig_aff.add_trace(go.Scatter(x=hist["ar"], y=hist["BVK_norm"],
                                 name="Byggingarkostnaður (2010=100)",
                                 line=dict(color="#d62728", width=2)))
    fig_aff.update_layout(
        title="Fasteignaverð, laun og byggingarkostnaður (2010=100)",
        xaxis_title="Ár", yaxis_title="Vísitala (2010=100)",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    )
    st.plotly_chart(fig_aff, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.metric(
            "Fasteignaverð frá 2010 (raun, höfuðb.sv.)",
            f"+{hist['price_2010_norm'].iloc[-1]-100:.0f}%",
        )
        st.metric(
            "Launavísitala frá 2010",
            f"+{hist['launa_index'].iloc[-1]-100:.0f}%",
        )
    with col2:
        st.metric(
            "Byggingarkostnaður frá 2010",
            f"+{hist['BVK_norm'].iloc[-1]-100:.0f}%",
        )
        st.metric(
            "Mannfjöldi frá 2010",
            f"+{(hist['mannfjoldi_thus'].iloc[-1]/hist['mannfjoldi_thus'].iloc[0]-1)*100:.0f}%",
        )

    st.markdown(
        "Fasteignaverð hefur stigið fram úr launum og byggingarkostnaði frá 2010. "
        "Hlutdeildarlán HMS (2020) lækkaði eiginfjárkröfu úr 20% í 5% fyrir "
        "fyrstukaupendur. Verktakalán bjóða svipaða lausn frá einkaaðilum, verktaki "
        "heldur eftir hluta í íbúðinni og leigir hann þar til kaupandi kaupir hann út."
    )

    st.subheader("Kaupgetuvísir (Price-to-Wage)")
    fig_pw = go.Figure()
    fig_pw.add_trace(go.Scatter(x=hist["ar"], y=hist["price_to_wage"],
                                name="Verð/laun", line=dict(color="#9467bd")))
    fig_pw.update_layout(
        title="Fasteignaverð á m² / launavísitala",
        xaxis_title="Ár", yaxis_title="Vísitölunlag (kr/m² á einingu launa)",
    )
    st.plotly_chart(fig_pw, use_container_width=True)

    st.markdown(
        "Vísirinn (verð/m² á móti launum) hefur farið vaxandi frá 2014. "
        "Þetta er ein helsta forsenda hliðarlausnanna."
    )

    st.subheader("Helstu einkenni leiðanna")
    leid_tafla = pd.DataFrame({
        "Þáttur": ["Lágmarks útborgun", "Bankalán af verði", "Hlutur þriðja aðila",
                   "Vextir/leiga á þeim hluta", "Uppgjör/buyout",
                   "Áhættudreifing við verðlækkun", "Þátttaka í verðhækkun"],
        "Hefðbundið": ["10-20%", "80-90%", "0%", "-", "-",
                       "Kaupandi ber alla", "100% til kaupanda"],
        "Hlutdeildarlán": ["5%", "70%", "25% (HMS)", "0% (engir vextir)",
                           "Eftir 10-25 ár, á markaðsvirði", "HMS deilir tapi",
                           "75% til kaupanda"],
        "Verktakalán": ["5%", "70%", "25% (verktaki)",
                        "5-7% verðtryggð leiga", "Eftir 5-10 ár, á markaðsvirði",
                        "Verktaki deilir tapi", "100% til kaupanda"],
    })
    st.write(leid_tafla)


with tab_overview:
    st.header("Samanburður leiða með núverandi forsendum")

    res_t = run_traditional(profile, prop, scen,
                            ltv_pct=100 - equity_ratio_pct,
                            indexed_share=indexed_share/100)

    res_h = run_hms(profile, prop, scen,
                    buyer_equity_pct=equity_ratio_pct,
                    settle_at_year=hms_settle_year,
                    indexed_share=indexed_share/100)
    res_v = run_contractor(profile, prop, scen,
                           buyer_equity_pct=equity_ratio_pct,
                           indexed_share=indexed_share/100)

    summaries = []
    for r, name in [(res_t, "Hefðbundið"), (res_h, "Hlutdeildarlán"),
                    (res_v, "Verktakalán")]:
        s = summarize(r, scen)
        s["name"] = name
        summaries.append(s)

    res_map = {"Hefðbundið": res_t, "Hlutdeildarlán": res_h, "Verktakalán": res_v}

    cols = st.columns(3)
    for col, s in zip(cols, summaries):
        with col:
            st.subheader(s["name"])
            if not s["feasible"]:
                st.error("Stenst ekki greiðslumat")
                continue
            st.metric("Útborgun", f"{s['down_payment']/1_000_000:.1f} m.kr")
            st.metric("Fyrsta mánaðargreiðsla",
                      f"{s['first_monthly_payment']/1000:.0f} þ.kr")
            st.metric("Eign í lok tímabils (nafn)",
                      f"{s['terminal_equity']/1_000_000:.0f} m.kr")
            st.metric("Heildargreitt (nafn)",
                      f"{s['total_nominal_paid']/1_000_000:.0f} m.kr")
            st.metric("NPV útgjalda (raunkr.)",
                      f"{s['npv_outflows_real']/1_000_000:.0f} m.kr")

            r = res_map[s["name"]]
            if s["name"] == "Hlutdeildarlán" and r.get("new_ltv_at_settle_pct") is not None:
                if r.get("able_to_refinance"):
                    st.success(f"Refi OK ({r['new_ltv_at_settle_pct']:.0f}% LTV)")
                else:
                    st.error("Stenst ekki greiðslumat")
            elif s["name"] == "Verktakalán":
                if r.get("able_to_buyout"):
                    st.success(f"Buyout OK ({r['new_ltv_at_buyout_pct']:.0f}% LTV)")
                else:
                    st.error("Stenst ekki greiðslumat")

    st.subheader("Samandregnar tölur")
    table = pd.DataFrame([
        {"Leið": s["name"],
         "Útborgun (m.kr)": s["down_payment"]/1e6,
         "Fyrsta greiðsla (þ.kr)": s["first_monthly_payment"]/1000,
         "5 ára meðalgreiðsla (þ.kr)": s["average_monthly_payment_first_5y"]/1000,
         "Endaeign (m.kr)": s["terminal_equity"]/1e6,
         "Heildargreitt (m.kr)": s["total_nominal_paid"]/1e6,
         "NPV útgjöld (m.kr)": s["npv_outflows_real"]/1e6}
        for s in summaries if s.get("feasible")
    ]).round(1)
    st.write(table)

    st.subheader("Söguleg þróun fasteignaverðs (kaupskrá)")
    hb = PRICE_INDEX[(PRICE_INDEX["TEGUND"]=="Fjölbýli") &
                     (PRICE_INDEX["svaedi"]=="Höfuðborgarsvæðið")]
    fig = px.line(hb, x="ar", y="miðgildi_kr_m2",
                  title="Miðgildi kr/m² (fjölbýli, höfuðborgarsvæðið)",
                  markers=True)
    fig.update_layout(yaxis_title="ISK / m²", xaxis_title="Ár")
    st.plotly_chart(fig, use_container_width=True)


with tab_cashflow:
    st.header("Mánaðarlegt greiðsluflæði yfir tímann")

    series = [(res_t, "Hefðbundið", "#1f77b4"),
              (res_h, "Hlutdeildarlán", "#2ca02c"),
              (res_v, "Verktakalán", "#d62728")]

    fig = go.Figure()
    for r, name, color in series:
        if not r.get("feasible"): continue
        df_r = r["df"]
        fig.add_trace(go.Scatter(x=df_r["month"]/12, y=df_r["total_outflow"]/1000,
                                 name=name, line=dict(color=color, width=2)))
    fig.add_vline(x=hms_settle_year, line_dash="dot", line_color="green",
                  annotation_text=f"HMS uppgjör (ár {hms_settle_year})",
                  annotation_position="top")
    fig.add_vline(x=contractor_buyout, line_dash="dot", line_color="red",
                  annotation_text=f"Verktaki buyout (ár {contractor_buyout})",
                  annotation_position="bottom")
    fig.update_layout(
        title="Heildarútgjöld á mánuði (þ. kr, nafnvirði)",
        xaxis_title="Ár", yaxis_title="Þ. kr / mán.",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Bankalán + leiga + refi + viðhald.")

    st.subheader("Sundurliðun á hefðbundnu láni")
    if res_t.get("feasible"):
        df_t = res_t["df"]
        fig_t = go.Figure()
        fig_t.add_trace(go.Scatter(x=df_t["month"]/12,
                                   y=df_t["payment_unindexed"]/1000,
                                   name=f"Óverðtryggður hluti (höfuðstóll: {100-indexed_share}%)",
                                   stackgroup="one", line=dict(color="#1f77b4")))
        fig_t.add_trace(go.Scatter(x=df_t["month"]/12,
                                   y=df_t["payment_indexed"]/1000,
                                   name=f"Verðtryggður hluti (höfuðstóll: {indexed_share}%)",
                                   stackgroup="one", line=dict(color="#2ca02c")))
        fig_t.add_trace(go.Scatter(x=df_t["month"]/12,
                                   y=df_t["other_costs"]/1000,
                                   name="Viðhald og gjöld",
                                   stackgroup="one", line=dict(color="#bcbd22")))
        fig_t.update_layout(
            title="Hefðbundið: sundurliðun mánaðargreiðslna",
            xaxis_title="Ár", yaxis_title="Þ. kr / mán.",
        )
        st.plotly_chart(fig_t, use_container_width=True)
        st.caption(f"Höfuðstóll: {100-indexed_share}/{indexed_share}% óverðtr./verðtr.")

    st.subheader("Sundurliðun á hlutdeildarláni HMS")
    if res_h.get("feasible"):
        df_h = res_h["df"]
        fig_h = go.Figure()
        fig_h.add_trace(go.Scatter(
            x=df_h["month"]/12,
            y=df_h["payment_unindexed"]/1000,
            name=f"Bankalán óverðtryggt ({100-indexed_share}%)",
            stackgroup="one", line=dict(color="#1f77b4"),
        ))
        fig_h.add_trace(go.Scatter(
            x=df_h["month"]/12,
            y=df_h["payment_indexed"]/1000,
            name=f"Bankalán verðtryggt ({indexed_share}%)",
            stackgroup="one", line=dict(color="#2ca02c"),
        ))
        fig_h.add_trace(go.Scatter(
            x=df_h["month"]/12, y=df_h["refi_payment"]/1000,
            name="Endurfjármögnun (eftir HMS uppgjör)",
            stackgroup="one", line=dict(color="#9467bd"),
        ))
        fig_h.add_trace(go.Scatter(
            x=df_h["month"]/12, y=df_h["other_costs"]/1000,
            name="Viðhald og gjöld",
            stackgroup="one", line=dict(color="#bcbd22"),
        ))
        fig_h.add_vline(x=hms_settle_year, line_dash="dot", line_color="green",
                        annotation_text=f"HMS uppgjör (ár {hms_settle_year})",
                        annotation_position="top")
        fig_h.update_layout(
            title="Hlutdeildarlán: sundurliðun mánaðargreiðslna",
            xaxis_title="Ár", yaxis_title="Þ. kr / mán.",
        )
        st.plotly_chart(fig_h, use_container_width=True)
        st.caption(f"Á ári {hms_settle_year} er HMS gerður upp.")

    st.subheader("Sundurliðun á verktakaláni")
    if res_v.get("feasible"):
        df_v = res_v["df"]
        fig_v = go.Figure()
        fig_v.add_trace(go.Scatter(x=df_v["month"]/12,
                                   y=df_v["payment_unindexed"]/1000,
                                   name=f"Bankalán óverðtryggt ({100-indexed_share}%)",
                                   stackgroup="one", line=dict(color="#1f77b4")))
        fig_v.add_trace(go.Scatter(x=df_v["month"]/12,
                                   y=df_v["payment_indexed"]/1000,
                                   name=f"Bankalán verðtryggt ({indexed_share}%)",
                                   stackgroup="one", line=dict(color="#2ca02c")))
        fig_v.add_trace(go.Scatter(x=df_v["month"]/12,
                                   y=df_v["lease_to_contractor"]/1000,
                                   name="Verðtryggð leiga til verktaka",
                                   stackgroup="one", line=dict(color="#ff7f0e")))
        fig_v.add_trace(go.Scatter(x=df_v["month"]/12, y=df_v["refi_payment"]/1000,
                                   name="Endurfjármögnun (eftir buyout)",
                                   stackgroup="one", line=dict(color="#9467bd")))
        fig_v.add_trace(go.Scatter(x=df_v["month"]/12, y=df_v["other_costs"]/1000,
                                   name="Viðhald og gjöld",
                                   stackgroup="one", line=dict(color="#bcbd22")))
        fig_v.add_vline(x=contractor_buyout, line_dash="dot", line_color="red",
                        annotation_text=f"Buyout (ár {contractor_buyout})",
                        annotation_position="top")
        fig_v.update_layout(
            title="Verktakalán: sundurliðun mánaðargreiðslna",
            xaxis_title="Ár", yaxis_title="Þ. kr / mán.",
        )
        st.plotly_chart(fig_v, use_container_width=True)
        st.caption(
            f"Upphafsleiga: {res_v['first_lease']/1000:.0f} þ.kr/mán. "
            f"Buyout á ári {scen.contractor_buyout_year}: "
            f"{res_v['buyout_amount_at_buyout']/1e6:.1f} m.kr."
        )

    st.subheader("Greiðslubyrði (DTI) yfir tímann")
    fig2 = go.Figure()
    monthly_wage_growth = (1 + scen.wage_growth_real_pct/100) * (1 + scen.inflation_pct/100) - 1
    monthly_wage_growth_m = (1 + monthly_wage_growth) ** (1/12) - 1

    starting_disposable = profile.disposable_monthly_income
    for r, name, color in series:
        if not r.get("feasible"): continue
        df_r = r["df"]
        future_disposable = starting_disposable * (1 + monthly_wage_growth_m) ** np.arange(len(df_r))
        dti = df_r["total_outflow"].values / future_disposable
        fig2.add_trace(go.Scatter(x=df_r["month"]/12, y=dti*100,
                                  name=name, line=dict(color=color, width=2)))
    fig2.add_hline(y=40, line_dash="dash", line_color="orange",
                   annotation_text="40% greiðslumat (af ráðstöfunartekjum)")
    fig2.add_vline(x=hms_settle_year, line_dash="dot", line_color="green",
                   annotation_text=f"HMS uppgjör", annotation_position="top")
    fig2.add_vline(x=contractor_buyout, line_dash="dot", line_color="red",
                   annotation_text=f"Buyout", annotation_position="bottom")
    fig2.update_layout(title="Greiðslubyrði (% af mánaðartekjum)",
                       xaxis_title="Ár", yaxis_title="DTI %")
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Tekjur kaupanda yfir tímann")
    n_months = scen.horizon_years * 12
    nominal_gross = profile.monthly_income * (1 + monthly_wage_growth_m) ** np.arange(n_months)
    nominal_disposable = starting_disposable * (1 + monthly_wage_growth_m) ** np.arange(n_months)
    cpi_factor_inc = (1 + scen.monthly_inflation()) ** np.arange(n_months)
    real_gross = nominal_gross / cpi_factor_inc
    real_disposable = nominal_disposable / cpi_factor_inc

    fig_inc = go.Figure()
    fig_inc.add_trace(go.Scatter(
        x=np.arange(n_months)/12, y=nominal_gross/1000,
        name="Brúttu (nafnvirði)",
        line=dict(color="#1f77b4", width=2),
    ))
    fig_inc.add_trace(go.Scatter(
        x=np.arange(n_months)/12, y=nominal_disposable/1000,
        name="Ráðstöfun (nafnvirði)",
        line=dict(color="#2ca02c", width=2),
    ))
    fig_inc.add_trace(go.Scatter(
        x=np.arange(n_months)/12, y=real_disposable/1000,
        name="Ráðstöfun (raunvirði, kaupgeta í dag)",
        line=dict(color="#ff7f0e", width=2, dash="dash"),
    ))
    fig_inc.update_layout(
        title=f"Mánaðartekjur (upphaf: brúttu {profile.monthly_income/1000:.0f} þ.kr, "
              f"ráðstöfun {starting_disposable/1000:.0f} þ.kr)",
        xaxis_title="Ár", yaxis_title="Þ. kr / mán",
    )
    st.plotly_chart(fig_inc, use_container_width=True)

    col_a, col_b, col_c, col_d = st.columns(4)
    with col_a:
        st.metric("Brúttu ár 0",
                  f"{profile.monthly_income/1000:.0f} þ.kr")
    with col_b:
        st.metric("Ráðstöfun ár 0",
                  f"{starting_disposable/1000:.0f} þ.kr")
    with col_c:
        st.metric(f"Ráðstöfun ár {scen.horizon_years} (nafn)",
                  f"{nominal_disposable[-1]/1000:.0f} þ.kr",
                  delta=f"+{(nominal_disposable[-1]/starting_disposable-1)*100:.0f}%")
    with col_d:
        st.metric(f"Ráðstöfun ár {scen.horizon_years} (raun)",
                  f"{real_disposable[-1]/1000:.0f} þ.kr",
                  delta=f"+{(real_disposable[-1]/starting_disposable-1)*100:.0f}%")
    st.caption(f"Vöxtur: {monthly_wage_growth*100:.2f}% nafn/ári.")

    st.subheader("Heildarvirði eignarinnar yfir tímann")

    if res_t.get("feasible"):
        df_house = res_t["df"][["month", "house_value"]].copy()
        infl_m = scen.monthly_inflation()
        cpi_factor = (1 + infl_m) ** np.arange(len(df_house))
        df_house["house_value_real"] = df_house["house_value"] / cpi_factor
        fig_house = go.Figure()
        fig_house.add_trace(go.Scatter(
            x=df_house["month"]/12, y=df_house["house_value"]/1e6,
            name="Nafnvirði", line=dict(color="#1f77b4", width=2),
        ))
        fig_house.add_trace(go.Scatter(
            x=df_house["month"]/12, y=df_house["house_value_real"]/1e6,
            name="Raunvirði (verðlag dagsins í dag)",
            line=dict(color="#ff7f0e", width=2, dash="dash"),
        ))
        fig_house.update_layout(
            title="Heildarvirði eignarinnar (m. kr)",
            xaxis_title="Ár", yaxis_title="m. kr",
        )
        st.plotly_chart(fig_house, use_container_width=True)
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("Kaupverð (ár 0)",
                      f"{df_house['house_value'].iloc[0]/1e6:.1f} m.kr")
        with col_b:
            st.metric(f"Nafnvirði (ár {horizon})",
                      f"{df_house['house_value'].iloc[-1]/1e6:.1f} m.kr",
                      delta=f"+{(df_house['house_value'].iloc[-1]/df_house['house_value'].iloc[0]-1)*100:.0f}% nafn")
        with col_c:
            st.metric(f"Raunvirði (ár {horizon})",
                      f"{df_house['house_value_real'].iloc[-1]/1e6:.1f} m.kr",
                      delta=f"+{(df_house['house_value_real'].iloc[-1]/df_house['house_value_real'].iloc[0]-1)*100:.0f}% raun")

    st.subheader("Eign kaupanda í eign og lánsstaða")
    fig3 = go.Figure()
    for r, name, color in series:
        if not r.get("feasible"): continue
        df_r = r["df"]
        if "buyer_equity_in_house" in df_r.columns:
            equity_col = df_r["buyer_equity_in_house"]
        else:
            equity_col = df_r["equity_in_house"]
        fig3.add_trace(go.Scatter(x=df_r["month"]/12, y=equity_col/1e6,
                                  name=name, line=dict(color=color, width=2)))
    fig3.update_layout(title="Eign kaupanda (m. kr, nafnvirði)",
                       xaxis_title="Ár", yaxis_title="m. kr")
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Eignarhlutarþróun (% af núverandi húsverði)")

    leid_choice = st.radio(
        "Leið:",
        ["Hefðbundið", "Hlutdeildarlán", "Verktakalán"],
        horizontal=True, index=1,
    )
    leid_to_res = {"Hefðbundið": res_t, "Hlutdeildarlán": res_h, "Verktakalán": res_v}
    chosen = leid_to_res[leid_choice]
    if chosen.get("feasible"):
        df_c = chosen["df"]
        fig_eq = go.Figure()

        fig_eq.add_trace(go.Scatter(
            x=df_c["month"]/12, y=df_c["share_bank_pct"],
            name="Banki (lán)", stackgroup="one",
            line=dict(color="#bcbd22", width=0),
            fillcolor="rgba(188, 189, 34, 0.6)",
        ))
        if leid_choice in ("Hlutdeildarlán", "Verktakalán"):
            third_name = "HMS" if leid_choice == "Hlutdeildarlán" else "Verktaki"
            fig_eq.add_trace(go.Scatter(
                x=df_c["month"]/12, y=df_c["share_third_party_pct"],
                name=third_name, stackgroup="one",
                line=dict(color="#ff7f0e", width=0),
                fillcolor="rgba(255, 127, 14, 0.7)",
            ))
        fig_eq.add_trace(go.Scatter(
            x=df_c["month"]/12, y=df_c["share_buyer_pct"],
            name="Kaupandi (eigin eign)", stackgroup="one",
            line=dict(color="#2ca02c", width=0),
            fillcolor="rgba(44, 160, 44, 0.7)",
        ))

        if leid_choice == "Verktakalán":
            fig_eq.add_vline(x=contractor_buyout, line_dash="dash",
                             line_color="red",
                             annotation_text=f"Buyout (ár {contractor_buyout})")
        elif leid_choice == "Hlutdeildarlán":
            fig_eq.add_vline(x=hms_settle_year, line_dash="dash",
                             line_color="red",
                             annotation_text=f"HMS uppgjör (ár {hms_settle_year})")
        fig_eq.update_layout(
            title=f"Eignarhlutar í {leid_choice} (% af húsverði)",
            xaxis_title="Ár", yaxis_title="%",
            yaxis=dict(range=[0, 100]),
        )
        st.plotly_chart(fig_eq, use_container_width=True)


        key_years = [0, 1, 5, 10]
        if leid_choice == "Verktakalán":
            key_years.extend([contractor_buyout - 1, contractor_buyout, contractor_buyout + 1])
        elif leid_choice == "Hlutdeildarlán":
            key_years.extend([hms_settle_year - 1, hms_settle_year, hms_settle_year + 1])
        key_years.append(horizon)
        key_years = sorted(set([y for y in key_years if 0 <= y <= horizon]))
        rows_table = []
        for ar in key_years:
            m = max(1, ar*12)
            if m-1 >= len(df_c):
                continue
            r = df_c.iloc[m-1]
            rows_table.append({
                "Ár": ar,
                "Húsverð (m.kr)": f"{r['house_value']/1e6:.1f}",
                "Kaupandi (%)": f"{r['share_buyer_pct']:.1f}",
                "Banki (%)": f"{r['share_bank_pct']:.1f}",
                "Þriðji aðili (%)": f"{r['share_third_party_pct']:.1f}",
            })
        st.write(pd.DataFrame(rows_table))

        def _build_breakdown_table(house_val, current_bank_bal, third_party_amount,
                                   third_party_label, max_ltv_pct, gap, new_ltv):

            max_total_loan = max_ltv_pct/100 * house_val
            bank_extra_capacity = max(0.0, max_total_loan - current_bank_bal)
            return pd.DataFrame([
                {"Atriði": "Húsverð",
                 "Fjárhæð (m.kr)": f"{house_val/1e6:.2f}",
                 "% af húsverði": "100.0%"},
                {"Atriði": f"+ Hámarks heildarlán bankans ({max_ltv_pct:.0f}% LTV)",
                 "Fjárhæð (m.kr)": f"{max_total_loan/1e6:.2f}",
                 "% af húsverði": f"{max_ltv_pct:.1f}%"},
                {"Atriði": "− Núverandi bankalán",
                 "Fjárhæð (m.kr)": f"−{current_bank_bal/1e6:.2f}",
                 "% af húsverði": f"−{current_bank_bal/house_val*100:.1f}%"},
                {"Atriði": "= Geta bankans að bæta við láni (afgangur)",
                 "Fjárhæð (m.kr)": f"**{bank_extra_capacity/1e6:.2f}**",
                 "% af húsverði": f"**{bank_extra_capacity/house_val*100:.1f}%**"},
                {"Atriði": f"Þarf að greiða til {third_party_label}",
                 "Fjárhæð (m.kr)": f"{third_party_amount/1e6:.2f}",
                 "% af húsverði": f"{third_party_amount/house_val*100:.1f}%"},
                {"Atriði": "GAP, vantar úr eigin vasa",
                 "Fjárhæð (m.kr)": f"**{gap/1e6:.2f}**",
                 "% af húsverði": f"**{gap/house_val*100:.1f}%**"},
                {"Atriði": "Heildar-LTV eftir endurfjármögnun (ef tekst)",
                 "Fjárhæð (m.kr)": "-",
                 "% af húsverði": f"{new_ltv:.1f}%"},
            ])

        if leid_choice == "Verktakalán" and chosen.get("buyout_amount_at_buyout") is not None:
            st.markdown(f"**Sundurliðun á buyout (kaupum á verktakahluta) á ári {scen.contractor_buyout_year}:**")
            buyout_yr_idx = scen.contractor_buyout_year * 12 - 1
            house_at_buyout = chosen["df"]["house_value"].iloc[min(buyout_yr_idx, len(chosen["df"])-1)]
            current_bank_bal = chosen["df"]["balance"].iloc[min(buyout_yr_idx, len(chosen["df"])-1)]
            buyout_amt = chosen["buyout_amount_at_buyout"]
            gap = chosen.get("refi_gap_isk", 0)
            new_ltv = chosen.get("new_ltv_at_buyout_pct", 0)
            buyout_table = _build_breakdown_table(
                house_val=house_at_buyout,
                current_bank_bal=current_bank_bal,
                third_party_amount=buyout_amt,
                third_party_label=f"verktaki ({contractor_share:.0f}% af húsverði)",
                max_ltv_pct=max_ltv_refi,
                gap=gap,
                new_ltv=new_ltv,
            )
            st.write(buyout_table)
            if chosen.get("able_to_buyout"):
                st.success(f"Buyout OK. DTI eftir: {chosen.get('new_dti_at_buyout', 0)*100:.0f}%.")
            else:
                st.error("Stenst ekki greiðslumat")

        elif leid_choice == "Hlutdeildarlán" and chosen.get("hms_settlement_terminal") is not None:
            st.markdown(f"**Sundurliðun á HMS uppgjöri á ári {hms_settle_year}:**")
            settle_yr_idx = hms_settle_year * 12 - 1
            house_at_settle = chosen["df"]["house_value"].iloc[min(settle_yr_idx, len(chosen["df"])-1)]
            current_bank_bal = chosen["df"]["balance"].iloc[min(settle_yr_idx, len(chosen["df"])-1)]
            settle_amt = house_at_settle * (hms_share/100)
            gap = chosen.get("refi_gap_isk", 0)
            new_ltv = chosen.get("new_ltv_at_settle_pct", 0)
            settle_table = _build_breakdown_table(
                house_val=house_at_settle,
                current_bank_bal=current_bank_bal,
                third_party_amount=settle_amt,
                third_party_label=f"HMS ({hms_share:.0f}% af húsverði)",
                max_ltv_pct=max_ltv_refi,
                gap=gap,
                new_ltv=new_ltv,
            )
            st.write(settle_table)
            if chosen.get("able_to_refinance"):
                st.success("Refi OK.")
            else:
                st.error("Stenst ekki greiðslumat")

    st.subheader(f"Árleg samantekt: {leid_choice}")
    if chosen.get("feasible"):
        df_c = chosen["df"]
        df_c2 = df_c.copy()
        df_c2["year"] = ((df_c2["month"] - 1) // 12) + 1
        annual_rows = []
        for yr in range(1, horizon + 1):
            year_data = df_c2[df_c2["year"] == yr]
            if year_data.empty: continue
            row_end = year_data.iloc[-1]
            year_paid = year_data["total_outflow"].sum()
            year_bank_pmt = year_data["payment"].sum()
            year_other = year_data["other_costs"].sum()
            row = {
                "Ár": yr,
                "Húsverð (m.kr)": f"{row_end['house_value']/1e6:.1f}",
                "Bankalán (m.kr)": f"{(row_end['balance'] + row_end.get('refi_balance', 0))/1e6:.1f}",
                "Eign kaupanda (m.kr)": f"{row_end.get('buyer_equity_in_house', row_end.get('equity_in_house', 0))/1e6:.1f}",
                "LTV %": f"{(row_end['balance'] + row_end.get('refi_balance', 0))/row_end['house_value']*100:.1f}",
                "Eignarhl. kaupanda %": f"{row_end['share_buyer_pct']:.1f}",
                "Bankalán greitt (þ.kr)": f"{year_bank_pmt/1000:.0f}",
                "Heildargreitt (þ.kr)": f"{year_paid/1000:.0f}",
            }
            if "lease_to_contractor" in year_data.columns:
                lease_yr = year_data["lease_to_contractor"].sum()
                if lease_yr > 0:
                    row["Leiga til verktaka (þ.kr)"] = f"{lease_yr/1000:.0f}"
            if "refi_payment" in year_data.columns:
                refi_yr = year_data["refi_payment"].sum()
                if refi_yr > 0:
                    row["Refi greiðsla (þ.kr)"] = f"{refi_yr/1000:.0f}"
            annual_rows.append(row)
        annual_df = pd.DataFrame(annual_rows)
        st.write(annual_df)

    st.subheader(f"Mánaðarleg tafla: {leid_choice}")
    if chosen.get("feasible"):
        df_full = chosen["df"].copy()
        monthly_table = pd.DataFrame()
        monthly_table["Mánuður"] = df_full["month"]
        monthly_table["Ár"] = (df_full["month"] / 12).round(2)
        monthly_table["VNV"] = df_full.get("cpi", pd.Series([1.0]*len(df_full))).round(4)
        monthly_table["Húsverð (m.kr)"] = (df_full["house_value"] / 1e6).round(2)
        if "hms_value" in df_full.columns:
            monthly_table["Hlutur 3. aðila (m.kr)"] = (df_full["hms_value"] / 1e6).round(2)
        elif "contractor_value" in df_full.columns:
            monthly_table["Hlutur 3. aðila (m.kr)"] = (df_full["contractor_value"] / 1e6).round(2)
        else:
            monthly_table["Hlutur 3. aðila (m.kr)"] = 0.0
        monthly_table["Bankalán nafnvirði (m.kr)"] = (df_full["balance"] / 1e6).round(2)
        if "refi_balance" in df_full.columns:
            monthly_table["Refi-lán (m.kr)"] = (df_full["refi_balance"] / 1e6).round(2)
        else:
            monthly_table["Refi-lán (m.kr)"] = 0.0
        monthly_table["Heildar-bankalán (m.kr)"] = (
            (df_full["balance"] + df_full.get("refi_balance", 0)) / 1e6
        ).round(2)
        if "payment_unindexed" in df_full.columns:
            monthly_table["Bankagr. óvtr. (þ.kr)"] = (df_full["payment_unindexed"] / 1000).round(0)
            monthly_table["Bankagr. vtr. (þ.kr)"] = (df_full["payment_indexed"] / 1000).round(0)
        monthly_table["Bankagr. alls (þ.kr)"] = (df_full["payment"] / 1000).round(0)
        if "lease_to_contractor" in df_full.columns:
            monthly_table["Leiga til verktaka (þ.kr)"] = (df_full["lease_to_contractor"] / 1000).round(0)
        if "refi_payment" in df_full.columns:
            monthly_table["Refi-greiðsla (þ.kr)"] = (df_full["refi_payment"] / 1000).round(0)
        monthly_table["Viðhald (þ.kr)"] = (df_full["other_costs"] / 1000).round(0)
        monthly_table["Heildargreiðsla (þ.kr)"] = (df_full["total_outflow"] / 1000).round(0)
        equity_col = df_full.get("buyer_equity_in_house", df_full.get("equity_in_house"))
        monthly_table["Eigið fé kaupanda (m.kr)"] = (equity_col / 1e6).round(2)
        monthly_table["Hlutur banka %"] = df_full["share_bank_pct"].round(2)
        monthly_table["Hlutur 3. aðila %"] = df_full["share_third_party_pct"].round(2)
        monthly_table["Hlutur kaupanda %"] = df_full["share_buyer_pct"].round(2)
        monthly_table["LTV %"] = (
            (df_full["balance"] + df_full.get("refi_balance", 0)) / df_full["house_value"] * 100
        ).round(2)

        try:
            st.dataframe(monthly_table, height=420, use_container_width=True)
        except Exception:
            st.write(monthly_table)


with tab_mc:
    st.header("Monte Carlo - dreifing endaniðurstaðna")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        n_paths = st.slider("Fjöldi hermdra leiða", 100, 1000, 300, 50)
    with col_b:
        shock_year = st.slider("Verðlækkun á ári", 0, horizon, 0)
    with col_c:
        shock_pct = st.slider("Stærð verðlækkunar (%)", -40, 0, 0)
    if st.button("Keyra hermun", type="primary"):
        with st.spinner("Hermir..."):
            res_mc, paths = run_monte_carlo(
                profile, prop, scen,
                n_paths=n_paths,
                shock_year=shock_year if shock_year > 0 else None,
                shock_pct=shock_pct/100 if shock_pct != 0 else 0.0,
                buyer_equity_pct=equity_ratio_pct,
                ltv_pct_traditional=100 - equity_ratio_pct,
                indexed_share=indexed_share/100,
                hms_settle_at_year=hms_settle_year,
            )
        cols = st.columns(3)
        for col, (name, df_mc) in zip(cols, res_mc.items()):
            with col:
                st.subheader(name)
                ok = df_mc[df_mc["feasible"] == True]
                if ok.empty:
                    st.warning("Engar leiðir uppfylla skilyrði")
                    continue
                st.metric("Miðgildi endaeignar (m.kr)",
                          f"{ok['terminal_equity'].median()/1e6:.0f}")
                st.metric("5%-95% bil (m.kr)",
                          f"{ok['terminal_equity'].quantile(0.05)/1e6:.0f} - "
                          f"{ok['terminal_equity'].quantile(0.95)/1e6:.0f}")
                st.metric("Hámarks DTI miðgildi", f"{ok['max_dti'].median()*100:.1f}%")

                refi_col = ("able_to_buyout" if "able_to_buyout" in df_mc.columns
                            else "able_to_refinance" if "able_to_refinance" in df_mc.columns
                            else None)
                if refi_col is not None:
                    pct = ok[refi_col].mean() * 100
                    st.metric("Líkur á að ná uppgjöri / buyout",
                              f"{pct:.0f}%")

                if "savings_at_refi" in ok.columns:
                    sav = ok["savings_at_refi"]
                    year_label = hms_settle_year
                elif "savings_at_buyout" in ok.columns:
                    sav = ok["savings_at_buyout"]
                    year_label = contractor_buyout
                else:
                    sav = None
                if sav is not None:
                    avg_sav = sav.mean() / 1e6
                    p5 = sav.quantile(0.05) / 1e6
                    p95 = sav.quantile(0.95) / 1e6
                    st.metric(f"Meðalsparnaður við ár {year_label} (m.kr)",
                              f"{avg_sav:.1f}",
                              help=f"Uppsafnaður á VNV-tryggðum reikningi "
                                   f"við uppgjör / buyout. "
                                   f"5%–95% bil: {p5:.1f} – {p95:.1f} m.kr")
                if "third_party_value_at_settle" in ok.columns:
                    tp = ok["third_party_value_at_settle"]
                    avg_tp = tp.mean() / 1e6
                    p5_tp = tp.quantile(0.05) / 1e6
                    p95_tp = tp.quantile(0.95) / 1e6
                    label_tp = ("Verktaka-hlutur"
                                if "able_to_buyout" in df_mc.columns
                                else "HMS-hlutur")
                    st.metric(f"{label_tp} við ár {year_label} (m.kr)",
                              f"{avg_tp:.1f}",
                              help=f"Nafnvirði sem kaupandi þarf að standa "
                                   f"skil á. 5%–95% bil: "
                                   f"{p5_tp:.1f} – {p95_tp:.1f} m.kr")
                st.write(f"Hermdar leiðir: {len(ok)}/{len(df_mc)}")

        st.subheader("Dreifing endaeignar (raunkrónur)")
        fig = go.Figure()
        for name, df_mc in res_mc.items():
            ok = df_mc[df_mc["feasible"] == True]
            if ok.empty: continue
            fig.add_trace(go.Histogram(x=ok["terminal_equity"]/1e6,
                                       name=name, opacity=0.6, nbinsx=30))
        fig.update_layout(barmode="overlay", xaxis_title="m. kr",
                          yaxis_title="Tíðni")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Dreifing NPV útgjalda (raunkrónur)")
        fig2 = go.Figure()
        for name, df_mc in res_mc.items():
            ok = df_mc[df_mc["feasible"] == True]
            if ok.empty: continue
            fig2.add_trace(go.Box(y=ok["npv_outflows_real"]/1e6, name=name,
                                  boxmean=True))
        fig2.update_layout(yaxis_title="NPV (m. kr)")
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Smelltu á 'Keyra hermun' til að framkvæma Monte Carlo greininguna.")


with tab_market:
    st.header("Áhrif fjármögnunarleiða á markaðinn í heild")

    col_a, col_b = st.columns(2)
    with col_a:
        share_users = st.slider("Hlutfall kaupa sem nýta nýju leiðirnar (%)",
                                0, 50, 15) / 100
        eta = st.slider("Verðteygni eftirspurnar (η)", 0.2, 1.2, 0.6, 0.1)
    with col_b:
        eps = st.slider("Verðteygni framboðs á langtíma (ε)", 0.1, 1.0, 0.4, 0.1)
        macro_pop = MACRO.dropna(subset=["mannfjoldi_thus"])
        hist_pop_g = (macro_pop["mannfjoldi_thus"].iloc[-1] /
                      macro_pop["mannfjoldi_thus"].iloc[0]) ** (1/(len(macro_pop)-1)) - 1

    col_c, col_d = st.columns(2)
    with col_c:
        pop_g = st.slider("Mannfjölgun (% á ári)",
                          -1.0, 4.0, hist_pop_g*100, 0.1) / 100
        st.caption(f"Söguleg: {hist_pop_g*100:.2f}%/ári.")
    with col_d:
        bvk_real_g = st.slider(
            "Raun-vöxtur byggingarkostnaðar (% á ári)",
            -2.0, 6.0, 1.0, 0.1) / 100

    df_mkt = long_term_market_simulation(
        str(ROOT/"data"/"macro.csv"),
        share_scheme_users=share_users,
        horizon_years=horizon,
        eta_demand=eta,
        eps_supply=eps,
        annual_pop_growth=pop_g,
        annual_construction_cost_growth=bvk_real_g,
    )

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_mkt["year"], y=df_mkt["price_no_scheme"]/1000,
                             name="Án skema", line=dict(color="#1f77b4")))
    fig.add_trace(go.Scatter(x=df_mkt["year"], y=df_mkt["price_with_scheme"]/1000,
                             name="Með skema", line=dict(color="#d62728")))
    fig.update_layout(
        title="Verð á m² (þ. kr) - með og án nýrra fjármögnunarleiða",
        xaxis_title="Ár", yaxis_title="Þ. kr / m²",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.metric("Verðsálag í langtíma jafnvægi",
              f"{df_mkt['price_premium_pct'].iloc[-1]:.2f}%")

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=df_mkt["year"], y=df_mkt["rent_change_pct"],
                              name="Áhrif á leigu", line=dict(color="#2ca02c")))
    fig2.update_layout(title="Áhrif á leiguverð (%)",
                       xaxis_title="Ár", yaxis_title="%")
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Kaupgetuvísir")
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=df_mkt["year"],
                              y=df_mkt["affordability_index_no_scheme"],
                              name="Án skema",
                              line=dict(color="#1f77b4")))
    fig3.add_trace(go.Scatter(x=df_mkt["year"],
                              y=df_mkt["affordability_index_scheme"],
                              name="Með skema",
                              line=dict(color="#d62728")))
    fig3.update_layout(
        title="Kaupverð 80 m² íbúðar / árstekjur (m.v. 900 þ.kr/mán)",
        xaxis_title="Ár", yaxis_title="Hlutfall",
    )
    st.plotly_chart(fig3, use_container_width=True)
    st.caption("Lægri tala = betri kaupgeta.")

    st.markdown(
        "Þegar eiginfjárkrafa lækkar (20%→5%) kemur ný eftirspurn frá heimilum "
        "sem voru útilokuð. Á stuttum tíma er framboð stíft (lág ε) og verðin "
        "hækka. Til lengri tíma lagar framboð sig ef byggingarkostnaður helst stöðugur. "
        "Mannfjöldaaukning er stór drifkraftur sjálfstætt (~1.5%/ár sl. áratug)."
    )


