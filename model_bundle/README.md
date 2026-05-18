## Til  að runna

```
pip install streamlit pandas numpy plotly
streamlit run dashboard/app.py
```

## set up

- model/ - financing.py, market.py, montecarlo.py
- data/ - hagtolur, kaupskra, calibration.json
- dashboard/app.py - interactive dashboardið

## Interactive model (slider-ar)

Kaupandi:
- Monthly salary before taxes
- How many kids under 20 (fyrir hms/hca)
- Equity a person puts down

House:
- square meters and price
- check box if new building (it has to be so automatic)

historic data for reference
- inflation, wage index, house index.

Rates:
- checkbox just goes to default
- ratio of loan is cpi-indexed

Loan info:
- How long is the loan
- How long is the refinanced loan

HMS:
- Equity stake.
- when buyout.

contractor:
- Equity stake.
- when buyout.
- rent percentage

refinancing:
- max LTV: 70%
- max DTI: 35-40%

## Tabs (How everything works is in the report each function is essentially just a fomrula)

- Background 
- Overview
- Cashflow
- Monte Carlo
- Market effects (CES model, completely assumption based so not in our final project but still cool to see)
