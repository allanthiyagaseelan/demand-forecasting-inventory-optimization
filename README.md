# Demand Forecasting & Inventory Optimization (Walmart M5)

[![CI](https://github.com/allanthiyagaseelan/demand-forecasting-inventory-optimization/actions/workflows/ci.yml/badge.svg)](https://github.com/allanthiyagaseelan/demand-forecasting-inventory-optimization/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A forecast is only useful if it changes a decision. This project forecasts daily demand for Walmart products with
**LightGBM**, then turns those forecasts into weekly **reorder quantities** with a **mixed-integer program (Google
OR-Tools)** that respects shelf space and a purchasing budget. Both steps are backtested day by day on 28 days of
real sales that the models never saw, against simple baselines a store could actually use.

```mermaid
flowchart LR
    M5[(M5 sales, prices,<br/>calendar)] --> FE[Features<br/>lags ≥ 28d, rolling stats,<br/>price, events, SNAP]
    FE --> LGB[LightGBM Tweedie<br/>rolling time-series CV]
    LGB --> FC[28-day forecasts]
    FC --> MIP[Weekly MIP per store<br/>OR-Tools / SCIP<br/>re-planned every week]
    MIP --> SIM[Day-by-day backtest<br/>vs fixed reorder policy]
    SIM --> R[Cost, fill rate,<br/>sensitivity analysis]
    R --> APP[Streamlit app]
```

## Results

<!-- RESULTS:START -->
Holdout: the last 28 days of M5 (from 2016-04-25), never seen during training or tuning. **5,000 item-store series** (500 items × 10 stores).

| Metric | Result |
|---|---|
| Forecast error, WRMSSE (lower is better) | LightGBM **0.858** vs seasonal naive 1.120 → **23.4% lower** |
| Time-series CV (3 rolling 28-day folds) | WRMSSE 0.892 vs 1.160 (23.1% lower) |
| RMSE (units/day) | 2.049 vs 2.548 |
| Total inventory cost (holding + lost sales + ordering) | MIP **$41,242** vs fixed policy $65,832 → **37.4% lower** |
| Fill rate (share of demand served) | **92.6%** vs 90.6% |
| Robustness (19 cost scenarios, 300 items in CA_1) | MIP cheaper in 100% of scenarios; reduction 23.6% to 54.1% |

| ![forecast_vs_actual.png](reports/figures/forecast_vs_actual.png) | ![feature_importance.png](reports/figures/feature_importance.png) |
|---|---|

| ![cost_breakdown.png](reports/figures/cost_breakdown.png) | ![store_cost_reduction.png](reports/figures/store_cost_reduction.png) |
|---|---|

![sensitivity](reports/figures/sensitivity.png)
<!-- RESULTS:END -->

## Reproduce

```bash
git clone https://github.com/allanthiyagaseelan/demand-forecasting-inventory-optimization.git
cd demand-forecasting-inventory-optimization
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
make install                                           # or: pip install -e ".[app,dev]"
# macOS only: brew install libomp   (LightGBM needs OpenMP)
```

**Data.** Sign in to Kaggle and accept the rules of *M5 Forecasting – Accuracy*. Then download
`sales_train_evaluation.csv`, `calendar.csv` and `sell_prices.csv` into `data/m5/`, or run `make data` with the
Kaggle CLI.

```bash
make pipeline                    # forecast -> optimize -> sensitivity -> figures -> README table
make pipeline MAX_ITEMS=500      # laptop-friendly: 500 items × 10 stores
make app                         # interactive what-if app
```

The published results come from the `MAX_ITEMS=500` configuration (5,000 series): about 3.5 minutes to forecast,
18 minutes to optimize all ten stores, 10 minutes for the sensitivity sweep, on two CPU cores. The full 30,490-series
run needs roughly 16 GB of RAM and 30–60 minutes for the forecast step.

No data yet? `make demo` runs everything on synthetic data in the M5 format in about 2 minutes. It writes to
`outputs_demo/` and leaves the README alone. Synthetic results are only for testing.

## Method

### 1. Forecasting ([`forecast.py`](src/inventory_opt/forecast.py))
* **Features:** demand lags of 28–56 days, rolling mean (7/28/56) and std of the 28-day lag, price, price relative
  to the item's average, week-over-week price change, weekday/month/day of month, events, SNAP days, and
  item/department/category/store IDs as categorical features.
* **Direct 28-day forecasting:** every demand feature is at least 28 days old, so the whole horizon is predicted
  in one pass with no recursive error build-up and no look-ahead. A unit test checks this.
* **Model:** LightGBM with a **Tweedie** objective, which suits zero-heavy, intermittent retail demand.
* **Validation:** rolling 28-day time-based folds, never a random split. The tree count chosen in CV is reused for
  the final model, which is scored **once** on the untouched last 28 days.
* **Metric:** **WRMSSE**, the official M5 metric, at item-store level. Errors are scaled by each series' own
  volatility and weighted by revenue. The baseline is seasonal naive (repeat last week).

### 2. Optimization ([`optimize.py`](src/inventory_opt/optimize.py))
One MIP per store, in weekly buckets:

| | |
|---|---|
| Decisions | integer order quantity `q[i,w]`, binary order flag `y[i,w]` (fixed ordering cost) |
| Objective | minimise holding + lost-sale + safety-stock shortfall + ordering cost |
| Constraints | inventory balance · safety stock · `q ≤ M·y` · store shelf capacity · weekly budget |
| Safety stock | `z·σ`, with `z` from the **newsvendor critical ratio** `stockout / (stockout + holding)` (the cost-optimal service level) and `σ` = max(Poisson noise, observed variability) |
| Rolling horizon | re-solved every week with the *actual* stock on hand; only that week's orders are executed, as a real replenishment system would |

### 3. Backtest and robustness
Both policies start with one week of stock and are replayed day by day against real demand. Orders arrive at the
start of each week, unmet demand is lost, and holding cost is charged daily. The baseline is a fixed order-up-to
policy (1.5 weeks of historical average demand) held to the **same** capacity and budget limits.
[`sensitivity.py`](src/inventory_opt/sensitivity.py) re-runs the whole backtest across 19 cost scenarios, so the
headline number doesn't depend on one set of assumed costs.

## Assumptions

All of these are fields of `Params` and sliders in the app:

* Unit cost = 65 % of price; holding = 25 %/year of unit cost; a lost sale costs 50 % of price; $2 per order.
* Shelf capacity = 2× average weekly demand; weekly budget = 1.5× average weekly demand cost.
* Lead time 0 (orders arrive at the start of the week).

## Project structure

```
├── src/inventory_opt/
│   ├── forecast.py      features, LightGBM, time-series CV, WRMSSE
│   ├── optimize.py      OR-Tools MIP, rolling re-planning, backtest vs baseline
│   ├── sensitivity.py   one-at-a-time sweep of cost assumptions
│   ├── plots.py         report figures
│   └── synthetic.py     fake M5-format data for tests
├── app/streamlit_app.py interactive what-if app
├── scripts/update_readme.py
├── tests/               unit tests + end-to-end pipeline test
├── reports/figures/     committed figures shown above
└── Makefile · pyproject.toml · .github/workflows/ci.yml
```

## Limitations and next steps

* **Lead time is zero.** A 1-week lead time would make safety stock matter more and is the most realistic extension.
* **Lost sales are not observed in M5.** Zero sales during a stock-out look like zero demand, so the forecasts
  inherit that censoring.
* **Cost parameters are assumed**, not taken from Walmart. The sensitivity analysis shows how conclusions move
  with them.
* **Point forecasts.** Quantile or probabilistic forecasts (LightGBM quantile loss, M5 Uncertainty track) would
  feed the safety-stock term directly instead of a σ estimate.

## References

Makridakis S., Spiliotis E., Assimakopoulos V. *The M5 competition: Background, organization, and implementation.*
International Journal of Forecasting 38(4) (2022). Data: Kaggle *M5 Forecasting – Accuracy* (competition rules
apply; data not redistributed here). Code: MIT.
