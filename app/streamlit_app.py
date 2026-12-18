"""
Step 3 - Interactive Streamlit app: change service level, budget, shelf capacity and cost
assumptions, re-run the optimizer for a store and see the cost / stock-out trade-off.

Usage:  streamlit run app/streamlit_app.py   (after `pip install -e .`)
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from inventory_opt.optimize import Params, run_store, store_arrays, summarize

OUT = Path(os.environ.get("OUTPUTS_DIR", Path(__file__).resolve().parent.parent / "outputs"))

st.set_page_config(page_title="Demand Forecasting & Inventory Optimization", layout="wide")
st.title("Demand Forecasting & Inventory Optimization")
st.caption("LightGBM demand forecasts (M5 / Walmart) turned into reorder decisions by a mixed-integer "
           "program (Google OR-Tools), backtested on 28 days of real demand.")


@st.cache_data
def load():
    fc = pd.read_csv(OUT / "forecasts.csv")
    metrics = json.loads((OUT / "metrics.json").read_text())
    return fc, metrics


if not (OUT / "forecasts.csv").exists():
    st.error("No forecasts found. Run `make forecast` (or `python -m inventory_opt.forecast --data-dir data/m5`) first.")
    st.stop()

fc, metrics = load()

# ---------------------------------------------------------------- forecast accuracy
st.subheader("1 · Forecast accuracy (28-day holdout)")
c1, c2, c3, c4 = st.columns(4)
c1.metric("WRMSSE – LightGBM", f"{metrics['holdout_wrmsse_lgbm']:.3f}")
c2.metric("WRMSSE – seasonal naive", f"{metrics['holdout_wrmsse_naive']:.3f}")
c3.metric("Improvement", f"{metrics['wrmsse_improvement_pct']:.1f}%")
c4.metric("Series forecast", f"{metrics['series']:,}")

left, right = st.columns([1, 2])
store = left.selectbox("Store", sorted(fc["store_id"].unique()))
store_fc = fc[fc["store_id"] == store]
item = left.selectbox("Item", sorted(store_fc["item_id"].unique()))
item_fc = store_fc[store_fc["item_id"] == item].set_index("date")[["actual", "forecast", "naive"]]
right.line_chart(item_fc, height=260)

# ---------------------------------------------------------------- optimization controls
st.subheader("2 · Inventory optimization")
with st.sidebar:
    st.header("Assumptions")
    auto_sl = st.checkbox("Cost-optimal service level (newsvendor)", value=True)
    service = None if auto_sl else st.slider("Target service level", 0.80, 0.995, 0.95, 0.005)
    stockout_mult = st.slider("Lost-sale cost (× price)", 0.1, 1.5, 0.5, 0.05)
    holding = st.slider("Holding cost (% of unit cost per year)", 5, 50, 25, 5) / 100
    order_cost = st.slider("Fixed cost per order ($)", 0.0, 10.0, 2.0, 0.5)
    capacity = st.slider("Shelf capacity (× avg weekly demand)", 1.0, 4.0, 2.0, 0.1)
    budget = st.slider("Weekly budget (× avg weekly demand cost)", 0.8, 3.0, 1.5, 0.1)
    max_items = st.number_input("Max items to optimize (speed)", 20, 3049, 300, 20)
    time_limit = st.slider("Solver time limit per solve (s)", 2, 60, 10)
    run = st.button("Run optimization", type="primary")

if run:
    p = Params(service_level=service, stockout_mult=stockout_mult, holding_rate_yr=holding,
               order_cost=order_cost, capacity_mult=capacity, budget_mult=budget, time_limit_s=time_limit)
    items = sorted(store_fc["item_id"].unique())
    if item not in items[:max_items]:
        items = [item] + [i for i in items if i != item]
    subset = store_fc[store_fc["item_id"].isin(items[:max_items])]
    with st.spinner(f"Solving weekly MIPs for {min(len(items), max_items)} items in {store}…"):
        arr = store_arrays(subset)
        opt, base, info = run_store(arr, p)
    st.session_state["result"] = (arr, opt, base, info, store)

if "result" in st.session_state and st.session_state["result"][4] == store:
    arr, opt, base, info, _ = st.session_state["result"]
    s = summarize(opt, base)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total cost – optimized", f"${opt['total_cost']:,.0f}")
    m2.metric("Total cost – fixed reorder", f"${base['total_cost']:,.0f}")
    m3.metric("Cost reduction", f"{s['cost_reduction_pct']:.1f}%")
    m4.metric("Fill rate (opt vs base)", f"{opt['fill_rate']:.1%}", f"{(opt['fill_rate'] - base['fill_rate']) * 100:+.1f} pts")

    costs = pd.DataFrame({
        "Optimized (MIP)": [opt["holding_cost"], opt["stockout_cost"], opt["order_cost"]],
        "Fixed reorder": [base["holding_cost"], base["stockout_cost"], base["order_cost"]],
    }, index=["Holding", "Stock-outs", "Ordering"])
    a, b = st.columns(2)
    a.markdown("**Cost breakdown ($)**")
    a.bar_chart(costs, height=280)

    idx = int(np.where(arr["items"] == item)[0][0]) if item in arr["items"] else 0
    traj = pd.DataFrame({"Optimized (MIP)": opt["trajectory"][idx],
                         "Fixed reorder": base["trajectory"][idx],
                         "Actual demand": arr["actual"][idx]},
                        index=sorted(store_fc["date"].unique()))
    b.markdown(f"**End-of-day inventory – {arr['items'][idx]}**")
    b.line_chart(traj, height=280)
    st.caption(f"Shelf capacity {info['capacity_units']:,.0f} units · weekly budget ${info['weekly_budget']:,.0f} · "
               f"orders re-planned every week over {info['weeks']} weeks with the real stock on hand.")
else:
    st.info("Set your assumptions in the sidebar and press **Run optimization**.")
