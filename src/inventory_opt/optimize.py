"""
Step 2 - Turn forecasts into reorder decisions with a mixed-integer program (Google OR-Tools),
then backtest against the actual demand in the 28-day holdout.

Model (one MIP per store, weekly buckets, re-solved every week with the real inventory on hand)
  decision  q[i,w]  integer units of item i ordered at the start of week w
            y[i,w]  1 if an order for item i is placed in week w (fixed ordering cost)
  state     I[i,w]  end-of-week inventory      L[i,w]  forecast demand not covered (lost sales)
            u[i,w]  shortfall below the safety stock
  minimise  sum  holding*I + stockout*L + 0.25*stockout*u + order_cost*y
  subject to
    I[i,w] = I[i,w-1] + q[i,w] - forecast[i,w] + L[i,w]       inventory balance
    I[i,w] + u[i,w] >= safety_stock[i,w]                      service-level buffer
    q[i,w] <= M * y[i,w]                                      fixed-cost link (makes it a MIP)
    sum_i (I[i,w-1] + q[i,w]) <= shelf_capacity (+ overflow)  store storage limit
    sum_i unit_cost[i] * q[i,w] <= weekly_budget              purchasing budget

Baseline: a fixed order-up-to policy (order up to 1.5 weeks of the historical average each week).
For a fair comparison the baseline must obey the same shelf-capacity and budget limits: when its
orders would break a limit they are scaled down proportionally.

Usage
  python -m inventory_opt.optimize --forecasts outputs/forecasts.csv
  python -m inventory_opt.optimize --forecasts outputs/forecasts.csv --stores CA_1 --time-limit 30
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from ortools.linear_solver import pywraplp


@dataclass
class Params:
    service_level: float | None = None  # None = cost-optimal newsvendor critical ratio per item
    holding_rate_yr: float = 0.25    # yearly holding cost as a share of unit cost
    unit_cost_ratio: float = 0.65    # unit cost = 65% of shelf price
    stockout_mult: float = 0.50      # cost of one lost sale = 50% of price (lost margin + goodwill)
    order_cost: float = 2.00         # fixed cost per item order (handling, paperwork)
    capacity_mult: float = 2.00      # shelf capacity = 2 x average weekly forecast units (~2 weeks of stock)
    budget_mult: float = 1.50        # weekly budget = 1.5 x average weekly forecast cost
    baseline_cover_weeks: float = 1.5
    time_limit_s: float = 20.0
    mip_gap: float = 0.01

    def z(self, price):
        """Safety-stock z-score. Default: newsvendor critical ratio = stockout / (stockout + holding)."""
        if self.service_level is not None:
            return np.full(len(price), NormalDist().inv_cdf(self.service_level))
        stockout = self.stockout_mult * price
        hold = self.unit_cost_ratio * price * self.holding_rate_yr / 52
        ratio = np.clip(stockout / np.maximum(stockout + hold, 1e-9), 0.5, 0.995)
        return np.array([NormalDist().inv_cdf(r) for r in ratio])


# ----------------------------------------------------------------------------- data shaping
def store_arrays(fc_store):
    """Pivot one store's long forecasts into (items x days) arrays."""
    fc_store = fc_store.sort_values(["item_id", "day"])
    items = fc_store["item_id"].unique()
    h = fc_store["day"].nunique()
    shape = (len(items), h)
    first = fc_store.groupby("item_id", sort=True).first().loc[items]
    return {
        "items": items,
        "forecast": fc_store["forecast"].to_numpy().reshape(shape),
        "actual": fc_store["actual"].to_numpy().reshape(shape),
        "price": first["sell_price"].to_numpy(),
        "hist_avg": first["hist_avg_daily"].to_numpy(),
        "hist_std": first["hist_std_daily"].to_numpy(),
    }


def weekly(M):
    n, h = M.shape
    W = h // 7
    return M[:, : W * 7].reshape(n, W, 7).sum(2)


# ----------------------------------------------------------------------------- MIP
def solve_plan(fc_w, ss_w, inv0, price, cap, budget, p: Params):
    """Solve the multi-week MIP; return the order quantities (items x weeks)."""
    n, W = fc_w.shape
    unit_cost = p.unit_cost_ratio * price
    hold = unit_cost * p.holding_rate_yr / 52
    stockout = p.stockout_mult * price
    big_m = np.ceil(fc_w.sum(1) + ss_w.max(1) + 5)

    solver = pywraplp.Solver.CreateSolver("SCIP")
    solver.SetTimeLimit(int(p.time_limit_s * 1000))
    inf = solver.infinity()

    q = [[solver.IntVar(0, big_m[i], "") for _ in range(W)] for i in range(n)]
    y = [[solver.BoolVar("") for _ in range(W)] for i in range(n)]
    I = [[solver.NumVar(0, inf, "") for _ in range(W)] for i in range(n)]
    L = [[solver.NumVar(0, inf, "") for _ in range(W)] for i in range(n)]
    u = [[solver.NumVar(0, inf, "") for _ in range(W)] for i in range(n)]
    overflow = [solver.NumVar(0, inf, "") for _ in range(W)]

    obj = solver.Objective()
    for i in range(n):
        for w in range(W):
            prev = inv0[i] if w == 0 else I[i][w - 1]
            solver.Add(I[i][w] == prev + q[i][w] - float(fc_w[i, w]) + L[i][w])
            solver.Add(I[i][w] + u[i][w] >= float(ss_w[i, w]))
            solver.Add(q[i][w] <= float(big_m[i]) * y[i][w])
            obj.SetCoefficient(I[i][w], float(hold[i]))
            obj.SetCoefficient(L[i][w], float(stockout[i]))
            obj.SetCoefficient(u[i][w], float(0.25 * stockout[i]))
            obj.SetCoefficient(y[i][w], p.order_cost)
    for w in range(W):
        on_hand = [inv0[i] if w == 0 else I[i][w - 1] for i in range(n)]
        solver.Add(solver.Sum(on_hand) + solver.Sum(q[i][w] for i in range(n)) <= cap + overflow[w])
        solver.Add(solver.Sum(float(unit_cost[i]) * q[i][w] for i in range(n)) <= budget)
        obj.SetCoefficient(overflow[w], 1000.0)  # capacity is soft only to stay feasible
    obj.SetMinimization()

    params = pywraplp.MPSolverParameters()
    params.SetDoubleParam(pywraplp.MPSolverParameters.RELATIVE_MIP_GAP, p.mip_gap)
    status = solver.Solve(params)
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        raise RuntimeError(f"MIP did not find a solution (status {status})")
    return np.array([[q[i][w].solution_value() for w in range(W)] for i in range(n)]).round()


# ----------------------------------------------------------------------------- simulation
def simulate(order_fn, actual, inv0, price, p: Params):
    """Replay the holdout day by day. Orders arrive at the start of each week (lead time 0).

    order_fn(week, inventory_now) -> order quantities for that week.
    Returns cost breakdown, fill rate and inventory trajectories.
    """
    n, h = actual.shape
    unit_cost = p.unit_cost_ratio * price
    hold_daily = unit_cost * p.holding_rate_yr / 365
    inv = inv0.astype(float).copy()
    traj = np.zeros((n, h))
    holding = stockout = 0.0
    orders = 0
    lost_units = 0.0
    for d in range(h):
        if d % 7 == 0:
            q = order_fn(d // 7, inv.copy())
            orders += int((q > 0).sum())
            inv += q
        sold = np.minimum(inv, actual[:, d])
        lost = actual[:, d] - sold
        inv -= sold
        lost_units += lost.sum()
        holding += float((hold_daily * inv).sum())
        stockout += float((p.stockout_mult * price * lost).sum())
        traj[:, d] = inv
    total_demand = actual.sum()
    order_cost = orders * p.order_cost
    return {
        "holding_cost": holding,
        "stockout_cost": stockout,
        "order_cost": order_cost,
        "total_cost": holding + stockout + order_cost,
        "fill_rate": float(1 - lost_units / total_demand) if total_demand else 1.0,
        "orders_placed": orders,
        "trajectory": traj,
    }


def run_store(arr, p: Params):
    fc, actual, price, hist_avg = arr["forecast"], arr["actual"], arr["price"], arr["hist_avg"]
    fc_w = weekly(fc)
    W = fc_w.shape[1]
    # weekly demand std: the larger of Poisson noise and the item's observed day-to-day variability
    sigma_w = np.maximum(np.sqrt(np.maximum(fc_w, 1e-6)), arr["hist_std"][:, None] * np.sqrt(7))
    ss_w = p.z(price)[:, None] * sigma_w
    unit_cost = p.unit_cost_ratio * price
    cap = p.capacity_mult * fc_w.sum(0).mean()
    budget = p.budget_mult * (unit_cost[:, None] * fc_w).sum(0).mean()
    inv0 = np.round(hist_avg * 7)                       # both policies start with ~1 week of stock

    # Optimised policy: re-solve the remaining weeks every week with the true inventory on hand
    def mip_orders(week, inv_now):
        plan = solve_plan(fc_w[:, week:], ss_w[:, week:], inv_now, price, cap, budget, p)
        return plan[:, 0]

    # Baseline: fixed order-up-to level from historical average demand
    S_level = np.ceil(hist_avg * 7 * p.baseline_cover_weeks)

    def baseline_orders(week, inv_now):
        q = np.maximum(0, S_level - inv_now)
        room = max(cap - inv_now.sum(), 0)
        scale = min(1.0, room / q.sum() if q.sum() else 1.0,
                    budget / (unit_cost * q).sum() if (unit_cost * q).sum() else 1.0)
        return np.floor(q * scale)

    opt = simulate(mip_orders, actual, inv0, price, p)
    base = simulate(baseline_orders, actual, inv0, price, p)
    return opt, base, {"capacity_units": cap, "weekly_budget": budget, "weeks": W}


def summarize(opt, base):
    keys = ["holding_cost", "stockout_cost", "order_cost", "total_cost", "fill_rate", "orders_placed"]
    return {
        "optimized": {k: opt[k] for k in keys},
        "baseline": {k: base[k] for k in keys},
        "cost_reduction_pct": 100 * (1 - opt["total_cost"] / base["total_cost"]) if base["total_cost"] else 0.0,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Weekly reorder MIP + backtest vs fixed policy")
    ap.add_argument("--forecasts", default="outputs/forecasts.csv")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--stores", nargs="*", default=None)
    ap.add_argument("--service-level", type=float, default=None,
                    help="fixed service level, e.g. 0.95 (default: cost-optimal critical ratio)")
    ap.add_argument("--time-limit", type=float, default=Params.time_limit_s, help="seconds per MIP solve")
    args = ap.parse_args(argv)

    p = Params(service_level=args.service_level, time_limit_s=args.time_limit)
    fc = pd.read_csv(args.forecasts)
    stores = args.stores or sorted(fc["store_id"].unique())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    t0 = time.time()
    for store in stores:
        arr = store_arrays(fc[fc["store_id"] == store])
        opt, base, info = run_store(arr, p)
        s = summarize(opt, base)
        rows.append({"store_id": store, "items": len(arr["items"]),
                     "opt_total_cost": opt["total_cost"], "base_total_cost": base["total_cost"],
                     "cost_reduction_pct": s["cost_reduction_pct"],
                     "opt_fill_rate": opt["fill_rate"], "base_fill_rate": base["fill_rate"],
                     "opt_holding": opt["holding_cost"], "base_holding": base["holding_cost"],
                     "opt_stockout": opt["stockout_cost"], "base_stockout": base["stockout_cost"],
                     "opt_orders": opt["orders_placed"], "base_orders": base["orders_placed"]})
        print(f"{store}: {len(arr['items']):,} items | cost ${opt['total_cost']:,.0f} vs ${base['total_cost']:,.0f} "
              f"({s['cost_reduction_pct']:.1f}% lower) | fill rate {opt['fill_rate']:.1%} vs "
              f"{base['fill_rate']:.1%}  [{time.time() - t0:.0f}s]")

    res = pd.DataFrame(rows)
    res.to_csv(out / "policy_comparison.csv", index=False)
    summary = {
        "stores": len(res),
        "series": int(res["items"].sum()),
        "optimized_total_cost": float(res["opt_total_cost"].sum()),
        "baseline_total_cost": float(res["base_total_cost"].sum()),
        "cost_reduction_pct": float(100 * (1 - res["opt_total_cost"].sum() / res["base_total_cost"].sum())),
        "optimized_fill_rate": float(np.average(res["opt_fill_rate"], weights=res["items"])),
        "baseline_fill_rate": float(np.average(res["base_fill_rate"], weights=res["items"])),
        "params": asdict(p),
    }
    (out / "optimization_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nAll stores: holding + stockout + ordering cost {summary['cost_reduction_pct']:.1f}% lower than the "
          f"fixed reorder policy (fill rate {summary['optimized_fill_rate']:.1%} vs {summary['baseline_fill_rate']:.1%})")
    print(f"Wrote {out}/policy_comparison.csv and optimization_summary.json")


if __name__ == "__main__":
    main()
