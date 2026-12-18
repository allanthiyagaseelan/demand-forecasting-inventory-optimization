"""Step 2b - Sensitivity analysis: how robust is the MIP's advantage to the cost assumptions?

The headline cost reduction depends on assumed costs (lost-sale penalty, budget, shelf space,
holding rate). This sweeps one assumption at a time, keeps the rest at their defaults, and
re-runs the full rolling-horizon backtest for both policies.

Usage
  python -m inventory_opt.sensitivity --forecasts outputs/forecasts.csv --store CA_1 --max-items 300
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd

from .optimize import Params, run_store, store_arrays, summarize

SWEEPS = {
    "stockout_mult": [0.25, 0.5, 0.75, 1.0, 1.5],
    "budget_mult": [1.0, 1.25, 1.5, 2.0, 3.0],
    "capacity_mult": [1.25, 1.5, 2.0, 3.0, 4.0],
    "holding_rate_yr": [0.10, 0.25, 0.40, 0.60],
}

LABELS = {
    "stockout_mult": "Lost-sale cost (x price)",
    "budget_mult": "Weekly budget (x avg demand cost)",
    "capacity_mult": "Shelf capacity (x avg weekly demand)",
    "holding_rate_yr": "Holding cost (% of unit cost / year)",
}


def run_sweeps(arr: dict, base: Params, sweeps: dict = SWEEPS) -> pd.DataFrame:
    rows = []
    for param, values in sweeps.items():
        for value in values:
            p = replace(base, **{param: value})
            opt, fixed, _ = run_store(arr, p)
            s = summarize(opt, fixed)
            rows.append({
                "parameter": param, "value": value,
                "is_default": value == getattr(Params(), param),
                "cost_reduction_pct": s["cost_reduction_pct"],
                "opt_fill_rate": opt["fill_rate"], "base_fill_rate": fixed["fill_rate"],
                "opt_total_cost": opt["total_cost"], "base_total_cost": fixed["total_cost"],
            })
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="One-at-a-time sensitivity analysis of the reorder MIP")
    ap.add_argument("--forecasts", default="outputs/forecasts.csv")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--store", default=None, help="default: first store in the file")
    ap.add_argument("--max-items", type=int, default=300, help="items per store (speed)")
    ap.add_argument("--time-limit", type=float, default=10.0)
    args = ap.parse_args(argv)

    t0 = time.time()
    fc = pd.read_csv(args.forecasts)
    store = args.store or sorted(fc["store_id"].unique())[0]
    fc = fc[fc["store_id"] == store]
    items = sorted(fc["item_id"].unique())[: args.max_items]
    arr = store_arrays(fc[fc["item_id"].isin(items)])

    res = run_sweeps(arr, Params(time_limit_s=args.time_limit))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "sensitivity.csv", index=False)
    summary = {
        "store": store, "items": len(items),
        "min_cost_reduction_pct": float(res["cost_reduction_pct"].min()),
        "max_cost_reduction_pct": float(res["cost_reduction_pct"].max()),
        "share_of_scenarios_mip_cheaper": float((res["cost_reduction_pct"] > 0).mean()),
        "scenarios": int(len(res)),
    }
    (out / "sensitivity_summary.json").write_text(json.dumps(summary, indent=2))
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nMIP cheaper in {summary['share_of_scenarios_mip_cheaper']:.0%} of {len(res)} scenarios; cost reduction "
          f"{summary['min_cost_reduction_pct']:.1f}% to {summary['max_cost_reduction_pct']:.1f}%  [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
