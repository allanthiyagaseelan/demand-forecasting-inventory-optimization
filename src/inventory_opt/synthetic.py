"""
Generate a small synthetic dataset in the exact M5 file format.

Use it only to dry-run the pipeline before the real M5 data is downloaded.
Results on synthetic data are NOT resume numbers.

Usage:
    python -m inventory_opt.synthetic --out data/synthetic --items 60 --stores 3
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

N_DAYS = 1941
START = "2011-01-29"
STORES = ["CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3", "WI_1", "WI_2", "WI_3"]
CATS = {"FOODS": 3, "HOUSEHOLD": 2, "HOBBIES": 2}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Synthetic data in M5 format (testing only)")
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--items", type=int, default=60)
    ap.add_argument("--stores", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- calendar.csv ----
    dates = pd.date_range(START, periods=N_DAYS, freq="D")
    cal = pd.DataFrame({"date": dates.strftime("%Y-%m-%d")})
    # Walmart weeks start on Saturday; the first M5 week id is 11101
    week_idx = (np.arange(N_DAYS)) // 7
    cal["wm_yr_wk"] = 11101 + week_idx
    cal["weekday"] = dates.day_name()
    cal["wday"] = ((dates.dayofweek + 2) % 7) + 1  # Saturday = 1, like M5
    cal["month"] = dates.month
    cal["year"] = dates.year
    cal["d"] = [f"d_{i + 1}" for i in range(N_DAYS)]
    events = np.where(rng.random(N_DAYS) < 0.03, "Event", None)
    cal["event_name_1"] = events
    cal["event_type_1"] = np.where(events == "Event", "Cultural", None)
    cal["event_name_2"] = None
    cal["event_type_2"] = None
    for st in ["CA", "TX", "WI"]:
        cal[f"snap_{st}"] = ((dates.day <= 10) & (rng.random(N_DAYS) < 0.95)).astype(int)
    cal.to_csv(out / "calendar.csv", index=False)

    # ---- items ----
    items = []
    for i in range(args.items):
        cat = list(CATS)[i % len(CATS)]
        dept = f"{cat}_{1 + (i // len(CATS)) % CATS[cat]}"
        items.append((f"{dept}_{i + 1:03d}", dept, cat))
    stores = STORES[: args.stores]

    rows, price_rows = [], []
    t = np.arange(N_DAYS)
    dow = dates.dayofweek.to_numpy()
    n_weeks = week_idx.max() + 1
    for store in stores:
        state = store.split("_")[0]
        snap = cal[f"snap_{state}"].to_numpy()
        for item_id, dept, cat in items:
            base_price = rng.uniform(1, 20)
            # weekly prices with occasional promotions
            wk_price = base_price * np.where(rng.random(n_weeks) < 0.08, rng.uniform(0.7, 0.9), 1.0)
            launch_week = int(rng.integers(0, 60)) if rng.random() < 0.3 else 0
            for w in range(launch_week, n_weeks):
                price_rows.append((store, item_id, 11101 + w, round(wk_price[w], 2)))
            daily_price = wk_price[week_idx]

            level = rng.gamma(1.5, 1.5)
            trend = 1 + rng.uniform(-0.2, 0.6) * t / N_DAYS
            weekly = 1 + 0.25 * np.isin(dow, [5, 6])  # weekends higher
            yearly = 1 + 0.15 * np.sin(2 * np.pi * t / 365.25 + rng.uniform(0, 6))
            price_eff = (daily_price / base_price) ** -1.8
            snap_eff = 1 + (0.15 if cat == "FOODS" else 0.02) * snap
            event_eff = np.where(cal["event_name_1"].notna(), 1.3, 1.0)
            mu = level * trend * weekly * yearly * price_eff * snap_eff * event_eff
            y = rng.negative_binomial(2, 2 / (2 + mu))
            y[: launch_week * 7] = 0
            rows.append([f"{item_id}_{store}_evaluation", item_id, dept, cat, store, state, *y])

    cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"] + [f"d_{i + 1}" for i in range(N_DAYS)]
    pd.DataFrame(rows, columns=cols).to_csv(out / "sales_train_evaluation.csv", index=False)
    pd.DataFrame(price_rows, columns=["store_id", "item_id", "wm_yr_wk", "sell_price"]).to_csv(
        out / "sell_prices.csv", index=False
    )
    print(f"Wrote synthetic M5-format data for {len(items)} items x {len(stores)} stores to {out}/")


if __name__ == "__main__":
    main()
