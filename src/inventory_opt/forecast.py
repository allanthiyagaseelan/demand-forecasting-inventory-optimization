"""
Step 1 - Demand forecasting on the M5 (Walmart) dataset with LightGBM.

What it does
  * Loads the M5 files (sales_train_evaluation.csv, calendar.csv, sell_prices.csv)
  * Builds features: demand lags (28-56 days), rolling means/stds, price, calendar, SNAP, events
  * Direct 28-day forecasting: every lag is >= 28 days, so there is no recursion and no leakage
  * Time-based cross-validation (rolling 28-day windows), never a random split
  * Compares LightGBM with a seasonal-naive baseline (repeat the last week) using WRMSSE
  * Writes the 28-day holdout forecasts that step 2 (optimize.py) turns into reorder decisions

Usage
  python -m inventory_opt.forecast --data-dir data/m5                   # all 10 stores x 3,049 items
  python -m inventory_opt.forecast --data-dir data/m5 --max-items 500   # laptop-friendly sample
"""
import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
LAGS = [28, 35, 42, 49, 56]
ROLL_WINDOWS = [7, 28, 56]
WARMUP = 56 + 56  # days needed before the longest lag + rolling window is defined

LGB_PARAMS = {
    "objective": "tweedie",          # suits intermittent, zero-heavy retail demand
    "tweedie_variance_power": 1.1,
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 0.1,
    "metric": "rmse",
    "verbose": -1,
    "seed": 42,
}


# ----------------------------------------------------------------------------- data
def load_m5(data_dir, stores=None, max_items=None, history_days=1100, seed=42):
    data_dir = Path(data_dir)
    sales = pd.read_csv(data_dir / "sales_train_evaluation.csv")
    if stores:
        sales = sales[sales["store_id"].isin(stores)]
    if max_items:
        rng = np.random.default_rng(seed)
        all_items = np.sort(sales["item_id"].unique())
        keep = rng.choice(all_items, size=min(max_items, len(all_items)), replace=False)
        sales = sales[sales["item_id"].isin(keep)]
    sales = sales.reset_index(drop=True)

    d_cols = [c for c in sales.columns if c.startswith("d_")][-history_days:]
    cal = pd.read_csv(data_dir / "calendar.csv").set_index("d").loc[d_cols].reset_index()
    prices = pd.read_csv(data_dir / "sell_prices.csv")
    prices = prices[prices["store_id"].isin(sales["store_id"].unique())
                    & prices["item_id"].isin(sales["item_id"].unique())]

    S = sales[d_cols].to_numpy(dtype=np.float32)  # series x days

    # price matrix aligned to (series, day); NaN = item not on sale yet
    pivot = prices.pivot_table(index=["store_id", "item_id"], columns="wm_yr_wk", values="sell_price")
    keys = pd.MultiIndex.from_arrays([sales["store_id"], sales["item_id"]])
    weeks = cal["wm_yr_wk"].to_numpy()
    uniq_weeks = np.unique(weeks)
    pivot = pivot.reindex(index=keys, columns=uniq_weeks)
    P = pivot.to_numpy(dtype=np.float32)[:, np.searchsorted(uniq_weeks, weeks)]
    return sales[ID_COLS].copy(), S, P, cal


def shift_cols(M, k):
    out = np.full_like(M, np.nan)
    out[:, k:] = M[:, :-k]
    return out


def build_features(ids, S, P, cal):
    """Return dict of feature matrices, each shaped (series, days)."""
    n, T = S.shape
    F = {}
    for k in LAGS:
        F[f"lag_{k}"] = shift_cols(S, k)
    lag28 = pd.DataFrame(F["lag_28"].T)
    for w in ROLL_WINDOWS:
        F[f"roll_mean_{w}"] = lag28.rolling(w, min_periods=w).mean().to_numpy(np.float32).T
    F["roll_std_28"] = lag28.rolling(28, min_periods=28).std().to_numpy(np.float32).T

    with np.errstate(invalid="ignore", divide="ignore"):
        F["sell_price"] = P
        F["price_rel_mean"] = P / np.nanmean(P, axis=1, keepdims=True)
        F["price_change_wk"] = P / shift_cols(P, 7) - 1

    def per_day(values):
        return np.broadcast_to(np.asarray(values, dtype=np.float32), (n, T))

    dates = pd.to_datetime(cal["date"])
    F["wday"] = per_day(cal["wday"])
    F["month"] = per_day(cal["month"])
    F["mday"] = per_day(dates.dt.day)
    F["is_event"] = per_day(cal["event_name_1"].notna().astype(int))
    F["event_type"] = per_day(cal["event_type_1"].astype("category").cat.codes + 1)  # 0 = no event
    snap = np.stack([cal[f"snap_{s}"].to_numpy() for s in ["CA", "TX", "WI"]])
    state_idx = ids["state_id"].map({"CA": 0, "TX": 1, "WI": 2}).to_numpy()
    F["snap"] = snap[state_idx].astype(np.float32)

    for c in ["item_id", "dept_id", "cat_id", "store_id", "state_id"]:
        codes = ids[c].astype("category").cat.codes.to_numpy(np.float32)
        F[c] = np.broadcast_to(codes[:, None], (n, T))
    return F


CATEGORICAL = ["item_id", "dept_id", "cat_id", "store_id", "state_id", "event_type"]


def to_table(F, S, P, day_slice):
    """Flatten (series, day) matrices into model rows for the given day range."""
    names = list(F)
    X = np.stack([F[k][:, day_slice].reshape(-1) for k in names], axis=1)
    y = S[:, day_slice].reshape(-1)
    on_sale = ~np.isnan(P[:, day_slice].reshape(-1))
    return pd.DataFrame(X, columns=names), y, on_sale


# ----------------------------------------------------------------------------- metrics
def wrmsse(S, P, cutoff, actual, pred):
    """Bottom-level WRMSSE (M5 metric at the item-store level).

    scale  = mean squared one-step difference of the history (from the first sale)
    weight = revenue over the 28 days before the cutoff
    """
    hist = S[:, :cutoff]
    started = np.cumsum(hist > 0, axis=1) > 0
    diffs = np.diff(hist, axis=1) ** 2
    mask = started[:, 1:]
    scale = np.where(mask.sum(1) > 0, (diffs * mask).sum(1) / np.maximum(mask.sum(1), 1), 0)
    rev = np.nansum(hist[:, -28:] * np.nan_to_num(P[:, cutoff - 28:cutoff]), axis=1)
    valid = (scale > 0) & (rev > 0)
    w = rev[valid] / rev[valid].sum()
    rmsse = np.sqrt(((actual - pred) ** 2).mean(1)[valid] / scale[valid])
    return float((w * rmsse).sum())


def seasonal_naive(S, cutoff, h):
    last_week = S[:, cutoff - 7:cutoff]
    return np.tile(last_week, (1, int(np.ceil(h / 7))))[:, :h]


# ----------------------------------------------------------------------------- training
def fit_predict(F, S, P, cutoff, h, num_rounds, early_stop_valid=True, threads=0):
    """Train on days [WARMUP, cutoff) and predict days [cutoff, cutoff + h)."""
    X_tr, y_tr, m_tr = to_table(F, S, P, slice(WARMUP, cutoff))
    X_te, y_te, m_te = to_table(F, S, P, slice(cutoff, cutoff + h))
    params = dict(LGB_PARAMS, num_threads=threads)
    dtrain = lgb.Dataset(X_tr[m_tr], y_tr[m_tr], categorical_feature=CATEGORICAL, free_raw_data=True)
    if early_stop_valid:
        dvalid = lgb.Dataset(X_te[m_te], y_te[m_te], reference=dtrain)
        model = lgb.train(params, dtrain, num_rounds, valid_sets=[dvalid],
                          callbacks=[lgb.early_stopping(50, verbose=False)])
    else:
        model = lgb.train(params, dtrain, num_rounds)
    pred = np.zeros(len(X_te), dtype=np.float32)
    pred[m_te] = model.predict(X_te[m_te], num_iteration=model.best_iteration or None)
    return model, np.clip(pred, 0, None).reshape(S.shape[0], h)


def main(argv=None):
    ap = argparse.ArgumentParser(description="LightGBM demand forecasting on M5")
    ap.add_argument("--data-dir", default="data/m5")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--stores", nargs="*", default=None, help="e.g. CA_1 TX_2 (default: all)")
    ap.add_argument("--max-items", type=int, default=None, help="sample N items (all stores)")
    ap.add_argument("--history-days", type=int, default=1100)
    ap.add_argument("--horizon", type=int, default=28)
    ap.add_argument("--cv-folds", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=1500)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args(argv)

    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ids, S, P, cal = load_m5(args.data_dir, args.stores, args.max_items, args.history_days)
    n, T = S.shape
    h = args.horizon
    print(f"Loaded {n:,} series ({ids['item_id'].nunique():,} items x {ids['store_id'].nunique()} stores), "
          f"{T} days  [{time.time() - t0:.0f}s]")
    F = build_features(ids, S, P, cal)

    # ---- time-based cross-validation: rolling 28-day windows before the holdout ----
    holdout_cutoff = T - h
    folds, best_iters = [], []
    for k in range(args.cv_folds, 0, -1):
        cutoff = holdout_cutoff - k * h
        model, pred = fit_predict(F, S, P, cutoff, h, args.rounds, True, args.threads)
        actual = S[:, cutoff:cutoff + h]
        fold = {
            "valid_start": cal["date"].iloc[cutoff],
            "wrmsse_lgbm": wrmsse(S, P, cutoff, actual, pred),
            "wrmsse_naive": wrmsse(S, P, cutoff, actual, seasonal_naive(S, cutoff, h)),
            "best_iteration": int(model.best_iteration or args.rounds),
        }
        folds.append(fold)
        best_iters.append(fold["best_iteration"])
        print(f"  CV fold from {fold['valid_start']}: WRMSSE LGBM {fold['wrmsse_lgbm']:.4f} "
              f"vs naive {fold['wrmsse_naive']:.4f}  ({fold['best_iteration']} trees)  [{time.time() - t0:.0f}s]")

    # ---- final model: fixed tree count from CV, scored once on the untouched holdout ----
    n_rounds = int(np.mean(best_iters))
    model, pred = fit_predict(F, S, P, holdout_cutoff, h, n_rounds, False, args.threads)
    actual = S[:, holdout_cutoff:]
    naive = seasonal_naive(S, holdout_cutoff, h)
    w_lgb = wrmsse(S, P, holdout_cutoff, actual, pred)
    w_naive = wrmsse(S, P, holdout_cutoff, actual, naive)
    metrics = {
        "series": int(n),
        "items": int(ids["item_id"].nunique()),
        "stores": int(ids["store_id"].nunique()),
        "holdout_start": cal["date"].iloc[holdout_cutoff],
        "horizon_days": h,
        "holdout_wrmsse_lgbm": w_lgb,
        "holdout_wrmsse_naive": w_naive,
        "wrmsse_improvement_pct": 100 * (1 - w_lgb / w_naive),
        "holdout_rmse_lgbm": float(np.sqrt(((actual - pred) ** 2).mean())),
        "holdout_rmse_naive": float(np.sqrt(((actual - naive) ** 2).mean())),
        "cv_folds": folds,
        "trees": n_rounds,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    imp = pd.DataFrame({"feature": model.feature_name(),
                        "gain": model.feature_importance("gain")}).sort_values("gain", ascending=False)
    imp.to_csv(out / "feature_importance.csv", index=False)
    model.save_model(str(out / "lgbm_model.txt"))

    # ---- holdout forecasts (long format) for the optimization step ----
    dates = cal["date"].iloc[holdout_cutoff:].to_numpy()
    hist_avg = S[:, holdout_cutoff - 56:holdout_cutoff].mean(1)
    hist_std = S[:, holdout_cutoff - 56:holdout_cutoff].std(1)
    last_price = pd.DataFrame(P[:, :holdout_cutoff]).ffill(axis=1).iloc[:, -1].to_numpy()
    fc = pd.DataFrame({
        "id": np.repeat(ids["id"].to_numpy(), h),
        "item_id": np.repeat(ids["item_id"].to_numpy(), h),
        "dept_id": np.repeat(ids["dept_id"].to_numpy(), h),
        "store_id": np.repeat(ids["store_id"].to_numpy(), h),
        "date": np.tile(dates, n),
        "day": np.tile(np.arange(h), n),
        "actual": actual.reshape(-1),
        "forecast": pred.reshape(-1).round(3),
        "naive": naive.reshape(-1),
        "sell_price": np.repeat(np.nan_to_num(last_price, nan=0.0), h),
        "hist_avg_daily": np.repeat(hist_avg.round(3), h),
        "hist_std_daily": np.repeat(hist_std.round(3), h),
    })
    fc.to_csv(out / "forecasts.csv", index=False)

    print(f"\nHoldout ({metrics['holdout_start']}, {h} days): WRMSSE LGBM {w_lgb:.4f} vs naive {w_naive:.4f} "
          f"-> {metrics['wrmsse_improvement_pct']:.1f}% better")
    print(f"Wrote {out}/forecasts.csv, metrics.json, feature_importance.csv, lgbm_model.txt  [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
