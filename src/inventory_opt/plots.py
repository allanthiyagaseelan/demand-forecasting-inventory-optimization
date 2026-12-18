"""Step 4 - Report figures from the files in ``outputs/`` (written to ``reports/figures/``).

Usage
  python -m inventory_opt.plots --outputs outputs --figures reports/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .sensitivity import LABELS  # noqa: E402

BLUE, GREY, ORANGE = "#2f6db3", "#9aa3ad", "#e08a2c"


def forecast_vs_actual(fc: pd.DataFrame, path: Path) -> None:
    daily = fc.groupby("date")[["actual", "forecast", "naive"]].sum()
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(pd.to_datetime(daily.index), daily["actual"], color="black", lw=2, label="Actual")
    ax.plot(pd.to_datetime(daily.index), daily["forecast"], color=BLUE, lw=2, label="LightGBM")
    ax.plot(pd.to_datetime(daily.index), daily["naive"], color=GREY, lw=1.5, ls="--", label="Seasonal naive")
    ax.set(title="Total daily unit sales: 28-day holdout", ylabel="Units")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def feature_importance(imp: pd.DataFrame, path: Path, top: int = 15) -> None:
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(d["feature"], d["gain"] / d["gain"].sum() * 100, color=BLUE)
    ax.set(xlabel="Share of total gain among top features (%)", title="LightGBM feature importance")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cost_breakdown(summary_rows: pd.DataFrame, path: Path) -> None:
    parts = ["holding", "stockout"]
    opt = [summary_rows[f"opt_{p}"].sum() for p in parts]
    base = [summary_rows[f"base_{p}"].sum() for p in parts]
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    x = range(len(parts))
    ax.bar([i - 0.2 for i in x], base, 0.4, color=GREY, label="Fixed reorder policy")
    ax.bar([i + 0.2 for i in x], opt, 0.4, color=BLUE, label="Optimized (MIP)")
    ax.set_xticks(list(x), ["Holding", "Lost sales"])
    ax.set(ylabel="Cost over 28 days ($)", title="Where the savings come from")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def store_reduction(rows: pd.DataFrame, path: Path) -> None:
    d = rows.sort_values("cost_reduction_pct")
    fig, ax = plt.subplots(figsize=(6, 0.35 * len(d) + 1.2))
    ax.barh(d["store_id"], d["cost_reduction_pct"], color=[BLUE if v > 0 else ORANGE for v in d["cost_reduction_pct"]])
    ax.axvline(0, color="black", lw=0.8)
    ax.set(xlabel="Total cost reduction vs fixed policy (%)", title="Cost reduction by store")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def sensitivity(res: pd.DataFrame, path: Path) -> None:
    params = list(dict.fromkeys(res["parameter"]))
    fig, axes = plt.subplots(1, len(params), figsize=(3.3 * len(params), 3.2), sharey=True)
    for ax, param in zip(axes, params, strict=True):
        d = res[res["parameter"] == param]
        ax.plot(d["value"], d["cost_reduction_pct"], "o-", color=BLUE)
        default = d[d["is_default"]]
        ax.plot(default["value"], default["cost_reduction_pct"], "o", ms=10, mfc="none", color=ORANGE)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xlabel(LABELS.get(param, param), fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Cost reduction vs fixed policy (%)")
    fig.suptitle("Sensitivity of the MIP's advantage (orange ring = default assumption)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build report figures from outputs/")
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--figures", default="reports/figures")
    args = ap.parse_args(argv)
    src, dst = Path(args.outputs), Path(args.figures)
    dst.mkdir(parents=True, exist_ok=True)
    made = []
    if (src / "forecasts.csv").exists():
        forecast_vs_actual(pd.read_csv(src / "forecasts.csv"), dst / "forecast_vs_actual.png")
        made.append("forecast_vs_actual.png")
    if (src / "feature_importance.csv").exists():
        feature_importance(pd.read_csv(src / "feature_importance.csv"), dst / "feature_importance.png")
        made.append("feature_importance.png")
    if (src / "policy_comparison.csv").exists():
        rows = pd.read_csv(src / "policy_comparison.csv")
        cost_breakdown(rows, dst / "cost_breakdown.png")
        store_reduction(rows, dst / "store_cost_reduction.png")
        made += ["cost_breakdown.png", "store_cost_reduction.png"]
    if (src / "sensitivity.csv").exists():
        sensitivity(pd.read_csv(src / "sensitivity.csv"), dst / "sensitivity.png")
        made.append("sensitivity.png")
    (dst / "index.json").write_text(json.dumps(made))
    print(f"Wrote {len(made)} figures to {dst}/")


if __name__ == "__main__":
    main()
