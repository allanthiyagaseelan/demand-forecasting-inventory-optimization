"""Write the README results block from outputs/*.json (no hand-copied numbers).

Usage:  python scripts/update_readme.py [--outputs outputs] [--readme README.md] [--figures reports/figures]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def render(out: Path, figures: str) -> str:
    m = _load(out / "metrics.json")
    s = _load(out / "optimization_summary.json")
    sens = _load(out / "sensitivity_summary.json")
    if not m:
        raise SystemExit(f"{out}/metrics.json not found - run the forecast step first")
    cv = m["cv_folds"]
    cv_lgb = sum(f["wrmsse_lgbm"] for f in cv) / len(cv)
    cv_naive = sum(f["wrmsse_naive"] for f in cv) / len(cv)
    lines = [
        f"Holdout: the last {m['horizon_days']} days of M5 (from {m['holdout_start']}), never seen during training "
        f"or tuning. **{m['series']:,} item-store series** ({m['items']:,} items × {m['stores']} stores).",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Forecast error, WRMSSE (lower is better) | LightGBM **{m['holdout_wrmsse_lgbm']:.3f}** vs seasonal naive "
        f"{m['holdout_wrmsse_naive']:.3f} → **{m['wrmsse_improvement_pct']:.1f}% lower** |",
        f"| Time-series CV ({len(cv)} rolling 28-day folds) | WRMSSE {cv_lgb:.3f} vs {cv_naive:.3f} "
        f"({100 * (1 - cv_lgb / cv_naive):.1f}% lower) |",
        f"| RMSE (units/day) | {m['holdout_rmse_lgbm']:.3f} vs {m['holdout_rmse_naive']:.3f} |",
    ]
    if s:
        lines += [
            f"| Total inventory cost (holding + lost sales + ordering) | MIP **${s['optimized_total_cost']:,.0f}** vs "
            f"fixed policy ${s['baseline_total_cost']:,.0f} → **{s['cost_reduction_pct']:.1f}% lower** |",
            f"| Fill rate (share of demand served) | **{s['optimized_fill_rate']:.1%}** vs {s['baseline_fill_rate']:.1%} |",
        ]
    if sens:
        lines.append(
            f"| Robustness ({sens['scenarios']} cost scenarios, {sens['items']} items in {sens['store']}) | MIP cheaper "
            f"in {sens['share_of_scenarios_mip_cheaper']:.0%} of scenarios; reduction "
            f"{sens['min_cost_reduction_pct']:.1f}% to {sens['max_cost_reduction_pct']:.1f}% |"
        )
    made = set(_load(Path(figures) / "index.json") or [])
    pairs = [("forecast_vs_actual.png", "feature_importance.png"), ("cost_breakdown.png", "store_cost_reduction.png")]
    for a, b in pairs:
        if a in made and b in made:
            lines += ["", f"| ![{a}]({figures}/{a}) | ![{b}]({figures}/{b}) |", "|---|---|"]
    if "sensitivity.png" in made:
        lines += ["", f"![sensitivity]({figures}/sensitivity.png)"]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--readme", default="README.md")
    ap.add_argument("--figures", default="reports/figures")
    args = ap.parse_args()
    readme = Path(args.readme)
    block = f"{START}\n{render(Path(args.outputs), args.figures)}\n{END}"
    new, n = re.subn(re.escape(START) + r".*?" + re.escape(END), lambda _: block, readme.read_text(), flags=re.S)
    if n != 1:
        raise SystemExit(f"{readme}: results markers not found")
    readme.write_text(new)
    print(f"Updated {readme}")


if __name__ == "__main__":
    main()
